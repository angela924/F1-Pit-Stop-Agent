"""`f1strat doctor` with a cached "real" race and a fake Claude SDK — exercises every check offline."""

import json
import sys
import types

import pytest

from f1strat.config import load_config
from f1strat.data.fastf1_loader import save_processed
from f1strat.data.synthetic import BAHRAIN_LIKE_TEMPLATES, generate_race
from f1strat.doctor import Doctor

ANSWER = '```json\n{"pit_lap": null, "next_compound": null, "plan": [], "rationale": "ok"}\n```'


class Block:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model_dump(self, exclude_none=False):
        return dict(self.__dict__)


def _resp(blocks, stop="end_turn"):
    return types.SimpleNamespace(content=blocks, stop_reason=stop,
                                 usage=types.SimpleNamespace(input_tokens=10, output_tokens=5))


@pytest.fixture
def cached_race(tmp_path):
    laps, meta, _ = generate_race(total_laps=57, templates=BAHRAIN_LIKE_TEMPLATES, yellow_laps=(1, 9), seed=7)
    meta.update({"source": "fastf1", "year": 2024, "event_name": "Bahrain Grand Prix"})
    save_processed(laps, meta, tmp_path / "processed", "fastf1_2024_bahrain")
    return tmp_path


def _cfg(tmp, **over):
    o = {"data.source": "fastf1", "race.year": 2024, "race.circuit": "Bahrain",
         "data.processed_dir": str(tmp / "processed"), **over}
    return load_config(overrides=o)


def test_doctor_full_run_with_cached_race_and_fake_claude(cached_race, monkeypatch):
    calls = []

    class Messages:
        def create(self, **kw):
            calls.append(kw)
            if kw.get("tools") and kw["tool_choice"] == {"type": "auto"} and len(
                    [m for m in kw["messages"] if m["role"] == "assistant"]) == 0:
                return _resp([Block(type="tool_use", id="t1", name="tyre_model_info", input={})], "tool_use")
            return _resp([Block(type="text", text=ANSWER)])

    mod = types.ModuleType("anthropic")
    mod.__version__ = "fake"
    mod.Anthropic = lambda api_key=None: types.SimpleNamespace(messages=Messages())
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")

    cfg = _cfg(cached_race, **{"agent.provider": "anthropic", "agent.model": "claude-sonnet-5-5"})
    doc = Doctor(cfg)
    code = doc.run()
    by = {(c.level, c.name.split(" ")[0]): c for c in doc.results}
    assert code == 0, [(c.name, c.status, c.detail) for c in doc.results if c.status == "FAIL"]
    assert by[("data", "load")].status == "PASS"
    assert "['SOFT', 'HARD']" in by[("data", "decision")].detail
    assert by[("data", "race")].status == "PASS"
    llm = [c for c in doc.results if c.level == "llm"]
    assert [c.status for c in llm] == ["PASS", "PASS", "PASS"]
    assert "1 tool calls" in llm[-1].detail
    assert all("temperature" not in k for k in calls)


def test_doctor_reports_missing_key_and_uncached_race(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = _cfg(tmp_path, **{"agent.provider": "anthropic", "agent.model": None})
    doc = Doctor(cfg, skip_llm=True)
    code = doc.run()
    st = {c.name: c.status for c in doc.results}
    assert code == 1
    assert st["agent.model set"] == "FAIL" and st["ANTHROPIC_API_KEY set"] == "FAIL"
    assert any(c.level == "data" and c.status == "WARN" and "--fetch" in c.detail for c in doc.results)


def test_doctor_flags_agent_that_ignores_tools(cached_race, monkeypatch):
    class Messages:
        def create(self, **kw):
            return _resp([Block(type="text", text=ANSWER)])  # never calls a tool

    mod = types.ModuleType("anthropic")
    mod.Anthropic = lambda api_key=None: types.SimpleNamespace(messages=Messages())
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    doc = Doctor(_cfg(cached_race, **{"agent.provider": "anthropic", "agent.model": "m"}))
    doc.run()
    agent = [c for c in doc.results if c.level == "llm" and c.name.startswith("llm_agent")][0]
    assert agent.status == "WARN" and "without simulating" in agent.detail


def _fake_ollama(monkeypatch, context_chars):
    """Fake OpenAI-compatible server that keeps only the last `context_chars` of the prompt, like a
    server with a small context window, and otherwise behaves like a cooperative tool-using model."""
    def create(**kw):
        msgs = kw["messages"]
        text = "\n".join(str(m.get("content") or "") for m in msgs)
        seen = text[-context_chars:]
        def resp(content=None, tool_calls=None, finish="stop"):
            msg = types.SimpleNamespace(content=content, tool_calls=tool_calls)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=finish)],
                                         usage=types.SimpleNamespace(prompt_tokens=min(len(text), context_chars) // 4,
                                                                     completion_tokens=5))
        if "code word" in text:
            return resp("ZEBRA-4417" if "ZEBRA-4417" in seen else "I don't know")
        if kw.get("tools") and not any(m["role"] == "tool" for m in msgs):
            call = types.SimpleNamespace(id="c1", function=types.SimpleNamespace(name="tyre_model_info", arguments="{}"))
            return resp(tool_calls=[call], finish="tool_calls")
        return resp(ANSWER)

    mod = types.ModuleType("openai")
    mod.OpenAI = lambda api_key=None, base_url=None: types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", mod)


def _local_cfg(tmp):
    return _cfg(tmp, **{"agent.provider": "openai_compatible", "agent.model": "qwen3:14b",
                        "agent.base_url": "http://localhost:11434/v1"})


def test_doctor_local_model_with_enough_context(cached_race, monkeypatch):
    _fake_ollama(monkeypatch, context_chars=16384 * 4)
    doc = Doctor(_local_cfg(cached_race))
    assert doc.run() == 0
    llm = {c.name.split("[")[0]: c.status for c in doc.results if c.level == "llm"}
    assert llm["context window holds ~10k tokens"] == "PASS" and llm["llm_agent"] == "PASS"


def test_doctor_catches_default_4k_context(cached_race, monkeypatch):
    _fake_ollama(monkeypatch, context_chars=4096 * 4)
    doc = Doctor(_local_cfg(cached_race))
    assert doc.run() == 1
    probe = [c for c in doc.results if c.name.startswith("context window")][0]
    assert probe.status == "FAIL" and "OLLAMA_CONTEXT_LENGTH=16384" in probe.detail
