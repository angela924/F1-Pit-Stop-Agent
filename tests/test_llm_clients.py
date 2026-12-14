"""Offline tests of the real API clients, with the ``anthropic`` / ``openai`` SDKs replaced by fakes.

The fakes record every request, so these tests check exactly what would be sent to the API. They
encode the documented requirements for Claude Sonnet 5.5 (no sampling parameters; thinking blocks
passed back unchanged in tool loops) and newer OpenAI models (``max_completion_tokens``).
"""

import json
import sys
import types

import pytest

from f1strat.agent.agent import ToolAugmentedAgent
from f1strat.agent.llm_clients import AnthropicClient, OpenAIClient, make_client
from f1strat.baselines import DirectLLMPolicy
from f1strat.evaluation.replay import build_state

ANSWER = '```json\n{"pit_lap": null, "next_compound": null, "plan": [], "rationale": "ok"}\n```'


class Block:
    """Stand-in for an SDK content block (attribute access + model_dump)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model_dump(self, exclude_none=False):
        return {k: v for k, v in self.__dict__.items() if not (exclude_none and v is None)}


def _anthropic_resp(blocks, stop="end_turn"):
    return types.SimpleNamespace(content=blocks, stop_reason=stop,
                                 usage=types.SimpleNamespace(input_tokens=100, output_tokens=20))


@pytest.fixture
def fake_anthropic(monkeypatch):
    calls, script = [], []

    class Messages:
        def create(self, **kw):
            calls.append(json.loads(json.dumps(kw)))
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    mod = types.ModuleType("anthropic")
    mod.Anthropic = lambda api_key=None: types.SimpleNamespace(messages=Messages())
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    return calls, script


def _state(env):
    d = sorted(env.laps["driver"].unique())[0]
    for lap in range(10, 30):
        st = build_state(env.laps, d, lap, env.total_laps, env.pit_loss, env.available_compounds)
        if st is not None:
            return st


def test_anthropic_sends_no_temperature_by_default(fake_anthropic):
    calls, script = fake_anthropic
    script.append(_anthropic_resp([Block(type="text", text="hi", citations=None)]))
    AnthropicClient("claude-sonnet-5-5").chat("sys", [{"role": "user", "content": "x"}])
    assert "temperature" not in calls[0] and calls[0]["max_tokens"] == 8000


def test_anthropic_drops_rejected_temperature_once(fake_anthropic):
    calls, script = fake_anthropic
    script += [RuntimeError("400 invalid_request_error: temperature is not supported for this model"),
               _anthropic_resp([Block(type="text", text="a")]), _anthropic_resp([Block(type="text", text="b")])]
    c = AnthropicClient("claude-sonnet-5-5")
    c.chat("sys", [{"role": "user", "content": "x"}], temperature=0.0)
    c.chat("sys", [{"role": "user", "content": "x"}], temperature=0.0)
    assert calls[0]["temperature"] == 0.0
    assert "temperature" not in calls[1] and "temperature" not in calls[2]  # remembered


def test_anthropic_other_errors_are_not_swallowed(fake_anthropic):
    calls, script = fake_anthropic
    script.append(RuntimeError("401 authentication_error"))
    with pytest.raises(RuntimeError, match="401"):
        AnthropicClient("claude-sonnet-5-5").chat("sys", [{"role": "user", "content": "x"}])


def test_agent_loop_replays_thinking_blocks_verbatim(fake_anthropic, env):
    calls, script = fake_anthropic
    thinking = Block(type="thinking", thinking="", signature="sig-abc")
    tool_use = Block(type="tool_use", id="tu_1", name="tyre_model_info", input={})
    script += [_anthropic_resp([thinking, tool_use], stop="tool_use"),
               _anthropic_resp([Block(type="text", text=ANSWER)])]
    client = make_client({"provider": "anthropic", "model": "claude-sonnet-5-5",
                          "extra_params": {"output_config": {"effort": "low"}}})
    dec = ToolAugmentedAgent(client, env.simulator, env.optimizer).decide(_state(env))
    assert dec.ok and dec.n_tool_calls == 1 and dec.n_llm_calls == 2
    second = calls[1]
    assert second["messages"][1]["content"] == [thinking.model_dump(), tool_use.model_dump()]  # unchanged
    assert second["messages"][2]["content"][0]["type"] == "tool_result"
    assert second["messages"][2]["content"][0]["tool_use_id"] == "tu_1"
    assert second["tool_choice"] == {"type": "auto"}
    assert second["output_config"] == {"effort": "low"}
    assert {t["name"] for t in second["tools"]} >= {"simulate_strategy", "compare_strategies"}
    assert all("input_schema" in t for t in second["tools"])


def test_truncated_answer_is_reported(fake_anthropic, env):
    calls, script = fake_anthropic
    script += [_anthropic_resp([Block(type="text", text='```json\n{"pit_lap": 2')], stop="max_tokens"),
               _anthropic_resp([Block(type="text", text=ANSWER)])]
    dec = DirectLLMPolicy(AnthropicClient("claude-sonnet-5-5"), env.simulator).decide(_state(env))
    assert dec.n_llm_calls == 2 and dec.ok  # repair prompt recovered it
    assert any("truncated" in e for e in dec.errors)


# ---------------------------------------------------------------------- OpenAI
@pytest.fixture
def fake_openai(monkeypatch):
    calls, script = [], []

    class Completions:
        def create(self, **kw):
            calls.append(json.loads(json.dumps(kw)))
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

    mod = types.ModuleType("openai")
    mod.OpenAI = lambda api_key=None, base_url=None: types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=Completions()))
    monkeypatch.setitem(sys.modules, "openai", mod)
    return calls, script


def _openai_resp(content=None, tool_calls=None, finish="stop"):
    msg = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=finish)],
                                 usage=types.SimpleNamespace(prompt_tokens=50, completion_tokens=10))


def _tc(id_, name, args):
    return types.SimpleNamespace(id=id_, function=types.SimpleNamespace(name=name, arguments=args))


def test_openai_agent_loop_and_param_fallback(fake_openai, env):
    calls, script = fake_openai
    script += [RuntimeError("Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens'"),
               _openai_resp(tool_calls=[_tc("c1", "compare_strategies", json.dumps({"strategies": [{"stops": []}]})),
                                        _tc("c2", "simulate_strategy", "{not json")], finish="tool_calls"),
               _openai_resp(content=ANSWER)]
    client = OpenAIClient("gpt-x")
    dec = ToolAugmentedAgent(client, env.simulator, env.optimizer).decide(_state(env))
    assert dec.ok and dec.n_tool_calls == 2
    assert "max_tokens" in calls[0] and "max_completion_tokens" in calls[1] and "max_tokens" not in calls[2]
    roles = [m["role"] for m in calls[2]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool"]
    bad = json.loads(calls[2]["messages"][4]["content"])
    assert bad["valid"] is False  # unparseable tool arguments became a tool error, not a crash
    assert "temperature" not in calls[1]


def test_openai_compatible_base_url_needs_no_key(fake_openai, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    c = make_client({"provider": "openai_compatible", "model": "qwen", "base_url": "http://localhost:8000/v1"})
    assert c.name == "openai:qwen@http://localhost:8000/v1"


def test_missing_model_is_a_clear_error():
    with pytest.raises(ValueError, match="agent.model"):
        make_client({"provider": "anthropic", "model": None})


def test_retry_only_on_transient_errors(monkeypatch):
    from f1strat.agent import llm_clients

    monkeypatch.setattr(llm_clients.time, "sleep", lambda s: None)
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError("529 overloaded_error")
        return "ok"
    assert llm_clients._retry(flaky) == "ok" and len(attempts) == 3

    attempts.clear()

    def bad():
        attempts.append(1)
        raise RuntimeError("400: could not generate a moderate answer")
    with pytest.raises(RuntimeError):
        llm_clients._retry(bad)
    assert len(attempts) == 1


def test_local_server_gets_no_tools_when_tools_are_off(fake_openai, env):
    """Ollama ignores tool_choice, so the final turn must not offer tools at all."""
    calls, script = fake_openai
    script += [_openai_resp(content=ANSWER), _openai_resp(content=ANSWER)]
    tools = [{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {}}}]
    local = OpenAIClient("qwen3:14b", base_url="http://localhost:11434/v1")
    local.chat("s", [{"role": "user", "content": "x"}], tools, tool_choice="none")
    assert "tools" not in calls[0] and "tool_choice" not in calls[0]
    official = OpenAIClient("gpt-x")
    official.chat("s", [{"role": "user", "content": "x"}], tools, tool_choice="none")
    assert calls[1]["tool_choice"] == "none" and calls[1]["tools"]


def test_agent_budget_exhaustion_on_local_server(fake_openai, env):
    """A local model that keeps asking for tools still ends with an answer once the budget is spent."""
    calls, script = fake_openai
    loop = lambda i: _openai_resp(tool_calls=[_tc(f"c{i}", "tyre_model_info", "{}")], finish="tool_calls")  # noqa: E731
    script += [loop(0), loop(1), _openai_resp(content=ANSWER)]
    client = OpenAIClient("qwen3:14b", base_url="http://localhost:11434/v1")
    dec = ToolAugmentedAgent(client, env.simulator, env.optimizer, max_tool_calls=2).decide(_state(env))
    assert dec.ok and dec.n_tool_calls == 2
    assert "tools" not in calls[2]          # final turn: tools withdrawn
    assert calls[2]["messages"][-1]["role"] == "user"   # budget-exhausted instruction appended


def test_openai_direct_empty_truncated_answer_repairs_with_string_content(fake_openai, env):
    """A reasoning model (gpt-oss) can spend max_tokens thinking and return content=None. The repair turn
    must send the empty answer back as "" — Ollama rejects null content ("invalid message content type: <nil>")."""
    calls, script = fake_openai
    script += [_openai_resp(content=None, finish="length"), _openai_resp(content=ANSWER)]
    client = OpenAIClient("gpt-oss:20b", base_url="http://localhost:11434/v1",
                          extra_params={"reasoning_effort": "low"})
    dec = DirectLLMPolicy(client, env.simulator).decide(_state(env))
    assert dec.ok and dec.n_llm_calls == 2
    assert any("truncated" in e for e in dec.errors)
    repair_msgs = calls[1]["messages"]
    assert repair_msgs[2] == {"role": "assistant", "content": ""}
    assert all(c["reasoning_effort"] == "low" for c in calls)
