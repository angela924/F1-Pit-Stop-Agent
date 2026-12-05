"""Provider-agnostic chat clients with tool calling.

Internal (neutral) message format, converted per provider:

* ``{"role": "user", "content": str}``
* ``{"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}``
* ``{"role": "tool", "tool_call_id": str, "name": str, "content": str}``

Tool specs are neutral too: ``{"name", "description", "parameters": <JSON schema>}``.

Clients
-------
AnthropicClient         Claude Messages API (``pip install anthropic``, ``ANTHROPIC_API_KEY``)
OpenAIClient            OpenAI Chat Completions (``pip install openai``, ``OPENAI_API_KEY``);
                        with ``base_url`` it also talks to OpenAI-compatible local servers
                        (vLLM, Ollama, LM Studio) for open-weight models.
ScriptedClient          offline stand-in that follows a fixed heuristic script. It exists so the
                        pipeline, tests and demo run without an API key. Its outputs are NOT LLM
                        results and must never be reported as such.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    raw: Any = None
    stop_reason: str | None = None          # "max_tokens"/"length" = answer was cut off
    provider_content: list | None = None    # assistant blocks exactly as returned (replayed verbatim)


class ChatClient(Protocol):
    name: str

    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float | None = None,
        max_tokens: int = 8000,
        tool_choice: str = "auto",
    ) -> LLMResponse: ...


TRANSIENT_MARKERS = ("rate limit", "rate_limit", "ratelimit", "429", "overloaded", "529", "503", "502",
                     "timeout", "timed out", "connection error", "connection reset", "temporarily unavailable")


def _retry(fn, retries: int = 4, base_delay: float = 2.0):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
            msg = str(exc).lower()
            transient = any(k in msg for k in TRANSIENT_MARKERS)
            if attempt == retries - 1 or not transient:
                raise
            time.sleep(base_delay * (2**attempt))


# ---------------------------------------------------------------------- Anthropic
class AnthropicClient:
    """Claude Messages API.

    Notes for recent models (checked against the Claude Sonnet 5.5 migration guide):

    * sampling parameters (``temperature``, ``top_p``) return a 400 error, so ``temperature`` is only sent
      when it is configured (``agent.temperature`` not null) and is dropped automatically if rejected;
    * adaptive thinking is on by default and its tokens count toward ``max_tokens``;
    * thinking blocks must be passed back unchanged in tool-use loops, so assistant turns are replayed
      from the blocks the API returned (``provider_content``), never rebuilt.
    """

    def __init__(self, model: str, api_key: str | None = None, extra_params: dict | None = None) -> None:
        if not model:
            raise ValueError("agent.model must be set for the anthropic provider (e.g. claude-sonnet-5-5)")
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install anthropic") from exc
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.extra_params = dict(extra_params or {})
        self._drop_temperature = False
        self.name = f"anthropic:{model}"

    @staticmethod
    def _convert(messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                if m.get("provider_content") is not None and m.get("provider") == "anthropic":
                    out.append({"role": "assistant", "content": m["provider_content"]})
                    continue
                blocks: list[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls", []):
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    @staticmethod
    def _dump(block) -> dict:
        if hasattr(block, "model_dump"):
            return block.model_dump(exclude_none=True)
        return dict(block)

    def chat(self, system, messages, tools=None, temperature=None, max_tokens=8000, tool_choice="auto") -> LLMResponse:
        kwargs = dict(model=self.model, system=system, messages=self._convert(messages), max_tokens=max_tokens)
        if temperature is not None and not self._drop_temperature:
            kwargs["temperature"] = temperature
        kwargs.update(self.extra_params)
        if tools:
            kwargs["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                               for t in tools]
            kwargs["tool_choice"] = {"type": tool_choice}  # "auto" | "none"; tools stay defined for tool history
        t0 = time.perf_counter()
        try:
            resp = _retry(lambda: self._client.messages.create(**kwargs))
        except Exception as exc:  # noqa: BLE001
            if "temperature" in kwargs and any(k in str(exc).lower() for k in ("temperature", "sampling")):
                kwargs.pop("temperature")
                self._drop_temperature = True
                resp = _retry(lambda: self._client.messages.create(**kwargs))
            else:
                raise
        latency = time.perf_counter() - t0
        text, calls = [], []
        for block in resp.content:
            if block.type == "text":
                text.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(block.id, block.name, dict(block.input)))
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return LLMResponse("\n".join(text), calls, usage, latency, resp,
                           stop_reason=getattr(resp, "stop_reason", None),
                           provider_content=[self._dump(b) for b in resp.content])


# ---------------------------------------------------------------------- OpenAI / compatible
class OpenAIClient:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 extra_params: dict | None = None) -> None:
        if not model:
            raise ValueError("agent.model must be set for the openai / openai_compatible provider")
        try:
            import openai
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install openai") from exc
        key = api_key or os.environ.get("OPENAI_API_KEY") or ("EMPTY" if base_url else None)
        self._client = openai.OpenAI(api_key=key, base_url=base_url)
        self._use_max_completion_tokens = False
        self._drop_temperature = False
        self.extra_params = dict(extra_params or {})
        self.model = model
        self.base_url = base_url
        self.name = f"openai:{model}" + (f"@{base_url}" if base_url else "")

    @staticmethod
    def _convert(system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                # Without tool calls the content must be a string: Ollama rejects null ("invalid message
                # content type: <nil>"), e.g. when a reasoning model spent max_tokens thinking and answered "".
                msg: dict = {"role": "assistant",
                             "content": m.get("content") or (None if m.get("tool_calls") else "")}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {"id": tc["id"], "type": "function",
                         "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])}}
                        for tc in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        return out

    def chat(self, system, messages, tools=None, temperature=None, max_tokens=8000, tool_choice="auto") -> LLMResponse:
        kwargs = dict(model=self.model, messages=self._convert(system, messages))
        if temperature is not None and not self._drop_temperature:
            kwargs["temperature"] = temperature
        kwargs["max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"] = max_tokens
        # Local OpenAI-compatible servers (Ollama, at least) ignore tool_choice, so "none" is enforced by
        # not offering the tools at all; earlier tool calls and results stay in the history.
        if tools and not (tool_choice == "none" and self.base_url):
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
            kwargs["tool_choice"] = tool_choice
        kwargs.update(self.extra_params)
        t0 = time.perf_counter()
        try:
            resp = _retry(lambda: self._client.chat.completions.create(**kwargs))
        except Exception as exc:  # noqa: BLE001
            # Some OpenAI models only accept max_completion_tokens and/or the default temperature.
            # Adapt once, remember it for later calls, and retry.
            msg = str(exc)
            changed = False
            if "max_tokens" in msg and "max_tokens" in kwargs:
                kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                self._use_max_completion_tokens = changed = True
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature")
                self._drop_temperature = changed = True
            if not changed:
                raise
            resp = _retry(lambda: self._client.chat.completions.create(**kwargs))
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparseable_arguments": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = {}
        if resp.usage is not None:
            usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
        return LLMResponse(msg.content or "", calls, usage, latency, resp,
                           stop_reason=getattr(resp.choices[0], "finish_reason", None))


# ---------------------------------------------------------------------- Scripted (offline)
STATE_BLOCK = re.compile(r"<state_json>(.*?)</state_json>", re.S)


class ScriptedClient:
    """Deterministic offline stand-in for an LLM.

    * With tools: first turn proposes a fixed family of candidate strategies and
      calls ``compare_strategies``; second turn picks the fastest and answers.
    * Without tools: answers with a rule-of-thumb one-stop plan.

    This gives the agent loop, tool plumbing, parsing and evaluation code a
    realistic workout in tests and demos. It is **not** a language model.
    """

    name = "scripted"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def chat(self, system, messages, tools=None, temperature=None, max_tokens=8000, tool_choice="auto") -> LLMResponse:
        state = self._state(messages)
        if tool_choice == "none":
            tools = None
        tool_results = [m for m in messages if m["role"] == "tool"]
        tool_names = {t["name"] for t in (tools or [])}
        if "compare_strategies" in tool_names and not tool_results:
            cands = self._candidates(state)
            call = ToolCall(f"call_{uuid.uuid4().hex[:8]}", "compare_strategies",
                            {"strategies": [{"name": n, "stops": s} for n, s in cands]})
            return LLMResponse("Evaluating a spread of 1- and 2-stop candidates.", [call], {}, 0.0)
        if tool_results:
            best = self._best_from_results(tool_results)
            if best is not None:
                return LLMResponse(self._final(best, "Picked the fastest simulated candidate."), [], {}, 0.0)
        return LLMResponse(self._final(self._rule_of_thumb(state), "Rule-of-thumb one-stop plan."), [], {}, 0.0)

    # --- helpers
    @staticmethod
    def _state(messages: list[dict]) -> dict:
        for m in messages:
            if m["role"] == "user":
                hit = STATE_BLOCK.search(m["content"])
                if hit:
                    return json.loads(hit.group(1))
        raise ValueError("ScriptedClient needs a <state_json> block in the first user message")

    @staticmethod
    def _candidates(s: dict) -> list[tuple[str, list[dict]]]:
        """12 candidates: 1-stop now / 20% / 40% into the window for each compound, two 2-stops, no stop.

        Including "pit next lap" matters: candidates only at fixed *fractions* of the remaining
        window keep sliding later under lap-by-lap replanning and the stop never happens.
        """
        L, N = s["current_lap"], s["total_laps"]
        lo, hi = L + 1, N - 1
        comps = s["available_compounds"]
        cands = []
        for frac in (0.0, 0.2, 0.4):
            p = int(round(lo + frac * (hi - lo)))
            for c in comps:
                cands.append((f"1-stop L{p} {c}", [{"lap": p, "compound": c}]))
        p1, p2 = int(round(lo + 0.1 * (hi - lo))), int(round(lo + 0.55 * (hi - lo)))
        hard_first = [c for c in ("HARD", "MEDIUM", "SOFT") if c in comps]
        if p2 > p1 and len(hard_first) >= 2:
            a, b = hard_first[0], hard_first[1]
            cands.append((f"2-stop L{p1}/L{p2} {a[0]}/{b[0]}", [{"lap": p1, "compound": a}, {"lap": p2, "compound": b}]))
            cands.append((f"2-stop L{p1}/L{p2} {b[0]}/{a[0]}", [{"lap": p1, "compound": b}, {"lap": p2, "compound": a}]))
        cands.append(("no stop", []))
        return cands[:12]

    @staticmethod
    def _best_from_results(tool_results: list[dict]):
        best, best_t = None, float("inf")
        for m in tool_results:
            try:
                data = json.loads(m["content"])
            except json.JSONDecodeError:
                continue
            for r in data.get("results", []):
                t = r.get("predicted_remaining_time_s")
                if r.get("valid") and t is not None and t < best_t:
                    best, best_t = r["strategy"], t
        return best

    @staticmethod
    def _rule_of_thumb(s: dict) -> list[dict]:
        L, N = s["current_lap"], s["total_laps"]
        if s["stops_made"] >= 1 and len(set(s["compounds_used"])) >= 2:
            return []
        p = max(L + 1, min(N - 1, N // 2))  # race midpoint (not of the remaining laps: that never arrives)
        others = [c for c in ("HARD", "MEDIUM", "SOFT") if c in s["available_compounds"] and c != s["compound"]]
        nxt = others[0] if others else s["compound"]
        return [{"lap": p, "compound": nxt}]

    @staticmethod
    def _final(plan: list[dict], why: str) -> str:
        first = plan[0] if plan else None
        ans = {
            "pit_lap": first["lap"] if first else None,
            "next_compound": first["compound"] if first else None,
            "plan": plan,
            "confidence": "medium",
            "rationale": why,
        }
        return "```json\n" + json.dumps(ans) + "\n```"


def make_client(agent_cfg: dict) -> ChatClient:
    provider = agent_cfg.get("provider", "scripted")
    model = agent_cfg.get("model")
    extra = agent_cfg.get("extra_params") or {}
    if provider == "anthropic":
        return AnthropicClient(model, extra_params=extra)
    if provider == "openai":
        return OpenAIClient(model, extra_params=extra)
    if provider == "openai_compatible":
        return OpenAIClient(model, base_url=agent_cfg.get("base_url"), extra_params=extra)
    if provider == "scripted":
        return ScriptedClient()
    raise ValueError(f"unknown provider {provider!r}")
