"""The tool-augmented LLM agent (method 3)."""

from __future__ import annotations

import time

from ..decision import Decision
from ..sim.optimizer import Optimizer
from ..sim.simulator import Simulator
from ..sim.state import RaceState
from .llm_clients import ChatClient
from .parsing import parse_decision
from .prompts import AGENT_SYSTEM, BUDGET_EXHAUSTED_PROMPT, REPAIR_PROMPT, user_prompt
from .tools import ToolBox


class ToolAugmentedAgent:
    """LLM that decides which strategies to simulate, calls the simulator, and recommends a plan.

    The loop is provider-agnostic: any :class:`ChatClient` works.
    """

    def __init__(
        self,
        client: ChatClient,
        simulator: Simulator,
        optimizer: Optimizer,
        max_tool_calls: int = 8,
        temperature: float | None = None,
        max_tokens: int = 8000,
        expose_optimizer: bool = False,
        include_model_summary: bool = False,
        informative_tool_errors: bool = False,
    ) -> None:
        self.client = client
        self.simulator = simulator
        self.optimizer = optimizer
        self.max_tool_calls = max_tool_calls
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.expose_optimizer = expose_optimizer
        self.include_model_summary = include_model_summary
        self.informative_tool_errors = informative_tool_errors
        self.name = "llm_agent" + ("+optimizer_tool" if expose_optimizer else "")

    def decide(self, state: RaceState) -> Decision:
        box = ToolBox(self.simulator, self.optimizer, state, self.expose_optimizer,
                      informative_errors=self.informative_tool_errors)
        tools = box.specs()
        summary = self.simulator.model.describe(state.available_compounds) if self.include_model_summary else None
        messages: list[dict] = [{"role": "user", "content": user_prompt(state, summary, self.simulator.max_stint_laps)}]
        dec = Decision(method=self.name, ok=False)
        t0 = time.perf_counter()
        text = ""
        try:
            while True:
                allow_tools = box.n_calls < self.max_tool_calls
                resp = self.client.chat(AGENT_SYSTEM, messages, tools, self.temperature, self.max_tokens,
                                        tool_choice="auto" if allow_tools else "none")
                self._account(dec, resp)
                if resp.tool_calls and allow_tools:
                    messages.append({"role": "assistant", "content": resp.text,
                                     "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments}
                                                    for c in resp.tool_calls],
                                     "provider_content": resp.provider_content,
                                     "provider": self.client.name.split(":")[0]})
                    for c in resp.tool_calls:
                        out = box.execute(c.name, c.arguments)
                        messages.append({"role": "tool", "tool_call_id": c.id, "name": c.name, "content": out})
                    if box.n_calls >= self.max_tool_calls:
                        messages.append({"role": "user", "content": BUDGET_EXHAUSTED_PROMPT})
                    continue
                text = resp.text
                parsed = parse_decision(text)
                if not parsed.ok:
                    messages += [{"role": "assistant", "content": text}, {"role": "user", "content": REPAIR_PROMPT}]
                    resp = self.client.chat(AGENT_SYSTEM, messages, tools, self.temperature, self.max_tokens,
                                            tool_choice="none")
                    self._account(dec, resp)
                    text = resp.text
                    parsed = parse_decision(text)
                break
        except Exception as exc:  # noqa: BLE001 - a failed API call is a recorded failure, not a crash
            dec.errors.append(f"{type(exc).__name__}: {exc}")
            parsed = None
        dec.latency_s = time.perf_counter() - t0
        dec.raw_text = text
        dec.n_tool_calls = box.n_calls
        dec.n_strategies_evaluated = box.n_strategies_evaluated
        dec.trace = box.log
        if parsed is not None and parsed.ok:
            dec.ok = True
            dec.plan = parsed.plan
            dec.next_stop = parsed.next_stop
            dec.rationale = parsed.rationale
            dec.errors += parsed.errors
        elif parsed is not None:
            dec.errors += parsed.errors
        return dec

    @staticmethod
    def _account(dec: Decision, resp) -> None:
        if resp.stop_reason in ("max_tokens", "length"):
            dec.errors.append("output truncated at max_tokens (raise agent.max_tokens)")
        dec.n_llm_calls += 1
        dec.input_tokens += int(resp.usage.get("input_tokens", 0) or 0)
        dec.output_tokens += int(resp.usage.get("output_tokens", 0) or 0)
