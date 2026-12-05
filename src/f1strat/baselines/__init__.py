"""Comparison methods: direct LLM (no tools), numerical optimizer (reference), rule-of-thumb heuristic."""

from __future__ import annotations

import time

from ..agent.llm_clients import ChatClient
from ..agent.parsing import parse_decision
from ..agent.prompts import DIRECT_SYSTEM, REPAIR_PROMPT, user_prompt
from ..decision import Decision
from ..sim.optimizer import Optimizer
from ..sim.simulator import Simulator
from ..sim.state import RaceState
from ..sim.strategy import DRY, Stop


class DirectLLMPolicy:
    """Method 1: the LLM sees the race state (and optionally the tyre-model summary) but has no tools.

    ``context="state_and_model"`` gives it the same numbers the simulator uses, so a gap to the
    agent reflects the value of *computation*, not of hidden information. ``state_only`` is an
    ablation that also removes the model numbers.
    """

    def __init__(self, client: ChatClient, simulator: Simulator, context: str = "state_and_model",
                 temperature: float | None = None, max_tokens: int = 8000) -> None:
        if context not in ("state_only", "state_and_model"):
            raise ValueError("context must be state_only or state_and_model")
        self.client = client
        self.simulator = simulator
        self.context = context
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = f"direct_llm[{context}]"

    def _call(self, dec: Decision, messages: list[dict]):
        resp = self.client.chat(DIRECT_SYSTEM, messages, None, self.temperature, self.max_tokens)
        dec.n_llm_calls += 1
        dec.input_tokens += int(resp.usage.get("input_tokens", 0) or 0)
        dec.output_tokens += int(resp.usage.get("output_tokens", 0) or 0)
        if resp.stop_reason in ("max_tokens", "length"):
            dec.errors.append("output truncated at max_tokens (raise agent.max_tokens)")
        return resp

    def decide(self, state: RaceState) -> Decision:
        summary = self.simulator.model.describe(state.available_compounds) if self.context == "state_and_model" else None
        stint_limits = self.simulator.max_stint_laps if self.context == "state_and_model" else None
        messages = [{"role": "user", "content": user_prompt(state, summary, stint_limits)}]
        dec = Decision(method=self.name, ok=False)
        t0 = time.perf_counter()
        try:
            resp = self._call(dec, messages)
            text = resp.text
            parsed = parse_decision(text)
            if not parsed.ok:
                messages += [{"role": "assistant", "content": text}, {"role": "user", "content": REPAIR_PROMPT}]
                resp = self._call(dec, messages)
                text = resp.text
                parsed = parse_decision(text)
        except Exception as exc:  # noqa: BLE001
            dec.errors.append(f"{type(exc).__name__}: {exc}")
            dec.latency_s = time.perf_counter() - t0
            return dec
        dec.latency_s = time.perf_counter() - t0
        dec.raw_text = text
        dec.errors += parsed.errors
        if parsed.ok:
            dec.ok, dec.plan, dec.next_stop, dec.rationale = True, parsed.plan, parsed.next_stop, parsed.rationale
        return dec


class OptimizerPolicy:
    """Method 2 (reference): exhaustive search in the simulator."""

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer
        self.name = "optimizer"

    def decide(self, state: RaceState) -> Decision:
        t0 = time.perf_counter()
        best = self.optimizer.best(state)
        dec = Decision(method=self.name, ok=best is not None, latency_s=time.perf_counter() - t0)
        if best is not None:
            dec.plan = best.strategy
            dec.next_stop = best.strategy[0] if best.strategy else None
            dec.rationale = f"Exhaustive search; predicted remaining time {best.total_time:.2f}s."
        else:
            dec.errors.append("no valid strategy found")
        return dec


class HeuristicPolicy:
    """Extra baseline: a fixed rule of thumb with no model access.

    Pit when the current set reaches ~75% of its maximum stint length, then fit the hardest
    compound that satisfies the two-compound rule and can reach the flag (add one more stop
    otherwise). Gives the LLM methods a floor that is not just "random".
    """

    def __init__(self, max_stint_laps: dict[str, int], wear_fraction: float = 0.75,
                 require_two_compounds: bool = True) -> None:
        self.max_stint = max_stint_laps
        self.frac = wear_fraction
        self.require_two = require_two_compounds
        self.name = "heuristic"

    def decide(self, state: RaceState) -> Decision:
        t0 = time.perf_counter()
        L, N = state.current_lap, state.total_laps
        used_dry = {c for c in state.compounds_used if c in DRY}
        hardest_first = [c for c in ("HARD", "MEDIUM", "SOFT") if c in state.available_compounds]
        cur_limit = self.max_stint.get(state.compound, 40)
        laps_left_on_set = int(self.frac * cur_limit) - state.tyre_age

        need_new_compound = self.require_two and len(used_dry) < 2
        plan: list[Stop] = []
        if not need_new_compound and state.tyre_age + (N - L) <= cur_limit:
            plan = []  # can reach the end on this set
        else:
            p = min(max(L + 1, L + laps_left_on_set), N - 1)
            remaining = N - p
            choices = [c for c in hardest_first if not need_new_compound or c not in used_dry] or hardest_first
            nxt = next((c for c in choices if self.max_stint.get(c, 99) >= remaining), choices[0])
            plan.append(Stop(p, nxt))
            if self.max_stint.get(nxt, 99) < remaining:
                p2 = min(N - 1, p + int(self.frac * self.max_stint.get(nxt, 30)))
                alt = [c for c in hardest_first if c != nxt] or [nxt]
                plan.append(Stop(p2, alt[0]))
        dec = Decision(method=self.name, ok=True, plan=tuple(plan), next_stop=plan[0] if plan else None,
                       latency_s=time.perf_counter() - t0, rationale="Rule of thumb: pit at ~75% of max stint.")
        return dec
