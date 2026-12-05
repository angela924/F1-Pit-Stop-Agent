"""Common output of every decision method (policy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .sim.state import RaceState
from .sim.strategy import Stop, describe, strategy_to_list


@dataclass
class Decision:
    method: str
    ok: bool                                  # produced a parseable decision
    plan: tuple[Stop, ...] | None = None      # full remaining plan (None if the method gave only the next stop)
    next_stop: Stop | None = None             # None = no more stops
    latency_s: float = 0.0
    n_llm_calls: int = 0
    n_tool_calls: int = 0
    n_strategies_evaluated: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    rationale: str = ""
    raw_text: str = ""
    errors: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "method": self.method,
            "ok": self.ok,
            "plan": strategy_to_list(self.plan) if self.plan is not None else None,
            "plan_description": describe(self.plan) if self.plan is not None else None,
            "next_stop": self.next_stop.as_dict() if self.next_stop else None,
            "latency_s": round(self.latency_s, 3),
            "n_llm_calls": self.n_llm_calls,
            "n_tool_calls": self.n_tool_calls,
            "n_strategies_evaluated": self.n_strategies_evaluated,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "rationale": self.rationale,
            "errors": self.errors,
        }


class Policy(Protocol):
    name: str

    def decide(self, state: RaceState) -> Decision: ...
