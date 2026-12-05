"""Strategy representation and rule validation.

A strategy for the remainder of the race is an ordered list of stops
``[(pit_lap, next_compound), ...]``; an empty list means "no more stops".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .state import RaceState

DRY = ("SOFT", "MEDIUM", "HARD")


@dataclass(frozen=True)
class Stop:
    lap: int
    compound: str

    def as_dict(self) -> dict:
        return {"lap": int(self.lap), "compound": self.compound}


Strategy = tuple[Stop, ...]


def make_strategy(stops: Iterable) -> Strategy:
    """Accept ``[(lap, compound)]``, ``[{"lap":..,"compound":..}]`` or ``[Stop]``."""
    out = []
    for s in stops:
        if isinstance(s, Stop):
            out.append(s)
        elif isinstance(s, dict):
            out.append(Stop(int(s["lap"]), str(s["compound"]).upper()))
        else:
            lap, comp = s
            out.append(Stop(int(lap), str(comp).upper()))
    return tuple(out)


def strategy_to_list(strategy: Sequence[Stop]) -> list[dict]:
    return [s.as_dict() for s in strategy]


def describe(strategy: Sequence[Stop]) -> str:
    if not strategy:
        return "no further stops"
    return " -> ".join(f"pit L{s.lap} for {s.compound}" for s in strategy)


def validate_strategy(
    state: RaceState,
    strategy: Sequence[Stop],
    max_stint_laps: dict[str, int] | None = None,
    require_two_compounds: bool = True,
) -> list[str]:
    """Return a list of rule violations (empty list = valid)."""
    errors: list[str] = []
    prev = state.current_lap
    for s in strategy:
        if s.compound not in state.available_compounds:
            errors.append(f"compound {s.compound} not available (available: {state.available_compounds})")
        if s.lap < state.earliest_pit_lap or s.lap > state.latest_pit_lap:
            errors.append(f"pit lap {s.lap} outside valid range {state.earliest_pit_lap}..{state.latest_pit_lap}")
        if s.lap <= prev:
            errors.append(f"pit laps must be strictly increasing (lap {s.lap} after {prev})")
        prev = s.lap

    if require_two_compounds:
        used = {c for c in state.compounds_used if c in DRY} | {s.compound for s in strategy if s.compound in DRY}
        if len(used) < 2:
            errors.append("dry-race rule: at least two different dry compounds must be used")

    if max_stint_laps and not errors:
        # current stint
        end = strategy[0].lap if strategy else state.total_laps
        final_age = state.tyre_age + (end - state.current_lap)
        limit0 = max(max_stint_laps.get(state.compound, 10**6), state.tyre_age + 1)
        if final_age > limit0:
            errors.append(f"current {state.compound} stint would reach {final_age} laps (limit {limit0})")
        for i, s in enumerate(strategy):
            end = strategy[i + 1].lap if i + 1 < len(strategy) else state.total_laps
            length = end - s.lap
            limit = max_stint_laps.get(s.compound, 10**6)
            if length > limit:
                errors.append(f"{s.compound} stint from lap {s.lap + 1} is {length} laps (limit {limit})")
    return errors
