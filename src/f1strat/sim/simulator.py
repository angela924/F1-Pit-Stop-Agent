"""Deterministic race simulator for one car.

Given a :class:`RaceState` and a strategy, predicts the remaining race time:

    remaining_time = sum of predicted lap times (tyre model)
                   + pit_loss per stop
                   + pace_anchor * laps_remaining

The *pace anchor* calibrates the model to the specific car from its recent
green laps (median residual), so predicted times are in the right ballpark
even for a driver the model has no offset for. It is a constant per lap, so it
never changes which strategy is best — only the absolute prediction.

Scope (matches the proposal): dry race, no Safety Car / VSC / red flag, no
car-to-car interaction in the objective. Gaps are reported as context only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..model.tyre_model import TyreModel
from .state import RaceState
from .strategy import Stop, describe, make_strategy, strategy_to_list, validate_strategy


@dataclass
class SimResult:
    valid: bool
    errors: list[str]
    total_time: float
    stints: list[dict] = field(default_factory=list)
    n_stops: int = 0
    strategy: list[dict] = field(default_factory=list)
    description: str = ""

    def to_dict(self, round_to: int = 2) -> dict:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "predicted_remaining_time_s": None if not self.valid else round(self.total_time, round_to),
            "n_stops": self.n_stops,
            "strategy": self.strategy,
            "description": self.description,
            "stints": self.stints,
        }


class Simulator:
    def __init__(
        self,
        model: TyreModel,
        max_stint_laps: dict[str, int] | None = None,
        require_two_compounds: bool = True,
        use_pace_anchor: bool = True,
        new_tyre_age: int = 1,
    ) -> None:
        self.model = model
        self.max_stint_laps = dict(max_stint_laps or {})
        self.require_two_compounds = require_two_compounds
        self.use_pace_anchor = use_pace_anchor
        self.new_tyre_age = new_tyre_age

    # ------------------------------------------------------------------ helpers
    def pace_anchor(self, state: RaceState) -> float:
        """Per-lap offset of this car relative to the model's median car."""
        if not self.use_pace_anchor:
            return self.model.offset(state.driver)
        resid = []
        for r in state.recent_laps:
            c = str(r["compound"]).upper()
            if c not in self.model.base:
                continue
            pred = float(self.model.lap_time(r["lap"], r["tyre_age"], c, None))
            resid.append(float(r["lap_time"]) - pred)
        if not resid:
            return self.model.offset(state.driver)
        return float(np.clip(np.median(resid), -3.0, 3.0))

    def validate(self, state: RaceState, strategy: Sequence[Stop]) -> list[str]:
        errors = validate_strategy(state, strategy, self.max_stint_laps, self.require_two_compounds)
        for s in strategy:
            if s.compound not in self.model.base:
                errors.append(f"no tyre model for compound {s.compound}")
        if state.compound not in self.model.base:
            errors.append(f"no tyre model for current compound {state.compound}")
        return errors

    # ------------------------------------------------------------------ main API
    def simulate(self, state: RaceState, strategy, anchor: float | None = None) -> SimResult:
        strategy = make_strategy(strategy)
        errors = self.validate(state, strategy)
        desc = describe(strategy)
        if errors:
            return SimResult(False, errors, float("inf"), n_stops=len(strategy),
                             strategy=strategy_to_list(strategy), description=desc)
        anchor = self.pace_anchor(state) if anchor is None else anchor
        m = self.model
        stints = []
        total = 0.0

        # stint on the current set
        end = strategy[0].lap if strategy else state.total_laps
        n = end - state.current_lap
        t = m.stint_time(state.compound, state.current_lap + 1, state.tyre_age + 1, n) + anchor * n
        stints.append(self._stint_dict(state.compound, state.current_lap + 1, end, state.tyre_age + 1, t))
        total += t

        for i, s in enumerate(strategy):
            start = s.lap + 1
            end = strategy[i + 1].lap if i + 1 < len(strategy) else state.total_laps
            n = end - s.lap
            t = m.stint_time(s.compound, start, self.new_tyre_age, n) + anchor * n
            stints.append(self._stint_dict(s.compound, start, end, self.new_tyre_age, t))
            total += t + state.pit_loss

        return SimResult(True, [], float(total), stints, len(strategy), strategy_to_list(strategy), desc)

    def lap_by_lap(self, state: RaceState, strategy) -> list[dict]:
        """Per-lap predicted times (for plots and the demo)."""
        strategy = make_strategy(strategy)
        anchor = self.pace_anchor(state)
        out = []
        comp, age = state.compound, state.tyre_age
        stops = {s.lap: s.compound for s in strategy}
        for lap in range(state.current_lap + 1, state.total_laps + 1):
            age += 1
            t = float(self.model.lap_time(lap, age, comp)) + anchor
            pit = lap in stops
            out.append({"lap": lap, "compound": comp, "tyre_age": age, "lap_time": t,
                        "pit_in": pit, "pit_loss": state.pit_loss if pit else 0.0})
            if pit:
                comp, age = stops[lap], self.new_tyre_age - 1
        return out

    @staticmethod
    def _stint_dict(compound: str, start: int, end: int, start_age: int, t: float) -> dict:
        n = end - start + 1
        return {
            "compound": compound,
            "laps": f"{start}-{end}",
            "n_laps": int(n),
            "tyre_age_start_end": [int(start_age), int(start_age + n - 1)],
            "stint_time_s": round(float(t), 2),
            "avg_lap_s": round(float(t / n), 3) if n > 0 else None,
        }
