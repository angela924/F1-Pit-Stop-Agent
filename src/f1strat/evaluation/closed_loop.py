"""Closed-loop simulated races.

Unlike the open-loop replay, the policy's own decisions change the race: when
it pits, the car really pits, and later states reflect that. Each method races
the same car with the same lap-time noise sequence (common random numbers), so
differences in final time are due to decisions only.

``true_model`` drives the race; policies plan with the environment's
(fitted) model. With synthetic data the true model is the generator's ground
truth, so this also measures the cost of model error. On real data you can
stress-test with ``deg_scale`` (e.g. 1.2 = tyres degrade 20 % faster than the
policies' model believes).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..model.tyre_model import TyreModel
from ..sim.state import RaceState
from ..sim.strategy import DRY, Stop, describe


@dataclass
class ClosedLoopResult:
    method: str
    seed: int
    total_time: float
    stops: list[Stop]
    rule_violation: bool
    n_decisions: int
    n_failed_decisions: int
    mean_latency_s: float
    lap_times: list[float] = field(default_factory=list)

    def row(self) -> dict:
        return {
            "method": self.method, "seed": self.seed, "total_time": self.total_time,
            "strategy": describe(tuple(self.stops)), "n_stops": len(self.stops),
            "rule_violation": self.rule_violation, "n_decisions": self.n_decisions,
            "n_failed_decisions": self.n_failed_decisions, "mean_latency_s": self.mean_latency_s,
        }


def scaled_model(model: TyreModel, deg_scale: float = 1.0) -> TyreModel:
    m = copy.deepcopy(model)
    m.lin = {c: v * deg_scale for c, v in m.lin.items()}
    m.quad = {c: v * deg_scale for c, v in m.quad.items()}
    return m


def run_closed_loop(
    policy,
    start_state: RaceState,
    true_model: TyreModel,
    pit_loss_true: float,
    noise_sd: float = 0.25,
    seed: int = 0,
    every_n: int = 1,
    driver_offset_true: float = 0.0,
    require_two_compounds: bool = True,
) -> ClosedLoopResult:
    N = start_state.total_laps
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, noise_sd, size=N + 2)  # same sequence for every method with this seed

    state = copy.deepcopy(start_state)
    plan: tuple[Stop, ...] = ()
    total, stops, lap_times = 0.0, [], []
    n_dec = n_fail = 0
    latencies = []
    for L in range(start_state.current_lap, N):
        if (L - start_state.current_lap) % every_n == 0:
            dec = policy.decide(state)
            n_dec += 1
            latencies.append(dec.latency_s)
            if dec.ok:
                plan = dec.plan if dec.plan is not None else ((dec.next_stop,) if dec.next_stop else ())
            else:
                n_fail += 1  # keep following the previous plan
        plan = tuple(s for s in plan if s.lap > L)  # drop stale stops
        pit_now = bool(plan) and plan[0].lap == L + 1 and L + 1 < N

        lap = L + 1
        age = state.tyre_age + 1
        t = float(true_model.lap_time(lap, age, state.compound)) + driver_offset_true + noise[lap]
        if pit_now:
            t += pit_loss_true
        total += t
        lap_times.append(t)

        recent = list(state.recent_laps)
        if not pit_now and age > 1:  # in-laps and out-laps are not representative
            recent = (recent + [{"lap": lap, "lap_time": t, "tyre_age": age, "compound": state.compound}])[-5:]
        if pit_now:
            new_c = plan[0].compound
            stops.append(plan[0])
            plan = plan[1:]
            used = list(dict.fromkeys(state.compounds_used + [new_c]))
            if lap >= N:
                break
            state = RaceState(lap, N, new_c, 0, state.pit_loss, state.available_compounds, used,
                              state.stops_made + 1, [], driver=state.driver, race_name=state.race_name)
        elif lap < N:
            state = RaceState(lap, N, state.compound, age, state.pit_loss, state.available_compounds,
                              state.compounds_used, state.stops_made, recent, driver=state.driver,
                              race_name=state.race_name)

    used_dry = {c for c in start_state.compounds_used if c in DRY} | {s.compound for s in stops if s.compound in DRY}
    violation = require_two_compounds and len(used_dry) < 2
    return ClosedLoopResult(policy.name, seed, total, stops, violation, n_dec, n_fail,
                            float(np.mean(latencies)) if latencies else 0.0, lap_times)
