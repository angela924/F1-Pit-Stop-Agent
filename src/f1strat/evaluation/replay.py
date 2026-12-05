"""Lap-by-lap replay of a historical race (open loop).

At each decision lap L the policy sees ONLY data up to and including lap L
(``build_state`` slices the lap table before building the state). The driver's
actual future is used only to score the team's real strategy.

Open-loop caveat: the race continues exactly as it happened, whatever the
policy recommends. Each decision is scored independently against the
simulator optimum *for that state*. Closed-loop evaluation is in
``closed_loop.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.schema import DRY_COMPOUNDS, green_mask, is_neutralised
from ..decision import Decision
from ..sim.optimizer import Optimizer
from ..sim.simulator import Simulator
from ..sim.state import RaceState
from ..sim.strategy import Stop, describe, strategy_to_list


def build_state(
    laps: pd.DataFrame,
    driver: str,
    lap: int,
    total_laps: int,
    pit_loss: float,
    compounds: list[str] = list(DRY_COMPOUNDS),
    race_name: str | None = None,
    n_recent: int = 5,
) -> RaceState | None:
    """State of ``driver`` at the end of ``lap`` using only laps <= ``lap``. ``None`` if not decidable."""
    past = laps[laps["lap"] <= lap]
    mine = past[past["driver"] == driver].sort_values("lap")
    if mine.empty or mine["lap"].iloc[-1] != lap:
        return None
    cur = mine.iloc[-1]
    if bool(cur["pit_in"]) or cur["compound"] not in compounds or int(cur["tyre_age"]) < 1:
        return None
    if lap >= total_laps:
        return None

    stint = int(cur["stint"])
    stint_laps = mine[(mine["stint"] == stint) & ~mine["pit_in"] & ~mine["pit_out"] & (mine["lap"] > 1)]
    stint_laps = stint_laps[green_mask(stint_laps["track_status"])].dropna(subset=["lap_time"])
    recent = [
        {"lap": int(r.lap), "lap_time": float(r.lap_time), "tyre_age": int(r.tyre_age), "compound": str(r.compound)}
        for r in stint_laps.tail(n_recent).itertuples()
    ]

    # Gaps from race clock at the end of this lap (cars on the same lap only)
    field = past[past["lap"] == lap].dropna(subset=["lap_end_time"]).sort_values("lap_end_time")
    gap_ahead = gap_behind = None
    gaps_behind: list[float] = []
    position = None
    if not field.empty and driver in set(field["driver"]):
        t_me = float(field.loc[field["driver"] == driver, "lap_end_time"].iloc[0])
        order = field["driver"].tolist()
        idx = order.index(driver)
        position = idx + 1
        times = field["lap_end_time"].to_numpy(float)
        if idx > 0:
            gap_ahead = round(t_me - times[idx - 1], 3)
        behind = times[idx + 1 :] - t_me
        gaps_behind = [round(float(g), 3) for g in behind]
        gap_behind = gaps_behind[0] if gaps_behind else None

    used = [c for c in mine["compound"].unique().tolist() if c in compounds]
    return RaceState(
        current_lap=int(lap),
        total_laps=int(total_laps),
        compound=str(cur["compound"]),
        tyre_age=int(cur["tyre_age"]),
        pit_loss=float(pit_loss),
        available_compounds=list(compounds),
        compounds_used=used,
        stops_made=int(mine["pit_in"].sum()),
        recent_laps=recent,
        position=position,
        gap_ahead=gap_ahead,
        gap_behind=gap_behind,
        gaps_behind=gaps_behind,
        driver=str(driver),
        race_name=race_name,
    )


def actual_future_strategy(laps: pd.DataFrame, driver: str, lap: int) -> tuple[Stop, ...]:
    """The stops the driver really made after ``lap`` (scoring only — uses future data)."""
    mine = laps[laps["driver"] == driver].set_index("lap").sort_index()
    stops = []
    for p in mine.index[(mine.index > lap) & mine["pit_in"].to_numpy()]:
        if p + 1 in mine.index:
            stops.append(Stop(int(p), str(mine.loc[p + 1, "compound"])))
    return tuple(stops)


def score_decision(dec: Decision, state: RaceState, sim: Simulator, opt: Optimizer, best_time: float,
                   invalid_penalty_s: float = 30.0) -> dict:
    """Regret of a decision vs the simulator optimum for the same state.

    Every decision gets a score, so a method cannot look good by failing often:

    * ``plan``                valid full plan -> its exact regret
    * ``repaired_next_stop``  plan invalid, but its next stop is feasible -> keep that stop, complete the
                              race optimally (exact; scores the committed next action only)
    * ``penalty``             no decision, or the next action itself is infeasible (e.g. "no more stops"
                              while the two-compound rule is unmet) -> ``invalid_penalty_s``
    """
    row: dict = {"ok": dec.ok, "plan_valid": False, "regret_plan": np.nan, "regret_next": np.nan,
                 "regret": float(invalid_penalty_s), "scoring": "penalty", "pred_time_plan": np.nan,
                 "plan_errors": ""}
    if not dec.ok:
        return row
    if dec.plan is not None:
        r = sim.simulate(state, dec.plan)
        row["plan_valid"] = r.valid
        row["plan_errors"] = "; ".join(r.errors)
        if r.valid:
            row["pred_time_plan"] = r.total_time
            row["regret_plan"] = r.total_time - best_time
    comp = opt.best_completion(state, dec.next_stop)
    if comp is not None:
        row["regret_next"] = comp.total_time - best_time
    if row["plan_valid"]:
        row["regret"], row["scoring"] = row["regret_plan"], "plan"
    elif not np.isnan(row["regret_next"]):
        row["regret"], row["scoring"] = row["regret_next"], "repaired_next_stop"
    return row


def replay_driver(
    laps: pd.DataFrame,
    driver: str,
    policies: list,
    sim: Simulator,
    opt: Optimizer,
    total_laps: int,
    pit_loss: float,
    compounds: list[str],
    start_lap: int = 3,
    stop_before_end: int = 3,
    every_n: int = 1,
    race_name: str | None = None,
    seed: int = 0,
    trace_path: Path | None = None,
    progress: bool = False,
    invalid_penalty_s: float = 30.0,
) -> pd.DataFrame:
    rows = []
    # Real teams sometimes exceed our stint caps; score their strategy without the caps.
    sim_uncapped = Simulator(sim.model, {}, sim.require_two_compounds, sim.use_pace_anchor, sim.new_tyre_age)
    for lap in range(start_lap, total_laps - stop_before_end + 1, every_n):
        lap_row = laps[(laps["driver"] == driver) & (laps["lap"] == lap)]
        if lap_row.empty or is_neutralised(lap_row["track_status"].iloc[0]):
            continue  # out of scope: SC / VSC / red flag laps (local yellows stay in)
        state = build_state(laps, driver, lap, total_laps, pit_loss, compounds, race_name)
        if state is None:
            continue
        best = opt.best(state)
        if best is None:
            continue
        actual = actual_future_strategy(laps, driver, lap)
        act = sim_uncapped.simulate(state, actual)
        base = {
            "driver": driver, "lap": lap, "seed": seed, "compound": state.compound, "tyre_age": state.tyre_age,
            "stops_made": state.stops_made, "best_time": best.total_time, "best_plan": describe(best.strategy),
            "best_next_lap": best.strategy[0].lap if best.strategy else np.nan,
            "best_next_compound": best.strategy[0].compound if best.strategy else "",
            "actual_plan": describe(actual),
            "regret_actual": act.total_time - best.total_time if act.valid else np.nan,
        }
        for pol in policies:
            dec = pol.decide(state)
            sc = score_decision(dec, state, sim, opt, best.total_time, invalid_penalty_s)
            rows.append({
                **base, "method": pol.name, **sc,
                "next_lap": dec.next_stop.lap if dec.next_stop else np.nan,
                "next_compound": dec.next_stop.compound if dec.next_stop else "",
                "plan": describe(dec.plan) if dec.plan is not None else "",
                "n_stops_plan": len(dec.plan) if dec.plan is not None else np.nan,
                "latency_s": dec.latency_s, "n_llm_calls": dec.n_llm_calls, "n_tool_calls": dec.n_tool_calls,
                "n_strategies_evaluated": dec.n_strategies_evaluated,
                "input_tokens": dec.input_tokens, "output_tokens": dec.output_tokens,
                "errors": "; ".join(dec.errors),
            })
            if trace_path is not None and dec.method != "optimizer":
                with open(trace_path, "a") as f:
                    f.write(json.dumps({"driver": driver, "lap": lap, "seed": seed, "state": state.to_dict(),
                                        "decision": dec.summary(), "raw_text": dec.raw_text,
                                        "tool_trace": dec.trace, "best_plan": strategy_to_list(best.strategy)},
                                       default=str) + "\n")
        if progress:
            print(f"  {driver} lap {lap}/{total_laps}", flush=True)
    return pd.DataFrame(rows)
