"""Simulator validation against real laps.

The optimizer is only a meaningful reference if the simulator predicts real
lap and race times reasonably well. Three checks:

1. ``leave_drivers_out_cv``  lap-time error on drivers the model never saw, vs. a
   no-degradation baseline (per-compound mean pace).
2. ``remaining_time_check``  from lap ``k`` of each driver's race, simulate the
   strategy the driver actually ran and compare with the actual remaining time.
3. cross-race: fit on one season's race and score another (``cross_race_error``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.schema import neutralised_mask
from ..model.tyre_model import TyreModel, fit_tyre_model
from ..sim.simulator import Simulator
from .replay import actual_future_strategy, build_state


def _errors(pred: np.ndarray, actual: np.ndarray) -> dict:
    e = pred - actual
    return {"mae_s": float(np.mean(np.abs(e))), "rmse_s": float(np.sqrt(np.mean(e**2))),
            "bias_s": float(np.mean(e)), "n": int(len(e))}


def leave_drivers_out_cv(clean: pd.DataFrame, fit_kwargs: dict, k: int = 5, seed: int = 0) -> pd.DataFrame:
    drivers = np.array(sorted(clean["driver"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(drivers)
    folds = np.array_split(drivers, min(k, len(drivers)))
    rows = []
    for i, test_drv in enumerate(folds):
        train = clean[~clean["driver"].isin(test_drv)]
        test = clean[clean["driver"].isin(test_drv)]
        if train.empty or test.empty:
            continue
        m = fit_tyre_model(train, **fit_kwargs)
        comps = [c for c in test["compound"].unique() if c in m.base]
        test = test[test["compound"].isin(comps)]
        y = test["lap_time"].to_numpy()
        pred = np.concatenate([m.lap_time(g["lap"], g["tyre_age"], c) for c, g in test.groupby("compound")])
        y = np.concatenate([g["lap_time"].to_numpy() for _, g in test.groupby("compound")])
        # driver pace unknown for held-out drivers: calibrate with each driver's own median residual
        # from their first 5 clean laps (what the pace anchor does online)
        resid_anchor = []
        for d, g in test.groupby("driver"):
            g = g.sort_values("lap")
            head = g.head(5)
            anchor = float(np.median(head["lap_time"] - np.concatenate(
                [m.lap_time(h["lap"], h["tyre_age"], c) for c, h in head.groupby("compound")]))) if len(head) else 0.0
            tail = g.iloc[5:]
            if tail.empty:
                continue
            p = np.array([float(m.lap_time(r.lap, r.tyre_age, r.compound)) for r in tail.itertuples()]) + anchor
            resid_anchor.append(pd.DataFrame({"pred": p, "y": tail["lap_time"].to_numpy()}))
        base_means = train.groupby("compound")["lap_time"].mean()
        pred_base = test["compound"].map(base_means).to_numpy()
        y_base = test["lap_time"].to_numpy()
        row = {"fold": i, "n_test_drivers": len(test_drv)}
        row.update({f"model_{k_}": v for k_, v in _errors(pred, y).items()})
        if resid_anchor:
            ra = pd.concat(resid_anchor)
            row.update({f"model_anchored_{k_}": v for k_, v in _errors(ra["pred"].to_numpy(), ra["y"].to_numpy()).items()})
        row.update({f"no_degradation_{k_}": v for k_, v in _errors(pred_base, y_base).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def remaining_time_check(laps: pd.DataFrame, drivers: list[str], sim: Simulator, total_laps: int,
                         pit_loss: float, compounds: list[str], from_laps=(5, 15, 25)) -> pd.DataFrame:
    """Predicted vs actual remaining race time when following the driver's real strategy.

    Only stretches without SC/VSC/red flag are scored (out of scope); local yellows are allowed.
    """
    sim_uncapped = Simulator(sim.model, {}, sim.require_two_compounds, sim.use_pace_anchor, sim.new_tyre_age)
    rows = []
    for d in drivers:
        mine = laps[laps["driver"] == d].set_index("lap").sort_index()
        for k in from_laps:
            if k >= total_laps or k not in mine.index:
                continue
            fut = mine.loc[k + 1 : total_laps]
            if len(fut) != total_laps - k or fut["lap_time"].isna().any():
                continue
            if neutralised_mask(fut["track_status"]).any():
                continue
            state = build_state(laps, d, k, total_laps, pit_loss, compounds)
            if state is None:
                continue
            r = sim_uncapped.simulate(state, actual_future_strategy(laps, d, k))
            if not r.valid:
                continue
            actual = float(fut["lap_time"].sum())
            rows.append({"driver": d, "from_lap": k, "laps_remaining": total_laps - k, "predicted_s": r.total_time,
                         "actual_s": actual, "error_s": r.total_time - actual,
                         "error_per_lap_s": (r.total_time - actual) / (total_laps - k)})
    return pd.DataFrame(rows)


def cross_race_error(model: TyreModel, other_clean: pd.DataFrame) -> dict:
    """Lap-time error of ``model`` on another race's clean laps, after removing the mean offset
    (track/weather/car-generation level shifts are expected; degradation shape is what transfers)."""
    df = other_clean[other_clean["compound"].isin(model.base.keys())]
    pred = np.array([float(model.lap_time(r.lap, r.tyre_age, r.compound)) for r in df.itertuples()])
    y = df["lap_time"].to_numpy()
    shift = float(np.median(y - pred))
    return {"level_shift_s": shift, **_errors(pred + shift, y)}
