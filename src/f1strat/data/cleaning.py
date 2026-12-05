"""Filtering laps for model fitting, and pit-loss estimation.

Only *representative racing laps* are used to fit the degradation model:
green-flag, dry compound, not lap 1, not an in-lap or out-lap, and not a
statistical outlier within its stint (traffic, mistakes, blue flags).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import DRY_COMPOUNDS, green_mask, is_green


def clean_for_fitting(
    laps: pd.DataFrame,
    drop_pit_in_out_laps: bool = True,
    drop_first_lap: bool = True,
    drop_non_green_laps: bool = True,
    outlier_iqr_k: float = 3.0,
    compounds: tuple[str, ...] = DRY_COMPOUNDS,
) -> pd.DataFrame:
    df = laps.dropna(subset=["lap_time"]).copy()
    df = df[df["compound"].isin(compounds)]
    df = df[df["tyre_age"] >= 1]
    if drop_first_lap:
        df = df[df["lap"] > 1]
    if drop_pit_in_out_laps:
        df = df[~df["pit_in"] & ~df["pit_out"]]
    if drop_non_green_laps:
        df = df[green_mask(df["track_status"])]
    if outlier_iqr_k is not None and len(df):
        def _keep(g: pd.DataFrame) -> pd.Series:
            q1, q3 = g["lap_time"].quantile([0.25, 0.75])
            iqr = q3 - q1
            hi = q3 + outlier_iqr_k * max(iqr, 0.2)
            lo = q1 - outlier_iqr_k * max(iqr, 0.2)
            return g["lap_time"].between(lo, hi)

        mask = df.groupby(["driver", "stint"], group_keys=False).apply(_keep, include_groups=False)
        df = df[mask.reindex(df.index).fillna(False).astype(bool)]
    return df.reset_index(drop=True)


def estimate_pit_loss(laps: pd.DataFrame, window: int = 5, min_stops: int = 3) -> dict:
    """Median time lost to a pit stop (in-lap + out-lap minus two reference laps).

    The reference pace is the median of the driver's green racing laps within
    ``window`` laps of the stop. Stops under SC/VSC are excluded because the
    loss is much smaller there. Returns ``{"pit_loss": float, "n": int, "samples": [...]}``.
    """
    samples = []
    for drv, g in laps.groupby("driver"):
        g = g.set_index("lap").sort_index()
        for lap_in in g.index[g["pit_in"]]:
            lap_out = lap_in + 1
            if lap_out not in g.index or not g.loc[lap_out, "pit_out"]:
                continue
            t_in, t_out = g.loc[lap_in, "lap_time"], g.loc[lap_out, "lap_time"]
            if np.isnan(t_in) or np.isnan(t_out):
                continue
            if not (is_green(g.loc[lap_in, "track_status"]) and is_green(g.loc[lap_out, "track_status"])):
                continue
            near = g.loc[(g.index >= lap_in - window) & (g.index <= lap_out + window)]
            ref = near[~near["pit_in"] & ~near["pit_out"] & green_mask(near["track_status"])]["lap_time"]
            if len(ref) < 3:
                continue
            samples.append(float(t_in + t_out - 2 * ref.median()))
    samples = [s for s in samples if 5.0 < s < 60.0]
    if len(samples) < min_stops:
        return {"pit_loss": float("nan"), "n": len(samples), "samples": samples}
    return {"pit_loss": float(np.median(samples)), "n": len(samples), "samples": samples}


def clean_race_drivers(laps: pd.DataFrame, meta: dict, min_laps_frac: float = 0.9) -> list[str]:
    """Drivers suitable for replay: completed most of the race on dry tyres."""
    total = meta.get("total_laps") or int(laps["lap"].max())
    out = []
    for drv, g in laps.groupby("driver"):
        if g["lap"].max() < min_laps_frac * total:
            continue
        if not g["compound"].isin(DRY_COMPOUNDS).all():
            continue
        out.append(str(drv))
    classified = meta.get("classified_drivers") or []
    if classified:
        out = [d for d in out if d in classified] or out
    return sorted(out)
