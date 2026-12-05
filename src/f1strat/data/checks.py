"""Race suitability checks, shared by ``f1strat fetch``, ``f1strat doctor`` and the real-data tests.

The project's scenario is a dry race without Safety Car / VSC / red flag. ``race_report`` measures the
properties that decide whether a race fits; ``race_issues`` turns them into human-readable problems.
"""

from __future__ import annotations

import pandas as pd

from .cleaning import clean_race_drivers
from .schema import DRY_COMPOUNDS, green_mask, neutralised_mask


def race_report(laps: pd.DataFrame, meta: dict) -> dict:
    wet = laps[~laps["compound"].isin(DRY_COMPOUNDS) & (laps["compound"] != "UNKNOWN")]
    neutral = sorted(int(x) for x in laps.loc[neutralised_mask(laps["track_status"]), "lap"].unique())
    yellow = sorted(set(int(x) for x in laps.loc[~green_mask(laps["track_status"]), "lap"].unique()) - set(neutral))
    stints = laps.groupby(["driver", "stint"]).agg(compound=("compound", "first"), length=("lap", "size"))
    per_compound = stints.groupby("compound")["length"].agg(["size", "max"])
    return {
        "event": meta.get("event_name"),
        "year": meta.get("year"),
        "source": meta.get("source"),
        "total_laps": int(meta.get("total_laps") or laps["lap"].max()),
        "n_drivers": int(laps["driver"].nunique()),
        "n_usable_drivers": len(clean_race_drivers(laps, meta)),
        "laps_per_compound": {str(k): int(v) for k, v in laps.groupby("compound").size().items()},
        "stints_per_compound": {str(k): int(v) for k, v in per_compound["size"].items()},
        "longest_stint_per_compound": {str(k): int(v) for k, v in per_compound["max"].items()},
        "neutralised_laps": neutral,
        "yellow_only_laps": yellow,
        "wet_laps": int(len(wet)),
        "rainfall": bool(meta.get("rainfall", False)),
        "missing_lap_time_share": float(laps["lap_time"].isna().mean()),
    }


def race_issues(rep: dict, min_usable_drivers: int = 10) -> list[str]:
    issues = []
    if rep["rainfall"] or rep["wet_laps"]:
        issues.append(f"not a dry race: rainfall={rep['rainfall']}, {rep['wet_laps']} laps on wet/intermediate tyres")
    if rep["neutralised_laps"]:
        issues.append(f"{len(rep['neutralised_laps'])} laps under SC/VSC/red flag: {rep['neutralised_laps']} "
                      "(they are skipped, but strategy around them is out of scope)")
    if rep["n_usable_drivers"] < min_usable_drivers:
        issues.append(f"only {rep['n_usable_drivers']} drivers usable for replay (< {min_usable_drivers})")
    if rep["missing_lap_time_share"] > 0.05:
        issues.append(f"{rep['missing_lap_time_share']:.0%} of lap times missing")
    return issues


def format_report(rep: dict) -> str:
    lines = [
        f"{rep['event']} {rep['year']} ({rep['source']}): {rep['total_laps']} laps, {rep['n_drivers']} drivers "
        f"({rep['n_usable_drivers']} usable for replay)",
        f"Laps per compound: {rep['laps_per_compound']}",
        f"Stints per compound: {rep['stints_per_compound']}; longest stint: {rep['longest_stint_per_compound']}",
        f"SC / VSC / red-flag laps (skipped in replay): {rep['neutralised_laps'] or 'none'}",
        f"Local-yellow-only laps (kept in replay, dropped from fitting): {rep['yellow_only_laps'] or 'none'}",
        f"Wet-tyre laps: {rep['wet_laps']}; rainfall recorded: {rep['rainfall']}; "
        f"missing lap times: {rep['missing_lap_time_share']:.1%}",
    ]
    return "\n".join(lines)
