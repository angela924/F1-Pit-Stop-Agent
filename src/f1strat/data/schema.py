"""Canonical lap table used everywhere downstream.

Every loader (FastF1, OpenF1, synthetic) returns a ``pandas.DataFrame`` with
exactly these columns, one row per (driver, lap):

==============  =======  ===========================================================
column          dtype    meaning
==============  =======  ===========================================================
driver          str      three-letter code (or number as string for OpenF1)
lap             int      lap number, 1-based
lap_time        float    lap time in seconds (NaN if missing)
lap_end_time    float    race-clock seconds at the end of the lap (NaN if missing)
compound        str      SOFT / MEDIUM / HARD / INTERMEDIATE / WET / UNKNOWN
tyre_age        int      laps on this set *including* the current lap (1 = first lap)
stint           int      stint number, 1-based
pit_in          bool     driver entered the pit lane at the end of this lap
pit_out         bool     driver left the pit lane at the start of this lap
track_status    str      "1" = green; anything else = SC/VSC/yellow/red involvement
position        float    running position at the end of the lap (NaN if unknown)
==============  =======  ===========================================================

Keeping one schema means the model, simulator and replay code never need to
know where the data came from.
"""

from __future__ import annotations

import pandas as pd

COLUMNS = [
    "driver",
    "lap",
    "lap_time",
    "lap_end_time",
    "compound",
    "tyre_age",
    "stint",
    "pit_in",
    "pit_out",
    "track_status",
    "position",
]

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check columns, coerce dtypes, sort. Raises ``ValueError`` on a bad table."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"lap table is missing columns: {missing}")
    out = df[COLUMNS].copy()
    out["driver"] = out["driver"].astype(str)
    out["lap"] = out["lap"].astype(int)
    out["lap_time"] = out["lap_time"].astype(float)
    out["lap_end_time"] = out["lap_end_time"].astype(float)
    out["compound"] = out["compound"].fillna("UNKNOWN").astype(str).str.upper()
    out["tyre_age"] = out["tyre_age"].fillna(-1).astype(int)
    out["stint"] = out["stint"].fillna(-1).astype(int)
    out["pit_in"] = out["pit_in"].fillna(False).astype(bool)
    out["pit_out"] = out["pit_out"].fillna(False).astype(bool)
    out["track_status"] = out["track_status"].fillna("1").astype(str)
    out["position"] = out["position"].astype(float)
    if out.duplicated(["driver", "lap"]).any():
        raise ValueError("duplicate (driver, lap) rows in lap table")
    return out.sort_values(["driver", "lap"]).reset_index(drop=True)


# FastF1 TrackStatus codes: 1 green, 2 yellow (local), 4 Safety Car, 5 red flag, 6 VSC deployed, 7 VSC ending.
NEUTRALISED_CODES = frozenset("4567")


def is_neutralised(track_status: str) -> bool:
    """True if a Safety Car, VSC or red flag affected the lap (out of the project's scope).

    Local yellows ('2') are NOT neutralisations: the race continues at racing speed, so such laps
    stay in the replay. They are still excluded from model fitting (``is_green``) because they are
    slower than representative laps.
    """
    return any(ch in NEUTRALISED_CODES for ch in str(track_status))


def neutralised_mask(track_status: pd.Series):
    return track_status.astype(str).map(is_neutralised).to_numpy(dtype=bool)


def is_green(track_status: str) -> bool:
    """Strictly green: FastF1 TrackStatus is a string of codes seen during the lap; '1' alone is green."""
    s = str(track_status)
    return all(ch == "1" for ch in s) if s else True


def green_mask(track_status: pd.Series):
    """Boolean numpy mask of green laps (safe on empty input, unlike ``Series.map``)."""
    return track_status.astype(str).map(is_green).to_numpy(dtype=bool)
