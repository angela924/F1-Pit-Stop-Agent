"""Load a race from the OpenF1 REST API (https://openf1.org) into the canonical lap table.

OpenF1 is a fallback / cross-check for FastF1. Endpoints used:

* ``/sessions``      find the race ``session_key``
* ``/laps``          lap durations, pit-out flag, lap start timestamps
* ``/stints``        compound and tyre age at stint start
* ``/pit``           pit-lane entries (lap number)
* ``/race_control``  safety car / VSC / red flag messages (lap number)
* ``/drivers``       driver number -> acronym

Historical data is free without authentication; live data may require an
account, which the main experiments do not depend on.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from .schema import validate

BASE_URL = "https://api.openf1.org/v1"
NON_GREEN_KEYWORDS = ("SAFETY CAR", "VIRTUAL SAFETY CAR", "RED FLAG", "VSC")


def _get(endpoint: str, params: dict, retries: int = 3, timeout: float = 30.0) -> list[dict]:
    for attempt in range(retries):
        try:
            resp = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def find_race_session(year: int, circuit_short_name: str) -> dict:
    sessions = _get("sessions", {"year": year, "circuit_short_name": circuit_short_name, "session_name": "Race"})
    if not sessions:
        raise LookupError(f"no OpenF1 race session for {circuit_short_name} {year}")
    return sessions[0]


def neutralised_laps(rc: pd.DataFrame) -> set[int]:
    """Laps under SC / VSC / red flag from race-control messages.

    Messages only mark events ("SAFETY CAR DEPLOYED", "... IN THIS LAP", "VSC ENDING"), so every lap from a
    deployment up to its end message is flagged, not just the laps that carry a message.
    """
    if not len(rc) or "lap_number" not in rc:
        return set()
    rc = rc.dropna(subset=["lap_number"]).sort_values("lap_number", kind="stable")
    bad: set[int] = set()
    open_since: int | None = None
    for lap, text in zip(rc["lap_number"].astype(int), rc["message"].astype(str).str.upper()):
        if not any(k in text for k in NON_GREEN_KEYWORDS):
            continue
        bad.add(lap)
        if "DEPLOYED" in text or "RED FLAG" in text:
            open_since = lap if open_since is None else open_since
        elif any(k in text for k in ("IN THIS LAP", "ENDING", "WITHDRAWN")) and open_since is not None:
            bad.update(range(open_since, lap + 1))
            open_since = None
    if open_since is not None:  # never closed in the log: flag the deployment lap only
        bad.add(open_since)
    return bad


def load_race_openf1(year: int, circuit_short_name: str) -> tuple[pd.DataFrame, dict]:
    session = find_race_session(year, circuit_short_name)
    key = session["session_key"]

    laps = pd.DataFrame(_get("laps", {"session_key": key}))
    stints = pd.DataFrame(_get("stints", {"session_key": key}))
    pits = pd.DataFrame(_get("pit", {"session_key": key}))
    rc = pd.DataFrame(_get("race_control", {"session_key": key}))
    drivers = pd.DataFrame(_get("drivers", {"session_key": key}))

    acronym = dict(zip(drivers["driver_number"], drivers["name_acronym"])) if len(drivers) else {}

    laps = laps.rename(columns={"lap_number": "lap", "lap_duration": "lap_time"})
    laps["driver"] = laps["driver_number"].map(acronym).fillna(laps["driver_number"].astype(str))
    laps["date_start"] = pd.to_datetime(laps["date_start"], utc=True, errors="coerce", format="ISO8601")
    t0 = laps["date_start"].min()
    laps["lap_end_time"] = (laps["date_start"] - t0).dt.total_seconds() + laps["lap_time"]
    laps["pit_out"] = laps.get("is_pit_out_lap", False)

    # Compound / stint / tyre age from stints
    laps["compound"] = "UNKNOWN"
    laps["stint"] = -1
    laps["tyre_age"] = -1
    for _, s in stints.iterrows():
        m = (laps["driver_number"] == s["driver_number"]) & laps["lap"].between(s["lap_start"], s["lap_end"])
        laps.loc[m, "compound"] = str(s.get("compound") or "UNKNOWN").upper()
        laps.loc[m, "stint"] = int(s["stint_number"])
        age0 = int(s.get("tyre_age_at_start") or 0)
        laps.loc[m, "tyre_age"] = age0 + (laps.loc[m, "lap"] - int(s["lap_start"]) + 1)

    # Pit-in laps
    laps["pit_in"] = False
    if len(pits):
        pit_keys = set(zip(pits["driver_number"], pits["lap_number"]))
        laps["pit_in"] = [(d, l) in pit_keys for d, l in zip(laps["driver_number"], laps["lap"])]

    # Neutralised laps (applied to the whole field)
    bad_laps = neutralised_laps(rc)
    laps["track_status"] = np.where(laps["lap"].isin(bad_laps), "4", "1")

    # Running position from cumulative time ordering
    laps["position"] = laps.groupby("lap")["lap_end_time"].rank(method="first")

    meta = {
        "source": "openf1",
        "year": int(year),
        "event_name": str(session.get("location", circuit_short_name)),
        "total_laps": int(laps["lap"].max()),
        "classified_drivers": sorted(laps["driver"].unique().tolist()),
        "rainfall": False,
        "session_key": int(key),
    }
    return validate(laps), meta
