"""Offline tests of the FastF1 and OpenF1 loaders.

Both APIs are replaced by fakes that return data in the providers' real formats (built from a synthetic
race with known answers), so the conversion code is tested without network access. The real download
is covered by the opt-in test in ``test_real_data.py``.
"""

import sys
import types
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from f1strat.data import fastf1_loader, openf1_loader
from f1strat.data.synthetic import BAHRAIN_LIKE_TEMPLATES, generate_race


@pytest.fixture(scope="module")
def truth():
    laps, meta, _ = generate_race(n_drivers=6, total_laps=57, templates=BAHRAIN_LIKE_TEMPLATES,
                                  yellow_laps=(9,), sc_laps=(30,), seed=5)
    return laps


# ---------------------------------------------------------------------- FastF1
def _fastf1_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """The synthetic race in FastF1's ``session.laps`` format (timedeltas, NaT, float lap numbers)."""
    td = lambda s: pd.to_timedelta(s, unit="s")  # noqa: E731
    pit_in = laps["lap_end_time"].where(laps["pit_in"])
    pit_out = (laps["lap_end_time"] - laps["lap_time"]).where(laps["pit_out"])
    df = pd.DataFrame({
        "Driver": laps["driver"],
        "LapNumber": laps["lap"].astype(float),
        "LapTime": td(laps["lap_time"]),
        "Time": td(laps["lap_end_time"]),
        "Compound": laps["compound"],
        "TyreLife": laps["tyre_age"].astype(float),
        "Stint": laps["stint"].astype(float),
        "PitInTime": td(pit_in),
        "PitOutTime": td(pit_out),
        "TrackStatus": laps["track_status"],
        "Position": laps["position"],
    })
    junk = df.iloc[[0]].copy()
    junk["LapNumber"] = np.nan  # FastF1 occasionally has rows without a lap number
    return pd.concat([df, junk], ignore_index=True)


class _FakeSession:
    def __init__(self, laps, fail=False):
        self._laps, self._fail = laps, fail
        self.event = {"EventName": "Bahrain Grand Prix"}
        self.total_laps = 57
        drivers = sorted(laps["Driver"].dropna().unique())
        self.results = pd.DataFrame({"Abbreviation": drivers, "Status": ["Finished"] * (len(drivers) - 1) + ["+1 Lap"]})
        self.weather_data = pd.DataFrame({"Rainfall": [False, False]})

    def load(self, **kw):
        pass

    @property
    def laps(self):
        if self._fail:
            raise RuntimeError("DataNotLoadedError: The data you are trying to access has not been loaded yet.")
        return self._laps


def _install_fake_fastf1(monkeypatch, session):
    fake = types.ModuleType("fastf1")
    fake.Cache = types.SimpleNamespace(enable_cache=lambda path: None)
    fake.get_session = lambda year, circuit, kind: session
    monkeypatch.setitem(sys.modules, "fastf1", fake)


def test_fastf1_loader_roundtrip(monkeypatch, tmp_path, truth):
    _install_fake_fastf1(monkeypatch, _FakeSession(_fastf1_laps(truth)))
    laps, meta = fastf1_loader.load_race_fastf1(2024, "Bahrain", tmp_path)
    assert len(laps) == len(truth)                                  # junk row dropped
    pd.testing.assert_frame_equal(laps.drop(columns="position"), truth.drop(columns="position"),
                                  check_exact=False, atol=1e-6)
    assert meta["total_laps"] == 57 and meta["rainfall"] is False
    assert len(meta["classified_drivers"]) == 6                    # "+1 Lap" counts as classified


def test_fastf1_download_failure_is_explained(monkeypatch, tmp_path, truth):
    _install_fake_fastf1(monkeypatch, _FakeSession(_fastf1_laps(truth), fail=True))
    with pytest.raises(ConnectionError, match="internet"):
        fastf1_loader.load_race_fastf1(2024, "Bahrain", tmp_path)


def test_processed_cache_roundtrip(tmp_path, truth):
    meta = {"source": "fastf1", "year": 2024, "event_name": "x", "total_laps": 57, "np_value": np.int64(3)}
    fastf1_loader.save_processed(truth, meta, tmp_path, "t")
    laps2, meta2 = fastf1_loader.load_processed(tmp_path, "t")
    pd.testing.assert_frame_equal(laps2, truth, check_exact=False, atol=1e-6)
    assert meta2["np_value"] == 3


# ---------------------------------------------------------------------- OpenF1
def _openf1_responses(laps: pd.DataFrame) -> dict:
    t0 = datetime(2024, 3, 2, 15, 3, tzinfo=timezone.utc)
    nums = {d: 10 + i for i, d in enumerate(sorted(laps["driver"].unique()))}
    lap_rows = [{
        "driver_number": nums[r.driver], "lap_number": int(r.lap), "lap_duration": float(r.lap_time),
        "date_start": (t0 + timedelta(seconds=float(r.lap_end_time - r.lap_time))).isoformat(),
        "is_pit_out_lap": bool(r.pit_out),
    } for r in laps.itertuples()]
    stints = []
    for (d, st), g in laps.groupby(["driver", "stint"]):
        stints.append({"driver_number": nums[d], "stint_number": int(st), "lap_start": int(g["lap"].min()),
                       "lap_end": int(g["lap"].max()), "compound": g["compound"].iloc[0],
                       "tyre_age_at_start": int(g["tyre_age"].iloc[0]) - 1})
    pits = [{"driver_number": nums[r.driver], "lap_number": int(r.lap)} for r in laps[laps["pit_in"]].itertuples()]
    rc = [{"lap_number": 30, "message": "SAFETY CAR DEPLOYED"}, {"lap_number": 9, "message": "YELLOW IN TRACK SECTOR 4"},
          {"lap_number": 32, "message": "SAFETY CAR IN THIS LAP"}]
    drivers = [{"driver_number": n, "name_acronym": d} for d, n in nums.items()]
    return {"sessions": [{"session_key": 9472, "location": "Sakhir"}], "laps": lap_rows, "stints": stints,
            "pit": pits, "race_control": rc, "drivers": drivers}


def test_openf1_loader_matches_truth(monkeypatch, truth):
    resp = _openf1_responses(truth)
    monkeypatch.setattr(openf1_loader, "_get", lambda endpoint, params, **kw: resp[endpoint])
    laps, meta = openf1_loader.load_race_openf1(2024, "Sakhir")
    a = laps.set_index(["driver", "lap"]).sort_index()
    b = truth.set_index(["driver", "lap"]).sort_index()
    for col in ("compound", "tyre_age", "stint", "pit_in", "pit_out"):
        assert (a[col] == b[col]).all(), col
    np.testing.assert_allclose(a["lap_time"], b["lap_time"])
    np.testing.assert_allclose(a["lap_end_time"] - a["lap_end_time"].min(),
                               b["lap_end_time"] - b["lap_end_time"].min(), atol=1e-3)
    # SC lap flagged as neutralised; a local yellow is not treated as a Safety Car
    assert set(a.loc[a["track_status"] != "1"].index.get_level_values("lap")) == {30, 31, 32}
    assert meta["total_laps"] == 57 and meta["session_key"] == 9472


def test_openf1_missing_session(monkeypatch):
    monkeypatch.setattr(openf1_loader, "_get", lambda endpoint, params, **kw: [])
    with pytest.raises(LookupError):
        openf1_loader.load_race_openf1(2024, "Nowhere")


def test_openf1_vsc_and_unclosed_events():
    rc = pd.DataFrame({"lap_number": [5, 7, 20, 40], "message": [
        "VIRTUAL SAFETY CAR DEPLOYED", "VIRTUAL SAFETY CAR ENDING", "DRS ENABLED", "SAFETY CAR DEPLOYED"]})
    assert openf1_loader.neutralised_laps(rc) == {5, 6, 7, 40}
