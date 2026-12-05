"""Load a race from FastF1 into the canonical lap table.

FastF1 downloads timing data from the official F1 live-timing archive and
caches it on disk, so the first call for a race takes a while and later calls
are fast. Requires ``pip install fastf1``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import validate


def _td_seconds(series: pd.Series) -> pd.Series:
    return series.dt.total_seconds()


def load_race_fastf1(year: int, circuit: str, cache_dir: str | Path = "data/cache") -> tuple[pd.DataFrame, dict]:
    """Return ``(laps, meta)`` for the race session of ``circuit`` in ``year``.

    ``meta`` holds ``total_laps``, ``event_name``, ``year`` and the list of
    classified drivers.
    """
    try:
        import fastf1
    except ImportError as exc:  # pragma: no cover - depends on optional dependency
        raise ImportError("FastF1 is not installed: pip install fastf1") from exc

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    session = fastf1.get_session(year, circuit, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    try:
        raw = session.laps
    except Exception as exc:  # FastF1 raises DataNotLoadedError when every download failed
        raise ConnectionError(
            f"FastF1 could not download timing data for {year} {circuit}. Since Oct 2026 the F1 timing archive "
            f"needs an F1 TV login (Access or higher): run `python -m fastf1 auth f1tv --authenticate` "
            f"(FastF1 >= 3.9), check your internet connection, then retry. "
            f"Free alternative: --source openf1 (OpenF1 circuit names, e.g. --circuit Sakhir for Bahrain)."
        ) from exc
    if raw is None or len(raw) == 0:
        raise ConnectionError(f"FastF1 returned no laps for {year} {circuit} — download failed or wrong event name")

    raw = raw[raw["LapNumber"].notna()]
    laps = pd.DataFrame(
        {
            "driver": raw["Driver"].astype(str),
            "lap": raw["LapNumber"].astype(int),
            "lap_time": _td_seconds(raw["LapTime"]),
            "lap_end_time": _td_seconds(raw["Time"]),
            "compound": raw["Compound"].fillna("UNKNOWN"),
            "tyre_age": raw["TyreLife"],
            "stint": raw["Stint"],
            "pit_in": raw["PitInTime"].notna(),
            "pit_out": raw["PitOutTime"].notna(),
            "track_status": raw["TrackStatus"].fillna("1"),
            "position": raw["Position"],
        }
    )
    # lap_end_time is FastF1 session time; only differences are used (gaps), so no re-zeroing needed.

    def _safe(fn, default):
        try:
            return fn()
        except Exception:  # FastF1 raises DataNotLoadedError for parts that failed to download
            return default

    total_laps = int(_safe(lambda: session.total_laps, 0) or laps["lap"].max())
    results = _safe(lambda: session.results, None)
    classified = []
    if results is not None and len(results) and "Status" in results:
        finished = results[results["Status"].astype(str).str.contains("Finished|Lap", regex=True, na=False)]
        classified = finished["Abbreviation"].astype(str).tolist()

    rainfall = False
    weather = _safe(lambda: session.weather_data, None)
    if weather is not None and "Rainfall" in weather:
        rainfall = bool(weather["Rainfall"].any())

    meta = {
        "source": "fastf1",
        "year": int(year),
        "event_name": str(session.event["EventName"]),
        "total_laps": total_laps,
        "classified_drivers": classified,
        "rainfall": rainfall,
    }
    return validate(laps), meta


def save_processed(laps: pd.DataFrame, meta: dict, out_dir: str | Path, tag: str) -> Path:
    """Write ``<tag>_laps.csv`` and ``<tag>_meta.json`` to ``out_dir``."""
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}_laps.csv"
    laps.to_csv(csv_path, index=False)
    with open(out_dir / f"{tag}_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    return csv_path


def load_processed(out_dir: str | Path, tag: str) -> tuple[pd.DataFrame, dict]:
    import json

    out_dir = Path(out_dir)
    laps = pd.read_csv(out_dir / f"{tag}_laps.csv", dtype={"driver": str, "track_status": str})
    with open(out_dir / f"{tag}_meta.json") as f:
        meta = json.load(f)
    return validate(laps), meta
