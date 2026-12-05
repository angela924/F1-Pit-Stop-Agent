"""Data loading: FastF1, OpenF1, synthetic; all return the canonical lap table (see ``schema``)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import COLUMNS, DRY_COMPOUNDS, validate  # noqa: F401


def race_tag(cfg: dict) -> str:
    r = cfg["race"]
    src = cfg["data"]["source"]
    if src == "synthetic":
        return f"synthetic_s{cfg['data'].get('synthetic_seed', 0)}"
    return f"{src}_{r['year']}_{str(r['circuit']).replace(' ', '_').lower()}"


def load_race(cfg: dict, use_cache: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load the race named in ``cfg`` from processed cache or from its source."""
    from .fastf1_loader import load_processed, save_processed

    tag = race_tag(cfg)
    processed = Path(cfg["data"]["processed_dir"])
    if use_cache and (processed / f"{tag}_laps.csv").exists():
        return load_processed(processed, tag)

    src = cfg["data"]["source"]
    if src == "fastf1":
        from .fastf1_loader import load_race_fastf1

        laps, meta = load_race_fastf1(cfg["race"]["year"], cfg["race"]["circuit"], cfg["data"]["cache_dir"])
    elif src == "openf1":
        from .openf1_loader import load_race_openf1

        laps, meta = load_race_openf1(cfg["race"]["year"], cfg["race"]["circuit"])
    elif src == "synthetic":
        from .synthetic import generate_race

        laps, meta, _ = generate_race(seed=int(cfg["data"].get("synthetic_seed", 0)))
    else:
        raise ValueError(f"unknown data source {src!r}")
    save_processed(laps, meta, processed, tag)
    return laps, meta
