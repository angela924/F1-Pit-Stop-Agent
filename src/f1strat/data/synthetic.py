"""Synthetic race generator with known ground truth.

Used for (1) unit tests — the fitting code must recover the true parameters —
and (2) running the whole pipeline offline when FastF1/OpenF1 are unreachable.
Parameters are loosely Silverstone-like but are NOT calibrated to a real race;
never report synthetic results as findings about real F1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..model.tyre_model import TyreModel
from .schema import validate

DEFAULT_TRUTH = TyreModel(
    base={"SOFT": 90.0, "MEDIUM": 90.55, "HARD": 91.05},
    lin={"SOFT": 0.075, "MEDIUM": 0.045, "HARD": 0.030},
    quad={"SOFT": 0.0030, "MEDIUM": 0.0012, "HARD": 0.0005},
    lap_coef=-0.055,
    meta={"source": "synthetic-truth"},
)

STRATEGY_TEMPLATES = [
    # (compound sequence, approximate stop laps as fractions of race distance)
    (("MEDIUM", "HARD"), (0.42,)),
    (("MEDIUM", "HARD"), (0.50,)),
    (("SOFT", "HARD"), (0.30,)),
    (("HARD", "MEDIUM"), (0.60,)),
    (("SOFT", "MEDIUM", "HARD"), (0.25, 0.58)),
    (("MEDIUM", "HARD", "SOFT"), (0.35, 0.78)),
]


# Bahrain-2024-like: everyone starts on SOFT, nobody uses MEDIUM, mostly two stops.
BAHRAIN_LIKE_TEMPLATES = [
    (("SOFT", "HARD", "HARD"), (0.25, 0.60)),
    (("SOFT", "HARD", "HARD"), (0.30, 0.65)),
    (("SOFT", "HARD", "SOFT"), (0.28, 0.72)),
    (("SOFT", "HARD", "SOFT"), (0.22, 0.62)),
]


def generate_race(
    n_drivers: int = 20,
    total_laps: int = 52,
    truth: TyreModel = DEFAULT_TRUTH,
    pit_loss: float = 21.0,
    noise_sd: float = 0.30,
    traffic_prob: float = 0.03,
    driver_sd: float = 0.35,
    sc_laps: tuple[int, ...] = (),
    yellow_laps: tuple[int, ...] = (),
    templates: list | None = None,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict, dict]:
    """Return ``(laps, meta, truth_info)``.

    ``truth_info`` has the true model (with driver offsets filled in), pit loss
    and each driver's strategy, for tests.
    """
    rng = np.random.default_rng(seed)
    drivers = [f"D{i:02d}" for i in range(1, n_drivers + 1)]
    offsets = {d: float(rng.normal(0, driver_sd)) for d in drivers}
    offsets = {d: v - float(np.median(list(offsets.values()))) for d, v in offsets.items()}

    true_model = TyreModel(
        base=dict(truth.base), lin=dict(truth.lin), quad=dict(truth.quad),
        lap_coef=truth.lap_coef, driver_offset=offsets, meta={"source": "synthetic-truth"},
    )

    rows = []
    strategies = {}
    for d in drivers:
        pool = templates or STRATEGY_TEMPLATES
        seq, fracs = pool[rng.integers(len(pool))]
        stops = sorted(
            int(np.clip(round(f * total_laps + rng.integers(-3, 4)), 3, total_laps - 3)) for f in fracs
        )
        strategies[d] = list(zip(stops, seq[1:]))
        stint, compound, age = 1, seq[0], 0
        clock = 0.0
        stop_iter = iter(zip(stops, seq[1:]))
        next_stop = next(stop_iter, None)
        pit_out_next = False
        for lap in range(1, total_laps + 1):
            age += 1
            t = float(true_model.lap_time(lap, age, compound, d)) + rng.normal(0, noise_sd)
            if lap == 1:
                t += 4.0 + abs(rng.normal(0, 1.0))
            if rng.random() < traffic_prob:
                t += rng.uniform(1.0, 3.0)
            status = "1"
            if lap in sc_laps:
                t *= 1.35
                status = "4"
            elif lap in yellow_laps:
                t += 0.4
                status = "12"
            pit_out = pit_out_next
            pit_out_next = False
            if pit_out:
                t += 0.65 * pit_loss
            pit_in = next_stop is not None and lap == next_stop[0]
            if pit_in:
                t += 0.35 * pit_loss
            clock += t
            rows.append(
                dict(driver=d, lap=lap, lap_time=t, lap_end_time=clock, compound=compound, tyre_age=age,
                     stint=stint, pit_in=pit_in, pit_out=pit_out, track_status=status, position=np.nan)
            )
            if pit_in:
                compound = next_stop[1]
                stint += 1
                age = 0
                pit_out_next = True
                next_stop = next(stop_iter, None)

    laps = pd.DataFrame(rows)
    laps["position"] = laps.groupby("lap")["lap_end_time"].rank(method="first")
    meta = {
        "source": "synthetic",
        "year": 0,
        "event_name": "Synthetic GP",
        "total_laps": total_laps,
        "classified_drivers": drivers,
        "rainfall": False,
        "seed": seed,
    }
    truth_info = {"model": true_model, "pit_loss": pit_loss, "strategies": strategies}
    return validate(laps), meta, truth_info
