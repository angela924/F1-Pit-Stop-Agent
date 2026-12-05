"""Tyre-degradation / lap-time model.

Model (per compound c, driver d, race lap L, tyre age a = laps on the set incl. the current lap)::

    lap_time = base[c] + driver_offset[d] + lap_coef * L + lin[c] * a + quad[c] * a**2 + noise

* ``base[c]``     compound pace for the reference driver at lap 0, age 0
* ``lap_coef``    combined fuel-burn + track-evolution effect per race lap
                  (negative: the car gets faster as fuel burns)
* ``lin, quad``   degradation curve per compound (``quad = 0`` for the linear model)

Identification caveat: within one stint, race lap and tyre age increase
together, so ``lap_coef`` and ``lin[c]`` are only separated by variation
*across* stints (different drivers pitting on different laps, used sets).
If the fitted ``lap_coef`` is implausible, fix it from the literature
(``fuel_effect: 0.06`` in the config, i.e. ``lap_coef = -0.06``) and refit.

Everything the simulator needs is closed form: ``stint_time`` sums a whole
stint without looping over laps, which keeps the exhaustive optimizer fast.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TyreModel:
    base: dict[str, float]
    lin: dict[str, float]
    quad: dict[str, float]
    lap_coef: float
    driver_offset: dict[str, float] = field(default_factory=dict)
    residual_sd: float = float("nan")
    n_obs: dict[str, int] = field(default_factory=dict)
    std_err: dict[str, float] = field(default_factory=dict)
    r2: float = float("nan")
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ queries
    @property
    def compounds(self) -> list[str]:
        return list(self.base.keys())

    def offset(self, driver: str | None) -> float:
        if driver is None:
            return 0.0
        return float(self.driver_offset.get(str(driver), 0.0))

    def lap_time(self, lap, age, compound: str, driver: str | None = None):
        """Predicted lap time; ``lap`` and ``age`` may be scalars or arrays."""
        lap = np.asarray(lap, dtype=float)
        age = np.asarray(age, dtype=float)
        c = compound
        return (
            self.base[c]
            + self.offset(driver)
            + self.lap_coef * lap
            + self.lin[c] * age
            + self.quad[c] * age**2
        )

    def stint_time(self, compound: str, start_lap: int, start_age: int, n_laps: int, driver: str | None = None) -> float:
        """Total time of ``n_laps`` laps starting at race lap ``start_lap``.

        ``start_age`` is the tyre age on the *first* lap of the stint
        (1 for a fresh set, ``current_age + 1`` when continuing a stint).
        """
        n = int(n_laps)
        if n <= 0:
            return 0.0
        a0 = start_age - 1  # ages are a0+1 .. a0+n
        sum_lap = n * start_lap + n * (n - 1) / 2.0
        sum_age = n * a0 + n * (n + 1) / 2.0
        sum_age2 = n * a0**2 + a0 * n * (n + 1) + n * (n + 1) * (2 * n + 1) / 6.0
        c = compound
        return float(
            n * (self.base[c] + self.offset(driver))
            + self.lap_coef * sum_lap
            + self.lin[c] * sum_age
            + self.quad[c] * sum_age2
        )

    def degradation_table(self, compound: str, ages=(1, 5, 10, 15, 20, 25, 30, 35, 40)) -> list[tuple[int, float]]:
        """Seconds lost relative to a fresh tyre, at given ages (fuel/lap effect excluded)."""
        ref = self.lin[compound] * 1 + self.quad[compound] * 1
        return [(a, float(self.lin[compound] * a + self.quad[compound] * a**2 - ref)) for a in ages]

    def describe(self, compounds: list[str] | None = None) -> str:
        """Human-readable summary used in LLM prompts."""
        compounds = compounds or self.compounds
        ref = min(self.base[c] for c in compounds)
        lines = [
            f"Lap-time model (fitted on {sum(self.n_obs.values()) or 'n/a'} green laps, residual sd {self.residual_sd:.2f}s):",
            f"- Fuel/track effect: {self.lap_coef:+.3f} s per race lap",
        ]
        for c in compounds:
            deg = self.degradation_table(c, ages=(10, 20, 30))
            lines.append(
                f"- {c}: fresh-tyre pace {self.base[c] - ref:+.2f}s vs fastest compound; "
                f"time lost vs fresh after 10/20/30 laps: "
                + ", ".join(f"{d:.2f}s" for _, d in deg)
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {
            "base": self.base,
            "lin": self.lin,
            "quad": self.quad,
            "lap_coef": self.lap_coef,
            "driver_offset": self.driver_offset,
            "residual_sd": self.residual_sd,
            "n_obs": self.n_obs,
            "std_err": self.std_err,
            "r2": self.r2,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TyreModel":
        return cls(**d)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "TyreModel":
        with open(path) as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------- fitting
def fit_tyre_model(
    laps: pd.DataFrame,
    degradation: str = "quadratic",
    fuel_effect: float | str = "fit",
    driver_offsets: bool = True,
    compounds: list[str] | None = None,
    meta: dict | None = None,
) -> TyreModel:
    """Ordinary least squares fit of :class:`TyreModel` on *cleaned* laps.

    Parameters
    ----------
    laps
        Output of :func:`f1strat.data.cleaning.clean_for_fitting`.
    fuel_effect
        ``"fit"`` to estimate ``lap_coef`` or a positive number of seconds
        gained per lap from fuel burn (``lap_coef = -fuel_effect``).
    """
    df = laps.dropna(subset=["lap_time"]).copy()
    if compounds is None:
        compounds = sorted(df["compound"].unique())
    df = df[df["compound"].isin(compounds)]
    compounds = [c for c in compounds if (df["compound"] == c).sum() > 0]
    if not compounds:
        raise ValueError("no laps left to fit")

    y = df["lap_time"].to_numpy(float)
    age = df["tyre_age"].to_numpy(float)
    lap = df["lap"].to_numpy(float)

    cols: list[np.ndarray] = []
    names: list[str] = []
    for c in compounds:
        ind = (df["compound"] == c).to_numpy(float)
        cols += [ind, ind * age]
        names += [f"base:{c}", f"lin:{c}"]
        if degradation == "quadratic":
            cols.append(ind * age**2)
            names.append(f"quad:{c}")

    fixed_lap_coef = None
    if fuel_effect == "fit":
        cols.append(lap)
        names.append("lap_coef")
    else:
        fixed_lap_coef = -float(fuel_effect)
        y = y - fixed_lap_coef * lap

    drivers = sorted(df["driver"].unique())
    ref_driver = drivers[0] if drivers else None
    if driver_offsets and len(drivers) > 1:
        for d in drivers[1:]:
            cols.append((df["driver"] == d).to_numpy(float))
            names.append(f"drv:{d}")

    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    sigma2 = float(resid @ resid / dof)
    try:
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:  # pragma: no cover
        se = np.full(len(beta), np.nan)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")

    coef = dict(zip(names, beta))
    std_err = {k: float(v) for k, v in zip(names, se)}

    base = {c: float(coef[f"base:{c}"]) for c in compounds}
    lin = {c: float(coef[f"lin:{c}"]) for c in compounds}
    quad = {c: float(coef.get(f"quad:{c}", 0.0)) for c in compounds}
    lap_coef = float(coef["lap_coef"]) if fixed_lap_coef is None else fixed_lap_coef

    drv = {}
    if ref_driver is not None:
        drv[ref_driver] = 0.0
        for d in drivers[1:]:
            drv[d] = float(coef.get(f"drv:{d}", 0.0))
        # Re-centre driver offsets on the field median so `driver=None` means a median car.
        med = float(np.median(list(drv.values())))
        drv = {d: v - med for d, v in drv.items()}
        base = {c: v + med for c, v in base.items()}

    n_obs = {c: int((df["compound"] == c).sum()) for c in compounds}
    model_meta = {"degradation": degradation, "fuel_effect": fuel_effect, "ref_driver": ref_driver}
    model_meta.update(meta or {})
    return TyreModel(
        base=base,
        lin=lin,
        quad=quad,
        lap_coef=lap_coef,
        driver_offset=drv,
        residual_sd=float(np.sqrt(sigma2)),
        n_obs=n_obs,
        std_err=std_err,
        r2=r2,
        meta=model_meta,
    )
