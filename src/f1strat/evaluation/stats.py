"""Statistical comparison of methods.

Decisions on consecutive laps of the same driver are strongly correlated, so
treating every decision as independent overstates significance. We therefore
use a *cluster* (block) bootstrap that resamples drivers (and seeds), and a
Wilcoxon signed-rank test on per-driver mean regrets.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats


def paired_frame(df: pd.DataFrame, a: str, b: str, metric: str = "regret") -> pd.DataFrame:
    keys = ["driver", "lap", "seed"]
    pa = df[df["method"] == a].set_index(keys)[metric]
    pb = df[df["method"] == b].set_index(keys)[metric]
    j = pd.concat([pa.rename("a"), pb.rename("b")], axis=1).dropna().reset_index()
    j["diff"] = j["a"] - j["b"]
    return j


def cluster_bootstrap_ci(j: pd.DataFrame, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0,
                         cluster: tuple[str, ...] = ("driver", "seed")) -> tuple[float, float, float]:
    """Mean of ``diff`` with a percentile CI from resampling whole clusters."""
    rng = np.random.default_rng(seed)
    groups = [g["diff"].to_numpy() for _, g in j.groupby(list(cluster))]
    if not groups:
        return np.nan, np.nan, np.nan
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(groups), size=(n_boot, len(groups)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(j["diff"].mean()), float(lo), float(hi)


def compare_methods(df: pd.DataFrame, methods: list[str] | None = None, metric: str = "regret",
                    n_boot: int = 5000) -> pd.DataFrame:
    methods = methods or sorted(df["method"].unique())
    rows = []
    for a, b in itertools.combinations(methods, 2):
        j = paired_frame(df, a, b, metric)
        if j.empty:
            continue
        mean, lo, hi = cluster_bootstrap_ci(j, n_boot=n_boot)
        per_cluster = j.groupby(["driver", "seed"])["diff"].mean()
        p_wil = np.nan
        if len(per_cluster) >= 5 and np.any(per_cluster != 0):
            p_wil = float(stats.wilcoxon(per_cluster, zero_method="zsplit").pvalue)
        rows.append({"method_a": a, "method_b": b, "n_pairs": len(j), "n_clusters": len(per_cluster),
                     f"mean_{metric}_a_minus_b": mean, "ci95_lo": lo, "ci95_hi": hi,
                     "wilcoxon_p_per_cluster": p_wil})
    return pd.DataFrame(rows)
