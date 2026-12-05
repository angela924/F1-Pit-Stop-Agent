"""Aggregate metrics over replay decisions.

Primary   regret (s): predicted remaining time of the method's strategy minus the simulator optimum,
          for the same state. 0 = matches the optimizer. Every decision is scored (see
          ``replay.score_decision``): invalid plans are repaired from their next stop when possible, otherwise
          they receive ``evaluation.invalid_penalty_s``. Always report ``penalised_rate`` and
          ``mean_regret_unpenalised_s`` next to the mean, so the penalty's influence is visible.
Support   consistency: how much the recommended next pit lap / compound changes between consecutive
          decision laps when nothing material happened (no stop in between).
          latency: wall-clock seconds per decision.
Also      validity: share of decisions that parsed and obeyed the rules; exact-match rate with the optimizer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def consistency_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (method, driver, seed): changes between consecutive decisions within the same stint."""
    rows = []
    for (method, driver, seed), g in df.sort_values("lap").groupby(["method", "driver", "seed"]):
        g = g.reset_index(drop=True)
        d_lap, flips, n = [], 0, 0
        for i in range(1, len(g)):
            a, b = g.iloc[i - 1], g.iloc[i]
            if a["stops_made"] != b["stops_made"]:
                continue  # a stop happened in between; a new recommendation is expected
            if pd.notna(a["next_lap"]) and a["next_lap"] <= b["lap"]:
                continue  # the earlier recommendation has already expired
            n += 1
            if pd.notna(a["next_lap"]) and pd.notna(b["next_lap"]):
                d_lap.append(abs(b["next_lap"] - a["next_lap"]))
            elif pd.isna(a["next_lap"]) != pd.isna(b["next_lap"]):
                flips += 1  # switched between "stop" and "no more stops"
            if a["next_compound"] != b["next_compound"]:
                flips += 1 if pd.notna(a["next_lap"]) and pd.notna(b["next_lap"]) else 0
        rows.append({
            "method": method, "driver": driver, "seed": seed, "n_pairs": n,
            "mean_abs_change_pit_lap": float(np.mean(d_lap)) if d_lap else np.nan,
            "flip_rate": flips / n if n else np.nan,
        })
    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    cons = consistency_table(df).groupby("method")[["mean_abs_change_pit_lap", "flip_rate"]].mean()
    g = df.groupby("method")
    out = pd.DataFrame({
        "n_decisions": g.size(),
        "valid_rate": g["plan_valid"].mean().where(g["plan"].apply(lambda s: (s != "").any()), np.nan),
        "parse_ok_rate": g["ok"].mean(),
        "mean_regret_s": g["regret"].mean(),          # all decisions; penalised ones count
        "penalised_rate": g["scoring"].apply(lambda s: float((s == "penalty").mean())),
        "repaired_rate": g["scoring"].apply(lambda s: float((s == "repaired_next_stop").mean())),
        "mean_regret_unpenalised_s": g.apply(lambda x: x.loc[x["scoring"] != "penalty", "regret"].mean(),
                                             include_groups=False),
        "median_regret_s": g["regret"].median(),
        "p90_regret_s": g["regret"].quantile(0.9),
        "share_within_1s": g["regret"].apply(lambda r: float((r <= 1.0).mean())),
        "exact_next_stop_match": g.apply(lambda x: float(
            ((x["next_lap"] == x["best_next_lap"]) & (x["next_compound"] == x["best_next_compound"])
             | (x["next_lap"].isna() & x["best_next_lap"].isna())).mean()), include_groups=False),
        "mean_latency_s": g["latency_s"].mean(),
        "mean_tool_calls": g["n_tool_calls"].mean(),
        "mean_strategies_evaluated": g["n_strategies_evaluated"].mean(),
        "mean_tokens": (g["input_tokens"].mean() + g["output_tokens"].mean()),
    })
    out = out.join(cons)
    if "regret_actual" in df:
        out.attrs["team_strategy_mean_regret_s"] = float(df.drop_duplicates(["driver", "lap", "seed"])["regret_actual"].mean())
    return out.sort_values("mean_regret_s")
