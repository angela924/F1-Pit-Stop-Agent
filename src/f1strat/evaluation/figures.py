"""Static figures for the report (matplotlib, PNG).

Colors: each method has a FIXED categorical slot (it never changes with which
methods are present), from a palette validated for colour-vision deficiency.
Tyre compounds use the F1 broadcast convention (soft red, medium yellow, hard
grey) because readers already know it; they are always labelled too.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METHOD_COLORS = {
    "optimizer": "#2a78d6",
    "llm_agent": "#eb6834",
    "direct_llm[state_and_model]": "#1baf7a",
    "heuristic": "#eda100",
    "direct_llm[state_only]": "#e87ba4",
    "llm_agent+optimizer_tool": "#6250d6",
}
COMPOUND_COLORS = {"SOFT": "#e34948", "MEDIUM": "#eda100", "HARD": "#9a9993"}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "legend.frameon": False,
})


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, "#52514e")


def regret_by_method(df: pd.DataFrame, out: Path) -> Path:
    order = df.groupby("method")["regret"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    data = [df.loc[df["method"] == m, "regret"].dropna().clip(lower=0).to_numpy() for m in order]
    bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": TEXT, "linewidth": 1.2}, whiskerprops={"color": MUTED},
                    capprops={"color": MUTED})
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(_color(m))
        patch.set_alpha(0.85)
        patch.set_edgecolor("white")
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, start=1):
        if len(d):
            ax.scatter(d, i + rng.uniform(-0.15, 0.15, len(d)), s=4, color=TEXT, alpha=0.25, linewidths=0)
    ax.set_yticks(range(1, len(order) + 1), order)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("Regret vs simulator optimum (s, symlog)  —  lower is better")
    ax.set_title("Remaining-race-time regret per decision", loc="left", color=TEXT)
    fig.tight_layout()
    path = out / "regret_by_method.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def regret_over_race(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    methods = [m for m in METHOD_COLORS if m in set(df["method"])] + \
              [m for m in sorted(df["method"].unique()) if m not in METHOD_COLORS]
    for m in methods:
        g = df[df["method"] == m].groupby("lap")["regret"].mean()
        if g.empty:
            continue
        ax.plot(g.index, g.values, color=_color(m), linewidth=2, label=m)
    ax.set_xlabel("Decision lap")
    ax.set_ylabel("Mean regret (s)")
    ax.set_title("Regret across the race", loc="left", color=TEXT)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    path = out / "regret_over_race.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def latency_by_method(df: pd.DataFrame, out: Path) -> Path:
    s = df.groupby("method")["latency_s"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.barh(s.index, s.values, color=[_color(m) for m in s.index], height=0.55)
    ax.set_xscale("log")
    for y, v in enumerate(s.values):
        ax.text(v * 1.08, y, f"{v:.3g}s", va="center", fontsize=7, color=TEXT)
    ax.set_xlabel("Mean wall-clock seconds per decision (log)")
    ax.set_title("Inference latency", loc="left", color=TEXT)
    fig.tight_layout()
    path = out / "latency_by_method.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def strategy_timeline(df: pd.DataFrame, driver: str, out: Path, seed: int = 0) -> Path:
    """Recommended next pit lap at every decision lap, per method, for one driver."""
    d = df[(df["driver"] == driver) & (df["seed"] == seed)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for m in [m for m in METHOD_COLORS if m in set(d["method"])]:
        g = d[d["method"] == m].sort_values("lap")
        ax.plot(g["lap"], g["next_lap"], color=_color(m), linewidth=2, marker="o", markersize=3, label=m)
    lims = [d["lap"].min(), d["lap"].max()]
    ax.plot(lims, lims, color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(lims[1], lims[1], " now", fontsize=7, color=MUTED, va="center")
    ax.set_xlabel("Decision lap")
    ax.set_ylabel("Recommended next pit lap")
    ax.set_title(f"Recommendation stability — {driver}", loc="left", color=TEXT)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    path = out / f"timeline_{driver}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def degradation_curves(model, out: Path, max_age: int = 40) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ages = np.arange(1, max_age + 1)
    ref = min(model.base.values())
    for c in [c for c in ("SOFT", "MEDIUM", "HARD") if c in model.base]:
        y = model.base[c] - ref + model.lin[c] * ages + model.quad[c] * ages**2
        ax.plot(ages, y, color=COMPOUND_COLORS[c], linewidth=2, label=c)
        ax.annotate(c, (ages[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7, color=MUTED)
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Lap time vs fastest fresh compound (s)")
    ax.set_title("Fitted tyre degradation (fuel effect removed)", loc="left", color=TEXT)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    path = out / "degradation_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(df: pd.DataFrame, out: Path, model=None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [regret_by_method(df, out), regret_over_race(df, out), latency_by_method(df, out)]
    drivers = df["driver"].unique()
    if len(drivers):
        paths.append(strategy_timeline(df, drivers[0], out, seed=int(df["seed"].min())))
    if model is not None:
        paths.append(degradation_curves(model, out))
    return paths
