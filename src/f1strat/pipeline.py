"""Wire data -> model -> simulator -> optimizer -> policies from one config."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .agent.agent import ToolAugmentedAgent
from .agent.llm_clients import ChatClient, make_client
from .baselines import DirectLLMPolicy, HeuristicPolicy, OptimizerPolicy
from .data import load_race, race_tag
from .data.cleaning import clean_for_fitting, estimate_pit_loss
from .model.tyre_model import TyreModel, fit_tyre_model
from .sim.optimizer import Optimizer
from .sim.simulator import Simulator

DEFAULT_PIT_LOSS = 21.0


@dataclass
class Environment:
    cfg: dict
    laps: pd.DataFrame
    meta: dict
    clean: pd.DataFrame
    model: TyreModel
    pit_loss: float
    pit_loss_info: dict
    simulator: Simulator
    optimizer: Optimizer
    available_compounds: list[str] = field(default_factory=list)
    dropped_compounds: list[str] = field(default_factory=list)

    @property
    def total_laps(self) -> int:
        return int(self.cfg["race"].get("total_laps") or self.meta.get("total_laps") or self.laps["lap"].max())

    @property
    def tag(self) -> str:
        return race_tag(self.cfg)


def fit_model_from_cfg(clean: pd.DataFrame, cfg: dict, meta: dict | None = None) -> TyreModel:
    mc = cfg["model"]
    return fit_tyre_model(
        clean,
        degradation=mc["degradation"],
        fuel_effect=mc["fuel_effect"],
        driver_offsets=mc["driver_offsets"],
        compounds=list(cfg["race"]["dry_compounds"]),
        meta=meta,
    )


def build_environment(cfg: dict, laps: pd.DataFrame | None = None, meta: dict | None = None,
                      model: TyreModel | None = None) -> Environment:
    if laps is None:
        laps, meta = load_race(cfg)
    meta = meta or {}
    dc = cfg["data"]
    clean = clean_for_fitting(
        laps,
        drop_pit_in_out_laps=dc["drop_pit_in_out_laps"],
        drop_first_lap=dc["drop_first_lap"],
        drop_non_green_laps=dc["drop_non_green_laps"],
        outlier_iqr_k=dc["outlier_iqr_k"],
        compounds=tuple(cfg["race"]["dry_compounds"]),
    )
    if model is None:
        model = fit_model_from_cfg(clean, cfg, meta={"race": race_tag(cfg)})

    pl_cfg = cfg["model"]["pit_loss"]
    pit_info = estimate_pit_loss(laps)
    if pl_cfg == "auto":
        pit_loss = pit_info["pit_loss"]
        if not math.isfinite(pit_loss):
            pit_loss = DEFAULT_PIT_LOSS
            pit_info["note"] = f"too few clean stops; using default {DEFAULT_PIT_LOSS}s"
    else:
        pit_loss = float(pl_cfg)

    available, dropped = modelled_compounds(model, list(cfg["race"]["dry_compounds"]),
                                            int(cfg["model"].get("min_laps_per_compound", 30)))
    if dropped:
        warnings.warn(f"compounds without enough clean laps to model, excluded from the decision space: {dropped}")
    caps = stint_caps(cfg["model"].get("max_stint_laps"), clean, available,
                      int(cfg["model"].get("stint_cap_margin", 3)))
    sim = Simulator(model, caps, cfg["race"]["require_two_compounds"])
    opt = Optimizer(sim, cfg["optimizer"]["max_stops"], cfg["optimizer"]["three_stop_lap_step"])
    return Environment(cfg, laps, meta, clean, model, float(pit_loss), pit_info, sim, opt, available, dropped)


def modelled_compounds(model: TyreModel, requested: list[str], min_laps: int) -> tuple[list[str], list[str]]:
    """Compounds the model can actually predict. A compound nobody raced on (e.g. MEDIUM at
    Bahrain 2024) has no data, so it is removed from the decision space for every method."""
    ok = [c for c in requested if c in model.base and model.n_obs.get(c, 0) >= min_laps]
    return ok, [c for c in requested if c not in ok]


def stint_caps(setting, clean: pd.DataFrame, compounds: list[str], margin: int = 3) -> dict[str, int]:
    """Maximum stint length per compound.

    ``"auto"``: the longest tyre age observed in clean laps + ``margin``. This stops the optimizer
    from exploiting a quadratic degradation curve far outside the data it was fitted on.
    A dict is used as given.
    """
    if setting == "auto":
        caps = {}
        for c in compounds:
            ages = clean.loc[clean["compound"] == c, "tyre_age"]
            if len(ages):
                caps[c] = int(ages.max()) + int(margin)
        return caps
    return {c: int(v) for c, v in (setting or {}).items() if c in compounds}


def make_policies(env: Environment, methods: list[str], client: ChatClient | None = None) -> list:
    """Instantiate the requested methods.

    Method names: ``optimizer``, ``heuristic``, ``direct``, ``direct_state_only``, ``agent``,
    ``agent_optimizer_tool`` (ablation), ``agent_no_model_info`` is the default agent.
    """
    ac = env.cfg["agent"]
    needs_llm = any(m.startswith(("direct", "agent")) for m in methods)
    if needs_llm and client is None:
        client = make_client(ac)
    out = []
    for m in methods:
        if m == "optimizer":
            out.append(OptimizerPolicy(env.optimizer))
        elif m == "heuristic":
            out.append(HeuristicPolicy(env.simulator.max_stint_laps, require_two_compounds=env.simulator.require_two_compounds))
        elif m == "direct":
            out.append(DirectLLMPolicy(client, env.simulator, ac["direct_llm_context"], ac["temperature"], ac["max_tokens"]))
        elif m == "direct_state_only":
            out.append(DirectLLMPolicy(client, env.simulator, "state_only", ac["temperature"], ac["max_tokens"]))
        elif m == "agent":
            out.append(ToolAugmentedAgent(client, env.simulator, env.optimizer, ac["max_tool_calls"], ac["temperature"],
                                          ac["max_tokens"], expose_optimizer=bool(ac["expose_optimizer_tool"]),
                                          informative_tool_errors=bool(ac.get("informative_tool_errors", False))))
        elif m == "agent_optimizer_tool":
            out.append(ToolAugmentedAgent(client, env.simulator, env.optimizer, ac["max_tool_calls"], ac["temperature"],
                                          ac["max_tokens"], expose_optimizer=True,
                                          informative_tool_errors=bool(ac.get("informative_tool_errors", False))))
        else:
            raise ValueError(f"unknown method {m!r}")
    return out


def results_dir(cfg: dict, run_name: str) -> Path:
    p = Path(cfg["evaluation"]["results_dir"]) / run_name
    p.mkdir(parents=True, exist_ok=True)
    return p
