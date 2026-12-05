"""Command-line interface.

    f1strat fetch      download + cache a race, write the processed lap table
    f1strat fit        fit the tyre model and pit loss, save them, print a summary
    f1strat optimize   print the top strategies for one driver at one lap
    f1strat decide     run any methods on one state and print their decisions
    f1strat replay     lap-by-lap replay (main experiment) -> results/<run>/
    f1strat closed-loop  closed-loop simulated races -> results/<run>/
    f1strat validate   simulator validation -> results/<run>/
    f1strat report     recompute summary, statistics and figures for a finished run
    f1strat doctor     check environment, pipeline, real data and one LLM call (PASS/WARN/FAIL)

Common options: --config FILE, --set key.path=value (repeatable), and shortcuts
--source/--year/--circuit/--provider/--model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from .config import load_config, parse_override
from .data.cleaning import clean_race_drivers

DEFAULT_METHODS = ["optimizer", "heuristic", "direct", "agent"]


def _cfg(args) -> dict:
    overrides = dict(parse_override(s) for s in (args.set or []))
    shortcuts = {"data.source": args.source, "race.year": args.year, "race.circuit": args.circuit,
                 "agent.provider": args.provider, "agent.model": args.model}
    overrides.update({k: v for k, v in shortcuts.items() if v is not None})
    return load_config(args.config, overrides)


def _env(cfg):
    from .pipeline import build_environment

    return build_environment(cfg)


def _drivers(env, args) -> list[str]:
    if args.drivers:
        return args.drivers
    if env.cfg["race"].get("driver"):
        return [env.cfg["race"]["driver"]]
    ds = clean_race_drivers(env.laps, env.meta)
    return ds[: args.max_drivers] if args.max_drivers else ds


def cmd_fetch(args) -> None:
    from .data import load_race
    from .data.checks import format_report, race_issues, race_report

    cfg = _cfg(args)
    laps, meta = load_race(cfg, use_cache=not args.refresh)
    rep = race_report(laps, meta)
    print(format_report(rep))
    issues = race_issues(rep)
    for msg in issues:
        print(f"WARNING: {msg}")
    if not issues:
        print("OK: dry race, no SC/VSC/red flag, enough drivers — fits the project scope.")


def cmd_fit(args) -> None:
    cfg = _cfg(args)
    env = _env(cfg)
    out = Path(cfg["evaluation"]["results_dir"]) / "models"
    out.mkdir(parents=True, exist_ok=True)
    env.model.save(out / f"{env.tag}_tyre_model.json")
    with open(out / f"{env.tag}_pit_loss.json", "w") as f:
        json.dump(env.pit_loss_info, f, indent=2)
    print(env.model.describe())
    print(f"R^2 = {env.model.r2:.3f}; laps used per compound: {env.model.n_obs}")
    print(f"Pit loss: {env.pit_loss:.2f}s (from {env.pit_loss_info.get('n', 0)} clean stops)")
    print(f"Decision space: {env.available_compounds}; stint caps {env.simulator.max_stint_laps}")
    if env.dropped_compounds:
        print(f"NOTE: {env.dropped_compounds} excluded (not enough race laps to model). State this in the report.")
    lc, se = env.model.lap_coef, env.model.std_err.get("lap_coef")
    if se is not None and not (-0.15 < lc < 0.0):
        print(f"WARNING: fitted fuel/track effect {lc:+.3f}s/lap looks implausible; "
              "consider --set model.fuel_effect=0.06")
    print(f"Saved to {out}")


def _state_from_args(env, args):
    from .evaluation.replay import build_state

    driver = args.driver or _drivers(env, args)[0]
    st = build_state(env.laps, driver, args.lap, env.total_laps, env.pit_loss,
                     env.available_compounds, env.meta.get("event_name"))
    if st is None:
        sys.exit(f"no decidable state for {driver} at lap {args.lap} (pit lap, wet tyres or missing data)")
    return st


def cmd_optimize(args) -> None:
    cfg = _cfg(args)
    env = _env(cfg)
    st = _state_from_args(env, args)
    print(st.to_prompt(), "\n")
    for i, c in enumerate(env.optimizer.optimize(st, top_k=args.top_k), 1):
        d = c.to_dict()
        print(f"{i:2d}. {d['predicted_remaining_time_s']:9.2f}s  {d['description']}")


def cmd_decide(args) -> None:
    from .pipeline import make_policies

    cfg = _cfg(args)
    env = _env(cfg)
    st = _state_from_args(env, args)
    best = env.optimizer.best(st)
    print(st.to_prompt(), "\n")
    for pol in make_policies(env, args.methods):
        dec = pol.decide(st)
        s = dec.summary()
        regret = ""
        if dec.plan is not None:
            r = env.simulator.simulate(st, dec.plan)
            regret = f"regret {r.total_time - best.total_time:+.2f}s" if r.valid else f"INVALID: {r.errors}"
        print(f"[{pol.name}] {s['plan_description'] or s['next_stop']}  {regret}  "
              f"({s['latency_s']}s, {s['n_tool_calls']} tool calls)")
        if s["rationale"]:
            print(f"    {s['rationale']}")


def cmd_replay(args) -> None:
    from .evaluation.replay import replay_driver
    from .pipeline import make_policies, results_dir

    cfg = _cfg(args)
    env = _env(cfg)
    ev = cfg["evaluation"]
    drivers = _drivers(env, args)
    seeds = args.seeds if args.seeds is not None else ev["seeds"]
    policies = make_policies(env, args.methods)
    run = args.run or f"replay_{env.tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = results_dir(cfg, run)
    n_dec = len(drivers) * len(seeds) * max(0, (env.total_laps - ev["stop_before_end"] - ev["start_lap"]) // ev["decision_every_n_laps"] + 1)
    llm = [p.name for p in policies if p.name.startswith(("llm", "direct"))]
    print(f"Run {run}: {len(drivers)} drivers x {len(seeds)} seeds, ~{n_dec} decision laps x {len(policies)} methods")
    if llm and cfg["agent"]["provider"] != "scripted":
        print(f"  LLM methods {llm} will make roughly {n_dec * len(llm)}+ API requests.")
        if not args.yes:
            input("  Press Enter to continue (Ctrl-C to abort) ")
    with open(out / "config_used.json", "w") as f:
        json.dump({"cfg": cfg, "drivers": drivers, "seeds": seeds, "methods": args.methods,
                   "pit_loss": env.pit_loss, "model": env.model.to_dict()}, f, indent=2, default=str)
    frames = []
    for seed in seeds:
        for d in drivers:
            print(f"seed {seed} driver {d}", flush=True)
            df = replay_driver(env.laps, d, policies, env.simulator, env.optimizer, env.total_laps, env.pit_loss,
                               env.available_compounds, ev["start_lap"], ev["stop_before_end"],
                               ev["decision_every_n_laps"], env.meta.get("event_name"), seed,
                               out / "traces.jsonl", progress=args.verbose,
                               invalid_penalty_s=float(ev.get("invalid_penalty_s", 30.0)))
            frames.append(df)
            pd.concat(frames).to_csv(out / "decisions.csv", index=False)  # checkpoint after every driver
    _report(out, env.model)


def _report(out: Path, model=None, penalty: float | None = None) -> None:
    from .evaluation import figures
    from .evaluation.metrics import summary_table
    from .evaluation.stats import compare_methods

    df = pd.read_csv(out / "decisions.csv", keep_default_na=True)
    suffix = ""
    if penalty is not None:  # sensitivity analysis: re-score penalised decisions without rerunning any LLM
        df.loc[df["scoring"] == "penalty", "regret"] = float(penalty)
        suffix = f"_penalty{penalty:g}"
    for col in ("plan", "next_compound", "best_next_compound"):
        df[col] = df[col].fillna("")
    summ = summary_table(df)
    summ.to_csv(out / f"summary{suffix}.csv")
    comp = compare_methods(df)
    comp.to_csv(out / f"stats{suffix}.csv", index=False)
    figures.make_all(df, out / f"figures{suffix}", model)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\n== Summary ==")
        print(summ.to_string())
        if "team_strategy_mean_regret_s" in summ.attrs:
            print(f"(team's actual strategy, scored in the simulator: mean regret "
                  f"{summ.attrs['team_strategy_mean_regret_s']:.2f}s)")
        print("\n== Paired comparisons (cluster bootstrap over driver x seed) ==")
        print(comp.to_string(index=False))
    print(f"\nWrote {out}")


def cmd_report(args) -> None:
    out = Path(args.run_dir)
    model = None
    cfg_file = out / "config_used.json"
    if cfg_file.exists():
        from .model.tyre_model import TyreModel

        model = TyreModel.from_dict(json.load(open(cfg_file))["model"])
    _report(out, model, args.penalty)


def cmd_closed_loop(args) -> None:
    from .evaluation.closed_loop import run_closed_loop, scaled_model
    from .evaluation.replay import build_state
    from .pipeline import make_policies, results_dir

    cfg = _cfg(args)
    env = _env(cfg)
    ev = cfg["evaluation"]
    drivers = _drivers(env, args)
    seeds = args.seeds if args.seeds is not None else ev["seeds"]
    true_model = scaled_model(env.model, args.deg_scale)
    if cfg["data"]["source"] == "synthetic" and args.deg_scale == 1.0:
        from .data.synthetic import generate_race

        _, _, truth = generate_race(seed=int(cfg["data"].get("synthetic_seed", 0)))
        true_model = truth["model"]
        print("Synthetic data: races run on the generator's TRUE model; policies plan with the FITTED model.")
    policies = make_policies(env, args.methods)
    run = args.run or f"closedloop_{env.tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    out = results_dir(cfg, run)
    rows = []
    for d in drivers:
        st0 = build_state(env.laps, d, 1, env.total_laps, env.pit_loss, env.available_compounds,
                          env.meta.get("event_name"))
        if st0 is None:
            continue
        st0.recent_laps = []
        offset = true_model.offset(d)
        from .baselines import OptimizerPolicy
        from .sim.optimizer import Optimizer
        from .sim.simulator import Simulator

        oracle = OptimizerPolicy(Optimizer(Simulator(true_model, env.simulator.max_stint_laps,
                                                     env.simulator.require_two_compounds),
                                           cfg["optimizer"]["max_stops"], cfg["optimizer"]["three_stop_lap_step"]))
        oracle.name = "oracle_true_model"
        for seed in seeds:
            for pol in [oracle] + policies:
                r = run_closed_loop(pol, st0, true_model, env.pit_loss, ev["closed_loop_noise_sd"], seed,
                                    args.every, driver_offset_true=offset,
                                    require_two_compounds=cfg["race"]["require_two_compounds"])
                rows.append({"driver": d, **r.row()})
                print(f"{d} seed {seed} {pol.name:28s} {r.total_time:9.2f}s  {r.row()['strategy']}", flush=True)
    df = pd.DataFrame(rows)
    ref = df[df["method"] == "oracle_true_model"].set_index(["driver", "seed"])["total_time"]
    df["gap_to_oracle_s"] = df["total_time"] - df.set_index(["driver", "seed"]).index.map(ref)
    df.to_csv(out / "closed_loop.csv", index=False)
    summ = df.groupby("method").agg(mean_gap_to_oracle_s=("gap_to_oracle_s", "mean"),
                                    median_gap_s=("gap_to_oracle_s", "median"),
                                    rule_violations=("rule_violation", "sum"),
                                    mean_stops=("n_stops", "mean"),
                                    mean_latency_s=("mean_latency_s", "mean")).sort_values("mean_gap_to_oracle_s")
    summ.to_csv(out / "closed_loop_summary.csv")
    print("\n" + summ.to_string(float_format="{:.3f}".format))
    print(f"\nWrote {out}")


def cmd_validate(args) -> None:
    from .evaluation.validation import cross_race_error, leave_drivers_out_cv, remaining_time_check
    from .pipeline import build_environment, results_dir

    cfg = _cfg(args)
    env = _env(cfg)
    out = results_dir(cfg, args.run or f"validation_{env.tag}")
    mc = cfg["model"]
    fit_kwargs = dict(degradation=mc["degradation"], fuel_effect=mc["fuel_effect"],
                      driver_offsets=mc["driver_offsets"], compounds=env.available_compounds)
    cv = leave_drivers_out_cv(env.clean, fit_kwargs)
    cv.to_csv(out / "lap_time_cv.csv", index=False)
    rt = remaining_time_check(env.laps, clean_race_drivers(env.laps, env.meta), env.simulator, env.total_laps,
                              env.pit_loss, env.available_compounds)
    rt.to_csv(out / "remaining_time_check.csv", index=False)
    print("== Lap-time error on held-out drivers (s) ==")
    cols = [c for c in cv.columns if c.endswith(("mae_s", "rmse_s"))]
    print(cv[cols].mean().to_string(float_format="{:.3f}".format))
    if len(rt):
        print("\n== Remaining-time prediction when following the real strategy ==")
        print(rt.groupby("from_lap")[["error_s", "error_per_lap_s"]].agg(["mean", "std", "count"])
              .to_string(float_format="{:.2f}".format))
    else:
        print("\n(no driver had a fully green remaining race — remaining-time check skipped)")
    if args.other_year:
        cfg2 = load_config(args.config, {**dict(parse_override(s) for s in (args.set or [])),
                                         "race.year": args.other_year, "data.source": cfg["data"]["source"],
                                         "race.circuit": cfg["race"]["circuit"]})
        env2 = build_environment(cfg2)
        res = cross_race_error(env.model, env2.clean)
        print(f"\n== Model fitted on {env.tag} scored on {env2.tag} ==")
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, indent=2))
        json.dump(res, open(out / f"cross_race_{env2.tag}.json", "w"), indent=2)
    print(f"\nWrote {out}")


def cmd_doctor(args) -> None:
    from .doctor import Doctor

    cfg = _cfg(args)
    sys.exit(Doctor(cfg, fetch=args.fetch, skip_llm=args.skip_llm).run())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="f1strat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config")
        sp.add_argument("--set", action="append", metavar="KEY=VALUE", help="override any config value")
        sp.add_argument("--source", choices=["fastf1", "openf1", "synthetic"])
        sp.add_argument("--year", type=int)
        sp.add_argument("--circuit")
        sp.add_argument("--provider", choices=["anthropic", "openai", "openai_compatible", "scripted"])
        sp.add_argument("--model")
        sp.add_argument("--drivers", nargs="+")
        sp.add_argument("--max-drivers", type=int)
        return sp

    common(sub.add_parser("fetch")).add_argument("--refresh", action="store_true")
    common(sub.add_parser("fit"))
    for name in ("optimize", "decide"):
        sp = common(sub.add_parser(name))
        sp.add_argument("--driver")
        sp.add_argument("--lap", type=int, required=True)
        sp.add_argument("--top-k", type=int, default=10)
        sp.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    sp = common(sub.add_parser("replay"))
    sp.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    sp.add_argument("--seeds", nargs="+", type=int)
    sp.add_argument("--run")
    sp.add_argument("--yes", action="store_true", help="skip the API-cost confirmation")
    sp.add_argument("--verbose", action="store_true")
    sp = common(sub.add_parser("closed-loop"))
    sp.add_argument("--methods", nargs="+", default=["optimizer", "heuristic", "agent"])
    sp.add_argument("--seeds", nargs="+", type=int)
    sp.add_argument("--every", type=int, default=1, help="query the policy every N laps")
    sp.add_argument("--deg-scale", type=float, default=1.0, help="true degradation = fitted x this (stress test)")
    sp.add_argument("--run")
    sp = common(sub.add_parser("validate"))
    sp.add_argument("--other-year", type=int, help="also score the model on this year's race at the same circuit")
    sp.add_argument("--run")
    sp = common(sub.add_parser("doctor", help="check environment, pipeline, real data and one LLM call"))
    sp.add_argument("--fetch", action="store_true", help="download the configured race if it is not cached")
    sp.add_argument("--skip-llm", action="store_true", help="do not call the LLM API")
    sp = sub.add_parser("report")
    sp.add_argument("run_dir")
    sp.add_argument("--penalty", type=float, help="re-score unusable decisions with this regret (sensitivity check)")

    args = p.parse_args(argv)
    {"fetch": cmd_fetch, "fit": cmd_fit, "optimize": cmd_optimize, "decide": cmd_decide, "replay": cmd_replay,
     "closed-loop": cmd_closed_loop, "validate": cmd_validate, "report": cmd_report,
     "doctor": cmd_doctor}[args.cmd](args)


if __name__ == "__main__":
    main()
