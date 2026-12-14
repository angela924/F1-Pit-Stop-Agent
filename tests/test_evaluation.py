import numpy as np
import pandas as pd

from f1strat.evaluation.closed_loop import run_closed_loop
from f1strat.evaluation.metrics import consistency_table, summary_table
from f1strat.evaluation.replay import build_state, replay_driver
from f1strat.evaluation.stats import compare_methods
from f1strat.evaluation.validation import leave_drivers_out_cv, remaining_time_check
from f1strat.pipeline import make_policies


def test_build_state_uses_no_future_information(env):
    laps = env.laps
    d = laps["driver"].iloc[0]
    lap = int(laps[(laps["driver"] == d) & ~laps["pit_in"] & ~laps["pit_out"] & (laps["lap"] > 10)]["lap"].iloc[0])
    st_full = build_state(laps, d, lap, env.total_laps, env.pit_loss)
    truncated = laps[laps["lap"] <= lap]
    st_trunc = build_state(truncated, d, lap, env.total_laps, env.pit_loss)
    assert st_full is not None
    assert st_full.to_dict() == st_trunc.to_dict()


def test_build_state_skips_pit_in_lap(env):
    row = env.laps[env.laps["pit_in"]].iloc[0]
    assert build_state(env.laps, row["driver"], int(row["lap"]), env.total_laps, env.pit_loss) is None


def test_replay_and_metrics(env, tmp_path):
    pols = make_policies(env, ["optimizer", "heuristic", "direct", "agent"])
    d = env.laps["driver"].iloc[0]
    df = replay_driver(env.laps, d, pols, env.simulator, env.optimizer, env.total_laps, env.pit_loss,
                       ["SOFT", "MEDIUM", "HARD"], start_lap=3, stop_before_end=3, every_n=4,
                       trace_path=tmp_path / "t.jsonl")
    assert set(df["method"]) == {"optimizer", "heuristic", "direct_llm[state_and_model]", "llm_agent"}
    opt = df[df["method"] == "optimizer"]
    assert np.allclose(opt["regret"], 0.0, atol=1e-6)
    assert (df["regret"].dropna() >= -1e-6).all()       # nothing beats the optimum in its own simulator
    summ = summary_table(df)
    assert summ.loc["optimizer", "exact_next_stop_match"] == 1.0
    assert (tmp_path / "t.jsonl").exists()
    cons = consistency_table(df)
    assert set(cons["method"]) == set(df["method"])


def test_cluster_bootstrap_detects_clear_difference():
    rows = []
    rng = np.random.default_rng(0)
    for d in range(8):
        for lap in range(10):
            rows.append({"driver": f"D{d}", "lap": lap, "seed": 0, "method": "good", "regret": rng.uniform(0, 1)})
            rows.append({"driver": f"D{d}", "lap": lap, "seed": 0, "method": "bad", "regret": 5 + rng.uniform(0, 1)})
    res = compare_methods(pd.DataFrame(rows), n_boot=500)
    r = res.iloc[0]
    assert r["ci95_lo"] > 0 or r["ci95_hi"] < 0
    assert r["wilcoxon_p_per_cluster"] < 0.05


def test_closed_loop_runs_and_optimizer_beats_heuristic(env):
    st0 = build_state(env.laps, env.laps["driver"].iloc[0], 1, env.total_laps, env.pit_loss)
    st0.recent_laps = []
    opt, heur = make_policies(env, ["optimizer", "heuristic"])
    r_opt = run_closed_loop(opt, st0, env.model, env.pit_loss, noise_sd=0.0, seed=0)
    r_heu = run_closed_loop(heur, st0, env.model, env.pit_loss, noise_sd=0.0, seed=0)
    assert not r_opt.rule_violation
    assert r_opt.total_time <= r_heu.total_time + 1e-6
    assert len(r_opt.lap_times) == env.total_laps - 1


def test_validation_functions(env):
    mc = env.cfg["model"]
    cv = leave_drivers_out_cv(env.clean, dict(degradation=mc["degradation"], fuel_effect="fit",
                                              driver_offsets=True), k=4)
    assert (cv["model_mae_s"] < cv["no_degradation_mae_s"]).all()
    rt = remaining_time_check(env.laps, sorted(env.laps["driver"].unique())[:5], env.simulator, env.total_laps,
                              env.pit_loss, ["SOFT", "MEDIUM", "HARD"])
    assert len(rt) and rt["error_per_lap_s"].abs().mean() < 0.5


def test_failed_and_invalid_decisions_are_never_free(env):
    from f1strat.decision import Decision
    from f1strat.evaluation.replay import score_decision
    from f1strat.sim import Stop

    d = env.laps["driver"].iloc[0]
    lap = int(env.laps[(env.laps["driver"] == d) & ~env.laps["pit_in"] & ~env.laps["pit_out"]
                       & (env.laps["stint"] == 1) & (env.laps["lap"] > 3)]["lap"].iloc[0])
    st = build_state(env.laps, d, lap, env.total_laps, env.pit_loss, env.available_compounds)
    best = env.optimizer.best(st).total_time

    failed = score_decision(Decision("x", ok=False), st, env.simulator, env.optimizer, best, invalid_penalty_s=30)
    assert failed["scoring"] == "penalty" and failed["regret"] == 30

    # "no more stops" in the first stint breaks the two-compound rule -> unrepairable -> penalty
    stay_out = Decision("x", ok=True, plan=(), next_stop=None)
    r = score_decision(stay_out, st, env.simulator, env.optimizer, best, invalid_penalty_s=30)
    assert r["scoring"] == "penalty" and not r["plan_valid"]

    # invalid plan (same compound twice) but a feasible next stop -> repaired from that stop
    other = [c for c in env.available_compounds if c != st.compound][0]
    bad = Decision("x", ok=True, plan=(Stop(lap + 5, other), Stop(lap + 3, other)), next_stop=Stop(lap + 5, other))
    r = score_decision(bad, st, env.simulator, env.optimizer, best, invalid_penalty_s=30)
    assert r["scoring"] == "repaired_next_stop" and 0 <= r["regret"] < 30
