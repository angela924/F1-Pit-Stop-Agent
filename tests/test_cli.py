"""Integration test: every CLI command, end to end, on the synthetic race (no network, no API key)."""

import json

import pandas as pd
import pytest

from f1strat.cli import main
from f1strat.data.synthetic import generate_race


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("cli")


def run(workdir, *args):
    base = ["--source", "synthetic",
            "--set", f"data.processed_dir={workdir / 'processed'}",
            "--set", f"evaluation.results_dir={workdir / 'results'}"]
    main([args[0], *base, *args[1:]])


def _decidable_lap():
    laps, _, _ = generate_race(seed=0)
    d = laps[laps["driver"] == "D01"]
    ok = d[(d["lap"] >= 10) & ~d["pit_in"] & ~d["pit_out"]]
    return int(ok["lap"].iloc[0])


def test_fetch_fit_optimize_decide(workdir, capsys):
    run(workdir, "fetch")
    out = capsys.readouterr().out
    assert "OK: dry race" in out and "laps per compound" in out.lower()

    run(workdir, "fit")
    out = capsys.readouterr().out
    assert "Pit loss" in out and "Decision space" in out
    assert list((workdir / "results" / "models").glob("*_tyre_model.json"))

    lap = _decidable_lap()
    run(workdir, "optimize", "--driver", "D01", "--lap", str(lap), "--top-k", "3")
    out = capsys.readouterr().out
    assert " 1. " in out and " 3. " in out

    run(workdir, "decide", "--driver", "D01", "--lap", str(lap))
    out = capsys.readouterr().out
    for name in ("[optimizer]", "[heuristic]", "[direct_llm", "[llm_agent]"):
        assert name in out
    assert "regret +0.00s" in out  # the optimizer line


def test_decide_on_pit_lap_exits_cleanly(workdir):
    laps, _, _ = generate_race(seed=0)
    pit_lap = int(laps[(laps["driver"] == "D01") & laps["pit_in"]]["lap"].iloc[0])
    with pytest.raises(SystemExit, match="no decidable state"):
        run(workdir, "decide", "--driver", "D01", "--lap", str(pit_lap))


def test_replay_report_and_penalty_sensitivity(workdir, capsys):
    run(workdir, "replay", "--max-drivers", "2", "--seeds", "0", "--run", "r1",
        "--set", "evaluation.decision_every_n_laps=4")
    out = capsys.readouterr().out
    assert "== Summary ==" in out and "Paired comparisons" in out
    rdir = workdir / "results" / "r1"
    for f in ("decisions.csv", "summary.csv", "stats.csv", "traces.jsonl", "config_used.json"):
        assert (rdir / f).exists(), f
    figs = {p.name for p in (rdir / "figures").glob("*.png")}
    assert {"regret_by_method.png", "regret_over_race.png", "latency_by_method.png",
            "degradation_curves.png"} <= figs
    assert any(n.startswith("timeline_") for n in figs)

    df = pd.read_csv(rdir / "decisions.csv")
    assert set(df["scoring"]) <= {"plan", "repaired_next_stop", "penalty"}
    trace = json.loads((rdir / "traces.jsonl").read_text().splitlines()[0])
    assert {"state", "decision", "raw_text", "tool_trace", "best_plan"} <= trace.keys()

    main(["report", str(rdir), "--penalty", "60"])
    assert (rdir / "summary_penalty60.csv").exists() and (rdir / "figures_penalty60").exists()
    s30 = pd.read_csv(rdir / "summary.csv", index_col=0)
    s60 = pd.read_csv(rdir / "summary_penalty60.csv", index_col=0)
    pen = s30["penalised_rate"] > 0
    assert (s60.loc[pen, "mean_regret_s"] > s30.loc[pen, "mean_regret_s"]).all()
    assert (s60.loc[~pen, "mean_regret_s"] - s30.loc[~pen, "mean_regret_s"]).abs().max() < 1e-9


def test_closed_loop_and_validate(workdir, capsys):
    run(workdir, "closed-loop", "--max-drivers", "2", "--seeds", "0", "--every", "5", "--run", "c1",
        "--methods", "optimizer", "heuristic")
    out = capsys.readouterr().out
    assert "oracle_true_model" in out
    cl = pd.read_csv(workdir / "results" / "c1" / "closed_loop.csv")
    assert {"oracle_true_model", "optimizer", "heuristic"} == set(cl["method"])
    assert not cl["rule_violation"].any()

    run(workdir, "validate", "--run", "v1")
    out = capsys.readouterr().out
    assert "held-out drivers" in out
    assert (workdir / "results" / "v1" / "lap_time_cv.csv").exists()


def test_doctor_offline_passes(workdir):
    with pytest.raises(SystemExit) as e:
        run(workdir, "doctor", "--skip-llm")
    assert e.value.code == 0


def test_bad_override_is_rejected(workdir):
    with pytest.raises(ValueError, match="key.path=value"):
        run(workdir, "fit", "--set", "nonsense")
