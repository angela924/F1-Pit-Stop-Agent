"""Opt-in tests against the real 2024 Bahrain GP and a real LLM. Skipped unless enabled:

    F1STRAT_NETWORK=1 pytest -m network                     # downloads the race once (FastF1 cache)
    F1STRAT_LLM_PROVIDER=anthropic F1STRAT_LLM_MODEL=claude-sonnet-5-5 pytest -m llm   # ~2 API decisions

The expected race facts come from the FIA race-control log and published race reports (see README §3).
If one fails, the data or the scope assumption is wrong — find out which before running experiments.
"""

import os
import warnings

import pytest

from f1strat.config import load_config

network = pytest.mark.skipif(os.environ.get("F1STRAT_NETWORK") != "1", reason="set F1STRAT_NETWORK=1")
llm = pytest.mark.skipif(not os.environ.get("F1STRAT_LLM_PROVIDER"), reason="set F1STRAT_LLM_PROVIDER/_MODEL")


@pytest.fixture(scope="module")
def bahrain():
    from f1strat.pipeline import build_environment

    cfg = load_config(overrides={"data.source": "fastf1", "race.year": 2024, "race.circuit": "Bahrain"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_environment(cfg)


@pytest.mark.network
@network
def test_bahrain_matches_published_facts(bahrain):
    from f1strat.data.checks import race_report

    rep = race_report(bahrain.laps, bahrain.meta)
    assert rep["total_laps"] == 57
    assert rep["n_drivers"] == 20
    assert rep["neutralised_laps"] == [], "FIA log has no SC/VSC/red flag"
    assert rep["wet_laps"] == 0 and not rep["rainfall"]
    assert rep["n_usable_drivers"] >= 18, "all 20 cars finished"
    assert set(rep["laps_per_compound"]) - {"UNKNOWN"} <= {"SOFT", "MEDIUM", "HARD"}
    if "MEDIUM" in rep["laps_per_compound"]:
        pytest.fail(f"MEDIUM laps found {rep['laps_per_compound']} — README/DESIGN say nobody raced it; recheck")


@pytest.mark.network
@network
def test_bahrain_model_and_simulator_are_plausible(bahrain):
    from f1strat.data.cleaning import clean_race_drivers
    from f1strat.evaluation.validation import remaining_time_check

    m = bahrain.model
    assert bahrain.available_compounds == ["SOFT", "HARD"]
    assert 15 <= bahrain.pit_loss <= 35, bahrain.pit_loss_info
    assert m.residual_sd < 1.0
    for c in bahrain.available_compounds:
        assert m.lin[c] * 20 + m.quad[c] * 400 > 0, f"{c} does not slow down with age"
    if not -0.15 < m.lap_coef < 0.0:
        pytest.xfail(f"fuel/track effect {m.lap_coef:+.3f} s/lap implausible: use model.fuel_effect=0.06")
    rt = remaining_time_check(bahrain.laps, clean_race_drivers(bahrain.laps, bahrain.meta), bahrain.simulator,
                              bahrain.total_laps, bahrain.pit_loss, bahrain.available_compounds, from_laps=(10, 25))
    assert len(rt) >= 10
    assert rt["error_per_lap_s"].abs().median() < 0.5, rt.describe()


@pytest.mark.network
@network
def test_bahrain_replay_one_driver(bahrain):
    from f1strat.data.cleaning import clean_race_drivers
    from f1strat.evaluation.replay import replay_driver
    from f1strat.pipeline import make_policies

    d = clean_race_drivers(bahrain.laps, bahrain.meta)[0]
    pols = make_policies(bahrain, ["optimizer", "heuristic"])
    df = replay_driver(bahrain.laps, d, pols, bahrain.simulator, bahrain.optimizer, bahrain.total_laps,
                       bahrain.pit_loss, bahrain.available_compounds, every_n=5)
    assert len(df) >= 2 * 8
    assert (df.loc[df["method"] == "optimizer", "regret"].abs() < 1e-6).all()
    assert df["regret_actual"].notna().any(), "the team's real strategy could not be scored"


@pytest.mark.llm
@llm
def test_real_llm_decides(env):
    from f1strat.agent.llm_clients import make_client
    from f1strat.evaluation.replay import build_state
    from f1strat.pipeline import make_policies

    agent_cfg = {"provider": os.environ["F1STRAT_LLM_PROVIDER"], "model": os.environ.get("F1STRAT_LLM_MODEL"),
                 "base_url": os.environ.get("F1STRAT_LLM_BASE_URL"), "temperature": None}
    env.cfg["agent"].update(agent_cfg)
    client = make_client(env.cfg["agent"])
    d = sorted(env.laps["driver"].unique())[0]
    st = next(s for s in (build_state(env.laps, d, lap, env.total_laps, env.pit_loss, env.available_compounds)
                          for lap in range(10, 30)) if s is not None)
    direct, agent = make_policies(env, ["direct", "agent"], client=client)
    dd, da = direct.decide(st), agent.decide(st)
    assert dd.ok, dd.errors
    assert da.ok, da.errors
    assert da.n_tool_calls >= 1, "agent answered without using the simulator"
    assert not any("truncated" in e for e in dd.errors + da.errors)
