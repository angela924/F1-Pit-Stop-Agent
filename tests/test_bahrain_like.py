"""A race like Bahrain 2024: 57 laps, SOFT/HARD only (nobody raced MEDIUM), local yellows, no SC.

Checks that an unused compound is removed from every method's decision space, that local yellows
do not remove laps from the replay, and that stint caps follow the data.
"""

import pytest

from f1strat.config import load_config
from f1strat.data.synthetic import BAHRAIN_LIKE_TEMPLATES, generate_race
from f1strat.data.schema import is_green, is_neutralised
from f1strat.evaluation.replay import build_state, replay_driver
from f1strat.pipeline import build_environment, make_policies


@pytest.fixture(scope="module")
def bahrain(tmp_path_factory):
    laps, meta, truth = generate_race(total_laps=57, templates=BAHRAIN_LIKE_TEMPLATES, yellow_laps=(1, 9, 10), seed=7)
    tmp = tmp_path_factory.mktemp("bh")
    cfg = load_config(overrides={"data.source": "synthetic", "data.processed_dir": str(tmp / "p"),
                                 "evaluation.results_dir": str(tmp / "r")})
    with pytest.warns(UserWarning, match="MEDIUM"):
        env = build_environment(cfg, laps=laps, meta=meta)
    return env


def test_track_status_semantics():
    assert not is_green("12") and not is_neutralised("12")      # local yellow
    assert is_neutralised("14") and is_neutralised("671")        # SC, VSC
    assert is_green("1") and not is_neutralised("1")


def test_unused_compound_removed(bahrain):
    assert bahrain.available_compounds == ["SOFT", "HARD"]
    assert bahrain.dropped_compounds == ["MEDIUM"]
    assert set(bahrain.simulator.max_stint_laps) == {"SOFT", "HARD"}


def test_auto_stint_caps_follow_data(bahrain):
    for c, cap in bahrain.simulator.max_stint_laps.items():
        observed = bahrain.clean.loc[bahrain.clean["compound"] == c, "tyre_age"].max()
        assert cap == observed + 3


def test_every_method_stays_in_decision_space(bahrain):
    d = bahrain.laps["driver"].iloc[0]
    pols = make_policies(bahrain, ["optimizer", "heuristic", "direct", "agent"])
    df = replay_driver(bahrain.laps, d, pols, bahrain.simulator, bahrain.optimizer, bahrain.total_laps,
                       bahrain.pit_loss, bahrain.available_compounds, start_lap=3, stop_before_end=3, every_n=3)
    assert not df.empty
    used = set(df["next_compound"]) - {""}
    assert used <= {"SOFT", "HARD"}
    # The no-tool rule-of-thumb stand-in may break stint caps (that is what valid_rate measures);
    # the tool-using and numerical methods must not.
    checked = df[~df["method"].str.startswith("direct")]
    assert checked["plan_valid"].all(), checked.loc[~checked["plan_valid"], ["method", "plan", "plan_errors"]]
    assert not df["plan_errors"].str.contains("MEDIUM").any()
    assert 9 in set(df["lap"]) or 10 in set(df["lap"]) or 12 in set(df["lap"])  # yellow laps not skipped wholesale


def test_yellow_lap_is_decidable(bahrain):
    d = bahrain.laps["driver"].iloc[0]
    st = build_state(bahrain.laps, d, 9, bahrain.total_laps, bahrain.pit_loss, bahrain.available_compounds)
    if st is not None:  # None only if the driver happened to pit on lap 9
        assert "MEDIUM" not in st.available_compounds
