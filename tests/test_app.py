"""Headless test of the Streamlit demo (skipped if streamlit is not installed)."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_demo_runs_all_methods_offline():
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    assert at.sidebar.selectbox[0].value == "synthetic"
    assert at.sidebar.selectbox[1].value == "scripted"
    at.button[0].click().run()
    assert not at.exception
    results = at.dataframe[-1].value
    assert set(results["method"]) == {"optimizer", "heuristic", "direct_llm[state_and_model]", "llm_agent"}
    assert results.loc[results["method"] == "optimizer", "regret (s)"].iloc[0] == 0.0


def test_demo_shows_clear_error_for_unavailable_race(monkeypatch):
    from f1strat.data import openf1_loader

    monkeypatch.setattr(openf1_loader, "_get", lambda endpoint, params, **kw: [])  # stay offline
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.selectbox[0].set_value("openf1").run()
    at.sidebar.text_input[0].set_value("Nowhere").run()
    assert not at.exception  # handled: an error box, not a crash
    assert at.error and "Could not load the race" in at.error[0].value
