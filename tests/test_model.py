import numpy as np
import pytest

from f1strat.data.cleaning import clean_for_fitting, estimate_pit_loss
from f1strat.data.synthetic import DEFAULT_TRUTH, generate_race
from f1strat.model.tyre_model import TyreModel, fit_tyre_model


def test_noise_free_fit_recovers_parameters_exactly():
    laps, _, truth = generate_race(seed=1, noise_sd=0.0, traffic_prob=0.0)
    m = fit_tyre_model(clean_for_fitting(laps))
    for c in DEFAULT_TRUTH.base:
        assert m.lin[c] == pytest.approx(DEFAULT_TRUTH.lin[c], abs=1e-6)
        assert m.quad[c] == pytest.approx(DEFAULT_TRUTH.quad[c], abs=1e-7)
    assert m.lap_coef == pytest.approx(DEFAULT_TRUTH.lap_coef, abs=1e-6)


def test_noisy_fit_predicts_stint_times_well(synthetic):
    laps, _, truth = synthetic
    m = fit_tyre_model(clean_for_fitting(laps))
    true = truth["model"]
    for c, n in (("MEDIUM", 20), ("HARD", 30)):
        pred = m.stint_time(c, 20, 1, n)
        actual = true.stint_time(c, 20, 1, n)
        assert abs(pred - actual) / n < 0.15  # within 0.15 s per lap on average


def test_stint_time_closed_form_matches_loop():
    m = DEFAULT_TRUTH
    for c in m.base:
        for start_lap, start_age, n in ((5, 1, 10), (17, 8, 23), (40, 3, 1)):
            loop = sum(float(m.lap_time(start_lap + i, start_age + i, c)) for i in range(n))
            assert m.stint_time(c, start_lap, start_age, n) == pytest.approx(loop, rel=1e-12)


def test_fixed_fuel_effect_is_respected(synthetic):
    laps, _, _ = synthetic
    m = fit_tyre_model(clean_for_fitting(laps), fuel_effect=0.06)
    assert m.lap_coef == pytest.approx(-0.06)


def test_model_roundtrip(tmp_path, synthetic):
    laps, _, _ = synthetic
    m = fit_tyre_model(clean_for_fitting(laps))
    m.save(tmp_path / "m.json")
    m2 = TyreModel.load(tmp_path / "m.json")
    assert m2.lap_time(10, 5, "HARD") == pytest.approx(m.lap_time(10, 5, "HARD"))


def test_cleaning_drops_pit_sc_and_first_laps():
    laps, _, _ = generate_race(seed=2, sc_laps=(20, 21))
    clean = clean_for_fitting(laps)
    assert not clean["pit_in"].any() and not clean["pit_out"].any()
    assert (clean["lap"] > 1).all()
    assert not clean["lap"].isin([20, 21]).any()


def test_pit_loss_estimate_close_to_truth(synthetic):
    laps, _, truth = synthetic
    est = estimate_pit_loss(laps)
    assert est["n"] >= 10
    assert abs(est["pit_loss"] - truth["pit_loss"]) < 1.0
    assert np.isfinite(est["pit_loss"])
