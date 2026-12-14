import itertools

import numpy as np
import pytest

from f1strat.data.synthetic import DEFAULT_TRUTH
from f1strat.sim import Optimizer, RaceState, Simulator, Stop, validate_strategy

LIMITS = {"SOFT": 30, "MEDIUM": 42, "HARD": 55}


def state(**kw):
    base = dict(current_lap=10, total_laps=40, compound="MEDIUM", tyre_age=10, pit_loss=21.0)
    base.update(kw)
    return RaceState(**base)


def test_two_compound_rule():
    st = state()
    assert validate_strategy(st, [], require_two_compounds=True)
    assert not validate_strategy(st, [Stop(20, "HARD")], require_two_compounds=True)
    assert validate_strategy(st, [Stop(20, "MEDIUM")], require_two_compounds=True)
    st2 = state(compounds_used=["SOFT"])
    assert not validate_strategy(st2, [], require_two_compounds=True)


def test_pit_lap_bounds_and_order():
    st = state()
    assert validate_strategy(st, [Stop(10, "HARD")])        # current lap is too early
    assert validate_strategy(st, [Stop(40, "HARD")])        # final lap is too late
    assert validate_strategy(st, [Stop(25, "HARD"), Stop(20, "SOFT")])
    assert not validate_strategy(st, [Stop(11, "HARD")])


def test_simulator_equals_lap_by_lap_sum():
    sim = Simulator(DEFAULT_TRUTH, LIMITS)
    st = state()
    plan = [Stop(18, "HARD"), Stop(33, "SOFT")]
    total = sim.simulate(st, plan).total_time
    laps = sim.lap_by_lap(st, plan)
    assert total == pytest.approx(sum(l["lap_time"] + l["pit_loss"] for l in laps), rel=1e-12)
    assert len(laps) == st.laps_remaining


def test_pace_anchor_shifts_time_not_ranking():
    sim = Simulator(DEFAULT_TRUTH, LIMITS)
    slow = state(recent_laps=[{"lap": 9, "lap_time": float(DEFAULT_TRUTH.lap_time(9, 9, "MEDIUM")) + 1.0,
                               "tyre_age": 9, "compound": "MEDIUM"}])
    opt = Optimizer(sim)
    a, b = opt.best(state()), opt.best(slow)
    assert a.strategy == b.strategy
    assert b.total_time - a.total_time == pytest.approx(slow.laps_remaining * 1.0)


def test_optimizer_matches_brute_force_one_and_two_stops():
    sim = Simulator(DEFAULT_TRUTH, LIMITS)
    st = state(current_lap=20, tyre_age=20)
    opt = Optimizer(sim, max_stops=2)
    best = opt.best(st)
    brute = (np.inf, None)
    comps = st.available_compounds
    for p in range(21, 40):
        for c in comps:
            r = sim.simulate(st, [Stop(p, c)])
            if r.valid and r.total_time < brute[0]:
                brute = (r.total_time, (Stop(p, c),))
    for p1, p2 in itertools.combinations(range(21, 40), 2):
        for c1, c2 in itertools.product(comps, repeat=2):
            r = sim.simulate(st, [Stop(p1, c1), Stop(p2, c2)])
            if r.valid and r.total_time < brute[0]:
                brute = (r.total_time, (Stop(p1, c1), Stop(p2, c2)))
    assert best.total_time == pytest.approx(brute[0])


def test_optimizer_costs_agree_with_simulator():
    sim = Simulator(DEFAULT_TRUTH, LIMITS)
    st = state()
    for cand in Optimizer(sim).optimize(st, top_k=20):
        assert sim.simulate(st, cand.strategy).total_time == pytest.approx(cand.total_time, rel=1e-10)


def test_best_completion_is_never_better_than_optimum():
    sim = Simulator(DEFAULT_TRUTH, LIMITS)
    st = state()
    opt = Optimizer(sim)
    best = opt.best(st)
    comp = opt.best_completion(st, Stop(15, "HARD"))
    assert comp.strategy[0] == Stop(15, "HARD")
    assert comp.total_time >= best.total_time - 1e-9
    assert opt.best_completion(st, best.strategy[0]).total_time == pytest.approx(best.total_time)


def test_stint_limits_enforced():
    sim = Simulator(DEFAULT_TRUTH, {"SOFT": 5, "MEDIUM": 42, "HARD": 55})
    st = state()
    r = sim.simulate(st, [Stop(15, "SOFT")])
    assert not r.valid and any("limit" in e for e in r.errors)
    for c in Optimizer(sim).optimize(st, top_k=50):
        assert sim.simulate(st, c.strategy).valid


def test_no_completion_beats_optimum_for_any_first_stop():
    sim = Simulator(DEFAULT_TRUTH, LIMITS)
    st = state(current_lap=4, tyre_age=4, total_laps=52)
    opt = Optimizer(sim, max_stops=3, three_stop_lap_step=1)
    best = opt.best(st).total_time
    for p in range(5, 52):
        for c in st.available_compounds:
            comp = opt.best_completion(st, Stop(p, c))
            if comp is not None:
                assert comp.total_time >= best - 1e-9
                assert sim.simulate(st, comp.strategy).total_time == pytest.approx(comp.total_time, rel=1e-10)
