"""Tests for the Monte Carlo layer.

The point of keeping ``monte_carlo`` behind two callables is that the search
can be checked without a PDB file, a force field or a linker.  Every test here
runs on an analytic function, so a failure means the search is wrong rather
than that some structure would not load.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

import monte_carlo as mc  # noqa: E402


# ---------------------------------------------------------------------------
# the cooling schedule
# ---------------------------------------------------------------------------

def test_the_schedule_starts_at_the_starting_temperature():
    s = mc.Schedule(steps=4000, t_start=3000.0, tau=1000.0)
    assert s.temperature(0) == pytest.approx(3000.0)


def test_the_schedule_cools_exponentially():
    s = mc.Schedule(steps=4000, t_start=3000.0, tau=1000.0)
    # After one time constant the temperature has fallen by a factor of e.
    assert s.temperature(1000) == pytest.approx(3000.0 / math.e)
    assert s.temperature(2000) == pytest.approx(3000.0 / math.e ** 2)


def test_the_schedule_never_increases():
    s = mc.Schedule(steps=500, t_start=100.0, tau=50.0)
    t = [s.temperature(k) for k in range(500)]
    assert all(b <= a for a, b in zip(t, t[1:]))


def test_the_schedule_rejects_nonsense():
    with pytest.raises(ValueError):
        mc.Schedule(steps=0)
    with pytest.raises(ValueError):
        mc.Schedule(t_start=-1.0)
    with pytest.raises(ValueError):
        mc.Schedule(tau=0.0)


# ---------------------------------------------------------------------------
# the acceptance rule
# ---------------------------------------------------------------------------

def test_a_downhill_move_is_always_accepted():
    for u in (0.0, 0.5, 0.999999):
        assert mc.accept(-1.0, 1.0, u) is True
    # Exactly flat counts as downhill, which is the usual convention.
    assert mc.accept(0.0, 1.0, 0.999999) is True


def test_an_uphill_move_follows_the_boltzmann_factor():
    delta, temperature = 10.0, 5.0
    p = math.exp(-delta / temperature)          # about 0.1353
    assert mc.accept(delta, temperature, p * 0.99) is True
    assert mc.accept(delta, temperature, p * 1.01) is False


def test_the_acceptance_probability_matches_the_boltzmann_factor_in_bulk():
    rng = np.random.default_rng(0)
    delta, temperature, n = 4.0, 2.0, 200_000
    taken = sum(mc.accept(delta, temperature, float(rng.random()))
                for _ in range(n))
    expected = math.exp(-delta / temperature)   # about 0.1353
    assert taken / n == pytest.approx(expected, abs=0.005)


def test_a_hot_run_accepts_more_than_a_cold_one():
    rng = np.random.default_rng(1)
    hot = sum(mc.accept(50.0, 3000.0, float(rng.random())) for _ in range(5000))
    cold = sum(mc.accept(50.0, 55.0, float(rng.random())) for _ in range(5000))
    assert hot > cold


def test_a_huge_uphill_move_is_refused_without_overflowing():
    # exp(-1e6) underflows; the answer is "no", not an exception.
    assert mc.accept(1e6, 1.0, 1e-300) is False
    assert mc.accept(1.0, 0.0, 0.0) is False


# ---------------------------------------------------------------------------
# the search itself, on a function whose minimum is known
# ---------------------------------------------------------------------------

def _quadratic_problem(centre=np.array([3.0, -2.0]), step=0.5):
    """A bowl with its minimum at ``centre``, value zero there."""

    def scorer(x):
        return float(np.sum((np.asarray(x) - centre) ** 2))

    def mover(x, rng):
        return np.asarray(x) + rng.normal(scale=step, size=2), {}

    return scorer, mover, centre


def test_the_search_finds_the_minimum_of_a_bowl():
    scorer, mover, centre = _quadratic_problem()
    start = np.array([20.0, 20.0])
    result = mc.anneal(start, scorer, mover,
                       schedule=mc.Schedule(steps=3000, t_start=50.0, tau=500.0),
                       rng=np.random.default_rng(0))
    assert result.best_energy < result.start_energy
    assert result.best_energy < 1.0
    assert np.allclose(result.best_state, centre, atol=1.0)


def test_the_best_state_is_the_lowest_one_in_the_trace():
    scorer, mover, _ = _quadratic_problem()
    result = mc.anneal(np.array([10.0, 10.0]), scorer, mover,
                       schedule=mc.Schedule(steps=400, t_start=20.0, tau=100.0),
                       rng=np.random.default_rng(3))
    assert result.best_energy == pytest.approx(min(r.current for r in result.trace))
    assert scorer(result.best_state) == pytest.approx(result.best_energy)


def test_the_best_energy_never_increases_along_the_run():
    scorer, mover, _ = _quadratic_problem()
    result = mc.anneal(np.array([10.0, 10.0]), scorer, mover,
                       schedule=mc.Schedule(steps=500, t_start=20.0, tau=100.0),
                       rng=np.random.default_rng(4))
    best = [r.best for r in result.trace]
    assert all(b <= a for a, b in zip(best, best[1:]))


def test_the_trace_has_one_record_per_step():
    scorer, mover, _ = _quadratic_problem()
    result = mc.anneal(np.array([1.0, 1.0]), scorer, mover,
                       schedule=mc.Schedule(steps=137, t_start=5.0, tau=50.0),
                       rng=np.random.default_rng(5))
    assert len(result.trace) == 137
    assert [r.step for r in result.trace] == list(range(137))


def test_the_same_seed_gives_the_same_run():
    scorer, mover, _ = _quadratic_problem()
    out = []
    for _ in range(2):
        out.append(mc.anneal(np.array([8.0, 8.0]), scorer, mover,
                             schedule=mc.Schedule(steps=200, t_start=10.0,
                                                  tau=80.0),
                             rng=np.random.default_rng(7)))
    assert out[0].best_energy == out[1].best_energy
    assert [r.current for r in out[0].trace] == [r.current for r in out[1].trace]


def test_different_seeds_give_different_runs():
    scorer, mover, _ = _quadratic_problem()
    a = mc.anneal(np.array([8.0, 8.0]), scorer, mover,
                  schedule=mc.Schedule(steps=200, t_start=10.0, tau=80.0),
                  rng=np.random.default_rng(1))
    b = mc.anneal(np.array([8.0, 8.0]), scorer, mover,
                  schedule=mc.Schedule(steps=200, t_start=10.0, tau=80.0),
                  rng=np.random.default_rng(2))
    assert [r.current for r in a.trace] != [r.current for r in b.trace]


def test_annealing_beats_a_cold_start_on_a_rugged_landscape():
    """The whole reason for a temperature: escaping a local minimum.

    This landscape is a wide bowl with a ripple in it, started inside a ripple
    far from the true minimum.  At zero temperature the search cannot climb out.
    """
    def scorer(x):
        v = float(np.asarray(x)[0])
        return 0.02 * v * v + 3.0 * math.cos(3.0 * v)

    def mover(x, rng):
        return np.asarray(x) + rng.normal(scale=0.3, size=1), {}

    start = np.array([9.0])
    warm = mc.anneal(start, scorer, mover,
                     schedule=mc.Schedule(steps=2000, t_start=8.0, tau=400.0),
                     rng=np.random.default_rng(11))
    frozen = mc.anneal(start, scorer, mover,
                       schedule=mc.Schedule(steps=2000, t_start=1e-9, tau=400.0),
                       rng=np.random.default_rng(11))
    assert warm.best_energy < frozen.best_energy


# ---------------------------------------------------------------------------
# refusals and failures
# ---------------------------------------------------------------------------

def test_a_move_that_cannot_be_made_is_rejected_not_scored():
    """A linker that will not close must not be given an invented energy."""
    scored = []

    def scorer(x):
        scored.append(x)
        return float(x)

    def mover(_x, _rng):
        return None, {"closed": False}

    result = mc.anneal(5.0, scorer, mover, schedule=mc.Schedule(steps=50),
                       rng=np.random.default_rng(0))
    assert len(scored) == 1                       # only the starting state
    assert result.closure_failures == 50
    assert result.accepted == 0
    assert result.best_energy == 5.0
    assert all(r.outcome == "no-closure" for r in result.trace)


def test_a_state_that_cannot_be_scored_is_rejected():
    """Only the starting state scores; every move leads somewhere unscorable."""
    def scorer(x):
        return float(x) if x <= -1.0 else None

    def mover(x, _rng):
        return x + 1.0, {}

    result = mc.anneal(-1.0, scorer, mover, schedule=mc.Schedule(steps=20),
                       rng=np.random.default_rng(0))
    assert result.accepted == 0
    assert result.best_energy == -1.0
    assert result.final_state == -1.0           # it never moved
    assert all(r.proposed is None for r in result.trace)


def test_an_unscorable_start_raises_rather_than_running():
    with pytest.raises(ValueError):
        mc.anneal(0.0, lambda _x: None, lambda x, _r: (x, {}),
                  schedule=mc.Schedule(steps=5))


# ---------------------------------------------------------------------------
# several runs
# ---------------------------------------------------------------------------

def test_several_runs_are_reproducible_and_differ_from_each_other():
    scorer, mover, _ = _quadratic_problem()
    start = np.array([12.0, 12.0])
    sched = mc.Schedule(steps=150, t_start=10.0, tau=60.0)
    a = mc.anneal_many(start, scorer, mover, runs=4, schedule=sched, seed=0)
    b = mc.anneal_many(start, scorer, mover, runs=4, schedule=sched, seed=0)
    assert [r.best_energy for r in a] == [r.best_energy for r in b]
    assert len({r.best_energy for r in a}) > 1    # the runs really are separate


def test_the_run_index_is_recorded_on_every_step():
    scorer, mover, _ = _quadratic_problem()
    out = mc.anneal_many(np.array([2.0, 2.0]), scorer, mover, runs=3,
                         schedule=mc.Schedule(steps=10, t_start=1.0, tau=5.0),
                         seed=0)
    for k, result in enumerate(out):
        assert {r.run for r in result.trace} == {k}


def test_best_of_returns_the_lowest_run():
    scorer, mover, _ = _quadratic_problem()
    out = mc.anneal_many(np.array([12.0, 12.0]), scorer, mover, runs=5,
                         schedule=mc.Schedule(steps=200, t_start=10.0, tau=80.0),
                         seed=0)
    assert mc.best_of(out).best_energy == min(r.best_energy for r in out)


def test_the_summary_reports_what_the_runs_did():
    scorer, mover, _ = _quadratic_problem()
    out = mc.anneal_many(np.array([12.0, 12.0]), scorer, mover, runs=4,
                         schedule=mc.Schedule(steps=100, t_start=10.0, tau=50.0),
                         seed=0)
    s = mc.summarise(out)
    assert s["runs"] == 4
    assert s["steps"] == 100
    assert s["best"] <= s["best_median"] <= s["best_worst"]
    assert 0.0 <= s["acceptance_median"] <= 1.0
    assert s["best"] < s["start"]


def test_an_empty_set_of_runs_is_an_error():
    with pytest.raises(ValueError):
        mc.summarise([])
    with pytest.raises(ValueError):
        mc.best_of([])
    scorer, mover, _ = _quadratic_problem()
    with pytest.raises(ValueError):
        mc.anneal_many(np.array([0.0, 0.0]), scorer, mover, runs=0)


# ---------------------------------------------------------------------------
# the paper's own numbers
# ---------------------------------------------------------------------------

def test_the_defaults_are_the_published_protocol():
    """Villegas et al. 2023 section 2.3, so a drift in these is visible."""
    assert mc.DEFAULT_STEPS == 4000
    assert mc.DEFAULT_T_START == 3000.0
    assert mc.DEFAULT_TAU == 1000.0
    assert mc.DEFAULT_MAX_ROTATION == 10.0
    assert mc.DEFAULT_MAX_TRANSLATION == 0.5
    assert mc.DEFAULT_RUNS == 10
    s = mc.Schedule()
    assert s.steps == 4000 and s.t_start == 3000.0 and s.tau == 1000.0


def test_the_published_schedule_ends_cold_enough_to_settle():
    """The schedule has to actually anneal, not stay hot for 4000 steps."""
    s = mc.Schedule()
    assert s.temperature(0) == pytest.approx(3000.0)
    end = s.temperature(3999)
    assert 50.0 < end < 60.0
    # A 100 kcal/mol uphill step: almost free at the start, rare at the end.
    assert math.exp(-100.0 / s.temperature(0)) > 0.95
    assert math.exp(-100.0 / end) < 0.20
