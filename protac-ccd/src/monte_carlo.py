"""Monte Carlo with simulated annealing, as a layer on top of the energy.

This module knows nothing about proteins, linkers or force fields.  It takes
two callables and drives them:

    mover(state, rng)  ->  (new_state, info)   or (None, info) if impossible
    scorer(state)      ->  energy, or None if the state cannot be scored

That is the interface Dr. Villegas described on 17 December 2026: feed in the
energy from the last step, get back a trial move, hand it to the mover, compute
the energy of what comes back, and hand that to the Monte Carlo.  Keeping the
two sides behind callables means the search can be tested on an analytic
function with no PDB file in sight, which ``selftest`` does.

The protocol follows Villegas et al. 2023 section 2.3:

    4000 steps, starting temperature 3000, time constant 1000, exponential
    cooling, maximum rotation 10 degrees, maximum translation 0.5 Angstrom,
    ten independent runs aggregated.

A note on units.  The acceptance test here is exp(-dE / T) with the energy in
kcal/mol and no Boltzmann constant, so T is a reduced temperature on the same
scale as the energies.  At T = 3000 an uphill move of 100 kcal/mol is accepted
about 97 percent of the time, and by step 4000 the temperature has fallen to
about 55, where the same move is accepted about 16 percent of the time.  That
is the behaviour a cooling schedule is supposed to have, and it only makes
sense on this reading of the constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Defaults from the paper, in one place so the CLI and the tests agree.
DEFAULT_STEPS = 4000
DEFAULT_T_START = 3000.0
DEFAULT_TAU = 1000.0
DEFAULT_MAX_ROTATION = 10.0
DEFAULT_MAX_TRANSLATION = 0.5
DEFAULT_RUNS = 10


@dataclass
class Schedule:
    """Exponential cooling: T(k) = t_start * exp(-k / tau)."""

    steps: int = DEFAULT_STEPS
    t_start: float = DEFAULT_T_START
    tau: float = DEFAULT_TAU
    t_floor: float = 1e-6

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError("a run needs at least one step")
        if self.t_start <= 0.0:
            raise ValueError("the starting temperature must be positive")
        if self.tau <= 0.0:
            raise ValueError("the time constant must be positive")

    def temperature(self, step: int) -> float:
        """Temperature at ``step``, counting from zero."""
        return max(self.t_floor, self.t_start * math.exp(-step / self.tau))

    def describe(self) -> str:
        last = self.temperature(self.steps - 1)
        return (f"{self.steps} steps, T from {self.t_start:g} to {last:.1f}, "
                f"exponential with time constant {self.tau:g}")


@dataclass
class StepRecord:
    """One line of the trace, which is what the CSV and the plots are made of."""

    run: int
    step: int
    temperature: float
    current: float
    proposed: Optional[float]
    best: float
    accepted: bool
    outcome: str            # "downhill", "uphill", "rejected", "no-closure"
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnnealResult:
    """What one run produced."""

    best_state: Any
    best_energy: float
    final_state: Any
    final_energy: float
    trace: List[StepRecord]
    start_energy: float

    @property
    def accepted(self) -> int:
        return sum(1 for r in self.trace if r.accepted)

    @property
    def proposed(self) -> int:
        return len(self.trace)

    @property
    def closure_failures(self) -> int:
        return sum(1 for r in self.trace if r.outcome == "no-closure")

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / len(self.trace) if self.trace else 0.0

    def energies(self) -> np.ndarray:
        """The accepted energy after every step, for plotting."""
        return np.array([r.current for r in self.trace], float)


def accept(delta: float, temperature: float, u: float) -> bool:
    """The Metropolis criterion, with the random number passed in.

    Taking ``u`` as an argument rather than drawing it inside makes the rule
    itself testable: the decision is a pure function of three numbers.
    """
    if delta <= 0.0:
        return True
    if temperature <= 0.0:
        return False
    # exp(-delta / T) underflows to zero for a large uphill move, which is the
    # right answer, so guard the exponent rather than letting it raise.
    exponent = -delta / temperature
    if exponent < -700.0:
        return False
    return u < math.exp(exponent)


def anneal(initial_state: Any,
           scorer: Callable[[Any], Optional[float]],
           mover: Callable[[Any, np.random.Generator],
                           Tuple[Optional[Any], Dict[str, Any]]],
           schedule: Optional[Schedule] = None,
           rng: Optional[np.random.Generator] = None,
           run: int = 0,
           on_step: Optional[Callable[[StepRecord], None]] = None
           ) -> AnnealResult:
    """One simulated annealing run.

    ``scorer`` returns None for a state that cannot be scored and ``mover``
    returns None for a move that cannot be made.  Both are rejected outright
    rather than being given an invented energy, which is what the published
    protocol does with a step whose linker will not close.
    """
    schedule = schedule or Schedule()
    rng = rng if rng is not None else np.random.default_rng()

    current_energy = scorer(initial_state)
    if current_energy is None:
        raise ValueError("the starting state could not be scored, so there is "
                         "nothing to anneal from")
    current_state = initial_state
    best_state, best_energy = initial_state, current_energy
    start_energy = current_energy
    trace: List[StepRecord] = []

    for k in range(schedule.steps):
        temperature = schedule.temperature(k)
        candidate, info = mover(current_state, rng)
        proposed: Optional[float] = None
        outcome = "no-closure"
        took = False

        if candidate is not None:
            proposed = scorer(candidate)
            if proposed is None:
                outcome = "no-closure"
            else:
                delta = proposed - current_energy
                took = accept(delta, temperature, float(rng.random()))
                if took:
                    outcome = "downhill" if delta <= 0.0 else "uphill"
                    current_state, current_energy = candidate, proposed
                    if proposed < best_energy:
                        best_state, best_energy = candidate, proposed
                else:
                    outcome = "rejected"

        record = StepRecord(run=run, step=k, temperature=temperature,
                            current=current_energy, proposed=proposed,
                            best=best_energy, accepted=took, outcome=outcome,
                            info=info)
        trace.append(record)
        if on_step is not None:
            on_step(record)

    return AnnealResult(best_state=best_state, best_energy=best_energy,
                        final_state=current_state, final_energy=current_energy,
                        trace=trace, start_energy=start_energy)


def anneal_many(initial_state: Any,
                scorer: Callable[[Any], Optional[float]],
                mover: Callable[[Any, np.random.Generator],
                                Tuple[Optional[Any], Dict[str, Any]]],
                runs: int = DEFAULT_RUNS,
                schedule: Optional[Schedule] = None,
                seed: int = 0,
                on_step: Optional[Callable[[StepRecord], None]] = None,
                on_run: Optional[Callable[[int, AnnealResult], None]] = None
                ) -> List[AnnealResult]:
    """Several independent runs from the same start, as the paper aggregates.

    Each run gets its own generator seeded from ``seed``, so the whole set is
    reproducible and any single run can be repeated on its own.
    """
    if runs < 1:
        raise ValueError("at least one run is needed")
    out: List[AnnealResult] = []
    for r in range(runs):
        rng = np.random.default_rng([seed, r])
        result = anneal(initial_state, scorer, mover, schedule=schedule,
                        rng=rng, run=r, on_step=on_step)
        out.append(result)
        if on_run is not None:
            on_run(r, result)
    return out


def best_of(results: Sequence[AnnealResult]) -> AnnealResult:
    """The run that found the lowest energy."""
    if not results:
        raise ValueError("no runs to choose from")
    return min(results, key=lambda r: r.best_energy)


def summarise(results: Sequence[AnnealResult]) -> Dict[str, float]:
    """Aggregate numbers across runs, for the report line and the tests."""
    if not results:
        raise ValueError("no runs to summarise")
    best = np.array([r.best_energy for r in results], float)
    final = np.array([r.final_energy for r in results], float)
    rate = np.array([r.acceptance_rate for r in results], float)
    fails = np.array([r.closure_failures for r in results], float)
    return {"runs": float(len(results)),
            "start": float(results[0].start_energy),
            "best": float(best.min()),
            "best_median": float(np.median(best)),
            "best_worst": float(best.max()),
            "final_median": float(np.median(final)),
            "acceptance_median": float(np.median(rate)),
            "closure_failure_median": float(np.median(fails)),
            "steps": float(len(results[0].trace))}
