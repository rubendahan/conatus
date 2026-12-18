""" (open since 0.3.1, closed): the primitive-period check of the 1-D ECS orbit
finder divided the distance d_k = min_s ‖(R) τ_s u(T/k) − u(0)‖ by ‖u‖, so an orbit of excursion 1
about a mean state of 1e9 read as repeated whenever the accuracy of the solve times ‖u‖ exceeded
the excursion (here a residual of 1e-10: every k "repeated", the largest one, 8, reported).

Oracle: the states are written down here in closed form on the solver's Fourier grid, one lap of a
period-n orbit (not repeated) or two laps of a period-n/2 orbit; the mean only moves the origin.
The shared rule (``conatus._periods``): a repetition when d_k is below the accuracy of the states,
"not judged" when the excursion of the orbit is not above that accuracy.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from conatus.ecs import FourierOps, ks_solver
from conatus.ecs.solutions import ECSSolution, _guard_multiple

L, N, NSTEPS = 22.0, 32, 16


def _orbit(mean, laps):
    s = ks_solver(L=L, N=N, dealias=1.5, scheme="RK443", timestep=0.01)
    u = s.system.variables[0]
    k1 = 2 * np.pi / L
    states = []
    for j in range(NSTEPS + 1):
        th = 2 * np.pi * laps * j / NSTEPS
        # not a travelling wave: the two modes change shape against each other along the orbit
        s.set_state({u: lambda x, th=th: mean + np.cos(k1 * x) * np.cos(th)
                     + 0.6 * np.sin(2 * k1 * x) * np.sin(th) + 0.3 * np.cos(3 * k1 * x)})
        states.append(np.array(s.X))
    orb = SimpleNamespace(ops=FourierOps(s), nsteps=NSTEPS, reflect=True,   # KS: R validated (GP6 check)
                          flow=lambda T: SimpleNamespace(trajectory=lambda X: states))
    return states, orb


def _sol(X, residual):
    newton = SimpleNamespace(relative_residual=residual, iterations=3)
    return ECSSolution("relative_periodic_orbit", X, {"T": 10.0, "nsteps": NSTEPS}, residual,
                       newton, 0.0)


@pytest.mark.parametrize("mean", [0.0, 1e9, -1e9])
@pytest.mark.parametrize("residual", [1e-15, 1e-10])
def test_one_lap_is_never_read_as_repeated(mean, residual):
    states, orb = _orbit(mean, 1)
    sol = _guard_multiple(_sol(states[0], residual), orb)
    assert sol.status != "repeated" and "repetitions" not in sol.params, sol.notes
    if abs(mean) * residual * 1e3 * np.sqrt(N) > 1.0:          # accuracy above the excursion
        assert any("NOT JUDGED" in n for n in sol.notes)


@pytest.mark.parametrize("mean", [0.0, 1e9])
def test_two_laps_are_found_when_the_accuracy_allows(mean):
    states, orb = _orbit(mean, 2)
    sol = _guard_multiple(_sol(states[0], 1e-15), orb)
    assert sol.status == "repeated" and sol.params["repetitions"] == 2, sol.notes
    assert sol.params["primitive_period"] == pytest.approx(5.0, rel=0, abs=0)
