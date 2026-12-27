"""Compound interval: the interface condition follows a user function that returns new values.

``dx(K(s)*dx(u))`` on [-1, 0, 1] with K = k1 | k2: u and the flux K u' are continuous at 0. The
closure behind K changes between two runs of one model, and between two solves of one plan. Oracles:
the closed form of the two layers, a model built from scratch (bit for bit), and the leading decay
rate of the piecewise problem.
"""
import numpy as np
import pytest
from scipy.optimize import brentq

import conatus as cn
from conatus.errors import BoundaryConditionError


def _model(k, eq, right):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="layers")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", lambda x: np.where(x < 0, k[0], k[1]))
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=right)
    return m


def _error(sol, k):
    x, u0 = sol.coordinate("x"), k[1] / (k[0] + k[1])
    return np.abs(sol.grid("u") - np.where(x < 0, u0 * (x + 1), 1 + (u0 - 1) * (1 - x))).max()


def _rate(k):
    """Leading eigenvalue of (k u')' = sigma u, u(+-1) = 0, u and k u' continuous at 0."""
    r1, r2 = np.sqrt(k[0]), np.sqrt(k[1])

    def f(w):
        return r1 * np.cos(w / r1) * np.sin(w / r2) + r2 * np.sin(w / r1) * np.cos(w / r2)
    w = np.linspace(1e-3, 20, 4001)
    i = np.flatnonzero(np.sign(f(w[1:])) != np.sign(f(w[:-1])))[0]
    return -brentq(f, w[i], w[i + 1], xtol=1e-14) ** 2


# continuous, a jump appears, the jump moves, it disappears
VALUES = [(1.0, 1.0), (1.0, 10.0), (0.1, 1.0), (1.0, 1.0)]


def _decay(m, k):
    """Decay rate read after 5 leading decay times: the second mode, three times faster, is then 5e-5
    of the first (read at t = 1 it is 4 % of the rate for k = 0.1 | 1)."""
    dt = 0.01 / -_rate(k)
    sim = m.simulate(N=(20, 20), scheme="SBDF2", dt=dt)
    sim.initial(u=lambda x: np.cos(np.pi * x / 2))
    sim.run(until=500 * dt)
    a = np.array(sim.grid("u"))
    sim.run(until=550 * dt)
    b = np.array(sim.grid("u"))
    return np.log(np.abs(b).max() / np.abs(a).max()) / (50 * dt), b


def test_simulations_of_one_model():
    k, eq = [1.0, 1.0], "dt(u) - dx(K(s)*dx(u)) = 0"
    m = _model(k, eq, 0)
    for k[:] in VALUES:
        rate, u = _decay(m, k)
        np.testing.assert_allclose(rate, _rate(k), rtol=1e-3)
        np.testing.assert_array_equal(u, _decay(_model(list(k), eq, 0), k)[1])


def test_boundary_value_problems_of_one_model():
    k = [1.0, 1.0]
    m = _model(k, "dx(K(s)*dx(u)) = 0", 1)
    for k[:] in VALUES:
        assert _error(m.solve((16, 16)), k) < 1e-12


def test_solves_of_one_plan():
    k = [0.1, 1.0]
    plan = _model(k, "dx(K(s)*dx(u)) = 0", 1).discretize((16, 16))
    for k[:] in [(0.1, 1.0), (1.0, 10.0), (3.0, 1.0)]:     # a jump each time: same condition
        assert _error(plan.solve(), k) < 1e-12
    k = [1.0, 1.0]
    plan = _model(k, "dx(K(s)*dx(u)) = 0", 1).discretize((16, 16))
    assert _error(plan.solve(), k) < 1e-12
    k[1] = 10.0                                            # a jump appears: compiled without it
    with pytest.raises(BoundaryConditionError, match="functions and data given now"):
        plan.solve()
