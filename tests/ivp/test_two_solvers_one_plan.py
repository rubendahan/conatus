"""Two IVPSolver built on one plan, a user function and a source changing between them.

The second solver kept the operators of the discretization (K = 1 after K became 4: amplitude ratio
1.000 instead of 0.477). Oracles: a solver on a plan discretized after the change (bit for bit), the
closed form of u' + K u = g, and, for the first solver, the same run with nothing changed.
"""
import numpy as np
import pytest

import conatus as cn
from conatus.timestep import IVPSolver

GEOMETRIES = {"box": (lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0.0, 1.0)), "z", (8, 8)),
              "annulus": (lambda: cn.Annulus(inner=1.0, outer=2.0), "r", (8, 8)),
              "shell": (lambda: cn.Shell(1.0, 2.0), "r", (8, 4, 8))}
DT = 0.02


def _plan(geometry, K, g):
    """u' + K(s) u = g, K implicit, g a given field: the lists K and g hold the values."""
    geo, z, N = GEOMETRIES[geometry]
    m = cn.Model(geo())
    m.scalar("u")
    m.given(s=eval(f"lambda {z}: 1.0 + 0 * {z}"),
            g=eval(f"lambda {z}: g[0] + 0 * {z}", {"g": g}))
    m.function("K", lambda x: K[0] * x)
    m.equations("dt(u) + K(s)*u = g")
    return m.discretize(N)


def _solver(plan, scheme="RK443"):
    s = IVPSolver(plan, scheme, DT)
    u = next(v for v in plan.variables if v.name == "u")
    s.set_state({u: lambda *x: 1.0 + 0 * sum(x)})
    return s


def _run(s, n):
    for _ in range(n):
        s.step()
    return np.array(s.X)


@pytest.mark.parametrize("scheme", ["RK443", "SBDF2"])
@pytest.mark.parametrize("geometry", list(GEOMETRIES))
def test_second_solver_is_new_and_the_first_one_unchanged(geometry, scheme):
    K, g = [1.0], [0.0]
    plan = _plan(geometry, K, g)
    first, alone = _solver(plan, scheme), _solver(_plan(geometry, [1.0], [0.0]), scheme)
    _run(first, 3), _run(alone, 3)
    K[0], g[0] = 4.0, 2.0
    second, fresh = _solver(plan, scheme), _solver(_plan(geometry, [4.0], [2.0]), scheme)
    assert first.plan is plan and second.plan is not plan
    for _ in range(5):                                     # both runs in turn
        np.testing.assert_array_equal(_run(first, 1), _run(alone, 1))
        np.testing.assert_array_equal(_run(second, 1), _run(fresh, 1))
    u = np.asarray(second.grid("u"))
    exact = 0.5 + 0.5 * np.exp(-4 * 5 * DT)
    assert abs(u - exact).max() < (1e-5 if scheme == "RK443" else 5e-3)
    if scheme == "RK443":                                  # a new factorization of the first one
        for s in (first, alone):                           # (SBDF2 has a constant step)
            s.set_dt(DT / 2)
    np.testing.assert_array_equal(_run(first, 3), _run(alone, 3))


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
@pytest.mark.parametrize("what", ["function", "source"])
def test_one_change_at_a_time_and_back(geometry, what):
    K, g = [1.0], [2.0]
    plan = _plan(geometry, K, g)
    before = _run(_solver(plan), 3)
    (K if what == "function" else g)[0] = 5.0
    np.testing.assert_array_equal(_run(_solver(plan), 3), _run(_solver(_plan(geometry, list(K), list(g))), 3))
    K[0], g[0] = 1.0, 2.0
    again = _solver(plan)
    assert again.plan is plan, "nothing changed: the plan itself"
    np.testing.assert_array_equal(_run(again, 3), before)


def test_simulation_draws_a_random_function_once():
    """The plan and the solver of one simulate() hold the same version of the function."""
    rng, calls = np.random.default_rng(0), []

    def K(x):
        calls.append(1)
        return (1 + rng.random()) * x
    m = cn.Model(cn.Box(z=cn.walls(0.0, 1.0)))
    m.scalar("u")
    m.given(s=lambda z: 1 + 0 * z)
    m.function("K", K)
    m.equations("dt(u) + K(s)*u = 0")
    for _ in range(2):
        before = len(calls)
        s = m.simulate(N=8, scheme="RK443", dt=DT)
        assert s.solver.plan is s.plan and len(calls) == before + 1
