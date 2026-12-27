"""Lot nw53b: each component of a vector or a tensor is judged on its own scale, in the residual, the step and the stated error.

-u'' + (u_x)^2 ex = 2 ex + 2 B ey, u = 0 at both walls: u_x does not depend on B. With one scale for the whole vector, u_x was wrong by
72 % at B = 1e10 with u_y started at its solution (8 % from 0), and "converged". A component that is zero has no size: rounding of the terms of its own equation must not
prevent convergence. Oracle for u_x: a collocation Newton of its own (numpy only); for the large component: exact."""
import warnings

import numpy as np
import pytest

from conatus.errors import CorrectnessWarning
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, diff, dot, interp, lift, outer,
                        unit_vector)
from conatus.reference.evaluate import FieldData
from conatus.solvers import NewtonSolver, PeriodicNewtonSolver

YS = np.linspace(-1, 1, 201)


def _small_component(n=40):
    """-v'' + v^2 = 2, v(-1) = v(1) = 0, on Chebyshev points: values at YS."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.r_[2, np.ones(n - 1), 2] * (-1.0) ** np.arange(n + 1)
    D = np.outer(c, 1 / c) / (x[:, None] - x[None, :] + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    v = 1 - x * x
    for _ in range(12):
        J, r = -D @ D + np.diag(2 * v), -D @ (D @ v) + v * v - 2
        J[[0, -1]], r[[0, -1]] = np.eye(n + 1)[[0, -1]], v[[0, -1]]
        v = v - np.linalg.solve(J, r)
    return np.polynomial.chebyshev.chebval(YS, np.polynomial.chebyshev.chebfit(x, v, n))


def _solved(solver, guess):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = solver.solve(guess, require_convergence=False)
    return sol, [str(q.message) for q in w if issubclass(q.category, CorrectnessWarning)]


def _walls(B, tol, *, N=32, tensor=False, noise=False, damping=1.0, top=0.0, start=0.0, state=None):
    """(solution, warnings, error of the small component, relative error of the large one). ``top``: value of the large component at
    y = 1; ``start``: its guess, start (1 - y^2), 0 at the walls;
    ``state``: coefficients to start from instead."""
    cs = CartesianCoordinates("x", "y")
    y, ex, ey = cs["y"], unit_vector(cs["x"]), unit_vector(cs["y"])
    b = Chebyshev(y, N, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    sig = (cs, cs) if tensor else (cs,)
    u, t1, t2 = Field("u", D, sig), Field("t1", D.without(y), sig), Field("t2", D.without(y), sig)
    small, large = (outer(ex, ex), outer(ey, ey)) if tensor else (ex, ey)
    ux = dot(u, ex)
    # u . (ex ex) . u for a tensor: u_xx^2 along ex ex, and nothing along ey ey
    e = -diff(diff(u, y), y) + (dot(dot(u, small), u) if tensor else ux * ux * ex) - 2 * small - 2 * B * large + lift(t1, b, -1) + lift(t2, b, -2)
    ncc = {}
    if noise:                                  # zero, but for the rounding of terms of size 1
        s = Field("s", D)
        ncc[s] = lambda x, y: np.cos(y)
        e = e + ((ux - s) * (ux + s) - ux * ux + s * s) * large
    pb = NLBVP([u, t1, t2])
    pb.add_equation((e, 0))
    pb.add_equation((interp(u, y, "left"), 0))
    pb.add_equation((interp(u, y, "right"), top * large if top else 0))

    def guess(x, y):
        out = np.zeros((2,) * len(sig) + np.broadcast_shapes(np.shape(x), np.shape(y)))
        out[(0,) * len(sig)], out[(1,) * len(sig)] = 3 * (1 - y * y), start * (1 - y * y)
        return out
    sol, w = _solved(NewtonSolver(pb, tol=tol, damping=damping, max_iterations=60, ncc=ncc),
                     {u: guess if state is None else FieldData(u, state, "coeff")})
    c = np.asarray(sol.coeffs["u"])
    v, h = (np.polynomial.chebyshev.chebval(YS, c[(i,) * len(sig)].ravel()) for i in (0, 1))
    return sol, w, np.abs(v - _small_component()).max(), np.abs(h - B * (1 - YS * YS) - top * (1 + YS) / 2).max() / (B or top or 1)


@pytest.mark.parametrize("known", [False, True], ids=["u_y from 0", "u_y from its solution"])
@pytest.mark.parametrize("damping", [1.0, 0.5])
@pytest.mark.parametrize("B", [10.0 ** p for p in range(13)])
def test_a_large_component_does_not_hide_a_small_one(B, damping, known):
    sol, w, small, large = _walls(B, 1e-8, start=B if known else 0.0, damping=damping)
    assert sol.converged and not w, (w, sol.explain())
    assert small <= 2e-8 and large <= 2e-8, (small, large, sol.explain())
    assert small <= sol.accuracy["u[x]"].error and B * large <= sol.accuracy["u[y]"].error, sol.explain()


@pytest.mark.parametrize("B", [1e6, 1e10])
def test_the_components_of_a_tensor(B):
    sol, w, small, large = _walls(B, 1e-8, tensor=True)
    assert sol.converged and not w and small <= 1e-8 and large <= 1e-8, (small, large, w, sol.explain())
    assert np.abs(np.asarray(sol.coeffs["u"])[0, 1]).max() == 0


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("N,damping", [(32, 1.0), (128, 1.0), (32, 0.5)])
def test_a_component_that_is_zero(noise, N, damping):
    sol, w, small, large = _walls(0.0, 1e-8, N=N, noise=noise, damping=damping)
    assert sol.converged and not w, (w, sol.explain())
    assert small <= 1e-8 and large <= 1e-12, (small, large, sol.explain())


@pytest.mark.parametrize("noise", [False, True])
@pytest.mark.parametrize("top", [1.0, 1e-6, 1e-12, 1e-16])
@pytest.mark.parametrize("start", [0.0, 0.3])
def test_a_wall_value_is_never_taken_for_rounding(top, start, noise):
    """u_y = 0 but for its value at one wall, however small: u_y = top (1 + y) / 2, to 1e-6 of itself or said. With ``noise`` the
    terms of its equation leave a rounding of 1e-16: a value that this rounding does not give to tol is either returned with its error
    stated, or refused (from 0 the step is compared with the value itself), never silent; as for a scalar unknown."""
    sol, w, small, large = _walls(0.0, 1e-8, noise=noise, top=top, start=start)
    out_of_reach = noise and top <= 1e-12
    assert small <= 1e-8 and large * top <= 1e-15, (small, large, sol.explain())
    assert sol.converged or (out_of_reach and w), (w, sol.explain())
    assert large <= 1e-6 or (noise and (w or large * top <= sol.accuracy["u[y]"].error)), (large, w, sol.explain())


@pytest.mark.parametrize("noise", [False, True])
def test_a_violated_wall_condition_is_seen(noise):
    """From the solution for u_y = 0 at the wall, only the condition u_y = 1e-6 is violated: the first residual says so, and is corrected."""
    before = _walls(0.0, 1e-10, noise=noise)[0]
    sol, w, small, large = _walls(0.0, 1e-8, noise=noise, top=1e-6, state=np.asarray(before.coeffs["u"]))
    first = sol.iterations[0]
    assert first.rel_residual > 1e-2 and len(sol.iterations) > 1, (first, sol.explain())
    assert sol.converged and small <= 1e-8 and large <= 1e-6, (small, large, w, sol.explain())


@pytest.mark.parametrize("c,tol", [(0.0, 1e-8), (1e3, 1e-8), (1e6, 1e-6), (1e6, 1e-8), (1e9, 1e-6), (1e9, 1e-10)])
def test_an_offset_carried_by_one_component(c, tol):
    """-u'' + (u_x - c)^2 ex = 2 ex + 2 ey, u_x = c at the walls: converged and silent means u_x - c right to 10 tol."""
    cs = CartesianCoordinates("x", "y")
    y, ex, ey = cs["y"], unit_vector(cs["x"]), unit_vector(cs["y"])
    b = Chebyshev(y, 32, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D, (cs,)), Field("t1", D.without(y), (cs,)), Field("t2", D.without(y), (cs,))
    v = dot(u, ex) - c
    pb = NLBVP([u, t1, t2])
    pb.add_equation((-diff(diff(u, y), y) + v * v * ex + lift(t1, b, -1) + lift(t2, b, -2), 2 * ex + 2 * ey))
    for side in ("left", "right"):
        pb.add_equation((interp(u, y, side), c * ex if c else 0))
    sol, w = _solved(NewtonSolver(pb, tol=tol, max_iterations=60), {u: lambda x, y: np.stack([c + 3 * (1 - y * y), 0 * y])})
    a = np.array(np.asarray(sol.coeffs["u"])[0].ravel())
    a[0] -= c
    err = np.abs(np.polynomial.chebyshev.chebval(YS, a) - _small_component()).max()
    assert not sol.converged or w or err <= 10 * tol, (err, sol.explain())
    assert sol.converged or np.finfo(float).eps * c > tol / 100, (err, sol.explain())
    if sol.converged:
        assert err <= sol.accuracy["u[x]"].error + 1e-13, (err, sol.explain())


@pytest.mark.parametrize("B", [0.0, 1.0, 1e6, 1e10])
@pytest.mark.parametrize("noise", [False, True])
def test_the_components_of_a_periodic_vector(B, noise):
    """-lap(u) + (1 + q) u + (u_x)^3 ex = F, q = 0.3 cos y, with u_x = cos x and u_y = B sin x (without q every shift along y is a solution).
    ``noise``: terms of size 1 along y that cancel for every u_x. With u_y = 0 nothing else is left there, and the solver may warn
    that u_x is hidden by what cancels, though its error is right; with s = the solution it warns of u_x - s, as for a scalar."""
    cs = CartesianCoordinates("x", "y")
    x, ex, ey = cs["x"], unit_vector(cs["x"]), unit_vector(cs["y"])
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2), RealFourier(cs["y"], 4, (0, 2 * np.pi), dealias=2)])
    u, F, s, q = Field("u", D, (cs,)), Field("F", D, (cs,)), Field("s", D), Field("q", D)
    ux = dot(u, ex)
    e = -diff(diff(u, x), x) - diff(diff(u, cs["y"]), cs["y"]) + u + q * u + ux * ux * ux * ex - F
    ncc = {F: lambda x, y: np.stack([(2 + 0.3 * np.cos(y)) * np.cos(x) + np.cos(x) ** 3, (2 + 0.3 * np.cos(y)) * B * np.sin(x)]),
           q: lambda x, y: 0.3 * np.cos(y) + 0 * x}
    if noise:
        ncc[s] = lambda x, y: np.cos(x) + 0.4 * np.cos(2 * x) + 0 * y
        e = e + ((ux - s) * (ux + s) - ux * ux + s * s) * ey
    pb = NLBVP([u])
    pb.add_equation((e, 0))
    sol, w = _solved(PeriodicNewtonSolver(pb, tol=1e-8, max_iterations=60, ncc=ncc),
                     {u: lambda x, y: np.stack([1.4 * np.cos(x) + 0 * y, 0 * x * y])})
    g = np.asarray(sol.grid("u"))[..., 0]
    X = 2 * np.pi * np.arange(g.shape[1]) / g.shape[1]
    assert sol.converged, (w, sol.explain())
    assert not w or (noise and B == 0 and all("u[x]" in m and "cancel" in m for m in w)), (w, sol.explain())
    assert np.abs(g[0] - np.cos(X)).max() <= sol.accuracy["u[x]"].error + 1e-14, sol.explain()
    assert np.abs(g[0] - np.cos(X)).max() <= 1e-8 and np.abs(g[1] - B * np.sin(X)).max() <= 1e-8 * max(B, 1.0), sol.explain()
