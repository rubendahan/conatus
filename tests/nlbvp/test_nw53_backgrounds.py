"""Lot nw53: "converged" means the deviation the equations are written for, and an accurate solve is not
refused because of how its equation is written.

1. T = theta + c w(x), r theta - (1 + d^2)^2 theta - theta^3 = 0 in PeriodicNewtonSolver: converged with theta
   9.6e-4 off (c = 1e4, tol 1e-6; c = 1e6, tol 1e-8), 4.6 off (c = 1e9), and the guess itself returned after 0
   iterations (c = 1e12). Oracle: theta alone, a NumPy cosine-Galerkin Newton.
2. NewtonSolver, (U - c w)'' + lam exp(U - c w) = 0 with w = z and sin 3z: accurate to 1e-13 and refused at tol
   1e-6, or an NCC refused as unresolved at c = 1e6. Oracle: the closed Bratu form.
3. The equation times a factor (K, a number, minus one, a coefficient field, or written on the right-hand side):
   same verdict and iterations as without it. Oracles: 1 / (1 + x), Bratu, scipy solve_bvp for Allen-Cahn.
4. An offset 1e6 to 1e12 on u'' - u^3 = f with Robin conditions: the rounding of the iterate no longer grows
   until its coefficient is refused. Oracle: the manufactured solution.
Controls: no background, a small one, the trivial state T = c w, u (1 - u) with u close to 1.
"""
import functools
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_bvp
from scipy.optimize import root

from conatus.errors import CorrectnessWarning
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, RealFourier, diff, exp,
                        interp, lift)
from conatus.solvers import NewtonSolver, PeriodicNewtonSolver, PhaseCondition

from . import nlbvp_cases as NC

EPS = np.finfo(float).eps
AMP = 0.7 * np.sqrt(0.4 / 3)
XS = np.linspace(-1, 1, 1001)


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


# ---------------------------------------------------------------------------------------------- 1
@functools.lru_cache
def _theta_galerkin(r=0.1, K=31, M=256):
    ks = np.arange(1, K + 1, 2)
    C = np.cos(np.outer(ks, 2 * np.pi * np.arange(M) / M))
    a0 = np.zeros(ks.size)
    a0[0] = AMP
    return ks, root(lambda a: (r - (1 - ks ** 2) ** 2) * a - 2 / M * (C @ ((a @ C) ** 3)), a0, tol=1e-15).x


def _rolls(c, tol, *, K=1.0, S=1.0, T0=0.0, damping=1.0, guess=1.0, w=lambda X: np.cos(2 * X)):
    """The solve for S T = theta + c w + T0 and the error of theta over its size."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T, W = Field("T", D), Field("w", D)
    th = Parameter("S", S) * T - Parameter("c", c) * W - Parameter("T0", T0)
    lin = th + diff(diff(th, x), x)
    k = Parameter("K", K)
    pb = NLBVP([T])
    pb.add_equation((k * Parameter("r", 0.1) * th - k * (lin + diff(diff(lin, x), x)) - k * th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=damping, max_iterations=40 if damping == 1 else 1000, ncc={W: w},
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    sol = _quiet(s.solve, {T: lambda X: (c * w(X) + T0 + guess * AMP * np.cos(X)) / S}, require_convergence=False)
    X = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ks, a = _theta_galerkin()
    ref = a @ np.cos(np.outer(ks, X))
    th_ = S * np.asarray(sol.grid("T")).ravel() - c * w(X) - T0
    return sol, float(np.abs(th_ - ref).max() / np.abs(ref).max())


@pytest.mark.parametrize("c", [1e4, 1e6, 1e7, 1e8, 1e9])
@pytest.mark.parametrize("tol", [1e-11, 1e-8, 1e-6])
def test_background_converged_means_the_deviation(c, tol):
    from conatus.errors import ConatusError
    try:
        sol, err = _rolls(c, tol)
    except ConatusError:
        assert EPS * c > tol                          # a typed refusal only where tol is out of reach
        return
    reach = EPS * c / 0.37                            # the rounding of c w over theta
    if sol.converged:
        assert err <= 10 * max(tol, reach) and reach <= 2 * tol, (err, sol.explain())
    else:
        assert any("rounding" in n and "write the equations" in n for n in sol.notes), sol.notes
    if reach <= tol / 20:
        assert sol.converged, sol.explain()


@pytest.mark.parametrize("c", [1e12, 1e15])
def test_background_beyond_the_unknown_is_never_silent(c):
    """eps c is above tol x theta: the guess was "converged" after 0 iterations, silently."""
    from conatus.errors import ConatusError
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        cs = CartesianCoordinates("x")
        x = cs["x"]
        D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
        T, wf = Field("T", D), Field("w", D)
        th = T - Parameter("c", c) * wf
        lin = th + diff(diff(th, x), x)
        pb = NLBVP([T])
        pb.add_equation((Parameter("r", 0.1) * th - lin - diff(diff(lin, x), x) - th * th * th, 0))
        s = PeriodicNewtonSolver(pb, tol=1e-8, max_iterations=40, ncc={wf: lambda X: np.cos(2 * X)},
                                 phase=PhaseCondition(T, x, kind="sin1", equation=0))
        try:
            sol = s.solve({T: lambda X: c * np.cos(2 * X) + AMP * np.cos(X)}, require_convergence=False)
        except ConatusError:
            return
    assert any(issubclass(q.category, CorrectnessWarning) for q in W), sol.explain()


@pytest.mark.parametrize("kw", [{"K": 1e6}, {"K": 1e12}, {"S": 1e6}, {"S": 1e12}, {"T0": 1e3}, {"damping": 0.5},
                                {"damping": 0.1}, {"w": lambda X: np.exp(np.cos(2 * X))}],
                         ids=["K1e6", "K1e12", "S1e6", "S1e12", "T0", "damping0.5", "damping0.1", "exp_cos"])
def test_background_neighbours(kw):
    sol, err = _rolls(1e4, 1e-6, **kw)
    assert sol.converged and err <= 1e-5, (err, sol.explain())


@pytest.mark.parametrize("c,its", [(0.0, 7), (1.0, 7), (1e2, 7)])
def test_no_or_small_background_control(c, its):
    sol, err = _rolls(c, 1e-8)
    assert sol.converged and err < 1e-10 and len(sol.iterations) - 1 <= its, sol.explain()
    assert [q[:16] for q in sol.notes] == ["resolution check"] and "UNDER" not in sol.notes[0], sol.explain()       # nothing else to say


def test_background_changed_between_two_solves():
    """The same solver, its parameter c moved from 0 to 1e9: the second solve sees the new background."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T, W = Field("T", D), Field("w", D)
    th = T - Parameter("c", 0.0) * W
    lin = th + diff(diff(th, x), x)
    pb = NLBVP([T])
    pb.add_equation((0.1 * th - lin - diff(diff(lin, x), x) - th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=1e-8, max_iterations=40, ncc={W: lambda X: np.cos(2 * X)}, params={"c": 0.0},
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    assert _quiet(s.solve, {T: lambda X: AMP * np.cos(X)}, require_convergence=False).converged
    s.params["c"] = 1e12
    sol = _quiet(s.solve, {T: lambda X: 1e12 * np.cos(2 * X) + AMP * np.cos(X)}, require_convergence=False)
    assert not sol.converged, sol.explain()


def test_trivial_state_on_a_background_is_accepted_and_said():
    """T = c w exactly (theta = 0): converged, with a note that nothing is known below eps c (the warning is
    checked at c = 1e15 above)."""
    sol, _ = _rolls(1e6, 1e-8, guess=0.0)
    assert sol.converged and any("rounding of the terms that cancel" in n for n in sol.notes), sol.explain()


# ---------------------------------------------------------------------------------------------- 2
def _bratu_on(kind, c, tol, N=64, lam=0.5):
    fw = {"z": lambda z: z, "sin": lambda z: np.sin(3 * z)}[kind]
    cs = CartesianCoordinates("z")
    z = cs["z"]
    b = Chebyshev(z, N, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    U, W, t1, t2 = Field("U", D), Field("W", D), Field("t1", D.without(z)), Field("t2", D.without(z))
    u = U - Parameter("c", c) * W
    pb = NLBVP([U, t1, t2])
    pb.add_equation((diff(diff(u, z), z) + Parameter("lam", lam) * exp(u) + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(U, z, -1), c * float(fw(-1.0))))
    pb.add_equation((interp(U, z, 1), c * float(fw(1.0))))
    sol = _quiet(NewtonSolver(pb, tol=tol, max_iterations=40, ncc={W: fw}).solve,
                 {U: lambda zz: c * fw(zz) + 0.1 * (1 - zz * zz)}, require_convergence=False)
    zz = np.cos(np.pi * (np.arange(N) + 0.5) / N)
    ex = NC.bratu_exact(lam, zz)[0]
    uu = np.polynomial.chebyshev.chebval(zz, np.asarray(sol.coeffs["U"]).ravel()) - c * fw(zz)
    return sol, float(np.abs(uu - ex).max() / np.abs(ex).max())


@pytest.mark.parametrize("kind", ["z", "sin"])
@pytest.mark.parametrize("c,tol", [(0.0, 1e-11), (1e2, 1e-11), (1e2, 1e-6), (1e4, 1e-8), (1e4, 1e-6), (1e6, 1e-6)])
def test_bratu_on_a_background_converges(kind, c, tol):
    sol, err = _bratu_on(kind, c, tol)
    assert sol.converged and err <= tol, (err, sol.explain())


@pytest.mark.parametrize("kind", ["z", "sin"])
def test_bratu_on_a_background_out_of_reach(kind):
    sol, err = _bratu_on(kind, 1e6, 1e-11)
    assert not sol.converged and err < 1e-6, (err, sol.explain())


# ---------------------------------------------------------------------------------------------- 3
@functools.lru_cache
def _allen_ref(ep):
    g = np.linspace(-1, 1, 401)
    y0 = np.vstack([np.tanh(g / (np.sqrt(2) * ep)), 1 / (np.sqrt(2) * ep) / np.cosh(g / (np.sqrt(2) * ep)) ** 2])
    return solve_bvp(lambda x, y: np.vstack([y[1], (y[0] ** 3 - y[0]) / ep ** 2]),
                     lambda a, b: np.array([a[0] + 1, b[0] - 1]), g, y0, tol=1e-12, max_nodes=200000).sol(XS)[0]


FORMS = ["minus", "two", "third", "right", "field"] + [f"K{k}" for k in ("1e-12", "1e-6", "1", "1e6", "1e12")]


@functools.lru_cache
def _written(case, form, tol):
    """(solution, error) of the case with its equation written as ``form``."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 64, (0, 1) if case == "cubic" else (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    u, G, t1, t2 = Field("u", D), Field("G", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    u2 = diff(diff(u, x), x)
    if case == "allen":
        core, bc, ex = Parameter("p", 0.04) * u2 + u - u * u * u, (-1, 1), _allen_ref(0.2)
        g = lambda X: np.tanh(X / (np.sqrt(2) * 0.2))  # noqa: E731
    elif case == "bratu":
        core, bc, ex = u2 + Parameter("p", 0.5) * exp(u), (0, 0), NC.bratu_exact(0.5, XS)[0]
        g = lambda X: 0.98 * NC.bratu_exact(0.5, X)[0]  # noqa: E731
    else:
        core, bc, ex = u2 - 2 * u * u * u, (1, 0.5), 1 / (1 + (XS + 1) / 2)
        g = lambda X: 1 - 0.5 * X  # noqa: E731
    tau = lift(t1, b, -1) + lift(t2, b, -2)
    eq = {"plain": lambda: (core + tau, 0), "minus": lambda: (-core + tau, 0), "two": lambda: (2 * core + tau, 0),
          "third": lambda: (core / 3 + tau, 0), "right": lambda: (tau, core), "field": lambda: (G * core + tau, 0)}.get(
        form, lambda: (Parameter("K", float(form[1:])) * core + tau, 0))()
    pb = NLBVP([u, t1, t2])
    pb.add_equation(eq)
    pb.add_equation((interp(u, x, "left"), bc[0]))
    pb.add_equation((interp(u, x, "right"), bc[1]))
    sol = _quiet(NewtonSolver(pb, tol=tol, max_iterations=50, ncc={G: lambda X: 2 + X * X} if form == "field" else None).solve,
                 {u: g}, require_convergence=False)
    return sol, float(np.abs(np.polynomial.chebyshev.chebval(XS, np.asarray(sol.coeffs["u"]).ravel()) - ex).max())


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("case,tol", [("allen", 1e-6), ("allen", 1e-10), ("bratu", 1e-11), ("cubic", 1e-12)])
def test_a_factor_of_the_equation_changes_nothing(case, form, tol):
    """The same iterations until the residual is within tol, and the same final error. The steps after that are not
    compared: they are rounding (5e-13 here) and Newton stops when they no longer shrink, which is chance. With the guess
    moved by 1e-15 one and the same form takes 4 to 7 iterations (allen, 1e-10: 286 solves, before and after the change that
    forms products of coefficients whole, 104 of 143 with 4 iterations in both), all converged, 3.5e-12 to 7.5e-12 off."""
    def before(s):
        return sum(i.rel_residual > tol for i in s.iterations)
    sol0, err0 = _written(case, "plain", tol)
    sol, err = _written(case, form, tol)
    assert sol0.converged and sol.converged, sol.explain()
    assert err <= max(2 * err0, 1e-10), (err, err0)
    assert abs(before(sol) - before(sol0)) <= (1 if form == "field" else 0), sol.explain()
    assert len(sol.iterations) <= before(sol) + 6, sol.explain()
    assert not any("cancel" in n for n in sol.notes), sol.notes


# ---------------------------------------------------------------------------------------------- 4
@pytest.mark.parametrize("c,bound", [(0.0, 1e-12), (1e3, 1e-11), (1e6, 1e-8), (1e9, 1e-5), (1e12, 1e-2)])
def test_offset_rounding_does_not_grow(c, bound):
    """v'' - v^3 = f with v = cos(2 z) + z / 2 on [0, 1], v'(0) and v'(1) + 2 v(1) given, for the unknown u = v + c."""
    def v(z):
        return np.cos(2 * z) + z / 2
    cs = CartesianCoordinates("z")
    z = cs["z"]
    b = Chebyshev(z, 24, (0, 1), dealias=1)
    D = Domain(cs, [b])
    u, F, t1, t2 = Field("u", D), Field("f", D), Field("t1", D.without(z)), Field("t2", D.without(z))
    w = u - Parameter("c", c)
    pb = NLBVP([u, t1, t2])
    pb.add_equation((diff(diff(u, z), z) - w * w * w - F + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(diff(u, z), z, "left"), 0.5))
    pb.add_equation((interp(diff(u, z), z, "right") + 2 * interp(u, z, "right"),
                     -2 * np.sin(2.0) + 0.5 + 2 * v(1.0) + 2 * c))
    s = NewtonSolver(pb, tol=1e-11, max_iterations=30, ncc={F: lambda q: -4 * np.cos(2 * q) - v(q) ** 3})
    sol = _quiet(s.solve, {u: lambda q: c + v(q) + 0.2 * q * (1 - q)}, require_convergence=False)
    q = 0.5 * (1 + np.cos(np.pi * (np.arange(24) + 0.5) / 24))
    a = np.array(np.asarray(sol.coeffs["u"]).ravel(), dtype=float)
    a[0] -= c
    err = float(np.abs(np.polynomial.chebyshev.chebval(2 * q - 1, a) - v(q)).max())
    assert err < bound, (err, sol.explain())
    assert sol.converged == (c <= 1e3), sol.explain()


# ---------------------------------------------------------------------------------------------- damped steps
@pytest.mark.parametrize("d,delta,tol", [(0.1, 1e-6, 1e-12), (0.05, 1e-8, 1e-12), (1.0, 1e-8, 1e-12)])
def test_damped_fold_within_tol(d, delta, tol):
    """Bratu, upper branch at lambda_c (1 - delta), within tol + 2 eps / sqrt(delta) (rounding amplified by the
    fold). The case that failed before by 5 times that, damping 0.01, takes a minute: acceptance f1212."""
    lam = NC.bratu_lambda_c() * (1 - delta)
    a = np.longdouble(NC.bratu_exact(lam, XS, "upper")[1])
    for _ in range(4):                                # the double root is only good to eps / sqrt(delta)
        a = a - (2 * a * a / np.cosh(a) ** 2 - np.longdouble(lam)) / (4 * a / np.cosh(a) ** 2 * (1 - a * np.tanh(a)))
    ex = np.asarray(2 * np.log(np.cosh(a) / np.cosh(a * XS)), float)
    pb, o = NC.bratu(64, lam)
    sol = _quiet(NewtonSolver(pb, tol=tol, damping=d, max_iterations=1000).solve,
                 {o["u"]: lambda x: 1.02 * NC.bratu_exact(lam, x, "upper")[0]}, require_convergence=False)
    err = float(np.abs(np.polynomial.chebyshev.chebval(XS, np.asarray(sol.coeffs["u"]).ravel()) - ex).max() / np.abs(ex).max())
    assert sol.converged and err <= tol + 2 * EPS / np.sqrt(delta), (err, sol.explain()[-600:])


@pytest.mark.parametrize("part", [1e-6, 1e-4])
def test_small_deviation_is_not_taken_for_the_trivial_state(part):
    """The door of the test above is for theta = 0 to rounding: a guess with theta = part x its size at c = 1e6, just
    above the rounding of c w (1.4e-8 here, 64 eps c), must not come back as the answer."""
    c = 1e6
    assert part * AMP > EPS * c
    sol, _ = _rolls(c, 1e-8, guess=part)
    assert len(sol.iterations) > 1 or not sol.converged, sol.explain()


def test_periodic_exponential_of_a_large_background_is_solved():
    """T'' - T - exp(T - c w)/2 = F with T = v + c w, c = 1e4: the set-up tested the translation invariance on data
    far from c w, where the exponential overflows, and raised OptionError. Oracle: the manufactured v."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    T, W, F = Field("T", D), Field("w", D), Field("F", D)
    c = 1e4
    v = T - Parameter("c", c) * W
    pb = NLBVP([T])
    pb.add_equation((diff(diff(v, x), x) - v - 0.5 * exp(v) - F, 0))
    s = PeriodicNewtonSolver(pb, tol=1e-6, max_iterations=30, ncc={
        W: lambda X: np.cos(2 * X), F: lambda X: -2 * np.cos(X) - 0.5 * np.exp(np.cos(X))})
    sol = _quiet(s.solve, {T: lambda X: c * np.cos(2 * X) + 0.8 * np.cos(X)}, require_convergence=False)
    X = 2 * np.pi * np.arange(32) / 32
    err = float(np.abs(np.asarray(sol.grid("T")).ravel() - c * np.cos(2 * X) - np.cos(X)).max())
    assert sol.converged and err <= sol.accuracy["T"].error <= 1e-6, (err, sol.explain())


def test_an_iterate_that_passed_survives_a_refused_jacobian(monkeypatch):
    """The solver goes on after an iterate that passes, to bring its error down; the Jacobian of a later one can be
    refused (second held-out set, (v^2 v')' expanded by hand: RankError at k = 19, right at k = 2 on 0.5.2)."""
    from conatus.errors import ConatusError
    from conatus.solvers import nlbvp as M
    sol, _ = _bratu_on("sin", 1e6, 1e-6)
    last, check = len(sol.iterations) - 1, NewtonSolver._checked_plan

    def refused(self, coeffs, k, iterations):
        if k == last:
            raise M.RankError("refused for the test")
        return check(self, coeffs, k, iterations)
    monkeypatch.setattr(NewtonSolver, "_checked_plan", refused)
    try:
        cut, _ = _bratu_on("sin", 1e6, 1e-6)
    except ConatusError as e:
        pytest.fail(f"the iterate that passed was lost: {e}")
    assert len(cut.iterations) == last and cut.accuracy["U"].error >= 1e-16 and cut.notes, cut.explain()


def test_an_error_above_tol_times_the_background_itself_is_not_converged():
    """The cube of T - c w expanded by hand at c = 1e7, tol 1e-4: 1e3 off on a deviation of size 0.4, stated 3e4, above
    10 tol x c. The size of the deviation cannot be read in this writing; no reading of tol allows that error."""
    c = 1e7
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    T, W, k = Field("T", D), Field("w", D), Parameter("c", c)
    th = T - k * W

    def d2(f):
        return diff(diff(f, x), x)
    pb = NLBVP([T])
    pb.add_equation((-0.9 * th - 2 * d2(th) - d2(d2(th)) - (
        T * T * T - 3 * k * W * T * T + 3 * k * k * W * W * T - k * k * k * W * W * W), 0))
    from conatus.errors import ConatusError
    s = PeriodicNewtonSolver(pb, tol=1e-4, max_iterations=40, ncc={W: lambda X: np.cos(2 * X)},
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    try:
        sol = _quiet(s.solve, {T: lambda X: c * np.cos(2 * X) + AMP * np.cos(X)}, require_convergence=False)
    except ConatusError:
        return
    X = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    err = np.abs(np.asarray(sol.grid("T")).ravel() - c * np.cos(2 * X)).max()
    assert not sol.converged or err <= 10 * 1e-4 * c, (err, sol.explain())
