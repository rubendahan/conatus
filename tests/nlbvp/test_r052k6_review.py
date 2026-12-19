"""Lot r052k6: the findings of the adversarial (Newton stopping rules), each against an
oracle independent of Conatus, with a control that passed before.

1. Berman porous channel f'''' = Re (f' f'' - f f'''), Re = 1, tol 1e-13 / 1e-14: reported NOT converged
   (residual at the rounding of terms that do not cancel, and an "offset" text with no offset).
   Oracle: scipy solve_bvp, f''(1).
2. Conserved Swift-Hohenberg with a scalar multiplier tau whose solution is 0: never converged (tau at
   1e-18 measured against its own zero size). Oracle: a NumPy cosine-Galerkin Newton (odd modes).
3. Allen-Cahn kink eps^2 u'' + u - u^3 = 0, eps = 0.1 / 0.07, N = 64: the iterates drifted along the
   weakly pinned translation to an error 0.57. Oracle: scipy solve_bvp. Swift-Hohenberg + 1e-6 cos 2x u
   (pinned at first order, weakly) at tol 1e-13: not converged in 40 iterations. Oracle: the pinned
   phases are 0 and +-pi/2 (sin 2 phi = 0).
4. Weak pinning: SH + a cos(x + 0.4), a = 1e-5, 1e-6, refused at a loose tol although the phase is
   determined; oracle: the reflection symmetry about x = -0.4 gives phase -0.4 exactly. And the remedy:
   a phase condition on that non-symmetric operator "converged" with a drift mu = -1.1e-4 at tol 1e-6.
5. "judged as a constant" note on converged solves of unknowns that are not constants.
6. x-dependent background T = theta + c cos 2x in PeriodicNewtonSolver: converged with theta 0.46 off,
   silently; now said by a note when the corrections were within a few hundred tol of the size.
Controls: Berman Re = 10 at 1e-13, Allen-Cahn eps = 0.3, Bratu near the fold (closed form), symmetric
Swift-Hohenberg with 'sin1' at tol 1e-6 and 1e-13 (no drift refusal).
"""
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_bvp
from scipy.optimize import brentq, root

from conatus.errors import ProblemError
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, RealFourier,
                        diff, integ, interp, lift)
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition
from conatus.solvers.nlbvp import NewtonSolver

AMP = 0.7 * np.sqrt(0.4 / 3)


def _quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


def _cheb_vals(c, xs, k=0):
    c = np.asarray(c).ravel()
    if k:
        c = np.polynomial.chebyshev.chebder(c, k)
    return np.polynomial.chebyshev.chebval(xs, c)


# ---------------------------------------------------------------------------------------------- 1
def _berman(N, Re):
    cs = CartesianCoordinates("y")
    y = cs["y"]
    b = Chebyshev(y, N, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    f = Field("f", D)
    ts = [Field(f"t{i}", D.without(y)) for i in range(4)]

    def d(g):
        return diff(g, y)
    pb = NLBVP([f, *ts], name="Berman")
    pb.add_equation((d(d(d(d(f)))) - Parameter("Re", Re) * (d(f) * d(d(f)) - f * d(d(d(f))))
                     + lift(ts[0], b, -1) + lift(ts[1], b, -2) + lift(ts[2], b, -3) + lift(ts[3], b, -4), 0))
    pb.add_equation((interp(f, y, -1), -1))
    pb.add_equation((interp(f, y, 1), 1))
    pb.add_equation((interp(d(f), y, -1), 0))
    pb.add_equation((interp(d(f), y, 1), 0))
    return pb, f


def _berman_ref(Re):
    ym = np.linspace(-1, 1, 201)
    y0 = np.vstack([1.5 * ym - 0.5 * ym ** 3, 1.5 - 1.5 * ym ** 2, -3 * ym, -3 + 0 * ym])
    ref = solve_bvp(lambda y, F: np.vstack([F[1], F[2], F[3], Re * (F[1] * F[2] - F[0] * F[3])]),
                    lambda a, b: np.array([a[0] + 1, b[0] - 1, a[1], b[1]]), ym, y0, tol=1e-12, max_nodes=100000)
    # status 1 (node budget) with rms residuals 7e-13: f''(1) to 1e-10, far inside the 1e-8 asked
    assert ref.status in (0, 1) and float(np.max(ref.rms_residuals)) < 1e-10
    return float(ref.sol(1.0)[2])


@pytest.mark.parametrize("N", [32, 64])
@pytest.mark.parametrize("tol", [1e-12, 1e-13, 1e-14])
def test_berman_converges_at_tight_tol(N, tol):
    pb, f = _berman(N, 1.0)
    sol = _quiet(NewtonSolver(pb, tol=tol, damping=1.0, max_iterations=30, params={"Re": 1.0}).solve,
                 {f: lambda Y: 1.5 * Y - 0.5 * Y ** 3}, require_convergence=False)
    assert sol.converged, sol.explain()
    assert abs(_cheb_vals(sol.coeffs["f"], 1.0, 2) - _berman_ref(1.0)) < 1e-8
    assert "offset" not in sol.explain()


def test_berman_re10_control():
    pb, f = _berman(40, 10.0)
    sol = _quiet(NewtonSolver(pb, tol=1e-13, damping=1.0, max_iterations=30, params={"Re": 10.0}).solve,
                 {f: lambda Y: 1.5 * Y - 0.5 * Y ** 3})
    assert sol.converged and abs(_cheb_vals(sol.coeffs["f"], 1.0, 2) - _berman_ref(10.0)) < 1e-8


# ---------------------------------------------------------------------------------------------- 2
def _opl(f, x):
    return f + diff(diff(f, x), x)


def _sh_galerkin(r, extra=None, K=31, M=128):
    """Cosine-Galerkin Swift-Hohenberg r u - (1 + d^2)^2 u - u^3 = 0, odd modes, NumPy Newton."""
    ks = np.arange(1, K + 1, 2)
    X = 2 * np.pi * np.arange(M) / M
    C = np.cos(np.outer(ks, X))

    def F(a):
        u = a @ C
        nl = 2 / M * (C @ (u ** 3))
        return (r - (1 - ks ** 2) ** 2) * a - nl
    a0 = np.zeros(ks.size)
    a0[0] = 0.6
    sol = root(F, a0, tol=1e-15)
    return float(np.sum(sol.x))                  # u(0) = the maximum of the pure-cosine state


@pytest.mark.parametrize("tol", [1e-8, 1e-11, 1e-13])
def test_conserved_multiplier_zero_converges(tol):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    u, tau = Field("u", D), Field("tau", Domain(cs, []))
    pb = NLBVP([u, tau])
    pb.add_equation((Parameter("r", 0.3) * u - _opl(_opl(u, x), x) - u * u * u + tau, 0))
    pb.add_equation((integ(u), 0.0))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=40,
                             phase=PhaseCondition(u, x, kind="sin1", equation=0))
    sol = _quiet(s.solve, {u: lambda X: 0.6 * np.cos(X)}, require_convergence=False)
    assert sol.converged, sol.explain()
    assert len(sol.iterations) - 1 <= 10
    assert abs(float(np.max(np.abs(sol.grid("u")))) - abs(_sh_galerkin(0.3))) < 1e-10
    assert abs(float(np.ravel(sol.coeffs["tau"])[0])) < 1e-12
    assert not any("judged as a constant" in n for n in sol.notes)


# ---------------------------------------------------------------------------------------------- 3
def _allen(N, ep):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = NLBVP([u, t1, t2], name="Allen-Cahn")
    pb.add_equation((Parameter("e2", ep * ep) * diff(diff(u, x), x) + u - u * u * u + lift(t1, b, -1)
                     + lift(t2, b, -2), 0))
    pb.add_equation((interp(u, x, -1), -1))
    pb.add_equation((interp(u, x, 1), 1))
    return pb, u


def _allen_ref(ep, xs):
    e2 = ep * ep
    xm = np.linspace(-1, 1, 401)
    y0 = np.vstack([np.tanh(xm / (np.sqrt(2) * ep)), 1 / (np.sqrt(2) * ep) / np.cosh(xm / (np.sqrt(2) * ep)) ** 2])
    ref = solve_bvp(lambda x, y: np.vstack([y[1], (y[0] ** 3 - y[0]) / e2]), lambda a, b: np.array([a[0] + 1, b[0] - 1]),
                    xm, y0, tol=1e-12, max_nodes=200000)
    # status 1 (node budget) at eps = 0.3 still meets 1e-14 against the converged Chebyshev solve
    assert ref.status in (0, 1)
    return ref.sol(xs)[0]


@pytest.mark.parametrize("ep,tol,bound", [(0.1, 1e-10, 1e-5), (0.1, 1e-11, 1e-5), (0.1, 1e-12, 1e-5),
                                          (0.07, 1e-12, 1e-3), (0.3, 1e-12, 1e-8)])
def test_allen_cahn_kink_does_not_drift(ep, tol, bound):
    """bound: the discretization error at N = 64 (2.9e-6 at eps 0.1, 2.2e-4 at 0.07, measured at tol 1e-8).
    eps 0.1 at tol 1e-12: the smallest residual reached is 1.2e-12 of the equation's terms (iterate 5),
    above tol: not converged, but the iterate returned is that one, with its accuracy warned, never the
    drifted last one."""
    xs = np.linspace(-1, 1, 1001)
    pb, u = _allen(64, ep)
    sol = _quiet(NewtonSolver(pb, tol=tol, damping=1.0, max_iterations=50, params={"e2": ep * ep}).solve,
                 {u: lambda X: np.tanh(X / (np.sqrt(2) * ep))}, require_convergence=False)
    err = float(np.abs(_cheb_vals(sol.coeffs["u"], xs) - _allen_ref(ep, xs)).max())
    assert err < bound, (err, sol.explain()[-800:])
    if (ep, tol) == (0.1, 1e-12):
        assert sol.converged or any("that iterate is returned" in n for n in sol.notes), sol.explain()
    else:
        assert sol.converged, sol.explain()


def test_bratu_near_fold_still_accurate():
    """Control: the fix near the fold (0.5.1 "converged" 2.4e-7 off at delta 1e-8, tol 1e-10)."""
    a_star = brentq(lambda a: a * np.tanh(a) - 1.0, 0.5, 2.0, xtol=1e-15)
    lc = 2 * a_star ** 2 / np.cosh(a_star) ** 2
    lam = lc * (1 - 1e-8)
    a = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - lam, 1e-12, a_star, xtol=1e-15)
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 64, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    v, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    from conatus.ir import exp
    pb = NLBVP([v, t1, t2])
    pb.add_equation((diff(diff(v, x), x) + Parameter("lam", lam) * exp(v) + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(v, x, -1), 0))
    pb.add_equation((interp(v, x, 1), 0))
    xs = np.linspace(-1, 1, 1001)
    ex = 2 * np.log(np.cosh(a) / np.cosh(a * xs))
    sol = _quiet(NewtonSolver(pb, tol=1e-10, damping=1.0, max_iterations=50, params={"lam": lam}).solve,
                 {v: lambda X: 0.98 * 2 * np.log(np.cosh(a) / np.cosh(a * X))})
    assert sol.converged
    assert float(np.abs(_cheb_vals(sol.coeffs["u"], xs) - ex).max() / np.abs(ex).max()) < 1e-9


def _sh(r=0.1, N=32, tol=1e-11, w=None, mult=False, phase=None, allow_drift=False, maxit=40):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, N, (0, 2 * np.pi), dealias=2)])
    u = Field("u", D)
    pb = NLBVP([u])
    eq = Parameter("r", r) * u - _opl(_opl(u, x), x) - u * u * u
    ncc = {}
    if w is not None:
        wf = Field("w", D)
        eq = eq + (wf * u if mult else wf)
        ncc = {wf: w}
    pb.add_equation((eq, 0))
    ph = PhaseCondition(u, x, kind="sin1") if phase else None
    return PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=maxit, phase=ph, ncc=ncc,
                                allow_drift=allow_drift), u


def _phase(sol):
    c = np.asarray(sol.coeffs["u"]).ravel()
    return float(np.arctan2(-c[3], c[2]))


def test_multiplicative_weak_pinning_converges_at_tight_tol():
    s, u = _sh(tol=1e-13, w=lambda X: 1e-6 * np.cos(2 * X), mult=True)
    sol = _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    assert sol.converged, sol.explain()
    assert abs(np.sin(2 * _phase(sol))) < 1e-6


# ---------------------------------------------------------------------------------------------- 4
@pytest.mark.parametrize("a", [1e-5, 1e-6])
@pytest.mark.parametrize("tol", [1e-6, 1e-8, 1e-10, 1e-12])
def test_additive_pinning_converges_to_the_pinned_phase(a, tol):
    s, u = _sh(tol=tol, w=lambda X: a * np.cos(X + 0.4))
    sol = _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    assert sol.converged, sol.explain()
    assert abs(_phase(sol) + 0.4) < 1e-6


@pytest.mark.parametrize("a", [1e-4, 1e-5])
def test_phase_condition_on_pinned_operator_is_refused(a):
    s, u = _sh(tol=1e-6, w=lambda X: a * np.cos(X + 0.4), phase=True)
    with pytest.raises(ProblemError, match="drift multiplier"):
        _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)})


@pytest.mark.parametrize("tol", [1e-6, 1e-10, 1e-13])
def test_symmetric_operator_with_phase_condition_control(tol):
    s, u = _sh(tol=tol, phase=True)
    sol = _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)})
    assert sol.converged and abs(_phase(sol)) < 1e-12


# ---------------------------------------------------------------------------------------------- 5
def test_no_constant_note_on_ordinary_tight_solve():
    pb, f = _berman(64, 1.0)
    sol = _quiet(NewtonSolver(pb, tol=1e-14, damping=1.0, max_iterations=30, params={"Re": 1.0}).solve,
                 {f: lambda Y: 1.5 * Y - 0.5 * Y ** 3}, require_convergence=False)
    assert not any("judged as a constant" in n for n in sol.notes), sol.notes


# ---------------------------------------------------------------------------------------------- 6
@pytest.mark.parametrize("c,tol", [(1e6, 1e-6), (1e9, 1e-8), (1e9, 1e-6)])
def test_background_converged_is_accurate_or_noted(c, tol):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    out = []
    for cc, tt in ((0.0, 1e-12), (c, tol)):
        D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
        T, w = Field("T", D), Field("w", D)
        th = T - Parameter("c", cc) * w
        pb = NLBVP([T])
        pb.add_equation((Parameter("r", 0.1) * th - _opl(_opl(th, x), x) - th * th * th, 0))
        s = PeriodicNewtonSolver(pb, tol=tt, damping=1.0, max_iterations=40,
                                 phase=PhaseCondition(T, x, kind="sin1", equation=0),
                                 ncc={w: lambda X: np.cos(2 * X)})
        sol = _quiet(s.solve, {T: lambda X, cc=cc: cc * np.cos(2 * X) + AMP * np.cos(X)},
                     require_convergence=False)
        X = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        out.append((sol, np.asarray(sol.grid("T")).ravel() - cc * np.cos(2 * X)))
    (ref, thr), (sol, th) = out
    err = float(np.abs(th - thr).max() / np.abs(thr).max())
    if sol.converged and err > 10 * tol:
        assert any("background" in n for n in sol.notes), (err, sol.notes)


# ------------------------------------------------- review of r052k6 (B1, B2, background note text)
def _bratu_fold(delta=1e-8):
    a_star = brentq(lambda a: a * np.tanh(a) - 1.0, 0.5, 2.0, xtol=1e-15)
    lam = 2 * a_star ** 2 / np.cosh(a_star) ** 2 * (1 - delta)
    au = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - lam, a_star, 20.0, xtol=1e-15)
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 64, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    v, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    from conatus.ir import exp
    pb = NLBVP([v, t1, t2])
    pb.add_equation((diff(diff(v, x), x) + Parameter("lam", lam) * exp(v) + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(v, x, -1), 0))
    pb.add_equation((interp(v, x, 1), 0))
    return pb, v, lam, au


@pytest.mark.parametrize("d,tol", [(0.05, 1e-10), (0.1, 1e-10), (0.3, 1e-10), (0.3, 1e-13), (1.0, 1e-13)])
def test_damped_newton_near_fold_is_not_a_drift(d, tol):
    """B1: a damped step contracts by 1 - d; a fixed 0.9 "does not shrink" bound took every step at
    d <= 0.3 for a drift and stopped the upper branch 2.7e-7 off (d = 0.1, tol 1e-10; base 9e-11).
    Oracle: the closed form 2 log(cosh a / cosh a x)."""
    pb, v, lam, au = _bratu_fold()
    xs = np.linspace(-1, 1, 1001)
    ex = 2 * np.log(np.cosh(au) / np.cosh(au * xs))
    sol = _quiet(NewtonSolver(pb, tol=tol, damping=d, max_iterations=2000, params={"lam": lam}).solve,
                 {v: lambda X: 1.02 * 2 * np.log(np.cosh(au) / np.cosh(au * X))}, require_convergence=False)
    err = float(np.abs(_cheb_vals(sol.coeffs["u"], xs) - ex).max() / np.abs(ex).max())
    assert sol.converged and err < max(10 * tol, 1e-12), (err, len(sol.iterations))
    if tol > 2.2e-13:            # above the rounding of the residual no step is taken for a drift
        assert not any("weakly" in n for n in sol.notes), sol.notes


def test_damped_periodic_pinned_phase():
    """B1, periodic: SH + 1e-3 cos(x + 0.4), damping 0.05, tol 1e-10: phase -0.4 (8e-9 off before)."""
    s, u = _sh(tol=1e-10, w=lambda X: 1e-3 * np.cos(X + 0.4), maxit=2000)
    s.damping = 0.05
    sol = _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    assert sol.converged and abs(_phase(sol) + 0.4) < 1e-9, _phase(sol)


@pytest.mark.parametrize("a", [1e-3, 1e-2])
@pytest.mark.parametrize("it", [1, 2, 3])
def test_strongly_pinned_unconverged_return_is_warned_not_refused(a, it):
    """B2: a strongly pinned phase returned unconverged is a CorrectnessWarning, never 'fixed only weakly'."""
    from conatus.errors import CorrectnessWarning
    s, u = _sh(tol=1e-10, w=lambda X: a * np.cos(X + 0.4), maxit=it)
    with pytest.warns(CorrectnessWarning):
        sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    assert not sol.converged


@pytest.mark.parametrize("d", [0.05, 0.1])
def test_strongly_pinned_damped_converges(d):
    """B2: a = 1e-3, damping 0.05 / 0.1, tol 1e-8 was refused (sigma ratio 1.4e-2); phase -0.4."""
    s, u = _sh(tol=1e-8, w=lambda X: 1e-3 * np.cos(X + 0.4), maxit=2000)
    s.damping = d
    sol = _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    assert sol.converged and abs(_phase(sol) + 0.4) < 1e-6


def test_no_uncertainty_note_from_a_zero_residual():
    s, u = _sh(tol=1e-13, w=lambda X: 1e-6 * np.cos(2 * X), mult=True)
    sol = _quiet(s.solve, {u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    if sol.iterations[-1].residual == 0:
        assert not any("known to about" in n for n in sol.notes)


@pytest.mark.parametrize("tol", [1e-6, 1e-8])
def test_no_background_note_on_a_resolve(tol):
    """Text: the background note fired on every re-solve from a nearby guess at tol 1e-6."""
    s, u = _sh(tol=1e-12, phase=True)
    ref = _quiet(s.solve, {u: lambda X: AMP * np.cos(X)})
    s2, u2 = _sh(tol=tol, phase=True)
    g = np.asarray(ref.grid("u")).ravel()
    X = np.linspace(0, 2 * np.pi, g.size, endpoint=False)
    sol = _quiet(s2.solve, {u2: lambda Y: (1 + 1e-5) * np.interp(Y, X, g, period=2 * np.pi)})
    assert sol.converged and not any("background" in n for n in sol.notes), sol.notes
