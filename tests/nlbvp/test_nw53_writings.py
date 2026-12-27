"""Lot nw53, second pass: the verdict of a Newton solve does not depend on how the equation is written.

U = v + c w with v'' - v^p = F: grouped, expanded inside parentheses, expanded in full, in Horner form, nested, reordered,
times 1e6, v split over two unknowns, the powers of U declared as unknowns, U also in a term of its own. Required of every
writing: a converged solution is never further from v than the absolute error it states; it is warned of when that is more than tol
asks for; the writings in v converge to 10 tol without a warning where rounding allows it. Oracle: the manufactured v. The same for the periodic rolls
(oracle: a cosine Galerkin Newton for the deviation alone).
Also: terms that vanish at the solution, (u' - s)^2 with u' = s, do not refuse a right answer; a problem without a
solution does not blame rounding; u = F exactly is a note, not a warning.
"""
import warnings

import numpy as np
import pytest

from conatus.errors import ConatusError, CorrectnessWarning
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, RealFourier, diff, exp,
                        interp, lift)
from conatus.solvers import NewtonSolver, PeriodicNewtonSolver, PhaseCondition

from . import nlbvp_cases as NC
from .test_nw53_backgrounds import AMP, _theta_galerkin

XS = np.linspace(-1, 1, 801)
GROUPED = ("grouped", "nested", "reordered", "times1e6", "two_unknowns", "bare_elsewhere")
EXPANDED = ("paren", "open", "factored", "products")


def _caught(f, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f(*a, **k)
    return out, [str(q.message) for q in w if issubclass(q.category, CorrectnessWarning)]


class _Box:
    """A Chebyshev problem on (-1, 1), two taus per second-order equation."""

    def __init__(self, N):
        self.cs = CartesianCoordinates("z")
        self.z = self.cs["z"]
        self.b = Chebyshev(self.z, N, (-1, 1), dealias=3 / 2)
        self.D = Domain(self.cs, [self.b])
        self.unknowns, self.eqs, self.nt = [], [], 0

    def data(self, name):
        return Field(name, self.D)

    def unknown(self, name):
        self.unknowns.append(Field(name, self.D))
        return self.unknowns[-1]

    def d(self, f, k=1):
        for _ in range(k):
            f = diff(f, self.z)
        return f

    def ode(self, e, f, left, right):
        """e + taus = 0 with f given at both ends."""
        for i in range(2):
            t = Field(f"t{self.nt}", self.D.without(self.z))
            self.nt += 1
            self.unknowns.append(t)
            e = e + lift(t, self.b, -1 - i)
        self.eqs += [(e, 0), (interp(f, self.z, "left"), left), (interp(f, self.z, "right"), right)]

    def solve(self, guess, tol, ncc, its=30, damping=1.0):
        pb = NLBVP(self.unknowns)
        for e in self.eqs:
            pb.add_equation(e)
        s = _Box.last = NewtonSolver(pb, tol=tol, damping=damping, max_iterations=its, ncc=ncc)
        return _caught(s.solve, guess, require_convergence=False)


def _cv(a, x=XS):
    return np.polynomial.chebyshev.chebval(x, np.asarray(a).ravel())


def _v(z):
    return np.cos(2 * z) + z / 2


def _w(z):
    return np.sin(3 * z)


def _power(p, c, tol, how, N=48):
    """(solution, warnings, error of v) of v'' - v^p = F, U = v + c w, written as ``how``."""
    q = _Box(N)
    U, W, F, k = q.unknown("U"), q.data("W"), q.data("F"), Parameter("c", c)
    v = U - k * W
    ex = (U * U * U - 3 * k * W * U * U + 3 * k * k * W * W * U - k * k * k * W * W * W) if p == 3 else (
        U * U - 2 * k * W * U + k * k * W * W)
    gr = v * v * v if p == 3 else v * v
    guess = {U: lambda z: c * _w(z) + _v(z) + 0.2 * (1 - z * z)}
    if how == "two_unknowns":
        B = q.unknown("B")
        q.eqs.append((B - k * W, 0))
        guess[B] = lambda z: c * _w(z)
        v = U - B
        gr = v * v * v if p == 3 else v * v
    fa = U * (U * (U - 3 * k * W) + 3 * k * k * W * W) - k * k * k * W * W * W if p == 3 else (
        U * (U - 2 * k * W) + k * k * W * W)
    if how == "products":                             # every equation shows one power, or a linear sum
        P = q.unknown("P")
        q.eqs.append((P - U * U, 0))
        guess[P] = lambda z: guess[U](z) ** 2
        fa = P - 2 * k * W * U + k * k * W * W
        if p == 3:
            R = q.unknown("R")
            q.eqs.append((R - P * U, 0))
            guess[R] = lambda z: guess[U](z) ** 3
            fa = R - 3 * k * W * P + 3 * k * k * W * W * U - k * k * k * W * W * W
    e = {"grouped": lambda: q.d(v, 2) - gr - F, "two_unknowns": lambda: q.d(v, 2) - gr - F,
         "paren": lambda: q.d(v, 2) - ex - F, "factored": lambda: q.d(v, 2) - fa - F,
         "products": lambda: q.d(v, 2) - fa - F, "open": lambda: q.d(U, 2) - k * q.d(W, 2) - ex - F,
         "nested": lambda: q.d(q.d(U) - k * q.d(W)) - (v * (v * v) if p == 3 else v * (U - k * W)) - F,
         "reordered": lambda: -F - gr - k * q.d(W, 2) + q.d(U, 2), "times1e6": lambda: 1e6 * (q.d(v, 2) - gr - F),
         "bare_elsewhere": lambda: q.d(v, 2) - gr - F + 1e-30 * U * U}[how]()
    q.ode(e, U, c * _w(-1.0) + _v(-1.0), c * _w(1.0) + _v(1.0))
    sol, w = q.solve(guess, tol, {W: _w, F: lambda z: -4 * np.cos(2 * z) - _v(z) ** p})
    zz = np.cos(np.pi * (np.arange(N) + 0.5) / N)
    return sol, w, float(np.abs(_cv(sol.coeffs["U"], zz) - c * _w(zz) - _v(zz)).max())


@pytest.mark.parametrize("p", [2, 3], ids=["quadratic", "cubic"])
@pytest.mark.parametrize("c,tol", [(0.0, 1e-10), (1e2, 1e-6), (1e4, 1e-6), (1e4, 1e-4), (1e6, 1e-4), (1e6, 1e-6)])
def test_every_writing_same_answer_or_a_stated_accuracy(p, c, tol):
    for how in GROUPED + EXPANDED:
        try:
            sol, w, err = _power(p, c, tol, how)
        except ConatusError:
            assert c >= 1e4 and how in (*EXPANDED, "bare_elsewhere"), how   # a coefficient lost in its rounding
            continue
        if sol.converged:
            assert err <= sol.accuracy["U"].error, (how, err, sol.explain())
            assert w or err <= 10 * tol, (how, err, sol.explain())
        else:
            assert w and "Accuracy reached" in w[0], (how, sol.explain())
        if how not in EXPANDED:
            assert sol.converged and not w and err <= 10 * tol, (how, err, w, sol.explain())
            assert "accuracy U: error about" in sol.explain()


def test_a_stated_error_above_the_tolerance_is_always_warned_of():
    """v'' + 4 (1 + v^2) = 0, v = U - c w, has no solution (v'' < 0 and v = 0 at the ends give v >= 0, and 4 (1 + v^2) >=
    8 v > (pi / 2)^2 v). With U^2 an unknown of its own, c = 2.4e5: a state was "converged", held only weakly, with a
    stated error of 1.2e3 in a note and no warning."""
    c, g, tol = 238353.47724891247, -0.07849095071939681, 1.1303360004238166e-05
    q = _Box(48)
    U, W, P, k = q.unknown("U"), q.data("W"), q.unknown("S"), Parameter("c", c)

    def w(z):
        return z * np.sin(3 * z)

    def start(z):
        return c * w(z) + g * (1 - z * z)
    q.eqs.append((P - U * U, 0))
    q.ode(q.d(U - k * W, 2) + 4 + 4 * (P - 2 * k * U * W + k * k * W * W), U, c * w(-1.0), c * w(1.0))
    try:
        sol, said = q.solve({U: start, P: lambda z: start(z) ** 2}, tol, {W: w}, its=60, damping=0.8)
    except ConatusError:
        return
    assert said, sol.explain()
    size = np.abs(np.asarray(sol.coeffs["U"])).max()
    if sol.converged and sol.accuracy["U"].error > tol * size:
        assert any("in absolute terms" in m for m in said), said


def test_a_right_answer_held_only_weakly_keeps_its_note_and_is_warned_of_when_its_error_is_above_tol():
    """The other side: a kink and a pattern, held by forces near tol, are right and stay converged with the note
    "determined only weakly". The warning comes when the stated error is above tol, and holds the note."""
    from . import test_r052k6_review as R
    runs = []
    s, u = R._sh(tol=1e-13, w=lambda X: 1e-6 * np.cos(2 * X), mult=True)
    sol, said = _caught(s.solve, {u: lambda X: R.AMP * np.cos(X + 0.3)}, require_convergence=False)
    assert sol.converged and abs(np.sin(2 * R._phase(sol))) < 1e-6, sol.explain()
    runs.append((sol, said, 1e-13))
    for tol in (1e-10, 1e-11):
        pb, u = R._allen(64, 0.1)
        sol, said = _caught(NewtonSolver(pb, tol=tol, max_iterations=50, params={"e2": 0.1 ** 2}).solve,
                            {u: lambda X: np.tanh(X / (np.sqrt(2) * 0.1))}, require_convergence=False)
        assert sol.converged and np.abs(_cv(sol.coeffs["u"]) - R._allen_ref(0.1, XS)).max() < 1e-5, sol.explain()
        runs.append((sol, said, tol))
    weak = [r for r in runs if any("only weakly" in n for n in r[0].notes)]
    assert weak, "none of the three is accepted by that path: the test has to be given another case"
    for sol, said, tol in weak:
        a = sol.accuracy["u"]
        text = [m for m in said if "in absolute terms" in m]
        assert bool(text) or a.error <= tol * a.size * 1.01, (a, said)
        assert all("only weakly" in m for m in text), text


@pytest.mark.parametrize("p,c", [(2, 1e4), (2, 1e6), (3, 1e4)])
def test_size_of_a_deviation_written_out_by_hand(p, c):
    """U^p expanded over c w: what is left of the terms is (v / U)^(p - 1), since they are linearized at U and applied to
    it. The size guessed for v is right within a factor 4 (it was 1e3 times too large for p = 2 at c = 1e6)."""
    try:
        _power(p, c, 1e-4, "open")
    except ConatusError:
        pytest.skip("a coefficient lost in its rounding: nothing to guess from")
    v = np.abs(_v(XS)).max()
    assert 0.25 <= _Box.last._step_scales.guessed["U"] * v / c <= 4, _Box.last._step_scales.guessed


@pytest.mark.parametrize("s", [1.0, 3.0, 1e-3])
def test_a_parameter_in_the_sum_does_not_hide_the_deviation(s):
    """(s U - s c w)^3 / s^3 is (U - c w)^3: the size of the deviation is read the same."""
    c = 1e4
    q = _Box(48)
    U, W, F = q.unknown("U"), q.data("W"), q.data("F")
    k, ks = Parameter("c", c), Parameter("s", s)
    z3 = ks * U - ks * k * W
    q.ode(q.d(U, 2) - k * q.d(W, 2) - Parameter("a", s ** -3) * z3 * z3 * z3 - F, U, c * _w(-1.0) + _v(-1.0), c * _w(1.0) + _v(1.0))
    sol, _ = q.solve({U: lambda z: c * _w(z) + _v(z) + 0.2 * (1 - z * z)}, 1e-6,
                     {W: _w, F: lambda z: -4 * np.cos(2 * z) - _v(z) ** 3})
    left = c / _Box.last._step_scales.deviation["U"]
    assert 0.25 <= left / np.abs(_v(XS)).max() <= 4, left
    assert sol.converged and np.abs(_cv(sol.coeffs["U"]) - c * _w(XS) - _v(XS)).max() < 1e-5, sol.explain()


def test_the_warning_gives_the_error_and_the_size_it_is_compared_with():
    """U = v + c w, c = 1e6, v of size 1: the size in the message is that of v, not the background, and so is the ratio."""
    from conatus.solvers import nlbvp as M
    scales = M._StepScales.__new__(M._StepScales)
    scales.where, scales.deviation, scales.guessed, scales.linear = {"U": "U - c*w"}, {"U": 1e6}, {}, frozenset()
    scales._weights, scales.group = {}, {}
    text, _ = scales.verdict({"U": (1e-3, 1e6, 1e6, 0.0)}, {"U": M.UnknownAccuracy(0.45, 30.0, 1e6, 1e-3, 1e-2)}, 1e-6)
    assert "4.5e-01 in absolute terms" in text and "of size 1.0e+00" in text and "1.0e+06" not in text, text
    scales.deviation, scales.guessed = {}, {"U": 1e6}
    text, _ = scales.verdict({"U": (1e-3, 1e6, 1e6, 0.0)}, {"U": M.UnknownAccuracy(0.45, 30.0, 1e6, 1e-3, 1e-2)}, 1e-6)
    assert "of size about 1.0e+00" in text and "1.0e+06" not in text, text


def test_a_square_declared_as_an_unknown_is_not_a_deviation():
    """P - 2 c U + c^2 with P = U^2: what is left is (U - c)^2, the size of neither unknown's deviation."""
    from conatus.solvers import nlbvp as M
    q = _Box(16)
    U, P, k = q.unknown("U"), q.unknown("P"), Parameter("c", 1e3)
    ones = {U: np.ones(4), P: np.ones(4)}

    def told(node, terms):
        scales = M._StepScales.__new__(M._StepScales)
        scales.V, scales._factors, scales._weights = frozenset({U, P}), {}, {}
        return scales._told(node, lambda t, one: terms[str(t)] * one[next(iter(t.free_fields() & {U, P}))], ones)[()]
    two = U - P
    assert told(two, {str(t): v for t, v in zip(two.args, (1.0, -1.0), strict=True)}) == {"U", "P"}
    square = P - 2 * k * U
    big = {str(t): (2e3 if U in t.free_fields() else 1.0) for t in square.args}
    assert told(square, big) == {"P"}


def test_a_short_step_between_long_ones_states_the_long_one():
    """Steps that alternate, 2.2e-2, 6e-4, 1e-2, 1.2e-4: stopping on a short one, the next long one is still to come."""
    from conatus.solvers.nlbvp import _trend
    assert np.isclose(_trend(1.2e-4, [2.2e-2, 6e-4, 1e-2], 1).longer * 1.2e-4, 1e-2)
    assert _trend(1e-6, [0.1, 1e-3], 1).longer == 1.0                # quadratic: the last step is the error
    assert _trend(2.5e-3, [2.2e-2, 6e-4, 1e-2, 1.2e-4], 1).paired and not _trend(1e-3, [1e-2, 1e-3], 1).paired


@pytest.mark.parametrize("how", ["open", "paren"])
def test_an_iterate_kept_from_a_refused_jacobian_is_not_converged_without_a_length(how):
    """The cube of U - c w expanded by hand, c = 1e4, tol 1e-4: an iterate passes 1.8e-2 off, a later Jacobian is refused,
    and no steps contracted. The iterate is returned, not converged, and the warning says why."""
    sol, w, err = _power(3, 1e4, 1e-4, how, N=32)
    assert not sol.converged or err <= 10 * 1e-4, (err, sol.explain())
    if not sol.converged and any("Jacobian of iterate" in n for n in sol.notes):
        assert any("Jacobian of iterate" in m and "nothing says that a solution is near" in m for m in w), w


@pytest.mark.parametrize("how", ["nested", "open", "open_plain", "distributed", "cube_expanded", "two_unknowns", "products"])
@pytest.mark.parametrize("c,tol", [(0.0, 1e-10), (1e4, 1e-6), (1e6, 1e-6), (1e7, 1e-6), (1e9, 1e-8)])
def test_periodic_rolls_in_every_writing(how, c, tol):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T, W, k = Field("T", D), Field("w", D), Parameter("c", c)
    th = T - k * W

    def d2(f):
        return diff(diff(f, x), x)
    l1 = th + d2(th)
    lin = {"nested": 0.1 * th - (l1 + d2(l1)), "open": 0.1 * th - (th + 2 * d2(th) + d2(d2(th))),
           "open_plain": 0.1 * th - th - 2 * d2(th) - d2(d2(th))}.get(how, -0.9 * th - 2 * d2(th) - d2(d2(th)))
    cube = th * th * th if how != "cube_expanded" else (
        T * T * T - 3 * k * W * T * T + 3 * k * k * W * W * T - k * k * k * W * W * W)
    unknowns, more, guess = [T], [], {T: lambda X: c * np.cos(2 * X) + AMP * np.cos(X)}
    if how == "two_unknowns":
        B = Field("B", D)
        q = T - B
        lin, cube, unknowns, more = -0.9 * q - 2 * d2(q) - d2(d2(q)), q * q * q, [T, B], [B - k * W]
        guess[B] = lambda X: c * np.cos(2 * X)
    elif how == "products":
        P, R = Field("P", D), Field("R", D)
        cube = R - 3 * k * W * P + 3 * k * k * W * W * T - k * k * k * W * W * W
        unknowns, more = [T, P, R], [P - T * T, R - P * T]
        guess[P] = lambda X: guess[T](X) ** 2
        guess[R] = lambda X: guess[T](X) ** 3
    pb = NLBVP(unknowns)
    for e in (lin - cube, *more):
        pb.add_equation((e, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, max_iterations=40, ncc={W: lambda X: np.cos(2 * X)},
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    try:
        sol, w = _caught(s.solve, guess, require_convergence=False)
    except ConatusError:
        assert c >= 1e4
        return
    X = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ks, a = _theta_galerkin()
    err = float(np.abs(np.asarray(sol.grid("T")).ravel() - c * np.cos(2 * X) - a @ np.cos(np.outer(ks, X))).max())
    if sol.converged:
        assert err <= sol.accuracy["T"].error and (w or err <= 10 * tol), (err, w, sol.explain())
    else:
        assert w, sol.explain()
    if how not in ("cube_expanded", "products") and c <= 1e6:
        assert sol.converged, sol.explain()


@pytest.mark.parametrize("a", [0.0, 1e-3])
@pytest.mark.parametrize("N", [48, 96, 192])
def test_a_term_that_vanishes_at_the_solution(a, N):
    """u'' - s' = (u' - s)^2 - a^2 z^2 + a, u' - s = a z: the bracket is zero or small, u is not."""
    q = _Box(N)
    u, s, f, r = q.unknown("u"), q.data("s"), q.data("f"), q.data("r")
    dev = q.d(u) - s
    q.ode(q.d(u, 2) - f - dev * dev + r, u, np.sin(-2.0) + a / 2, np.sin(2.0) + a / 2)
    sol, w = q.solve({u: lambda z: np.sin(2 * z) + 0.1 * (1 - z * z)}, 1e-8,
                     {s: lambda z: 2 * np.cos(2 * z), f: lambda z: -4 * np.sin(2 * z), r: lambda z: a * a * z * z - a})
    assert sol.converged and not w, (w, sol.explain())
    assert np.abs(_cv(sol.coeffs["u"]) - np.sin(2 * XS) - a * XS ** 2 / 2).max() < 1e-9


@pytest.mark.parametrize("c", [0.0, 1e2])
def test_no_solution_is_not_blamed_on_rounding(c):
    """Bratu past its fold (lam = 0.9 > 0.878)."""
    q = _Box(48)
    U, W = q.unknown("U"), q.data("W")
    v = U - Parameter("c", c) * W
    q.ode(q.d(v, 2) + 0.9 * exp(v), U, c * _w(-1.0), c * _w(1.0))
    sol, w = q.solve({U: lambda z: c * _w(z) + 0.1 * (1 - z * z)}, 1e-6, {W: _w})
    text = " ".join([*w, *sol.notes])
    assert not sol.converged and w
    assert "leave their rounding" not in text and "loosen tol" not in text and "stopped shrinking" not in text, text


@pytest.mark.parametrize("branch,delta,c,tol", [("lower", 1e-4, 1e2, 1e-8), ("upper", 1e-4, 1e4, 1e-6), ("upper", 1e-6, 0.0, 1e-10),
                                                ("lower", 1e-8, 0.0, 1e-8)])
def test_folds_with_and_without_a_background(branch, delta, c, tol):
    lam = NC.bratu_lambda_c() * (1 - delta)
    q = _Box(64)
    U, W = q.unknown("U"), q.data("W")
    v = U - Parameter("c", c) * W
    q.ode(q.d(v, 2) + Parameter("lam", lam) * exp(v), U, c * _w(-1.0), c * _w(1.0))
    fac = 0.95 if branch == "lower" else 1.05
    sol, _ = q.solve({U: lambda z: c * _w(z) + fac * NC.bratu_exact(lam, z, branch)[0]}, tol, {W: _w}, its=60)
    err = np.abs(_cv(sol.coeffs["U"]) - c * _w(XS) - NC.bratu_exact(lam, XS, branch)[0]).max()
    assert sol.converged and err <= 10 * tol, (err, sol.explain())
