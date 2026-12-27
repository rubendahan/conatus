"""Lot nw53b, third review: the length borrowed by an unknown whose steps show none, and the under-resolved warning of PeriodicNewtonSolver.

Oracles: closed forms (manufactured solutions)."""
import warnings

import numpy as np
import pytest

from conatus.errors import CorrectnessWarning, UnderResolvedWarning
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, ComplexFourier, Domain, Field, Parameter, RealFourier, diff, dot, interp,
                        lift, unit_vector)
from conatus.solvers import NewtonSolver, PeriodicNewtonSolver, UnknownAccuracy

Z = np.linspace(-1, 1, 201)


def _recorded(solver, guess):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = solver.solve(guess, require_convergence=False)
    return sol, w


# ------------------------------------------------------------------------------- the length l
def _v(z):
    return np.cos(2 * z) + z / 2


def _two_cubics(units, tol):
    """v'' - v^3 = f twice, decoupled, each written for U = a (v + 1000 w) with its background B = 1000 a w as an unknown, a its unit."""
    cs = CartesianCoordinates("z")
    z = cs["z"]
    b = Chebyshev(z, 48, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    W, F = Field("W", D), Field("F", D)
    unknowns, eqs, guess = [], [], {}
    for i, (n, m, a) in enumerate(zip("UQ", "BH", units, strict=True)):
        U, B, *t = Field(n, D), Field(m, D), Field(f"t{2 * i}", D.without(z)), Field(f"t{2 * i + 1}", D.without(z))
        d = Parameter("s" + n, 1 / a) * (U - B)
        eqs += [(B - Parameter("k" + n, 1e3 * a) * W, 0),
                (diff(diff(d, z), z) - d * d * d - F + lift(t[0], b, -1) + lift(t[1], b, -2), 0)]
        eqs += [(interp(U, z, side), a * (1e3 * np.sin(3 * x) + _v(x))) for side, x in (("left", -1.0), ("right", 1.0))]
        guess[U] = lambda z, a=a: a * (1e3 * np.sin(3 * z) + _v(z) + 0.2 * (1 - z * z))
        guess[B] = lambda z, a=a: a * 1e3 * np.sin(3 * z)
        unknowns += [U, B, *t]
    pb = NLBVP(unknowns)
    for e in eqs:
        pb.add_equation(e)
    solver = NewtonSolver(pb, tol=tol, max_iterations=60, ncc={W: lambda z: np.sin(3 * z), F: lambda z: -4 * np.cos(2 * z) - _v(z) ** 3})
    return solver, guess


@pytest.mark.parametrize("tol", [1e-3, 1e-5])
@pytest.mark.parametrize("unit", [1.0, 1e-2, 1e-4, 1e-8, 1e4])
def test_a_unit_of_one_equation_does_not_warn_of_another(unit, tol):
    solver, guess = _two_cubics((unit, 1e3), tol)
    sol, w = _recorded(solver, guess)
    assert sol.converged and not w, ([str(q.message) for q in w], sol.explain())
    for n, a in (("U", unit), ("Q", 1e3)):
        err = np.abs(np.polynomial.chebyshev.chebval(Z, np.asarray(sol.coeffs[n]).ravel()) / a - 1e3 * np.sin(3 * Z) - _v(Z)).max()
        assert err <= 10 * tol, (n, err)


def test_where_a_length_is_borrowed_from():
    solver, guess = _two_cubics((1e-8, 1e3), 1e-5)
    _recorded(solver, guess)
    q = solver._step_scales
    size = {"U": 1e-5, "B": 1e-5, "Q": 1e6, "H": 1e6}
    lent = q._lent({"U": 5e-9, "B": None, "Q": 500.0, "H": None}, size)
    assert lent["B"] == pytest.approx(5e-9) and lent["H"] == pytest.approx(500.0)       # the unknown of the same U - B
    assert q._lent({"U": 5e-9, "B": None, "Q": None, "H": None}, size)["H"] is None      # nothing ties it to U
    q._weights = {}                                                                      # no sum: l over the size, equations tied
    assert q._lent({"U": 5e-9, "B": None, "Q": 500.0, "H": None}, {**size, "B": 1.0})["B"] == pytest.approx(5e-9 / 1e-5)


@pytest.mark.parametrize("guessed", [1.0, 100.0])
def test_no_length_changes_the_words_not_the_verdict(guessed):
    """H alone, decoupled from the U whose length is known, terms with it cancelling: warned of as before, still converged."""
    solver, guess = _two_cubics((1.0, 1e3), 1e-5)
    _recorded(solver, guess)
    q = solver._step_scales
    q.where, q.ratio, q.deviation, q.guessed, q._weights = {"H": "H + ..."}, {"H": 1e3}, {}, {"H": guessed}, {}
    state = {"U": (1e-12, 1.0, 1.0, 0.0), "H": (1e-9, 1.0, 1.0, 0.0)}
    known = {"U": UnknownAccuracy(1e-11, 0.5, 1.0, 1e-12, 1e-12), "H": UnknownAccuracy(5e-6, None, 1.0, 1e-9, 1e-9)}
    text, good = q.verdict(state, known, 1e-6)
    assert good and q.unmet
    assert "too few steps shrank" in text and "already alters" not in text and "nothing says" not in text, text


# ------------------------------------------------------------------------------- too few modes, periodic
def _peak(s):
    """1 / (1.2 - cos s), coefficients falling as 0.537^n, and its second derivative."""
    c, q = np.cos(s), 1.2 - np.cos(s)
    return 1 / q, -c / q**2 + 2 * np.sin(s) ** 2 / q**3


def _under(w):
    return " ".join(str(q.message) for q in w if issubclass(q.category, UnderResolvedWarning))


@pytest.mark.parametrize("basis", [RealFourier, ComplexFourier])
@pytest.mark.parametrize("N,few", [(16, True), (96, False)])
@pytest.mark.parametrize("unit", [1.0, 1e-13])
def test_a_periodic_unknown_with_too_few_modes_is_said(basis, N, few, unit):
    """-u'' + u + u^3 = F with u = cos x, and p = unit / (1.2 - cos x) from a linear equation of its own: p, not u, whatever its unit."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [basis(x, N, (0, 2 * np.pi), dealias=2)])
    u, p, F, G = Field("u", D), Field("p", D), Field("F", D), Field("G", D)
    pb = NLBVP([u, p])
    pb.add_equation((-diff(diff(u, x), x) + u + u * u * u - F, 0))
    pb.add_equation((-diff(diff(p, x), x) + p - G, 0))
    sol, w = _recorded(PeriodicNewtonSolver(pb, tol=1e-8, ncc={F: lambda x: 2 * np.cos(x) + np.cos(x) ** 3,
                                                               G: lambda x: unit * (_peak(x)[0] - _peak(x)[1])}),
                       {u: lambda x: 1.2 * np.cos(x), p: lambda x: unit * _peak(x)[0]})
    assert sol.converged, sol.explain()
    assert ("p along x" in _under(w)) == few and "u along x" not in _under(w), (_under(w), sol.explain())
    assert ("UNDER-RESOLVED" in sol.explain()) == few, sol.explain()


@pytest.mark.parametrize("basis", [RealFourier, ComplexFourier])
@pytest.mark.parametrize("sharp", ["x", "y"])
def test_every_direction_of_a_periodic_vector(basis, sharp):
    """-lap(u) + u + (u_x)^3 ex = F, u_x = cos x + 0.3 cos y and u_y = 1 / (1.2 - cos s) + 0.3 cos of the other, s = x or y."""
    cs = CartesianCoordinates("x", "y")
    x, y, ex = cs["x"], cs["y"], unit_vector(cs["x"])
    D = Domain(cs, [basis(x, 16, (0, 2 * np.pi), dealias=2), basis(y, 16, (0, 2 * np.pi), dealias=2)])
    u, F = Field("u", D, (cs,)), Field("F", D, (cs,))

    def parts(x, y):
        a, b = (x, y) if sharp == "x" else (y, x)
        g, g2 = _peak(a)
        ux = np.cos(x) + 0.3 * np.cos(y)
        return ux, g + 0.3 * np.cos(b), 2 * ux + ux**3, g - g2 + 0.6 * np.cos(b)
    pb = NLBVP([u])
    ux = dot(u, ex)
    pb.add_equation((-diff(diff(u, x), x) - diff(diff(u, y), y) + u + ux * ux * ux * ex - F, 0))
    sol, w = _recorded(PeriodicNewtonSolver(pb, tol=1e-8, ncc={F: lambda x, y: np.stack(np.broadcast_arrays(*parts(x, y)[2:]))}),
                       {u: lambda x, y: np.stack(np.broadcast_arrays(*parts(x, y)[:2]))})
    assert sol.converged, sol.explain()
    assert f"u along {sharp}" in _under(w) and f"u along {'y' if sharp == 'x' else 'x'}" not in _under(w), (_under(w), sol.explain())
    assert not [q for q in w if issubclass(q.category, CorrectnessWarning) and not issubclass(q.category, UnderResolvedWarning)]
