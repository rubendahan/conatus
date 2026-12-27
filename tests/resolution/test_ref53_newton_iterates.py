"""Coefficients made of Newton iterates: a small difference of large terms is not an unresolved coefficient.

An iterate is the solution of a linear system: each of its coefficients carries a rounding of eps x the largest one,
about sqrt(N) times more than rounded grid values do. Oracles: closed forms, and the Chebyshev tail of the exact
coefficient computed here with NumPy."""
import numpy as np
import pytest

from conatus.errors import DiscretizationError
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, exp, interp, lift
from conatus.solvers import NewtonSolver

XS = np.linspace(-1, 1, 201)


class Line:
    """Second-order problems on [-1, 1], two taus each."""

    def __init__(self, N):
        cs = CartesianCoordinates("z")
        self.z, self.unknowns, self.equations = cs["z"], [], []
        self.basis = Chebyshev(self.z, N, (-1, 1), dealias=3 / 2)
        self.domain = Domain(cs, [self.basis])

    def field(self, name, unknown=False):
        f = Field(name, self.domain)
        if unknown:
            self.unknowns.append(f)
        return f

    def d(self, f):
        return diff(f, self.z)

    def solve_for(self, u, equation, left, right):
        taus = [Field(f"t{i}_{u.name}", self.domain.without(self.z)) for i in (1, 2)]
        self.unknowns += taus
        self.equations += [(equation + lift(taus[0], self.basis, -1) + lift(taus[1], self.basis, -2), 0),
                           (interp(u, self.z, "left"), left), (interp(u, self.z, "right"), right)]

    def newton(self, ncc, guess, tol, damping=1.0):
        p = NLBVP(self.unknowns)
        for e in self.equations:
            p.add_equation(e)
        return NewtonSolver(p, tol=tol, damping=damping, max_iterations=60, ncc=ncc).solve(guess, require_convergence=False)


def _on(sol, name):
    return np.polynomial.chebyshev.chebval(XS, np.asarray(sol.coeffs[name]).ravel())


def _bratu(lam, x):
    from scipy.optimize import brentq
    a = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - lam, 1e-12, 1.0, xtol=1e-15)
    return 2 * np.log(np.cosh(a) / np.cosh(a * x))


@pytest.mark.parametrize("N", [32, 48, 64, 128])
@pytest.mark.parametrize("a", [1e-6, 1e-7])
@pytest.mark.parametrize("tol", [1e-4, 1e-6, 1e-8, 1e-10])
def test_a_small_derivative_of_a_deviation(N, a, tol):
    """u' - s = a z where u' and s are 2 cos 2z + O(a); beside it v'' + exp(v)/2 = 0 in closed form."""
    c = Line(N)
    u, v = c.field("u", True), c.field("v", True)
    s, f, w = c.field("s"), c.field("f"), c.field("w")
    c.solve_for(u, c.d(c.d(u)) - f - a, -np.sin(2.0) + a / 2, np.sin(2.0) + a / 2)
    c.solve_for(v, c.d(c.d(v)) + 0.5 * exp(v) + (c.d(u) - s) * v - w * v, 0, 0)
    sol = c.newton({s: lambda z: 2 * np.cos(2 * z), f: lambda z: -4 * np.sin(2 * z), w: lambda z: a * z},
                   {u: lambda z: np.sin(2 * z) + 0.1 * (1 - z * z), v: lambda z: 0.1 * (1 - z * z)}, tol)
    assert sol.converged
    assert np.max(np.abs(_on(sol, "v") - _bratu(0.5, XS))) < max(1e-9, tol)


A, B = 0.21817518608379327, 1.173932112608476                # a pole near the interval: 1/(1 + B v^2)
PARTS = [(-0.12528270719928566, 0.9, 1.2055992444314778), (-0.01642842215849917, 1.8, 0.013419922846171462),
         (-0.28490714134962924, 2.7, 3.556805368613083)]


def _v(z, k=0):
    return sum(q * m ** k * np.sin(m * z + r + k * np.pi / 2) for q, m, r in PARTS)


def _tail(values, N):
    a = np.polynomial.chebyshev.chebinterpolate(values, N - 1)
    return np.max(np.abs(a[-3:])) / np.max(np.abs(a[1:]))


def _quotient(N, c0, tol, power_form, unknown_background):
    """v'' = A v/(1 + B v^2) + F for U = v + c0 exp(z); the background is given, or an unknown."""
    c = Line(N)
    U, W, F, K = c.field("U", True), c.field("W"), c.field("F"), c.field("K")
    k = Parameter("c", c0)
    ncc = {W: np.exp, F: lambda z: _v(z, 2) - A * _v(z) / (1 + B * _v(z) ** 2)}
    guess = {U: lambda z: c0 * np.exp(z) + _v(z) + 0.1692911488655856 * (1 - z * z)}
    back = k * W
    if unknown_background:
        back = c.field("B", True)
        guess[back] = lambda z: c0 * np.exp(z)
        c.equations.append((back - k * W, 0))
    u = U - back
    e = c.d(c.d(u)) - A * u / (1 + B * u * u) - F
    if power_form:
        ncc[K] = lambda z: 1e5 * (2 + np.sin(z))
        e = K * c.d(c.d(U)) - k * K * c.d(c.d(W)) - K * (A * u / (1 + B * u * u)) - K * F
    c.solve_for(U, e, c0 * np.exp(-1.0) + _v(-1.0), c0 * np.exp(1.0) + _v(1.0))
    sol = c.newton(ncc, guess, tol, 0.5)
    return sol, np.max(np.abs(_on(sol, "U") - c0 * np.exp(XS) - _v(XS)))


@pytest.mark.parametrize("power_form, unknown_background", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("tol", [2.2e-5, 7.1e-10])
@pytest.mark.parametrize("c0", [0.0, 335856.69891492266])
def test_a_quotient_that_32_points_do_not_resolve_is_refused_with_and_without_background(
        c0, tol, power_form, unknown_background):
    """The exact coefficient has a tail above 1e-8 on 32 points, at the guess and at the solution. The verdict does
    not depend on the background; on 48 points the same problem is solved."""
    assert _tail(lambda z: (1 + B * _v(z) ** 2) ** -2, 32) > 5e-8
    with pytest.raises(DiscretizationError, match="not resolved on this grid"):
        _quotient(32, c0, tol, power_form, unknown_background)


@pytest.mark.parametrize("c0", [0.0, 3e3])
def test_the_same_quotient_on_48_points(c0):
    assert _tail(lambda z: (1 + B * _v(z) ** 2) ** -2, 48) < 1e-11
    sol, err = _quotient(48, c0, 1e-7, False, False)
    assert sol.converged and err < 1e-6
