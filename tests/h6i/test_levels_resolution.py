"""The declared levels of the resolution statements, pinned by behaviour.

* ``resolution_report`` says "resolved" at a tail <= 1e-8, "marginal" up to 1e-4 and
  "under-resolved" above;
* the predicted resolution N does not depend on the mean (the decay fit is relative to the largest
  coefficient above mode 0);
* a solve says UNDER-RESOLVED exactly when the envelope tail of an unknown is above 1e-4, and
  names the unknown with the largest tail;
* data whose misfit off the grid is above 1e-2 are named as not resolved, below it they are not;
* an unknown with a single non-finite coefficient is named as non-finite.

The levels are written as literals (the documented values, guide resolution pages): a comparison
with the module constant would move with the constant and pin nothing. The envelope tail is
E[M - w] / E[1], as measured (0.5.2: a constant added to a field does not change its tail; the
rounding of the mean decides only whether the tail can be judged, it is not subtracted).
Oracles: geometric coefficients c_n = r^n (closed-form tails and N), the exact solution of an
aliased-data problem, and an envelope tail computed here with numpy.
"""
import math
import re
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus import resolution as R
from conatus.errors import UnderResolvedWarning
from conatus.ir.bases import Chebyshev
from conatus.ir.coords import CartesianCoordinates

SOLVE_LEVEL = 1e-4              # documented solve tail level
TARGET, MARGINAL = 1e-8, 1e-4   # documented report levels
PROBE_LEVEL = 1e-2              # documented off-grid data level


def _window(M):
    return max(2, math.ceil(0.1 * M))


def _tail(c):
    """Envelope tail of 1-D Chebyshev coefficients as measured, relative to the largest coefficient
    above mode 0 (independent of conatus.ir.tails)."""
    a = np.abs(np.asarray(c, dtype=complex).ravel())
    E = np.maximum.accumulate(a[::-1])[::-1]
    M = E.size
    return float(E[M - _window(M)]) / float(E[1])


def _cheb(N):
    return Chebyshev(CartesianCoordinates("x")["x"], N, (-1, 1), dealias=1.5)


# ---------------------------------------------------------------- resolution_report verdicts
@pytest.mark.parametrize("r, verdict", [(0.80, "under-resolved"),     # tail 0.8^35 = 4.1e-4
                                        (0.70, "marginal"),           # 0.7^35 = 3.8e-6
                                        (0.50, "resolved")])          # 0.5^35 = 2.9e-11
def test_report_verdict_follows_the_documented_levels(r, verdict):
    """N = 40 (window 4): the tail of r^n is r^36 / r = r^35, as measured (the rounding of the mean
    c_0 = 1, a few eps, is far below it); the verdict is set by 1e-8 and 1e-4."""
    N = 40
    est = R.estimate_modes(r ** np.arange(N), _cheb(N))
    tail = r ** 36 / r
    assert math.isclose(est.direction.tail, tail, rel_tol=1e-12)
    expected = ("resolved" if tail <= TARGET else "marginal" if tail <= MARGINAL else "under-resolved")
    assert expected == verdict
    assert est.direction.verdict == verdict


# ---------------------------------------------------------------- the decay fit ignores the mean
@pytest.mark.parametrize("mean", [0.0, 1.0, 1e8, 2e11])
def test_estimated_N_does_not_depend_on_the_mean(mean):
    """c_0 = mean, c_n = 0.25^n: the predicted N is the smallest M with 0.25^(M - w(M) - 1) <= 1e-8
    (closed form of the fitted decay, relative to the largest coefficient above mode 0), whatever
    the mean. At 2e11 the variation 0.25 is still above the constant-to-rounding floor of the mean,
    but a fit floored on max |c| would keep two points above mode 0 and fit the mean."""
    N, r = 32, 0.25
    c = r ** np.arange(N)
    c[0] = mean
    want = next(M for M in range(3, 1000) if M - _window(M) >= 1 and r ** (M - _window(M) - 1) <= TARGET)
    est = R.estimate_modes(c, _cheb(N))
    assert est.N == want, (mean, est.N, want)


# ---------------------------------------------------------------- the solve statement level
def _layers(nu, N, second=True):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="layers", nu=nu)
    m.scalar("u")
    eqs = ["nu*dz(dz(u)) - u = 1"]
    if second:
        m.scalar("v")
        eqs.append("dz(dz(v)) - v = 1")
    m.equations(*eqs)
    if second:
        m.at("walls", u=0, v=0)
    else:
        m.at("walls", u=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(N)
    return sol, [x for x in w if issubclass(x.category, UnderResolvedWarning)]


def test_solve_statement_level_is_1e_4():
    """nu u'' - u = 1, nu = 1e-3, swept in N: UNDER-RESOLVED is said exactly when the envelope
    tail of u is above 1e-4, and the sweep has tails in (1e-4, 1e-3)."""
    seen_band = False
    for N in range(16, 97, 2):
        sol, w = _layers(1e-3, N, second=False)
        t = _tail(sol.coeffs["u"])
        if abs(t / SOLVE_LEVEL - 1) < 0.02:
            continue                          # too close to the level to judge a rounding
        under = t > SOLVE_LEVEL
        seen_band |= SOLVE_LEVEL < t < 10 * SOLVE_LEVEL
        assert ("UNDER-RESOLVED" in sol.explain()) == under, (N, t)
        assert bool(w) == under, (N, t)
    assert seen_band


def test_statement_names_the_largest_tail():
    """Two decoupled unknowns: u (layer, nu = 1e-3) and v (smooth), both below the level, at the
    first N where u's tail is between 1e-10 and 1e-5 (above the rounding of the means): explain()
    names u and prints its tail, the largest of the two."""
    for N in range(24, 97, 4):
        sol, w = _layers(1e-3, N)
        tu, tv = _tail(sol.coeffs["u"]), _tail(sol.coeffs["v"])
        if 1e-10 < tu < 1e-5:
            break
    else:
        raise AssertionError("no N with a tail of u between 1e-10 and 1e-5")
    assert tv < tu < SOLVE_LEVEL and not w, (N, tu, tv)
    m = re.search(r"largest spectral tail ([0-9.e+-]+) \((\w+) along", sol.explain())
    assert m, sol.explain()
    assert m.group(2) == "u"
    assert math.isclose(float(m.group(1)), tu, rel_tol=0.06)      # printed with 2 digits


# ---------------------------------------------------------------- the off-grid data probe level
def _aliased(eps, N=64):
    """f = sin x + eps sin(65 x) on 64 Fourier points: the grid sees (1 + eps) sin x. Exact solution
    of u - u'' = f: sin(x)/2 + eps sin(65 x)/4226; the solve returns (1 + eps) sin(x)/2."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)))
        m.scalar("u")
        m.given(f=lambda x: np.sin(x) + eps * np.sin(65 * x))
        m.equations("u - dx(dx(u)) = f")
        sol = m.solve(N=N)
    warned = any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message) for x in w)
    x = np.asarray(sol.coordinate("x")).ravel()
    err = np.abs(np.asarray(sol.grid("u")).ravel().real - np.sin(x) / 2).max() / 0.5
    return sol, warned, err


def test_aliased_data_with_a_percent_level_error_is_flagged():
    """eps = 0.03: misfit off the grid ~2 eps / (1 + eps) = 0.058, between the level 1e-2 and
    1e-1; the solution is 3 % off at the grid points, so the data must be named."""
    sol, warned, err = _aliased(0.03)
    assert 0.02 < err < 0.04
    assert warned and "INPUT DATA NOT RESOLVED" in sol.explain()


def test_aliased_data_below_the_level_is_not_flagged():
    """eps = 1e-3: misfit ~2e-3 < 1e-2: not flagged (the level is pinned from both sides)."""
    sol, warned, _ = _aliased(1e-3)
    assert not warned and "INPUT DATA NOT RESOLVED" not in sol.explain()


# ---------------------------------------------------------------- one non-finite coefficient is named
def test_a_single_nan_coefficient_is_named_non_finite():
    """solution_tails on the coefficients of a solve with one entry replaced by NaN: the unknown is
    listed as non-finite and the statement says so, rather than skipping it from the tail check
    without a word. Function level: no solve path is known to return a partly non-finite unknown
    today (defence in depth)."""
    sol, _ = _layers(1.0, 32, second=False)
    c = np.array(sol.coeffs["u"], dtype=float, copy=True)
    c[5] = np.nan
    out = R.solution_tails(sol.plan, {"u": c})
    assert out.nonfinite == ["u"]
    assert "non-finite coefficients in u" in out.statement()
