"""Lot (d01b-1): the spectral tail of a solution driven by a right-hand side whose terms cancel.

The Lane-Emden twin runs Newton by hand, one LBVP per correction d: lap(d) + n F^(n-1) d + lift(tau)
= -(lap(F) + F^n). At convergence the right-hand side is rounding noise of its terms (|lap F| ~ 1e2,
value ~ 1e-13), d is that noise (max |d| = 1.8e-15 beside max |F| = 6.9), its spectrum is flat, and
its tail read against its own maximum (1.7e-3) was warned as UNDER-RESOLVED although F was
converged to 1e-13. The tail is now read against the rounding of
the right-hand side: 1e3 eps x (largest term / value) of every equation with data.

Oracle: closed forms. F = sin(pi z) + 0.3 cos(2 pi z) is resolved to rounding at N = 32, and
G = F'' is its exact second derivative: the right-hand side G - F'' cancels to rounding and the
solution d of d'' = G - F'', d(+-1) = 0 is noise (|d| ~ 1e-15). Controls: an unresolved source
(tanh of width 0.01) is still flagged, alone and behind a cancelling constant (G + C - C', C = C' =
1e9: data rounding 1e3 eps C = 2e-4, the tail of the data is real and above it, still flagged;
behind C = 1e12 a tail below 0.2 is at that rounding and is not judged, by design).
"""
import warnings

import numpy as np

from conatus import resolution as R
from conatus.errors import UnderResolvedWarning
from conatus.expert import LBVP, CartesianCoordinates, Chebyshev, Domain, Field, discretize, interp, lift, diff

PI = np.pi
F_ = lambda z: np.sin(PI * z) + 0.3 * np.cos(2 * PI * z)
F2 = lambda z: -PI ** 2 * np.sin(PI * z) - 1.2 * PI ** 2 * np.cos(2 * PI * z)


def _solve(N, extra=None, consts=False):
    cs = CartesianCoordinates("z")
    z = cs["z"]
    bz = Chebyshev(z, N, (-1, 1), dealias=1)
    D = Domain(cs, [bz])
    d, F, G = Field("d", D), Field("F", D), Field("G", D)
    t1, t2 = Field("t1", D.without(z)), Field("t2", D.without(z))
    C1, C2 = Field("C1", D), Field("C2", D)
    rhs = G - diff(diff(F, z), z)
    if consts:
        rhs = rhs + C1 - C2
    pb = LBVP([d, t1, t2])
    pb.add_equation((diff(diff(d, z), z) + lift(t1, bz, -1) + lift(t2, bz, -2), rhs))
    pb.add_equation((interp(d, z, "left"), 0))
    pb.add_equation((interp(d, z, "right"), 0))
    g = (lambda z: F2(z) + extra(z)) if extra else F2
    data = {F: F_, G: g}
    if consts:
        data.update({C1: lambda z: 1e9 + 0 * z, C2: lambda z: 1e9 + 0 * z})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = discretize(pb).solve(data)
    warned = [x for x in w if issubclass(x.category, UnderResolvedWarning) and "under-resolved" in str(x.message)]
    return sol, warned


def test_noise_of_a_cancelling_rhs_is_not_under_resolution():
    sol, warned = _solve(32)
    d = np.asarray(sol.coeffs["d"])
    assert np.abs(d).max() < 1e-12                                  # d is rounding noise
    eta = sol.cancel()[0]
    assert eta is not None and eta > 1e12, eta                      # terms ~1e1, value ~1e-14
    before = R.solution_tails(sol.plan, sol.coeffs, sol.rhs)        # judged on its own scale
    assert before.bad, before.statement()                           # the former false alarm
    assert not warned, [str(x.message) for x in warned]
    assert sol._tails.rounding and not sol._tails.bad, sol._tails.statement()
    assert "rounding of a right-hand side" in sol.explain()


def test_unresolved_source_is_still_flagged():
    sol, warned = _solve(32, extra=lambda z: 0.05 * np.tanh((z - 0.3) / 0.01))
    assert sol._tails.bad and warned, sol._tails.statement()
    assert not any(s.startswith("d ") for s in sol._tails.rounding)


def test_unresolved_source_behind_a_cancelling_constant_is_still_flagged():
    sol, warned = _solve(24, extra=lambda z: np.tanh((z - 0.3) / 0.01), consts=True)
    eta = sol.cancel()[0]
    assert eta is not None and eta > 1e8, eta                       # 1e9 terms beside a value ~1
    assert any("data of equation 0" in s for s in sol._tails.bad) and warned, sol._tails.statement()


def test_resolved_solution_unchanged():
    """No cancellation (G - F'' with G = cos(pi z / 2) - F'' + F'' ~ 1e1 terms, value ~ 1e1): resolved, no flag."""
    sol, warned = _solve(32, extra=lambda z: -F2(z) + np.cos(PI * z / 2))
    assert not warned and not sol._tails.bad and not sol._tails.rounding, sol._tails.statement()
