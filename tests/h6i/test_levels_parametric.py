"""Refusal levels of the parametric eigenvalue problem.

* an evaluation where a coefficient discarded at the nominal value would change a row by 1e-7 is
  refused (the eigenvalue would be wrong at 1e-7);
* a derivative missing a coefficient of relative size 1e-5 is refused, not returned as exact
  (sensitivities, tracking and critical() read it);
* critical() does not return the crossing of the tracked mode when another mode grows there by
  1e-7 (a regression test: the scan reselects the least stable mode first, so this case does not
  reach the final mode-switch guard).

Oracle: the closed-form one-unknown pencils s u + (1 + c r) u = 0 (eigenvalue -(1 + c r),
derivative dL/dr = c), and a two-mode pencil with known crossings.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ConvergenceError, ParameterError


def _pencil(c, nominal):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), r=nominal)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations(f"s*u + (1 + {c!r}*r)*u = 0")
    return m.parametric(8, over=("r",))


def test_evaluation_refused_where_a_discarded_coefficient_matters_at_1e_7():
    """c = 1e-15, nominal r = 1: c r is discarded; at r = 1e3 it is 1e-12 of the row (answered),
    at r = 1e8 it is 1e-7 (refused)."""
    P = _pencil(1e-15, 1.0)
    assert abs(P.solve(r=1e3).values[0].real + 1.0) < 1e-11
    with pytest.raises(ParameterError, match="discarded"):
        P.solve(r=1e8)


def test_derivative_refused_where_the_discarded_coefficient_is_1e_5():
    """c = 1e-5, nominal r = 1e-10: c r = 1e-15 of the entry at the nominal value, discarded; the
    exact dL/dr is c = 1e-5 per unit of the diagonal, and the derivative read without it is refused
    (level 1e-8), not returned as 0."""
    P = _pencil(1e-5, 1e-10)
    with pytest.raises(ParameterError, match="derivative along r"):
        P.derivative("r", r=1e-10)


def _two_modes(delta):
    """u: s = (r - 1) - k^2, v: s = (r - 1)/2 + delta - k^2 (k = 0, +-1, -2): v crosses at
    r = 1 - 2 delta, before u; at the midpoint start r = 1.75 u is the least stable."""
    from conatus.expert import (EVP, CartesianCoordinates, ComplexFourier, Domain, Field, Parameter,
                                ParametricEVP, diff)
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [ComplexFourier(x, 4, (0, 2 * np.pi), dealias=1)])
    u, v = Field("u", D), Field("v", D)
    r, s = Parameter("r", 1.0), Parameter("s", dtype=complex)
    pb = EVP([u, v], eigenvalue=s, name="two modes")
    pb.add_equation((s * u - (r - 1) * u - diff(diff(u, x), x), 0))
    pb.add_equation((s * v - (0.5 * r - 0.5 + delta) * v - diff(diff(v, x), x), 0))
    return ParametricEVP(pb, [r])


def test_critical_point_is_not_returned_when_another_mode_grows_by_1e_7():
    """Newton on the tracked u gives r = 1, where v grows at 1e-7. The true critical value is
    1 - 2e-7: asked to xtol = 1e-9, r_c = 1 must be refused (mode switch) or the true value
    returned, never r = 1."""
    from conatus.expert import critical
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cp = critical(_two_modes(1e-7), "r", bracket=(0.5, 3.0), xtol=1e-9)
        except ConvergenceError:
            return
    assert abs(cp.value - (1 - 2e-7)) < 1e-8, (cp.value, cp.verified, cp.log)
