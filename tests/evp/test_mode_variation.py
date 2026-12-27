"""An unresolved layer beside a constant, in the mode reported first.

s u = nu u'' - u + v with u -+ beta u' = 0 at the walls, s v = v'' with v' = 0. Oracle, closed form:
the neutral mode s = 0 is v = 1, u = 1 - J cosh(z / d) / cosh(1 / d), d = sqrt(nu), with
J = 1 / (1 + (beta / d) tanh(1 / d)). At nu = 1e-10 no N here holds the layer (d = 1e-5): u away from
the walls is off by many J. The spectral tail, an energy over the whole unknown, passed below J = 1e-5.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ResolutionWarning


def _layer(beta, nu):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), nu=nu, beta=beta)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = nu*dz(dz(u)) - u + v", "s*v = dz(dz(v))")
    m.at("bottom", "u - beta*dz(u) = 0")
    m.at("top", "u + beta*dz(u) = 0")
    m.at("walls", "dz(v) = 0")
    return m


def _solve(m, *a, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = m.eigenvalues(*a, **kw)
    return res, [str(w.message) for w in rec if issubclass(w.category, ResolutionWarning)]


def _error(res, nu, beta):
    """max |u - exact| over the grid, v = 1."""
    i = int(res.order()[0])
    assert abs(res.values[i]) < 1e-6
    q = res.mode(i)
    z, u = np.ravel(q.coordinate("z")), np.ravel(q["u"]) / np.ravel(q["v"]).mean()
    d = np.sqrt(nu)
    J = 1 / (1 + beta / d * np.tanh(1 / d))
    return float(np.abs(u - (1 - J * np.exp((np.abs(z) - 1) / d) * (1 + np.exp(-2 * np.abs(z) / d))
                             / (1 + np.exp(-2 / d)))).max()), J


@pytest.mark.parametrize("N", [32, 64, 128])
@pytest.mark.parametrize("J", [1e-4, 1e-8, 1e-10, 1e-12])
def test_unresolved_layer_beside_a_constant_warns(N, J):
    beta = 1e-5 / J
    res, msgs = _solve(_layer(beta, 1e-10), N)
    err, jump = _error(res, 1e-10, beta)
    assert err > jump                                    # the shape is wrong by more than the layer
    assert len(msgs) == 1 and res.unresolved_note == msgs[0]
    if J <= 1e-8:
        assert "variation of 'u'" in msgs[0] and "eigenvalue may still be right" in msgs[0]


def test_unresolved_layer_warns_with_a_drift_test():
    res, msgs = _solve(_layer(1e3, 1e-10), 64, drift=96, drift_tol=1e-6)
    assert len(msgs) == 1 and "variation of 'u'" in msgs[0]


@pytest.mark.parametrize("N", [48, 96, 160])
@pytest.mark.parametrize("J", [1e-2, 1e-6, 1e-9, 1e-11, 1e-12, 1e-13])
def test_resolved_layer_is_silent(N, J):
    res, msgs = _solve(_layer(0.1 / J, 1e-2), N)
    err, jump = _error(res, 1e-2, 0.1 / J)
    # the eigenvector carries the rounding of the eigensolver, up to about 1e-11 at N = 160: a layer
    # below it is lost in it, not unresolved
    assert err < 1e-4 * jump + 2e-11
    assert not msgs and not res.unresolved_note


@pytest.mark.parametrize("N", [32, 128, 256])
def test_constant_modes_are_silent(N):
    """Neutral modes that are constant: their last coefficients hold only rounding, also where the
    operator is non-normal (advection) or has a variable coefficient."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), Pe=10.0, k=1e3)
    m.scalar("u")
    m.scalar("v")
    m.given(g=lambda z: np.exp(2 * z))
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dz(dz(u)) + Pe*dz(u) - k*g*(u - v)", "s*v = 3*dz(dz(v)) + k*g*(u - v)")
    m.at("walls", "dz(u) = 0", "dz(v) = 0")
    res, msgs = _solve(m, N)
    assert abs(res.values[res.order()[0]]) < 1e-5
    assert not msgs and not res.unresolved_note
