"""0.5.3 (7B-10, D7): the regularity test of a pencil does not depend on the unit of an
unknown. Up to 0.5.0 Orr-Sommerfeld-Squire with v in unit 1e-12 was refused, "pencil numerically
singular". Oracles: Orszag's eigenvalue 0.23752649 + 0.00373967i (Re = 1e4, alpha = 1), carried here
by k^2 = alpha^2 + beta^2 = 1 (beta = 0 in the vertical-velocity equation), and the unit-1 spectrum."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import RankError

C_OS = 0.23752649 + 0.00373967j


def spectrum(av=1.0, ae=1.0, k=1.0, N=64, gauge=True):
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), Re=1e4, alpha=1.0, k2=1.0)
    m.scalar("V")
    m.scalar("E")
    m.given(U=lambda y: 1 - y**2)
    m.eigenvalue("c", growth="imag")
    v, e = f"(V/{av!r})", f"(E/{ae!r})"
    m.equations(f"{k!r}*((dy(dy(dy(dy({v})))) - 2*k2*dy(dy({v})) + k2**2*{v})/(1j*alpha*Re) "
                f"- U*(dy(dy({v})) - k2*{v}) + dy(dy(U))*{v} + c*(dy(dy({v})) - k2*{v})) = 0",
                f"(dy(dy({e})) - k2*{e})/(1j*alpha*Re) - U*{e} + c*{e} = dy(U)*{v}")
    m.at("walls", "V = 0", "dy(V) = 0")
    m.at("walls", E=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.eigenvalues(N, drift=96, drift_tol=1e-6)
    return r.values[r.order()]


@pytest.mark.parametrize("av,ae,k", [(1e-12, 1.0, 1.0), (1e12, 1.0, 1.0), (1.0, 1e-12, 1.0), (1.0, 1e12, 1.0),
                                     (1e-7, 1e5, 1.0), (1e-12, 1.0, 1e12), (1.0, 1.0, 1e-12)])
def test_units_and_scale(av, ae, k):
    ref, got = spectrum(), spectrum(av, ae, k)
    assert np.min(np.abs(got - C_OS)) < 2e-8
    assert got.size == ref.size
    for s in ref:                               # the same set of drift-converged modes
        assert np.min(np.abs(got - s)) < 1e-6


@pytest.mark.parametrize("a", [1e-12, 1.0, 1e12])
def test_a_pencil_without_gauge_is_refused_in_every_unit(a):
    """s v = v'' with v' = 0 and an unknown q entering only through q': no level for q."""
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)))
    m.scalar("v")
    m.scalar("q")
    m.eigenvalue("s", growth="real")
    m.equations("s*v = dy(dy(v))", f"dy(dy(q))/{a!r} = v")
    m.at("walls", v=0)
    m.at("walls", "dy(q) = 0")
    with pytest.raises(RankError):
        m.eigenvalues(24)
