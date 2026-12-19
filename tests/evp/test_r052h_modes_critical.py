"""Lot (0.5.2): mode normalisation on the maximum of the expansion (7C-1) and the
achieved accuracy of critical() at a multiple root (review r051s2_adv, D-ii).

Oracles are closed forms: the heat eigenfunctions cos(pi z / 2) and sin(pi (z + 1) / 4) (maximum 1,
at the centre and at the Neumann wall), and the roots of polynomial growth rates g(r)."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning
from conatus.expert import (EVP, CartesianCoordinates, ComplexFourier, Domain, Field, Parameter,
                            ParametricEVP, critical, diff)


def _heat(N, neumann_top=False):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T = dz(dz(T))")
    if neumann_top:
        m.at("bottom", T=0)
        m.at("top", "dz(T) = 0")
        target = -(np.pi / 4) ** 2
    else:
        m.at("walls", T=0)
        target = -(np.pi / 2) ** 2
    r = m.eigenvalues(N=N)
    return r.mode(int(np.argmin(np.abs(r.values - target))))


@pytest.mark.parametrize("N", [24, 25, 64])
def test_mode_is_normalised_on_the_maximum_of_its_expansion(N):
    """7C-1: the grid maximum missed the true maximum by ~1/N^2 (5.3e-3 between N = 24 and 25);
    now the normalised mode is the closed form cos(pi z / 2) to the eigenvector's accuracy."""
    md = _heat(N)
    z = np.linspace(-1, 1, 401)
    v = np.asarray(md.at("T", z=z)).ravel()
    assert np.abs(v - np.cos(np.pi * z / 2)).max() < 1e-10, np.abs(v - np.cos(np.pi * z / 2)).max()
    assert np.abs(md["T"]).max() <= 1 + 1e-14                     # grid values below the maximum
    assert "between the grid points" in md.explain()


def test_mode_maximum_at_a_wall_off_the_grid():
    """The maximum of sin(pi (z + 1) / 4) is at the Neumann wall z = 1, which no Gauss grid point
    reaches: the normalisation clamps the search to the wall."""
    md = _heat(32, neumann_top=True)
    z = np.linspace(-1, 1, 401)
    v = np.asarray(md.at("T", z=z)).ravel()
    exact = np.sin(np.pi * (z + 1) / 4)
    assert np.abs(v - exact).max() < 1e-10, np.abs(v - exact).max()


def test_two_resolutions_agree_to_rounding():
    """Control (the repro of 7C-1): N and N + 1 agree to 1e-12, not to 5e-3."""
    z = np.linspace(-1, 1, 201)
    a, b = (np.asarray(_heat(n).at("T", z=z)).ravel() for n in (24, 25))
    assert np.abs(a - b).max() < 1e-12


def _toy(g):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [ComplexFourier(x, 4, (0, 2 * np.pi), dealias=1)])
    u, r, s = Field("u", D), Parameter("r", 1.0), Parameter("s", dtype=complex)
    pb = EVP([u], eigenvalue=s, name="toy")
    pb.add_equation((s * u - g(r) * u - diff(diff(u, x), x), 0))
    return ParametricEVP(pb, [r])


def test_critical_states_its_accuracy_at_a_triple_root():
    """D-ii: g(r) = (r - 1)^3 written expanded (rounding ~1e-15 by cancellation): the root is only
    determined to ~rounding^(1/3) ~ 1e-5. The returned value was 1.0000072 for xtol = 1e-9 with
    nothing said; now the achieved accuracy is stated (warning, CriticalPoint.accuracy) and bounds
    the actual error."""
    P = _toy(lambda r: r ** 3 - 3 * r * r + 3 * r - 1)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        cp = critical(P, "r", bracket=(0.3, 1.9), xtol=1e-9)
    err = abs(cp.value - 1.0)
    assert cp.accuracy_note and "achieved accuracy" in cp.accuracy_note
    assert any(issubclass(w.category, CorrectnessWarning) and "achieved accuracy" in str(w.message)
               for w in W)
    assert cp.accuracy >= err and cp.accuracy > 1e-9, (cp.accuracy, err)
    assert "ACCURACY" in repr(cp) and "achieved accuracy" in cp.explain()


def test_critical_simple_root_says_nothing():
    """Control: a simple root (0.01 - (r - 1)^2 on (0.95, 3), root 1.1) keeps xtol, no warning."""
    P = _toy(lambda r: 0.01 - (r * r - 2 * r + 1))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        cp = critical(P, "r", bracket=(0.95, 3.0), xtol=1e-9)
    assert abs(cp.value - 1.1) < 1e-12
    # the accuracy stated is the requested tolerance xtol |p| + atol (never below it)
    assert not cp.accuracy_note and 1e-9 * 1.1 <= cp.accuracy <= 1e-9 * 1.1 + 1e-11
    assert not any("achieved accuracy" in str(w.message) for w in W)
