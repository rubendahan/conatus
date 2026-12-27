"""Lot r051r2 (review r051 of 17/12, R5, R10, R3): follow-ups of (test_mean_hidden.py).

* R5, the drift test (``conatus.solvers.evp.drift_references``): the common shift of the finer
  spectrum was taken from all its eigenvalues, so two decoupled unknowns shifted by -A made the
  majority, the centre moved to -A, and the modes of a third, unshifted unknown were judged
  against |sigma - c| ~ A: at A = 1e6 and 1e8 modes 1e-3 to 4e-2 off were kept, without a word.
  Now each mode's size is min(|sigma|, |sigma - c|). Oracle: the exact families
  -(n pi / 2)^2 and -A - (n pi / 2)^2 of u'' = s u with u(+-1) = 0.
* R10, the data probe (``conatus.resolution._misfit``): one denominator, the largest variation
  over every component. W = (1e3 sin x, sin 65 x) on 64 points: the aliased second component
  (sin 65 x == sin x on the grid) was judged against 2e3. Now per component.
* R3, the NCC tail on the annulus spin components and the shell radial series of l > 0: the
  constant T_0 was in the reference (mean_free=False), so U = U0 + tanh((r - 1.5) / 0.05) e_phi
  was refused at U0 = 0 and accepted at large U0. Now mean-free there.
"""
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import conatus as cn
from conatus import resolution as R
from conatus.errors import DiscretizationError, UnderResolvedWarning
from conatus.solvers.evp import drift_ratios

LAM = -(np.arange(1, 400) * np.pi / 2) ** 2


# ---------------------------------------------------------------- R5: the drift test
@pytest.mark.parametrize("A", [0.0, 1e6, 1e8, -1e6, 1e6j])
def test_shifted_majority_does_not_loosen_the_unshifted_modes(A):
    """Synthetic finer spectrum: two families at -A - lam (the majority) and one at lam. Modes
    of the coarse spectrum at rounding distance are kept; v modes displaced by 1e-3 of
    themselves are removed at every A. Before: at A = 1e6 their ratio was 1e-3 |lam| / 1e6."""
    hi = np.concatenate([A + LAM[:40], A + LAM[:40], LAM[:40]])
    rng = np.random.default_rng(3)
    lo = np.concatenate([A + LAM[:20], LAM[:20]])
    lo = lo + 1e-16 * np.abs(lo) * rng.standard_normal(lo.size)   # rounding of the solve
    moved = np.arange(25, 32)                     # v modes 6..12
    lo[moved] = LAM[moved - 20] * (1 + 1e-3)
    d = drift_ratios(lo, hi)
    assert np.all(d[moved] > 1e-6), (A, d[moved])
    assert np.all(np.delete(d, moved) <= 1e-6), (A, np.delete(d, moved).max())


@pytest.mark.parametrize("A", [0.0, 1e6, 1e8])
def test_kept_modes_beside_a_shifted_majority_are_accurate(A):
    """Model: u, w shifted by -A, v not. Every kept mode is within 1e-5 of its own eigenvalue
    (the shift left out). Before: N = 24, A = 1e6 kept 4 v modes up to 1.3e-3 off, 1e8 11 up to
    4e-2."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="spect", A=A)
    m.scalar("u")
    m.scalar("w")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u))", "s*w = -A*w + dz(dz(w))", "s*v = dz(dz(v))")
    m.at("walls", u=0, w=0, v=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = np.asarray(m.eigenvalues(N=24, drift=36, drift_tol=1e-6).values)
    n_v = 0
    for x in s:
        ev, eu = np.abs(LAM - x), np.abs(LAM - A - x)
        if ev.min() <= eu.min():
            n_v += 1
            err = ev.min() / abs(LAM[ev.argmin()])
        else:
            err = eu.min() / abs(LAM[eu.argmin()])
        assert err <= 1e-5, (A, x, err)
    assert n_v >= 5                                # the resolved v modes are still kept


# ---------------------------------------------------------------- R10: the data probe
N = 64
XG = 2 * np.pi * np.arange(N) / N
XO = np.sort(np.random.default_rng(1).uniform(0, 2 * np.pi, 301))


def _misfit(f):
    v, p = f(XG), f(XO)
    b = R._LineBasis(SimpleNamespace(bounds=(0.0, 2 * np.pi), periodic=True), XG)
    return R._misfit(v, p, b.at(b.series(v), XO, True))


@pytest.mark.parametrize("big", [1.0, 1e3, 1e8, 1e12])
def test_large_component_does_not_hide_an_aliased_one(big):
    """sin 65 x is sin x on the 64-point grid: misfit ~2 against its own variation 1."""
    assert _misfit(lambda x: np.stack([big * np.sin(x), np.sin(65 * x)], axis=1)) > 1.0


@pytest.mark.parametrize("big", [1.0, 1e3, 1e12])
def test_resolved_components_are_not_reported(big):
    assert _misfit(lambda x: np.stack([big * np.sin(x), np.sin(3 * x) + 5.0], axis=1)) < 1e-8


def test_rounding_component_is_not_judged():
    """A component at the rounding level of the field (1e-17 of it) is not data to judge."""
    assert _misfit(lambda x: np.stack([np.sin(x), 1e-17 * np.sin(65 * x)], axis=1)) < 1e-8


@pytest.mark.parametrize("big", [0.0, 1e3])
def test_aliased_component_of_a_vector_given_is_warned(big):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="vec_alias")
    m.scalar("u")
    m.given("W", (lambda b: (lambda x, z: np.array([b * np.sin(x) + 0 * z,
                                                     np.sin(65 * x) + 0 * z])))(big), rank=1)
    m.equations("lap(u) - u = W@ez")
    m.at("walls", u=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.solve(N=(N, 16))
    assert any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message)
               for x in w), big


# ---------------------------------------------------------------- R3: NCC mean on curved plans
def _annulus_vector(U):
    m = cn.Model(cn.Annulus(1.0, 2.0), name="spin_ncc", kappa=1e-2)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given("W", lambda phi, r: np.stack(np.broadcast_arrays(U(r) + 0 * phi, 0 * r + 0 * phi)),
            rank=1)
    m.equations("s*u + W@grad(u) = kappa*lap(u)")
    m.at("walls", u=0)
    return m


@pytest.mark.parametrize("U0", [0.0, 1e4, 1e8])
def test_annulus_spin_ncc_mean_does_not_hide_a_layer(U0):
    """U0 + tanh((r - 1.5) / 0.05) e_phi at Nr = 24 is refused whatever U0 (before: from about
    U0 = 1e4 on it was accepted)."""
    m = _annulus_vector(lambda r: U0 + np.tanh((r - 1.5) / 0.05))
    with pytest.raises(DiscretizationError):
        m.eigenvalues(N=(4, 24), m=1)


@pytest.mark.parametrize("U0", [0.0, 1e8])
def test_annulus_spin_ncc_smooth_with_a_mean_is_accepted(U0):
    """Control: U0 + (r - 1.5) e_phi is exact on the grid (its mean's rounding is not judged)."""
    res = _annulus_vector(lambda r: U0 + (r - 1.5)).eigenvalues(N=(4, 24), m=1)
    assert np.asarray(res.values).size


@pytest.mark.parametrize("U0", [0.0, 1e8])
def test_shell_l2_ncc_mean_does_not_hide_a_layer(U0):
    """(U0 + tanh((r - 1.5) / 0.05)) P2(cos theta): only l = 2 content, judged on the shell's T
    series at l = 2. Before: refused at U0 = 0, accepted at U0 = 1e8 (Nr = 24, 48)."""
    m = cn.Model(cn.Shell(1.0, 2.0), name="shell_l2", kappa=1e-2)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(U=lambda phi, theta, r: (U0 + np.tanh((r - 1.5) / 0.05))
            * 0.5 * (3 * np.cos(theta) ** 2 - 1) + 0 * phi)
    m.equations("s*u + 1j*U*u = kappa*lap(u)")
    m.at("walls", u=0)
    with pytest.raises(DiscretizationError):
        m.eigenvalues(N=(4, 8, 24), m=0)
