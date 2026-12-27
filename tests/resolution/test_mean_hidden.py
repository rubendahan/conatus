"""Lot (P1b, P2; decision): a constant mean must not hide what the checks
measure. Three checks compared a deviation with a size that includes the mean:

* the off-grid data probe (``conatus.resolution``): misfit / max(|v|, |p|). f = U0 + sin(65 x) on
  64 Fourier points (aliased to sin x) and f = U0 + T64 on 32 Chebyshev points (constant on the
  grid) were warned for U0 <= 1e2 only; a callable whose grid values were all zero was never
  sampled. Now relative to the variation of the data about its mean;
* the NCC coefficient tail (``conatus.ir.tails.coefficient_tail``, ``_ncc_coeffs``): max |a[-3:]| /
  max |a|. U = U0 + tanh(z / 0.05) at N = 32 was refused for U0 <= 1e4 and accepted from 1e8 on.
  Now relative to the largest coefficient above the constant (mean-free);
* the drift test (``conatus.solvers.evp.drift_ratios``): |d sigma| / |sigma| with |sigma| ~ k U0 for
  a Doppler-shifted spectrum. Now from the common shift of the spectrum when it dominates.

Oracles: closed forms (the aliasing identities on the grid; the exact Doppler shift s(U0) =
s(0) - i k U0 of a constant added to U) and a finer resolution of the same problem.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus import resolution as R
from conatus.errors import DiscretizationError, ResolutionError, UnderResolvedWarning
from conatus.ir.tails import coefficient_tail
from conatus.solvers.evp import drift_centre, drift_ratios

MEANS = (0.0, 1.0, 1e3, 1e8)


def _data_warned(w):
    return any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message)
               for x in w)


def _solve(f, box, eq, N, walls=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = cn.Model(box)
        m.scalar("u")
        m.given(f=f)
        m.equations(eq)
        if walls is not None:
            m.at("walls", u=walls)
        sol = m.solve(N=N)
    return sol, w


def _fourier(U0, k=65, N=64):
    return _solve(lambda x: U0 + np.sin(k * x), cn.Box(x=cn.periodic(2 * np.pi)),
                  "u - dx(dx(u)) = f", N)


def _cheb(U0, N=32, wall=None):
    return _solve(lambda z: U0 + np.cos(64 * np.arccos(np.clip(z, -1, 1))), cn.Box(z=cn.walls(-1, 1)),
                  "u - dz(dz(u)) = f", N, walls=U0 if wall is None else wall)


# ---------------------------------------------------------------- the off-grid data probe
@pytest.mark.parametrize("U0", MEANS)
def test_fourier_alias_is_warned_whatever_the_mean(U0):
    """sin(65 x) == sin(x) on the 64-point grid: the solution is 0.5 off (exact amplitude 1/4226)."""
    sol, w = _fourier(U0)
    assert _data_warned(w), f"U0 = {U0:g}: no data warning"
    assert "INPUT DATA NOT RESOLVED" in sol.explain()


@pytest.mark.parametrize("U0", MEANS)
def test_chebyshev_alias_is_warned_whatever_the_mean(U0):
    """T64 == -1 on the 32 Gauss nodes; at U0 = 1 the callable is zero on the grid (former skip)."""
    sol, w = _cheb(U0)
    assert _data_warned(w), f"U0 = {U0:g}: no data warning"
    assert "INPUT DATA NOT RESOLVED" in sol.explain()


def test_callable_zero_on_the_grid_is_probed():
    """sin(64 x) is zero at every point of the 64-point grid: all grid data zero, never sampled."""
    sol, w = _fourier(0.0, k=64)
    assert _data_warned(w)
    assert "INPUT DATA NOT RESOLVED" in sol.explain()


@pytest.mark.parametrize("b0", (None, 1e-3, 1.0, 1e4))
def test_narrow_source_between_nodes_is_flagged_beside_a_second_datum(b0):
    """ r03: u'' = G + B on (0, 1), G a unit-mass Gaussian of width 2e-3 at z = 0.31 that
    falls between the 32 nodes (its grid values are tiny). G alone was warned; with any second
    callable B (even 1e-3) G was skipped as small beside B, and the solution was 0.21 off with
    "tail 0.0e+00". Every callable is now sampled on its own."""
    def G(z):
        return np.exp(-((z - 0.31) / 2e-3) ** 2) / (2e-3 * np.sqrt(np.pi))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="spike")
        m.scalar("u")
        if b0 is None:
            m.given(G=G)
            m.equations("dz(dz(u)) = G")
        else:
            m.given(G=G, B=lambda z: b0 + 0 * z)
            m.equations("dz(dz(u)) = G + B")
        m.at("walls", u=0)
        sol = m.solve(32)
    assert _data_warned(w), [str(x.message)[:200] for x in w]
    assert "INPUT DATA NOT RESOLVED" in sol.explain()


@pytest.mark.parametrize("U0", (0.0, 1e3, 1e8, 1e12))
def test_resolved_data_with_a_large_mean_is_not_flagged(U0):
    """No false alarm: U0 + sin(x) (Fourier) and U0 + exp(z) (Chebyshev) are resolved."""
    sol, w = _solve(lambda x: U0 + np.sin(x), cn.Box(x=cn.periodic(2 * np.pi)), "u - dx(dx(u)) = f", 64)
    assert not _data_warned(w), [str(x.message)[:200] for x in w]
    x = np.asarray(sol.coordinate("x")).ravel()
    u = np.asarray(sol.grid("u")).ravel().real
    assert np.abs(u - U0 - np.sin(x) / 2).max() <= 1e-12 * max(U0, 1.0)
    sol, w = _solve(lambda z: U0 + np.exp(z), cn.Box(z=cn.walls(-1, 1)), "u - dz(dz(u)) = f", 32,
                    walls=0.0)
    assert not _data_warned(w), [str(x.message)[:200] for x in w]


def test_misfit_is_invariant_under_adding_a_constant():
    """The probe's misfits of U0 + sin(65 x) and of U0 + T64 do not depend on U0 (up to the
    rounding of the mean)."""
    def probe(sol):
        return {(n, c): m for n, c, _, m in R.data_alias_probe(sol.plan)}
    for make in (_fourier, _cheb):
        ref = probe(make(0.0)[0])
        assert ref
        for U0 in (1.0, 1e3, 1e8):
            got = probe(make(U0)[0])
            assert got.keys() == ref.keys()
            for key, m in ref.items():
                assert abs(got[key] - m) <= 1e-6 * m, (make.__name__, U0, key, got[key], m)
    v = np.array([[0.0], [1.0], [-1.0]])
    p = np.array([[0.5], [0.2]])
    q = np.array([[0.4], [0.1]])
    base = R._misfit(v, p, q)
    assert R._misfit(v + 1e6, p + 1e6, q + 1e6) == pytest.approx(base, rel=1e-9)
    assert R._misfit(0 * v, 0 * p, 0 * q) == 0.0


# ---------------------------------------------------------------- the NCC coefficient tail
def test_coefficient_tail_mean_free_definition():
    a = np.array([1e8, 1.0, 0.1, 1e-3, 1e-4, 1e-5])
    assert coefficient_tail(a) == pytest.approx(1e-11)                  # the former measure
    assert coefficient_tail(a, mean_free=True) == pytest.approx(1e-3)
    b = a.copy()
    b[0] = 0.0
    assert coefficient_tail(b, mean_free=True) == coefficient_tail(a, mean_free=True)
    assert coefficient_tail(np.array([1.0, 1e-13, 0, 0]), mean_free=True) == 0.0   # constant
    assert coefficient_tail(np.array([2.0]), mean_free=True) == 0.0


def _doppler(U0, N, delta, **kw):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="doppler", kappa=1e-2, k=1.0)
    m.scalar("u")
    m.given(U=lambda z: U0 + np.tanh(z / delta))
    m.eigenvalue("s", growth="real")
    m.equations("s*u + 1j*k*U*u = kappa*(dz(dz(u)) - k**2*u)")
    m.at("walls", u=0)
    return m.eigenvalues(N=N, **kw)


@pytest.mark.parametrize("U0", (0.0, 1.0, 1e4, 1e8))
def test_unresolved_ncc_is_refused_whatever_its_mean(U0):
    """tanh(z / 0.05) at N = 32: refused at U0 = 0, and so with any mean (was accepted from 1e8)."""
    with pytest.raises(DiscretizationError, match="not resolved"):
        _doppler(U0, 32, 0.05)


@pytest.mark.parametrize("U0", (0.0, 1e4, 1e8))
def test_resolved_ncc_with_a_large_mean_is_accepted(U0):
    """tanh(z / 0.5) at N = 32 is resolved (tail ~1e-10): no refusal with a mean of 1e8, and the
    four least damped eigenvalues are the U0 = 0 ones shifted by -i k U0 (they come in pairs of
    equal real part: matched as a set)."""
    ref = np.asarray(_doppler(0.0, 48, 0.5).values)
    vals = np.asarray(_doppler(U0, 32, 0.5).values) + 1j * U0
    for s in vals[np.argsort(-vals.real)[:4]]:
        err = np.min(np.abs(ref - s))
        assert err <= 1e-6 * abs(s) + 1e-11 * U0, (U0, s, err)


def test_ncc_constant_and_linear_profiles_with_a_mean_stay_accepted():
    """U = 1e8 + z has coefficients of ~1e-8 from the rounding of its samples: rounding, not judged."""
    for U in (lambda z: 1e8 + z, lambda z: 1e8 + 0 * z):
        m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="c", kappa=1e-2, k=1.0)
        m.scalar("u")
        m.given(U=U)
        m.eigenvalue("s", growth="real")
        m.equations("s*u + 1j*k*U*u = kappa*(dz(dz(u)) - k**2*u)")
        m.at("walls", u=0)
        assert np.asarray(m.eigenvalues(N=24).values).size


# ---------------------------------------------------------------- the drift test
def test_drift_ratio_is_invariant_under_a_common_shift():
    """A drifting mode (0.3 at |sigma| = 36) is seen whatever common shift the spectrum carries;
    the resolved ones (relative drift 1e-7) are kept. Before: |sigma| ~ 1e8 diluted 0.3 to 3e-9."""
    rng = np.random.default_rng(0)
    hi = -np.arange(1, 41) ** 2 * 1.0 + 1j * rng.uniform(-1, 1, 40)
    lo = hi[:20] * (1 + 1e-7)
    lo[5] += 0.3                                                         # a drifting mode
    assert drift_centre(hi) == 0                                         # not shift-dominated
    d0 = drift_ratios(lo, hi)
    assert d0[5] > 1e-3 and np.all(np.delete(d0, 5) < 1e-5)
    seen = {}
    for c in (-1e4j, -1e8j, 1e6):
        d = drift_ratios(lo + c, hi + c)
        assert drift_centre(hi + c) != 0
        # measured from the centre of the spectrum (for the real shift its median, -420: modes
        # near it are judged more strictly, 2e-6): the drifting mode stays far above the others
        assert d[5] > 1e-4 and np.all(np.delete(d, 5) < 1e-5), (c, d)
        seen[c] = d
    assert np.allclose(seen[-1e4j], seen[-1e8j], rtol=1e-6, atol=5e-8)


def _couette(U0, N, **kw):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="couette", kappa=1e-2, k=1.0)
    m.scalar("u")
    m.given(U=lambda z: U0 + z)
    m.eigenvalue("s", growth="real")
    m.equations("s*u + 1j*k*U*u = kappa*(dz(dz(u)) - k**2*u)")
    m.at("walls", u=0)
    return m.eigenvalues(N=N, **kw)


def test_drift_filter_keeps_accurate_modes_with_a_mean():
    """Couette, kappa = 1e-2, N = 32 against 48 (a model computation: 12 modes kept at U0 = 0, 1e3,
    1e5; the former ratio kept 15, 17 and 31, up to 7 % off): every mode kept is accurate (reference N = 96,
    U0 = 0, shifted by -i U0), at U0 = 0, 1e3 and 1e8; U0 = 1e3 keeps about the modes of U0 = 0.
    Before: at U0 = 1e8 the drift relative to |sigma| ~ 1e8 kept unresolved modes."""
    ref = np.asarray(_couette(0.0, 96).values)
    kept = {}
    for U0 in (0.0, 1e3, 1e8):
        try:
            k = np.asarray(_couette(U0, 32, drift=48, drift_tol=1e-6).values) + 1j * U0
        except ResolutionError:
            # every mode removed (rounding of the shift above drift_tol): loud, nothing wrong kept
            assert U0 == 1e8
            k = np.array([])
        kept[U0] = k
        for s in k:
            err = np.min(np.abs(ref - s))
            assert err <= 1e-4 * max(abs(s), 1e-2), (U0, s, err)
    assert kept[0.0].size and abs(kept[1e3].size - kept[0.0].size) <= 2


def test_round_off_data_beside_real_data_is_named_not_silent():
    """The data tail of an equation whose data is the rounding of its own evaluation is not judged
    (its tail is noise: audit023) but explain() says so (r03: it was left out silently).
    Lot res53: a datum is judged on its own size, so the data of this test are real rounding; the
    1e-18 cos(40 z) it held before is a resolvable function and is judged (next test)."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="noise")
    m.scalar("u")
    m.scalar("v")
    m.given(n=lambda z: np.sin(7 * z) ** 2 + np.cos(7 * z) ** 2 - 1, f=lambda z: np.sin(np.pi * z))
    m.equations("dz(dz(u)) = n", "dz(dz(v)) = f")
    m.at("walls", u=0, v=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnderResolvedWarning)      # the off-grid probe of n
        text = m.solve(32).explain()
    assert "at the rounding of the data's own evaluation, or random: data of equation 0" in text


def test_a_tiny_resolved_datum_is_judged_and_silent():
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="tiny")
    m.scalar("u")
    m.scalar("v")
    m.given(n=lambda z: 1e-18 * np.cos(4 * z), f=lambda z: np.sin(np.pi * z))
    m.equations("dz(dz(u)) = n", "dz(dz(v)) = f")
    m.at("walls", u=0, v=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        assert "not judged" not in m.solve(32).explain()
