"""The declared levels of the eigenvalue filters and estimates, pinned by behaviour.

* the drift filter keeps exactly the modes whose drift between resolutions is within tol;
* the drift floor of a mode is 1e-3 of the median modulus of its 8 nearest finer eigenvalues, and
  a mode kept only by that floor is marked;
* a large finite eigenvalue is not called infinite, and a pair beyond what QZ can tell from
  infinity (rank of M at n eps) is removed as infinite;
* energy tails compare the unknowns in their own units;
* a pair closer than 1e-6 (relative) has no single sensitivity; a defective eigenvalue is refused;
* shift-invert never returns an infinite eigenvalue as a mode;
* the eigenvalue unit of an equation is its slowest rate, only rows below 1e-8 of the median left out.

Oracles: synthetic spectra with known drifts, diagonal or rotated pencils with known eigenvalues
and the closed-form energy tail of r^n.
"""
import math
import warnings

import numpy as np
import pytest

from conatus.ir import tails as T
from conatus.solvers.evp import EVPResult, drift_filter, drift_floors, solve_dense

TOL = 1e-6
PHYS = -np.arange(1, 41, dtype=float) ** 2          # -1, -4, ..., -1600


def _filter(lo, hi, tol=TOL):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return drift_filter(EVPResult(np.asarray(lo, complex), None, np.zeros(len(lo)), "synthetic"),
                            EVPResult(np.asarray(hi, complex), None, np.zeros(len(hi)), "synthetic"), tol)


@pytest.mark.parametrize("rel, kept", [(3e-7, True), (3e-6, False), (9e-6, False)])
def test_drift_filter_keeps_exactly_the_modes_within_tol(rel, kept):
    """-9 moved by rel |sigma| at the coarse resolution: kept iff rel <= tol."""
    lo = PHYS[:20].copy()
    lo[2] = -9.0 * (1 + rel)
    out = _filter(lo, PHYS)
    got = np.any(np.isclose(out.values.real, lo[2], rtol=0, atol=1e-12))
    assert got == kept
    assert out.values.size == 19 + kept


def test_drift_floor_is_1e_3_of_the_local_scale():
    """A near-neutral mode 0.02 among -1, -4, ...: its 8 nearest finer eigenvalues have moduli
    0.02, 1, 4, ..., 49, median 12.5, so its floor is 1e-3 x 12.5 = 0.0125 (< |sigma|) and its
    drift is relative to |sigma|. Drifted by 1e-7 (relative 5e-6 > tol) it is removed; a floor 100x
    larger would keep it 'within the floor' with a relative error 5x the tolerance."""
    hi = np.concatenate([[0.02], PHYS])
    lo = np.concatenate([[0.02 + 1e-7], PHYS[:20]])
    floors = drift_floors(lo, hi)
    assert math.isclose(floors[0], 1e-3 * 12.5, rel_tol=1e-12)
    out = _filter(lo, hi)
    assert not np.any(np.abs(out.values - 0.02) < 1e-3)
    assert out.values.size == 20


def test_large_finite_eigenvalue_is_not_called_infinite():
    """L = -diag(1, 1), M = diag(1, 1e-11): L + s M = 0 at s = 1 and s = 1e11. 1e11 is far below
    the 1/(n eps) = 2e15 at which an eigenvalue cannot be told from infinity: both are returned."""
    L = -np.eye(2)
    M = np.diag([1.0, 1e-11])
    res = solve_dense(L, M)
    v = np.sort(res.values.real)
    assert res.n_infinite == 0
    np.testing.assert_allclose(v, [1.0, 1e11], rtol=1e-12)


def test_energy_tail_compares_unknowns_in_their_own_units():
    """u: 0.3^n on 20 coefficients (closed-form tail); v: rounding noise 1e-4 in raw units, which is
    1e-11 in its own unit (row factor 1e-7). In units, v carries 2e-21 of u's energy, below the
    significance level 1e-12: the tail is u's. In raw units v's noise, with a tail ~0.1, would count
    as significant and flag the mode."""
    n, r = 20, 0.3
    k = max(2, math.ceil(0.1 * n))
    exact = r ** (2 * (n - k)) * (1 - r ** (2 * k)) / (1 - r ** (2 * n))
    rng = np.random.default_rng(0)
    V = np.concatenate([r ** np.arange(n), 1e-4 * rng.standard_normal(n)])[:, None]
    scale = np.concatenate([np.ones(n), 1e-7 * np.ones(n)])
    layout = [("u", np.arange(n).reshape(1, n), [(0, n)]),
              ("v", np.arange(n, 2 * n).reshape(1, n), [(0, n)])]
    got = T.energy_tails(layout, V, scale)
    np.testing.assert_allclose(got, [exact], rtol=1e-12, atol=0.0)


def test_mode_kept_only_by_the_floor_is_marked():
    """0.002 (below its floor 0.0125) drifts by 5e-9: more than tol |sigma| = 2e-9, within
    tol x floor: kept and marked drift_floored (check_selected warns when it is the one reported);
    the other modes, which do not drift, are not marked."""
    hi = np.concatenate([[0.002], PHYS])
    lo = np.concatenate([[0.002 + 5e-9], PHYS[:20]])
    out = _filter(lo, hi)
    assert out.values.size == 21
    i = int(np.argmin(np.abs(out.values - 0.002)))
    assert bool(out.drift_floored[i])
    assert int(np.count_nonzero(out.drift_floored)) == 1


def _rotated(diag, seed=5):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((len(diag), len(diag))))
    return Q, Q @ np.asarray(diag) @ Q.T


def test_pair_closer_than_multiple_tol_has_no_single_sensitivity():
    """L = -Q diag(1, 1 + 1e-9, 3, 5) Q^T, M = I: the eigenvalues 1 and 1 + 1e-9 are closer than
    the documented 1e-6 (relative): sensitivity() refuses mode 1 as multiple instead of returning
    one derivative as for a simple mode."""
    from conatus.errors import SpectralError
    from conatus.solvers.evp import sensitivity
    Q, A = _rotated(np.diag([1.0, 1.0 + 1e-9, 3.0, 5.0]))
    L, M = -A, np.eye(4)
    res = solve_dense(L, M, left=True)
    i = int(np.argmin(np.abs(res.values - 1.0)))
    sep = np.sort(np.abs(res.values - res.values[i]))[1]
    assert 1e-12 < sep < 1e-6
    dL = -(Q @ np.diag([1.0, 2.0, 0.0, 0.0]) @ Q.T)
    with pytest.raises(SpectralError, match="multiple"):
        sensitivity(res, i, M, dL)


def test_defective_double_eigenvalue_is_refused_as_defective():
    """L = -Q J Q^T, J a 2x2 Jordan block at 1 beside 3 and 5: sigma = 1 is defective and has no
    slopes (a regression test of the wording: QZ resolves this block either to rounding or to
    sqrt(eps), so the level of the defectiveness test itself is not reached robustly here)."""
    from conatus.errors import SpectralError
    from conatus.solvers.evp import sensitivity
    J = np.array([[1.0, 1.0, 0, 0], [0, 1.0, 0, 0], [0, 0, 3.0, 0], [0, 0, 0, 5.0]])
    Q, A = _rotated(J)
    L, M = -A, np.eye(4)
    res = solve_dense(L, M, left=True)
    i = int(np.argmin(np.abs(res.values - 1.0)))
    dL = -(Q @ np.diag([1.0, 2.0, 0.0, 0.0]) @ Q.T)
    with pytest.raises(SpectralError, match="defective"):
        sensitivity(res, i, M, dL)


def test_shift_invert_does_not_return_infinite_eigenvalues():
    """10 x 10 pencil, M with four zero rows: 6 finite eigenvalues 1..6 (L + s M triangular:
    s = a_ii) and 4 infinite. Asking 7 modes near 0 (ARPACK: k <= n - 2) returns the 6 finite ones
    and counts the infinite, never 1/nu ~ 1e16 as a mode."""
    import scipy.sparse as sp

    from conatus.solvers.evp import solve_sparse
    rng = np.random.default_rng(7)
    A = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 1.0, 1.0, 1.0]) + np.triu(0.1 * rng.standard_normal((10, 10)), 1)
    L = -A
    M = np.diag([1.0] * 6 + [0.0] * 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = solve_sparse(sp.csr_matrix(L), sp.csr_matrix(M), 0.0, n_modes=7)
    v = np.sort(res.values.real)
    assert np.all(np.isfinite(res.values)) and np.abs(res.values).max() < 10, res.values
    np.testing.assert_allclose(v, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], rtol=1e-10)
    assert res.n_infinite >= 1


def test_eigen_scale_is_the_slowest_rate_of_a_group():
    """Three rows of one equation with rates 1, 1e3, 1e6 (the spread of a Chebyshev operator's
    rows): the unit is the slowest, 1. Only a row below 1e-8 of the group median (a near-zero
    truncation row) is left out; the slow physical row is kept."""
    from conatus.solvers.evp import eigen_scale
    L, M = -np.diag([1.0, 1e3, 1e6]), np.eye(3)
    assert eigen_scale(L, M, row_groups=np.zeros(3, int)) == 1.0
    L2 = -np.diag([1e-4, 1e3, 1e6, 1e3])           # 1e-4 >= 1e-8 x median (1e3): kept
    assert eigen_scale(L2, np.eye(4), row_groups=np.zeros(4, int)) == 1e-4
    L3 = -np.diag([1e-12, 1e3, 1e6, 1e3])          # 1e-12 < 1e-8 x 1e3: a truncation row, left out
    assert eigen_scale(L3, np.eye(4), row_groups=np.zeros(4, int)) == 1e3


def test_pair_beyond_the_resolvable_range_is_removed_as_infinite():
    """M = diag(1, ..., 1, 1e-15) (n = 10), L = -I: the last pair, sigma = 1e15, is beyond the
    1/(n eps) = 4.5e14 at which QZ can tell a finite eigenvalue from an infinite one; M has
    numerical rank 9 (1e-15 <= n eps), so the pair is removed as infinite and the 9 others are
    returned."""
    L = -np.eye(10)
    M = np.diag([1.0] * 9 + [1e-15])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = solve_dense(L, M)
    assert res.values.size == 9 and res.n_infinite == 1
    np.testing.assert_allclose(res.values.real, 1.0, rtol=1e-12)
