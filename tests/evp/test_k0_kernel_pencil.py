"""The shared pencil kernel (``conatus._kernels.pencil``): one balance, one QZ, one finite/infinite
split and one backward residual for every dense eigenvalue solve (kernels refactor, first step).

The step moved code without changing it; the golden dump and the existing tests check that no
number moved. These tests pin what the move promises on its own: the former names of
``solvers.evp`` are the kernel's objects (one implementation, not a copy), the callers that ran
their own QZ now get the same pairs from the kernel, and the split agrees across entry points on
the pencils of the audit (closed-form oracles: the eigenvalues of a diagonal pencil)."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp

from conatus._kernels import pencil as kp
from conatus.bifurcation.equilibria import pencil_spectrum
from conatus.solvers import evp


def test_former_evp_names_are_the_kernel_objects():
    # one implementation: the names solvers.evp kept for one release are the kernel's objects
    pairs = {"_norm1": kp.norm1, "_residuals": kp.backward_residual, "_row_residuals": kp.row_residual,
             "_finite_eigenvalues": kp.finite_split, "_refine_pairs": kp.refine_pairs,
             "_qz": kp.qz_pairs, "_qz_parts": kp.qz_parts, "_decoupled_parts": kp.decoupled_parts,
             "_jordan_pairs": kp._jordan_pairs,
             "balance_pencil": kp.balance_pencil, "balance_factors": kp.balance_factors,
             "eigen_scale": kp.eigen_scale, "unit_column_factors": kp.unit_column_factors,
             "pencil_groups": kp.pencil_groups, "refuse_singular_pencil": kp.refuse_singular_pencil,
             "numerically_singular_pencil": kp.numerically_singular_pencil,
             "pencil_sigma_ratio": kp.pencil_sigma_ratio}
    for name, obj in pairs.items():
        assert getattr(evp, name) is obj, name
    for name in ("INF_TOL", "BALANCE_FREE", "COLUMN_FREE", "UNIT_FLOOR", "SPLIT_SPAN",
                 "PENCIL_SHIFTS", "REFINE_RESIDUAL", "REFINE_MAX", "REFINE_STEPS", "REFINE_BASIN",
                 "UNIT_FLOOR_MIN_ROWS", "JORDAN_GAP"):
        assert getattr(evp, name) == getattr(kp, name), name
    from conatus.contour import operators
    assert operators.norm1 is kp.norm1 and not hasattr(operators, "_norm1")


def test_norm1_dense_sparse_scalar():
    A = np.array([[1.0, -2.0], [3.0, 4.0]])
    assert kp.norm1(A) == 6.0                       # largest column sum of moduli
    assert kp.norm1(sp.csr_matrix(A)) == 6.0
    assert kp.norm1(sp.csr_matrix((3, 3))) == 0.0
    assert kp.norm1(np.array([1.0, -5.0])) == 5.0    # a vector is one row
    assert kp.norm1(2.5) == 2.5


def test_unit_size():
    J, M = np.array([[2.0, -8.0], [0.0, 1.0]]), np.zeros((2, 2))
    J1, M1, nJ, nM = kp.unit_size(J, M)
    assert (nJ, nM) == (8.0, 1.0) and np.abs(J1).max() == 1.0 and not M1.any()


@pytest.mark.parametrize("left", [False, True])
def test_qz_is_the_balanced_qz_of_solve_dense(left):
    rng = np.random.default_rng(3)
    n = 7
    L = rng.standard_normal((n, n)) * np.logspace(-6, 6, n)[:, None]
    M = np.diag(np.r_[np.ones(n - 2), 0.0, 0.0]) + 1e-3 * np.triu(rng.standard_normal((n, n)), 1)
    M[n - 2:] = 0.0
    q = kp.qz(L, M, left=left)
    # the same computation written out: balance_pencil then scipy.linalg.eig on (-Le, Me)
    Le, Me, mu, dc, r = kp.balance_pencil(L, M)
    out = sla.eig(-Le, Me, left=left, right=True, homogeneous_eigvals=True)
    assert np.array_equal(q.alpha, out[0][0]) and np.array_equal(q.beta, out[0][1])
    assert np.array_equal(q.right, out[-1] / dc[:, None])
    if left:
        assert np.array_equal(q.left, out[1] / r)
    else:
        assert q.left is None
    assert q.mu == mu
    pairs = kp.qz_pairs(L, M, left, "", None)
    assert np.array_equal(pairs[0], q.alpha * q.mu) and np.array_equal(pairs[1], q.beta)
    qv = kp.qz(L, M, vectors=False, free=1.0)
    Lf, Mf, *_ = kp.balance_pencil(L, M, free=1.0)
    ab = sla.eigvals(-Lf, Mf, homogeneous_eigvals=True)
    assert np.array_equal(qv.alpha, ab[0]) and qv.right is None and qv.left is None


@pytest.mark.parametrize("L, M, finite, ambiguous", [
    # audit pair (F603, F733): 1e17 beyond 1/(n eps) of the slowest rate, written two ways
    (-np.eye(2), np.diag([1.0, 1e-17]), [1.0], [1e17]),
    (-np.diag([1.0, 1e17]), np.eye(2), [1.0], [1e17]),
    # M nonsingular after balancing: 1e12 is finite (cleanliness audit, job C pencils)
    (-np.diag([1.0, -1.0]), np.diag([1e-12, 1.0]), [1e12, -1.0], []),
    # an exactly zero row of M: one infinite eigenvalue, nothing ambiguous
    (-np.diag([2.0, 1.0]), np.diag([1.0, 0.0]), [2.0], []),
])
def test_one_split_for_solve_dense_and_pencil_spectrum(L, M, finite, ambiguous):
    """s of L + s M = 0 for diagonal pencils is -L_ii / M_ii (closed form); solve_dense and
    pencil_spectrum (J = -L, J v = λ M v) report the same finite set and the same ambiguous
    moduli."""
    r = evp.solve_dense(L, M)
    s = pencil_spectrum(-L, M)
    for vals in (r.values, s.values):
        assert np.allclose(np.sort_complex(vals), np.sort_complex(np.asarray(finite, complex)),
                           rtol=1e-12, atol=0.0)
    assert np.allclose(np.sort(r.infinite_ambiguous), ambiguous, rtol=1e-6, atol=0.0)
    assert np.allclose(np.sort(s.ambiguous_removed), ambiguous, rtol=1e-6, atol=0.0)


def test_backward_residual_of_an_exact_pair_and_the_zero_scale_fallback():
    L, M = -np.diag([1.0, 3.0]), np.eye(2)
    V = np.eye(2)
    w = np.array([1.0, 3.0])
    assert np.all(kp.backward_residual(L, M, w, V) == 0.0)
    # w = 0 in a group with L = 0 (the k = 0 mode): the scale is ||M||, not 0/0
    res = kp.backward_residual(np.zeros((2, 2)), M, np.zeros(2), V)
    assert np.all(np.isfinite(res)) and np.all(res == 0.0)
    assert np.all(kp.row_residual(L, M, w, V) == 0.0)
