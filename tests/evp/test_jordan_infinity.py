"""Infinite eigenvalues in Jordan blocks of size 2 (index-2 constraints: div u = 0 with the pressure,
a boundary condition with its tau) are removed even when QZ does not deflate the second one.

Before: the split counted n - rank(M) infinite eigenvalues (the number of blocks); the second
eigenvalue of each block, moved by rounding to |beta| / |alpha| ~ sqrt(eps), was kept as finite
whenever QZ left it there. The expert pipe EVP at N = 40..80 then reported a "least stable"
eigenvalue 1e8..1e13 with a positive real part (the published centre mode is -0.0709 - 0.8467i).

Oracles: the projected matrix of a Stokes-like pencil (eigenvalues of -Q^T P A Q on the null space
Q of the constraint, P the projector along the multiplier columns), the Schur complement of an
index-1 pencil, and Meseguer & Trefethen (2003), J. Comput. Phys. 186, 178, Table 1.
"""
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

from conatus import problems as P
from conatus.discretize import discretize
from conatus.solvers import eigenvalues
from conatus.solvers.evp import _finite_eigenvalues, balance_pencil, solve_dense

MT_CENTRE = -0.0708640053 - 0.8467498288j      # s of exp(s t): conjugate of the tabulated value


def _stokes_like(nu=6, npr=2, seed=0):
    """L = [[A, G], [G^T, 0]], M = diag(I, 0): npr Jordan blocks of size 2 at infinity, nu - npr
    finite eigenvalues, those of -Q^T P A Q."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((nu, nu)) + 3 * np.eye(nu)
    G = rng.standard_normal((nu, npr))
    n = nu + npr
    L = np.zeros((n, n))
    L[:nu, :nu], L[:nu, nu:], L[nu:, :nu] = A, G, G.T
    M = np.zeros((n, n))
    M[:nu, :nu] = np.eye(nu)
    Q = sl.null_space(G.T)
    Pm = np.eye(nu) - G @ np.linalg.solve(G.T @ G, G.T)
    oracle = np.linalg.eigvals(-Q.T @ Pm @ A @ Q)
    return L, M, oracle


def test_second_eigenvalue_of_a_jordan_block_at_infinity_is_removed():
    """QZ pairs as QZ gives them when it does not deflate: per block one beta = 0 and one
    |beta| / |alpha| = 1e-8 (sqrt(eps) scale). Every such pair is infinite."""
    L, M, oracle = _stokes_like()
    Le, Me, mu, _dc, _r = balance_pencil(L, M, free=1.0)
    a = np.concatenate([oracle / mu, [1.0, 1.0, 1.0, -1.0]])
    b = np.concatenate([np.ones(oracle.size), [0.0, 0.0, 1e-8, 1e-8]])
    finite, note, removed, _kept = _finite_eigenvalues(a, b, Le, Me, M, unit=mu)
    assert finite.sum() == oracle.size
    assert np.allclose(np.sort_complex(a[finite] * mu), np.sort_complex(oracle))
    assert "Jordan block" in note
    # the removed pair is named with its modulus, never silently
    assert np.isfinite(removed).sum() == 2


def test_stokes_like_pencil_solved_matches_projected_oracle():
    """Control: the full dense solve gives the nu - npr projected eigenvalues, nothing else."""
    for seed in range(4):
        L, M, oracle = _stokes_like(seed=seed)
        res = solve_dense(L, M)
        assert res.values.size == oracle.size
        d = [np.min(np.abs(res.values - z)) for z in oracle]
        assert max(d) < 1e-10 * max(1.0, np.abs(oracle).max())


def test_index1_pencil_keeps_every_finite_eigenvalue():
    """Control: an algebraic row that contains its own unknown (index 1) has no Jordan block:
    the finite eigenvalues are those of the Schur complement, all kept, even a pair QZ put at
    |beta| / |alpha| = 1e-8 (it is then a genuine eigenvalue of that size, kept and named)."""
    rng = np.random.default_rng(3)
    nu, na = 6, 2
    A, B = rng.standard_normal((nu, nu)), rng.standard_normal((nu, na))
    C, Dm = rng.standard_normal((na, nu)), rng.standard_normal((na, na)) + 3 * np.eye(na)
    L = np.block([[A, B], [C, Dm]])
    M = np.zeros((nu + na, nu + na))
    M[:nu, :nu] = np.eye(nu)
    oracle = np.linalg.eigvals(-(A - B @ np.linalg.solve(Dm, C)))
    res = solve_dense(L, M)
    assert res.values.size == nu
    assert max(np.min(np.abs(res.values - z)) for z in oracle) < 1e-10
    Le, Me, mu, _dc, _r = balance_pencil(L, M, free=1.0)
    a = np.concatenate([oracle / mu, [1.0, 1.0]])
    b = np.concatenate([np.ones(nu), [0.0, 0.0]])
    b[0] = 1e-8 * abs(a[0])                     # a genuine eigenvalue far out: kept
    finite, _note, _removed, _kept = _finite_eigenvalues(a, b, Le, Me, M, unit=mu)
    assert finite.sum() == nu


def test_no_jordan_count_without_exact_zero_rows():
    """Control: a null direction of M that is numerically zero only (no exact zero row and
    column) is not counted: M = I with a rank deficiency read on the equilibrated rows."""
    from conatus.solvers.evp import _jordan_pairs
    L = -np.diag([1.0, 2.0, 1e8])
    M = np.eye(3)
    assert _jordan_pairs(L, M, M, rank=2, rank_tol=3 * np.finfo(float).eps) == 0


@pytest.mark.parametrize("K", [1.0, 1e4, 1e8])
@pytest.mark.parametrize("c", [1.0, 1e-3, 1e-12])
def test_ode_pencil_with_stiff_spectator_keeps_every_root(K, c):
    """Control (the zero-Hopf curve of F928): J = c (Hopf pair -/+ i, a zero root, spectator -K),
    M = I. Every root is in ``values`` or, beyond 1/(n eps) of the slowest rate, among the
    ambiguous removed ones; none is lost to a Jordan count."""
    from conatus.bifurcation.equilibria import pencil_spectrum
    J = c * np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1e-3, 0.0],
                      [0.0, 0.0, 0.0, -K]])
    sp_ = pencil_spectrum(J, np.eye(4))
    want = c * np.array([1j, -1j, -1e-3, -K])
    # M = I has no Jordan block at infinity: the split note never names one, and every removed
    # root is reported as ambiguous (a root beyond 1/(n eps) of the slowest rate)
    assert "Jordan" not in sp_.note
    assert sp_.ambiguous_removed.size == sp_.infinite
    for v in sp_.values:
        assert np.min(np.abs(want - v)) <= 1e-8 * c * K


@pytest.mark.parametrize("N", [24, 32, 40, 48, 56, 64, 80])
def test_expert_pipe_headline_is_the_centre_mode_at_every_N(N):
    """Expert pipe_evp (tutorial t08 route), Re = 1000, (m, k) = (1, 1): the least stable mode is
    the Meseguer-Trefethen centre mode at every N; no eigenvalue of modulus 1e8..1e13 is returned
    as finite (N = 40: 1.29e13 + 5.3e11i, N = 48: 4.26e11 + 2.5e11i before)."""
    r = P.pipe_evp(N=N, Re=1000.0, m=1, k=1.0)
    plan = discretize(r.problem, ncc=r.ncc)
    res = eigenvalues(plan, plan.group(1, 1.0))
    head = res.values[int(res.order()[0])]
    assert abs(head - MT_CENTRE) < 1e-9
    assert np.abs(res.values).max() < 1e6


def test_no_gap_removes_nothing_and_names_the_cluster_ambiguous():
    """Review p53_adv B2: a genuine eigenvalue as far out (|beta| / |alpha| = 2e-8) as the
    undeflated Jordan partners (1e-8). The count cannot tell them apart: nothing is removed by it,
    the three pairs are kept and marked ambiguous, and the note says so (never "removed")."""
    L, M, oracle = _stokes_like()
    Le, Me, mu, _dc, _r = balance_pencil(L, M, free=1.0)
    a = np.concatenate([oracle / mu, [1.0, 1.0, 1.0, -1.0]])
    b = np.concatenate([np.ones(oracle.size), [0.0, 0.0, 1e-8, 1e-8]])
    b[0] = 2e-8 * abs(a[0])
    info = {}
    finite, note, _removed, kept = _finite_eigenvalues(a, b, Le, Me, M, unit=mu, info=info)
    assert finite.sum() == oracle.size + 2 and finite[0]
    assert "ambiguous" in note and "removed as infinite" not in note
    amb = info["ambiguous_kept"]
    assert amb[0] and amb[-1] and amb[-2] and amb.sum() == 3
    assert kept.size == 3


def test_gap_of_jordan_gap_removes_the_partners_only():
    """Control: the genuine pair JORDAN_GAP x 2 further out than the partners: the partners are
    removed by count, the genuine pair is kept and not marked ambiguous."""
    from conatus.solvers.evp import JORDAN_GAP
    L, M, oracle = _stokes_like()
    Le, Me, mu, _dc, _r = balance_pencil(L, M, free=1.0)
    a = np.concatenate([oracle / mu, [1.0, 1.0, 1.0, -1.0]])
    b = np.concatenate([np.ones(oracle.size), [0.0, 0.0, 1e-8, 1e-8]])
    b[0] = 2 * JORDAN_GAP * 1e-8 * abs(a[0])
    info = {}
    finite, note, _removed, _kept = _finite_eigenvalues(a, b, Le, Me, M, unit=mu, info=info)
    assert finite.sum() == oracle.size and finite[0]
    assert "removed as infinite" in note
    assert not info["ambiguous_kept"][finite].any()


@pytest.mark.parametrize("N", [96, 128])
def test_stokes_regime_pipe_never_reports_a_spurious_headline_as_settled(N):
    """Review p53_adv B2: expert pipe at Re = 1e-4, where genuine diffusion modes of modulus
    1e12 sit at the |beta| / |alpha| of the undeflated partners. The least stable mode (staircase
    deflation oracle of the review: -1.4078e5 - 0.486i, as at N = 64) is among the values (no
    genuine mode is removed by the count), and the mode reported first is either it or is marked
    ambiguous and warned as undetermined."""
    from conatus.errors import CorrectnessWarning
    true = -1.4078e5
    r = P.pipe_evp(N=N, Re=1e-4, m=1, k=1.0)
    plan = discretize(r.problem, ncc=r.ncc)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = eigenvalues(plan, plan.group(1, 1.0))
    assert np.min(np.abs(res.values.real - true)) < 1e-4 * abs(true)
    i = int(res.order()[0])
    head = res.values[i]
    if abs(head.real - true) < 1e-4 * abs(true):
        return
    assert res.values_ambiguous is not None and res.values_ambiguous[i]
    assert "undetermined" in res.accuracy_note
    assert any(issubclass(x.category, CorrectnessWarning) and "undetermined" in str(x.message) for x in w)
