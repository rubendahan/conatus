"""Finite/infinite split of a pencil: what is removed, what is kept and marked undecided.

* a weak multiplier (a constraint that contains its own unknown times 1e-6) is no Jordan block at
  infinity: the genuine fast eigenvalue it gives is kept;
* the Jordan count needs exact zero rows and columns that span the null space of M;
* removal by count needs a gap after the last pair removed;
* every kept pair the split cannot decide is marked in ``values_ambiguous``, on the right mode, also
  after a selection.

Oracles: diagonal pencils, NumPy's eigenvalues of the Schur complement, the projected matrix of a
Stokes-like pencil.
"""
import numpy as np
import scipy.linalg as sl

try:                                                    # the dense pencil code, wherever it lives
    from conatus._kernels.pencil import _finite_eigenvalues, balance_pencil, solve_dense
except ImportError:
    from conatus.solvers.evp import _finite_eigenvalues, balance_pencil, solve_dense


def _stokes_like(seed=0, nu=6, npr=2):
    """[[A, G], [G^T, 0]] with M = diag(I, 0) and its nu - npr finite eigenvalues."""
    rng = np.random.default_rng(seed)
    A, G = rng.standard_normal((nu, nu)) + 3 * np.eye(nu), rng.standard_normal((nu, npr))
    L = np.block([[A, G], [G.T, np.zeros((npr, npr))]])
    M = np.diag([1.0] * nu + [0.0] * npr)
    Q = sl.null_space(G.T)
    P = np.eye(nu) - G @ np.linalg.solve(G.T @ G, G.T)
    return L, M, np.linalg.eigvals(-Q.T @ P @ A @ Q)


def test_weak_multiplier_keeps_its_fast_eigenvalue():
    """Rows c.u + 1e-6 p = 0: eliminating p gives the eigenvalues of -(A - 1e6 b c^T), one of them
    near 7.5e6. All are finite and returned."""
    rng = np.random.default_rng(3)
    nu, weak = 5, 1e-6
    A = rng.standard_normal((nu, nu)) + 3 * np.eye(nu)
    b, c = np.ones((nu, 1)), np.linspace(1.0, 2.0, nu)[None, :]
    L = np.block([[A, b], [c, np.array([[weak]])]])
    M = np.diag([1.0] * nu + [0.0])
    want = np.linalg.eigvals(-(A - b @ c / weak))
    res = solve_dense(L, M)
    assert res.values.size == nu, res.values
    fast = np.abs(want).max()
    assert fast > 7e6 and abs(np.abs(res.values).max() / fast - 1) < 1e-6


def test_no_jordan_count_beside_a_mass_row_at_rounding():
    """A chain x_3, p (M zero on p only) beside a row whose mass 1e-17 is rounding: the exact zero
    rows do not span the null space of M, no Jordan block is counted, and the genuine fast root
    -1e2 is not removed to make up a count."""
    L = np.zeros((5, 5))
    L[0, 0], L[1, 1], L[2, 2] = 1.0, 100.0, 1.0
    L[3, 3], L[3, 4], L[4, 3] = 1.0, 1.0, 1.0
    M = np.diag([1.0, 1.0, 1e-17, 1.0, 0.0])
    res = solve_dense(L, M)
    for s in (-1.0, -100.0):
        assert np.min(np.abs(res.values - s)) < 1e-9 * abs(s), res.values


def _split(first, second, genuine):
    """The split of a Stokes-like pencil whose two undeflated partners sit at |beta|/|alpha| =
    first, second and whose first genuine pair is at ``genuine``."""
    L, M, want = _stokes_like()
    Le, Me, mu, _dc, _r = balance_pencil(L, M, free=1.0)
    scale = np.abs(Le).sum(axis=0).max() / np.abs(Me).sum(axis=0).max()
    a = np.concatenate([want / mu, [1.0, 1.0, 1.0, -1.0]])
    b = np.concatenate([np.ones(want.size), [0.0, 0.0, first / scale, second / scale]])
    b[0] = genuine * abs(a[0]) / scale
    info = {}
    finite, _note, _amb, _kept = _finite_eigenvalues(a, b, Le, Me, M, unit=mu, info=info)
    return want.size, finite, info["ambiguous_kept"]


def test_partners_thirty_times_below_a_genuine_pair_are_removed():
    """Control with written numbers (not a multiple of JORDAN_GAP): partners at 1e-9, a genuine pair
    at 3e-8. The partners go, the genuine pair stays."""
    n, finite, amb = _split(1e-9, 1e-9, 3e-8)
    assert finite.sum() == n and finite[0]
    assert not finite[-1] and not finite[-2]


def test_gap_is_taken_after_the_last_pair_removed():
    """Partners at 1e-9 and 9e-9, a genuine pair at 3e-8: 30 times the first partner but only 3.3
    times the second. No gap: nothing is removed by count and all three are marked."""
    n, finite, amb = _split(1e-9, 9e-9, 3e-8)
    assert finite.sum() == n + 2 and finite[0]
    assert amb[0] and amb[-1] and amb[-2]


def test_kept_pair_under_the_threshold_is_marked_on_its_mode():
    """L = -I, M = diag(0, 1, 1e-13): one infinite eigenvalue, s = 1, and s = 1e13, which the
    split keeps but cannot tell from infinity. The mark sits on 1e13, also after a selection."""
    res = solve_dense(-np.eye(3), np.diag([0.0, 1.0, 1e-13]))
    assert np.allclose(np.sort(res.values.real), [1.0, 1e13], rtol=1e-9)
    fast = np.abs(res.values) > 1e6
    assert res.values_ambiguous is not None
    assert np.array_equal(np.asarray(res.values_ambiguous), fast)
    i = np.flatnonzero(fast)
    one, other = res.select(i, "fast"), res.select(np.flatnonzero(~fast), "slow")
    assert np.array_equal(np.asarray(one.values_ambiguous), [True])
    assert np.array_equal(np.asarray(other.values_ambiguous), [False])


def test_pair_the_rank_calls_infinite_but_kept_is_marked():
    """M = diag(1, 1, 0), and QZ pairs whose last |beta|/|alpha| is 1e-9 instead of 0: kept, since
    above the threshold, and marked, since M has one null direction for it."""
    L, M = -np.eye(3), np.diag([1.0, 1.0, 0.0])
    info = {}
    finite, _note, _amb, _kept = _finite_eigenvalues(np.ones(3), np.array([1.0, 1.0, 1e-9]), L, M, M, info=info)
    assert finite.all()
    assert np.array_equal(info["ambiguous_kept"], [False, False, True])
