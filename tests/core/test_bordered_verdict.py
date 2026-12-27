"""Bordered banded solver: when the block left after removing the boundary rows is nearly singular although
the system is not, the whole system is eliminated with row pivoting. Oracle: NumPy's dense LU (and
its residual), never the solver itself."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from conatus.errors import CorrectnessWarning, NumericalError
from conatus.runtime import BorderedBanded, BorderedBandedBatch, ImexIntegrator

N, KL, KU = 60, 6, 5


def bordered(rng, r, dtype=float, col_border=False, weak=1e-14, n=N):
    """Banded matrix with r dense boundary rows. One bulk column of size ``weak`` outside the boundary rows:
    the interior block is singular to rounding, the boundary rows determine that unknown."""
    rnd = (lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)) if dtype is complex else \
        (lambda *s: rng.standard_normal(s))
    A = np.zeros((n, n), dtype=dtype)
    for i in range(r, n):
        lo, hi = max(0, i - KL), min(n, i + KU + 1)
        A[i, lo:hi] = rnd(hi - lo)
        A[i, i] += 6.0
    if col_border:
        A[r:, :r] = rnd(n - r, r)
    A[r:, r + 20] *= weak
    A[:r] = rnd(r, n)
    return A


def scaled_error(A, x, b):
    """Largest entry of the residual over |A||x| + |b|: 1e-16 for a stable solve."""
    return float(np.max(np.abs(A @ x - b) / (np.abs(A) @ np.abs(x) + np.abs(b))))


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("r,col_border", [(1, False), (2, False), (5, False), (2, True), (9, True)])
def test_singular_interior_is_solved(rng, dtype, r, col_border):
    A = bordered(rng, r, dtype, col_border)
    assert np.linalg.cond(A) < 1e6 and np.linalg.cond(A[r:, r:]) > 1e12
    s = BorderedBanded(sp.csr_matrix(A), list(range(r)), col_border=col_border)
    assert s.pivoted and "row pivoting over the whole system" in s.explain()
    b = rng.standard_normal((N, 3)).astype(dtype)
    if dtype is complex:
        b = b + 1j * rng.standard_normal((N, 3))
    for M, transpose in ((A, False), (A.T, True)):
        x, ref = s.solve(b, transpose=transpose), np.linalg.solve(M, b)
        assert np.max(np.abs(x - ref)) < 1e-9 * np.max(np.abs(ref))
        assert scaled_error(M, x, b) < 1e-12


@pytest.mark.parametrize("r,col_border", [(0, False), (3, False), (3, True)])
def test_ordinary_system_keeps_the_bordered_elimination(rng, r, col_border):
    A = bordered(rng, r, float, col_border, weak=1.0)
    s = BorderedBanded(sp.csr_matrix(A), list(range(r)), col_border=col_border)
    assert not s.pivoted and s.border_growth < 100 and s.error_bordered < 1e-12
    assert "Woodbury" in s.explain()


def test_the_better_elimination_is_kept(rng):
    """Never worse than the bordered elimination alone, for interior blocks from sound to singular."""
    for w in 10.0 ** np.arange(0.0, -16.0, -1.0):
        s = BorderedBanded(sp.csr_matrix(bordered(rng, 3, weak=w)), range(3))
        if s.pivoted:
            assert s.error_pivoted < s.error_bordered
        elif s.error_pivoted >= 0:                         # compared
            assert s.error_bordered <= 2 * s.error_pivoted
        assert (s.error_pivoted if s.pivoted else s.error_bordered) < 1e-11


def test_tiny_entries_do_not_spoil_the_verdict(rng):
    """A coefficient's expansion ends in entries near 1e-17: they do not enter the scaling."""
    A = bordered(rng, 3, weak=1.0)
    B = A + np.where(A == 0, 1e-17 * 10.0 ** rng.uniform(-3, 0, A.shape), 0.0)
    B[3:] *= 10.0 ** rng.uniform(-6, 6, (N - 3, 1))        # equations in their own units
    s = BorderedBanded(sp.csr_matrix(B), range(3))
    assert s.border_growth < 100 and s.check_error < 1e-10
    for w in (1e-6, 1e-14):
        A = bordered(rng, 3, weak=w) + 1e-17 * rng.standard_normal((N, N))
        b = rng.standard_normal(N)
        x, ref = BorderedBanded(sp.csr_matrix(A), range(3)).solve(b), np.linalg.solve(A, b)
        assert np.max(np.abs(x - ref)) < 1e-9 * np.max(np.abs(ref))


@pytest.mark.parametrize("n,r", [(3, 1), (3, 3), (5, 4), (12, 2), (25, 3), (40, 7)])
def test_shapes_of_the_window(rng, n, r):
    """Windows cut by the end of the matrix, as many boundary rows as rows, border rows anywhere."""
    A = np.zeros((n, n))
    for i in range(n):
        A[i, max(0, i - r - 1):i + 2] = rng.standard_normal(A[i, max(0, i - r - 1):i + 2].size)
    rows = sorted(rng.choice(n, r, replace=False).tolist())
    A[rows] = rng.standard_normal((r, n))
    if n > r:                                              # an exact zero interior column
        free = [i for i in range(n) if i not in rows]
        A[free, n - 1] = 0.0
    if abs(np.linalg.det(A)) < 1e-6:
        pytest.skip("random draw nearly singular")
    s = BorderedBanded(sp.csr_matrix(A), rows)
    b = rng.standard_normal(n)
    for M, t in ((A, False), (A.T, True)):
        assert np.allclose(s.solve(b, transpose=t), np.linalg.solve(M, b), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("weak", [1.0, 1e-7, 1e-14])
def test_verdict_does_not_depend_on_units(rng, weak):
    """Rows and columns in units from 1e-12 to 1e12, one per row and per column: same measure, same accuracy.
    The choice may move to the other elimination, for a reason: LAPACK's row exchanges compare entries in the
    units given, and the bordered elimination then loses its digits, all of them at worst."""
    A = bordered(rng, 3, weak=weak)
    s = BorderedBanded(sp.csr_matrix(A), range(3))
    for _ in range(4):
        d, c = 10.0 ** rng.uniform(-12, 12, (2, N))
        t = BorderedBanded(sp.csr_matrix(A * d[:, None] * c), range(3))
        if s.pivoted:
            assert t.pivoted
        elif t.pivoted:                                    # lost digits, not a rounding across the threshold
            assert t.error_bordered > 1e3 * s.error_bordered and t.error_pivoted < 1e-12
        else:
            assert t.border_growth == pytest.approx(s.border_growth, rel=1e-2)
        b = rng.standard_normal(N)
        ref = np.linalg.solve(A, b)
        assert np.max(np.abs(t.solve(d * b) * c - ref)) < 1e-9 * np.max(np.abs(ref))


def test_batch_mixes_both_eliminations(rng):
    mats = [bordered(rng, 3, weak=w) for w in (1.0, 1e-14, 1.0)]
    B = BorderedBandedBatch([sp.csr_matrix(A) for A in mats], range(3))
    assert [v.pivoted for v in B.verdicts] == [False, True, False] and B.n_pivoted == 1
    assert "1 of them by row pivoting" in B.explain()
    b = rng.standard_normal((3, N))
    for t in (False, True):
        x = B.solve(b, transpose=t)
        for A, xi, bi in zip(mats, x, b, strict=True):
            assert scaled_error(A.T if t else A, xi, bi) < 1e-12
    single = BorderedBanded(sp.csr_matrix(mats[0]), range(3)).solve(b[0])
    assert np.array_equal(B.solve(b)[0], single)


def test_ill_conditioned_system_is_told(rng):
    """Solved to rounding by either elimination, but its solution moves by more than 1e-10: explain() says so."""
    from conatus.runtime.banded import pivoted_text
    A, B = bordered(rng, 2, weak=1.0), bordered(rng, 2, weak=1.0)
    B[1] = B[0] + 1e-8 * B[1]                              # two boundary conditions nearly the same
    two = BorderedBandedBatch([sp.csr_matrix(A), sp.csr_matrix(B)], [0, 1], labels=["k=0", "k=3"])
    text = pivoted_text({(1.0, 1.0): [two]})
    assert "group [k=3]" in text and "ill conditioned" in text
    assert pivoted_text({(1.0, 1.0): [BorderedBandedBatch([sp.csr_matrix(A)], [0, 1])]}) == ""


def test_ill_conditioned_with_a_weak_column_is_solved_not_refused():
    """Large rows of rank 2 (condition about 1e11) and a weak bulk column. The two eliminations err alike, so the
    errors do not choose; the bordered one also leaves a residual far above rounding, the pivoted one does not."""
    decided = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        A = bordered(rng, 3, weak=1e-8)
        A[-6:, -8:] += 1e11 * rng.standard_normal((6, 2)) @ rng.standard_normal((2, 8))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CorrectnessWarning)     # ill conditioned: said elsewhere
            s = BorderedBanded(sp.csr_matrix(A), range(3))
            B = BorderedBandedBatch([sp.csr_matrix(A)], range(3))
        b = A @ rng.standard_normal(N)
        assert scaled_error(A, B.solve(b[None])[0], b) < 1e-12
        decided += s.pivoted and 1e-6 < s.error_bordered < 2 * s.error_pivoted
    assert decided >= 5


def test_one_cause_is_told_once(rng):
    """Batches of one solver share what was said: silent at the same error, told again when it is ten times larger;
    a warning turned into an error is raised each time."""
    from conatus.runtime.banded import Said

    def make(near, said):
        A = bordered(np.random.default_rng(3), 2, weak=1.0)
        A[1] = A[0] + near * A[1]                          # two boundary conditions nearly the same
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            BorderedBandedBatch([sp.csr_matrix(A)], [0, 1], said=said)
        return len(w)
    said = Said()
    assert [make(near, said) for near in (1e-12, 1e-12, 1.1e-12, 1e-15)] == [1, 0, 0, 1]
    assert make(1e-12, Said(1.0)) == 0 and make(1e-12, None) == make(1e-12, None) == 1
    strict = Said()
    for _ in range(2):
        A = bordered(np.random.default_rng(3), 2, weak=1.0)
        A[1] = A[0] + 1e-12 * A[1]
        with warnings.catch_warnings(), pytest.raises(CorrectnessWarning):
            warnings.simplefilter("error")
            BorderedBandedBatch([sp.csr_matrix(A)], [0, 1], said=strict)


def test_refused_when_no_elimination_is_accurate():
    """Wilkinson's matrix: partial pivoting doubles the last column at every step."""
    n = 120
    A = np.eye(n) - np.tril(np.ones((n, n)), -1)
    A[:, -1] = 1.0
    B = sp.block_diag([np.array([[1.0]]), A]).tolil()
    B[0, 1:4] = 0.5                                       # one boundary row
    assert np.linalg.cond(B.toarray()) < 1e3
    with pytest.raises(NumericalError, match="not solved to rounding"):
        BorderedBandedBatch([sp.eye(n + 1, format="csr"), sp.csr_matrix(B)], [0])


def test_singular_systems_are_still_refused(rng):
    A = bordered(rng, 2, weak=1.0)
    A[1] = A[0]                                            # singular, but rounding hides the exact zero
    with pytest.warns(CorrectnessWarning, match="ill conditioned.*nearly repeat"):
        BorderedBandedBatch([sp.csr_matrix(A)], [0, 1])
    A = bordered(rng, 2, weak=1.0)
    A[:, 30] = 0.0
    with pytest.raises(RuntimeError, match="singular"):
        BorderedBanded(sp.csr_matrix(A), [0, 1])


def test_imex_integrator_uses_it(rng):
    """One backward Euler step of the C++ integrator on a system with a singular interior."""
    A = bordered(rng, 2)
    M, L = 0.25 * A, 0.75 * A                              # M/dt + L = A for dt = 1
    s = ImexIntegrator(sp.csr_matrix(M), sp.csr_matrix(L), [0, 1], "SBDF1", 1.0)
    x0 = rng.standard_normal(N)
    x, _ = s.run(x0, 0.0, 1)
    ref = np.linalg.solve(A, M @ x0)
    assert np.max(np.abs(x - ref)) < 1e-9 * np.max(np.abs(ref))


def hidden_loss(rng, small=1.0):
    """Two unknowns side by side, one boundary row and one low column each. T has a weak interior column, lost by
    the bordered elimination alone (up to eps / weak = 1e-5; a weak column of 1e-7 costs three digits only); p is conditioned to 1e9 whatever the elimination.
    ``small``: T counted in units that make its values that small beside p. Returns A and the unknown of each column."""
    T, p = bordered(rng, 1, weak=1e-11), bordered(rng, 1, weak=1.0)
    p[31] = p[30] + 1e-9 * p[31]
    A = np.zeros((2 * N, 2 * N))
    of_T, of_p = np.r_[0, 2:N + 1], np.r_[1, N + 1:2 * N]
    A[np.ix_(of_T, of_T)], A[np.ix_(of_p, of_p)] = T / small, p
    return A, np.isin(np.arange(2 * N), of_p).astype(int)


@pytest.mark.parametrize("small", [1.0, 1e-8])
def test_an_ill_conditioned_unknown_does_not_hide_a_lost_one(rng, small):
    """p is known to 1e-8 whatever the elimination; T, exact in one and lost in the other, decides."""
    A, unknown = hidden_loss(rng, small)
    s = BorderedBanded(sp.csr_matrix(A), [0, 1], unknown=unknown)
    lost, kept = s.errors_bordered, s.errors_pivoted
    assert lost[0] > 1e3 * kept[0] and kept[0] < 1e-12 and min(lost[1], kept[1]) > 1e-10
    assert s.pivoted
    x0 = rng.standard_normal(2 * N) * np.where(unknown == 0, small, 1.0)
    x = s.solve(A @ x0)
    assert np.max(np.abs(x - x0)[unknown == 0]) < 1e-11 * small                 # each unknown in its own units
    assert "ill conditioned" in s.explain()                            # and p is said


def test_the_error_of_a_tau_does_not_count(rng):
    A, unknown = hidden_loss(rng)
    s = BorderedBanded(sp.csr_matrix(A), [0, 1], unknown=np.where(unknown == 1, -1, 0))
    assert s.pivoted and s.check_error < 1e-12
    with pytest.raises(ValueError, match="one unknown number per column"):
        BorderedBanded(sp.csr_matrix(A), [0, 1], unknown=[0, 1])


def test_refusal_names_the_group(rng):
    """Wilkinson's matrix again, in a batch with labels."""
    n = 120
    A = np.eye(n) - np.tril(np.ones((n, n)), -1)
    A[:, -1] = 1.0
    B = sp.block_diag([np.array([[1.0]]), A]).tolil()
    B[0, 1:4] = 0.5
    with pytest.raises(NumericalError, match=r"group \[kx=2\]"):
        BorderedBandedBatch([sp.eye(n + 1, format="csr"), sp.csr_matrix(B)], [0], labels=["kx=1", "kx=2"])


def test_grades_of_the_gpu_solves():
    """The GPU kernels keep the bordered elimination: judged on the CPU by its error in one solve."""
    from conatus.runtime.banded import DeviceAccuracy
    acc = DeviceAccuracy()
    acc.judge([(0.0, 1e-15), (0.0, 1e-13)], ["a", "b"])
    assert acc.explain() == ""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        acc.judge([(0.0, 1e-15), (3e-11, 3e-11)], ["a", "b"])
    assert "1 of 2" in acc.explain() and "3.0e-11" in acc.explain()
    with pytest.warns(CorrectnessWarning, match=r"group \[b\].*2\.0e-07.*backend='cpu'"):
        acc.judge([(3e-8, 3e-8), (2e-7, 2e-7)], ["a", "b"])
    for e in (2e-5, np.inf, np.nan):
        with pytest.raises(NumericalError, match=r"group \[a\]"):
            DeviceAccuracy().judge([(e, e), (1e-9, 1e-9)], ["a", "b"])


def test_gpu_says_that_a_system_is_ill_conditioned(rng):
    """The bordered elimination does no worse than the other: nothing is lost, the error is there all the same."""
    from conatus.runtime.banded import DeviceAccuracy
    B = bordered(rng, 2, weak=1.0)
    B[1] = B[0] + 1e-8 * B[1]                              # two boundary conditions nearly the same
    acc = DeviceAccuracy()
    errors = acc.factor_errors([sp.csr_matrix(B)], [0, 1], float)
    assert errors[0][0] == 0.0 and errors[0][1] > 1e-10
    acc.judge(errors, ["k=3"])
    assert "group [k=3]" in acc.explain() and "on the CPU too" in acc.explain()
    with pytest.warns(CorrectnessWarning, match=r"group \[k=4\].*ill conditioned"):
        DeviceAccuracy().judge([(0.0, 3e-6)], ["k=4"])


def test_gpu_error_is_judged_again_when_the_step_moves_by_two():
    from conatus.runtime.banded import DeviceAccuracy
    acc = DeviceAccuracy()
    assert acc.due(1.0, 1e-3) and acc.due(1.0, 1e-3)       # asked, not judged: an interrupted judgement counts for nothing
    acc.judge([(0.0, 0.0)], ["a"], 1.0, 1e-3)
    assert not acc.due(1.0, 1e-3) and not acc.due(1.0, 1.9e-3) and not acc.due(2.0, 1.1e-3)
    assert acc.due(1.0, 2.1e-3) and acc.due(1.0, 1e-5)
    with pytest.raises(NumericalError):
        acc.judge([(1.0, 1.0)], ["a"], 1.0, 1e-5)
    assert acc.due(1.0, 1e-5)                              # a refused step is refused again
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):                                 # a warning made an error does not count as said
            with pytest.raises(CorrectnessWarning):
                acc.judge([(1e-7, 1e-7)], ["a"], 1.0, 1e-5)
    assert acc.due(1.0, 1e-5)


def test_error_of_the_bordered_elimination(rng):
    """What the GPU would return, measured on the CPU: grows as the interior block becomes singular."""
    from conatus.runtime.banded import DeviceAccuracy
    mats = [sp.csr_matrix(bordered(rng, 3, weak=w)) for w in (1.0, 1e-6, 1e-14)]
    e = DeviceAccuracy().factor_errors(mats, range(3), float)
    assert e[0][0] == 0.0 and 0.0 < e[1][0] < 1e-6 and e[2][0] > 1e-6


@pytest.mark.parametrize("rows", [0, 2])
def test_elimination_without_row_exchange_is_judged_as_such(rng, rows):
    """pivot=False on the GPU: a first pivot of 1e-9, harmless with row exchanges, costs digits without. (A small
    diagonal entry further down does not: the rows above it have changed it before it is used.)"""
    from conatus.runtime.banded import DeviceAccuracy
    A = bordered(rng, rows, weak=1.0)
    A[rows, rows] = 1e-9
    M = [sp.csr_matrix(A)]
    acc = DeviceAccuracy()
    assert acc.factor_errors(M, range(rows), float)[0][1] < 1e-11
    lost = acc.factor_errors(M, range(rows), float, pivot=False)[0][0]
    assert 1e-10 < lost < 1.0
    # the same elimination, written out
    if rows == 0:
        x0 = np.ones(N)
        LU, y = A.copy(), A @ x0
        for j in range(N):
            for i in range(j + 1, N):
                f = LU[i, j] / LU[j, j]
                LU[i, j:] -= f * LU[j, j:]
                y[i] -= f * y[j]
        x = np.linalg.solve(np.triu(LU), y)
        assert 1e-3 < np.max(np.abs(x - x0)) / lost < 1e3


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [float, complex])
def test_gpu_elimination_loses_the_digits_the_cpu_announces(rng, dtype):
    """The error measured on the CPU is that of the device kernel, within a factor of 100."""
    import cupy as cp
    from conatus.runtime import cuda
    from conatus.runtime.banded import DeviceAccuracy
    A = bordered(rng, 3, dtype, weak=1e-9)
    announced = DeviceAccuracy().factor_errors([sp.csr_matrix(A)], range(3), dtype)[0][0]
    b = cp.asarray(rng.standard_normal((1, N)).astype(dtype))
    x = cp.empty_like(b)
    cuda.BandedBatch([sp.csr_matrix(A)], range(3)).solve_mapped(b, None, x, None)
    ref = np.linalg.solve(A, cp.asnumpy(b)[0])
    error = np.max(np.abs(cp.asnumpy(x)[0] - ref)) / np.max(np.abs(ref))
    assert error < 100 * announced
