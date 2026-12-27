"""0.5.3 (D7; D0.5 findings D05H-3, D05H-6): the LBVP solve and its residual do not depend
on the scale of an equation or the unit of an unknown (conatus.discretize.equation_scale).

Oracle: NumPy's dense solve of the unscaled system. The system has three "equations" (row
blocks): an O(1) block, a block written times 1e-12 and a homogeneous block (b = 0) coupling a
block of unknowns in unit 1e12, the shape of a compound interface row under a unit change.
"""
import numpy as np
import scipy.sparse as sp

from conatus.discretize.equation_scale import (block_scale, equation_of_rows, equation_residual,
                                               equilibrate, solve_scaled)

EPS = np.finfo(float).eps


class _G:
    """Labels of a GroupMatrices: equation of each row, unknown of each column."""

    def __init__(self, eq, var):
        self.rows = [(int(e), (), "") for e in eq]
        self.cols = [(f"v{int(v)}", (), "") for v in var]


def _system(seed=3, n=30):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) + n * np.eye(n)
    x = rng.standard_normal(n)
    eq = np.repeat([0, 1, 2], n // 3)
    return A, x, A @ x, eq


def test_block_scale_is_powers_of_two_and_follows_the_scales():
    A, _, _, eq = _system()
    s0 = block_scale(sp.csr_matrix(A), eq, eq)
    B = A.copy()
    B[eq == 1] *= 1e-12
    B[:, eq == 2] *= 1e12
    r, c = block_scale(sp.csr_matrix(B), eq, eq)
    assert np.all(np.frexp(r)[0] == 0.5) and np.all(np.frexp(c)[0] == 0.5)
    for k in range(3):                                          # one factor per block
        assert np.all(r[eq == k] == r[eq == k][0]) and np.all(c[eq == k] == c[eq == k][0])
    S0 = s0[0][:, None] * A * s0[1][None, :]
    S = r[:, None] * B * c[None, :]
    ratio = np.abs(S[S0 != 0] / S0[S0 != 0])
    assert ratio.min() >= 0.25 and ratio.max() <= 4.0           # same matrix up to the rounding


def test_solve_invariant_to_equation_scale_and_unit():
    A, x, b, eq = _system()
    ref = np.linalg.solve(A, b)
    for row_f, col_f in [(1.0, 1.0), (1e-12, 1.0), (1e12, 1.0), (1.0, 1e12), (1e-12, 1e-12)]:
        As, bs = A.copy(), b.copy()
        As[eq == 1] *= row_f
        bs[eq == 1] *= row_f
        As[:, eq == 2] /= col_f                                 # x_2 in unit col_f
        xs = solve_scaled(sp.csc_matrix(As), bs, _G(eq, eq))
        assert np.max(np.abs(xs * np.where(eq == 2, 1 / col_f, 1.0) - ref)) <= 1e3 * EPS * np.max(np.abs(ref))
        assert equation_residual(sp.csr_matrix(As), xs, bs, _G(eq, eq)) < 1e-14, (row_f, col_f)


def test_tau_entries_do_not_hide_a_scaled_equation():
    """The class of D05H-3: an equation times 1e-12 whose rows also hold an O(1) tau entry. A row
    scale per equation is set by the tau; the block fit scales the tau column instead."""
    rng = np.random.default_rng(5)
    n = 20
    A = rng.standard_normal((n, n)) + n * np.eye(n)
    var = np.r_[np.zeros(n - 1, int), [1]]                      # the last column: a tau
    eq = np.repeat([0, 1], n // 2)
    A[:, n - 1] = 0.0
    A[n // 2 - 1, n - 1] = 1.0                                   # tau lifted into equation 0 only
    x = rng.standard_normal(n)
    b = A @ x
    A[eq == 0, :n - 1] *= 1e-12
    b[eq == 0] = A[eq == 0] @ x
    r, c = block_scale(sp.csr_matrix(A), eq, var)
    S = np.abs(r[:, None] * A * c[None, :])
    assert S[eq == 0, :n - 1].max() > 0.1                       # the operator of eq 0 brought to O(1)
    xs = solve_scaled(sp.csc_matrix(A), b, _G(eq, var))
    assert np.max(np.abs(xs - x)) < 1e-12


def test_residual_of_a_homogeneous_row_under_a_unit():
    """The class of D05H-6: x_0 in unit 1e12 (its column times 1e-12, b = O(1)) and an interface
    row x_0 - x_last = 0 written on the raw unknowns (terms of size 1e12, b = 0). The rounding of
    the solve leaves eps 1e12 in that row: against ||b|| it read 1e-4; against the size of the
    equation's own terms it is eps, as in unit 1."""
    n = 12
    A = np.eye(n)
    A[0, 0] = 1e-12                                            # x_0 in unit 1e12
    A[n - 1, 0], A[n - 1, n - 1] = 1.0, -1.0                    # interface row x_0 - x_last = 0
    x = np.ones(n)
    x[0] = x[n - 1] = 1e12
    b = A @ x
    b[n - 1] = 0.0
    x[n - 1] = 1e12 * (1 + 2 * EPS)                             # rounding of the solve
    eq = np.r_[np.zeros(n - 1, int), [1]]
    g = _G(eq, np.r_[[0], np.ones(n - 2, int), [2]])          # unknowns x_0, the middle, x_last
    old = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    new = equation_residual(sp.csr_matrix(A), x, b, g)
    assert old > 1e-5 and new <= 4 * EPS, (old, new)
    # the same system in unit 1 (columns 0 and last times 1e12, x / 1e12): the same measure
    A1 = A.copy()
    A1[:, [0, n - 1]] *= 1e12
    x1 = x.copy()
    x1[[0, n - 1]] /= 1e12
    assert np.isclose(new, equation_residual(sp.csr_matrix(A1), x1, b, g), rtol=1e-6, atol=EPS)


def test_unlabelled_rows_use_the_row_measure():
    A, x, b, _ = _system()

    class G:
        rows = []
    assert equation_of_rows(G, A.shape[0]) is None
    xs = solve_scaled(sp.csc_matrix(A), b, None)
    assert np.allclose(xs, np.linalg.solve(A, b), rtol=0, atol=1e-13)
    op = np.max(np.abs(A @ xs - b) / np.maximum(np.abs(b), np.abs(A) @ np.abs(xs)))
    assert np.isclose(equation_residual(A, xs, b, None), op, rtol=1e-12, atol=0)   # Oettli-Prager


def test_zero_equation_and_nan():
    A = sp.identity(4, format="csr")
    g = _G([0, 0, 1, 1], [0, 0, 1, 1])
    assert equation_residual(A, np.zeros(4), np.zeros(4), g) == 0.0
    assert np.isnan(equation_residual(A, np.array([np.nan, 0, 0, 0]), np.zeros(4), g))


def test_a_violated_wall_row_is_seen():
    """Review u53_adv B2: one row violated by 1 % of its own terms reads 1e-2, whatever the size of
    the other unknowns' coefficients (the block measure read 6e-9). Oracle: the construction."""
    rng = np.random.default_rng(7)
    n = 40
    A = np.diag(np.arange(1.0, n + 1) ** 2) + 0.1 * rng.standard_normal((n, n))
    A[0, :] = 0.0
    A[0, 1:] = 1.0                                  # a "wall row" that does not see column 0
    x = rng.standard_normal(n)
    x[0] = 1e8                                      # a large mean coefficient elsewhere
    b = A @ x
    own = np.abs(A[0]) @ np.abs(x)
    xp = x + np.linalg.solve(A, np.r_[1e-2 * own, np.zeros(n - 1)])
    g = _G(np.r_[[0], np.ones(n - 1, int)], np.zeros(n, int))
    assert 0.5e-2 < equation_residual(sp.csr_matrix(A), xp, b, g) < 2e-2


def test_rounding_only_equation_needs_the_measured_noise():
    """An equation whose terms are only the noise of the solve (second-derivative rows acting on
    noise coefficients, b = 0) reads at eps of what its unknowns reach when the solve's measured
    noise (its refinement correction) shows that its terms are that noise; without the noise it
    keeps its Oettli-Prager value (about 1). A condition violated by 1 % reads 1e-2 either way.
    Oracle: the construction."""
    n = 6
    A = np.zeros((n, n))
    A[:2, :2] = np.eye(2)                           # equation 0: the two O(1) coefficients
    A[2:5, 2:5] = 4.0 * np.eye(3) + np.eye(3, k=1)  # equation 1: acts on noise coefficients
    A[5, 0], A[5, 1] = 1.0, 1.0                     # equation 2: a "wall" row, x_0 + x_1
    x = np.array([1.0, 2.0, 1e-17, -2e-17, 1e-17, 0.0])
    noise = np.array([0.0, 0.0, 2e-17, 1e-17, -1e-17, 0.0])
    b = A @ x
    b[2:5] = 0.0
    g = _G([0, 0, 1, 1, 1, 2], [0] * n)
    M = sp.csr_matrix(A)
    assert equation_residual(M, x, b, g, noise) < 1e-15
    assert equation_residual(M, x, b, g) > 0.5     # no a-priori switch without the noise
    b[5] = 3.0 * (1 - 1e-2)
    assert 0.5e-2 < equation_residual(M, x, b, g, noise) < 2e-2


def test_equilibrate_brings_every_row_and_column_into_the_band():
    """Ruiz's iteration: powers of two only (no digit changes), every row and column maximum in
    [1/2, 2], and the column factors returned are those applied. Oracle: the definition."""
    rng = np.random.default_rng(11)
    n = 30
    A = (rng.standard_normal((n, n)) + n * np.eye(n)) * np.logspace(-12, 12, n)[:, None]
    A[:, :5] *= 1e9
    E, cs = equilibrate(A)
    assert np.all(np.abs(E).max(axis=1) <= 2) and np.all(np.abs(E).max(axis=1) >= 0.5)
    assert np.all(np.abs(E).max(axis=0) <= 2) and np.all(np.abs(E).max(axis=0) >= 0.5)
    assert np.all(np.log2(cs) == np.rint(np.log2(cs)))
    rs = E[:, 0] / (A[:, 0] * cs[0])
    assert np.allclose(E, rs[:, None] * A * cs[None, :], rtol=1e-15, atol=0)
