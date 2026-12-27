"""Direct LBVP solves that do not depend on the scale of an equation or the unit of an unknown.

* ``block_scale``: one power of two per equation (its rows) and one per unknown (its columns,
  tau variables included), fitted in the least-squares sense so that every nonzero block
  (equation, unknown) of the matrix has its largest coefficient near 1:
  min sum over the blocks of (log2 max|A_ev| + r_e + c_v)^2. Multiplying an equation by k, or
  writing an unknown in another unit, shifts the fit by exactly log2 k, so the scaled matrix is
  the same up to one factor 2 per block (the rounding of the exponents): the decisions taken on it
  (pivots of the LU, the numerical rank) no longer see the scale. A row or column scaling alone
  is not enough: in a Stokes system written with u in unit 1e12 the boundary rows set the scale
  of u's columns and hid its momentum terms (refused as rank deficient), and a momentum equation
  times 1e-12 kept its O(1) tau entries, so its rows were never rescaled and the pressure lost
  7 digits. Powers of two change no digit of the matrix.
* ``solve_scaled``: the sparse LU (SuperLU) of the block-scaled system, x = D_c y with
  (D_r A D_c) y = D_r b, and one step of iterative refinement with the same factors.
* ``equation_residual``: the relative residual of a solve, equation by equation against the
  equation's own terms, max over its rows of max(|b_i|, (|A||x|)_i) (Oettli-Prager by
  equation); an equation whose terms are within a factor of the solve's measured noise (what
  its refinement correction changed in it) against the size its unknowns can reach in it.
  Against the whole right-hand side, ||A x - b|| / ||b||,
  an unknown in unit 1e12 made the rounding of its homogeneous interface rows (terms of size
  1e12, b = 0) read 6.2e-5 while the answer was unchanged.

The rows and columns of a ``GroupMatrices`` name their equation (``rows[k][0]``) and their unknown
(``cols[k][0]``); a system without these labels is solved and measured as one block (the former
whole-system behaviour).
"""
# Provenance: decision D7 of 17/12 (no decision depends on the unit of an unknown or the scale of
# an equation) (0.5.3); D0.5 invariance findings D05H-2 (Stokes with u or p in another
# unit refused by the rank check, same class as 7B-9), D05H-3 (Stokes momentum x1e-12) and D05H-6
# (compound LBVP, u in unit 1e12); tests/discretize/test_u53_equation_scale.py and
# tests/invariance/test_u53_items.py.
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ["equation_of_rows", "unknown_of_cols", "block_scale", "solve_scaled",
           "solution_functionals", "equilibration_factors", "equilibrate", "rank_scalings", "equation_residual"]


def _labels(items: Any, n: int) -> np.ndarray | None:
    if not items or len(items) != n:
        return None
    _, inv = np.unique(np.array([str(r[0]) for r in items], dtype=object), return_inverse=True)
    return inv.astype(np.int64)


def equation_of_rows(gm: Any, n: int) -> np.ndarray | None:
    """Equation label (0, 1, ...) of each of the ``n`` rows of ``gm`` (its ``rows``), or None
    when the rows are not labelled one per row."""
    return _labels(getattr(gm, "rows", None), n)


def unknown_of_cols(gm: Any, n: int) -> np.ndarray | None:
    """Unknown label (0, 1, ...) of each of the ``n`` columns of ``gm`` (its ``cols``), or None."""
    return _labels(getattr(gm, "cols", None), n)


def block_scale(A: Any, eq: np.ndarray | None, var: np.ndarray | None
                ) -> tuple[np.ndarray, np.ndarray] | None:
    """(row factors, column factors), powers of two, one per equation and one per unknown, that
    bring every nonzero block of ``A`` to a largest coefficient near 1 (least squares on the
    exponents; module docstring). None without labels or without a nonzero entry."""
    if eq is None or var is None or A.shape[0] == 0 or A.shape[1] == 0:
        return None
    C = sp.coo_matrix(A)
    keep = C.data != 0
    if not np.any(keep):
        return None
    i, j, a = C.row[keep], C.col[keep], np.abs(C.data[keep])
    ne, nv = int(eq.max()) + 1, int(var.max()) + 1
    blk = eq[i] * nv + var[j]
    top = np.zeros(ne * nv)
    np.maximum.at(top, blk, a)
    nz = np.nonzero(top)[0]
    if not np.all(np.isfinite(top[nz])):
        return None
    be, bv = nz // nv, nz % nv
    M = np.zeros((nz.size, ne + nv))
    M[np.arange(nz.size), be] = 1.0
    M[np.arange(nz.size), ne + bv] = 1.0
    sol = np.linalg.lstsq(M, -np.log2(top[nz]), rcond=None)[0]
    r, c = np.rint(sol[:ne]), np.rint(sol[ne:])
    return np.ldexp(1.0, r.astype(int))[eq], np.ldexp(1.0, c.astype(int))[var]


#: sweeps of ``equilibrate`` at most, and the band [1/2, 2] every row and column maximum ends in
EQUILIBRATE_SWEEPS = 100
EQUILIBRATE_BAND = 2.0


def equilibration_factors(A: Any, compiled: Callable | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(row factors, column factors), powers of two, of Ruiz's iteration in the max norm: each sweep
    divides every row and every column by the power of two nearest the square root of its largest
    |entry|, until every row and column maximum of D_r A D_c lies in [1/2, 2] (``EQUILIBRATE_*``).
    Dense or sparse ``A``. ``compiled``: the same loop for a sparse ``A``, faster, with the same bits
    (``conatus.runtime.banded.max_scaling``, given by the time steppers: this layer is below the runtime)."""
    if compiled is not None and sp.issparse(A):
        factors = compiled(A, EQUILIBRATE_SWEEPS, EQUILIBRATE_BAND)
        if factors is not None:
            return factors
    B = abs(A) if sp.issparse(A) else np.abs(np.asarray(A))
    n, m = B.shape
    rs, cs = np.ones(n), np.ones(m)
    lo, hi = 1.0 / EQUILIBRATE_BAND, EQUILIBRATE_BAND
    if sp.issparse(B):
        B = B.tocoo()
        i, j, a = B.row, B.col, B.data
    for _ in range(EQUILIBRATE_SWEEPS):
        if sp.issparse(B):
            rm, cm = np.zeros(n), np.zeros(m)
            np.maximum.at(rm, i, a)
            np.maximum.at(cm, j, a)
        else:
            rm, cm = B.max(axis=1), B.max(axis=0)
        rm_ok, cm_ok = rm[rm > 0], cm[cm > 0]
        if (rm_ok.size == 0 or (rm_ok.min() >= lo and rm_ok.max() <= hi)) and \
                (cm_ok.size == 0 or (cm_ok.min() >= lo and cm_ok.max() <= hi)):
            break
        dr = np.ldexp(1.0, -np.rint(0.5 * np.log2(np.where(rm > 0, rm, 1.0))).astype(int))
        dc = np.ldexp(1.0, -np.rint(0.5 * np.log2(np.where(cm > 0, cm, 1.0))).astype(int))
        if sp.issparse(B):
            a = dr[i] * a * dc[j]
        else:
            B = dr[:, None] * B * dc[None, :]
        rs, cs = rs * dr, cs * dc
    return rs, cs


def equilibrate(Ad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(D_r Ad D_c, diagonal of D_c) for a dense matrix (``equilibration_factors``). The result
    depends on the scales of the equations and the units of the unknowns only through the band
    [1/2, 2]: the numerical rank read on it is the rank of the problem, not of its scaling."""
    Ad = np.asarray(Ad)
    rs, cs = equilibration_factors(Ad)
    return rs[:, None] * Ad * cs[None, :], cs


def rank_scalings(A: np.ndarray, eq: np.ndarray | None, var: np.ndarray | None):
    """The scalings (D_r A D_c, diagonal of D_c) of a dense matrix a numerical rank is read on, one
    after the other: two row/column max sweeps of A as written; the block scaling (an unknown in
    unit 1e12 whose boundary rows set its column scale), then the sweeps; Ruiz's iteration. Each is
    blind to a scale the others see (a momentum equation times 1e12 whose tau lifts stay O(1)
    defeats the second, a unit the first). The rank of D_r A D_c is that of A, so a deficiency is
    real only if all of them see it, and a singular matrix is singular in all of them."""
    def sweeps(Ad: np.ndarray, cs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for _ in range(2):
            r = np.abs(Ad).max(axis=1, keepdims=True)
            Ad = Ad / np.where(r > 0, r, 1.0)
            c = np.abs(Ad).max(axis=0)
            c = np.where(c > 0, c, 1.0)
            Ad, cs = Ad / c, cs / c
        return Ad, cs
    yield sweeps(A, np.ones(A.shape[1]))
    bs = block_scale(A, eq, var)
    if bs is not None:
        yield sweeps(bs[0][:, None] * A * bs[1][None, :], bs[1].copy())
    yield equilibrate(A)


def solve_scaled(A: Any, b: np.ndarray, gm: Any = None, noise: list | None = None) -> np.ndarray:
    """x with A x = b by sparse LU (SuperLU), on the block-scaled system (``block_scale``, with the
    labels of ``gm``; unscaled without them), with one step of refinement. When ``noise`` is a
    list, the refinement correction (in the unknowns of ``A``) is appended to it: the measured
    noise of the solve, which ``equation_residual`` uses to tell an equation that holds only
    rounding from a violated one."""
    n, m = A.shape
    s = block_scale(A, equation_of_rows(gm, n), unknown_of_cols(gm, m)) if gm is not None else None
    dr, dc = (np.ones(n), np.ones(m)) if s is None else s
    As = sp.csc_matrix(sp.diags(dr) @ A @ sp.diags(dc))
    if np.iscomplexobj(b) and not np.iscomplexobj(As.data):
        As = As.astype(complex)
    lu, bs = spla.splu(As), dr * b
    y = lu.solve(bs)
    # one step of refinement with the same factors: the residual of every equation then sits at
    # the rounding of its own terms (the measure of equation_residual)
    d = lu.solve(bs - As @ y)
    if np.all(np.isfinite(d)):
        y = y + d
        if noise is not None:
            noise.append(dc * d)
    return dc * y


def solution_functionals(A: Any, gm: Any, cols: list[int]) -> tuple[np.ndarray, np.ndarray, Any]:
    """(Y, W, respond), one column of Y and W per entry of ``cols``: x_j = Y[:, k] . b for the
    solution of A x = b with j = cols[k] (A^T y = e_j, block-scaled as in ``solve_scaled``, one step
    of refinement), and W = the same weights on the rows of the block-scaled system, comparable with
    each other whatever the scales of the equations and the units of the unknowns. ``respond(i)``:
    the solution of the block-scaled system for a unit datum in row i alone."""
    n, m = A.shape
    s = block_scale(A, equation_of_rows(gm, n), unknown_of_cols(gm, m))
    dr, dc = (np.ones(n), np.ones(m)) if s is None else s
    At = sp.csc_matrix((sp.diags(dr) @ A @ sp.diags(dc)).T)
    e = np.zeros((m, len(cols)), dtype=At.dtype)
    e[cols, np.arange(len(cols))] = 1.0
    lu = spla.splu(At)
    w = lu.solve(e)
    w = w + lu.solve(e - At @ w)                  # x_j = c_j y_j, y = (D_r A D_c)^-1 D_r b

    def respond(i: int) -> np.ndarray:
        d = np.zeros(n, dtype=At.dtype)
        d[i] = 1.0
        v = lu.solve(d, "T")
        return v + lu.solve(d - At.T @ v, "T")
    return dr[:, None] * w * dc[cols][None, :], w, respond


#: an equation whose own terms are within NOISE_FACTOR of what the measured noise of the solve
#: produces in it holds only rounding (``equation_residual``)
NOISE_FACTOR = 16.0


def equation_residual(A: Any, x: np.ndarray, b: np.ndarray, gm: Any = None,
                      noise: np.ndarray | None = None) -> float:
    """Largest relative residual over the equations, each against its own terms (Oettli-Prager
    by equation): max_i |r_i| / max_i max(|b_i|, (|A| |x|)_i), both maxima over the rows of one
    equation (labels of ``gm``; every row its own equation without labels). It depends on no
    equation scale and no unit of an unknown, and a condition (its own equation) violated by a
    fraction f of its terms reads f.

    ``noise``: the refinement correction of the solve that produced ``x`` (``solve_scaled``), its
    measured noise. An equation whose own terms are within ``NOISE_FACTOR`` of |A noise| in its
    rows (the residual the unrefined solve left there) holds only that noise (a second derivative of a piecewise-linear answer acts on
    coefficients that are rounding); it is measured against the size its unknowns reach in it,
    max_i sum_j |A_ij| max|x_v(j)|. Never on an a-priori bound: without ``noise`` every equation
    keeps its Oettli-Prager value. 0 for an equation whose terms and data are all zero; NaN when
    the solution or the data is not finite."""
    r = A @ x - b
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(x))):
        return float("nan")
    n, m = A.shape
    if n == 0:
        return 0.0
    absA = abs(sp.csr_matrix(A))
    eq = equation_of_rows(gm, n) if gm is not None else None
    if eq is None:
        eq = np.arange(n)
    ne = int(eq.max()) + 1
    num, own = np.zeros(ne), np.zeros(ne)
    np.maximum.at(num, eq, np.abs(r))
    np.maximum.at(own, eq, np.maximum(np.abs(b), absA @ np.abs(x)))
    den = own
    if noise is not None and m and np.all(np.isfinite(noise)):
        var = unknown_of_cols(gm, m) if gm is not None else None
        if var is None:
            var = np.zeros(m, dtype=np.int64)
        xv = np.zeros(int(var.max()) + 1)
        np.maximum.at(xv, var, np.abs(x))
        meas, size = np.zeros(ne), np.zeros(ne)
        np.maximum.at(meas, eq, np.abs(A @ noise))     # what the correction changed in each row
        np.maximum.at(size, eq, absA @ xv[var])
        den = np.where((meas > 0) & (own <= NOISE_FACTOR * meas), np.maximum(own, size), own)
    rel = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return float(np.max(rel))
