"""Balanced pencil, QZ, finite/infinite split and backward residuals of a dense pencil L + s M.

The one implementation of these decisions in the library: ``solvers.evp.solve_dense``,
``bifurcation.equilibria.pencil_spectrum``, ``nonmodal.reduce_pencil`` (``state_space``),
``sensitivity.modes.mode_pair`` and every other dense generalized eigenvalue solve call them,
so that a pencil is balanced, split into finite and infinite eigenvalues and given a residual
by one rule everywhere. The code was moved here unchanged from ``solvers/evp.py``; the former
names stay importable from there for one release.

Conventions: the eigenvalue s appears as L + s M (``solve_dense``); a QZ pair (alpha, beta)
gives s = alpha / beta. ``balance_pencil`` writes the pencil as R^-1 (L + (mu sigma) M) C^-1;
decisions (the split, the row residual) are taken on the pencil balanced with every factor
(``free=1``), QZ itself on the pencil balanced beyond the bands ``BALANCE_FREE`` and
``COLUMN_FREE`` (eigenvectors bit-compatible with earlier releases).

Base layer: NumPy, SciPy and ``conatus.errors`` only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

__all__ = ["INF_TOL", "BALANCE_FREE", "COLUMN_FREE", "UNIT_FLOOR", "UNIT_FLOOR_MIN_ROWS",
           "SPLIT_SPAN", "JORDAN_GAP", "PENCIL_SHIFTS",
           "REFINE_RESIDUAL", "REFINE_MAX", "REFINE_STEPS", "REFINE_BASIN",
           "norm1", "unit_size", "eigen_scale", "pencil_groups", "unit_column_factors",
           "balance_factors", "balance_pencil", "decoupled_parts",
           "QZ", "qz", "qz_pairs", "qz_parts", "refine_pairs", "finite_split",
           "backward_residual", "row_residual",
           "pencil_sigma_ratio", "numerically_singular_pencil", "refuse_singular_pencil"]

INF_TOL = 1e3 * np.finfo(float).eps     # |beta| <= INF_TOL |alpha| (scaled) -> infinite eigenvalue
# The second eigenvalues of size-2 Jordan blocks at infinity (|beta|/|alpha| ~ sqrt(eps)) are removed
# by count only when the next pair is at least this factor further from infinity (a gap); otherwise
# they cannot be told from genuine fast eigenvalues and the cluster is kept and named ambiguous.
JORDAN_GAP = 10.0
#: The number of size-2 Jordan blocks at infinity is clear, and their eigenvalues settled as
#: infinite, when no entry (row maximum 1) and no singular value (relative to the norm of L) of the
#: block of L that decides it lies between rounding and JORDAN_CLEAR.
JORDAN_CLEAR = 1e-6
# the smallest cosine of _chain_cosine that proves that every Jordan chain at infinity ends at size
# 2. Discretized flows with a pressure and boundary conditions: 0.03 to 1; a constraint on a
# position (size 3): 0; random constraints near size 3 gave wrong settled counts up to 1e-7
CHAIN_CLEAR = 1e-5


def norm1(A) -> float:
    """1-norm (largest column sum of moduli) of a dense or sparse matrix; 0.0 for an empty sparse
    matrix. A scalar or a vector is read as a matrix with one row."""
    if sp.issparse(A):
        return float(abs(A).sum(axis=0).max()) if A.nnz else 0.0
    return float(np.linalg.norm(np.atleast_2d(A), 1))


def unit_size(J, M) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(J / nJ, M / nM, nJ, nM): each matrix divided by its largest |entry| (1.0 for a zero
    matrix). The Jacobian pencils of bifurcation and manifolds are put at unit size this way
    before they are balanced, so that an overall factor on J or on M changes nothing."""
    nJ, nM = float(np.abs(J).max(initial=0.0)), float(np.abs(M).max(initial=0.0))
    nJ, nM = nJ if nJ > 0 else 1.0, nM if nM > 0 else 1.0
    return J / nJ, M / nM, nJ, nM


def _row_max(A, mask=None) -> np.ndarray:
    """Largest |entry| of each row of A (dense or sparse), over the columns of ``mask`` if given."""
    if sp.issparse(A):
        A = abs(sp.csr_matrix(A))
        if mask is not None:
            A = A[:, np.flatnonzero(mask)]
        return np.asarray(A.max(axis=1).toarray()).ravel() if A.shape[1] else np.zeros(A.shape[0])
    A = np.abs(np.asarray(A))
    if mask is not None:
        A = A[:, mask]
    return A.max(axis=1, initial=0.0)


#: A row whose ratio |L| / |M| is below UNIT_FLOOR times the median ratio of its row group does
#: not set the eigenvalue unit: the last rows of a truncated Chebyshev operator hold
#: only the zeroth-order term, so s u = u'' + a u with a = 1e-16 (or (r - 20) u at r = 20, where the
#: coefficient cancels to rounding) set the unit to |a| and every finite mode was removed.
#: Applied only within the row groups of a model's pencil (``pencil_groups``), never to a bare pencil.
UNIT_FLOOR = 1e-8
#: UNIT_FLOOR applies to a row group only when at least UNIT_FLOOR_MIN_ROWS of its rows carry an M
#: entry above rounding (n eps of the group's largest M row); the median is taken over those rows.
#: With fewer, the group keeps every row as a bare pencil does (review r052h4_adv, A: F733's pencil
#: J = -I, M = diag(1, 1e-17) given as one group had its median set by the noise row; the genuine
#: rate 1 fell under the floor, the unit rose to the noise ratio and -1e17 came back finite, silent).
UNIT_FLOOR_MIN_ROWS = 3


def _lift_columns(aL, aM) -> np.ndarray:
    """Mask of the columns without M that enter only the rows with M (tau and lift unknowns)."""
    n = aL.shape[1]
    P = np.diff(sp.csr_matrix(aM).indptr) > 0
    Q = np.diff(sp.csc_matrix(aM).indptr) > 0
    outside = np.diff(sp.csc_matrix(sp.csr_matrix(aL)[np.flatnonzero(~P)]).indptr) > 0 \
        if (~P).any() else np.zeros(n, bool)
    return ~Q & ~outside


def _abs_csc(A):
    a = abs(sp.csc_matrix(A)) if sp.issparse(A) else sp.csc_matrix(np.abs(np.asarray(A)))
    a.eliminate_zeros()
    return a


def _row_rates(aL, aM) -> tuple[np.ndarray, np.ndarray]:
    """(rate, largest |M| entry) of each row of the csc moduli aL, aM: the rate is the largest |L|
    entry over the columns with M (over the auxiliary columns when there is none) divided by the
    largest |M| entry, NaN on a row without M."""
    Q = np.diff(aM.indptr) > 0
    mq = _row_max(aM)
    P = mq > 0
    lq = _row_max(aL, Q)
    if (P & (lq == 0)).any():
        other = ~Q & ~_lift_columns(aL, aM)
        if other.any():
            lo = _row_max(aL, other)
            lq = np.where(lq > 0, lq, lo)
    rho = np.full(mq.shape, np.nan)
    rho[P] = lq[P] / mq[P]
    return rho, mq


def _with_rate(rho, mq) -> np.ndarray:
    """Mask of the rows that carry M and have a finite, nonzero rate."""
    return (mq > 0) & (rho > 0) & np.isfinite(rho)


def _unit_rows(rho, mq, ok, row_groups) -> tuple[np.ndarray, np.ndarray]:
    """(mask of the rows that may set the eigenvalue unit, median rate of the group of each row).

    The rows of a bare pencil (``row_groups`` None) share nothing, and a median over two or three
    of them is set by the fast rows: L = -diag(1, 1e16), M = I lost its slow row and kept 1e16 as
    finite, and a rounding-noise row of M (5e16) and a genuine 1e13 row discarded the genuine rate
    1. So every row counts there. Within a group (one equation component, one physical rate) a row
    below UNIT_FLOOR times the median is left out. The median is over the rows whose M is above
    rounding of the group's M, and is taken only with UNIT_FLOOR_MIN_ROWS of them: a noise row of
    M (a huge rate) or a lone fast row would set it in a small group. A group without a median
    (NaN) keeps every row, as a bare pencil does."""
    keep, median = ok.copy(), np.full(mq.shape, np.nan)
    if row_groups is None:
        return keep, median
    g = np.asarray(row_groups)
    n_eps = mq.shape[0] * np.finfo(float).eps
    for gid in np.unique(g[ok]):
        sel = ok & (g == gid)
        genuine = sel & (mq > n_eps * float(mq[sel].max()))
        if int(genuine.sum()) < UNIT_FLOOR_MIN_ROWS:
            continue
        med = float(np.median(rho[genuine]))
        keep[sel] = rho[sel] >= UNIT_FLOOR * med
        median[sel] = med
    return keep, median


def unsettled_mass_rows(L, M, row_groups) -> np.ndarray:
    """Mask of the rows whose mass may be rounding noise although the unit of the grouped pencil
    makes it look like mass. ``L``, ``M``: the pencil with its unknowns in comparable units and its
    rows as given (within an equation the size of a row of M means something).

    UNIT_FLOOR leaves a slow row of a group out of the unit, because the other rows of the group,
    at the median rate, are not to be judged by it. That excuse does not cover a row that is as far
    from the median on the other side, more than 1/UNIT_FLOOR times faster, and whose M is below
    UNIT_FLOOR times the largest of its group: noise of M beside an ordinary row of L looks so, and
    so does a genuine very small mass. (With M at the size of its group, a row that fast is a stiff
    rate, not noise.) A group without a median (too few rows) has no size of M to compare with; its
    rates are compared with the fastest median. Such a row is judged as in a bare pencil, in the
    unit of the slowest row of all: it counts as zero when its M is below n eps of its L there,
    and its root is ambiguous. Without this the unit rose from 1e-12 to the fast rates and the
    noise root 1e16 came back as a settled eigenvalue. Empty when no row was left out of the unit.
    All comparisons are ratios within a group or of rates: the same in every unit and at every
    scale of an equation."""
    aL, aM = _abs_csc(L), _abs_csc(M)
    rho, mq = _row_rates(aL, aM)
    ok = _with_rate(rho, mq)
    none = np.zeros(mq.shape, bool)
    if row_groups is None or not ok.any():
        return none
    keep, median = _unit_rows(rho, mq, ok, row_groups)
    if np.array_equal(keep, ok):
        return none
    _, g = np.unique(np.asarray(row_groups), return_inverse=True)
    top = np.zeros(int(g.max()) + 1)
    np.maximum.at(top, g, mq)
    small = np.isnan(median) | (mq < UNIT_FLOOR * top[g])
    median = np.where(np.isnan(median), np.nanmax(median), median)
    fast = ok & small & (np.where(ok, rho, 0.0) * UNIT_FLOOR > median)
    at_slowest = mq * float(rho[ok].min())
    size = np.maximum(_row_max(aL), at_slowest)
    return fast & (at_slowest <= mq.shape[0] * np.finfo(float).eps * size)


def eigen_scale(L, M, row_groups=None) -> float:
    """Unit of the eigenvalue of L + s M: the smallest, over the rows where M has an entry, of
    (largest |L| entry over the columns where M has an entry) / (largest |M| entry).

    The tau and boundary rows (no M) and the tau columns (no M) are left out, so the number scales
    as the eigenvalue does: exactly by c when the physical rows of L are multiplied by c (a change of
    time unit), by 1/H^2 for a diffusion operator whose coordinate is stretched by H, and not at all
    when an equation is multiplied by a constant (the ratio is taken row by row).

    A row with M whose L entries all lie on columns without M (s u = kappa dz(q) with q = dz(u), a
    first-order form) takes its ratio over the columns without M that are not tau or
    lift columns: it gave no ratio before, and the unit was 1.0 in any units. A row whose ratio is
    below UNIT_FLOOR times the median ratio of its row group (``row_groups``: one integer per row;
    all rows with M form one group when not given; the median over the rows whose M is above
    rounding, and only when UNIT_FLOOR_MIN_ROWS of them remain) is left out: a truncation row that holds only a
    near-zero zeroth-order coefficient is not the slowest physical rate. Without
    ``row_groups`` (a bare pencil) no row is left out: the rows share no physical rate, so a median
    means nothing. 1.0 when no row gives a ratio. The unit is invariant under a scaling of the columns of each unknown only
    after :func:`unit_column_factors` (``balance_factors`` applies them first)."""
    aL, aM = _abs_csc(L), _abs_csc(M)
    rho, mq = _row_rates(aL, aM)
    ok = _with_rate(rho, mq)
    if not ok.any():
        return 1.0
    keep = _unit_rows(rho, mq, ok, row_groups)[0]
    # the smallest ratio: the slowest physical row sets the unit, so the rule (a row of M
    # below n eps of its L row, after balancing, is numerically zero) now reads "an eigenvalue more
    # than 1/(n eps) times the slowest scale cannot be told from infinity". A row of M at rounding
    # level (1e-17 where the exact M has a zero row, a huge ratio) never sets the unit, even
    # beside a genuine 1e13 row (test_f7: a median there made the noise row count as mass)
    return float(rho[keep].min())


#: Column groups whose unit factors (from :func:`unit_column_factors`) span no more than
#: COLUMN_FREE are left as given: a pencil whose unknowns are in
#: comparable units is solved as before, bit for bit. Measured: an impedance of 1e6
#: between two unknowns lost nothing, 1e7 lost 10 of 16 modes.
COLUMN_FREE = 1e4


def pencil_groups(gm) -> tuple[np.ndarray, np.ndarray]:
    """(row groups, column groups) of a ``GroupMatrices``: one integer per row for each (equation,
    component, kind) and per column for each (unknown, component, kind), the blocks a change of
    unit or a factor on an equation scales as a whole."""
    def ids(items):
        keys: dict = {}
        return np.array([keys.setdefault((a, tuple(np.ravel(b)) if b is not None else b, c),
                                         len(keys)) for a, b, c in items], dtype=np.int64)
    return ids(gm.rows), ids(gm.cols)


def _infer_groups(aL, aM) -> tuple[np.ndarray, np.ndarray]:
    """Groups of a bare pencil: rows with and without M; columns with M, tau/lift columns, and the
    other columns without M (auxiliary unknowns such as a flux, a pressure)."""
    P = np.diff(sp.csr_matrix(aM).indptr) > 0
    Q = np.diff(aM.indptr) > 0
    lift = _lift_columns(aL, aM)
    rg = np.where(P, 0, 1).astype(np.int64)
    cg = np.where(Q, 0, np.where(lift, 1, 2)).astype(np.int64)
    return rg, cg


def unit_column_factors(L, M, groups=None, *, every: bool = False) -> np.ndarray:
    """Factor of each column of L + s M that puts the column groups in comparable units.

    A two-sided balance of the group blocks by a least-squares fit of logarithms: with
    the largest |entry| of each block (row group I, column group J) of L and of M, the logarithms
    r_I, c_J and m that best fit log max|L_IJ| = r_I + c_J and log max|M_IJ| = r_I + c_J - m (least
    squares) are found; the factor of group J is exp(c_J) relative to the median group carrying M,
    applied to every group when the factors span more than COLUMN_FREE, to none otherwise. A
    change of unit of an unknown, a factor on an equation or a
    change of time unit shifts r, c and m exactly, so the balanced pencil does not depend on them
    (velocity and stress of a steel rod in SI units, impedance 4e7, lost every leading
    mode). Using the largest entry of each block keeps near-zero coefficients (rounding residues,
    1e-16 terms) from moving the fit. Tau and lift columns are left to :func:`balance_factors`.
    ``groups``: (row groups, column groups) from :func:`pencil_groups`; inferred from the structure
    of M when not given (:func:`_infer_groups`), which separates auxiliary unknowns without M but not
    two unknowns that both carry M. ``every``: the factors whatever their span (no COLUMN_FREE
    band): the exact unit of each unknown, for judgements that must not depend on units at all
    (the significance of an unknown in the spectral-tail test)."""
    aL, aM = _abs_csc(L), _abs_csc(M)
    n = aL.shape[1]
    rg, cg = _infer_groups(aL, aM) if groups is None else (np.asarray(groups[0]),
                                                            np.asarray(groups[1]))
    lift = _lift_columns(aL, aM)
    _, rg = np.unique(rg, return_inverse=True)
    _, cg = np.unique(cg, return_inverse=True)
    nr, nc = int(rg.max(initial=-1)) + 1, int(cg.max(initial=-1)) + 1
    out = np.ones(n)
    if nc < 2:
        return out

    def cells(a):
        c = a.tocoo()
        ok = ~lift[c.col] & (c.data > 0)
        key = rg[c.row[ok]] * nc + cg[c.col[ok]]
        mx = np.zeros(nr * nc)
        np.maximum.at(mx, key, c.data[ok])
        idx = np.flatnonzero(mx)
        return idx // nc, idx % nc, np.log(mx[idx])

    rows, rhs = [], []
    for (I, J, v), with_m in ((cells(aL), 0.0), (cells(aM), -1.0)):
        for i, j, x in zip(I, J, v, strict=True):
            e = np.zeros(nr + nc + 1)
            e[i], e[nr + j], e[-1] = 1.0, 1.0, with_m
            rows.append(e)
            rhs.append(x)
    if not rows:
        return out
    sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    c = sol[nr:nr + nc]
    used = np.zeros(nc, bool)
    used[np.unique(cg[~lift])] = True
    withM = np.zeros(nc, bool)
    withM[np.unique(cg[np.diff(aM.indptr) > 0])] = True
    ref_set = c[used & withM] if (used & withM).any() else c[used]
    if not ref_set.size:
        return out
    # all or nothing: the full factors when the groups in use span more than COLUMN_FREE, none
    # otherwise (a band applied to each group about the median left an impedance of 1e8 split
    # as 1e4 on each side, unbalanced)
    span = float(np.exp(c[used].max() - c[used].min()))
    if span <= COLUMN_FREE and not every:
        return out
    ref = float(np.median(ref_set))
    f = np.where(used, np.exp(c - ref), 1.0)
    return f[cg]


#: Scale factors of :func:`balance_pencil` within [1/BALANCE_FREE, BALANCE_FREE] are not applied,
#: and larger ones only beyond it: a pencil already in units near its own is solved as in 0.3.0,
#: bit for bit. Measured: applying every factor moved a marginal index-2 Jordan pair at
#: infinity of pipe flow (m = 0) across the n eps rank line, where it came back as a finite pair
#: +-8e12; with 1e4 a residual imbalance cost up to 3e-9 relative on s u = c u'' (Neumann, SI
#: lengths) and 5e-10 on a random pencil; with 1e2 (1e4 on the lift columns, which move such
#: Jordan pairs most) the worst of 42 scalings is 1.6e-11.
BALANCE_FREE = 1e2


def _beyond(f: float, free: float = BALANCE_FREE) -> float:
    """The part of a scale factor beyond [1/free, free] (1.0 inside it)."""
    return float(f / min(max(f, 1.0 / free), free))


def balance_base(L, M, groups=None) -> tuple:
    """What :func:`balance_factors` finds before any band ``free`` is applied: (|L| and |M| with the
    column groups in comparable units, the factors of those groups, the eigenvalue unit). A caller that
    balances one pencil with several bands computes it once."""
    aL, aM = _abs_csc(L), _abs_csc(M)
    dg = unit_column_factors(aL, aM, None if groups is None or groups[1] is None else groups)
    if np.any(dg != 1.0):
        inv = sp.diags(1.0 / dg)
        aL, aM = (aL @ inv).tocsc(), (aM @ inv).tocsc()
    return aL, aM, dg, eigen_scale(aL, aM, None if groups is None else groups[0])


def balance_factors(L, M, free: float = BALANCE_FREE, groups=None,
                    base: tuple | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """(mu, dc, r) of :func:`balance_pencil`, for a dense or sparse pencil; ``free``: an eigenvalue
    unit within [1/free, free] is not applied, nor a lift-column factor within [1/free^2, free^2]
    (1.0: every factor). The lift columns get the wider band: a factor of 127 on them was enough
    to move a marginal Jordan pair at infinity of the pipe-flow tutorial (m = k = 1) from removed
    to kept as an ambiguous finite 2.6e13. The column groups are first put in comparable units
    (:func:`unit_column_factors`, ``groups``), with their own band COLUMN_FREE whatever ``free``.
    ``groups = (row groups, None)``: the row groups set the unit only (UNIT_FLOOR of
    :func:`eigen_scale`), the columns are grouped as for a bare pencil (the pencil of a
    ``DynamicalSystem`` built from a model, whose rows are known but not its column kinds).
    ``base``: :func:`balance_base` of the same pencil and groups, when already known."""
    n = L.shape[0]
    aL, aM, dg, unit = balance_base(L, M, groups) if base is None else base
    mu = _beyond(unit, free)
    P = np.diff(aM.tocsr().indptr) > 0              # rows with an M entry
    Q = np.diff(aM.indptr) > 0                      # columns with an M entry
    dc = np.ones(n)
    if P.any() and (~Q).any():
        # typical size of each row: its largest entry over the columns with M (and mu M on the
        # rows with M); rows without any such entry (a gauge on a Lagrange unknown) do not count
        t = _row_max(aL, Q)
        t[P] = np.maximum(t[P], mu * _row_max(aM)[P])
        # only the columns that enter the rows with M alone (tau and lift unknowns); a column that
        # also enters a row without M (pressure, in the continuity row) is left as given
        lift = np.flatnonzero(_lift_columns(aL, aM))
        if lift.size:
            tt = np.where(t > 0, t, np.inf)
            sub = sp.diags(1.0 / tt) @ aL[:, lift]
            v = np.asarray(sub.max(axis=0).toarray()).ravel()
            dc[lift] = [_beyond(x, free * free) if x > 0 else 1.0 for x in v]
    rL = _row_max(aL @ sp.diags(1.0 / dc))
    rM = mu * _row_max(aM @ sp.diags(1.0 / dc))
    r = np.maximum(rL, rM)
    return mu, dc * dg, np.where(r > 0, r, 1.0)


def balance_pencil(Ld: np.ndarray, Md: np.ndarray, free: float = BALANCE_FREE, groups=None,
                   base: tuple | None = None):
    """(Le, Me, mu, dc, r): the dense pencil L + s M written as R^-1 (L + (mu sigma) M) C^-1, with
    s = mu sigma, Le = R^-1 L C^-1 and Me = mu R^-1 M C^-1, every row of [Le, Me] of largest entry 1.

    QZ is backward stable in the norm of the whole pencil. Rows are equilibrated (audit invariance: an equation written times 1e-8 lost 8 digits), but with the eigenvalue in its own
    unit a physical row of size kappa/H^2 sat beside O(1) tau and boundary rows: s T = kappa T'' in
    SI units lost 3 digits (kappa = 1.4e-7, H = 4 km), and with s = c u'' at c = 1e16 the M rows fell
    below n eps of the L rows and every finite mode was removed as infinite (hunt).
    Four steps, so that the balanced pencil is the same, to rounding, after multiplying an
    equation by a constant, rescaling the eigenvalue, changing the unit of an unknown or
    stretching a coordinate: the column groups (unknowns) are put in comparable units
    (:func:`unit_column_factors`); mu = eigen_scale(L, M) puts the eigenvalue in the
    unit of the slowest physical row; each column without M that enters only the rows with M (a
    tau or lift unknown, whose size is free) is divided by its largest entry relative to the
    typical size of those rows (their largest entry on the columns with M, and mu M), so it
    follows the eigenvalue unit; each row is then divided by its largest entry. A column without M
    that also enters a row without M (pressure, in the continuity row) is left to the first step.
    Each factor is applied only beyond its band (BALANCE_FREE, COLUMN_FREE; :func:`_beyond`), so
    a pencil in units near its own is solved as in 0.3.0. Within a group the columns that carry M
    are left as given (their equilibration compounds the range of M on Chebyshev operators). Right
    vectors of L + s M are C^-1 y = y / dc; left vectors are R^-1 z = z / r."""
    mu, dc, r = balance_factors(Ld, Md, free, groups, base)
    r = r[:, None]
    return Ld / dc / r, (mu * Md) / dc / r, mu, dc, r


def row_residual(Lf, Mf, sigma, Y) -> np.ndarray:
    """Largest row-wise backward residual of each balanced pair: max_i |((Lf + sigma Mf) y)_i| /
    ((||Lf_i||_1 + |sigma| ||Mf_i||_1) ||y||_inf) (the residual relative to the whole
    pencil could not see an error that lived in rows 1e-8 of its norm)."""
    if not Y.shape[1]:
        return np.zeros(0)
    R = np.abs(Lf @ Y + (Mf @ Y) * sigma[None, :])
    nl = np.abs(Lf).sum(axis=1)[:, None]
    nm = np.abs(Mf).sum(axis=1)[:, None]
    den = (nl + np.abs(sigma)[None, :] * nm) * np.abs(Y).max(axis=0)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(den > 0, R / den, 0.0)
    return q.max(axis=0)


#: Decoupled parts of a pencil (blocks of a block-diagonal form under row and column
#: permutations) whose eigenvalue units differ by more than SPLIT_SPAN are solved one by one.
SPLIT_SPAN = 1e4


def decoupled_parts(L, M) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """[(rows, columns)] of the connected parts of the pattern of |L| + |M| (rows and columns as
    the two sides of a bipartite graph), or None when there is one part or a part is not square."""
    from scipy.sparse.csgraph import connected_components
    n = L.shape[0]
    B = sp.csr_matrix((_abs_csc(L) + _abs_csc(M)) > 0, dtype=float)
    G = sp.bmat([[None, B], [B.T, None]]).tocsr()
    k, lab = connected_components(G, directed=False)
    if k < 2:
        return None
    parts = []
    for c in range(k):
        rows = np.flatnonzero(lab[:n] == c)
        cols = np.flatnonzero(lab[n:] == c)
        if rows.size != cols.size:
            return None
        if rows.size:
            parts.append((rows, cols))
    return parts if len(parts) > 1 else None


def backward_residual(L, M, w, V) -> np.ndarray:
    """Relative backward residual ||L x + w M x|| / ((||L|| + |w| ||M||) ||x||). When ||L|| +
    |w| ||M|| vanishes (w = 0 in a group where L = 0: the k = 0 mode of a periodic advection-
    diffusion operator) the scale is ||M|| instead: the residual of such a mode was 0/0 = NaN
    (Y3); M = 0 is refused before any solve."""
    nL, nM = norm1(L), norm1(M)
    R = L @ V + (M @ V) * w[None, :]
    scale = nL + np.abs(w) * nM
    scale = np.where(scale > 0, scale, nM)
    return np.linalg.norm(R, axis=0) / (scale * np.linalg.norm(V, axis=0))


#: independent points of the regularity test of L + s M (times ||L||/||M||). A regular pencil is
#: singular at its eigenvalues, so one singular sample proves nothing.
PENCIL_SHIFTS = (0.3719 + 0.6153j, -0.5827 + 0.2391j, 0.1643 - 0.8761j)


def pencil_sigma_ratio(L: np.ndarray, M: np.ndarray, shift: complex) -> float:
    """sigma_min / sigma_max of L + s M at s = shift ||L||/||M||, rows and columns equilibrated
    (two sweeps), so that bad scaling is not read as singularity."""
    nL, nM = norm1(L), norm1(M)
    A = np.asarray(L + shift * (nL / max(nM, 1e-300) if nL > 0 else 1.0) * M, dtype=complex)
    for _ in range(2):
        A = A / np.maximum(np.abs(A).max(axis=1, keepdims=True), 1e-300)
        A = A / np.maximum(np.abs(A).max(axis=0, keepdims=True), 1e-300)
    sv = np.linalg.svd(A, compute_uv=False)
    return float(sv[-1] / sv[0]) if sv.size and sv[0] > 0 else 0.0


def numerically_singular_pencil(L: np.ndarray, M: np.ndarray, tol: float,
                                groups=None) -> tuple[bool, float]:
    """(L + s M rank-deficient at every shift of PENCIL_SHIFTS, the largest ratio). The rank is
    numerical: the answer holds to the tolerance ``tol`` on sigma_min / sigma_max. The samples are
    taken on the balanced pencil (:func:`balance_pencil` with every factor), so the shifts are in
    the unit of the eigenvalue and the unknowns in comparable units (the wave equation
    s u = v, s v = c^2 u'' was sampled 2e7 frequencies away from its spectrum at c = 3e5 and refused
    as singular, with a suggestion to add a gauge)."""
    L = L.toarray() if sp.issparse(L) else np.asarray(L)
    M = M.toarray() if sp.issparse(M) else np.asarray(M)
    if norm1(M) > 0:
        L, M, *_ = balance_pencil(L, M, free=1.0, groups=groups)
    best = 0.0
    for s in PENCIL_SHIFTS:
        best = max(best, pencil_sigma_ratio(L, M, s))
        if best >= tol:
            return False, best
    return True, best


def refuse_singular_pencil(L: np.ndarray, M: np.ndarray, a: np.ndarray, b: np.ndarray,
                           label: str = "") -> None:
    """Refuse a pencil whose determinant vanishes for every s.

    A QZ pair with alpha and beta both at rounding level of the pencil is indeterminate, neither a
    finite nor an infinite eigenvalue. Such a pair is only a candidate: a regular pencil near
    singularity can show one, so the sampled rank of L + s M decides. A regular pencil with
    infinite eigenvalues has beta = 0 and alpha != 0, and is not concerned."""
    from ..errors import RankError
    n = a.size
    eps = np.finfo(float).eps
    size = max(float(np.abs(a).max(initial=0.0)), float(np.abs(b).max(initial=0.0)))
    if not n or not np.any((np.abs(a) <= 100 * n * eps * size) & (np.abs(b) <= 100 * n * eps * size)):
        return
    singular, ratio = numerically_singular_pencil(L, M, 10 * n * eps)
    if singular:
        raise RankError(f"pencil L + s M{f' [{label}]' if label else ''} is singular: "
                        f"sigma_min/sigma_max <= {ratio:.1e} at {len(PENCIL_SHIFTS)} independent s",
                        why="its determinant vanishes for every s, so it has no discrete spectrum: "
                            "QZ returns an indeterminate pair alpha = beta = 0, and the other "
                            "pairs depend on rounding",
                        fix="an unknown is undetermined or two equations are dependent: add the "
                            "missing condition or gauge")


@dataclass(frozen=True)
class QZ:
    """Every QZ pair of a balanced dense pencil (:func:`qz`): s = mu alpha / beta in the caller's
    unit. ``right`` and ``left`` are the eigenvectors of the pencil as given (the column and row
    factors undone), None when not computed; ``Le``, ``Me`` the balanced pencil QZ ran on, with
    ``mu``, ``dc``, ``r`` of :func:`balance_pencil`."""

    alpha: np.ndarray
    beta: np.ndarray
    right: np.ndarray | None
    left: np.ndarray | None
    Le: np.ndarray
    Me: np.ndarray
    mu: float
    dc: np.ndarray
    r: np.ndarray


def qz(Ld, Md, *, left: bool = False, vectors: bool = True, free: float = BALANCE_FREE,
       groups=None, base: tuple | None = None) -> QZ:
    """QZ (``scipy.linalg.eig``, homogeneous pairs) of the dense pencil Ld + s Md balanced by
    :func:`balance_pencil` (``free``, ``groups``). ``vectors``: right eigenvectors (and left ones
    with ``left``); without, only the pairs (``scipy.linalg.eigvals``). Nothing is decided here:
    the split is :func:`finite_split`, a singular pencil is refused by :func:`qz_pairs`."""
    Le, Me, mu, dc, r = balance_pencil(Ld, Md, free=free, groups=groups, base=base)
    if not vectors:
        a, b = sl.eigvals(-Le, Me, homogeneous_eigvals=True)
        return QZ(a, b, None, None, Le, Me, mu, dc, r)
    out = sl.eig(-Le, Me, left=left, right=True, homogeneous_eigvals=True)
    (a, b), *vecs = out
    if left:
        VL, VR = vecs
        VL = VL / r            # y^H (L + s M) = 0  <=>  (D^-1 y)^H D (L + s M) = 0, D = 1/r
    else:
        VL, VR = None, vecs[0]
    VR = VR / dc[:, None]      # (L + s M) C^-1 y = 0  <=>  x = C^-1 y
    return QZ(a, b, VR, VL, Le, Me, mu, dc, r)


def qz_pairs(Ld, Md, left, label, groups, base=None):
    """Every QZ pair of the dense pencil, on the pencil balanced by :func:`balance_pencil`:
    (alpha in the caller's unit, beta, right vectors, left vectors or None, mu, dc), with
    s = alpha / beta. A singular pencil is refused (:func:`refuse_singular_pencil`)."""
    q = qz(Ld, Md, left=left, groups=groups, base=base)
    refuse_singular_pencil(q.Le, q.Me, q.alpha, q.beta, label)
    return q.alpha * q.mu, q.beta, q.right, q.left, q.mu, q.dc


def qz_parts(Ld, Md, parts, left, label, groups):
    """Every QZ pair of a block-diagonal pencil, part by part (the eigenvalues of a block-diagonal
    pencil are those of its blocks), in the indexing of the whole pencil: (alpha, beta, right
    vectors, left vectors or None, log lines); None when a part has no M (its determinant is
    constant: the whole-pencil path decides between regular and singular) or when the units of
    the parts lie within SPLIT_SPAN of each other. Only the QZ runs part by part: which pairs are
    infinite is decided afterwards on the whole pencil (:func:`solve_dense`), since the rank of M
    is a property of the whole pencil in one eigenvalue unit (judged part by part, the
    root 1e16 of L = -diag(1, 1e16), M = I was finite in its own part's unit, while the same
    pencil written L = -I, M = diag(1, 1e-16) is numerically singular)."""
    n = Ld.shape[0]
    if any(not Md[np.ix_(r, c)].any() for r, c in parts):
        return None
    sub = []
    for r, c in parts:
        g = None if groups is None else (np.asarray(groups[0])[r], np.asarray(groups[1])[c])
        Lp, Mp = Ld[np.ix_(r, c)], Md[np.ix_(r, c)]
        sub.append((Lp, Mp, g, balance_factors(Lp, Mp, free=1.0, groups=g)[0]))
    units = [u for *_, u in sub]
    if max(units) / max(min(units), np.finfo(float).tiny) <= SPLIT_SPAN:
        return None
    a = np.zeros(n, dtype=complex)
    b = np.zeros(n, dtype=complex)
    VR = np.zeros((n, n), dtype=complex)
    VL = np.zeros((n, n), dtype=complex) if left else None
    log = [f"{len(parts)} decoupled parts (block-diagonal under row and column permutations) "
           f"with eigenvalue units {min(units):.3e} .. {max(units):.3e}, QZ run on each part (more "
           "than SPLIT_SPAN apart: one QZ in a single unit would lose the fast or the slow modes); "
           "the finite/infinite split is decided on the whole pencil"]
    pos = 0
    for i, ((r, c), (Lp, Mp, g, u)) in enumerate(zip(parts, sub, strict=True)):
        ap, bp, vr, vl, mu, _dc = qz_pairs(Lp, Mp, left, label, g)
        k = ap.size
        cols = np.arange(pos, pos + k)
        a[cols], b[cols] = ap, bp
        VR[np.ix_(c, cols)] = vr
        if left:
            VL[np.ix_(r, cols)] = vl
        log.append(f"part {i + 1} ({r.size} rows): eigenvalue unit {u:.3e}"
                   + (f", QZ ran on s / {mu:.3e}" if mu != 1.0 else ""))
        pos += k
    return a, b, VR, VL, log


#: A finite QZ pair whose row-wise backward residual (:func:`row_residual`) exceeds this is
#: refined by Newton on the pencil equilibrated at its own eigenvalue (:func:`refine_pairs`).
REFINE_RESIDUAL = 1e-10
#: At most this many pairs are refined in one solve (each costs one dense factorisation).
REFINE_MAX = 16
#: Newton steps per refined pair.
REFINE_STEPS = 4
#: A refined value that moved more than this fraction of the distance from its QZ value to the
#: nearest other eigenvalue left the basin of the pair QZ meant: the refinement is rejected.
REFINE_BASIN = 0.5


def refine_pairs(Ld, Md, Lf, Mf, muf, dcf, w, V, res):
    """(w, V, residuals, log sentence or ""): the finite pairs whose row residual exceeds
    REFINE_RESIDUAL, refined by Newton on the eigenpair (bordered system, normalisation fixed by
    the QZ vector) on the fully balanced pencil with its rows equilibrated at that eigenvalue.

    QZ is backward stable in the norm of the whole balanced pencil, in one eigenvalue unit (the
    slowest row): an eigenvalue far beyond that unit carries an error of rounding times the ratio
    of the units (review r051s2_adv, C3: a genuine 1e-8 mass row, L = -diag(1, 2, 1e5) V,
    M = diag(1, 1, 1e-8) V, gave 9.9997e12 for 1e13 at t = 1 and 1e12, exact at t = 1e-12). Each
    row equilibrated at the eigenvalue itself (|L_i| + |s| |M_i|) puts the pair in its own unit,
    so Newton restores the digits in every unit. A step is kept only when the row residual
    decreases; pairs QZ resolved (the usual case) are returned bit for bit.

    Newton converges to the eigenpair nearest its start, which is not the one QZ meant when the
    QZ error exceeds the gap to a neighbour (review r052h_adv, 2a: the cluster
    1e13 (1, 1 + 1e-9, 1 + 2e-9) at unit 1e-12 gave two pairs on 1 + 2e-9 and lost 1 + 1e-9; 2b:
    a spurious Orr-Sommerfeld pair jumped onto its neighbour). A refined value is rejected, and
    the QZ pair kept with its own residual, when it moved more than half the distance from its
    QZ value to the nearest other eigenvalue, or when it lands within its uncertainty of another
    eigenvalue (that uncertainty: the larger of its move and n times its row residual times
    |s|). The refinement runs in complex arithmetic (a real QZ vector of a real pencil may
    refine to a complex one). The sentence names the pairs left above REFINE_RESIDUAL (beyond
    REFINE_MAX, or rejected) with their worst residual."""
    over = np.flatnonzero(res > REFINE_RESIDUAL)
    if not over.size:
        return w, V, res, ""
    over = over[np.argsort(-res[over], kind="stable")]
    bad, skipped = over[:REFINE_MAX], over[REFINE_MAX:]
    w_in, V_in = w, V
    w0 = np.asarray(w, dtype=complex)
    w, V, res = w0.copy(), np.asarray(V, dtype=complex).copy(), res.copy()
    n = Lf.shape[0]
    aL = np.abs(Lf).max(axis=1)
    aM = np.abs(Mf).max(axis=1)
    before, done = float(res[bad].max()), []
    new = {}
    for i in bad:
        sig = complex(w[i]) / muf
        y = V[:, i] * dcf
        nrm = float(np.linalg.norm(y))
        if not nrm > 0 or not np.isfinite(sig):
            continue
        c = y / nrm ** 2                                  # c^H y = 1 fixes the scale
        best = (float(res[i]), sig, y)
        for _ in range(REFINE_STEPS):
            d = 1.0 / np.maximum(aL + abs(sig) * aM, np.finfo(float).tiny)
            K = np.zeros((n + 1, n + 1), dtype=complex)
            K[:n, :n] = (Lf + sig * Mf) * d[:, None]
            K[:n, n] = (Mf @ y) * d
            K[n, :n] = c.conj()
            rhs = -np.concatenate([((Lf + sig * Mf) @ y) * d, [c.conj() @ y - 1.0]])
            try:
                step = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            y, sig = y + step[:n], sig + step[n]
            rr = float(row_residual(Lf, Mf, np.array([sig]), y[:, None])[0])
            if rr < best[0]:
                best = (rr, sig, y)
            if abs(step[n]) <= 4 * np.finfo(float).eps * abs(sig):
                break
        if best[0] < res[i]:
            new[int(i)] = best
    # the basin and distinctness checks, against the QZ values and the other refined values
    rejected = []
    final = w0.copy()
    for i, (_rr, sig, _y) in new.items():
        final[i] = sig * muf
    for i, (rr, sig, y) in new.items():
        wi = sig * muf
        move = abs(wi - w0[i])
        others = np.delete(np.arange(w0.size), i)
        if others.size:
            gap = float(np.abs(w0[others] - w0[i]).min())
            unc = max(move, n * rr * abs(wi))
            near = float(np.abs(final[others] - wi).min())
            if move > REFINE_BASIN * gap or near <= unc:
                rejected.append(int(i))
                final[i] = w0[i]
                continue
        x = y / dcf
        res[i] = max(float(backward_residual(Ld, Md, np.array([wi]), x[:, None])[0]), rr)
        w[i], V[:, i] = wi, x * (np.linalg.norm(V[:, i]) / np.linalg.norm(x))
        done.append(int(i))
    parts = []
    if done:
        parts.append(f"{len(done)} eigenvalue(s) refined by Newton on the pencil with its rows "
                     f"equilibrated at the eigenvalue itself (row residual of QZ up to {before:.1e} "
                     f"> REFINE_RESIDUAL = {REFINE_RESIDUAL:g}, after {float(res[done].max()):.1e})")
    if rejected:
        parts.append(f"{len(rejected)} refinement(s) rejected (Newton moved more than half the "
                     "distance to the nearest other eigenvalue, or landed within its uncertainty "
                     "of another eigenvalue: a cluster closer than the QZ error); their QZ values "
                     f"are kept with row residual up to {float(res[rejected].max()):.1e}")
    stuck = [int(i) for i in bad if int(i) not in new]
    if stuck:
        parts.append(f"{len(stuck)} pair(s) above REFINE_RESIDUAL whose Newton refinement did not "
                     f"lower the residual, kept as QZ gives them (row residual up to "
                     f"{float(res[stuck].max()):.1e})")
    if skipped.size:
        parts.append(f"{skipped.size} pair(s) above REFINE_RESIDUAL not refined (REFINE_MAX = "
                     f"{REFINE_MAX}), row residual up to {float(res[skipped].max()):.1e}")
    if not done:
        # nothing changed: the values and vectors as given (bit for bit)
        return w_in, V_in, res, "; ".join(parts)
    return w, V, res, "; ".join(parts)


def _jordan_pairs(Le: np.ndarray, Me: np.ndarray, Md: np.ndarray, rank: int, rank_tol: float) -> int:
    """Number of Jordan blocks of size >= 2 at the infinite eigenvalue of L + s M: d - rank(W^H L N),
    with N (n x d) and W (n x d) the right and left null spaces of M (d = n - rank). A null
    direction x of M with L x in the range of M continues the chain (M y = -L x): that block has
    two infinite eigenvalues, and the pencil d + (this number) in all (blocks of size 3 and more
    are not counted). Counted only when the exact zero rows and columns of M (constraint and tau
    rows, multiplier columns) span its whole numerical null space: W and N are then those rows and
    columns, and W^H L N the block of L where they cross (no factorisation). A null direction that is
    numerically zero only (a mass row at rounding level beside a fast rate, a stiff spectator in the
    unit of the slowest row) is left to the rank and ambiguity rules: there the projection cannot
    tell a chain at infinity from a finite eigenvalue beyond the unit, and counting it removed
    genuine roots of an ODE pencil with M = I. The rank of W^H L N counts its singular values above
    ``rank_tol`` times the norm of ``Le``."""
    return _jordan_count(_null_block(Le, Md, Me.shape[0] - rank), rank_tol)


def _null_block(Le: np.ndarray, Md: np.ndarray, d: int):
    """(block S of ``Le`` where the zero rows and zero columns of M cross, its singular values, the
    norm of ``Le``), or None unless M has exactly ``d`` > 0 of each."""
    zr, zc = np.flatnonzero(~Md.any(axis=1)), np.flatnonzero(~Md.any(axis=0))
    if not (zr.size == d and zc.size == d) or not d:
        return None
    S = Le[np.ix_(zr, zc)]
    return S, sl.svdvals(S), max(norm1(Le), np.finfo(float).tiny)


def _jordan_count(block, rank_tol: float) -> int:
    """The count of :func:`_jordan_pairs` from its null block."""
    if block is None:
        return 0
    S, sv, norm = block
    return S.shape[0] - int(np.count_nonzero(sv > rank_tol * norm))


def _jordan_count_is_clear(block, rank_tol: float) -> bool:
    """Whether :func:`_jordan_count` counts by structure or by rounding. Two conditions on the null
    block S (rows of ``Le`` of largest entry 1): no singular value between ``rank_tol`` and
    JORDAN_CLEAR (times the norm of ``Le``), and no entry that is neither zero (to eps) nor above
    JORDAN_CLEAR. The second one sees a small coefficient of the multiplier in its own constraint,
    div u + epsilon p = 0 with epsilon down to eps: the second root is then finite, near 1/epsilon,
    however small epsilon is beside the rank tolerance."""
    S, sv, norm = block
    s = np.abs(S)
    if np.any((s > np.finfo(float).eps) & (s <= JORDAN_CLEAR)):
        return False
    return not np.any((sv > rank_tol * norm) & (sv <= JORDAN_CLEAR * norm))


def _chain_cosine(Le: np.ndarray, Me: np.ndarray, Md: np.ndarray, block, rank_tol: float) -> float:
    """Whether every Jordan chain at infinity ends at size 2: the smallest cosine between the
    gradients of the constraints and the answer of the unknowns to their multipliers.

    With M = diag(E, 0) (its zero rows and columns last) and L = [[A, G], [H, S]], the null
    directions W, N of S give the chains of size >= 2, and they all end there if and only if
    W^H H E^-1 G N is nonsingular (div u = 0: the pressure moves div du/dt). It is zero along a
    constraint on a position, x' = v, v' = ... - G lambda, H x = 0, whose chain has size 3. The
    rows of W^H H and the columns of E^-1 G N are orthonormalised first, so that neither the scale
    of a constraint, of a multiplier or of an equation, nor a stiff rate in A, enters: 1 when the
    two spaces coincide, 0 when a chain goes on."""
    S = block[0]
    zr, zc = ~Md.any(axis=1), ~Md.any(axis=0)
    U, sv, Vh = sl.svd(S)
    j = S.shape[0] - int(np.count_nonzero(sv > rank_tol * block[2]))
    H = U[:, S.shape[0] - j:].conj().T @ Le[np.ix_(zr, ~zc)]
    E, G = Me[np.ix_(~zr, ~zc)], Le[np.ix_(~zr, zc)] @ Vh[S.shape[0] - j:].conj().T
    if E.shape[0] < j:
        return 0.0
    r = np.abs(E).max(axis=1)
    X = np.linalg.solve(E / r[:, None], G / r[:, None])
    basis = []
    for B in (H.conj().T, X):
        size = np.linalg.norm(B, axis=0)
        if not np.all(np.isfinite(size)) or not np.all(size > 0):
            return 0.0
        basis.append(np.linalg.qr(B / size)[0])
    return float(sl.svdvals(basis[0].conj().T @ basis[1]).min())


def undecided(removed: np.ndarray, info: dict, n_removed: int) -> np.ndarray:
    """The moduli ``removed`` of :func:`finite_split` without the pairs its ``info`` counts as
    settled (infinite by the structure of the pencil): what a caller reports as ambiguous.
    ``n_removed``: how many pairs were removed in all. The moduli are sorted; the settled ones are
    the largest."""
    n_settled = info["infinite_settled"] - (n_removed - removed.size)
    return removed[:removed.size - n_settled] if n_settled > 0 else removed


def finite_split(a: np.ndarray, b: np.ndarray, Le: np.ndarray, Me: np.ndarray,
                 Md: np.ndarray, unit: float = 1.0, info: dict | None = None, unsettled=None):
    """(mask of the finite eigenvalues alpha/beta of the QZ pairs, the sentence for the log, the
    moduli of the pairs removed as infinite on numerical rank alone, the moduli of the pairs kept
    as finite although they are ambiguous).

    A pair is "under the threshold" when beta = 0 exactly, or when |beta| <= INF_TOL |alpha|
    after scaling by ||L|| / ||M|| (rows equilibrated). A regular pencil has at least
    n - rank(M) infinite eigenvalues (more with Jordan blocks at infinity) and none when M is
    nonsingular, so the threshold alone does not decide (earlier versions: L = -diag(1, 1e13),
    M = I lost its exact eigenvalue 1e13 as infinite).

    The numerical rank of M counts the singular values of Me above n eps sigma_max(Me), where Me
    is M with each row divided by the largest entry of that row in L or M (the rows of the pencil
    equilibrated together, as for QZ). D (L + s M) has the eigenvalues of L + s M for every positive
    diagonal D and gives the same Me, so the rank no longer depends on the scale of each equation.
    Two earlier versions did: the rank of M as given
    depended on the scale of each equation, so L = -I, M = diag(1, 1e-17) lost its
    root 1e17 while the same pencil with its second row times 1e17 kept it; the rank of M with each
    row divided by its own largest M entry turned a row of rounding noise
    (1e-17 ||M|| where the exact M has a zero row) into a row of order one. A row of M that is
    below n eps of the L entries of its row is numerically zero in either scaling; the pair it
    removes is reported as ambiguous (a finite eigenvalue that large cannot be told from infinity
    in double precision), with its modulus, in the log and in ``EVPResult.infinite_ambiguous``.
    Pairs with beta = 0, or removed by an exactly zero row or column of M, are infinite.

    With M of full rank every pair with beta != 0 is finite; the pairs under the threshold are
    named in the log. With M singular, a pair is infinite when beta = 0, when it is one of the
    n - rank(M) pairs of smallest |beta| / |alpha| under the threshold, or when its scaled
    |beta| / |alpha| is below n eps (the rank tolerance). The other pairs under the threshold
    (|beta| / |alpha| between n eps and INF_TOL) are kept as finite and named as ambiguous with
    their modulus. When fewer pairs are under the threshold than n - rank(M), the pairs of
    smallest |beta| / |alpha| that the rank says should be infinite are kept and named too.
    n - rank(M) counts the Jordan blocks at infinity, not the infinite eigenvalues: a constraint
    whose multiplier it does not contain (div u = 0 and the pressure, a boundary condition and its
    tau) makes a block of size 2 (:func:`_jordan_pairs`), whose second eigenvalue rounding moves
    to |beta| / |alpha| ~ sqrt(eps), above the threshold. When fewer pairs than n - rank(M) plus
    that number are removed, the pairs of smallest |beta| / |alpha| make up the count, are removed
    and named with their modulus (they are reported as ambiguous with the others), provided the
    next pair is at least JORDAN_GAP times further from infinity; without that gap (genuine fast
    eigenvalues at the same |beta| / |alpha|) none is removed, and every pair the second eigenvalue
    of a perturbed block can reach (|beta| / |alpha| below JORDAN_GAP times sqrt(n eps), or the
    cluster) is kept and named ambiguous (``info["ambiguous_kept"]``, a mask over the pairs).
    ``unit``: the eigenvalue unit of the balanced pencil (alpha / beta times ``unit`` is the
    eigenvalue); the moduli in the sentence and in the returned arrays are in the caller's unit.

    ``info`` (a dict, optional) receives ``nonsingular``: True when M has full numerical rank on
    the equilibrated pencil, so that no pair can be infinite (a caller then keeps
    every root, recomputing those QZ deflated to beta = 0). It also receives
    ``infinite_settled``: how many of the removed pairs are infinite by the exact structure of the
    pencil, not by rounding. These are the null directions that are zero rows or columns of M, and
    the second eigenvalues of the size-2 Jordan blocks at infinity when two things are clear: the
    count of those blocks (:func:`_jordan_count_is_clear`), and which pairs they are (every pair
    removed is at rounding level, or every pair kept is out of reach of such a block). The other
    removed pairs are ambiguous.

    ``unsettled``: mask of rows that count as zero rows in the rank of M
    (:func:`unsettled_mass_rows`). Their roots are ambiguous: removed below the threshold on
    |beta| / |alpha|, kept and marked above it."""
    n = a.size
    eps = np.finfo(float).eps
    scale = max(norm1(Le), 1e-300) / max(norm1(Me), 1e-300)
    ratio = np.abs(b) * scale / np.maximum(np.abs(a), np.finfo(float).tiny)
    under = (b == 0) | (np.abs(b) * scale <= INF_TOL * np.abs(a))
    unsettled = np.zeros(n, bool) if unsettled is None else np.asarray(unsettled, bool)
    if unsettled.any():
        Me = np.where(unsettled[:, None], 0.0, Me)
    sv = sl.svdvals(Me) if n else np.zeros(0)
    rank_tol = n * eps
    rank = int(np.count_nonzero(sv > rank_tol * sv[0])) if n and sv[0] > 0 else 0
    deficiency = n - rank
    # null directions of M that are exact: zero rows or zero columns of M as given
    structural = max(int(np.count_nonzero(~Md.any(axis=1))), int(np.count_nonzero(~Md.any(axis=0)))) if n else 0
    rule = (f"|beta| <= {INF_TOL:.1e} |alpha| after scaling by ||L||/||M||, rows equilibrated; "
            f"M has numerical rank {rank} of {n} (singular values of M with the rows of the pencil "
            "equilibrated, above n eps sigma_max)")
    if unsettled.any():
        rule += (f"; {int(unsettled.sum())} row(s) of M counted as zero: more than 1/UNIT_FLOOR "
                 "faster than their equation, with a mass at rounding level in the unit of the slowest row")
    none = np.zeros(0)
    if info is not None:
        info["nonsingular"] = deficiency == 0
        info["infinite_settled"] = 0
    if deficiency == 0:
        infinite = b == 0
        kept = under & ~infinite
        note = (f"{int(infinite.sum())} infinite eigenvalue(s) removed (beta = 0); M is "
                f"nonsingular ({rule}), so no other pair is infinite"
                + (f": {int(kept.sum())} pair(s) under the threshold kept as finite eigenvalues "
                   f"(|sigma| >= {unit * np.abs(a[kept] / b[kept]).min():.3e})" if kept.any() else ""))
        # beta = 0 with M nonsingular is a contradiction, not a proof: QZ deflated a pair whose
        # finite eigenvalue lies beyond the range of this unit (review r051s2_adv, B: four fast
        # modes, one unstable, were dropped with nothing reported). Named, and reported in the
        # ambiguous array with an unknown (infinite) modulus, so an unstable count is never
        # presented as exact
        amb_inf = np.full(int(infinite.sum()), np.inf) if infinite.any() else none
        if infinite.any():
            note += (f"; {int(infinite.sum())} of them with beta = 0 although M is nonsingular: "
                     "ambiguous (a finite eigenvalue beyond what QZ resolves in this unit cannot "
                     "be told from an infinite one; EVPResult.infinite_ambiguous)")
        return ~infinite, note, amb_inf, none
    order = np.argsort(np.where(under, ratio, np.inf), kind="stable")
    by_rank = np.zeros(n, bool)
    by_rank[order[:min(deficiency, int(under.sum()))]] = True
    infinite = (b == 0) | by_rank | (under & (ratio <= rank_tol))
    # Jordan blocks of size 2 at infinity (a constraint whose multiplier does not enter it: div u
    # = 0 with the pressure, a boundary condition with its tau): each holds a second infinite
    # eigenvalue that rounding moves to |beta| / |alpha| ~ sqrt(eps), above the threshold. They
    # were kept as finite eigenvalues 1e8..1e13 whenever QZ did not deflate them to beta = 0
    # (expert pipe at N = 40..80)
    null_block = _null_block(Le, Md, deficiency)
    jordan = _jordan_count(null_block, rank_tol)
    by_jordan = np.zeros(n, bool)
    jordan_amb = np.zeros(n, bool)
    extra = deficiency + jordan - int(infinite.sum())
    if jordan and extra > 0:
        cand = np.argsort(np.where(infinite, np.inf, ratio), kind="stable")
        cand = cand[~infinite[cand]]
        last = ratio[cand[extra - 1]] if cand.size >= extra else np.inf
        nxt = ratio[cand[extra]] if cand.size > extra else np.inf
        if cand.size >= extra and nxt >= JORDAN_GAP * last:
            by_jordan[cand[:extra]] = True
            infinite = infinite | by_jordan
        else:
            # no gap between the pairs the count would remove and the genuine spectrum (fast
            # genuine modes at the same |beta|/|alpha|, review p53_adv B2: Stokes regime, the rule
            # removed a genuine -1.35e12 and kept the spurious partner): none is removed, every
            # pair of that cluster is kept and named ambiguous. The undeflated partner need not be
            # the pair of smallest ratio (expert pipe, Re = 1e-4, N = 128: the partner +1.67e11 sits
            # beyond the genuine -4.3e12): the cluster reaches the band a perturbed size-2 block
            # can reach, |beta|/|alpha| up to sqrt(n eps), with the same margin
            reach = JORDAN_GAP * max(last if np.isfinite(last) else 0.0, np.sqrt(rank_tol))
            jordan_amb[cand[ratio[cand] < reach]] = True
    # a chain that goes on (a constraint on a position, x' = v, v' = ... - G lambda, H x = 0) holds
    # infinite eigenvalues beyond the two counted here: rounding moves those of a chain of size 3 to
    # |beta|/|alpha| ~ (n eps)^(1/3), with either sign of the real part
    cosine = _chain_cosine(Le, Me, Md, null_block, rank_tol) if jordan else 1.0
    goes_on = cosine <= CHAIN_CLEAR
    if info is not None:
        info["chains_open"] = goes_on
    blocks = 0                       # second eigenvalues of Jordan blocks settled as infinite
    if jordan and not goes_on and not jordan_amb.any():
        reach = JORDAN_GAP * np.sqrt(rank_tol / cosine)
        # which pairs they are is clear too when every one removed is at rounding level (none
        # is left among the kept), or when the kept pairs are out of reach of such a block
        which = not np.any(ratio[infinite] > rank_tol) or not np.any(ratio[~infinite] <= reach)
        if which and _jordan_count_is_clear(null_block, rank_tol):
            blocks = min(jordan, int(infinite.sum()) - structural)
    if info is not None:
        info["infinite_settled"] = min(structural + blocks, int(infinite.sum()))
    note = f"{int(infinite.sum())} infinite eigenvalue(s) removed ({rule})"
    if by_jordan.any():
        jsz = unit * np.abs(a[by_jordan] / b[by_jordan])
        note += (f"; M has {jordan} Jordan block(s) of size 2 at infinity (constraints whose "
                 f"multiplier they do not contain), {deficiency + jordan} infinite eigenvalues in all: "
                 f"{int(by_jordan.sum())} pair(s) that QZ did not deflate (modulus {jsz.min():.3e} "
                 f".. {jsz.max():.3e}: the second eigenvalue of such a block, moved by rounding to "
                 f"|beta|/|alpha| ~ sqrt(eps), at least JORDAN_GAP = {JORDAN_GAP:g} times below every "
                 "other pair) removed as infinite")
    # pairs removed on numerical rank alone: beyond the exact null directions (zero rows or columns
    # of M). A pair with beta = 0 exactly counts too when no exact null direction accounts for it:
    # QZ deflates beta to 0 for a finite eigenvalue far beyond the unit (J = diag(c, 1 + c, 1e8 + c)
    # V, M = V at c = 1e-12 removed 1e8 with nothing reported: review r051s2_adv, C1);
    # its modulus is then unknown (inf)
    soft = infinite
    n_soft = max(0, int(infinite.sum()) - structural)
    amb_inf = none
    if n_soft:
        idx = np.nonzero(soft)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            mod = np.where(b[idx] != 0, np.abs(a[idx] / np.where(b[idx] != 0, b[idx], 1.0)), np.inf)
        # an exact zero row gives beta at rounding level (the largest moduli): the smallest moduli
        # are the ones only the numerical rank removed
        order_ = np.argsort(mod, kind="stable")[:n_soft]
        amb_inf = unit * np.sort(mod[order_])
    if blocks > 0:
        note += (f"; {blocks} of them the second eigenvalue of a size-2 Jordan block at infinity "
                 "(a constraint without its multiplier): infinite by the structure of the equations")
    n_soft -= max(blocks, 0)
    if n_soft > 0:
        amb_ = amb_inf[:n_soft]
        note += (f"; {n_soft} of them removed on numerical rank alone (M has {deficiency} "
                 f"direction(s) below n eps, {structural} exact zero row(s)/column(s)): ambiguous, "
                 "a finite eigenvalue of modulus "
                 f"{amb_.min():.3e} .. {amb_.max():.3e} cannot be told from an infinite one "
                 "in double precision (EVPResult.infinite_ambiguous)")
    amb = np.nonzero(under & ~infinite)[0]
    kept = none
    if amb.size:
        sizes = unit * np.abs(a[amb] / b[amb])
        kept = np.sort(sizes)
        note += (f"; {amb.size} pair(s) under the threshold beyond n - rank(M) = {deficiency}, with "
                 f"|beta|/|alpha| above n eps = {rank_tol:.1e}, are ambiguous (finite eigenvalues, "
                 "or a Jordan block at infinity) and are kept as finite eigenvalues of modulus "
                 f"{sizes.min():.3e} .. {sizes.max():.3e}")
    short = deficiency - int(under.sum())
    rest = np.zeros(0, int)
    if short > 0:
        rest = np.argsort(np.where(infinite, np.inf, ratio), kind="stable")[:short]
        rest = rest[~infinite[rest]]
        if rest.size:
            sizes = unit * np.abs(a[rest] / b[rest])
            kept = np.sort(np.concatenate([kept, sizes]))
            note += (f"; M has {deficiency} null direction(s) but only {int(under.sum())} pair(s) "
                     f"are under the threshold: the {rest.size} pair(s) of smallest |beta|/|alpha| "
                     f"(modulus {sizes.min():.3e} .. {sizes.max():.3e}) are ambiguous and kept as "
                     "finite eigenvalues")
    if jordan_amb.any():
        sizes = unit * np.abs(a[jordan_amb] / b[jordan_amb])
        kept = np.sort(np.concatenate([kept, sizes]))
        note += (f"; M has {jordan} Jordan block(s) of size 2 at infinity, {deficiency + jordan} "
                 f"infinite eigenvalues in all, {extra} of them not deflated by QZ; no gap of "
                 f"JORDAN_GAP = {JORDAN_GAP:g} in |beta|/|alpha| separates them from genuine "
                 f"eigenvalues: {int(jordan_amb.sum())} pair(s) of modulus {sizes.min():.3e} .. "
                 f"{sizes.max():.3e} are ambiguous (finite or infinite cannot be told) and are kept, "
                 f"{extra} of them infinite")
    chain_amb = np.zeros(n, bool)
    if goes_on:
        chain_amb = ~infinite & ~under & ~jordan_amb & (ratio <= JORDAN_GAP * rank_tol ** (1 / 3))
        chain_amb[rest] = False
        note += ("; the constraints of M's zero rows are not proved to end at Jordan blocks of size 2 "
                 f"(cosine {cosine:.1e}, CHAIN_CLEAR = {CHAIN_CLEAR:g}: a constraint on a position, or "
                 "close to one): the number of infinite eigenvalues is not established")
        if chain_amb.any():
            sizes = unit * np.abs(a[chain_amb] / b[chain_amb])
            kept = np.sort(np.concatenate([kept, sizes]))
            note += (f", and {int(chain_amb.sum())} more pair(s) of modulus {sizes.min():.3e} .. "
                     f"{sizes.max():.3e}, within reach of a block of size 3, are ambiguous and kept")
    if info is not None:
        # every kept pair whose finite/infinite status the split could not settle
        amb_mask = jordan_amb | chain_amb | (under & ~infinite)
        if short > 0 and rest.size:
            amb_mask[rest] = True
        info["ambiguous_kept"] = amb_mask
    return ~infinite, note, amb_inf, kept
