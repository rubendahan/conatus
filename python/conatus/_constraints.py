"""State constraints of algebraic rows C = [C_s, C_o] (state columns / other columns).

A state s is admissible when some value of the other unknowns (pressure, taus, gauges, auxiliary
scalars) satisfies C_s s + C_o o = 0, i.e. when N^H C_s s = 0 with N an orthonormal basis of the
left null space of C_o. One definition for the package (0.5.0 review):
``growth.periodic.PeriodicOperator.admissible_basis``, ``adjoint.nlop.AdmissibleProjector``,
``adjoint.sphere_energy.SphereAdmissibleProjector`` and

Until 0.5.0 the first three formed C_s - Q_o Q_o^H C_s and ranked it relative to its own largest
singular value. When C_o has full row rank that matrix is zero up to rounding, and its rounding
residue was ranked as a constraint: an equivalent auxiliary formulation (``u+p+q=0, 2u+q=0``
instead of ``u+p=0, 2u+q=0``) deleted an unstable Floquet multiplier. Here the left null space is
taken from a full SVD of C_o (a full-row-rank C_o has none, so it imposes no state constraint) and
every rank is decided relative to the original (row-equilibrated) blocks, not to the projected
residue. Rows are scaled to unit norm first and the columns of C_o likewise, so that scaling a row
or an auxiliary unknown does not change the decision.

That was not enough for an auxiliary unknown with a large coefficient: the row ``b div(u) + c tau`` of
unit norm holds ``u`` with a coefficient of order ``b / c``, and so does the combination of two such rows
without ``tau``, an exact constraint whatever ``c``, which fell below the tolerance for a large ``c``. The
rank of C_o is read with the scale of each auxiliary unknown taken beside the state (:func:`_equilibrated`), and the
constraints are formed with it in units of the size that a state of size 1 gives it (:func:`_in_state_units`). A row then counts by the
size of its terms, in any unit of an equation or of an auxiliary unknown, and what rounding leaves of a
combination of rows is of order eps times the rows. A rank that is not clear is refused (:func:`rank_against`),
never decided in silence.
"""
from __future__ import annotations

import warnings

import numpy as np

from .errors import CorrectnessWarning, RankError, require_finite

__all__ = ["eliminate_other_columns", "rank_against", "CONSTRAINT_RANK_TOL", "CONSTRAINT_ROUNDING"]

#: Relative rank tolerance of the state constraints where no ``rank_tol`` is passed (the
#: rounding. The default ``rank_tol`` of the general periodic operator.
CONSTRAINT_RANK_TOL = 1e-10
#: What rounding can leave of a constraint that does not exist, relative to the terms of the rows it comes from.
#: A singular value between this and the rank tolerance is refused.
CONSTRAINT_ROUNDING = 1e-13
#: Rounds of row and column scaling before the sizes of the auxiliary unknowns are read: at least, and at most.
EQUILIBRATION_PASSES, EQUILIBRATION_LIMIT = 5, 10000
#: The scaling has settled when no entry below EQUILIBRATION_SMALL (columns of unit norm) grows in a round by more than the
#: factor 1 + EQUILIBRATION_GROWTH / n, n unknowns. n unknowns held by n - 1 rows grow by sqrt(n / (n - 1)) = 1 + 1 / 2n
#: until a small coefficient holds them; an entry above EQUILIBRATION_SMALL has no more than that factor to gain.
EQUILIBRATION_GROWTH, EQUILIBRATION_SMALL = 0.25, 0.1
#: An equation with a small state part, left out as rounding, is told only when it has at least this weight in what is
#: left out and at least this part of it is new beside the constraints kept.
LOST_PART = 1e-3


def _unit_rows(C: np.ndarray) -> np.ndarray:
    """Row scaling D of the algebraic rows (D C has unit rows; zero rows kept)."""
    top = np.max(np.abs(C), axis=1, initial=0.0)                # divided out first: squares underflow below 1e-160
    top = np.where(top > 0, top, 1.0)
    nr = np.linalg.norm(C / top[:, None], axis=1)
    return np.where(nr > 0, 1.0 / np.where(nr > 0, nr, 1.0) / top, 1.0)


def _without_strays(Co: np.ndarray, equations: np.ndarray | None) -> np.ndarray:
    """``Co`` without what the rounding of the assembly leaves in rows where an unknown has no term.

    A tau with the coefficient 1e8 in one row of an equation has entries of 1e-8 in its other rows, and beside a state
    part of 1e-12 they pass for coefficients. Taken out: an entry below CONSTRAINT_ROUNDING of the largest one of the same
    unknown in the same equation (``equations``: a label per row, one per component of an equation). The factor of the
    equation and the unit of the unknown multiply both, so they cannot change the choice. An entry is never compared with
    another equation, whose factor is free: without labels nothing is taken out."""
    if equations is None or Co.size == 0:
        return Co
    A, out = np.abs(Co), Co.copy()
    for e in np.unique(equations):
        rows = np.nonzero(equations == e)[0]
        out[rows] = np.where(A[rows] < CONSTRAINT_ROUNDING * A[rows].max(axis=0), 0.0, Co[rows])
    return out


def _hides_a_coefficient(E: np.ndarray, rank_tol: float) -> bool:
    """Whether the rank of ``E`` (unit rows with the state) at ``rank_tol`` may be short only because a coefficient is small.

    In a combination of columns that really vanishes, the terms cancel in every row. A row whose terms are small and do not
    cancel (kap p alone) holds that combination; no unit and no factor of an equation changes this."""
    E = _unit_columns(E)
    s, Vh = np.linalg.svd(E, full_matrices=True)[1:]
    r = int(np.sum(s > rank_tol * s[0]))
    x = Vh[r:].conj().T
    # what rounding leaves in x: the error of E over the smallest singular value kept
    noise = max(CONSTRAINT_ROUNDING, 4 * max(E.shape) * float(np.finfo(float).eps) * float(s[0] / s[r - 1]))
    cancels = np.sqrt(CONSTRAINT_ROUNDING)
    terms = np.abs(E) @ np.abs(x)
    counts = np.abs(E) @ np.where(np.abs(x) > noise, np.abs(x), 0.0) > cancels * terms
    return bool(np.any(counts & (np.abs(E @ x) > cancels * terms)))


def _equilibrated(S: np.ndarray, Co: np.ndarray, rank_tol: float, names=None) -> np.ndarray:
    """The columns of ``Co`` scaled so that they are of unit norm where the rows of [S, Co] are, whatever the units.

    The scale of an unknown is read in the rows that hold the state: a row such as psi = 0 holds in any unit of psi, and
    with it the column would stay at 1 while the terms of psi beside the state are 1e-12. An unknown that no such row
    holds is measured in all of them.

    EQUILIBRATION_PASSES rounds, and no more when the columns are then independent or really dependent: no scaling
    changes that, and there may be no limit to reach (a streamfunction with walls: the scales grow for ever and the
    state is lost beside them). Otherwise a small coefficient is the only one of its row and may take many rounds to
    show (v = kap p at a wall; n unknowns in n - 1 full rows): stopped before, the rank follows the factors of the
    equations. The rounds go on until the columns are clearly independent or the scaling has settled; RankError when
    neither happens."""
    held = np.any(S != 0, axis=1)[:, None] & (Co != 0)
    held = np.where(held.any(axis=0), held, True)
    O = Co / np.where(Co.any(axis=0), np.max(np.abs(Co) * held, axis=0), 1.0)
    growth = 1 + EQUILIBRATION_GROWTH / max(1, int(np.sum(Co.any(axis=0))))
    old, look = None, EQUILIBRATION_PASSES
    for k in range(EQUILIBRATION_LIMIT):
        E = _unit_rows(np.hstack([S, O]))[:, None] * O
        if k >= EQUILIBRATION_PASSES:
            size = np.abs(E)
            size = size / np.maximum(np.linalg.norm(size, axis=0), np.finfo(float).tiny)
            if k == look:
                if not _hides_a_coefficient(E, rank_tol if old is None else np.sqrt(rank_tol)):
                    return O
                look *= 2
            grows = np.zeros(1, bool) if old is None else (
                (old > 0) & (old < EQUILIBRATION_SMALL) & (size > growth * old))
            if old is not None and not grows.any():
                return O
            old = size
        c = np.linalg.norm(E * held, axis=0)
        O = O / np.where(c > 0, c, 1.0)
    what = _names_of(np.where(grows, 1.0, 0.0), names, "the other unknowns")
    raise RankError(f"the state constraints cannot be formed: the sizes of {what} in the equations without a time "
                    f"derivative do not settle in {EQUILIBRATION_LIMIT} rounds of scaling",
                    why="the coefficients of these equations are spread over too many orders of magnitude",
                    fix=f"write these equations with coefficients of similar size, or substitute {what} by hand")


def _in_state_units(S: np.ndarray, O: np.ndarray, rank_tol: float) -> np.ndarray:
    """The columns of ``O`` (:func:`_equilibrated`), each times the size that a state of size 1 gives its unknown (least
    squares over the rows ``S s + O o = 0``); an unknown that the state leaves at zero keeps its column."""
    D = _unit_rows(np.hstack([S, O]))[:, None]
    c = np.linalg.norm(D * O, axis=0)
    c = np.where(c > 0, c, 1.0)
    size = np.linalg.norm(np.linalg.pinv(D * O / c, rcond=rank_tol) @ (D * S), axis=1) / c
    return O * np.where(size > 0, size, 1.0)


def _unit_columns(O: np.ndarray) -> np.ndarray:
    """The non-zero columns of ``O``, each divided by its norm."""
    cn = np.linalg.norm(O, axis=0)
    return O[:, cn > 0] / cn[cn > 0]


def eliminate_other_columns(Cs: np.ndarray, Co: np.ndarray, rank_tol: float, right: np.ndarray | None = None,
                            names: tuple | None = None, equations: np.ndarray | None = None):
    """``(K, ref, rank_o)``: the state constraints ``K s = 0`` and the scale to rank them against.

    ``K = N^H D C_s R`` with N an orthonormal basis of the left null space of D C_o (its rank decided at
    ``rank_tol`` times the largest singular value, rows and columns of unit norm), D the unit-row scaling of
    [C_s R, C_o] with C_o in the units of :func:`_in_state_units`, and R = ``right`` (a change of state
    coordinates, identity when None). ``ref = ||D C_s R||_2``: the caller keeps the singular values of K above
    ``rank_tol * ref`` (never relative to ||K||, which is pure rounding when every row is solved by the other
    unknowns). ``rank_o``: rank of C_o. ``names``: the unknown of each column of C_s and of C_o, for the messages;
    ``equations``: a label per row for :func:`_without_strays`.
    RankError when a rank is not clear, CorrectnessWarning when an equation is left out (:func:`_judge`)."""
    Cs = np.asarray(Cs)
    Co = np.asarray(Co)
    ncol = Cs.shape[1] if right is None else right.shape[1]
    if Cs.shape[0] == 0:
        return np.zeros((0, ncol), dtype=Cs.dtype), 0.0, 0
    for C, name in ((Cs, "the state"), (Co, "the other unknowns")):
        require_finite(C, f"state constraints: coefficients of {name} in the algebraic equations",
                       cause="a parameter or a given function is not finite, or a coefficient overflows")
    S = Cs if right is None else Cs @ right
    if Co.size == 0 or not np.any(Co != 0):
        S = _unit_rows(S)[:, None] * S                  # not the rows of Cs: R has the unit of an energy
        return S, float(np.linalg.norm(S, 2)) if S.size else 0.0, 0
    Co = _without_strays(Co, equations)
    O = _equilibrated(S, Co, rank_tol, None if names is None else names[1])
    so = np.linalg.svd(_unit_columns(_unit_rows(np.hstack([S, O]))[:, None] * O), compute_uv=False)
    r = rank_against(so, float(so[0]), rank_tol, "the other unknowns of the algebraic equations")
    O = _in_state_units(S, O, rank_tol)
    D = _unit_rows(np.hstack([S, O]))[:, None]
    S = D * S
    N = np.linalg.svd(_unit_columns(D * O), full_matrices=True)[0][:, r:]
    K, ref = N.conj().T @ S, float(np.linalg.norm(S, 2)) if S.size else 0.0
    if K.size and ref > 0:
        _judge(K, N, S, ref, rank_tol, D * Cs, Co, names)
    return K, ref, r


def _names_of(C: np.ndarray, names, what: str) -> str:
    """The unknowns with a coefficient in ``C`` that counts beside the largest one."""
    size = np.max(np.abs(C), axis=0, initial=0.0)
    found = [] if names is None else sorted({str(names[j]) for j in np.nonzero(size > LOST_PART * size.max(initial=0.0))[0]})
    return ", ".join(found[:4]) + (", ..." if len(found) > 4 else "") if found else what


def _judge(K, N, S, ref, rank_tol, Cs, Co, names) -> None:
    """Refuses a constraint that cannot be told from rounding, and says which equation is left out as rounding.

    Below rounding the size of what is left says nothing: 1e-15 is the rounding of an exact zero, or a coefficient.
    The equations tell: terms of order one that cancel leave rounding, a row whose own state part is that small and
    not zero was written so (``S``: rows whose terms are of order one)."""
    rounding = max(CONSTRAINT_ROUNDING, 4 * min(K.shape) * float(np.finfo(float).eps))
    size = np.where(np.any(S != 0, axis=1), 1.0 / _unit_rows(S), 0.0)
    small = (size > 0) & (size <= rank_tol)
    s = np.linalg.svd(K, compute_uv=False)
    unclear = (s <= rank_tol * ref) & (s > rounding * ref)
    if not unclear.any() and not small.any():
        return
    U, s, Vh = np.linalg.svd(K, full_matrices=True)
    s = np.concatenate([s, np.zeros(U.shape[1] - s.size)])
    state, others = (None, None) if names is None else names
    fix = ("substitute these unknowns by hand, so that the constraint is an equation for the state alone; or measure the "
           "state in units in which its terms are of the size of the others")
    unclear = np.nonzero((s <= rank_tol * ref) & (s > rounding * ref))[0]
    if unclear.size:
        y = N @ U[:, unclear[0]]
        rows = np.abs(y) > LOST_PART * np.abs(y).max()
        raise RankError(
            f"a constraint on {_names_of(y.conj()[None] @ Cs, state, 'the state')} is not clear: once "
            f"{_names_of(Co[rows], others, 'the other unknowns')} are eliminated from {int(rows.sum())} equations without a "
            f"time derivative, {s[unclear[0]] / ref:.1e} of their terms is left, between rounding ({rounding:.1e}) and "
            f"rank_tol = {rank_tol:g}", why="counting it as zero would drop a constraint without a word", fix=fix)
    kept, lost = Vh[:int(np.sum(s > rank_tol * ref))], N @ U[:, s <= rounding * ref]
    # what the small rows add to the combinations left out, beyond the constraints kept; two such rows can cancel too
    top = np.max(size, where=small, initial=0.0) or 1.0         # divided out: the squares underflow below 1e-160
    left = lost[small].conj().T @ (S[small] / top)
    left = left - (left @ kept.conj().T) @ kept
    weight = np.where(small, size / top, 0.0) * np.linalg.norm(lost, axis=1)
    if np.linalg.norm(left) > LOST_PART * np.linalg.norm(weight) and np.linalg.norm(lost[small]) > LOST_PART:
        i = int(np.argmax(weight))
        warnings.warn(
            f"a constraint on the state is left out: in an equation without a time derivative the terms of "
            f"{_names_of(Cs[i:i + 1], state, 'the state')} are {size[i]:.1e} of those of "
            f"{_names_of(Co[i:i + 1], others, 'the other unknowns')}, and what they impose once these are eliminated is "
            f"below rounding ({rounding:.1e}). The initial states are not held to it. Fix: {fix}.",
            CorrectnessWarning, stacklevel=3)


def rank_against(s: np.ndarray, ref: float, rank_tol: float, what: str = "the state constraints") -> int:
    """Number of singular values ``s`` above ``rank_tol * ref`` (0 when ref is 0). RankError when one is
    below that and above rounding (:data:`CONSTRAINT_ROUNDING`): the rank would follow the tolerance."""
    if ref <= 0 or s.size == 0:
        return 0
    rounding = max(CONSTRAINT_ROUNDING, 4 * s.size * float(np.finfo(float).eps))
    unclear = s[(s <= rank_tol * ref) & (s > rounding * ref)]
    if unclear.size:
        raise RankError(f"the rank of {what} is not clear: {unclear.size} relative singular value(s) between "
                        f"rounding ({rounding:.1e}) and rank_tol = {rank_tol:g}, the largest {unclear.max() / ref:.1e}",
                        why="counting them as zero would drop constraints without a word",
                        fix="choose units of order 1, or give rank_tol where the function takes it")
    return int(np.sum(s > rank_tol * ref))
