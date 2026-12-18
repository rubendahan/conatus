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
"""
from __future__ import annotations

import numpy as np

__all__ = ["eliminate_other_columns", "rank_against", "CONSTRAINT_RANK_TOL"]

#: Relative rank tolerance of the state constraints where no ``rank_tol`` is passed (the
#: rounding. The default ``rank_tol`` of the general periodic operator.
CONSTRAINT_RANK_TOL = 1e-10


def _unit_rows(C: np.ndarray) -> np.ndarray:
    """Row scaling D of the algebraic rows (D C has unit rows; zero rows kept)."""
    nr = np.linalg.norm(C, axis=1) if C.size else np.zeros(C.shape[0])
    return np.where(nr > 0, 1.0 / np.where(nr > 0, nr, 1.0), 1.0)


def eliminate_other_columns(Cs: np.ndarray, Co: np.ndarray, rank_tol: float,
                            right: np.ndarray | None = None):
    """``(K, ref, rank_o)``: the state constraints ``K s = 0`` and the scale to rank them against.

    ``K = N^H D C_s R`` with D the unit-row scaling of [C_s, C_o], N an orthonormal basis of the
    left null space of D C_o (rank of the column-equilibrated D C_o decided at
    ``rank_tol`` times its largest singular value), and R = ``right`` (a change of state
    coordinates, identity when None). ``ref = ||D C_s R||_2``: the caller keeps the singular values
    of K above ``rank_tol * ref`` (never relative to ||K||, which is pure rounding when every row
    is solved by the other unknowns). ``rank_o``: rank of C_o."""
    Cs = np.asarray(Cs)
    Co = np.asarray(Co)
    nr = Cs.shape[0]
    if nr == 0:
        ncol = Cs.shape[1] if right is None else right.shape[1]
        return np.zeros((0, ncol), dtype=Cs.dtype), 0.0, 0
    D = _unit_rows(np.hstack([Cs, Co]) if Co.size else Cs)
    S = D[:, None] * Cs
    if right is not None:
        S = S @ right
    ref = float(np.linalg.norm(S, 2)) if S.size else 0.0
    if Co.size == 0 or not np.any(Co != 0):
        return S, ref, 0
    O = D[:, None] * Co
    cn = np.linalg.norm(O, axis=0)
    O = O[:, cn > 0] / cn[cn > 0]
    U, so, _ = np.linalg.svd(O, full_matrices=True)
    r = int(np.sum(so > rank_tol * so[0])) if so.size and so[0] > 0 else 0
    N = U[:, r:]
    return N.conj().T @ S, ref, r


def rank_against(s: np.ndarray, ref: float, rank_tol: float) -> int:
    """Number of singular values ``s`` above ``rank_tol * ref`` (0 when ref is 0)."""
    if ref <= 0 or s.size == 0:
        return 0
    return int(np.sum(s > rank_tol * ref))
