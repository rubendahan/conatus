"""Matrix kernel of the descriptor path: :func:`reduce_pencil`, the generator Ã on the
admissible states of a pencil M x' + L x = 0 in energy-orthonormal coordinates (ordered QZ, no
eigenvectors; see ``statespace.py``).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from ..errors import OptionError, SpectralError
from ..solvers.evp import refuse_singular_pencil

__all__ = ["reduce_pencil"]


def reduce_pencil(M: np.ndarray, L: np.ndarray, cols: np.ndarray, F: np.ndarray, *,
                  infinite_tol: float):
    """(Ã, to_state, n_infinite, gap, cond R_e): see ``statespace.state_space``.

    The pencil is put in units where every state column has the energy weight of one (the column
    norms of ``F``), then balanced as in ``solve_dense`` (``balance_pencil``: rows, lift and
    multiplier columns, the eigenvalue unit mu). The finite/infinite split is the rule of
    ``solve_dense`` (``_finite_eigenvalues``: numerical rank of M on the balanced pencil). Before
    0.5.1 the split was |beta| > infinite_tol |alpha| on the pencil divided by its largest entry,
    an absolute bound on |s|: the finite eigenvalue 1e12 of (L, M) = (diag(-1, 1), diag(1e-12, 1))
    and four of the eight finite eigenvalues of a two-rate system with M = I were removed as
    infinite (cleanliness audit 11/11; GPT numerical review GL14: gain 0.99998 for
    e^2), and the gap test accepted a split between two finite clusters. ``infinite_tol``
    (|beta| <= infinite_tol |alpha| in the eigenvalue unit mu) is kept as a declared check: a pair
    it would classify differently from the rank rule is warned, never removed. The sort
    threshold of the ordered QZ is put in the middle of the gap between the two groups."""
    import math
    import numbers
    # a finite number (review of the inputs audit: text was a bare TypeError of the
    # comparison, True was read as 1)
    if isinstance(infinite_tol, (bool, np.bool_)) or not isinstance(infinite_tol, numbers.Real) \
            or not math.isfinite(float(infinite_tol)):
        raise OptionError(f"infinite_tol={infinite_tol!r} must be a finite number > 0",
                          fix="infinite_tol=1e-10, for example (compared with the finite/infinite "
                              "split of the QZ pairs, a disagreement is warned)")
    infinite_tol = float(infinite_tol)
    if not infinite_tol > 0:
        raise OptionError("infinite_tol must be > 0 (mandatory: it is compared with the "
                          "finite/infinite split of the QZ pairs)")
    from ..solvers.evp import _finite_eigenvalues, balance_pencil
    cols = np.asarray(cols, dtype=int)
    Ld, Md = np.array(L, dtype=complex), np.array(M, dtype=complex)
    n = Ld.shape[0]
    if n == 0 or cols.size == 0:
        raise SpectralError("state space: empty pencil or no state column",
                            fix="the descriptor must have at least one prognostic unknown")
    # the unit of each state column from the energy (a variable in SI units next to
    # O(1) ones). x_s = y_s / e: every state column of y has energy weight one
    e = np.linalg.norm(np.asarray(F), axis=0)
    if not (np.all(np.isfinite(e)) and np.all(e > 0)):
        raise SpectralError("state space: the energy factor has a zero or non-finite column",
                            fix="every state unknown needs a positive energy weight")
    Ld[:, cols] /= e
    Md[:, cols] /= e
    Le, Me, mu, dc, _r = balance_pencil(Ld, Md, free=1.0)
    ab = sla.eigvals(-Le, Me, homogeneous_eigvals=True)
    a0, b0 = ab[0], ab[1]
    refuse_singular_pencil(Le, Me, a0, b0)
    fin0, split_note, _amb_r, _amb_k = _finite_eigenvalues(a0, b0, Le, Me, Md, unit=mu)
    k = int(fin0.sum())
    if k == 0:
        raise SpectralError("state space: no finite eigenvalue (" + split_note + ")",
                            fix="check that the time derivatives reach the state columns (M)")
    tiny = np.finfo(float).tiny
    ratio = np.abs(b0) / np.maximum(np.abs(a0), tiny)      # |beta| / |alpha| = 1 / |sigma|
    r_fin = float(ratio[fin0].min())
    r_inf = float(ratio[~fin0].max()) if (~fin0).any() else 0.0
    gap = r_fin / r_inf if r_inf > 0 else np.inf
    if gap < 1e4:
        raise SpectralError(f"finite/infinite split not clean: gap {gap:.2e} < 1e4 "
                            "between the smallest |beta|/|alpha| kept finite and the largest "
                            "removed (" + split_note + ")",
                            fix="change the resolution or the boundary conditions; the split "
                                "must not depend on a tolerance")
    thr = np.sqrt(r_fin * r_inf) if r_inf > 0 else 0.5 * r_fin

    def finite(alpha, beta):
        return np.abs(beta) > thr * np.abs(alpha)

    S, T, alpha, beta, Q, Z = sla.ordqz(-Le, Me, sort=finite, output="complex")
    fin = finite(alpha, beta)
    if int(fin.sum()) != k or not fin[:k].all():
        raise SpectralError("ordered QZ did not put the finite eigenvalues first, or changed "
                            f"their number ({int(fin.sum())} for {k})")
    # the declared infinite_tol is compared with the shared rule; a disagreement is said
    disagree = int(np.count_nonzero(fin0 & (ratio <= infinite_tol))
                   + np.count_nonzero(~fin0 & (ratio > infinite_tol)))
    if disagree:
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(f"state space: infinite_tol = {infinite_tol:g} (|beta| <= infinite_tol |alpha| "
                   f"in the eigenvalue unit {mu:.3e}) would classify {disagree} QZ pair(s) "
                   "differently from the numerical rank of M on the balanced pencil; the rank "
                   "rule was applied, no finite eigenvalue was removed (" + split_note + ")",
                   CorrectnessWarning)
    Z = Z / dc[:, None]                                        # undo the column balance
    Z[cols] = Z[cols] / e[:, None]                             # x_s = y_s / e
    S = S * mu                                                 # s = mu sigma
    Aq = sla.solve_triangular(T[:k, :k], S[:k, :k])            # T₁₁⁻¹ S₁₁ (upper triangular)
    X = F @ Z[cols, :k]
    Qe, Re = np.linalg.qr(X)
    sv = np.linalg.svd(Re, compute_uv=False)
    if sv[-1] <= 1e-13 * sv[0]:
        raise SpectralError("the state columns do not determine the finite deflating subspace "
                            f"(σ_min/σ_max of F C Z₁ = {sv[-1] / sv[0]:.1e})")
    Rinv = sla.solve_triangular(Re, np.eye(k))                 # R_e is upper triangular
    gap_lam = (1.0 / r_inf) / (1.0 / r_fin) if r_inf > 0 else np.inf    # min |λ_inf| / max |λ_fin|
    return Re @ Aq @ Rinv, Z[cols, :k] @ Rinv, n - k, float(gap_lam), float(sv[0] / sv[-1])




