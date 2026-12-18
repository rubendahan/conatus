"""Unstable eigen-data of an equilibrium for the parametrization method and for the projection
boundary condition of a connection.

Every decision here uses quantities that a change of time unit (J -> c J), a permutation of the
coordinates or a scaling of each equation (rows of J and M multiplied together) leaves unchanged:

* the finite spectrum and its unstable part come from
  :func:`~conatus.bifurcation.equilibria.pencil_spectrum` (rows equilibrated, finite/infinite
  split by the rank rule), with the declared ``unstable_tol`` on Re λ;
* an eigenvalue is complex when its imaginary part exceeds the rounding of its own modulus
  (n eps |λ|), and its conjugate partner is matched relative to |λ| (0.5.0 used an absolute
  1e-12 floor: at a time unit 1e-12 the pair 1e-13 ± 2e-13 i was two real copies of one vector);
* the d eigenvectors of a chart must be independent: the smallest singular value of the real
  basis with unit columns over the largest, against the declared ``independence_tol``. A Jordan
  block has fewer eigenvectors than its multiplicity and is refused (0.5.0 returned it as a
  full-dimensional chart of rank 1);
* the left unstable subspace is the deflating subspace of the transposed pencil from a reordered
  QZ (an orthonormal basis, defined for Jordan blocks as well), not a QR of eigenvector columns.
"""
from __future__ import annotations

import numpy as np

from ..errors import ConvergenceError, UnsupportedError

#: a conjugate partner of λ is accepted within this fraction of |λ| (real QZ returns exact pairs)
PAIR_TOL = 1e-8


def _dense(A) -> np.ndarray:
    return np.asarray(A.toarray() if hasattr(A, "toarray") else A)


def _is_complex(w: complex, n: int) -> bool:
    """Imaginary part above the rounding of the eigenvalue's own modulus (scale-free)."""
    return abs(w.imag) > n * np.finfo(float).eps * abs(w)


def unstable_eigenpairs(J, M, *, unstable_tol: float, dims: int | None, independence_tol: float,
                        where: str):
    """(λ list, complex right eigenvectors of unit length, conjugate pairs [(j, j+1)], number of
    unstable eigenvalues, σ_min/σ_max of the real basis, notes) for the unstable eigenvalues
    Re λ > ``unstable_tol`` of (J, M), most unstable first, complete conjugate pairs, at most
    ``dims`` directions. Refuses dependent eigenvectors (defective eigenvalues)."""
    from ..bifurcation.equilibria import pencil_spectrum
    Jd, Md = _dense(J), _dense(M)
    n = Jd.shape[0]
    spec = pencil_spectrum(Jd, Md, vectors=True)
    w, vr = spec.values, spec.right
    unst = [i for i in range(len(w)) if w[i].real > unstable_tol]
    notes = []
    if spec.ambiguous:
        notes.append(f"pencil: {spec.ambiguous} root(s) whose finite or infinite status is "
                     f"unresolved ({spec.note})")
    lam, vecs, pairs, used = [], [], [], set()
    for i in unst:
        if i in used:
            continue
        if _is_complex(w[i], n):
            j = min((k for k in unst if k not in used and k != i),
                    key=lambda k: abs(w[k] - np.conj(w[i])), default=None)
            if j is None or abs(w[j] - np.conj(w[i])) > PAIR_TOL * abs(w[i]):
                raise ConvergenceError(f"{where}: complex eigenvalue {w[i]:.6g} without its conjugate "
                                       "(a real system has its complex eigenvalues in pairs)")
            if dims is not None and len(lam) + 2 > dims:
                break
            vi = vr[:, i] / np.linalg.norm(vr[:, i])
            vi = vi * np.exp(-1j * np.angle(vi[np.argmax(np.abs(vi))]))   # fix the free phase
            wi = w[i]
            if wi.imag < 0:
                vi, wi = np.conj(vi), np.conj(wi)
            pairs.append((len(lam), len(lam) + 1))
            lam += [wi, np.conj(wi)]
            vecs += [vi, np.conj(vi)]
            used |= {i, j}
        else:
            if dims is not None and len(lam) + 1 > dims:
                break
            vi = np.real(vr[:, i])
            vi = vi / np.linalg.norm(vi)
            vi = vi * np.sign(vi[np.argmax(np.abs(vi))])
            lam.append(complex(w[i].real))
            vecs.append(vi.astype(complex))
            used.add(i)
    ratio = 1.0
    if lam:
        cols = []
        paired = {j for p in pairs for j in p}
        for j, v in enumerate(vecs):
            if j not in paired:
                cols.append(v.real)
        for j, _k in pairs:
            cols += [vecs[j].real, vecs[j].imag]
        B = np.array(cols).T
        B = B / np.linalg.norm(B, axis=0)
        sv = np.linalg.svd(B, compute_uv=False)
        ratio = float(sv[-1] / sv[0])
        if not ratio > independence_tol:
            shown = ", ".join(f"{x:.6g}" for x in lam)
            raise UnsupportedError(
                f"{where}: the eigenvectors of the unstable eigenvalues [{shown}] are numerically "
                f"dependent (smallest over largest singular value of the real basis {ratio:.1e} <= "
                f"independence_tol {independence_tol:g})",
                why="a defective (Jordan) eigenvalue, or one too close to it, has fewer independent "
                    "eigenvectors than its multiplicity: the chart P(s) with a diagonal Λ would "
                    "span fewer dimensions than it claims",
                fix="keep only the directions with independent eigenvectors (dims=), or unfold the "
                    "degenerate eigenvalue (a parameter away from the Jordan point)")
    return lam, vecs, pairs, len(unst), ratio, notes


def unstable_left_subspace(J, M, *, unstable_tol: float, where: str) -> np.ndarray:
    """Real orthonormal basis Ψ (n, m) of the left deflating subspace of the finite eigenvalues
    Re λ > ``unstable_tol`` of (J, M): Ψᵀ M δx = 0 for δx in the complementary right subspace.

    The rows of the pencil are equilibrated as in ``pencil_spectrum`` (Je = D J / nJ,
    Me = D M / nM); a reordered real QZ of (Jeᵀ, Meᵀ) puts the selected eigenvalues first and its
    leading columns Z_m span the left subspace of (Je, Me); Ψ = orth(D Z_m) is that of (J, M).
    The selection is checked against the count of finite unstable eigenvalues of
    ``pencil_spectrum`` (a root that only the rank rule calls infinite is not counted)."""
    import scipy.linalg as sla

    from ..bifurcation.equilibria import pencil_spectrum
    Jd, Md = _dense(J), _dense(M)
    if np.iscomplexobj(Jd) and np.any(Jd.imag) or np.iscomplexobj(Md) and np.any(Md.imag):
        raise UnsupportedError(f"{where}: complex J or M (a real basis of the projection condition "
                               "needs a real system)")
    Jd, Md = np.real(Jd).astype(float), np.real(Md).astype(float)
    n = Jd.shape[0]
    values = pencil_spectrum(Jd, Md).values
    unstable = values[values.real > unstable_tol]
    if unstable.size == 0:
        return np.zeros((n, 0))
    nJ, nM = float(np.abs(Jd).max(initial=0.0)), float(np.abs(Md).max(initial=0.0))
    nJ, nM = nJ if nJ > 0 else 1.0, nM if nM > 0 else 1.0
    J1, M1 = Jd / nJ, Md / nM
    r = np.maximum(np.abs(J1).max(axis=1, initial=0.0), np.abs(M1).max(axis=1, initial=0.0))
    r = np.where(r > 0, r, 1.0)
    Je, Me = J1 / r[:, None], M1 / r[:, None]
    reach = float(np.abs(unstable).max()) * (1 + PAIR_TOL)

    def select(alpha, beta):
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = alpha / beta * (nJ / nM)
        return (beta != 0) & (mu.real > unstable_tol) & (np.abs(mu) <= reach)

    _, _, alpha, beta, _, Z = sla.ordqz(Je.T, Me.T, sort=select, output="real")
    m = int(np.count_nonzero(select(alpha, beta)))
    if m != unstable.size:
        raise UnsupportedError(f"{where}: {unstable.size} finite unstable eigenvalue(s) in the "
                               f"spectrum but {m} in the reordered QZ (an eigenvalue at the "
                               f"threshold unstable_tol = {unstable_tol:g}, or a root of unresolved "
                               "finite or infinite status)",
                               fix="move unstable_tol away from the eigenvalues it separates")
    Q, _ = np.linalg.qr(Z[:, :m] / r[:, None])
    return Q
