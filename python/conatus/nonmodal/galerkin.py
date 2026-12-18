"""Energy-consistent (Galerkin) generator of a ``ModalSystem`` descriptor.

The tau rows of the descriptor pencil are not energy-consistent: the tau polynomial does work on
the state, so the numerical range of the tau generator reaches far into the right half plane (its
numerical abscissa grows like N⁴). Matrix functions of that generator are then wrong where the top
modes matter: G(t) = ‖e^{tA}‖²_E at short times rose with N (heat equation u_t = 0.05 u'' at
N = 64: G = 14.6 where G ≤ 1 for every t; plane Poiseuille Re = 20, kz = 5: 30.7 at t = 2.7e-6;
found by the 0.5.0 numerical hunts), and so were the resolvent at large |z| and the Kreiss constant.

Here the generator is the Galerkin projection of the operator on the admissible states (every
boundary condition and constraint row of the descriptor holds), in the declared energy:

    trial = test = admissible polynomials,  ⟨v, A u⟩_E = ½ Σ_i w_i ∫ v̄_i (A u)_i dy  (exact
    Gauss–Legendre quadrature for polynomial coefficients, checked by refinement otherwise).

With the admissible basis orthonormal in the energy (Z = F⁻¹ Y₀, Y₀ an orthonormal null basis of
the constraint rows written in energy coordinates), Ã = Zᴴ Q Z and

    ‖e^{tÃ}‖₂ ≤ e^{ω t},  ω = max eig (Ã + Ãᴴ)/2 = galerkin_numerical_abscissa ≤ the energy-method
    rate of the continuous operator (the admissible polynomials are states of the problem),

so no G(t) exceeds the energy-method bound, and G(t) converges with N at every t. The multiplier
(pressure) terms must do no work on the admissible states (⟨v, G p⟩ = 0): checked, else refused.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from ..errors import ConvergenceError, OptionError, UnsupportedError

__all__ = ["galerkin_generator", "GalerkinGenerator"]

#: Pressure (multiplier) work on admissible states, relative, above which the Galerkin generator is
#: refused (the multiplier would act on the projected dynamics).
MULTIPLIER_LEAK = 1e-8
#: Relative change of the weak-form operator between two quadratures (non-polynomial
#: coefficients) below which the quadrature is accepted.
QUADRATURE_TOL = 1e-13
#: Largest number of Gauss–Legendre nodes tried for non-polynomial coefficients.
QUADRATURE_MAX = 8192
#: Smallest ratio between the singular values kept and dropped of the constraint rows.
RANK_GAP = 1e3


class GalerkinGenerator:
    """Ã (k × k, energy-orthonormal coordinates), ``to_state`` (state coefficients = to_state q̃),
    the multiplier leak, the quadrature used and the number of constraint rows imposed."""

    def __init__(self, A, to_state, leak, quad_points, n_constraints, rank_note):
        self.A, self.to_state, self.leak = A, to_state, float(leak)
        self.quad_points, self.n_constraints, self.rank_note = int(quad_points), int(n_constraints), rank_note

    def explain(self) -> str:
        """One paragraph: size of the generator, rows imposed, quadrature and multiplier leak."""
        return (f"Galerkin generator: {self.A.shape[0]} admissible directions "
                f"({self.n_constraints} constraint and boundary rows imposed; {self.rank_note}); "
                f"weak form by {self.quad_points}-point Gauss-Legendre quadrature; multiplier work "
                f"on admissible states {self.leak:.1e} (relative)")


def _cheb_derivatives(N: int, xg: np.ndarray, scale: float, kmax: int) -> list[np.ndarray]:
    """Values at ``xg`` of the k-th derivatives of T_0..T_{N-1} (columns), k = 0..kmax."""
    I = np.eye(N)
    C = np.polynomial.chebyshev
    return [C.chebval(xg, C.chebder(I, k) if k else I).T * scale ** k for k in range(kmax + 1)]


def _weak_forms(desc, q: int):
    """(Q, {multiplier: P}) with ⟨v, A u⟩_E = vᴴ Q u and ⟨v, G p⟩_E = vᴴ P p on the Chebyshev
    coefficients of the state (and of the multiplier), ``q`` Gauss–Legendre nodes."""
    import sympy

    from .system import Y
    sysm, N = desc.system, desc.N
    a, b = sysm.bounds
    xg, wg = np.polynomial.legendre.leggauss(q)
    yg = 0.5 * (b - a) * xg + 0.5 * (a + b)
    wq = 0.5 * (b - a) * wg
    ops = list(sysm.A.values()) + list(sysm.G.values())
    kmax = max((max(op) for op in ops if op), default=0)
    D = _cheb_derivatives(N, xg, 2.0 / (b - a), kmax)
    V = D[0]

    def gal(op, wrow):                 # ∫ T_m (op T_n) · ½ w_row
        G = np.zeros((N, N), complex)
        for k, c in op.items():
            cv = np.asarray(sympy.lambdify(Y, c, "numpy")(yg), dtype=complex) + 0 * yg
            G += V.T @ ((0.5 * wrow * wq * cv)[:, None] * D[k])
        return G

    ns = len(sysm.state)
    Q = np.zeros((ns * N, ns * N), complex)
    for (i, j), op in sysm.A.items():
        ii, jj = sysm.state.index(i), sysm.state.index(j)
        Q[ii * N:(ii + 1) * N, jj * N:(jj + 1) * N] += gal(op, sysm.weights[i])
    P = {}
    for m in sysm.multipliers:
        Pm = np.zeros((ns * N, N), complex)
        for (i, mm), op in sysm.G.items():
            if mm == m:
                ii = sysm.state.index(i)
                Pm[ii * N:(ii + 1) * N] += gal(op, sysm.weights[i])
        P[m] = Pm
    return Q, P


def _polynomial_degree(desc) -> int | None:
    """Largest polynomial degree in y of the coefficients of A and G; None if one is not a
    polynomial (the quadrature is then checked by refinement)."""
    import sympy

    from .system import Y
    deg = 0
    for op in list(desc.system.A.values()) + list(desc.system.G.values()):
        for c in op.values():
            c = sympy.sympify(c)
            if Y not in c.free_symbols:
                continue
            if not c.is_polynomial(Y):
                return None
            deg = max(deg, int(sympy.degree(c, Y)))
    return deg


def weak_operator(desc, quad_points: int | None = None):
    """(Q, P, quadrature nodes used): exact for polynomial coefficients; otherwise the node count
    is doubled until Q and P change by less than QUADRATURE_TOL (relative), or ConvergenceError."""
    N = desc.N
    if quad_points is not None:
        Q, P = _weak_forms(desc, int(quad_points))
        return Q, P, int(quad_points)
    deg = _polynomial_degree(desc)
    if deg is not None:                # degree ≤ 2N − 2 + deg: exact with N + deg/2 + 1 nodes
        q = N + deg // 2 + 2
        Q, P = _weak_forms(desc, q)
        return Q, P, q
    q = 2 * N + 32
    Q, P = _weak_forms(desc, q)
    while True:
        q2 = 2 * q
        if q2 > QUADRATURE_MAX:
            raise ConvergenceError(f"Galerkin generator: the weak form of '{desc.system.name}' does "
                                   f"not converge with {QUADRATURE_MAX} quadrature nodes",
                                   why="a coefficient is not smooth enough at this resolution",
                                   fix="state_space(..., generator='tau', infinite_tol=1e-10), "
                                       "and read short-time growth with care")
        Q2, P2 = _weak_forms(desc, q2)
        dq = np.linalg.norm(Q2 - Q) / max(np.linalg.norm(Q2), 1e-300)
        dp = max((np.linalg.norm(P2[m] - P[m]) / max(np.linalg.norm(P2[m]), 1e-300) for m in P),
                 default=0.0)
        Q, P, q = Q2, P2, q2
        if max(dq, dp) <= QUADRATURE_TOL:
            return Q, P, q


def _constraint_rows(desc) -> np.ndarray:
    """Rows of L on the state columns of every massless row that involves only the state
    (boundary conditions and constraints such as continuity); the rows touching a multiplier or
    a tau are not constraints of the state."""
    M, L, cols = desc.M, desc.L, np.asarray(desc.cols)
    alg = np.nonzero(~np.any(M != 0, axis=1))[0]
    if alg.size == 0:
        return np.zeros((0, len(cols)), complex)
    other = np.setdiff1d(np.arange(L.shape[1]), cols)
    involved = np.any(L[np.ix_(alg, other)] != 0, axis=1)
    return L[np.ix_(alg[~involved], cols)]


def galerkin_generator(desc, *, quad_points: int | None = None) -> GalerkinGenerator:
    """The Galerkin generator of ``desc`` (a ``Descriptor`` of a ``ModalSystem``): see the module
    docstring. ``quad_points`` fixes the Gauss–Legendre node count (default: exact for polynomial
    coefficients, refined until converged otherwise)."""
    if not hasattr(desc, "system") or not hasattr(desc.system, "A"):
        raise OptionError("the Galerkin generator needs a Descriptor of a ModalSystem (its "
                          "operator table gives the weak form)",
                          fix="state_space(desc, generator='tau', infinite_tol=1e-10) for a bare "
                              "pencil")
    F = desc.energy_factor()
    nst = F.shape[0]
    Finv = sla.solve_triangular(F, np.eye(nst))                 # F upper triangular
    C = _constraint_rows(desc) @ Finv                          # constraints in energy coordinates
    eps = np.finfo(float).eps
    if C.shape[0]:
        rn = np.abs(C).max(axis=1)
        if np.any(rn == 0):
            C = C[rn > 0]
            rn = rn[rn > 0]
        C = C / rn[:, None]                                    # each equation in its own scale
        _, sv, Vh = np.linalg.svd(C)
        tol = max(C.shape) * eps * sv[0]
        rank = int(np.count_nonzero(sv > tol))
        # ratio between the smallest singular value kept and the largest dropped
        gap = sv[rank - 1] / sv[rank] if 0 < rank < len(sv) and sv[rank] > 0 else np.inf
        Y0 = Vh[rank:].conj().T
        note = (f"rank {rank} of {C.shape[0]} rows"
                + (f", gap {gap:.1e} to the dropped singular values" if np.isfinite(gap) else ""))
        if gap < RANK_GAP:             # a row neither clearly independent nor clearly redundant
            raise UnsupportedError("Galerkin generator: the rank of the constraint rows is not "
                                   f"clear ({note})",
                                   fix="state_space(..., generator='tau', infinite_tol=1e-10)")
    else:
        Y0 = np.eye(nst, dtype=complex)
        note = "no constraint row"
    if Y0.shape[1] == 0:
        raise UnsupportedError("Galerkin generator: no admissible state (the constraint and "
                               "boundary rows fix every coefficient)",
                               fix="raise N, or check the boundary conditions")
    Z = Finv @ Y0                                              # Zᴴ W Z = I
    Q, P, q = weak_operator(desc, quad_points)
    leak = 0.0
    for Pm in P.values():
        ref = np.linalg.norm(Finv.conj().T @ Pm)
        if ref == 0:
            continue
        leak = max(leak, float(np.linalg.norm(Z.conj().T @ Pm) / ref))
    if leak > MULTIPLIER_LEAK:
        raise UnsupportedError(f"Galerkin generator: the multipliers do work on admissible states "
                               f"(relative {leak:.1e} > {MULTIPLIER_LEAK:g})",
                               why="the energy method needs G* = -C on the admissible states, so "
                                   "that the multipliers drop out of the projected dynamics",
                               fix="state_space(..., generator='tau', infinite_tol=1e-10), and "
                                   "read short-time growth with care")
    A = Z.conj().T @ Q @ Z
    return GalerkinGenerator(A, Z, leak, q, C.shape[0], note)
