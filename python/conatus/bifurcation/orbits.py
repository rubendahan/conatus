"""Periodic orbits by orthogonal collocation, their continuation and Floquet multipliers.

Declared method (the only one here): **orthogonal collocation** as in AUTO (Doedel 1981; Doedel,
Keller & Kernévez 1991): τ = t/T ∈ [0, 1] split into ``ntst`` intervals, on each a Lagrange
polynomial of degree ``ncol`` through ncol + 1 equally spaced nodes, collocated at the ncol
Gauss–Legendre points:

    u'(τ_c) − T G(u(τ_c); p) = 0,   u(1) = u(0),   ∫₀¹ ⟨u(τ), u̇_ref(τ)⟩ dτ = 0,

the last one being the integral phase condition against the previous point of the branch (updated
after every accepted point). Unknowns z = (node values, T, p). The Jacobian is sparse (exact
J from the system at every collocation point). The mesh is uniform unless ``remesh_every`` is set:
then the mesh is re-equidistributed (declared) on the ncol-th derivative every ``remesh_every``
accepted points (the solution and tangent are re-interpolated and re-corrected).

**Floquet multipliers** come from the same discretization: on interval j the linearized
collocation equations give the map from the first node to the last, Φ_j; the monodromy matrix is
Φ_{N−1} ⋯ Φ_0 (condensation of parameters, as in AUTO). Products are renormalized to avoid
overflow; the trivial multiplier, exactly 1 for the continuous orbit, is reported: |μ_triv − 1| is
the error of that one multiplier (the direction along the orbit), stored on every point. It does
not measure the transverse multipliers. The Liouville defect |Σ ln|μ_i| − T ∫ tr J dτ| / max(1,
T ∫ |tr J| dτ) is stored too: the collocation volume change against the continuous one, a check
on all the multipliers together (their product), not on each (C9).

Test functions along an orbit branch: ``lpc`` (fold of cycles,
t_p), ``bpc`` (Π s(μ_i − 1) over non-trivial multipliers: a second multiplier at +1 without a
fold, e.g. a symmetry-breaking pitchfork of cycles; a zero at an lpc is reported as lpc only), ``pd`` (Π s(μ_i + 1) over non-trivial multipliers), ``ns`` (Π_{i<j} s(μ_i μ_j − 1); a zero
with a real pair is a neutral saddle cycle and is rejected with that reason).
M must be the identity (ODE-type systems; DAE rows are refused explicitly).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..continuation.core import ContinuationSettings
from ..errors import ConvergenceError, OptionError, UnsupportedError, did_you_mean
from .driver import (ArclengthDriver, Curve, CurvePoint, Factors, flipped, state_units,
                     term_scale)
from .system import DynamicalSystem
from .._repr import compact_repr

__all__ = ["CollocationMesh", "PeriodicOrbitProblem", "continue_orbits", "floquet_from_collocation"]


def _lagrange(nodes: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values l_k(x_c) and derivatives l_k'(x_c) of the Lagrange basis on ``nodes`` (rows c)."""
    m = nodes.size
    L = np.ones((x.size, m))
    D = np.zeros((x.size, m))
    for k in range(m):
        others = [j for j in range(m) if j != k]
        den = np.prod([nodes[k] - nodes[j] for j in others])
        for c, xc in enumerate(x):
            L[c, k] = np.prod([xc - nodes[j] for j in others]) / den
            s = 0.0
            for i in others:
                s += np.prod([xc - nodes[j] for j in others if j != i])
            D[c, k] = s / den
    return L, D


@dataclass
class CollocationMesh:
    """Mesh in τ = t/T ∈ [0, 1]: ``ntst`` intervals, ``ncol`` Gauss collocation points each."""
    __repr__ = compact_repr   # one line, arrays by shape

    ntst: int
    ncol: int
    tmesh: np.ndarray          # ntst + 1 interval ends in [0, 1]

    @classmethod
    def uniform(cls, ntst: int, ncol: int) -> CollocationMesh:
        """Uniform mesh of ``ntst`` intervals with ``ncol`` collocation points each."""
        from ..errors import check_count       # audit inputs: 4.5 was a bare TypeError of linspace
        ntst = check_count(ntst, "ntst", "CollocationMesh.uniform()")
        ncol = check_count(ncol, "ncol", "CollocationMesh.uniform()")
        if ntst < 2 or not 2 <= ncol <= 7:
            raise OptionError("collocation: ntst >= 2 and 2 <= ncol <= 7 required")
        return cls(ntst, ncol, np.linspace(0.0, 1.0, ntst + 1))

    @property
    def h(self) -> np.ndarray:
        """Interval lengths in τ."""
        return np.diff(self.tmesh)

    @property
    def npts(self) -> int:
        """Number of nodes, ntst·ncol + 1 (the last one repeats τ = 1)."""
        return self.ntst * self.ncol + 1

    def explain(self) -> str:
        """Mesh of the orbit collocation."""
        h = self.h
        kind = "uniform" if np.allclose(h, h[0], rtol=1e-12, atol=0.0) else f"adapted (h in [{h.min():.3g}, {h.max():.3g}])"
        return (f"CollocationMesh: {self.ntst} intervals x {self.ncol} collocation points "
                f"(Gauss–Legendre), {self.npts} nodes, {kind} in τ ∈ [0, 1]")

    def times(self) -> np.ndarray:
        """τ of every node (ntst·ncol + 1 values)."""
        s = np.arange(self.ncol) / self.ncol
        t = (self.tmesh[:-1, None] + self.h[:, None] * s[None, :]).ravel()
        return np.concatenate([t, [1.0]])


class PeriodicOrbitProblem:
    """Collocation equations of periodic orbits of ``system`` in the free parameter ``parameter``."""

    def __init__(self, system: DynamicalSystem, parameter: str, mesh: CollocationMesh, *,
                 par: Mapping[str, float] | None = None) -> None:
        if not system.identity_mass:
            raise UnsupportedError("periodic orbits: collocation needs M = I (DAE rows present)",
                                   fix="eliminate the algebraic unknowns, or use the ECS shooting "
                                       "tools (conatus.ecs) on the discrete flow map")
        system._check_parameter(parameter, "PeriodicOrbitProblem")
        self.sys, self.parameter, self.base = system, parameter, system._full(par)
        self.n = system.n
        self.set_mesh(mesh)
        self.uref_dot = None             # derivative of the reference orbit at collocation points

    def explain(self) -> str:
        """Unknowns and equations of the collocation problem."""
        return (f"PeriodicOrbitProblem: periodic orbits of an n = {self.n} system in "
                f"{self.parameter!r}\n"
                f"  unknowns: {self.nu} node values, the period T and {self.parameter}\n"
                f"  equations: du/dτ = T G(u) at the collocation points, u(1) = u(0), integral "
                f"phase condition against the reference orbit"
                + ("" if self.uref_dot is not None else " (reference not set yet)")
                + "\n  " + self.mesh.explain())

    # --- mesh ------------------------------------------------------------------------------------
    def set_mesh(self, mesh: CollocationMesh) -> None:
        """Install a mesh (Lagrange/Gauss tables, number of node unknowns)."""
        self.mesh = mesh
        m = mesh.ncol
        self.nodes = np.arange(m + 1) / m
        g, w = np.polynomial.legendre.leggauss(m)
        self.gauss = 0.5 * (g + 1.0)
        self.gw = 0.5 * w
        self.Lc, self.Dc = _lagrange(self.nodes, self.gauss)       # (m, m+1)
        self.nu = mesh.npts * self.n                              # node unknowns

    def on_mesh(self, mesh: CollocationMesh) -> PeriodicOrbitProblem:
        """A copy of this problem on ``mesh`` (this one is unchanged). A point of a remeshed curve
        is read on its own mesh: ``problem.on_mesh(point.data["mesh"]).residual(point.z)``."""
        import copy
        out = copy.copy(self)
        if mesh is not self.mesh:
            out.set_mesh(mesh)
            out.uref_dot = None
        return out

    def _node_index(self, j: int, k: int) -> int:
        return j * self.mesh.ncol + k

    def split(self, z: np.ndarray):
        """(node values (npts, n), period T, parameter p) from z."""
        return z[:self.nu].reshape(self.mesh.npts, self.n), float(z[self.nu]), float(z[self.nu + 1])

    def pars(self, p: float) -> dict:
        """Parameter values of the system with the continuation parameter set to p."""
        q = dict(self.base)
        q[self.parameter] = p
        return q

    def _interval_nodes(self, U: np.ndarray) -> np.ndarray:
        m = self.mesh.ncol
        idx = np.arange(self.mesh.ntst)[:, None] * m + np.arange(m + 1)[None, :]
        return U[idx]                                            # (ntst, m+1, n)

    def colloc_values(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """u and du/dτ at the collocation points, (ntst, m, n) each."""
        Ui = self._interval_nodes(U)
        u = np.einsum("ck,jkn->jcn", self.Lc, Ui)
        du = np.einsum("ck,jkn->jcn", self.Dc, Ui) / self.mesh.h[:, None, None]
        return u, du

    def set_reference(self, U: np.ndarray) -> None:
        """Reference orbit of the integral phase condition (its τ-derivative is stored)."""
        self.uref_dot = self.colloc_values(U)[1]

    # --- equations -------------------------------------------------------------------------------
    def residual(self, z: np.ndarray) -> np.ndarray:
        """Collocation equations, periodicity u(1) = u(0) and the phase condition."""
        U, T, p = self.split(z)
        u, du = self.colloc_values(U)
        nt, m, n = u.shape
        g = self.sys.G_many(u.reshape(-1, n), self.pars(p)).reshape(nt, m, n)
        col = (du - T * g).ravel()
        per = U[-1] - U[0]
        phase = np.sum(self.gw[None, :, None] * self.mesh.h[:, None, None] * u * self.uref_dot)
        return np.concatenate([col, per, [phase]])

    def jacobian(self, z: np.ndarray, with_p: bool = True) -> sp.csr_matrix:
        """Sparse Jacobian of ``residual`` in (nodes, T[, p]) (exact J at the collocation points)."""
        U, T, p = self.split(z)
        u, _ = self.colloc_values(U)
        nt, m, n = u.shape
        par = self.pars(p)
        flat = u.reshape(-1, n)
        Jc = self.sys.J_many(flat, par).reshape(nt, m, n, n)
        g = self.sys.G_many(flat, par).reshape(nt, m, n)
        rows, cols, vals = [], [], []
        eye = np.eye(n)
        h = self.mesh.h
        for j in range(nt):
            for c in range(m):
                r0 = (j * m + c) * n
                for k in range(m + 1):
                    blk = self.Dc[c, k] / h[j] * eye - T * self.Lc[c, k] * Jc[j, c]
                    c0 = self._node_index(j, k) * n
                    ri, ci = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
                    rows.append((r0 + ri).ravel())
                    cols.append((c0 + ci).ravel())
                    vals.append(blk.ravel())
        nrow_col = nt * m * n
        # d/dT
        rows.append(np.arange(nrow_col))
        cols.append(np.full(nrow_col, self.nu))
        vals.append(-g.ravel())
        if with_p:
            gp = self.sys.Gp_many(flat, self.parameter, par)
            rows.append(np.arange(nrow_col))
            cols.append(np.full(nrow_col, self.nu + 1))
            vals.append((-T * gp).ravel())
        # periodicity
        last = (self.mesh.npts - 1) * n
        rows += [nrow_col + np.arange(n), nrow_col + np.arange(n)]
        cols += [last + np.arange(n), np.arange(n)]
        vals += [np.ones(n), -np.ones(n)]
        # phase: sum_j sum_c w_c h_j sum_k L[c,k] U_{j,k} . uref_dot_{j,c}
        prow = nrow_col + n
        coef = np.einsum("c,j,ck,jcn->jkn", self.gw, h, self.Lc, self.uref_dot)
        Uidx = self._interval_nodes(np.arange(self.nu).reshape(self.mesh.npts, n))
        rows.append(np.full(coef.size, prow))
        cols.append(Uidx.ravel())
        vals.append(coef.ravel())
        ncol_ = self.nu + (2 if with_p else 1)
        A = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(prow + 1, ncol_))
        return A.tocsr()

    # --- Floquet -----------------------------------------------------------------------------------
    def monodromy(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        """Monodromy matrix (renormalized product) and log of the scale factor removed."""
        U, T, p = self.split(z)
        u, _ = self.colloc_values(U)
        nt, m, n = u.shape
        Jc = self.sys.J_many(u.reshape(-1, n), self.pars(p)).reshape(nt, m, n, n)
        P = np.eye(n)
        logscale = 0.0
        eye = np.eye(n)
        logdet = 0.0                 # Σ_j ln|det Φ_j| (each interval map is well conditioned)
        tr = np.trace(Jc, axis1=2, axis2=3)                       # (nt, m)
        trace_int = T * float(np.sum(self.mesh.h[:, None] * self.gw[None, :] * tr))
        trace_abs = T * float(np.sum(self.mesh.h[:, None] * self.gw[None, :] * np.abs(tr)))
        for j in range(nt):
            A = np.zeros((m * n, (m + 1) * n))
            for c in range(m):
                for k in range(m + 1):
                    A[c * n:(c + 1) * n, k * n:(k + 1) * n] = (self.Dc[c, k] / self.mesh.h[j] * eye
                                                              - T * self.Lc[c, k] * Jc[j, c])
            Phi_all = -np.linalg.solve(A[:, n:], A[:, :n])           # nodes 1..m from node 0
            Phi = Phi_all[(m - 1) * n:]
            logdet += float(np.linalg.slogdet(Phi)[1])
            P = Phi @ P
            s = np.abs(P).max()
            if s > 1e100 or s < 1e-100:
                P /= s
                logscale += np.log(s)
        # Liouville: det M = exp(T ∫ tr J dτ) for the continuous orbit (C9)
        self.liouville_defect = abs(logdet - trace_int) / max(1.0, trace_abs)
        return P, logscale

    def multipliers(self, z: np.ndarray) -> tuple[np.ndarray, float, int]:
        """Floquet multipliers (sorted by decreasing modulus), |μ_triv − 1| and the trivial index."""
        P, ls = self.monodromy(z)
        mu = np.linalg.eigvals(P) * np.exp(ls)
        order = np.argsort(-np.abs(mu))
        mu = mu[order]
        itriv = int(np.argmin(np.abs(mu - 1.0)))
        return mu, float(abs(mu[itriv] - 1.0)), itriv

    def floquet_vector(self, z: np.ndarray, target: complex) -> np.ndarray:
        """Eigenvector of the monodromy for the multiplier closest to ``target``, propagated to
        every node (rows = nodes), real part if the multiplier is real."""
        U, T, p = self.split(z)
        u, _ = self.colloc_values(U)
        nt, m, n = u.shape
        Jc = self.sys.J_many(u.reshape(-1, n), self.pars(p)).reshape(nt, m, n, n)
        P, logscale = self.monodromy(z)
        w, V = np.linalg.eig(P)
        # monodromy() returns P scaled by exp(-logscale): target is a multiplier of the true map
        v = V[:, np.argmin(np.abs(w * np.exp(logscale) - target))]
        v = np.real(v) if abs(np.imag(target)) == 0 else v
        out = np.zeros((self.mesh.npts, n), dtype=v.dtype)
        out[0] = v
        eye = np.eye(n)
        for j in range(nt):
            A = np.zeros((m * n, (m + 1) * n))
            for c in range(m):
                for k in range(m + 1):
                    A[c * n:(c + 1) * n, k * n:(k + 1) * n] = (self.Dc[c, k] / self.mesh.h[j] * eye
                                                              - T * self.Lc[c, k] * Jc[j, c])
            vals = -np.linalg.solve(A[:, n:], A[:, :n] @ out[j * m])
            out[j * m + 1:(j + 1) * m + 1] = vals.reshape(m, n)
            s = np.abs(out[(j + 1) * m]).max()
            if s > 1e50:
                out[:(j + 1) * m + 1] /= s
        return out

    def _repetitions(self, z: np.ndarray, accuracy: float) -> tuple[int, list[float]]:
        """Primitive-period check (GPT review of 0.5.0, GP8): the largest k in
        2..8 such that u(τ + 1/k) = u(τ) over the whole orbit within 1e3 x ``accuracy``, component
        by component in units of that component's excursion about its mean (the orbit is then k
        laps of an orbit of period T/k), 1 otherwise; and the near-return distances
        max_c |u_c(1/k) − u_c(0)| / s_c for k = 2..8, which only nominate candidates.

        Scales: s_c = max_τ |u_c − ū_c|, so that a shift of the state's origin changes nothing
        (0.3.1 review). One scale per component: with the largest excursion for all, a component
        1e-10 times smaller was invisible and a one-lap orbit whose half-period points differ only
        in it was reported as two laps (GP8). Each component is compared within 1e3 x
        ``accuracy`` or its own rounding level 1e3 eps max|u_c| / s_c, whichever is larger; a
        component whose rounding level exceeds 1e-3 of its excursion (an excursion 1e-10 on an
        offset 1e9) carries no usable information and is left out, as is one whose tolerance
        exceeds 1e-2 (a poorly resolved orbit); with no component left the count is 1. The check of the whole orbit compares the collocation polynomial at 4
        points per mesh interval with its shift by 1/k: a near-return at τ = 0 alone depends on
        the phase origin."""
        U, _, _ = self.split(z)
        exc = np.abs(U - U.mean(axis=0)).max(axis=0)
        noise = 1e3 * np.finfo(float).eps * np.abs(U).max(axis=0)
        use = exc > 1e3 * noise
        if not use.any():
            return 1, [np.inf] * 7
        tol = np.maximum(1e3 * max(float(accuracy), 1e-12), noise / np.maximum(exc, 1e-300))
        # a comparison looser than 1e-2 of the excursion (a poorly converged orbit) cannot tell
        # one lap from several: such components are left out too
        use &= tol < 1e-2
        if not use.any():
            return 1, [np.inf] * 7
        Uc, sc, tol = U[:, use], exc[use], tol[use]
        tau = np.linspace(0.0, 1.0, 4 * self.mesh.ntst, endpoint=False)
        base = self.interpolate(Uc, tau)
        d, reps = [], []
        for k in range(2, 9):
            gap = np.abs(self.interpolate(Uc, np.array([1.0 / k]))[0] - Uc[0]) / sc
            d.append(float(gap.max()))
            if np.all(gap < tol):
                shifted = self.interpolate(Uc, np.mod(tau + 1.0 / k, 1.0))
                if np.all(np.abs(shifted - base) / sc < tol):
                    reps.append(k)
        return (max(reps) if reps else 1), d

    # --- mesh adaptation -------------------------------------------------------------------------
    def interpolate(self, U: np.ndarray, t: np.ndarray) -> np.ndarray:
        """u(τ) at arbitrary τ ∈ [0, 1] from the collocation polynomial."""
        tm = self.mesh.tmesh
        j = np.clip(np.searchsorted(tm, t, side="right") - 1, 0, self.mesh.ntst - 1)
        s = (t - tm[j]) / self.mesh.h[j]
        Ui = self._interval_nodes(U)
        out = np.zeros((t.size, U.shape[1]), dtype=U.dtype)
        for i, (jj, ss) in enumerate(zip(j, s, strict=True)):
            L, _ = _lagrange(self.nodes, np.array([ss]))
            out[i] = L[0] @ Ui[jj]
        return out

    def equidistributed_mesh(self, U: np.ndarray) -> CollocationMesh:
        """New mesh equidistributing |u^(ncol)|^(1/(ncol+1)) (AUTO-style), same ntst, ncol."""
        m = self.mesh.ncol
        Ui = self._interval_nodes(U)
        # ncol-th derivative is constant per interval: m! * leading coefficient / h^m
        from math import factorial
        V = np.vander(self.nodes, m + 1, increasing=True)
        coef = np.linalg.solve(V, Ui)                             # (ntst, m+1, n)
        dm = factorial(m) * np.abs(coef[:, m, :]).max(axis=1) / self.mesh.h ** m
        # density floor (declared): 1e-3 of the maximum, so no interval grows without bound
        dens = dm ** (1.0 / (m + 1))
        dens = np.maximum(dens, 1e-3 * dens.max())
        cum = np.concatenate([[0.0], np.cumsum(dens * self.mesh.h)])
        cum /= cum[-1]
        new = np.interp(np.linspace(0, 1, self.mesh.ntst + 1), cum, self.mesh.tmesh)
        new[0], new[-1] = 0.0, 1.0
        return CollocationMesh(self.mesh.ntst, m, new)

    def remesh(self, z: np.ndarray, mesh: CollocationMesh, t: np.ndarray | None = None):
        """Interpolate z (and a tangent t) onto ``mesh`` and install it; returns (z_new, t_new)."""
        U, T, p = self.split(z)
        taus = CollocationMesh(mesh.ntst, mesh.ncol, mesh.tmesh).times()
        Un = self.interpolate(U, taus)
        tn = None
        if t is not None:
            Ut = t[:self.nu].reshape(self.mesh.npts, self.n)
            tn = np.concatenate([self.interpolate(Ut, taus).ravel(), t[self.nu:]])
        self.set_mesh(mesh)
        return np.concatenate([Un.ravel(), [T, p]]), tn


def floquet_from_collocation(problem: PeriodicOrbitProblem, z: np.ndarray) -> dict:
    """Floquet multipliers of the orbit z, the error |μ_triv − 1| of the trivial one, its index and
    the Liouville defect of their product (module docstring)."""
    mu, err, it = problem.multipliers(z)
    k, _ = problem._repetitions(z, err)
    return {"multipliers": mu, "trivial_error": err, "trivial_index": it,
            "liouville_defect": float(problem.liouville_defect), "repetitions": k}


#: Multipliers with |μ| < RESOLVED_REL x max(1, |μ|max) are not resolved by the collocation product
#: (counted, left out of the tests; declared in ``conatus.tolerances.DECLARED``).
RESOLVED_REL = 1e-8
#: Two multipliers closer than this, relative to max(1, their size), count as a conjugate pair.
_CONJUGATE_TOL = 1e-6
#: Stability count of an orbit (declared in ``conatus.tolerances.DECLARED``): a nontrivial
#: multiplier counts as unstable when |μ| > 1 + MARGINAL_MULTIPLIER_TOL; those with
#: ||μ| − 1| <= MARGINAL_MULTIPLIER_TOL are near-marginal (stored per point, listed by explain()).
#: A plain |μ| > 1 counted a multiplier 1 + 1e-12 (round-off at a PD/NS/LPC point) as unstable,
#: while equilibria have ``marginal_tol``. Above the collocation error of the multipliers (the stored
#: |μ_triv − 1| measures it for the trivial one, typically <= 1e-8 on the meshes of the tests; the
#: Liouville defect checks their product; no per-multiplier transverse error is measured).
MARGINAL_MULTIPLIER_TOL = 1e-6


#: The trivial multiplier of an orbit is identified at a point only when the multiplier closest to
#: 1 is closer by at least this factor than every other one above rounding (declared in
#: ``conatus.tolerances.DECLARED``). Otherwise the two cannot be told apart: a
#: multiplier within TRIVIAL_SEPARATION x |μ_triv − 1| of 1 may be the trivial one, and a branch
#: point of cycles on it is reported unresolved, never converged.
TRIVIAL_SEPARATION = 10.0
#: Newton polish steps of the orbit corrector after the scaled criterion (driver.POLISH_DROP).
ORBIT_POLISH = 2
#: Collapse guard (declared in ``conatus.tolerances.DECLARED``): a corrected orbit whose
#: amplitude (max over τ of |u_i(τ) − mean u_i| in the units u_i of variable i, the largest
#: of the nodes over the period, max over i) falls below this fraction of the largest amplitude met on
#: its curve has collapsed onto an equilibrium: the constant state solves the collocation
#: equations for every T and p (15 such points "converged" past a fold of cycles).
#: Relative to the branch's own amplitude, so a Hopf-born branch of small amplitude is not stopped.
ORBIT_COLLAPSE_REL = 1e-6
#: A corrected orbit whose multiplier closest to 1 is farther than this from 1 (and than the
#: rounding of the multipliers) has no trivial multiplier: it is not a periodic orbit of the branch
#: (declared in ``conatus.tolerances.DECLARED``).
TRIVIAL_LOST = 0.5
#: Typed statuses of a refused orbit point: they lead the curve's stop reason.
COLLAPSED = "collapsed onto an equilibrium"
NOT_AN_ORBIT = "trivial multiplier lost"


class _CollapseGuard:
    """Refuses corrected orbit points that are not periodic orbits of the branch.

    ``units``: one unit per state variable, from the start point of the curve (driver.state_units:
    the variable's largest |u| over the nodes, never an absolute 1, D7). ``ref``: the largest
    amplitude met on the curve so far (its own scale), updated on every accepted point."""

    def __init__(self, pb: PeriodicOrbitProblem, z0: np.ndarray, ds_max: float) -> None:
        groups = np.tile(np.arange(pb.n), pb.mesh.npts)
        u = state_units(z0, pb.nu, groups, n_par=1, par_floor=ds_max)[:pb.nu]
        self.units = u.reshape(pb.mesh.npts, pb.n).max(axis=0)
        self.ref = self.amplitude(pb, z0)

    def amplitude(self, pb: PeriodicOrbitProblem, z: np.ndarray) -> float:
        """max_i max_τ |u_i(τ) − mean u_i| / units_i (nodes of one period, the repeated end left out)."""
        U = pb.split(z)[0][:-1]
        dev = np.abs(U - U.mean(axis=0)).max(axis=0)
        return float(np.max(dev / self.units))

    def seen(self, pb: PeriodicOrbitProblem, z: np.ndarray) -> None:
        self.ref = max(self.ref, self.amplitude(pb, z))

    def check(self, pb: PeriodicOrbitProblem, z: np.ndarray, data: Mapping | None):
        """None, or (status, why) for a point that is not a periodic orbit of the branch."""
        a = self.amplitude(pb, z)
        if data is None or "multipliers" not in data:
            mu, err, _ = pb.multipliers(z)
        else:
            mu, err = np.asarray(data["multipliers"]), float(data["trivial_error"])
        lost = err > TRIVIAL_LOST and err > _multiplier_rounding(0.0, mu)
        nums = (f"amplitude {a:.1e} against the curve's {self.ref:.1e} (in the units of each "
                f"variable), |μ_triv − 1| = {err:.1e}")
        if self.ref > 0 and a < ORBIT_COLLAPSE_REL * self.ref:
            return COLLAPSED, (f"{COLLAPSED}: {nums}; the corrected state is constant up to "
                               f"{ORBIT_COLLAPSE_REL:g} of the branch amplitude (a constant state "
                               "solves the collocation equations for any T and p), not an orbit "
                               "of the branch")
        if lost:
            return NOT_AN_ORBIT, (f"{NOT_AN_ORBIT}: {nums}; no Floquet multiplier within "
                                  f"{TRIVIAL_LOST:g} of 1, so the point is not a periodic orbit "
                                  "of the branch")
        return None


def _trivial_confusion(mu: np.ndarray) -> float:
    """Radius about 1 inside which a multiplier cannot be told from the trivial one at this point:
    TRIVIAL_SEPARATION x |μ_triv − 1| when a second multiplier lies inside it, 0 otherwise. Two
    multipliers both at rounding level (n eps max(1, |μ|max): an exactly neutral mode and the
    trivial one) are no confusion: the neutral-factor handling of the tests applies to them."""
    d = np.sort(np.abs(np.asarray(mu) - 1.0))
    if d.size < 2:
        return 0.0
    band = 10 * d.size * np.finfo(float).eps * max(1.0, float(np.abs(mu).max()))
    r = TRIVIAL_SEPARATION * float(d[0])
    return r if band < d[1] < r else 0.0


def _trivial_unidentified(ev) -> str | None:
    """Why a branch point of cycles cannot be resolved, or None.

    At the two corrected points of its step the trivial multiplier must be identified
    (:func:`_trivial_confusion` = 0), or a multiplier outside the larger confusion radius R of the
    two must change the sign of Π (μ − 1) over that step (the same number of them at both ends).
    Else the sign change of the test may be the trivial multiplier's own error passing a slow or
    neutral spectator: the event is unresolved (f820 at's scaled corrector: |μ_triv − 1|
    up to 6e-9 beside a spectator at 1 − 6.28e-10 gave two converged false BPCs)."""
    ends = ev.data.get("step_ends") or ev.data.get("bracket_ends")
    if not ends or any(q.data is None or "multipliers" not in q.data for q in ends):
        return None
    R = max(float(q.data.get("trivial_confusion", 0.0)) for q in ends)
    if R <= 0:
        return None
    signs, counts = [], []
    for q in ends:
        mu = np.asarray(q.data["multipliers"])
        f = (mu - 1.0)[(np.abs(mu) >= RESOLVED_REL * max(1.0, float(np.abs(mu).max())))
                       & (np.abs(mu - 1.0) > R)]
        counts.append(f.size)
        signs.append(np.sign(np.cos(float(np.sum(np.angle(f.astype(complex)))))) if f.size else 1.0)
    if counts[0] == counts[1] and signs[0] != signs[1]:
        return None
    return (f"trivial multiplier not identified: at the corrected points of the step a second "
            f"multiplier lies within {TRIVIAL_SEPARATION:g} x |μ_triv − 1| of 1 (radius {R:.1e}) "
            "and no multiplier outside that radius crosses +1; the sign change may be the error of "
            "the trivial multiplier passing a slow or neutral spectator (finer mesh or smaller "
            "corrector tolerance)")


def _multiplier_rounding(trivial_error: float, mu: np.ndarray) -> float:
    """Accuracy of the multipliers: 10 x max(|μ_triv − 1|, n eps max(1, |μ|max)). A factor μ ± 1
    or μ_i μ_j − 1 below it is at that accuracy (an exactly neutral mode gives μ = 1): left out of
    the sign of the test functions and of the crossing count."""
    return 10 * max(float(trivial_error),
                    max(mu.size, 1) * np.finfo(float).eps * max(1.0, float(np.abs(mu).max(initial=0))))


def continue_orbits(problem: PeriodicOrbitProblem, z0: np.ndarray, settings: ContinuationSettings, *,
                    direction: np.ndarray | None = None, bounds: Mapping[str, tuple] | None = None,
                    tests: tuple[str, ...] = ("lpc", "pd", "ns", "bpc"), remesh_every: int | None = None,
                    period_max: float | None = None, fix_start: bool = True) -> Curve:
    """Pseudo-arclength branch of periodic orbits from z0 = (nodes, T, p).

    ``direction``: initial tangent guess (default: +p). ``fix_start``: first correct z0 at fixed
    p (Newton on the square collocation system, phase against z0 itself) — needed when z0 comes
    from a predictor (Hopf normal form, PD doubling). ``remesh_every``: re-equidistribute the mesh
    every that many points (None: fixed mesh, declared). ``period_max``: stop when T exceeds it
    (homoclinic approach). ``bounds``: {parameter name and/or "T": (lo, hi)}; any other key is
    refused (it used to be dropped without a word, so ``{"p": ...}`` bounded nothing).
    """
    unknown = set(tests) - {"lpc", "pd", "ns", "bpc"}
    if unknown:
        raise OptionError(f"continue_orbits: unknown test(s) {sorted(unknown)}",
                          fix="tests among 'lpc', 'pd', 'ns', 'bpc'")
    pb = problem
    if bounds is not None:
        if not isinstance(bounds, Mapping):
            raise OptionError(f"continue_orbits: bounds={bounds!r} must be a dict",
                              fix=f"bounds={{{pb.parameter!r}: (lo, hi)}} and/or {{'T': (lo, hi)}}")
        bad = [k for k in bounds if k not in (pb.parameter, "T")]
        if bad:
            raise OptionError(f"continue_orbits: bounds on unknown name(s) {bad}",
                              why="only the continuation parameter and the period T can be bounded",
                              fix=f"keys {pb.parameter!r} and/or 'T'."
                                  + did_you_mean(str(bad[0]), (pb.parameter, "T")))
    z0 = np.asarray(z0, float)
    pb.set_reference(pb.split(z0)[0])
    if fix_start:
        z0 = _correct_fixed_p(pb, z0, settings)
    guard = _CollapseGuard(pb, z0, settings.ds_max)
    # arclength norm units, a running maximum over the accepted points (r052k4)
    units = list(_orbit_units(pb, z0, settings.ds_max))
    notes = [f"periodic orbits of {pb.sys.origin} in {pb.parameter}: orthogonal collocation, "
             f"ntst = {pb.mesh.ntst}, ncol = {pb.mesh.ncol} (Gauss points), integral phase condition",
             "mesh: " + ("uniform, fixed" if remesh_every is None else
                         f"re-equidistributed every {remesh_every} points on |u^(ncol)|^(1/(ncol+1)) "
                         "(density floor 1e-3 of its maximum), then re-corrected on the arclength "
                         "hyperplane; each point keeps the mesh it was computed on in "
                         "data['mesh'] (read it with problem.on_mesh(point.data['mesh'])), and the "
                         "problem ends on the mesh of the last point"),
             "arclength norm: node j of variable i weighted (p_unit / u_i)^2 / npts (discrete L2 "
             "in τ, each variable in its own units u_i = its largest |u| over the nodes, against "
             "p_unit = max(|p|, ds_max)), each the largest met on the curve so far (from the start "
             "point, raised at every accepted point, never lowered); T and p weight 1",
             # a limitation, stated
             f"resolution of the curve: steps up to ds_max = {settings.ds_max:g}; events are found "
             "from sign changes between consecutive points, so two events of one test inside a "
             "step (e.g. two folds of cycles closer than the step) leave no sign change and are "
             "not reported; lower ds_max to resolve features smaller than the step",
             "corrector residual: max_i |H_i| / s_i, s_i = Σ_j |H_z,ij| (|z_j| + u_j) row by row "
             "(u_j: each state variable's largest |u| over the start nodes, T and p at the start)",
             "Floquet multipliers from the collocation monodromy (condensation); "
             "|μ_triv − 1| (error of the trivial multiplier only) and the Liouville defect "
             "(product of all multipliers against exp(T ∫ tr J)) stored on every point; multipliers below "
             f"{RESOLVED_REL:g} x max(1, |μ|max) are unresolved (count stored) and left out of the tests",
             f"corrector polish: after the scaled criterion, up to {ORBIT_POLISH} Newton steps, "
             "each kept while it lowers the scaled residual tenfold and is shorter than the "
             "previous Newton step (the multipliers are as accurate as the residual)",

             f"collapse guard: a corrected point whose amplitude (max over the period of "
             f"|u_i − mean u_i| in each variable's own units) is below {ORBIT_COLLAPSE_REL:g} x "
             f"the largest on the curve ('{COLLAPSED}'), or whose multiplier closest to 1 is "
             f"farther than {TRIVIAL_LOST:g} from 1 ('{NOT_AN_ORBIT}'), is refused like a corrector "
             "failure (step halved); the curve then stops with that status, never converged",
             "trivial multiplier: identified at a point when the multiplier closest to 1 is "
             f"closer by {TRIVIAL_SEPARATION:g}x than every other above rounding; otherwise a "
             "branch point of cycles whose sign change no multiplier clearly away from 1 explains "
             "is unresolved (status 'trivial multiplier not identified'), never converged",
             f"stability: 'unstable' counts nontrivial |μ| > 1 + {MARGINAL_MULTIPLIER_TOL:g}; "
             f"||μ| − 1| <= {MARGINAL_MULTIPLIER_TOL:g} is near-marginal (stored as 'marginal', listed "
             "below), not counted"]
    all_points, all_events, all_rej, all_ref = [], [], [], []
    t_dir = direction
    remaining = settings.max_points
    cv = None
    while True:
        seg = settings if remesh_every is None else _with_points(settings, min(remesh_every, remaining))
        cv = _run_segment(pb, z0, seg, t_dir, tests, bounds, period_max, guard, units)
        off = len(all_points) - (1 if all_points else 0)
        pts = cv.points if not all_points else cv.points[1:]
        for p_ in pts:
            p_.s += all_points[-1].s if all_points else 0.0
        all_points += pts
        for e in cv.events:
            e.between = (e.between[0] + off, e.between[1] + off)
        all_events += cv.events
        all_rej += cv.rejected
        all_ref += cv.refused
        remaining -= len(cv.points) - 1
        if remesh_every is None or remaining <= 0 or not cv.stop_reason.startswith("max_points"):
            break
        last = cv.points[-1]
        old_mesh = pb.mesh
        z_new, t_new = pb.remesh(last.z, pb.equidistributed_mesh(pb.split(last.z)[0]), last.tangent)
        drv = ArclengthDriver(pb.residual, pb.jacobian, settings,
                              weights=_orbit_weights(pb, units),
                              scale=_orbit_scale(pb, z_new, settings.ds_max), polish=ORBIT_POLISH)
        pb.set_reference(pb.split(z_new)[0])
        try:
            # re-correct on the hyperplane through the interpolated point (arclength corrector)
            z0 = drv.correct(z_new, t_new / drv.norm(t_new))[0]
            out = guard.check(pb, z0, None)
            if out:
                raise ConvergenceError(out[1])
            t_dir = t_new
        except ConvergenceError as e:
            # remeshing refused: keep the previous mesh and point (declared in the notes)
            notes.append(f"remesh refused after point {len(all_points) - 1} "
                         f"({str(e).splitlines()[0]}); mesh kept")
            pb.set_mesh(old_mesh)
            pb.set_reference(pb.split(last.z)[0])
            z0, t_dir = last.z, last.tangent
    guarded = [(ds, why) for ds, why in all_ref if why.startswith((COLLAPSED, NOT_AN_ORBIT))]
    if guarded:
        # every refusal by the collapse guard is named, also when smaller steps then
        # went on along the branch (the stop reason names it when the curve ends on it)
        notes.append(f"collapse guard refused {len(guarded)} corrected step(s): "
                     + "; ".join(f"ds = {ds:.3g}: {why.split(':')[0]}" for ds, why in guarded[:5])
                     + (" ..." if len(guarded) > 5 else ""))
    near = [(i, q.data["marginal"]) for i, q in enumerate(all_points)
            if q.data is not None and len(q.data.get("marginal", ()))]
    if near:
        shown = "; ".join(f"point {i}: " + ", ".join(f"{m:.10g}" for m in ms) for i, ms in near[:5])
        notes.append(f"near-marginal multipliers on {len(near)} point(s), not counted unstable: {shown}"
                     + (" ..." if len(near) > 5 else ""))
    out = Curve(kind="periodic orbit", names={pb.parameter: pb.nu + 1, "T": pb.nu},
                points=all_points, events=all_events, rejected=all_rej, refused=all_ref,
                stop_reason=cv.stop_reason if remaining > 0 else f"max_points = {settings.max_points} reached",
                settings=settings, notes=notes, context=pb)
    return out


def _with_points(cfg: ContinuationSettings, k: int) -> ContinuationSettings:
    from dataclasses import replace
    return replace(cfg, max_points=max(1, k))


def _correct_fixed_p(pb: PeriodicOrbitProblem, z: np.ndarray, cfg: ContinuationSettings) -> np.ndarray:
    """Newton on the collocation system at fixed p (square: nodes + T)."""
    z = z.copy()
    pb.set_reference(pb.split(z)[0])
    scale = _orbit_scale(pb, z, cfg.ds_max)           # row by row, as the corrector
    step = np.inf
    for k in range(cfg.max_newton + 1):
        r = pb.residual(z)
        err = float(np.max(np.abs(r) / scale(z)))
        if err <= cfg.tolerance:
            return _polish_fixed_p(pb, z, err, scale, step)
        if k == cfg.max_newton or not np.isfinite(err):
            break
        A = pb.jacobian(z, with_p=False).tocsc()
        dz = spla.spsolve(A, -r)
        step = float(np.linalg.norm(dz))
        z[:pb.nu + 1] += dz
    raise ConvergenceError(f"periodic orbit: fixed-parameter Newton not converged (max|R|/scale = "
                           f"{err:.2e}, row by row)",
                           fix="smaller predictor amplitude, finer mesh, or larger max_newton")


def _polish_fixed_p(pb: PeriodicOrbitProblem, z: np.ndarray, err: float, scale,
                    step: float = np.inf) -> np.ndarray:
    """The corrector polish of ArclengthDriver (driver.POLISH_DROP) for the fixed-p Newton: a step
    is kept when it lowers the scaled residual by POLISH_DROP and is shorter than the previous
    Newton step ``step``."""
    from .driver import POLISH_DROP
    for _ in range(ORBIT_POLISH):
        try:
            dz = spla.spsolve(pb.jacobian(z, with_p=False).tocsc(), -pb.residual(z))
        except (RuntimeError, np.linalg.LinAlgError, FloatingPointError):
            break
        if not float(np.linalg.norm(dz)) < step:
            break
        step = float(np.linalg.norm(dz))
        zt = z.copy()
        zt[:pb.nu + 1] += dz
        rt = pb.residual(zt)
        if not (np.all(np.isfinite(dz)) and np.all(np.isfinite(rt))):
            break
        et = float(np.max(np.abs(rt) / scale(zt)))
        if et * POLISH_DROP > err:
            break
        z, err = zt, et
    return z


def _pair_accuracy(pb, z: np.ndarray, pair: np.ndarray, zero: float) -> float:
    """Accuracy of a pair of multipliers: the multiplier accuracy ``zero`` (_multiplier_rounding)
    divided by the eigenvalue condition s = |y^H x| / (‖y‖ ‖x‖) of the worse of the two (left y,
    right x eigenvectors of the monodromy at z). A near-defective pair (s -> 0) has a large one."""
    P, ls = pb.monodromy(z)
    w, vl, vr = sla.eig(P, left=True, right=True)
    w = w * np.exp(ls)
    s = []
    for m in pair:
        k = int(np.argmin(np.abs(w - m)))
        y, x = vl[:, k], vr[:, k]
        s.append(abs(np.vdot(y, x)) / max(float(np.linalg.norm(y) * np.linalg.norm(x)), 1e-300))
    smin = min(s)
    return float(zero / smin) if smin > 0 else np.inf


def _orbit_scale(pb, z0: np.ndarray, ds_max: float = 0.0):
    """Corrector residual scale of an orbit curve, row by row: the size of the terms of
    each collocation, periodicity and phase row, Σ_j |H_z,ij| (|z_j| + u_j), with units u_j from
    the start point (each node: its |u|, a node at rounding level of its variable the variable's
    largest |u|; T: its start value; p: at least ds_max). 0.5.0 tested max|H| <= tolerance, absolute: void for a state in small units, out of
    reach for large ones."""
    groups = np.tile(np.arange(pb.n), pb.mesh.npts)
    return term_scale(pb.jacobian, state_units(z0, pb.nu, groups, n_par=1, par_floor=ds_max))


def _orbit_units(pb, z0: np.ndarray, ds_max: float) -> tuple[np.ndarray, float]:
    """Units of the arclength norm of an orbit curve at the point z0 (-P5
    leftover): per variable its largest |u| over the nodes (driver.state_units: a zero component
    takes the state's size, never an absolute 1, D7), and p_unit = max(|p|, ds_max). The curve
    keeps their running maximum (``_grow_units``)."""
    groups = np.tile(np.arange(pb.n), pb.mesh.npts)
    u = state_units(z0, pb.nu, groups, n_par=1, par_floor=ds_max)
    return u[:pb.nu].reshape(pb.mesh.npts, pb.n).max(axis=0), float(u[-1])


def _grow_units(pb, units: list, z: np.ndarray, ds_max: float) -> bool:
    """Raise the arclength units to the running maximum with the point z (review
    r052i_adv 4); True when one of them grew. Units fixed at the start point made a branch started
    near a Hopf point (amplitude r0) move its amplitude by about r0 per step, so it needed ~1/r0
    points to reach a fold of cycles (r0 = 1e-4: none in 300 points; 0.5.1: 31). Units that only
    grow follow the branch away from the Hopf point and never shrink back towards it (the
    spurious fold of cycles of per-point units came from units shrinking with the
    amplitude)."""
    per_var, p_unit = _orbit_units(pb, z, ds_max)
    new_var, new_p = np.maximum(units[0], per_var), max(units[1], p_unit)
    grew = bool(np.any(new_var > units[0])) or new_p > units[1]
    units[0], units[1] = new_var, new_p
    return grew


def _orbit_weights(pb, units: tuple[np.ndarray, float]) -> np.ndarray:
    """Diagonal arclength weights: node j of variable i weighs (p_unit / u_i)^2 / npts, T and p
    weigh 1. The state is measured in its own units against the parameter's: in raw units a
    state of unit 1e-8 was invisible beside p, so at a fold of cycles (dp/ds -> 0) the step could
    not turn and the curve stopped there. Units scaled with the state make the curve in scaled
    variables, and so every step and event, the same at every state unit. Units read at each
    accepted point were tried first: the norm then followed the amplitude down towards a Hopf
    point and an extra, unconverged fold of cycles appeared near it; units fixed at the start
    point then could not follow a branch growing away from a Hopf point; the units are
    now the running maximum over the accepted points (r052k4)."""
    # (that first version: F902 reported an lpc at p = -0.0148)
    per_var, p_unit = units
    w_state = np.tile((p_unit / per_var) ** 2, pb.mesh.npts) / pb.mesh.npts
    return np.concatenate([w_state, [1.0, 1.0]])


def _run_segment(pb, z0, cfg, t_dir, tests, bounds, period_max, guard, units) -> Curve:
    nu = pb.nu

    def H(z):
        return pb.residual(z)

    def Hz(z):
        return pb.jacobian(z)

    def data(z):
        mu, err, it = pb.multipliers(z)
        nontriv = np.delete(mu, it)
        # multipliers below RESOLVED_REL x max(1, |μ|max) are not resolved by the product of the
        # interval maps (round-off ~ eps |μ|max): excluded from the test functions (declared)
        keep = np.abs(nontriv) >= RESOLVED_REL * max(1.0, float(np.abs(mu).max()))
        dist = np.abs(nontriv) - 1.0
        zero = _multiplier_rounding(err, mu)
        return {"multipliers": mu, "trivial_error": err, "nontrivial": nontriv[keep],
                # radius about 1 where a multiplier may be the trivial one
                "trivial_confusion": _trivial_confusion(mu),
                "liouville_defect": float(pb.liouville_defect),
                # k > 1: the point is k laps of an orbit of period T/k
                "repetitions": pb._repetitions(z, err)[0],
                "unresolved": int(np.sum(~keep)),
                "unstable": int(np.sum(dist > MARGINAL_MULTIPLIER_TOL)),
                # every nontrivial multiplier, the unresolved ones included: a crossing that the
                # tests cannot see is then reported as an unresolved crossing (H1, o01)
                "crossing_count": int(np.sum(dist > zero)), "factor_zero": zero,
                # accuracy of one multiplier near the unit circle, whatever the others (GP3):
                # sets the location uncertainty of an event (driver.LOCATION_REL)
                "factor_floor": 10 * max(err, nontriv.size * np.finfo(float).eps),
                "marginal": nontriv[np.abs(dist) <= MARGINAL_MULTIPLIER_TOL],
                "mesh": pb.mesh}

    def t_lpc(pt: CurvePoint) -> float:
        return float(pt.tangent[-1])

    def t_pd(pt: CurvePoint) -> Factors:
        return Factors(pt.data["nontrivial"] + 1.0, pt.data["factor_zero"], pt.data["factor_floor"])

    def t_ns(pt: CurvePoint) -> Factors | float:
        mu = pt.data["nontrivial"]
        if mu.size < 2:
            return 1.0
        return Factors((mu[:, None] * mu[None, :] - 1.0)[np.triu_indices(mu.size, 1)],
                       pt.data["factor_zero"], pt.data["factor_floor"])

    def t_bpc(pt: CurvePoint) -> Factors:
        return Factors(pt.data["nontrivial"] - 1.0, pt.data["factor_zero"], pt.data["factor_floor"])

    all_t = {"lpc": t_lpc, "pd": t_pd, "ns": t_ns, "bpc": t_bpc}

    def classify(name, ev):
        mu = ev.point.data["nontrivial"]
        if name == "lpc":
            return "lpc", None
        if mu.size == 0:
            # K5: was a bare "argmin of an empty sequence"
            return None, "no resolved nontrivial multiplier at the located point"

        def pick(dist, fac):
            # the factor that changed sign across the bracket (the critical factor the driver
            # followed), the closest to 0 among them; the closest overall can be a slow or neutral
            # spectator (GPT review of 0.5.0, GP3). When no factor is identified the
            # class rests on the closest one only: the event is then not converged.
            f = flipped(ev, mu, "nontrivial", fac)
            if f is not None and (f & np.isfinite(dist)).any():
                return np.where(f, dist, np.inf)
            if ev.converged:
                ev.converged = False
                ev.reason = ("no multiplier factor changed sign across the bracket: the class "
                             "rests on the factor closest to 0, which may be a spectator")
            return dist

        if name == "bpc":
            # a fold of cycles also puts a multiplier at +1: reported once, as lpc
            if "tp_sign_change" in ev.data:
                return None, "coincides with a fold of cycles"
            k = int(np.argmin(pick(np.abs(mu - 1.0), lambda m: m - 1.0)))
            ev.data["critical_distance"] = float(abs(mu[k] - 1.0))
            ev.detail = f"second multiplier μ = {mu[k].real:+.10f} at +1 (branch point of cycles)"
            # the factor μ − 1 is the one the trivial multiplier can be mistaken for
            # (PD: μ + 1, NS: a conjugate pair, are not: a real pair at 1 is a neutral saddle)
            ev.data.pop("status", None)              # set again on a re-classification
            why = _trivial_unidentified(ev)
            if why is not None:
                ev.converged, ev.reason = False, why
                ev.data["status"] = "trivial multiplier not identified"
            return "bpc", None
        if name == "pd":
            k = int(np.argmin(pick(np.abs(mu + 1.0), lambda m: m + 1.0)))
            ev.data["multiplier"] = mu[k]
            ev.data["critical_distance"] = float(abs(mu[k] + 1.0))
            ev.detail = f"μ = {mu[k].real:+.10f}{mu[k].imag:+.1e}i, |μ_triv − 1| = {ev.point.data['trivial_error']:.1e}"
            return "pd", None
        prod = np.abs(mu[:, None] * mu[None, :] - 1.0) + np.diag(np.full(mu.size, np.inf))
        # pairs of two multipliers at 1 within accuracy (exactly neutral modes) are no crossing
        neutral = np.abs(mu - 1.0) <= ev.point.data["factor_zero"]
        prod[np.ix_(neutral, neutral)] = np.inf
        if not np.isfinite(prod).any():
            return None, "every multiplier is at 1 within accuracy"
        prod = pick(prod, lambda m: m[:, None] * m[None, :] - 1.0)
        i, j = np.unravel_index(np.argmin(prod), prod.shape)
        pair = mu[[i, j]]
        ev.data["critical_distance"] = float(np.abs(np.abs(pair) - 1.0).max())
        ev.data["classification"] = (f"Neimark-Sacker if |Im μ| > hopf_imag_tol = "
                                     f"{cfg.hopf_imag_tol:g} x max(1, |μ|) for the pair whose product "
                                     "minus 1 changed sign across the bracket (closest to 1 among "
                                     "them), else neutral saddle cycle")
        # same relative threshold as the Hopf/neutral-saddle split of equilibria (was an absolute
        # 1e-8, identical for |μ| <= 1)
        if abs(pair[0] - np.conj(pair[1])) > _CONJUGATE_TOL * max(1.0, float(np.abs(pair).max())):
            # μ and 1/μ of a complex quadruple: the product is 1 off the unit circle
            return None, (f"neutral saddle cycle (pair {pair[0]:.4g}, {pair[1]:.4g} has product 1 "
                          "and is not conjugate)")
        if np.all(np.abs(pair.imag) > cfg.hopf_imag_tol * max(1.0, float(np.abs(pair).max()))):
            # the imaginary part against the accuracy of the pair: two PD
            # crossings 1e-7 apart with a nonnormal coupling K = 1e2 gave a near-double real pair
            # at -1 that rounding split into a complex pair (|Im μ| ~ 1e-6), reported as a converged
            # Neimark-Sacker. Accuracy of each multiplier: factor_zero / s, s = |y^H x| / (‖y‖ ‖x‖)
            # the condition of the eigenvalue (left y, right x eigenvectors of the monodromy)
            acc = _pair_accuracy(pb, ev.point.z, pair, float(ev.point.data["factor_zero"]))
            if float(np.abs(pair.imag).max()) <= acc:
                return None, (f"unresolved: the pair {pair[0]:.10g} has |Im μ| = "
                              f"{float(np.abs(pair.imag).max()):.1e} within its accuracy {acc:.1e} "
                              "(eigenvalue condition of the pair): a double period doubling, a "
                              "1:2 or 1:1 resonance or a Neimark-Sacker point cannot be told apart "
                              "at this accuracy; not reported as Neimark-Sacker")
            ang = float(abs(np.angle(pair[0])))
            ev.data.update(multiplier=pair[0], angle=ang)
            ev.detail = (f"μ = exp(±{ang:.10f} i), |μ| = {abs(pair[0]):.12f}, "
                         f"|μ_triv − 1| = {ev.point.data['trivial_error']:.1e}")
            return "ns", None
        return None, f"neutral saddle cycle (real pair {pair[0].real:.4g}, {pair[1].real:.4g})"

    def on_accept(pt):
        pb.set_reference(pb.split(pt.z)[0])
        guard.seen(pb, pt.z)
        if _grow_units(pb, units, pt.z, cfg.ds_max):
            w[:] = _orbit_weights(pb, units)      # the driver reads its weights at each use

    def accept(pt):
        return guard.check(pb, pt.z, pt.data)

    def stop(pt):
        T = pt.z[nu]
        if period_max is not None and T > period_max:
            return f"T = {T:.6g} > period_max = {period_max:g}"
        return None

    # norm: discrete L2 in τ on the nodes, each variable in its own units (running maximum over
    # the accepted points) against the parameter's (declared in the notes; lot
    #), 1 on T and p
    w = _orbit_weights(pb, units)
    drv = ArclengthDriver(H, Hz, cfg, tests={k: all_t[k] for k in tests}, data=data,
                          classify=classify, on_accept=on_accept, accept=accept, weights=w,
                          scale=_orbit_scale(pb, z0, cfg.ds_max),
                          scale_text="(Σ_j |H_z,ij| (|z_j| + u_j), row by row)", polish=ORBIT_POLISH,
                          count_check={"pd", "ns"} <= set(tests) and bool({"lpc", "bpc"} & set(tests)))
    if t_dir is None:
        t_dir = np.zeros(z0.size)
        t_dir[-1] = 1.0
    # bounds keys were checked by continue_orbits (parameter name and/or "T")
    return drv.run(z0, t_dir, kind="periodic orbit", names={pb.parameter: nu + 1, "T": nu},
                   bounds=dict(bounds) if bounds else None, stop=stop)
