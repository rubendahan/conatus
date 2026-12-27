"""Discretization on a terrain-following mapped domain: all Fourier modes coupled, banded in xi.

Domain: RealFourier along the periodic horizontal coordinates x (, y), ``TerrainChebyshev`` along
the vertical (``conatus.ir.terrain``: z = b + (t - b)(1 + xi)/2). The equations are the physical
ones (``lap``, ``grad``, ``div``, ``diff`` in x, y, z); each physical derivative is written by the
chain rule,

    dz = J dxi,      dx|_z = dx|_xi + (A_x + B_x xi) dxi,      dV = H dxi dx,

and compiled into sparse operators on the coefficients c[k, n] (complex Fourier modes
|k_d| <= N_d/2 - 1 of real fields, Chebyshev T_n / ultraspherical C^(lam)_n along xi), exactly as
the flat Cartesian discretizer does per Fourier group (Olver–Townsend: derivatives raise lam,
conversions S, multiplication by xi tridiagonal) -- but the metric functions J, A, B, H of x are
**convolutions** in k: the Fourier modes are coupled.

Choice: the metric terms are **implicit**, in one coupled sparse
system for the whole domain (no splitting of the metric into an explicit correction): along xi
the bandwidth is the one of the flat channel plus one (metric polynomial of degree <= 1 in xi,
exact); along k it is the number of kept Fourier coefficients of the metric (reported by
``explain()``). Rationale: no stability or convergence condition on the wall slope (a split
explicit metric converges only for small slopes and would make every LBVP an iteration), the
same IR and the same tau recipe as the flat channel, and a flat map gives back the flat
operator (block diagonal in k). Cost: one sparse LU of the coupled system (SuperLU) instead of
one banded solve per group; refused above MAX_COUPLED_UNKNOWNS / MAX_COUPLED_NNZ (measured
costs in the guide).

Non-constant coefficients (given fields) are functions of (x, xi): 2D coefficients, multiplied
as a sum over Fourier offsets of Chebyshev multiplication operators; the metric and every NCC
are checked against ``ncc_tail_tol`` and refused if under-resolved. Explicit terms of an
IVP (and data) are evaluated pointwise on the dealiased physical grid (x_j, z(x_j, xi_l)).

Supported: LBVP (``plan.solve()``), EVP (``conatus.eigenvalues(plan)``, one coupled "group"),
IVP (``TerrainSimulation`` in :mod:`conatus.model.terrain_simulation`: SBDF1-4, RK111/222/443;
time-dependent boundary data imposed at the stage time). Refused with a message: traces other than at the two surfaces, integrals along x
at fixed z, curl/cross, conj, complex Fourier, GPU.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import structural_rank

from ..errors import (DiscretizationError, DtypeError, OptionError, RankError, UnderResolvedWarning,
                      UnsupportedError, warn_user)
from .._calls import Record, call, recorded
from ..ir import expr as E
from ..ir.bases import RealFourier
from ..ir.domain import Domain
from ..ir.problem import EVP, IVP, LBVP, Problem
from ..ir.tails import VARIATION_FLOOR
from ..ir.terrain import TerrainChebyshev, is_terrain
from ..reference.evaluate import on_grid
from ..tolerances import NCC_ROUNDING, NCC_TAIL_TOL, OFFSET_ROUNDING
from . import ultraspherical as us
from .rounding import CoefficientRounding, Perturbation, added_terms, rounding_window, smooth_shapes
from .ultraspherical import _round_up
from .compiler import _comps, eigen_split
from .conditioning import LargestAnswer, at_rounding_distance, judge_solve
from .divergence_tau import at_values
from .wall_value import judge_again, judge_wall_values
from .equation_scale import equation_residual, solve_scaled
from .param_keys import check_param_keys, check_param_values
from .projection import projected_equations, size_projection, term_factors, trace_factors, varies_along
from .plan import GroupMatrices, data_snapshot, one_version, solution_statement
from .terrain_expr import _DOC, DATA, Ent, _scalar, _TerrainExpressionCompiler, _zero

__all__ = ["TerrainPlan", "TerrainSolution", "has_terrain"]

# Size limits of the direct coupled solve (declared in conatus.tolerances.DECLARED, refusal with
# the measured size): the sparse LU of a system that couples every Fourier mode fills in far
# beyond nnz(L). Measured on one CPU core (SuperLU): 2D Stokes 128 x 32 (12 701 unknowns,
# nnz(L) = 4.2e6) ~ 90 s and 1.8 GB; 3D Poisson 24 x 24 x 16 (9 522 unknowns, nnz 9.7e6) ~ 16 s and
# 1.1 GB. Raise them (module attributes) knowingly.
MAX_COUPLED_UNKNOWNS = 100_000   # checked before assembly (the operators alone would not fit)
MAX_COUPLED_NNZ = 10_000_000     # nnz(L) + nnz(M), checked before any factorization


def has_terrain(problem: Problem) -> bool:
    """True if a variable of ``problem`` lives on a terrain-following basis."""
    for v in problem.variables:
        if v.domain is not None and any(is_terrain(b) for b in v.domain.bases):
            return True
    return False


@dataclass
class NCCRecord:
    """How one non-constant coefficient was expanded on the mapped domain: Fourier offsets and
    Chebyshev coefficients used, sampled tails and the accepted level."""
    name: str
    fourier: int          # Fourier offsets used
    cheb: int             # Chebyshev coefficients used
    tail_f: float
    tail_z: float
    tol: float
    constant: bool = False   # its variation is within its rounding, negligible
    hidden: bool = False     # that rounding hides whether the grid resolves it (warned)

    def floor_tails(self) -> list[tuple[float, str]]:
        """NCC report protocol: the larger of the two sampled tails."""
        return [(max(float(self.tail_f), float(self.tail_z)), self.name)]

    def explain(self) -> str:
        """Sizes, sampled tails and accepted level of the NCC, one line."""
        s = (f"NCC {self.name}: {self.fourier} Fourier offsets x {self.cheb} Chebyshev "
             f"coefficients, sampled tails {self.tail_f:.1e} (Fourier) / {self.tail_z:.1e} "
             f"(Chebyshev), accepted up to ncc_tail_tol = {self.tol:g}")
        if self.constant:
            s += ("; its variation is within the rounding of its evaluation, negligible beside it: "
                  "kept, not judged")
        elif self.hidden:
            s += ("; within the rounding of its evaluation, set by a large constant in its data: whether the grid resolves it "
                  "cannot be judged")
        return s


class TerrainPlan(_TerrainExpressionCompiler):
    """Discretized problem on a terrain-following mapped domain (one coupled sparse system)."""

    def __init__(self, problem: Problem, ncc: Mapping[E.Field, Any] | None = None,
                 params: Mapping[str, Any] | None = None, ncc_cutoff: float | None = None,
                 assembly: str = "direct", ncc_tail_tol: float = NCC_TAIL_TOL) -> None:
        self._check_options(assembly, ncc_cutoff)
        self.problem = problem
        self.ncc_tail_tol = us.check_tail_tol(ncc_tail_tol)
        self.variables = tuple(problem.variables)
        self.V = self.vars = frozenset(self.variables)
        self._read_domain()
        self._number_fourier_modes()
        self._read_parameters(params)
        self.eigenvalue = problem.eigenvalue if isinstance(problem, EVP) else None
        self._read_ncc(ncc)
        self._calls = Record()              # the user callables in the operator, with their values
        with self._calls.recording():       # the divergence tau suits the values and data of this plan
            self.problem = problem = at_values(problem, params, ncc)
        judge_wall_values(self, problem, ncc)
        # constructor options kept to rebuild the plan when solve(data) changes a coefficient
        self._plan_kw = dict(ncc_cutoff=ncc_cutoff, assembly=assembly, ncc_tail_tol=ncc_tail_tol)
        self._expand_metric()
        self._conv_cache: dict = {}
        self._ccache: dict = {}
        self._dcache: dict = {}
        self._flat: dict = {}           # given field -> its data do not vary along xi
        self._perturb: Callable | None = None    # rounding of every value (discretize.rounding), or None
        self._measuring = False                  # this view evaluates changed data or values
        self._least: dict = {}                   # given field -> its smallest sampled value
        self._ncc_ops: dict = {}
        self.ncc_reports: dict[str, NCCRecord] = {}
        # relative Nyquist amplitude of each given field sampled on the N grid (the kept modes
        # |k| <= N/2 - 1 drop it: energy there is aliasing that the tail of the kept modes misses)
        self._nyquist: dict[E.Field, tuple[float, float]] = {}
        self._state: dict | None = None
        self.taus = {n.args[0] for eq in problem.equations for n in eq.lhs.walk()
                     if isinstance(n, E.Lift) and isinstance(n.args[0], E.Field)}
        self.groups = [("coupled",)]
        self._gm: GroupMatrices | None = None
        self._layout()

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _check_options(assembly: str, ncc_cutoff: float | None) -> None:
        """Refuse the options of the flat plans that have no meaning on a mapped domain."""
        if assembly != "direct":
            raise OptionError(f"assembly={assembly!r} on a mapped domain",
                              why="the Fourier modes are coupled by the metric: there is one "
                                  "system, nothing to interpolate between wavenumbers",
                              fix="drop assembly=", doc=_DOC)
        if ncc_cutoff is not None:
            raise OptionError("ncc_cutoff= on a mapped domain",
                              why="a truncation of the 2D (Fourier x Chebyshev) coefficients is "
                                  "not implemented; nothing is truncated",
                              fix="drop ncc_cutoff= (or declare ncc_tail_tol=)", doc=_DOC)

    def _read_domain(self) -> None:
        """The union domain of the problem: one TerrainChebyshev basis along the vertical and
        even-sized RealFourier bases along the periodic coordinates of the terrain map."""
        dom = None
        for v in self.variables:
            dom = Domain.union(dom, v.domain)
        for eq in self.problem.equations:
            dom = Domain.union(dom, eq.domain)
        self.domain = dom
        cs = dom.coordsys
        if cs.curvilinear:
            raise UnsupportedError("terrain-following map in curvilinear coordinates", doc=_DOC)
        self.coords = tuple(cs.coords)
        zb = [b for b in dom.bases if is_terrain(b)]
        if len(zb) != 1:
            raise DiscretizationError("a mapped domain needs exactly one TerrainChebyshev basis")
        self.zb: TerrainChebyshev = zb[0]
        self.zc = self.zb.coord
        self.terrain = self.zb.terrain
        self.fdirs = []
        for c in self.coords:
            if c == self.zc:
                continue
            b = dom.basis(c)
            if not isinstance(b, RealFourier):
                raise UnsupportedError(f"mapped domain: {c.name} must be RealFourier, got {b!r}",
                                       doc=_DOC)
            if b.size % 2 or b.size < 4:
                raise DiscretizationError(f"{b!r}: an even Fourier size >= 4 is required")
            self.fdirs.append((c, b))
        if tuple(c.name for c, _ in self.fdirs) != self.terrain.names:
            raise DiscretizationError("the periodic coordinates of the domain and of the terrain "
                                      "map differ")

    def _number_fourier_modes(self) -> None:
        """Sizes of the kept complex Fourier modes |k_d| <= N_d/2 - 1 and their flat order."""
        self.Nz = self.zb.size
        self._nr = self.Nz                # rows along xi of the equation being compiled
        self.Ks = [b.size // 2 - 1 for _, b in self.fdirs]
        self.nks = [2 * k + 1 for k in self.Ks]
        self.nk = int(np.prod(self.nks))
        self.Ls = [b.length for _, b in self.fdirs]
        # wavenumber of each flattened mode, per direction
        grids = np.meshgrid(*[np.arange(-k, k + 1) for k in self.Ks], indexing="ij")
        self.kvec = [2 * np.pi * g.ravel() / L for g, L in zip(grids, self.Ls, strict=True)]
        self.k0 = int(np.ravel_multi_index(tuple(self.Ks), tuple(self.nks)))

    def _read_parameters(self, params: Mapping[str, Any] | None) -> None:
        """Values declared on the Parameters, overridden by ``params=``."""
        self.params: dict[str, Any] = {}
        for p in self._parameters():
            if p.value is not None:
                self.params[p.name] = p.value
        if params:
            # a key naming no Parameter of the problem (a typo) was ignored here and the value
            # declared on the Parameter used instead: refused, as by
            # the flat, polar and spherical plans
            check_param_keys(params, {p.name for p in self._parameters()},
                             where="discretize (mapped domain)")
            check_param_values(params, where="discretize (mapped domain)")
            self.params.update(params)

    def _read_ncc(self, ncc: Mapping[E.Field, Any] | None) -> None:
        """Data of the given fields; data for a field the problem does not use is refused (same
        rule as the flat plans)."""
        problem = self.problem
        used = frozenset(f for eq in problem.equations for side in (eq.lhs, E.as_expr(eq.rhs))
                         for f in side.free_fields())
        stray = sorted(f.name for f in (ncc or {}) if f not in used)
        if stray:
            raise DiscretizationError(
                f"ncc given for field(s) not used by the problem: {', '.join(stray)}",
                fix="remove them from ncc= (or check the field names)", doc=_DOC)
        self._ncc_src = data_snapshot(ncc)
        # callables: resolution.data_alias_probe samples them off the grid
        self._ncc_callables = {f: d for f, d in (ncc or {}).items() if callable(d)}

    def _expand_metric(self) -> None:
        """Fourier coefficients of the metric functions, checked against ncc_tail_tol at this
        resolution (an under-resolved map is refused)."""
        try:
            self.metric, self.metric_reports = self.terrain.metric_coeffs(
                tuple(b.size for _, b in self.fdirs), self.ncc_tail_tol)
        except ValueError as err:
            raise DiscretizationError(str(err), where="terrain map", doc=_DOC) from None

    # ------------------------------------------------------------------ layout
    def _parameters(self):
        out = set()
        for eq in self.problem.equations:
            out |= eq.lhs.free_parameters() | E.as_expr(eq.rhs).free_parameters()
        return out

    def _space(self, dom: Domain | None) -> tuple[int | None, bool]:
        """(lam, f) of a field or equation living on ``dom``."""
        if dom is None:
            return None, False
        has_z = dom.has(self.zc)
        has_f = any(dom.has(c) for c, _ in self.fdirs)
        return (0 if has_z else None), (has_f or has_z)

    def rows(self, lam: int | None, f: bool) -> int:
        """Number of rows of a component with level ``lam`` (None: constant along xi) and
        horizontal dependence ``f``."""
        return (self.nk if f else 1) * (self.Nz if lam is not None else 1)

    def _layout(self) -> None:
        self.var_space, self.var_off = {}, {}
        off = 0
        for v in self.variables:
            lam, f = self._space(v.domain)
            for c in _comps(v.tensorsig):
                self.var_space[(v, c)] = (lam, f)
                self.var_off[(v, c)] = off
                off += self.rows(lam, f)
        self.ncol = off
        if off > MAX_COUPLED_UNKNOWNS:
            raise UnsupportedError(
                f"mapped domain: {off} coupled unknowns > MAX_COUPLED_UNKNOWNS = "
                f"{MAX_COUPLED_UNKNOWNS}",
                why="the metric couples every Fourier mode: one sparse LU of the whole system, "
                    "whose memory and time grow much faster than the number of unknowns",
                fix="lower the resolution (the coupled system holds (2K+1) x N_z coefficients per "
                    "field and per horizontal direction product), or raise "
                    "conatus.discretize.terrain_plan.MAX_COUPLED_UNKNOWNS knowingly", doc=_DOC)

    def wall_lines(self) -> list[tuple[E.Field, np.ndarray]]:
        """(unknown, indices (lines, Nz) into the vector of the coupled system) of each unknown that depends on
        xi, taus left out: one line per component and Fourier mode."""
        out = []
        for v in self.variables:
            starts = [self.var_off[(v, c)] for c in _comps(v.tensorsig) if self.var_space[(v, c)][0] is not None]
            if v not in self.taus and starts:
                first = np.add.outer(starts, self.Nz * np.arange(self.nk)).ravel()
                out.append((v, first[:, None] + np.arange(self.Nz)))
        return out

    # ------------------------------------------------------------------ elementary operators
    def _IF(self, f: bool):
        return sp.identity(self.nk if f else 1, format="csr")

    def _nz(self, e: Ent) -> int:
        """Modes along xi of a component: those of an operator while its equation is compiled with
        extra rows (projection.py), N_z for known values."""
        return self.Nz if DATA in e.blocks else self._nr

    def _IZ(self, lam, n: int | None = None):
        return sp.identity(1 if lam is None else self.Nz if n is None else n, format="csr")

    @staticmethod
    def _left(e: Ent, A, lam, f) -> Ent:
        return Ent(lam, f, {k: A @ b for k, b in e.blocks.items()})

    def bcast_f(self, e: Ent) -> Ent:
        """The component made dependent on the horizontal directions (a horizontal constant
        placed in the mean mode)."""
        if e.f or e.empty:
            return Ent(e.lam, True, e.blocks) if e.empty else e
        col = sp.csr_matrix(([1.0], ([self.k0], [0])), shape=(self.nk, 1))
        return self._left(e, sp.kron(col, self._IZ(e.lam, self._nz(e)), format="csr"), e.lam, True)

    def bcast_z(self, e: Ent) -> Ent:
        """The component made dependent on xi (a constant along xi placed in T_0, level 0)."""
        if e.lam is not None:
            return e
        col = sp.csr_matrix(([1.0], ([0], [0])), shape=(self._nz(e), 1))
        return self._left(e, sp.kron(self._IF(e.f), col, format="csr"), 0, e.f)

    def convert(self, e: Ent, lam: int) -> Ent:
        """The component converted to the ultraspherical level ``lam``."""
        if e.lam == lam:
            return e
        S = us.conversion_chain(self._nz(e), e.lam, lam)
        return self._left(e, sp.kron(self._IF(e.f), S, format="csr"), lam, e.f)

    def add(self, ents: list[Ent]) -> Ent:
        """Sum of components, broadcast to a common horizontal dependence and converted to the
        highest ultraspherical level."""
        ents = [e for e in ents if not e.empty]
        if not ents:
            return _zero()
        f = any(e.f for e in ents)
        zl = [e.lam for e in ents if e.lam is not None]
        lam = max(zl) if zl else None
        out: dict = {}
        for e in ents:
            if f:
                e = self.bcast_f(e)
            if lam is not None:
                e = self.convert(self.bcast_z(e), lam)
            for k, b in e.blocks.items():
                out[k] = b if k not in out else out[k] + b
        return Ent(lam, f, out)

    @staticmethod
    def scale(e: Ent, c: complex) -> Ent:
        """The component multiplied by the number ``c``."""
        if c == 1:
            return e
        if c == 0:
            return _zero()
        return Ent(e.lam, e.f, {k: c * b for k, b in e.blocks.items()})

    def dxi(self, e: Ent) -> Ent:
        """Derivative along the mapped coordinate xi (level lam -> lam + 1)."""
        if e.empty or e.lam is None:
            return _zero()
        D = us.differentiation(self._nz(e), e.lam, 1)
        return self._left(e, sp.kron(self._IF(e.f), D, format="csr"), e.lam + 1, e.f)

    def ximul(self, e: Ent) -> Ent:
        """Multiplication by xi."""
        if e.empty:
            return e
        e = self.bcast_z(e)
        X = us.multiplication_by_t(self._nz(e), e.lam)
        return self._left(e, sp.kron(self._IF(e.f), X, format="csr"), e.lam, e.f)

    def dfourier(self, e: Ent, d: int) -> Ent:
        """Spectral derivative along the horizontal Fourier direction ``d`` (i k)."""
        if e.empty or not e.f:
            return _zero()
        Dk = sp.diags(1j * self.kvec[d], format="csr")
        return self._left(e, sp.kron(Dk, self._IZ(e.lam, self._nz(e)), format="csr"), e.lam, True)

    def _conv(self, a: np.ndarray) -> sp.csr_matrix:
        """Convolution (multiplication by sum_p a_p e^{i k_p x}) on the kept modes; ``a`` holds
        the offsets -P_d..P_d along each direction (shape (2 P_d + 1, ...)). Built in one
        vectorized COO pass: out[k, k - p] = a_p for every kept k and k - p."""
        P = np.array([(s - 1) // 2 for s in a.shape])
        offs = np.argwhere(a != 0)
        if offs.size == 0:
            return sp.csr_matrix((self.nk, self.nk), dtype=complex)
        vals = a[tuple(offs.T)]
        p = offs - P                                            # (np, d)
        K = np.array(self.Ks)
        m = np.stack(np.unravel_index(np.arange(self.nk), tuple(self.nks)), axis=1) - K   # (nk, d)
        src = m[:, None, :] - p[None, :, :]                     # (nk, np, d)
        ok = np.all(np.abs(src) <= K, axis=2)
        r, j = np.nonzero(ok)
        cols = np.ravel_multi_index(tuple((src[r, j] + K).T), tuple(self.nks))
        return sp.csr_matrix((vals[j], (r, cols)), shape=(self.nk, self.nk))

    def metric_conv(self, name: str) -> sp.csr_matrix:
        """Horizontal convolution matrix of the metric function ``name`` (cached)."""
        if name not in self._conv_cache:
            self._conv_cache[name] = self._conv(self.metric[name])
        return self._conv_cache[name]

    def fmul(self, e: Ent, name: str) -> Ent:
        """Multiplication by the metric function ``name`` of the horizontal coordinates."""
        if e.empty:
            return e
        e = self.bcast_f(e)
        C = self.metric_conv(name)
        if C.nnz == 0:
            return _zero()
        return self._left(e, sp.kron(C, self._IZ(e.lam, self._nz(e)), format="csr"), e.lam, True)

    # physical derivatives (chain rule) ----------------------------------------------------
    def pdiff(self, e: Ent, coord) -> Ent:
        """Physical derivative along ``coord`` by the chain rule (J d/dxi vertically; d/dx + A
        d/dxi + B xi d/dxi horizontally)."""
        if e.empty:
            return e
        if coord == self.zc:
            return self.fmul(self.dxi(e), "J")
        d = next((i for i, (c, _) in enumerate(self.fdirs) if c == coord), None)
        if d is None:
            raise DiscretizationError(f"derivative along {coord.name}: not a coordinate of the "
                                      "mapped domain")
        terms = [self.dfourier(e, d)]
        if e.lam is not None:
            g = self.dxi(e)
            n = coord.name
            terms += [self.fmul(g, f"A_{n}"), self.fmul(self.ximul(g), f"B_{n}")]
        return self.add(terms)

    def interp_side(self, e: Ent, pos: float) -> Ent:
        """Value at the surface xi = ``pos`` (the result no longer depends on xi)."""
        if e.empty or e.lam is None:
            return e
        row = sp.csr_matrix(us.evaluation_row(self._nz(e), e.lam, pos).reshape(1, -1))
        return self._left(e, sp.kron(self._IF(e.f), row, format="csr"), None, e.f)

    def integ_z(self, e: Ent) -> Ent:
        """Integral along the physical vertical coordinate (xi integral weighted by the metric
        H)."""
        if e.empty:
            return e
        e = self.bcast_z(self.fmul(e, "H"))
        row = sp.csr_matrix(us.integration_row(self._nz(e), e.lam).reshape(1, -1))
        return self._left(e, sp.kron(self._IF(e.f), row, format="csr"), None, e.f)

    def integ_f(self, e: Ent) -> Ent:
        """Integral over the horizontal periodic directions (mean mode times the periods)."""
        if e.empty:
            return e
        L = float(np.prod(self.Ls))
        if not e.f:
            return self.scale(e, L)
        row = sp.csr_matrix(([L], ([0], [self.k0])), shape=(1, self.nk))
        return self._left(e, sp.kron(row, self._IZ(e.lam, self._nz(e)), format="csr"), e.lam, False)

    def lift(self, e: Ent, n: int, lam: int) -> Ent:
        """Tau lift of a xi-independent operand into the mode ``Nz + n`` at level ``lam``."""
        if e.empty:
            return e
        if e.lam is not None:
            raise DiscretizationError("lift of an operand that depends on the vertical coordinate")
        m = self.Nz + n
        col = sp.csr_matrix(([1.0], ([m], [0])), shape=(self._nz(e), 1))
        return self._left(e, sp.kron(self._IF(e.f), col, format="csr"), lam, e.f)

    # ------------------------------------------------------------------ grids and transforms
    def grid_sizes(self, dealias: bool) -> tuple[list[int], int]:
        """Horizontal grid sizes and the xi grid size (dealiased or not); refuses a Fourier grid
        smaller than its modes."""
        Ms = [(b.grid_size if dealias else b.size) for _, b in self.fdirs]
        Mz = self.zb.grid_size if dealias else self.Nz
        for M, n in zip(Ms, self.nks, strict=True):
            if M < n:
                raise DiscretizationError(f"dealiased Fourier grid of {M} points < {n} modes")
        return Ms, max(Mz, 1)

    def grids(self, dealias: bool) -> tuple[list[np.ndarray], np.ndarray]:
        """Horizontal grids (broadcastable, coordinate order) and xi points."""
        Ms, Mz = self.grid_sizes(dealias)
        d = len(self.fdirs)
        hg = []
        for i, ((_, b), M) in enumerate(zip(self.fdirs, Ms, strict=True)):
            sh = [1] * d
            sh[i] = M
            hg.append((b.bounds[0] + b.length * np.arange(M) / M).reshape(sh))
        xi = -np.cos(np.pi * (np.arange(Mz) + 0.5) / Mz)
        return hg, xi

    def physical_grid(self, dealias: bool = False) -> list[np.ndarray]:
        """Coordinate arrays in coordinate order, broadcast on the full grid (x_j, z(x_j, xi_l))."""
        hg, xi = self.grids(dealias)
        Z = self.terrain.z_of(xi, hg)
        full = Z.shape
        out = []
        it = iter(hg)
        for c in self.coords:
            if c == self.zc:
                out.append(Z)
            else:
                out.append(np.broadcast_to(next(it)[..., None], full))
        return out

    def _fidx(self, Ms: list[int]):
        return np.ix_(*[np.arange(-k, k + 1) % M for k, M in zip(self.Ks, Ms, strict=True)])

    def forward(self, vals: np.ndarray, lam_none: bool, f: bool) -> np.ndarray:
        """Grid values -> coefficient vector (T along xi) of space (lam 0 | None, f)."""
        d = len(self.fdirs)
        v = np.asarray(vals, dtype=complex)
        if not f:
            v = v.reshape(-1)
            if lam_none:
                return v[:1].copy()
            raise AssertionError("xi-dependent data constant in x")
        Ms = list(v.shape[:d])
        c = np.fft.fftn(v, axes=tuple(range(d))) / float(np.prod(Ms))
        c = c[self._fidx(Ms)] if lam_none else c[self._fidx(Ms) + (slice(None),)]
        if lam_none:
            return c.reshape(-1)
        Mz = v.shape[-1]
        y = sfft.dct(c.real, type=2, axis=-1) + 1j * sfft.dct(c.imag, type=2, axis=-1)
        y = y / Mz
        y[..., 0] /= 2
        y = y * (-1.0) ** np.arange(Mz)
        y = y[..., :self.Nz]
        if Mz < self.Nz:
            y = np.concatenate([y, np.zeros(y.shape[:-1] + (self.Nz - Mz,))], axis=-1)
        return y.reshape(-1)

    def backward(self, vec: np.ndarray, lam, f: bool, dealias: bool) -> np.ndarray:
        """Coefficient vector of space (lam, f) -> values on the full grid (complex)."""
        Ms, Mz = self.grid_sizes(dealias)
        d = len(self.fdirs)
        vec = np.asarray(vec, dtype=complex)
        if lam is not None and lam > 0:
            S = us.conversion_chain(self.Nz, 0, lam).tocsr()
            Y = vec.reshape(-1, self.Nz).T
            vec = np.asarray(spla.spsolve_triangular(S, Y, lower=False)).T.reshape(-1)
        nkf = self.nk if f else 1
        nz = self.Nz if lam is not None else 1
        c = vec.reshape(nkf, nz)
        if not f:
            full = np.zeros((self.nk, nz), dtype=complex)
            full[self.k0] = c[0]
            c = full
        c = c.reshape(tuple(self.nks) + (nz,))
        if lam is not None:
            n = np.arange(self.Nz)
            y = c * (-1.0) ** n
            y = y.copy()
            y[..., 1:] /= 2
            if Mz > self.Nz:
                y = np.concatenate([y, np.zeros(y.shape[:-1] + (Mz - self.Nz,))], axis=-1)
            else:
                y = y[..., :Mz]
            z = sfft.dct(y.real, type=3, axis=-1) + 1j * sfft.dct(y.imag, type=3, axis=-1)
        else:
            z = c
        arr = np.zeros(tuple(Ms) + (z.shape[-1],), dtype=complex)
        arr[self._fidx(Ms) + (slice(None),)] = z
        g = np.fft.ifftn(arr, axes=tuple(range(d))) * float(np.prod(Ms))
        if lam is None:
            g = np.broadcast_to(g, tuple(Ms) + (Mz,))
        return g

    # ------------------------------------------------------------------ data
    def _param(self, p: E.Parameter) -> complex:
        if self.eigenvalue is not None and p == self.eigenvalue:
            raise DiscretizationError(f"eigenvalue {p.name} outside the linear pencil")
        if p.name not in self.params:
            raise DiscretizationError(f"parameter {p.name} has no value",
                                      fix=f"Parameter('{p.name}', value) or params={{'{p.name}': ...}}")
        return complex(self.params[p.name])

    def _given(self, f: E.Field) -> dict:
        """Coefficients of a given field (data callable sampled on the N grid, physical z)."""
        key = ("given", f)
        if key in self._dcache:
            return self._dcache[key]
        if f not in self._ncc_src:
            raise DiscretizationError(f"no data for the field {f.name}",
                                      fix="pass ncc={field: callable of the coordinate grids}")
        d = self._ncc_src[f]
        lam, fd = self._space(f.domain)
        if not callable(d):
            raise DiscretizationError(f"data for {f.name}: a callable of the coordinate grids is "
                                      "expected on a mapped domain (FieldData is not supported)")
        hg, _ = self.grids(False)
        hshape = tuple(a.shape[i] for i, a in enumerate(hg))
        if lam is not None:
            args = self.physical_grid(False)
            shape = args[0].shape
        else:
            it = iter(hg)
            args = [next(it) if c != self.zc else np.zeros((1,) * len(hg)) for c in self.coords]
            shape = hshape
        val = on_grid(call(d, *args), f.rank, tuple(cs.dim for cs in f.tensorsig) + tuple(shape), f, d)
        self._least[f] = float(np.min(np.real(val).astype(float), initial=np.inf))
        out = {}
        nyq = (0.0, 0.0)      # (amplitude at Nyquist, rounding that can explain it)
        flat = True
        for c in _comps(f.tensorsig):
            g = val[c] if c else val
            if not np.all(np.isfinite(g)):
                raise DiscretizationError(f"data of {f.name} has non-finite values on the grid")
            if f.dtype.kind != "c" and np.iscomplexobj(g) and np.any(g.imag != 0):
                # a real coefficient given complex data: refused, never cast
                raise DtypeError(f"data of {f.name}: complex values (max |imag| = "
                                 f"{float(np.abs(g.imag).max()):.3e}) for a real field",
                                 fix="pass real data, or declare the field complex", doc=_DOC)
            if lam is None and not fd:
                out[c] = _scalar(complex(g.reshape(-1)[0]))
                continue
            flat &= bool(np.all(g == g[..., :1]))
            nyq = max(nyq, self._nyquist_ratio(g), key=lambda t: (t[0] > t[1], t[0]))
            out[c] = Ent(lam, True, {DATA: self.forward(g, lam is None, True)})
        self._nyquist[f], self._flat[f] = nyq, flat
        self._dcache[key] = out
        return out

    def _constant_along_xi(self, f: E.Field) -> bool:
        """Whether the data of the given field ``f`` are equal, exactly, along the mapped axis."""
        self._given(f)
        return self._flat[f]

    def _nyquist_ratio(self, g: np.ndarray) -> tuple[float, float]:
        """(largest coefficient at the Nyquist wavenumber of some direction, rounding that the
        constant part of ``g`` leaves in it), both over the variation of the grid values ``g``
        (horizontal axes first, N-point grid): the largest coefficient once the constant is
        removed. Zeros for a constant to rounding."""
        d = len(self.fdirs)
        c = np.fft.fftn(np.asarray(g, dtype=complex), axes=tuple(range(d)))
        zero = (0,) * d
        mean = complex(np.mean(c[zero]))
        c[zero] -= mean                            # the function 1; what is left varies in x or xi
        c = np.abs(c)
        ref = float(c.max())
        if not ref > VARIATION_FLOOR * abs(mean):
            return 0.0, 0.0
        worst = 0.0
        for i in range(d):
            m = c.shape[i]
            if m % 2 == 0:
                worst = max(worst, float(np.take(c, m // 2, axis=i).max()) / ref)
        return worst, OFFSET_ROUNDING * np.finfo(float).eps * abs(mean) / ref

    def _check_ncc_aliasing(self, x: E.Expr) -> None:
        """A coefficient multiplying an unknown (implicit term) must not have energy at the
        Nyquist wavenumber of the N grid: there its samples alias (e.g. exp(3 sin 4x) at N = 16
        puts mode 8 on Nyquist and mode 12 on -4), the tail of the kept modes can be zero and the
        operator would silently be another one."""
        floor = NCC_ROUNDING * np.finfo(float).eps
        for f in x.free_fields() - self.V:
            if f not in self._ncc_src:
                continue
            self._given(f)
            r, hidden = self._nyquist.get(f, (0.0, 0.0))
            if not r > max(self.ncc_tail_tol, floor):
                continue
            if r > hidden:
                raise DiscretizationError(
                    f"NCC {f.name}: not resolved on this grid (relative amplitude {r:.2e} at the "
                    f"Nyquist wavenumber of the periodic direction(s) > ncc_tail_tol = "
                    f"{self.ncc_tail_tol:g})",
                    where=f"non-constant coefficient {x} on the mapped domain",
                    why="its samples on the N-point grid alias higher wavenumbers onto the kept "
                        "ones: the operator would multiply by another function (refused, never "
                        "truncated silently)",
                    fix=f"raise the horizontal resolution, or declare the accepted tail with "
                        f"ncc_tail_tol={_round_up(r):g}", doc=_DOC)
            # the rounding of a large constant may be all there is at Nyquist: said, not refused
            warn_user(f"whether the grid resolves the non-constant coefficient {f.name} along the periodic "
                      f"direction(s) cannot be judged: its relative amplitude at the Nyquist wavenumber "
                      f"({r:.1e} of its variation) is within the rounding of its large constant part. Write "
                      "the constant as a separate term (a parameter times the unknown) and keep the "
                      f"variation alone in {f.name}", UnderResolvedWarning)

    def _grid_value(self, e: Ent, dealias: bool = True) -> np.ndarray:
        if e.empty:
            Ms, Mz = self.grid_sizes(dealias)
            return np.zeros(tuple(Ms) + (Mz,), dtype=complex)
        if e.is_scalar:
            return e.blocks[DATA][0]
        return self.backward(e.blocks[DATA], e.lam, e.f, dealias)

    def _from_grid(self, g, lam_none: bool) -> Ent:
        if np.ndim(g) == 0:
            return _scalar(complex(g))
        if lam_none:
            g = np.asarray(g)[..., 0]
        return Ent(None if lam_none else 0, True, {DATA: self.forward(g, lam_none, True)})

    def _pointwise(self, ents: list[Ent], fn: Callable) -> Ent:
        """fn(values...) evaluated on the dealiased grid, back to coefficients."""
        if all(e.is_scalar for e in ents):
            return _scalar(complex(fn(*[e.blocks[DATA][0] for e in ents])))
        lam_none = all(e.lam is None for e in ents if not e.empty)
        vals = [self._grid_value(e, True) for e in ents]
        g = fn(*vals)
        if not np.all(np.isfinite(g)):
            raise DiscretizationError("non-finite values in a pointwise evaluation on the grid")
        return self._from_grid(g, lam_none)

    def _refuse_negative(self, x: E.Expr, v: np.ndarray, root: bool) -> None:
        """A logarithm or a fractional power (``x``) of known data that are positive where they are sampled:
        its argument ``v`` on the grid of the products is negative only if the interpolant of the data is
        wrong there. ``root``: finite at zero, so negative values at the rounding of ``v`` do no harm."""
        given = sorted(x.free_fields(), key=lambda f: f.name)
        if not given or any(f in self.V or not self._least.get(f, 0.0) > 0 for f in given):
            return
        least = float(np.min(v, initial=0.0))
        if least < (-NCC_ROUNDING * np.finfo(float).eps * float(np.max(np.abs(v))) if root else 0.0):
            names = ", ".join(f.name for f in given)
            raise DiscretizationError(
                f"NCC {x}: not resolved on this grid (its argument goes down to {least:.2e} on the grid of the "
                f"products, while the data of {names} are positive at every grid point)",
                where=f"given {names} on the mapped domain",
                why="a coefficient is computed from the interpolant of its data, and a logarithm or a fractional "
                    "power of a negative value is another function",
                fix=f"raise the resolution, or give the values of {x} themselves (m.given) in place of {names}",
                doc=_DOC)

    def _ncc_operator(self, d: Ent, lam: int, f: bool, name: str) -> sp.csr_matrix:
        """Matrix of the multiplication by the data entry ``d`` on space (lam, f) -> (lam, True)."""
        key = (name, lam, f, self._nr)        # name: the coefficient expression and its component
        if key in self._ncc_ops:
            return self._ncc_ops[key]
        nz = self.Nz if d.lam is not None else 1
        a = self._ncc_array(d)
        tf, tz, constant, hidden = self._ncc_tails(a, d, name)
        P = [k for k in self.Ks]
        nr = 1 if lam is None else self._nr
        out = sp.csr_matrix((self.nk * nr, (self.nk if f else 1) * nr), dtype=complex)
        bcol = None
        if not f:
            bcol = sp.kron(sp.csr_matrix(([1.0], ([self.k0], [0])), shape=(self.nk, 1)),
                           self._IZ(lam, self._nr), format="csr")
        nf = 0
        cheb = 0
        it = np.ndindex(*a.shape[:-1])
        for idx in it:
            col = a[idx]
            if not np.any(np.abs(col) > 0):
                continue
            p = [int(i) - q for i, q in zip(idx, P, strict=True)]
            S = None
            for pd, n in zip(p, self.nks, strict=True):
                D = sp.diags(np.ones(n - abs(pd)), -pd, shape=(n, n), format="csr")
                S = D if S is None else sp.kron(S, D, format="csr")
            if lam is None:
                if nz != 1:
                    raise DiscretizationError(f"NCC {name} depends on the vertical coordinate in an "
                                              "expression constant along it")
                Z = sp.identity(1, format="csr") * col[0]
            else:
                if nz == 1:
                    Z = col[0] * sp.identity(nr, format="csr")
                else:
                    Z, _ = us.multiplication(col, nr, lam, name=name, exact=True)
                    cheb = max(cheb, int(np.nonzero(np.abs(col) > 0)[0][-1]) + 1)
            out = out + (sp.kron(S, Z, format="csr") @ bcol if bcol is not None
                         else sp.kron(S, Z, format="csr"))
            nf += 1
        self.ncc_reports[name] = NCCRecord(name, nf, max(cheb, 1), tf, tz, self.ncc_tail_tol,
                                           constant, hidden)
        out = out.tocsr()
        self._ncc_ops[key] = out
        return out

    def _ncc_tails(self, a: np.ndarray, d: Ent, name: str) -> tuple[float, float, bool, bool]:
        """(Fourier tail, vertical tail, constant, hidden) of the coefficients ``a`` (wavenumbers
        first, Chebyshev degree last) of the known coefficient ``name``.

        The rule of ``ultraspherical._ncc_coeffs``: the tails are relative to the variation, the
        largest coefficient other than the constant one, so that adding a constant changes no
        verdict (before 0.5.3 they were relative to the largest coefficient, constant included:
        1e6 + tanh((z - 1/2) / 0.05) was accepted at Nz = 24, refused without its 1e6). Above the
        accepted level a tail is refused, unless the rounding of the constant explains it: then it
        is accepted with an ``UnderResolvedWarning``."""
        nz = a.shape[-1]
        b = np.abs(a)
        mean = (*self.Ks, 0)                    # the constant function: wavenumber 0, degree 0
        a0 = float(b[mean])
        b[mean] = 0.0
        ref = float(b.max())
        accepted = max(self.ncc_tail_tol, NCC_ROUNDING * np.finfo(float).eps)
        if not ref > VARIATION_FLOOR * a0:                          # a constant to rounding
            return 0.0, 0.0, ref > 0, False
        tz = float(b[..., -3:].max()) / ref if nz > 3 else 0.0
        shell = np.zeros(a.shape[:-1], dtype=bool)
        for i, n in enumerate(self.nks):
            sel = np.zeros(n, dtype=bool)
            sel[[0, 1, n - 2, n - 1]] = True
            sh = [1] * len(self.nks)
            sh[i] = n
            shell |= np.broadcast_to(sel.reshape(sh), shell.shape)
        tf = float(b[shell].max()) / ref if d.f else 0.0
        hidden = False
        rounding = None
        for tail, part, along, n in ((tz, (..., rounding_window(nz)), f"the vertical ({self.zc.name}, xi)", nz),
                                     (tf, shell, "the periodic direction(s)", self.nk)):
            if not tail > accepted:
                continue
            if rounding is None:
                rounding = self._data_rounding(d)
                env = np.zeros(b.shape) if rounding is None else rounding.level
                offset = OFFSET_ROUNDING * np.finfo(float).eps * a0
                whole = max(offset, float(env.max()))
            level = max(offset, float(env[part].max()))
            said = ("hidden" if tail * ref <= level else "refused") if rounding is None else (
                rounding.verdict(tail * ref, level, ref, whole, a0, accepted))
            if said == "rounding":
                return 0.0, 0.0, True, False
            if said == "refused":
                raise DiscretizationError(
                    f"NCC {name}: not resolved on this grid (relative tail {tail:.2e} along "
                    f"{along} > ncc_tail_tol = {self.ncc_tail_tol:g})",
                    where=f"non-constant coefficient {name} on the mapped domain",
                    why="the coefficient is replaced by its interpolant on the N-point grid; "
                        "with this tail the equations solved are not the ones written "
                        "(refused, never truncated silently)",
                    fix=f"raise the resolution along {along}, or declare the accepted tail "
                        f"with ncc_tail_tol={_round_up(tail):g}", doc=_DOC)
            if not hidden and name not in self.ncc_reports:     # once per coefficient
                us.say_hidden(name, us._hidden_text(name, tail, accepted, level, along, n))
            hidden = True
        return tf, tz, False, hidden

    def _ncc_array(self, d: Ent) -> np.ndarray:
        """Coefficients of the data entry ``d``: wavenumbers first, Chebyshev degree last."""
        vec = d.blocks[DATA]
        nkf = self.nk if d.f else 1
        if d.lam is not None and d.lam > 0:
            S = us.conversion_chain(self.Nz, 0, d.lam).tocsr()
            vec = np.asarray(spla.spsolve_triangular(S, vec.reshape(-1, self.Nz).T,
                                                     lower=False)).T.reshape(-1)
        nz = self.Nz if d.lam is not None else 1
        a = vec.reshape(nkf, nz)
        if not d.f:
            full = np.zeros((self.nk, nz), dtype=complex)
            full[self.k0] = a[0]
            a = full
        return a.reshape(tuple(self.nks) + (nz,))

    def _data_rounding(self, d: Ent) -> CoefficientRounding | None:
        """The rounding of the known coefficient held by ``d``, measured when asked for; None when ``d``
        is not a cached value of an expression."""
        found = next(((key[1], c) for key, hit in self._dcache.items() if key[0] == "data"
                      for c, e in hit[1].items() if e is d), None)
        if found is None:
            return None
        x, comp = found
        shape = tuple(self.nks) + (self.Nz if d.lam is not None else 1,)

        def series(perturb, noises=None, x=x):
            view = copy.copy(self)
            view._dcache = {("given", f): self._noisy_given(f, (noises or {}).get(f))
                            for f in x.free_fields()}
            view._perturb, view._measuring = perturb, True
            e = view._data(x).get(comp)
            return np.zeros(shape, dtype=complex) if e is None or e.empty else view._ncc_array(e)

        return CoefficientRounding(series, lambda noises: series(None, noises), x.free_fields(),
                                   terms=[lambda noises, t=t: series(None, noises, t) for t in added_terms(x)])

    def _noisy_given(self, f: E.Field, noise: Callable | None) -> dict:
        """The coefficients of the given field ``f`` changed by ``noise`` (rounding.data_noise; None: as given)."""
        if noise is None:
            return self._given(f)
        out = {}
        every = (slice(None),) * len(self.nks)      # z is linear in xi at every x
        for c, e in self._given(f).items():
            if e.is_data and not e.is_scalar and e.lam is not None:
                a = self._ncc_array(e)
                shapes = smooth_shapes(a.shape, (*self.Ks, 0), a.ndim - 1).reshape(-1, self.nk, self.Nz)
                shapes = (shapes if e.f else shapes[:, self.k0]).reshape(len(shapes), -1)
                e = Ent(e.lam, e.f, {DATA: noise(e.blocks[DATA], a, (*self.Ks, 0), (*every, slice(0, 2)), shapes)})
            out[c] = e
        return out

    def ncc_mul(self, e: Ent, d: Ent, name: str) -> Ent:
        """Multiplication of the component ``e`` by the known coefficient ``d`` (scalar,
        function of the horizontal directions, of xi, or of both)."""
        if e.empty or d.empty:
            return _zero()
        if d.is_scalar:
            return self.scale(e, d.blocks[DATA][0])
        if d.lam is not None:
            e = self.bcast_z(e)
        A = self._ncc_operator(d, e.lam, e.f, name)
        return self._left(e, A, e.lam, True)

    # ------------------------------------------------------------------ assembly
    def _eq_space(self, i: int, ents: list[Ent]) -> tuple[int | None, bool]:
        eq = self.problem.equations[i]
        lam0, f = self._space(eq.domain)
        if lam0 is None:
            return None, f
        return max([e.lam for e in ents if e.lam is not None], default=0), f

    def _read_projections(self) -> tuple[list, list]:
        """The equations to project whole (projection.py), and the extra rows of each equation: those of the
        projected ones, or of two or more products with a coefficient on one term. The degrees of the
        coefficients, and one per derivative for the metric."""
        eqs = self.problem.equations
        coords = (self.zc, *(c for c, _ in self.fdirs))
        levels, factors = projected_equations(eqs, frozenset(self.variables), coords, self._varies)
        order = max(sum(eq.lhs.order_in(c, self.variables) for c in coords) for eq in eqs)
        counts = [term_factors(eq.lhs, coords, frozenset(self.variables), self._varies, joined=True) for eq in eqs]
        return levels, [n * (self.Nz - 1) + order if n else 0
                        for n in (factors if level is not None else n if n > 1 else 0
                                  for level, n in zip(levels, counts, strict=True))]

    def _varies(self, a: E.Expr) -> bool:
        """Whether the known factor ``a`` varies along the mapped axis."""
        return varies_along(a, self._varies_on, self._constant_along_xi)

    def _varies_on(self, dom: Domain | None) -> bool:
        return dom is not None and dom.has(self.zc)

    def _cut(self, e: Ent) -> Ent:
        """The component without its rows above N_z."""
        if e.empty or e.lam is None:
            return e
        P = sp.eye(self._nr, self.Nz, format="csr")
        return self._left(e, sp.kron(self._IF(e.f), P @ P.T, format="csr"), e.lam, e.f)

    @contextmanager
    def _whole(self, x: E.Expr, mode: str) -> Iterator[None]:
        """The rows that hold ``x``, read at a surface or integrated along xi, whole (projection.py)."""
        n = 0 if mode == "V" else trace_factors(x, frozenset(self.variables), self._varies)
        kept, cut = self._nr, self.cut
        self.cut = False
        if n:
            order = sum(x.order_in(c, self.variables) for c in (self.zc, *(c for c, _ in self.fdirs)))
            self._nr = max(kept, self.Nz + n * (self.Nz - 1) + order)
        try:
            yield
        finally:
            self._nr, self.cut = kept, cut

    def _assemble(self) -> GroupMatrices:
        if self._gm is None:
            judge_again(self)          # a parameter written since the plan was built
            self._dcache.clear()       # read again while the calls of the operator are recorded
            self._assemble_operator()
        return self._gm

    @recorded
    def _assemble_operator(self) -> None:
        pb = self.problem
        parts: dict[str, list] = {"L": [], "M": []}
        rows, lams, self.eq_space, self.eq_off = [], {}, {}, {}
        r = 0
        projected, extra_rows = self._read_projections()
        self._whole_products = [i for i, n in enumerate(extra_rows) if n and projected[i] is None]
        for i, eq in enumerate(pb.equations):
            extra = extra_rows[i]
            self._nr, self.cut = self.Nz + extra, extra > 0 and projected[i] is None and self._space(eq.domain)[0] is not None
            if isinstance(pb, EVP):
                sp_ = eigen_split(eq.lhs, self.eigenvalue)
                fL = self._c(sp_.get(0, E.Zero(eq.lhs.tensorsig)), "L") if 0 in sp_ else {}
                fM = self._c(sp_[1], "L") if 1 in sp_ else {}
            else:
                fL = self._c(eq.lhs, "L")
                fM = self._c(eq.lhs, "M") if isinstance(pb, IVP) else {}
            kind = ("boundary" if any(isinstance(n, E.Interpolate) for n in eq.lhs.walk())
                    else "bulk" if self._space(eq.domain)[0] is not None else "constraint")
            for c in _comps(eq.lhs.tensorsig):
                ents = [f[c] for f in (fL, fM) if c in f]
                lam, fq = self._eq_space(i, ents)
                n = self.rows(lam, fq)
                self.eq_space[(i, c)] = (lam, fq)
                self.eq_off[(i, c)] = r
                lams[(i, c)] = lam
                rows += [(i, c, kind)] * n
                for f, tgt in ((fL, "L"), (fM, "M")):
                    if c not in f or f[c].empty:
                        continue
                    e = f[c]
                    if fq:
                        e = self.bcast_f(e)
                    if lam is not None:
                        e = self.convert(self.bcast_z(e), lam)
                    elif e.lam is not None:
                        raise DiscretizationError(f"equation [{i}]: a term depends on the vertical "
                                                  "coordinate in an equation that does not")
                    if extra and lam is not None:   # the rows cut off, eliminated with further taus if projected
                        P = size_projection(self.Nz, extra, lam if projected[i] is None else projected[i], lam)
                        e = self._left(e, sp.kron(self._IF(e.f), P, format="csr"), lam, e.f)
                    for k, blk in e.blocks.items():
                        if k == DATA:
                            raise DiscretizationError(f"equation [{i}]: a data term on the left side")
                        parts[tgt].append((r, self.var_off[k], sp.coo_matrix(blk)))
                r += n
        self.nrow, self._nr, self.cut = r, self.Nz, False

        def build(ps):
            if not ps:
                return sp.csr_matrix((r, self.ncol), dtype=complex)
            R = np.concatenate([b.row + r0 for r0, _, b in ps])
            C = np.concatenate([b.col + c0 for _, c0, b in ps])
            D = np.concatenate([b.data.astype(complex) for _, _, b in ps])
            A = sp.coo_matrix((D, (R, C)), shape=(r, self.ncol)).tocsr()
            A.sum_duplicates()
            A.eliminate_zeros()
            return A
        L, M = build(parts["L"]), build(parts["M"])
        cols = []
        for v in self.variables:
            kind = ("tau" if v in self.taus else
                    "field" if self._space(v.domain) != (None, False) else "constant")
            for c in _comps(v.tensorsig):
                cols += [(v.name, c, kind)] * self.rows(*self.var_space[(v, c)])
        self._gm = GroupMatrices(("coupled",), "all Fourier modes coupled (mapped domain)", L, M,
                                 rows, cols, np.arange(r), np.arange(self.ncol), lams)

    def _coefficients(self) -> list:
        return [k[1] for k in self._dcache if k[0] == "data" and k[1].free_fields()]

    def _at_rounding_distance(self, group, reduced: bool, only: E.Expr | None = None, tail: bool = False) -> list:
        """(L, M) with the variable coefficients, or ``only`` one, at rounding distance: every vertical series of
        a value takes eps x its largest coefficient (``conditioning.at_rounding_distance``). ``tail``: with what
        the series lose by stopping at N besides (kept: the operator is judged at every solve)."""
        kept = self.__dict__.setdefault("_rounded", {})
        if tail and only in kept:
            return kept[only]

        def perturbed(seed, calls, lost):
            view, noise = copy.copy(self), Perturbation(seed, relative=True, radial=1, lost=lost)
            view._calls = calls
            view._ccache, view._ncc_ops, view._gm, view.ncc_reports = {}, {}, None, {}
            view._dcache = {} if only is None else {k: v for k, v in self._dcache.items() if k != ("data", only)}
            view.ncc_tail_tol, view._measuring = np.inf, True
            view._perturb = lambda v: noise(v.reshape(-1, self.Nz) if v.size % self.Nz == 0 else v.reshape(-1, 1),
                                            series=True).reshape(v.shape)
            view._assemble_operator()           # not _assemble, which would clear the values kept
            return view
        out = at_rounding_distance(perturbed, group, reduced, self._calls, tail) if self._coefficients() else []
        if tail:
            kept[only] = out
        return out

    def matrices(self, group=None, reduced: bool | None = None) -> GroupMatrices:
        """The coupled operators (L, M) of the mapped domain (one group; symmetry subspaces
        refused)."""
        if reduced:
            raise UnsupportedError("symmetry subspaces on a mapped domain", doc=_DOC)
        return self._check_size(self._assemble())

    def _check_size(self, gm: GroupMatrices) -> GroupMatrices:
        """Refuse a coupled system too large for the direct sparse LU (before factorizing)."""
        nnz = int(gm.L.nnz + gm.M.nnz)
        if nnz > MAX_COUPLED_NNZ:
            raise UnsupportedError(
                f"mapped domain: coupled system {gm.L.shape[0]} x {gm.L.shape[1]} with nnz(L) + "
                f"nnz(M) = {nnz:.3g} > MAX_COUPLED_NNZ = {MAX_COUPLED_NNZ:.3g}",
                why="the direct sparse LU of the coupled system (all Fourier modes) would fill in "
                    "well beyond this (time and memory); no iterative solver is implemented",
                fix="lower the horizontal resolution or the wall slope (fewer metric Fourier "
                    "coefficients, printed by explain()), or raise "
                    "conatus.discretize.terrain_plan.MAX_COUPLED_NNZ knowingly", doc=_DOC)
        return gm

    def check(self, reduced: bool | None = None) -> list:
        """Square system and structural rank of the coupled operators (RankError otherwise); the
        rank report lines."""
        gm = self._check_size(self._assemble())
        n, m = gm.L.shape
        if n != m:
            raise RankError(f"mapped domain: {n} equations for {m} unknowns",
                            why="boundary conditions and taus do not balance",
                            fix="check the conditions (m.explain())")
        pat = sp.csr_matrix((abs(gm.L) + abs(gm.M)) > 0, dtype=float)
        sr = int(structural_rank(pat)) if n else 0
        if sr < n:
            raise RankError(f"mapped domain: structural rank {sr} / {n}",
                            why="some unknown is reached by no equation (missing condition or "
                                "gauge)", fix="check the conditions (m.explain())")
        return []

    # ------------------------------------------------------------------ right-hand sides
    def set_state(self, state: dict) -> None:
        """The coefficient vectors, by variable, that :meth:`rhs_vector` evaluates the right-hand
        side on (the caller owns the arrays: they are read, not copied)."""
        self._state = state

    def rhs_vector(self, which: Callable[[int], bool] | None = None) -> np.ndarray:
        """Right-hand side of every equation in the row space (data and, in a simulation, the
        current state for the unknowns it contains)."""
        self._assemble()
        b = np.zeros(self.nrow, dtype=complex)
        for i, eq in enumerate(self.problem.equations):
            if which is not None and not which(i):
                continue
            rhs = E.as_expr(eq.rhs)
            if rhs.is_zero():
                continue
            vals = self._value(rhs)
            for c in _comps(eq.lhs.tensorsig):
                if c not in vals or vals[c].empty:
                    continue
                lam, fq = self.eq_space[(i, c)]
                e = vals[c]
                if fq:
                    e = self.bcast_f(e)
                if lam is not None:
                    e = self.convert(self.bcast_z(e), lam)
                elif e.lam is not None:
                    raise DiscretizationError(f"equation [{i}]: right side depends on the "
                                              "vertical coordinate, the equation does not")
                r0 = self.eq_off[(i, c)]
                v = e.blocks[DATA]
                b[r0:r0 + v.size] += v
        return b

    def _with_rhs_data(self, data: Mapping[E.Field, Any]) -> TerrainPlan:
        """A view of this plan with new data for right-hand-side fields only (numerics review):
        it shares the operator (compiled left-hand-side forms, matrices), which does not read
        these fields (they appear on no left-hand side), and has its own data caches; this plan is unchanged. Rebuilding the whole
        plan for new right-hand-side data cost one assembly per solve (about 5x the solve at
        32 x 32)."""
        view = copy.copy(self)
        view._ncc_src = {**self._ncc_src, **data_snapshot(data)}
        view._dcache = {}
        view._flat = {}
        view._ncc_ops = {}          # products of data may be keyed by the data expression
        view._nyquist = dict(self._nyquist)
        view.ncc_reports = dict(self.ncc_reports)
        view._state = None
        view.__dict__.pop("_rebound", None)
        return view

    # ------------------------------------------------------------------ LBVP
    @one_version
    def solve(self, data: Mapping[E.Field, Any] | None = None,
              reduced: bool | None = None) -> TerrainSolution:
        """Solve the LBVP by one sparse LU of the coupled system, with the relative residual;
        ``data`` gives the known fields."""
        if not isinstance(self.problem, LBVP):
            raise DiscretizationError("solve() is for LBVPs (IVP: Model.simulate; EVP: "
                                      "eigenvalues(plan))")
        if reduced:
            raise UnsupportedError("symmetry subspaces on a mapped domain", doc=_DOC)
        # new operator coefficients: a fresh plan (one_version). Updating _ncc_src
        # and clearing the data cache only left the compiled operator (_ccache, _ncc_ops, _gm) on
        # the old coefficient, so q*u = q solved 2u = 4 with residual 0 after q: 2 -> 4
        self.check()
        gm = self.matrices()
        # same operator, right-hand side of this call: a view with its own data caches (they would
        # hold the data and the functions of the solve before)
        view = self._with_rhs_data(data or {})
        b = view.rhs_vector()
        A = gm.L.tocsc()
        try:
            nz: list = []
            x = solve_scaled(A, b, gm, nz)
        except RuntimeError as err:
            raise RankError(f"mapped domain: the coupled system is singular ({err})",
                            why="a missing gauge or a redundant condition",
                            fix="check the conditions (m.explain())") from None
        res = equation_residual(A, x, b, gm, nz[0] if nz else None)
        seen = LargestAnswer()
        seen.see(None, gm, x)
        judge_solve(self, False, seen)
        return TerrainSolution(self.split(x), [(gm.label, res)], view)

    def split(self, x: np.ndarray) -> dict:
        """Coefficient vector ``x`` split per variable and tensor component."""
        out = {}
        for v in self.variables:
            cs = _comps(v.tensorsig)
            out[v.name] = {c: x[self.var_off[(v, c)]:self.var_off[(v, c)]
                                 + self.rows(*self.var_space[(v, c)])] for c in cs}
        return out

    def tail_axes(self, v: E.Field) -> list[tuple[str, int, Any]]:
        """(coordinate, axis, basis or its mode numbers) of the directions of :meth:`tail_array`, for the
        resolution checks (``conatus.ir.tails.axis_envelopes``). Along xi the coefficients are those of
        the Chebyshev series in the mapped coordinate, which is what N_z resolves."""
        from .curvilinear_tails import CurvilinearAxis
        lam, f = self._space(v.domain)
        if not f:
            return []
        axes = [(c.name, 1 + d, CurvilinearAxis(np.abs(np.arange(-K, K + 1)), K + 1, b.size))
                for d, ((c, b), K) in enumerate(zip(self.fdirs, self.Ks, strict=True))]
        return axes if lam is None else [*axes, (self.zc.name, 1 + len(self.fdirs), self.zb)]

    def tail_array(self, v: E.Field, parts: Mapping[Any, np.ndarray]) -> np.ndarray:
        """The coefficients {component: vector} of ``v`` as one array (component, k per Fourier
        direction, degree)."""
        lam, f = self._space(v.domain)      # a constant unknown (a gauge) has one entry and no direction
        shape = (*(self.nks if f else ()), *(() if lam is None else (self.Nz,)))
        return np.stack([np.asarray(x).reshape(shape) for x in parts.values()])

    def to_grid(self, name: str, coeffs: dict, dealias: bool = False) -> np.ndarray:
        """Grid values (N-point grid unless ``dealias``) of variable ``name`` from its coefficients
        {component: vector}; real part of a real problem (the imaginary rounding is reported by
        ``imag_level``), complex otherwise."""
        v = next(v for v in self.variables if v.name == name)
        vals = []
        for c in _comps(v.tensorsig):
            lam, f = self.var_space[(v, c)]
            g = self.backward(coeffs[c], lam, f, dealias)
            if lam is None:
                g = g[..., 0]
            vals.append(g)
        g = np.stack(vals) if v.tensorsig else vals[0]
        if v.dtype.kind != "c" and not any(np.iscomplexobj(np.asarray(p))
                                          for p in self.params.values()):
            self.imag_level = max(getattr(self, "imag_level", 0.0),
                                  float(np.abs(g.imag).max() / max(np.abs(g.real).max(), 1e-300)))
            if self.imag_level > 1e-8:
                return g                       # never dropped silently
            return g.real.copy()
        return g

    # ------------------------------------------------------------------ explain
    # The call forms documented for a plan exist on every plan type (the method
    # resolution_report existed on the Cartesian Plan only, so a mapped plan raised AttributeError).
    def resolution_report(self, state, **kw):
        """Refused with UnsupportedError (``conatus.resolution.resolution_report`` says why)."""
        from ..resolution import resolution_report
        return resolution_report(self, state, **kw)

    def rank_report(self, *args, **kw):
        """Not implemented for a mapped plan: refused with UnsupportedError."""
        raise UnsupportedError(f"plan.rank_report(): not implemented for a {type(self).__name__}",
                               why="the mapped plan has one coupled system; plan.check() reports its rank",
                               fix="plan.explain() states the blocks of this plan")

    def methods(self, solver=None, **kw):
        """Numerical-methods summary (conatus.methods) of this plan."""
        from ..methods import methods
        return methods(self, solver, **kw)


    def explain(self) -> str:
        """Map, sizes, metric and NCC expansions, operators and system size of the mapped plan."""
        gm = self._assemble()
        lines = [f"TerrainPlan of {self.problem.kind} '{self.problem.name}' on a mapped domain",
                 "  map: " + self.terrain.formula(),
                 "  chain rule: " + self.terrain.metric_text(),
                 "  metric terms implicit (one coupled sparse system, all Fourier modes; banded "
                 "along xi: metric polynomial of degree <= 1 in xi, exact)",
                 f"  Fourier modes |k| <= N/2 - 1 per direction ({self.nk} complex modes of real "
                 f"fields), {self.Nz} Chebyshev modes along xi",
                 f"  system: {gm.L.shape[0]} x {gm.L.shape[1]}, nnz(L) = {gm.L.nnz}, nnz(M) = "
                 f"{gm.M.nnz}; direct sparse LU (SuperLU), refused above "
                 f"{MAX_COUPLED_UNKNOWNS} unknowns or nnz {MAX_COUPLED_NNZ:.3g}"]
        lines += ["  " + r.explain() for r in self.metric_reports]
        lines += ["  " + r.explain() for r in self.ncc_reports.values()]
        lines += [f"  equation [{i}]: the products of its varying coefficients written whole" for i in self._whole_products]
        lines.append("  " + us.ncc_policy(self.ncc_tail_tol, None))
        lines.append("  data and explicit terms: pointwise on the dealiased physical grid "
                     "(x_j, z(x_j, xi_l))")
        return "\n".join(lines)


class TerrainSolution:
    """Solution of an LBVP on a mapped domain: grid values on the physical grid."""

    def __init__(self, coeffs: dict, residuals: list, plan: TerrainPlan) -> None:
        self.coeffs, self.residuals, self.plan = coeffs, residuals, plan
        self.reduced = False
        self._tails = solution_statement(plan, coeffs)

    @property
    def max_residual(self) -> float:
        """Largest relative residual (NaN if any group residual is NaN; 0 when none)."""
        # np.max keeps a NaN group residual; Python's max hides one after a finite group
        # (max(1e-16, nan) is 1e-16)
        return float(np.max([r for _, r in self.residuals])) if self.residuals else 0.0

    def grid(self, name: str) -> np.ndarray:
        """Values of a variable on the N-point grid (x_j, xi_l), physical position
        ``coordinate(...)``."""
        return self.plan.to_grid(name, self.coeffs[name])

    def coordinate(self, name: str) -> np.ndarray:
        """Physical coordinate ``name`` on the grid of ``grid()`` (full arrays: z depends on x)."""
        names = [c.name for c in self.plan.coords]
        if name not in names:
            raise KeyError(f"no coordinate {name!r} (coordinates: {names})")
        return self.plan.physical_grid(False)[names.index(name)]

    def explain(self) -> str:
        """One line: the solve and its largest relative residual."""
        worst = (max(self.residuals, key=lambda r: (bool(np.isnan(r[1])), r[1]))   # NaN first
                 if self.residuals else ("-", 0.0))
        tails = self._tails.statement()
        return (f"LBVP solution on a mapped domain: one coupled system, relative residual "
                f"{worst[1]:.2e} (sparse LU, scipy SuperLU)" + (f"\n  {tails}" if tails else ""))


def __getattr__(name: str) -> Any:
    """``TerrainSimulation`` moved to :mod:`conatus.model.terrain_simulation`; the old
    import path resolves lazily (the model layer sits above the discretization)."""
    if name == "TerrainSimulation":
        from ..model.terrain_simulation import TerrainSimulation
        return TerrainSimulation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
