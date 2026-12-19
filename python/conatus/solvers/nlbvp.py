"""Newton solver for nonlinear boundary value problems (NLBVP, parity with Dedalus).

Every term t of F = LHS - RHS is linearized with the IR's Fréchet derivative around the current
iterate U (base fields ``U_<name>``, passed as non-constant coefficients). Newton is written for
the new iterate X directly:

    F'(U) X = F'(U) U - F(U)

Terms linear in the unknowns cancel on the right (t'(U) U = t(U)), so the right-hand side only
holds the nonlinear and constant terms, evaluated on the grid from U: no lift/tau term is ever
evaluated pointwise. Each iteration compiles the linear system with the discretization plan (public
matrices, rank report that refuses a singular Jacobian), and the update is

    x_{k+1} = x_k + damping * (X - x_k)            (damping declared, never adapted silently)

The residual reported at each iterate is the discrete one, r_k = A_k x_k - b_k = F_h(x_k).
Nonlinear products are interpolated on N nodes (as the right-hand-side data of a plan) while the Jacobian uses
banded multiplication by the interpolated coefficient: the two differ at the aliasing level, so
convergence is quadratic down to ~round-off / aliasing and the final residual is reported as is.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..discretize.compiler import _comps
from ..discretize.plan import Plan, RankError, discretize
from ..ir import expr as E
from ..ir.problem import LBVP, NLBVP, ProblemError, _terms
from ..reference.evaluate import FieldData
from .._deprecation import renames
from ..tolerances import NCC_TAIL_TOL, REQUIRED, require
from .._repr import compact_repr

__all__ = ["NewtonSolver", "NewtonIteration", "NLBVPSolution", "NewtonNotConverged", "pack_group",
           "unpack_group"]

ROUNDOFF_FLOOR = 1e-13   # residuals below this are round-off: excluded from observed orders


def _real_part(a: np.ndarray, name: str) -> np.ndarray:
    """Real part of an iterate on a real layout; refuse a genuine imaginary part."""
    a = np.asarray(a)
    if np.iscomplexobj(a):
        im, re = float(np.abs(a.imag).max(initial=0.0)), float(np.abs(a.real).max(initial=0.0))
        # relative to the iterate's own size (critic review of the invariance audit: max(re, 1)
        # let a genuine imaginary part of an iterate of amplitude 1e-12 be dropped)
        if im > 1e3 * np.finfo(float).eps * re or (re == 0.0 and im > 0.0):
            raise OptionError(f"iterate {name} has an imaginary part {im:.1e} on a real layout",
                              fix="give a real initial guess, or declare the problem complex")
        return a.real
    return a


from ..errors import CorrectnessWarning, NewtonNotConverged, OptionError  # noqa: E402  (public classes: conatus.errors)

#: Declared defaults of the Newton solvers of boundary-value problems (rule
#: algorithm controls default and are declared, the accuracy ``tol`` stays required): the
#: full Newton step and an iteration cap; the residual of every iterate is reported and a
#: solve that does not reach ``tol`` raises NewtonNotConverged.
NEWTON_DAMPING = 1.0
NEWTON_MAX_ITERATIONS = 50
#: Trivial-solution note: a converged solve whose nonlinear unknowns
#: end below NEWTON_TRIVIAL_FRACTION times the size of the initial guess (max |coefficient|) has
#: found the trivial state u = 0, not the branch the guess was aimed at (a small guess falls into
#: its basin). Flagged ``trivial=True`` with a note in ``explain()``; never refused (u = 0 may be
#: the wanted answer). Same value as the ECS finders' TRIVIAL_TOL.
NEWTON_TRIVIAL_FRACTION = 1e-8
#: A Newton step "does not shrink" when it is at least 1 - NEWTON_DRIFT_SLACK x damping times the
#: step before it (0.9 for the full step, 0.99 at damping 0.1): a damped Newton step contracts by
#: 1 - damping per iteration (1 - damping / 2 along a fold), so the bound follows the damping. Two
#: such steps in a row with a residual that has stopped decreasing, past tol, mark a drift along a
#: near-free mode (a fixed 0.9 took every step at damping <= 0.3 for a drift and stopped Bratu
#: near its fold 2.7e-7 off).
NEWTON_DRIFT_SLACK = 0.1


@dataclass
class NewtonIteration:
    k: int
    residual: float          # max |F_h(x_k)|
    rel_residual: float      # max over equations e of max_{i in e} |F_h|_i / r_i over
    #                          max_{i in e} (|A_k| |x_k| + |b_k|)_i / r_i, r_i = max_j |A_k|_ij
    #                          (GPT review GL9: one scale per equation, not per system)
    step: float | None       # max |x_{k+1} - x_k| (None for the last iterate)
    #: the equation (block) that sets ``rel_residual``, when known
    worst: str | None = None

    def explain(self) -> str:
        s = "-" if self.step is None else f"{self.step:.3e}"
        w = "" if self.worst is None else f"  worst: {self.worst}"
        return (f"  k={self.k:2d}  |F|={self.residual:.3e}  |F|/scale={self.rel_residual:.3e}  "
                f"|dx|={s}{w}")


def block_relative_residual(res: Mapping[Any, float], scale: Mapping[Any, float]) -> tuple[float, Any]:
    """max over blocks b of res[b] / scale[b], and the block that sets it.

    Each block (an equation, a phase condition) is measured against the size of its own terms
    (GPT review GL9: with one scale for the whole system, an unrelated variable
    v = 1e12 made u^2 = 2 "converged" at u = 1 after 0 iterations). A block whose terms are all
    exactly zero is solved exactly (its residual is then 0 too); a non-finite value gives inf."""
    rel, worst = 0.0, None
    for key, r in res.items():
        s = scale.get(key, 0.0)
        if not (np.isfinite(r) and np.isfinite(s)):
            q = np.inf
        elif s > 0:
            q = r / s
        else:
            q = 0.0 if r == 0 else np.inf
        if worst is None or q > rel:
            rel, worst = float(q), key
    return rel, worst


@dataclass
class NLBVPSolution:
    __repr__ = compact_repr   # one line, arrays by shape
    coeffs: dict[str, np.ndarray]
    iterations: list[NewtonIteration]
    converged: bool
    plan: Plan
    settings: dict = dc_field(default_factory=dict)
    #: the iterate converged to the trivial state (NEWTON_TRIVIAL_FRACTION)
    trivial: bool = False
    notes: list = dc_field(default_factory=list)

    def grid(self, name: str) -> np.ndarray:
        return self.plan.to_grid(name, self.coeffs[name])

    def value(self, name: str) -> float:
        """Value of a constant (scalar) unknown."""
        return float(np.asarray(self.coeffs[name]).reshape(-1)[0])

    @property
    def residual(self) -> float:
        return self.iterations[-1].rel_residual

    def observed_orders(self) -> list[float]:
        """q_k = log(R_{k+1}/R_k) / log(R_k/R_{k-1}) on the residual sequence R_k = max |F_h(x_k)|
        (2 = quadratic). The rate is taken on the residual in one fixed norm: the relative
        residual divides by a scale of the current iterate (the size of each equation's terms
        at x_k), which changes between iterates (from x_0 = 0 to the solution) and would bias
        the ratios (Bratu from u = 0: 1.69 for a quadratic Newton). The relative residual only
        decides which triples touch round-off."""
        r = [it.residual for it in self.iterations]
        rel = [it.rel_residual for it in self.iterations]
        out = []
        for k in range(1, len(r) - 1):
            # skip triples that touch round-off (the last residual is then noise, not the rate)
            if (min(rel[k - 1], rel[k], rel[k + 1]) <= ROUNDOFF_FLOOR or r[k] >= r[k - 1]
                    or min(r[k - 1], r[k], r[k + 1]) <= 0.0):
                continue
            out.append(math.log(r[k + 1] / r[k]) / math.log(r[k] / r[k - 1]))
        return out

    def as_guess(self) -> dict:
        """This solution as an initial guess (continuation), by variable, in coefficient layout."""
        return {v: FieldData(v, self.coeffs[v.name], "coeff") for v in self.plan.variables}

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import newton_html
        return newton_html(self)

    def explain(self) -> str:
        lines = [f"Newton on NLBVP '{self.plan.problem.name}': "
                 + ("converged" if self.converged else "NOT converged")
                 + f" in {len(self.iterations) - 1} iteration(s)",
                 "  settings: " + ", ".join(f"{k}={v}" for k, v in self.settings.items())]
        lines += [it.explain() for it in self.iterations]
        q = self.observed_orders()
        if q:
            lines.append("  observed orders: " + ", ".join(f"{x:.2f}" for x in q))
        lines += [f"  note: {n}" for n in self.notes]
        from ..tolerances import ncc_floor_text
        floor = ncc_floor_text(self.plan, self.residual)
        if floor:
            lines.append(f"  {floor}")
        return "\n".join(lines)


def _pack(plan: Plan, group, coeffs: Mapping[str, np.ndarray], dtype) -> np.ndarray:
    """Coefficient arrays per variable -> full group vector (inverse of Plan.solve's unpacking)."""
    vls = plan.var_layouts(group)
    coords = plan.domain.coordsys.coords
    zc = plan.layout.zcoord
    fax = [coords.index(d.coord) for d in plan.layout.fdirs]
    x = np.zeros(sum(v.size for v in vls), dtype=dtype)
    for v, vl in zip(plan.variables, vls, strict=True):
        arr = coeffs[v.name]
        fidx = plan.layout.fourier_indices(vl.fdep, group)
        for ci, c in enumerate(_comps(v.tensorsig)):
            r0 = vl.offset + ci * vl.block
            for fj, fi in enumerate(fidx):
                idx = list(c) + [0] * len(coords)
                for a, j in zip(fax, fi, strict=True):
                    idx[len(c) + a] = j
                if vl.zdep:
                    idx[len(c) + coords.index(zc)] = slice(None)
                    x[r0 + fj * vl.nz: r0 + (fj + 1) * vl.nz] = arr[tuple(idx)]
                else:
                    x[r0 + fj] = arr[tuple(idx)]
    return x


def _unpack(plan: Plan, group, x: np.ndarray, out: dict[str, np.ndarray]) -> None:
    vls = plan.var_layouts(group)
    coords = plan.domain.coordsys.coords
    zc = plan.layout.zcoord
    fax = [coords.index(d.coord) for d in plan.layout.fdirs]
    for v, vl in zip(plan.variables, vls, strict=True):
        fidx = plan.layout.fourier_indices(vl.fdep, group)
        for ci, c in enumerate(_comps(v.tensorsig)):
            r0 = vl.offset + ci * vl.block
            for fj, fi in enumerate(fidx):
                idx = list(c) + [0] * len(coords)
                for a, j in zip(fax, fi, strict=True):
                    idx[len(c) + a] = j
                if vl.zdep:
                    idx[len(c) + coords.index(zc)] = slice(None)
                    out[v.name][tuple(idx)] = x[r0 + fj * vl.nz: r0 + (fj + 1) * vl.nz]
                else:
                    out[v.name][tuple(idx)] = x[r0 + fj]


pack_group, unpack_group = _pack, _unpack   # public names (continuation adapters)


#: rounding of a computed residual row, ROUNDING_FACTOR x eps (conatus._tolerances_internal)
_EPS = float(np.finfo(float).eps)
_ROUNDING = 1e3 * _EPS
#: a Newton step of at most this many eps x the largest coefficient of an unknown (its offset
#: included) is at the rounding of the stored numbers (Bratu at U0 = 1e3 oscillated by
#: one unit in the last place of 1000, 0.5 eps x 1000, step after step)
_STEP_ROUNDING = 4.0
#: an unknown whose part without its constant is at most this many eps x its largest coefficient is
#: a constant up to rounding, measured against its whole size ('s 1e3 eps took
#: Bratu u = 0.09 under an offset 1e12, 390 eps of it, for a constant and "converged" it 1 % off)
_CONSTANT_ROUNDING = 64.0
#: name of the parameter that switches the linearized nonlinear terms off in the split system
_SPLIT_PARAM = "cn_newton_split_off"
#: linearized terms this many times the own terms of an equation: they cancel (offset, background)
_CANCEL_RATIO = 10.0
#: a Newton step lies along a near-free mode of the Jacobian when its component along the mode
#: found by inverse iteration is at least this fraction of it
_DRIFT_SHARE = 0.5
#: inverse iterations for that mode, from the step itself (the step is J^-1 r, one already done)
_DRIFT_ITERATIONS = 2
#: an unconverged solve whose last residual is this many times the smallest one met returns
#: the iterate with the smallest residual, not the last (never a drifted iterate)
_DRIFTED = 10.0


def _row_scaled_residual(L, Ax: np.ndarray, x: np.ndarray, b: np.ndarray,
                         mean: np.ndarray | None = None):
    """(|A x - b|, |A| |x| + |b|, the same terms without the constant part) row by row, each row
    in units of its own largest coefficient.

    Each equation is then judged against the size of its own terms (max over its rows): one
    scale for the whole system let an unrelated v = 1e12 accept u = 1 for u^2 = 2 after 0
    iterations, and |A x| alone would lose the size of cancelling terms (u - v = 1 with u, v ~
    1e12 could never converge).

    ``mean`` (mean-free scales): the entries of x that hold the constant part of a field unknown
    (Fourier mode 0, Chebyshev T_0). With xbar those entries, the third array is
    |A| |x - xbar| + |b - A xbar|: for U = u + c written as U'' + lam exp(U - c) = 0, U(+-1) = c,
    the terms lam e^u c and the wall value c cancel, and the residual is judged against the terms
    of u (0.5.1: c = 1e9 at tol 1e-11 was "converged" after one step with a 2 % error)."""
    rn = np.asarray(abs(L).max(axis=1).todense()).ravel() if sp.issparse(L) \
        else np.abs(L).max(axis=1)
    rn = np.where(rn > 0, rn, 1.0)
    r = np.abs(Ax - b) / rn
    t = (abs(L) @ np.abs(x) + np.abs(b)) / rn
    if mean is None or not np.any(mean):
        return r, t, t
    xbar = np.where(mean, x, 0)
    tf = (abs(L) @ np.abs(x - xbar) + np.abs(b - L @ xbar)) / rn
    return r, t, np.minimum(tf, t)


def _mean_entries(plan: Plan, group, n: int) -> np.ndarray:
    """Entries of the group vector holding the constant part of a field unknown: Fourier index 0
    along every direction and Chebyshev coefficient 0, for every unknown that lives along the
    bounded direction (taus, which do not, are kept whole)."""
    mask = np.zeros(n, bool)
    for v, vl in zip(plan.variables, plan.var_layouts(group), strict=True):
        if not vl.zdep:
            continue
        fidx = plan.layout.fourier_indices(vl.fdep, group)
        for ci, _ in enumerate(_comps(v.tensorsig)):
            r0 = vl.offset + ci * vl.block
            for fj, fi in enumerate(fidx):
                if all(int(j) == 0 for j in np.atleast_1d(fi)):
                    mask[r0 + fj * vl.nz] = True
    return mask


class NewtonSolver:
    """Newton for an NLBVP. The tolerance ``tol`` is required; damping and iteration budget have declared defaults.

    ``ncc`` / ``data``: fixed coefficient fields of the problem (e.g. the coordinate r used as a
    weight), passed as ``FieldData`` or callables of the grids, exactly as for ``discretize``.
    """

    @renames("conatus.solvers.nlbvp:NewtonSolver.__init__")
    def __init__(self, problem: NLBVP, *, tol: float = REQUIRED, damping: float = NEWTON_DAMPING,
                 max_iterations: int = NEWTON_MAX_ITERATIONS,
                 ncc: Mapping[E.Field, Any] | None = None, params: Mapping[str, Any] | None = None,
                 ncc_cutoff: float | None = None, ncc_tail_tol: float = NCC_TAIL_TOL) -> None:
        if not isinstance(problem, NLBVP):
            from ..errors import InputTypeError
            raise InputTypeError(f"NewtonSolver takes an NLBVP, got {type(problem).__name__}",
                                 fix="NLBVP([u, ...]) with its equations; an IVP is time-stepped, an "
                                     "LBVP solved by discretize(pb).solve()")
        if not (0 < damping <= 1):
            from ..errors import OptionError
            raise OptionError(f"NewtonSolver: damping={damping!r} must be in (0, 1]",
                              fix="damping=1.0 (full Newton step) or a smaller step, e.g. 0.5")
        tol = require(tol, "tol", where="NewtonSolver()", suggest="tol=1e-10",
                      why="tol is the accuracy of the solution: Newton stops when max |F_h| / "
                          "scale <= tol, and the residual of every iterate is reported")
        if not tol > 0 or isinstance(max_iterations, bool) or not isinstance(
                max_iterations, (int, np.integer)) or max_iterations < 1:
            from ..errors import OptionError
            raise OptionError(f"NewtonSolver: tol={tol!r} > 0 and an integer "
                              f"max_iterations={max_iterations!r} >= 1 are required",
                              fix="tol=1e-10, max_iterations=20 (the residual of every "
                                  "iterate is reported)")
        self.problem = problem
        # self.tolerance: the v0.1 attribute name, kept (read by scripts); tol is the argument
        self.tol = self.tolerance = tol
        self.damping, self.max_iterations = damping, max_iterations
        self.fixed = dict(ncc or {})
        self.params = dict(params or {})
        self.ncc_cutoff, self.ncc_tail_tol = ncc_cutoff, ncc_tail_tol      # as discretize
        V = frozenset(problem.variables)
        self.nonlinear = problem.nonlinear_variables()
        self.base = {v: E.Field(f"U_{v.name}", v.domain, v.tensorsig, v.dtype)
                     for v in self.nonlinear}
        around = dict(self.base)
        self.newton = LBVP(problem.variables, name=f"Newton step of {problem.name}")
        # the same system with the linearized nonlinear terms multiplied by a parameter set to 0
        # and only the constant terms on the right (review r052i_adv 1a): its matrix
        # is the linear terms alone and its right-hand side the constant terms, so the residual
        # r = A x - b splits into the linear terms, the nonlinear terms t(U) themselves and the
        # constants, and each equation is judged against those, not against the linearization
        # t'(U) U, which a background U = c z + u makes c times too large
        off = E.Parameter(_SPLIT_PARAM, 0.0)
        self._split = LBVP(problem.variables, name=f"linear terms of {problem.name}")
        self._split_cache: dict | None = None
        self.linear_terms = 0
        self.nonlinear_terms = 0
        for eq in problem.equations:
            lhs_parts, rhs_parts, lin_only, const_only = [], [], [], []
            for t in _terms(E.add(eq.lhs, E.neg(eq.rhs))):
                d = t.degrees(V)
                if d == frozenset({1}):
                    lhs_parts.append(t)                         # linear: unchanged, cancels on RHS
                    lin_only.append(t)
                    self.linear_terms += 1
                    continue
                self.nonlinear_terms += 1
                if d != frozenset({0}):
                    lin_t = t.linearize(around, {v: v for v in V})
                    lhs_parts.append(lin_t)
                    lin_only.append(E.mul(off, lin_t))
                    t_lin_U = t.linearize(around, dict(self.base))
                    rhs_parts.append(E.add(t_lin_U, E.neg(t.substitute(self.base))))
                else:
                    rhs_parts.append(E.neg(t))
                    const_only.append(E.neg(t))
            lhs = E.add(*lhs_parts) if lhs_parts else None
            if lhs is None or lhs.is_zero():
                raise ProblemError(f"equation '{eq}' has a vanishing Jacobian row")
            rhs = E.add(*rhs_parts) if rhs_parts else 0
            self.newton.add_equation((lhs, rhs))
            self._split.add_equation((E.add(*lin_only), E.add(*const_only) if const_only else 0))

    # ------------------------------------------------------------------
    def _plan(self, base_coeffs: Mapping[str, np.ndarray],
              params: Mapping[str, Any] | None = None) -> tuple[Plan, dict]:
        data = {b: FieldData(b, base_coeffs[v.name], "coeff") for v, b in self.base.items()}
        ncc = {**self.fixed, **data}
        return discretize(self.newton, ncc=ncc, params={**self.params, **(params or {})},
                          ncc_cutoff=self.ncc_cutoff, ncc_tail_tol=self.ncc_tail_tol), ncc

    def discrete_system(self, coeffs: Mapping[str, np.ndarray],
                        params: Mapping[str, Any] | None = None, *,
                        check: bool = True) -> tuple[Plan, list]:
        """Newton system at the iterate ``coeffs``: per Fourier group (g, A, b, x) with
        F_h(x) = A x - b the discrete residual and A = F'(U) the Jacobian (used by continuation).
        ``params`` overrides parameter values (e.g. the continuation parameter). ``check=False``
        skips the rank report of A: only for callers that solve a bordered system which stays
        regular where A is singular (folds in continuation), and that say so."""
        plan, ncc = self._plan(coeffs, params)
        if check:
            plan.check()
        gdata = {f: plan._as_grid(f, d) for f, d in ncc.items()}
        rhs = plan._rhs_coeffs(gdata)
        dtype = complex if plan.layout.complex or self._complex_unknowns() else float
        out = []
        for g in plan.groups:
            gm = plan._assemble(g)
            if gm.L.shape[0] == 0:
                continue
            b = plan._group_rhs(g, rhs, gm)
            x = _pack(plan, g, coeffs, np.result_type(b, gm.L.dtype, dtype))
            out.append((g, gm.L, b, x))
        return plan, out

    def _complex_unknowns(self) -> bool:
        """A declared complex unknown is complex on any basis, Fourier or not."""
        return any(v.dtype.kind == "c" for v in self.problem.variables)

    def _probe(self) -> Plan:
        """The Newton step discretized once (layout, shapes, transforms). Newton's iteration is
        written for the Cartesian plan (fixed-basis layout, grid <-> coefficient helpers of
        ``Plan``): another geometry is refused here with a typed error (it raised a
        bare AttributeError on the plan's missing ``layout``)."""
        probe = discretize(self.newton, params=self.params)
        if not isinstance(probe, Plan):
            from ..errors import UnsupportedError
            geo = getattr(getattr(probe, "domain", None), "coordsys", None)
            raise UnsupportedError(
                f"NewtonSolver: nonlinear boundary-value problems on "
                f"{type(probe).__name__.removesuffix('Plan')} geometry "
                f"({getattr(geo, 'kind', 'non-Cartesian')} coordinates) are not implemented; "
                "only unmapped boxes are",
                why="Newton's iteration packs and unpacks the unknowns through the Cartesian "
                    "plan's layout",
                fix="time-step the problem to its steady state (m.simulate, then run until the "
                    "time derivative vanishes), or solve on a box")
        return probe

    def initial_coeffs(self, guess: Mapping[E.Field, Any]) -> dict[str, np.ndarray]:
        """Coefficient arrays of an initial guess (linear-only unknowns start at 0)."""
        probe = self._probe()
        dtype = complex if probe.layout.complex or self._complex_unknowns() else float
        return self._coeffs_from_guess(probe, guess, dtype)

    def _coeffs_from_guess(self, probe: Plan, guess: Mapping[E.Field, Any], dtype) -> dict[str, np.ndarray]:
        """Coefficients of ``guess`` on the probe plan, zero for an unknown it does not give."""
        coeffs = {}
        for v in self.problem.variables:
            if v in guess:
                g = probe._as_grid(v, guess[v])
                coeffs[v.name] = np.asarray(probe._to_coeffs(g, v.domain, v.rank), dtype=dtype)
            else:
                coeffs[v.name] = np.zeros(probe._grid_shape(v.domain, v.tensorsig), dtype=dtype)
        return coeffs

    def solve(self, guess: Mapping[E.Field, Any], *, require_convergence: bool = True) -> NLBVPSolution:
        """Newton from ``guess`` (every nonlinear variable needs one; linear ones start at 0)."""
        missing = [v.name for v in self.nonlinear if v not in guess]
        if missing:
            raise ProblemError(f"initial guess required for {missing} (they enter nonlinearly)")
        probe = self._probe()
        cplx = probe.layout.complex or self._complex_unknowns()
        dtype = complex if cplx else float
        coeffs = self._coeffs_from_guess(probe, guess, dtype)
        guess0 = self._size(coeffs)
        iterations: list[NewtonIteration] = []
        converged = False
        plan = probe
        floor_note, step_ok, prev_step, stalls = "", False, None, 0
        rounding_note, coarse_note, stuck = "", "", 0
        best = candidate = None
        acc = acc_abs = coarse = step = reach = 0.0
        # offset-free size of each nonlinear unknown in the guess: the step test's size is never
        # below it, so an unknown that converges to 0 (trivial state) can pass the step test
        self._guess_size = {v.name: self._free_size(v, coeffs[v.name]) for v in self.nonlinear}
        for k in range(self.max_iterations + 1):
            plan, ncc = self._checked_plan(coeffs, k, iterations)
            overflow, raw, eq_res, eq_scale, targets = self._residuals(plan, ncc, coeffs, dtype)
            if overflow:
                # Ax - b is not a number: max() would skip it and report a residual of zero.
                # Not converged, and no further step from such data.
                iterations.append(NewtonIteration(k, np.inf, np.inf, None))
                break
            rel, worst = block_relative_residual(eq_res, eq_scale)
            floor = self._floor
            if floor:
                floor_note = floor
            iterations.append(NewtonIteration(k, raw, rel, None,
                                              None if worst is None else self._eq_name(worst)))
            if np.isfinite(rel) and (best is None or rel < best[0]):
                best = (rel, k, coeffs)
            # convergence (review r052i_adv 1a): the residual test AND the step test
            # (the last full Newton step below tol x each unknown's size without its constant,
            # or at the rounding of the stored numbers) AND the accuracy the rounding allows
            # (of the unknowns, and the residual against each equation's own terms without the
            # floor: what the residual certifies) within tol. At k = 0 there is no
            # step: the guess is accepted only with a residual at rounding and no floor (as
            # PeriodicNewtonSolver): accepted a guess 70 % off at tol 1e-6.
            reach = max(acc, self._eq_rounding)
            if k == 0:
                ok = rel <= min(self.tolerance, _ROUNDING) and not floor
            else:
                ok = rel <= self.tolerance and step_ok and reach <= self.tolerance
            if ok:
                converged = True
                if floor and coarse:
                    coarse_note = (
                        f"an unknown varies by only {1 / coarse:.0f} eps of its largest coefficient "
                        f"(below {_CONSTANT_ROUNDING:g} eps): judged as a constant, against its whole size; "
                        f"its variation is known only to about {coarse:.1e} of itself")
                if floor and k > 0 and step > self.tolerance:
                    rounding_note = (
                        f"converged at the rounding of the stored numbers: the last Newton step was "
                        f"at most {_STEP_ROUNDING:g} eps x the largest coefficient of each unknown, and the "
                        f"accuracy that rounding allows, {reach:.1e} x each unknown's size without its "
                        f"constant part ({acc_abs:.1e} in absolute terms), is within tol = {self.tolerance:g}")
                break
            if k == self.max_iterations:
                break
            new = {n: a.copy() for n, a in coeffs.items()}
            step_prev = step if k > 0 else None
            iterations[-1].step = self._step(plan, targets, new)
            step, at_rounding, acc, acc_abs, coarse = self._step_ratio(coeffs, new)
            reach = max(acc, self._eq_rounding)
            # a step at the rounding of the stored numbers leaves nothing
            # to correct; it passes the step test, and the accuracy bound then decides
            # under a floor set by terms that cancel (offset, background) the size of an unknown
            # need not be the size the equations see (U = c z + u: c), so only a step at the
            # rounding passes there (review r052i_adv 1a: c = 1e9, tol 1e-6 "converged" 2.4e-5 off
            # with steps below tol x c)
            step_ok = at_rounding or (step <= self.tolerance and not (floor and self._cancel))
            grows = (step_prev is not None and not step_ok
                     and step >= (1 - NEWTON_DRIFT_SLACK * self.damping) * step_prev)
            if candidate is not None:
                if grows and rel >= candidate[2]:
                    # the step after the candidate does not shrink either and the residual has
                    # stopped decreasing: a drift, not progress (a damped or fold step lowers it;
                    # no slack here: with one, Bratu at lambda_c (1 - 1e-8), damping 0.05, tol
                    # 1e-13 stopped 4.1e-12 off instead of 1e-13)
                    coeffs, rounding_note = candidate[:2]
                    converged = True
                    break
                candidate = None
            if rel <= self.tolerance and reach <= self.tolerance and grows:
                # (review r052k_adv 5): the residual passes, and the step neither passes
                # nor shrinks (near a fold Newton's steps shrink, by 1/2 or faster, and are real
                # corrections:'s fix there must hold): a step along a near-free mode of the
                # Jacobian (a kink pinned only by exponentially small wall forces) is judged by its
                # component outside that mode. The iterate before the step is the candidate,
                # accepted when the next step does not shrink either (one growing step can be
                # Newton still converging along a mode pinned at first order: SH + 1e-5 cos(x +
                # 0.4) at tol 1e-6); never a drifted one (0.5.2 candidates drifted 0.57 away)
                drift = self._drift(plan, coeffs, eq_scale)
                if drift is not None:
                    candidate = (coeffs, drift, rel)
            coeffs = {n: (a if cplx else _real_part(a, n)) for n, a in new.items()}
            # at the rounding: an unreachable tol stops at once; a residual above tol stops
            # after three such steps (an unknown going to 0 may still shrink, review B)
            stuck = stuck + 1 if at_rounding and rel > self.tolerance else 0
            if at_rounding and (reach > self.tolerance or stuck >= 3):
                # nothing left to correct and tol out of reach: stop, say what is reached
                got = max(reach, rel)
                rounding_note = (
                    f"the Newton steps reached the rounding of the stored numbers (step {iterations[-1].step:.1e}, "
                    f"at most {_STEP_ROUNDING:g} eps x the largest coefficient): the accuracy reached is "
                    f"{got:.1e} x the size of each unknown without its constant part ({acc_abs:.1e} in "
                    f"absolute terms; rounding of the unknowns {acc:.1e}, residual against the equations' own "
                    f"terms {self._eq_rounding:.1e}), above tol = {self.tolerance:g}; pass "
                    f"tol >= {got:.1e}" + (", or write the equations for the deviation from the offset or "
                                          "background (u = U - c)" if self._cancel else ""))
                break
            # at the offset floor, above the rounding: two steps in a row that do not shrink are
            # a stall (a damped step shrinks by 1 - damping < 1, so it never stalls here)
            at_floor = bool(floor) and rel <= self.tolerance
            stalls = stalls + 1 if (at_floor and not at_rounding and prev_step is not None
                                     and step >= prev_step) else 0
            if stalls >= 2:
                break
            prev_step = step if at_floor and not at_rounding else None
        drifted_note = ""
        if not converged and best is not None and iterations and best[1] < iterations[-1].k:
            last = iterations[-1].rel_residual
            if not (np.isfinite(last) and last <= _DRIFTED * best[0]):
                # the iterates left the solution (a weakly determined direction, a lost basin):
                # the closest one is returned, said in the note
                coeffs = best[2]
                drifted_note = (f"not converged, and the last iterate's residual ({last:.1e}) is above "
                                f"{_DRIFTED:g} x the smallest met ({best[0]:.1e}, iterate k = {best[1]}): "
                                f"that iterate is returned, not the last")
        sol = NLBVPSolution(coeffs, iterations, converged, plan,
                            {"tolerance": self.tolerance, "damping": self.damping,
                             "max_iterations": self.max_iterations})
        if floor_note:
            sol.notes.append(floor_note)
        sol.notes += [n for n in (rounding_note, coarse_note, drifted_note) if n]
        got = None
        if not converged and iterations:
            # the accuracy reached, for the warning of a returned iterate
            last = iterations[-1].rel_residual
            got = max(reach, step if k > 0 else 0.0, last if np.isfinite(last) else np.inf)
        self._conclude(sol, converged, plan, coeffs, guess0, require_convergence, rounding_note, got)
        return sol

    def _step_ratio(self, old: Mapping[str, np.ndarray],
                    new: Mapping[str, np.ndarray]) -> tuple[float, bool, float, float, float]:
        """The Newton step test and where the step stands against the rounding of
        the stored numbers. Returns, over the nonlinear unknowns:

        * the largest full correction (X - x = change / damping) plus eps x the largest
          coefficient (the spacing of the stored numbers), over the size of the unknown without
          its constant part (its whole size when it is a constant up to rounding);
        * whether every correction is at that rounding (at most ``_STEP_ROUNDING`` eps x the
          largest coefficient, offset included): Newton has nothing left to correct;
        * the accuracy the rounding allows, eps x the largest coefficient over that size (the
          largest over the unknowns), and the same in absolute terms;
        * for an unknown judged as a constant (its variation at most ``_CONSTANT_ROUNDING`` eps of
          its largest coefficient) although that variation is above the rounding, eps x its largest
          coefficient over the variation: how coarsely the variation is known (0 otherwise).

        A correction below eps |x| is lost when added (U = 1e9 + u carries u to 1e-7 only), so a
        small step alone certifies nothing; the accuracy term says whether the rounding itself is
        within tol (at U0 = 1e3, tol 1e-11, the step oscillated by one unit in the
        last place of 1000 and's sum, step + eps |x|, stayed above tol while the rounding
        alone was below it)."""
        out, at_rounding, acc, acc_abs, coarse = 0.0, True, 0.0, 0.0, 0.0
        for v in self.nonlinear:
            a, b = np.asarray(new[v.name]), np.asarray(old[v.name])
            if not a.size:
                continue
            full = float(np.abs(a).max())
            free = a.copy()
            if v.domain is not None and v.domain.bases:
                free[(slice(None),) * v.rank + (0,) * (a.ndim - v.rank)] = 0
            fr = float(np.abs(free).max())
            size = fr if fr > _CONSTANT_ROUNDING * _EPS * full else full
            change = float(np.abs(a - b).max()) / self.damping
            st = change + _EPS * full
            rho = getattr(self, "_var_rounding", {}).get(v.name, 0.0)
            if full <= rho and change <= rho:
                # (review r052k_adv 2, D7): an unknown whose value and step are both at
                # the rounding of its equations (a multiplier or a field that is zero at the
                # solution) is converged; its own zero size is no scale (step / size ~ 1 forever)
                continue
            if full > 0:
                # the step against the larger of this size and the guess's (an unknown that
                # converges to 0 has no size of its own); the accuracy bound uses this size
                ssz = max(size, getattr(self, "_guess_size", {}).get(v.name, 0.0))
                out = max(out, st / ssz if ssz > 0 else np.inf)
                acc = max(acc, _EPS * full / size if size > 0 else np.inf)
                acc_abs = max(acc_abs, _EPS * full)
            at_rounding = at_rounding and change <= _STEP_ROUNDING * _EPS * full
            if fr <= _CONSTANT_ROUNDING * _EPS * full and fr > _STEP_ROUNDING * _EPS * full:
                # judged as a constant although it varies above the rounding: say how coarsely
                # its variation is known (an offset >= 1e13 x an O(0.1) deviation)
                coarse = max(coarse, _EPS * full / fr)
        return out, at_rounding, acc, acc_abs, coarse

    @staticmethod
    def _free_size(v, a) -> float:
        """Largest coefficient of ``a`` (the unknown ``v``) without its constant part."""
        a = np.asarray(a)
        if not a.size:
            return 0.0
        free = a.copy()
        if v.domain is not None and v.domain.bases:
            free[(slice(None),) * v.rank + (0,) * (a.ndim - v.rank)] = 0
        return float(np.abs(free).max())

    def _checked_plan(self, coeffs: Mapping[str, np.ndarray], k: int,
                      iterations: list[NewtonIteration]) -> tuple[Plan, dict]:
        """The Newton step plan at iterate k, its Jacobian rank-checked (a singular one is
        refused with the iteration history)."""
        plan, ncc = self._plan(coeffs)
        try:
            plan.check()                               # refuses a singular Jacobian
        except RankError as e:
            hist = "\n".join(it.explain() for it in iterations)
            raise RankError(f"Newton iterate k={k}: Jacobian refused (at k>0 the iterate "
                            f"probably left the basin: better guess, continuation or damping)"
                            f"\n{hist}\n{e}") from None
        return plan, ncc

    def _split_parts(self, plan: Plan, ncc: dict) -> list | None:
        """Per group of ``plan`` (same order), the matrix of the linear terms alone and the
        right-hand side of the constant terms alone: the split system assembled once
        (neither depends on the iterate). None when it cannot be assembled (then the scales fall
        back to those offset-free in the constant part only)."""
        if self._split_cache is None:
            try:
                from ..discretize.param_keys import problem_parameter_names
                used = problem_parameter_names(self._split)
                # only the parameters the split system holds (a parameter of a constant or
                # nonlinear term alone is not in it, and discretize refuses an unused key)
                prm = {k: v for k, v in self.params.items() if k in used}
                held = frozenset(f for eq in self._split.equations for side in (eq.lhs, eq.rhs)
                                 for f in side.free_fields())
                sncc = {f: d for f, d in ncc.items() if f in held}
                sp_plan = discretize(self._split, ncc=sncc, params={**prm, _SPLIT_PARAM: 0.0},
                                     ncc_cutoff=self.ncc_cutoff, ncc_tail_tol=self.ncc_tail_tol)
                gdata = {f: sp_plan._as_grid(f, d) for f, d in sncc.items()}
                rhs = sp_plan._rhs_coeffs(gdata)
                parts = []
                for _g, g2 in zip(plan.groups, sp_plan.groups, strict=True):
                    gm = sp_plan._assemble(g2)
                    parts.append((gm.L, sp_plan._group_rhs(g2, rhs, gm) if gm.L.shape[0] else None))
                self._split_cache = {"parts": parts}
            except Exception as err:  # noqa: BLE001  (any failure: the scales stand, said in explain)
                self._split_cache = {"parts": None, "why": f"{type(err).__name__}: {str(err)[:120]}"}
        return self._split_cache["parts"]

    def _residuals(self, plan: Plan, ncc: dict, coeffs: Mapping[str, np.ndarray], dtype):
        """(overflow, raw max |A x - b|, per-equation residual, per-equation scale, targets) at
        the iterate; targets are the (group, matrices, b, x) to step; overflow stops at the
        first group whose A x or b is not finite. Also sets ``self._floor`` (the floor note) and
        ``self._eq_rounding`` (largest residual over the equation's own terms, no floor)."""
        gdata = {f: plan._as_grid(f, d) for f, d in ncc.items()}
        rhs = plan._rhs_coeffs(gdata)
        raw = 0.0
        eq_res: dict[int, float] = {}
        eq_scale: dict[int, float] = {}
        eq_free: dict[int, float] = {}
        eq_own: dict[int, float] = {}
        targets = []
        self._floor = ""
        self._eq_rounding = 0.0
        # rounding of each unknown read from its equations: _ROUNDING x the
        # smallest, over the equations it enters, of the equation's whole terms over its largest
        # coefficient there;
        # a value and a step below it are the rounding of the equations, not a size
        self._var_rounding: dict[str, float] = {}
        var_terms: dict = {}
        parts = self._split_parts(plan, ncc)
        for gi, g in enumerate(plan.groups):
            gm = plan._assemble(g)
            if gm.L.shape[0] == 0:
                continue
            b = plan._group_rhs(g, rhs, gm)
            x = _pack(plan, g, coeffs, np.result_type(b, gm.L.dtype, dtype))
            Ax = gm.L @ x
            if not (np.all(np.isfinite(Ax)) and np.all(np.isfinite(b))):
                return True, raw, eq_res, eq_scale, targets
            r, t, tf = _row_scaled_residual(gm.L, Ax, x, b, _mean_entries(plan, g, x.size))
            own = None
            if parts is not None and parts[gi][0].shape == gm.L.shape:
                # the terms of each row as the user wrote them: linear terms
                # |L_lin| |x|, nonlinear terms t(U) = r - L_lin x + b_const, constants |b_const|
                Ll, bc = parts[gi]
                rn = np.asarray(abs(gm.L).max(axis=1).todense()).ravel() if sp.issparse(gm.L) \
                    else np.abs(gm.L).max(axis=1)
                rn = np.where(rn > 0, rn, 1.0)
                bc = np.zeros_like(b) if bc is None else bc
                own = (abs(Ll) @ np.abs(x) + np.abs((Ax - b) - Ll @ x + bc) + np.abs(bc)) / rn
            raw = max(raw, float(np.max(np.abs(Ax - b))))
            aL = abs(gm.L).tocsc() if sp.issparse(gm.L) else np.abs(gm.L)
            rnl = np.asarray(aL.max(axis=1).todense()).ravel() if sp.issparse(aL) else aL.max(axis=1)
            eqs = np.fromiter((row[0] for row in gm.rows), dtype=int, count=len(gm.rows))
            for v, vl in zip(plan.variables, plan.var_layouts(g), strict=True):
                if not vl.size:
                    continue
                blk = aL[:, vl.offset:vl.offset + vl.size]
                cm = np.asarray(blk.max(axis=1).todense()).ravel() if sp.issparse(blk) else blk.max(axis=1)
                for e in np.unique(eqs[cm > 0]):
                    m = eqs == e
                    tc = var_terms.setdefault((v.name, int(e)), [0.0, 0.0])
                    tc[0] = max(tc[0], float(np.max(t[m] * rnl[m])))
                    tc[1] = max(tc[1], float(np.max(cm[m])))
            for e in np.unique(eqs):
                m = eqs == e
                eq_res[int(e)] = max(eq_res.get(int(e), 0.0), float(np.max(r[m])))
                eq_scale[int(e)] = max(eq_scale.get(int(e), 0.0), float(np.max(t[m])))
                eq_free[int(e)] = max(eq_free.get(int(e), 0.0), float(np.max(tf[m])))
                if own is not None:
                    eq_own[int(e)] = max(eq_own.get(int(e), 0.0), float(np.max(own[m])))
            targets.append((g, gm, b, x))
        # the scale of each equation: its own terms (linear terms, nonlinear terms
        # t(U), constants removed only the constant part of the unknowns, and a background
        # c z kept the scale at c), never below the rounding of its whole terms over tol (a
        # residual there is rounding: the step test and the accuracy bound then decide) and never
        # above the whole terms. Where the nonlinear terms cancel among themselves (own terms at
        # the rounding of the whole)'s offset-free scale stands.
        floor, cancel = [], False
        self._cancel = False
        # every equation's residual at the rounding of its whole terms (then a step
        # that does not pass is noise over a near-free mode, ``_drift``; near a fold it is not)
        for (vn, _e), (tm, cf) in var_terms.items():
            # per equation, not per row: a multiplier enters only the mean row, where the terms
            # of an odd pattern vanish; its scale is its equation's
            if cf > 0:
                self._var_rounding[vn] = min(self._var_rounding.get(vn, np.inf), _ROUNDING * tm / cf)
        for e, full in eq_scale.items():
            free = eq_free.get(e, full)
            if e in eq_own and eq_own[e] > _CONSTANT_ROUNDING * _EPS * full:
                free = min(eq_own[e], full)
            # the residual against the equation's own terms, without the floor: what the
            # residual certifies (the floor below only keeps the iteration going). Only where
            # the cancellation is not that of the constant part of the unknowns:
            # there the terms without that constant (tf) are of the size of the own terms, the
            # residual's rounding is the offset's, removed again by the solve, and the rounding
            # of the unknowns (eps |x| / size, in the step test) is the accuracy; the residual
            # over the own terms overstated it 70 times (d05h cheb_cubic_robin, offset 1e3: 2.8e-11
            # stated, 3.9e-13 measured, tol 1e-11 refused). A background (U = c z + u) keeps tf
            # at the linearized terms, and the residual over the own terms is then the bound.
            explained = e in eq_own and eq_free.get(e, full) <= _CANCEL_RATIO * eq_own[e]
            # (review r052k_adv 1): only where the linearized terms are _CANCEL_RATIO
            # x the own terms (they cancel); without a cancellation a residual at the rounding of
            # the equation's terms certifies the accuracy the step test measures (Berman flow,
            # Re = 1, tol 1e-13 was refused with no offset in the problem)
            cancelling = full > _CANCEL_RATIO * free
            if cancelling and not explained:
                self._eq_rounding = max(self._eq_rounding, eq_res.get(e, 0.0) / free if free > 0
                                        else (np.inf if eq_res.get(e, 0.0) else 0.0))
            s_ = max(free, min(full, _ROUNDING * full / self.tolerance))
            if s_ > free:
                ratio = full / free if free > 0 else np.inf
                cancel = cancel or ratio > _CANCEL_RATIO
                floor.append(f"{self._eq_name(e)[:40]}: rounding floor {_ROUNDING * full:.1e} = "
                             f"{_ROUNDING * full / free if free > 0 else np.inf:.1e} x its own terms"
                             + (f" (its linearized terms are {ratio:.1e} x those)" if ratio > _CANCEL_RATIO else ""))
            eq_scale[e] = s_
        self._cancel = cancel
        if floor:
            if cancel:
                self._floor = (f"tolerance tol = {self.tolerance:g} is below the rounding of terms that "
                               "cancel in the equations, a constant offset or a background carried by "
                               "the unknowns (" + "; ".join(floor) + "): the residual cannot certify tol, "
                               "so the last Newton step must be below tol x each unknown's size and the "
                               "rounding must allow tol; if it does not, write the equations for the "
                               "deviation (u = U - c, or U - c z) or loosen tol")
            else:
                self._floor = (f"tolerance tol = {self.tolerance:g} is below the rounding of the residual "
                               f"({_ROUNDING:.1e} x the terms of the equations: " + "; ".join(floor)
                               + "): the last Newton step decides; loosen tol if it does not converge")
        return False, raw, eq_res, eq_scale, targets

    def _step(self, plan: Plan, targets: list, new: dict) -> float:
        """Damped Newton step of every group written into ``new``; returns max |change|."""
        step = 0.0
        self._last_groups = []
        for g, gm, b, x in targets:
            A = gm.L.tocsc()
            if np.iscomplexobj(b) and not np.iscomplexobj(A.data):
                A = A.astype(complex)
            lu = spla.splu(A)
            X = lu.solve(b)
            self._last_groups.append((g, gm, lu, x, X))
            xn = x + self.damping * (X - x)
            step = max(step, float(np.max(np.abs(xn - x))))
            _unpack(plan, g, xn, new)
        return step

    def _drift(self, plan: Plan, coeffs: Mapping[str, np.ndarray], eq_scale: Mapping[int, float]) -> str | None:
        """The last full step d = X - x split into its part along the near-free mode n of each
        group's Jacobian (inverse iteration from d, ``_DRIFT_ITERATIONS`` solves with the same
        factors) and the rest. Accepted, returning the note, when the part along n is
        most of the step (``_DRIFT_SHARE``), moving along it changes the residual by at most tol x
        each equation's scale (the equations cannot tell those states apart to tol), and the rest
        of the step passes the step test. None otherwise."""
        perp = {nm: np.array(a, copy=True) for nm, a in coeffs.items()}
        along = {nm: np.array(a, copy=True) for nm, a in coeffs.items()}
        eq_d: dict[int, float] = {}
        share_num = share_den = 0.0
        sigma = 0.0
        self._drift_diag = None
        for g, gm, lu, x, X in self._last_groups:
            d = X - x
            nd = float(np.linalg.norm(d))
            if not nd > 0:
                continue
            nvec = d / nd
            for _ in range(_DRIFT_ITERATIONS):
                nvec = lu.solve(nvec)
                nn = float(np.linalg.norm(nvec))
                if not (nn > 0 and np.isfinite(nn)):
                    return None
                nvec = nvec / nn
            a = np.vdot(nvec, d)
            dn = a * nvec
            share_num += float(np.linalg.norm(dn)) ** 2
            share_den += nd ** 2
            # the residual change along the mode, row by row in units of the row's largest entry
            rn = np.asarray(abs(gm.L).max(axis=1).todense()).ravel() if sp.issparse(gm.L) \
                else np.abs(gm.L).max(axis=1)
            rd = np.abs(gm.L @ dn) / np.where(rn > 0, rn, 1.0)
            sigma = max(sigma, float(np.max(np.abs(gm.L @ nvec) / np.where(rn > 0, rn, 1.0))))
            eqs = np.fromiter((row[0] for row in gm.rows), dtype=int, count=len(gm.rows))
            for e in np.unique(eqs):
                eq_d[int(e)] = max(eq_d.get(int(e), 0.0), float(np.max(rd[eqs == e])))
            dp = d - dn
            _unpack(plan, g, x + self.damping * dp, perp)
            _unpack(plan, g, x + self.damping * dn, along)
        if not share_den:
            return None
        rel_d, _ = block_relative_residual(eq_d, dict(eq_scale))
        sp_, at_r, _, _, _ = self._step_ratio(coeffs, perp)
        share = float(np.sqrt(share_num / share_den))
        self._drift_diag = {"share": share, "sigma": sigma, "rel_d": rel_d, "perp": sp_, "perp_at_rounding": at_r}
        # no bound on sigma itself: the row-scaled |J n| of a kink's translation (2.7e-5 at eps
        # 0.07) is above that of a fold's slow direction (2.2e-4 near lambda_c is the same order);
        # the steps tell them apart (they shrink near a fold), sigma is kept for explain only
        if share < _DRIFT_SHARE or not rel_d <= self.tolerance:
            return None
        if not (sp_ <= self.tolerance or at_r):
            return None
        sa, _, _, _, _ = self._step_ratio(coeffs, along)
        return (f"converged with one direction determined only weakly: the last Newton step lies along a "
                f"near-free mode of the Jacobian (moving the state along it changes the residual by "
                f"{rel_d:.1e} x the equations' terms, within tol = {self.tolerance:g}), so the state is "
                f"known along that mode only to about {sa:.1e} x the size of the unknowns (a front or a "
                f"pattern that can slide, or the slow direction near a fold at a tol below the rounding "
                f"of the residual); the rest of the step ({sp_:.1e}) is within tol. "
                "The iterate before that step is returned.")

    def _conclude(self, sol: NLBVPSolution, converged: bool, plan: Plan,
                  coeffs: Mapping[str, np.ndarray], guess0: float,
                  require_convergence: bool, rounding_note: str = "",
                  got: float | None = None) -> None:
        """Notes of a converged solution (trivial state, tails); refusal of a non-converged one
        unless the caller asked for the last iterate."""
        if converged:
            self._trivial_note(sol, guess0)
            from ..discretize.plan import solution_statement
            tails = solution_statement(plan, coeffs).statement()   # as a linear solve
            if tails:
                sol.notes.append(tails)
        if not converged and not require_convergence:
            # a returned iterate that is not converged is said by a warning, not only by the
            # result's flag (the d05h campaign saw "converged" become "NOT
            # converged" under an offset with no warning)
            warnings.warn(CorrectnessWarning(
                f"NewtonSolver on NLBVP '{self.problem.name}': NOT converged to tol = {self.tol:g} in "
                f"{len(sol.iterations) - 1} iteration(s); the last iterate is returned "
                f"(require_convergence=False). Accuracy reached: about {got:.1e} x the size of each "
                "unknown without its constant part (largest of the last relative residual, the last "
                "Newton step and the rounding bound). "
                + (rounding_note if rounding_note else "See explain() for the iteration table.")),
                stacklevel=3)
        if require_convergence and not converged:
            raise NewtonNotConverged(
                sol.explain(), where=f"NewtonSolver on NLBVP '{self.problem.name}'",
                why=rounding_note or (
                    f"the residual did not fall below tol={self.tol:g} within "
                    f"max_iterations={self.max_iterations} (damping={self.damping:g}); the table "
                    "above shows whether it stalled, oscillated or diverged"),
                fix=("loosen tol to the accuracy reached, or write the equations for the deviation "
                     "from the constant part; require_convergence=False returns the last iterate, "
                     "flagged not converged") if rounding_note else (
                    "start closer (a solution at a nearby parameter, then continuation), damp the "
                    "steps (damping=0.5), or raise max_iterations if the residual still decreases; "
                    "require_convergence=False returns the last iterate, flagged not converged"))

    def _eq_name(self, i: int) -> str:
        """Equation i of the problem, as written (for the iteration table)."""
        eqs = self.problem.equations
        return f"equation [{i}] {str(eqs[i])[:60]}" if 0 <= i < len(eqs) else f"equation [{i}]"

    def _size(self, coeffs: Mapping[str, np.ndarray]) -> float:
        """max |coefficient| over the nonlinear unknowns (the state Newton is solving for)."""
        vals = [float(np.max(np.abs(coeffs[v.name]))) for v in self.nonlinear
                if v.name in coeffs and np.size(coeffs[v.name])]
        return max(vals, default=0.0)

    def _trivial_note(self, sol: NLBVPSolution, guess0: float) -> None:
        """Flag a converged solution that is the trivial state (NEWTON_TRIVIAL_FRACTION: a 1e-6 guess that converges to u = 0 is not reported as converged without a word)."""
        end = self._size(sol.coeffs)
        thr = NEWTON_TRIVIAL_FRACTION * guess0
        sol.notes.append(f"trivial-state check: max |u| = {end:.3e} vs {NEWTON_TRIVIAL_FRACTION:g} "
                         f"x the guess ({guess0:.3e})")
        if self.nonlinear and end <= thr:
            sol.trivial = True
            sol.notes.append("converged to the trivial state u = 0 (the unknowns "
                             + ", ".join(v.name for v in self.nonlinear) + " vanish): not the "
                             "branch the guess was aimed at; a non-trivial solution needs a "
                             "larger guess or continuation from a known branch")

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import explain_html
        return explain_html(self)

    def explain(self) -> str:
        lines = [f"NewtonSolver for NLBVP '{self.problem.name}'",
                 f"  unknowns: {', '.join(v.name for v in self.problem.variables)}",
                 f"  nonlinear in: {', '.join(v.name for v in self.nonlinear) or '(none)'}; base "
                 f"fields {', '.join(b.name for b in self.base.values())} (current iterate, NCC)",
                 f"  terms: {self.linear_terms} linear (kept, cancel on the RHS), "
                 f"{self.nonlinear_terms} nonlinear/constant (exact Fréchet derivative of the IR)",
                 "  update: x <- x + damping (X - x), with F'(U) X = F'(U) U - F(U)",
                 "  convergence: for every equation, max |F_h| / max (|L| |x| + |t(U)| + |c|) over "
                 "its rows (rows in their own unit; L the linear terms, t(U) the nonlinear terms, c "
                 "the constants: each equation against its own terms, not its linearization, so an "
                 "offset or a background carried by U cancels); and the last full Newton step below "
                 "tol x each unknown's size without its constant part (or at the rounding of the "
                 "stored numbers); and the accuracy the rounding allows (eps x each unknown's "
                 "largest coefficient over that size, and the residual against each equation's own "
                 "terms) within tol. At iteration 0 only a residual at 1e3 eps is accepted",
                 f"  tolerance (largest of those ratios) = {self.tolerance:g}, "
                 f"damping = {self.damping:g} (fixed), "
                 f"max_iterations = {self.max_iterations}",
                 "  linear-only unknowns (taus...) start at 0: Newton solves for them exactly",
                 "  Newton system per iteration:"]
        lines += ["    " + s for s in self.newton.explain().splitlines()]
        return "\n".join(lines)
