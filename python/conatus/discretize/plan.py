"""Discretization plan: per-group sparse systems, structural rank report, LBVP solve.

``discretize(problem, ...)`` compiles the LHS of every equation, group by group
(one group = one Fourier wavenumber per periodic direction), into sparse
matrices in Olver–Townsend coefficient spaces:

    M dX/dt + L X = F        (IVP)      L X = F      (LBVP)      L X + sigma M X = 0   (EVP)

The matrices, the boundary rows and the tau columns are public
(``plan.matrices(group)``), so a propagator, a monodromy or an adjoint never
requires reverse engineering. Before any factorization, the
rank report refuses non-square or structurally singular systems,
and small blocks get a numerical null-space check (missing gauge).
"""
from __future__ import annotations

import copy
import functools
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import structural_rank

from ..errors import (CorrectnessWarning, OptionError, RankError,  # public class: conatus.errors
                      ResolutionWarning, UnsupportedError, warn_user)
from ..ir import expr as E
from ..ir.bases import AnnulusBasis, CompoundChebyshev, Hermite, Laguerre, RealFourier
from ..ir.domain import Domain
from ..ir.expr_algebra import _same_callable
from ..ir.problem import EVP, IVP, LBVP, Problem
from ..ir.symmetry import SymmetryError, component_parity, drop_wrong_parity
from ..ir.tau_family import ANNULUS_CLEAN, BEAM_LEVEL, coarse_annuli, concerned_lifts, growing_annuli, growing_beams, unclean_annuli
from ..reference import transforms as T
from ..reference.evaluate import FieldData, ReferenceEvaluator, on_grid
from .._calls import _SOURCE, Held, Record, Session, call, recorded, shared
from . import ultraspherical as us
from .compiler import Compiler, DiscretizationError, _comps
from .conditioning import (COEFFICIENT_DRAWS, SCALED_CONDITION_MAX, LargestAnswer, at_rounding_distance, forward_error,
                           judge_answer, judge_solve, scaled_condition, weakly_determined)
from .divergence_tau import at_values
from .wall_value import judge_growth, judge_wall_values
from .equation_scale import (equation_of_rows, equation_residual, rank_scalings, solve_scaled,
                             unknown_of_cols)
from .layout import GroupItem, Layout, ObjLayout
from .galerkin_tau import GalerkinTaus, condition_functions, read_galerkin_taus, tau_blocks
from .projection import (projected_equations, projection, term_factors, trace_factors, unbounded_equations,
                         varies_along)
from .rounding import CoefficientRounding, Perturbation, added_terms, rounding_window
from ..tolerances import NCC_TAIL_TOL, OFFSET_ROUNDING, ROUNDING_SAFETY, ncc_floor_text  # declared defaults
from .param_keys import (PlanParams, check_assembled_params, check_param_keys,
                         check_param_values, judge_interfaces, judge_sources, problem_parameter_names)
from .._repr import compact_repr

__all__ = ["discretize", "Plan", "GroupMatrices", "GroupRank", "RankError", "LBVPSolution", "solution_statement"]

#: variation of a coefficient above which a product of two on a Legendre, ultraspherical or Jacobi axis is warned of
#: (measured: rates right at 55, false growing ones at 148)
PRODUCT_RATIO = 55.0
NUMERICAL_RANK_MAX = 2000   # dense SVD null-space check for blocks up to this size


@dataclass
class GroupMatrices:
    """Public sparse matrices of one group (full space, or the symmetry subspace if reduced)."""
    __repr__ = compact_repr   # one line, arrays by shape

    group: tuple[GroupItem, ...]
    label: str
    L: sp.csr_matrix
    M: sp.csr_matrix
    rows: list[tuple[int, tuple, str]]      # (equation index, component, kind)
    cols: list[tuple[str, tuple, str]]      # (variable name, component, kind)
    row_index: np.ndarray                   # for each row: position in the full group system
    col_index: np.ndarray
    lam: dict[tuple[int, tuple], int | None]
    reduced: bool = False

    @property
    def bc_rows(self) -> np.ndarray:
        """Positions of the boundary-condition rows."""
        return np.array([i for i, r in enumerate(self.rows) if r[2] == "boundary"], dtype=int)

    @property
    def tau_cols(self) -> np.ndarray:
        """Positions of the tau columns."""
        return np.array([i for i, c in enumerate(self.cols) if c[2] == "tau"], dtype=int)

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of L."""
        return self.L.shape

    def explain(self) -> str:
        """Shapes, non-zeros, boundary rows, tau columns and unknowns by kind."""
        kinds: dict = {}
        for _, _, k in self.cols:
            kinds[k] = kinds.get(k, 0) + 1
        return (f"GroupMatrices [{self.label}]{' (symmetry subspace)' if self.reduced else ''}: "
                f"L, M of shape {self.shape}, nnz(L)={self.L.nnz}, nnz(M)={self.M.nnz}; "
                f"{len(self.bc_rows)} boundary rows, {len(self.tau_cols)} tau columns; "
                "unknowns by kind: " + ", ".join(f"{k}={n}" for k, n in sorted(kinds.items())))


@dataclass
class GroupRank:
    """Rank report of one group: unknowns and equations by kind, structural rank and
    the dense numerical rank of small blocks; ``ok`` is the verdict, ``explain()`` the table."""

    label: str
    unknowns: dict[str, int]
    equations: dict[str, int]
    structural_rank: int
    numerical: str        # "full", "deficient (k)", "skipped (size n > max)"
    null_hint: str = ""
    # what is left to decide on the answer (conditioning.judge_answer): the report itself when the
    # singular values are small but the matrix is not singular to rounding, or the weakly held unknowns
    _judge = None

    @property
    def n_unknowns(self) -> int:
        """Number of unknown columns of the group."""
        return sum(self.unknowns.values())

    @property
    def n_equations(self) -> int:
        """Number of equation rows of the group."""
        return sum(self.equations.values())

    @property
    def ok(self) -> bool:
        """True when the group is square, structurally full rank and not numerically deficient."""
        return (self.n_unknowns == self.n_equations == self.structural_rank
                and not self.numerical.startswith("deficient"))

    def explain(self) -> str:
        """The rank table and its PASS/FAIL verdict."""
        u, q = self.unknowns, self.equations
        lines = [
            f"System rank analysis [{self.label}]",
            "-" * 44,
            f"Unknown coefficient DOFs   {u.get('field', 0):8d}",
            f"Tau DOFs                   {u.get('tau', 0):8d}",
            f"Gauge/constant DOFs        {u.get('constant', 0):8d}",
            f"PDE equations              {q.get('bulk', 0):8d}",
            f"Boundary equations         {q.get('boundary', 0):8d}",
            f"Gauge/constraint equations {q.get('constraint', 0):8d}",
            f"Structural rank            {self.structural_rank:8d} / {self.n_unknowns}",
            f"Numerical rank             {self.numerical}",
        ]
        if self.null_hint:
            lines.append(f"  null space: {self.null_hint}")
        lines.append("PASS" if self.ok else "FAIL")
        return "\n".join(lines)

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import group_rank_html
        return group_rank_html(self)


def _rank_diagnosis(r: GroupRank, problem: Problem) -> tuple[str, str, str]:
    """Plain-words reading of a failed rank report: (why, fix, where). Counts only, no guess
    is applied; the IR count per non-periodic direction names missing / extra conditions."""
    u, q = r.unknowns, r.equations
    taus, bcs = u.get("tau", 0), q.get("boundary", 0)
    gauge_u, gauge_q = u.get("constant", 0), q.get("constraint", 0)
    where = f"group [{r.label}] of {problem.kind} '{problem.name}'"
    try:
        dirs = [d for d in problem.rank_report().directions if not d.consistent]
    except Exception as err:  # noqa: BLE001 -- the IR count is advisory; its failure is said
        dirs = []
        where += f"; IR count per direction unavailable ({type(err).__name__}: {err})"
    for d in dirs:
        where += (f"; along {d.coord.name}: total differential order {d.order_sum}, "
                  f"{d.boundary_components} boundary-condition and {d.tau_variable_components} "
                  "tau component(s)")
    for d in dirs:
        if d.boundary_components < d.order_sum:
            k = d.order_sum - d.boundary_components
            return (f"{k} boundary condition(s) missing along {d.coord.name}: a problem of total "
                    f"order {d.order_sum} in {d.coord.name} needs {d.order_sum} conditions (a "
                    "difference can be legitimate with a pressure gauge; here the discrete "
                    "system is singular)",
                    f"add the missing condition(s) with pb.add_bc(interp(f, {d.coord.name}, "
                    "'left'), interp(f, " + d.coord.name + ", 'right'), ...); for a fourth-order "
                    "equation give f and its derivative at each wall", where)
        if d.boundary_components > d.order_sum:
            return (f"{d.boundary_components - d.order_sum} boundary condition(s) too many along "
                    f"{d.coord.name} (total order {d.order_sum})",
                    "remove the extra condition(s); keep as many as the differential order", where)
    if r.n_equations > r.n_unknowns:
        if bcs > taus:
            return (f"{bcs} boundary equations but {taus} tau DOFs: every boundary condition needs "
                    "a tau term lifted into a bulk equation, otherwise the system has more "
                    f"equations ({r.n_equations}) than unknowns ({r.n_unknowns})",
                    "add the conditions with pb.add_bc(...) (it creates and lifts the taus), or "
                    "declare tau fields and add lift(tau, basis, -k) terms to the bulk equation",
                    where)
        return (f"{r.n_equations} equations for {r.n_unknowns} unknowns",
                "remove the extra equation(s) or declare the missing variable(s)", where)
    if r.n_equations < r.n_unknowns:
        if gauge_u > gauge_q:
            return (f"{gauge_u} constant (gauge) unknown(s) but {gauge_q} constraint equation(s)",
                    "add the gauge condition, e.g. integ(p) = 0 for the pressure level", where)
        if taus > bcs:
            return (f"{taus} tau DOFs for {bcs} boundary equations: {taus - bcs} condition(s) "
                    "missing", "add the boundary conditions that close the tau terms", where)
        return (f"{r.n_equations} equations for {r.n_unknowns} unknowns",
                "add the missing equation(s) or remove unused variable(s)", where)
    if r.numerical.startswith("deficient"):
        return ("the square system is numerically singular" + (f" ({r.null_hint})" if r.null_hint
                                                              else ""),
                "pure Neumann conditions or a pressure fix a level only up to a constant: add a "
                "gauge (integ(p) = 0 with a constant tau); if a parameter is exactly on an "
                "eigenvalue of the operator, move it", where)
    return (f"the system is square but structurally singular (rank {r.structural_rank} of "
            f"{r.n_unknowns}): some unknown is not reached by any equation, or two conditions "
            "fix the same thing (e.g. only Neumann conditions, or both conditions at one wall)",
            "check pb.explain() (rank report per direction); for pure Neumann add a gauge "
            "(integ(u) = 0 with a constant tau)", where)


def rhs_cancellation(rhs: list, problem: Any, term_size: Any) -> list:
    """Per equation, the largest additive term of its right-hand side over the right-hand side
    itself (max |coefficient| of each), None for a zero or one-term right-hand side.
    ``term_size(i, term)``: max |coefficient| of one term of equation i, in the plan's layout."""
    out = []
    for i, (eq, r) in enumerate(zip(problem.equations, rhs, strict=True)):
        terms = eq.rhs.args if isinstance(eq.rhs, E.Add) else ()
        size = float(np.abs(np.asarray(r)).max(initial=0.0)) if r is not None and np.size(r) else 0.0
        if len(terms) < 2 or not size > 0:
            out.append(None)
            continue
        out.append(max(float(term_size(i, t)) for t in terms) / size)
    return out


def rounding_response(solve_rhs: Any, rhs_of: Any, data: Mapping[Any, Any],
                      out: Mapping[str, np.ndarray], rhs: list) -> tuple[dict, list]:
    """The measured rounding response of a solve (review r052i_adv 3): every datum is
    perturbed by eps x its largest value at each point (seeded uniform noise, the size of the
    rounding of a transform or of storing it), the right-hand sides are evaluated again
    (``rhs_of``: derivatives of the data amplify the perturbation as they amplify its rounding)
    and solved (``solve_rhs``). Returns (max |change| of each unknown, max |change| of each
    right-hand side, None where it has none). A right-hand side whose terms cancel carries noise
    of this size; a solution no larger than its response to it is that noise."""
    eps = float(np.finfo(float).eps)
    rng = np.random.default_rng(20261218)
    pert = {}
    for f, d in data.items():
        a = np.asarray(d) if isinstance(d, np.ndarray) else None
        if a is None or not a.size or not np.issubdtype(a.dtype, np.number):
            pert[f] = d
            continue
        m = float(np.abs(a).max())
        xi = rng.uniform(-1.0, 1.0, a.shape)
        if np.iscomplexobj(a):
            xi = xi + 1j * rng.uniform(-1.0, 1.0, a.shape)
        pert[f] = a + eps * m * xi
    rhs2 = rhs_of(pert)
    out2 = solve_rhs(rhs2)
    dvar = {n: float(np.abs(np.asarray(out2[n]) - np.asarray(x)).max(initial=0.0))
            for n, x in out.items() if n in out2}
    drhs = [None if r is None or r2 is None else
            float(np.abs(np.asarray(r2) - np.asarray(r)).max(initial=0.0))
            for r, r2 in zip(rhs, rhs2, strict=True)]
    return dvar, drhs


def solution_statement(plan: Any, coeffs: Mapping[str, np.ndarray], rhs: Any = None,
                       cancel: Any = None, noise: Any = None, reduced: bool = False,
                       newton: bool | None = None, tol: float | None = None, problem: Any = None) -> Any:
    """What the residual of a solve cannot say, warned and kept for ``explain()``: spectral tails
    above ``SOLVE_TAIL_TOL`` (``conatus.resolution.solution_tails``; the residual is small on any
    grid) and data that break the compatibility condition of the problem, absorbed by a gauge
    constant (``compatibility.gauge_defects``; the constant is part of the solution).
    ``cancel``: per-equation cancellation ratios of the right-hand sides (``rhs_cancellation``).
    ``newton``: ``coeffs`` come from a nonlinear solve (default: yes for a Cartesian plan, whose
    linear solves pass False), stopped at ``tol``, of ``problem`` (default: the plan's own)."""
    from ..errors import CorrectnessWarning, _warn_user
    from ..resolution import solution_tails
    from .compatibility import SolveStatement, gauge_defects
    tails = solution_tails(plan, coeffs, rhs, cancel, noise)
    tails.warn()
    defects, unchecked = [], ""
    try:
        defects = gauge_defects(plan, coeffs, reduced=reduced, cancel=cancel, tol=tol,
                                newton=type(plan) is Plan if newton is None else newton,
                                tail=max(tails.data_worst or 0.0, tails.worst[1] if tails.worst else 0.0))
    except Exception as err:  # noqa: BLE001 -- a detection: the answer stands, its absence is said
        unchecked = f"{type(err).__name__}: {err}"
    warned = [d for d in defects if d.warned]
    for d in warned:
        _warn_user(d.explain(), CorrectnessWarning)
    # a translated script records them, whichever solver was given its problem
    listener = getattr(plan.problem if problem is None else problem, "_on_solve", None)
    if listener is not None:
        listener(warned)
    return SolveStatement(tails, defects, unchecked)


#: data outside a declared symmetry subspace, relative to the largest term of their equation, at
#: or below which they are the rounding of their computation
SUBSPACE_ROUNDING = 1e-12


class _OutsideSubspace:
    """The right-hand-side data a symmetry subspace cannot hold, judged equation by equation: the
    dropped rows of an equation against its largest datum or term, max(|b|, |A| |x|) over all its
    rows and groups. An equation written times 1e8, or data of size 1e-14, give the same verdict
    (the rounding of a transform scales with the data it transforms). An equation whose only data
    are rounding has no such reference: they are dropped, with a warning, at the rounding of the
    largest datum of the problem (``drop_wrong_parity``)."""

    def __init__(self, equations: Any, largest: float) -> None:
        n_eq = len(equations)
        self.equations, self.largest = equations, largest
        self.size, self.lost, self.where = np.zeros(n_eq), np.zeros(n_eq), [""] * n_eq

    def add(self, label: str, full: GroupMatrices, b: np.ndarray, x: np.ndarray, kept: np.ndarray) -> None:
        """One group: its full system, data, solution (full space) and the mask of kept rows."""
        if not b.size:
            return
        eq = np.array([r[0] for r in full.rows], dtype=int)
        np.maximum.at(self.size, eq, np.maximum(np.abs(b), abs(full.L) @ np.abs(x)))
        for i in np.nonzero(~kept)[0]:
            if abs(b[i]) > self.lost[eq[i]]:
                self.lost[eq[i]], self.where[eq[i]] = abs(b[i]), label

    def refuse(self) -> None:
        """SymmetryError when an equation's data leave the subspace by more than rounding."""
        def names(i: int) -> str:
            return ", ".join(sorted(f.name for f in self.equations[i].rhs.free_fields())) or "numbers"
        bad = np.array([i for i in np.nonzero(self.lost > SUBSPACE_ROUNDING * self.size)[0]
                        if not drop_wrong_parity(f"data of equation [{i}] ({names(i)})",
                                                 float(self.lost[i]), self.largest)], dtype=int)
        if bad.size:
            i = int(bad[np.argmax(self.lost[bad] / self.size[bad])])
            raise SymmetryError(
                f"[{self.where[i]}] the data of equation [{i}] has components outside the symmetry "
                f"subspace (max {self.lost[i]:.2e}, {self.lost[i] / self.size[i]:.1e} of its largest "
                "term): forcing/BC data break the symmetry")


def _refuse_rank(r: GroupRank, problem: Problem) -> None:
    """RankError with the rank report ``r`` and its reading in words."""
    why, fix, where = _rank_diagnosis(r, problem)
    raise RankError("system refused before factorization:\n" + r.explain(), where=where, why=why, fix=fix)


def _check_groups(plan: Any, reduced: bool | None = None, judge: dict | None = None) -> list[GroupRank]:
    """``plan.check()``. With ``judge`` (the direct solve) a group whose verdict needs the answer is
    entered there and not refused (``conditioning.judge_answer`` decides after the solve)."""
    reps = []
    for g in plan.groups:
        r = plan.rank_report(g, reduced)
        if judge is not None and r._judge is not None:
            judge[r.label] = r._judge
        elif not r.ok:
            _refuse_rank(r, plan.problem)
        reps.append(r)
    return reps


@dataclass
class LBVPSolution:
    """Solution of an LBVP (``plan.solve()``): coefficients by variable and the relative residual
    of every group solve (always reported)."""
    __repr__ = compact_repr   # one line, arrays by shape

    coeffs: dict[str, np.ndarray]           # variable name -> coefficient array
    residuals: list[tuple[str, float]]      # (group label, relative residual)
    plan: Plan
    reduced: bool
    rhs: Any = dc_field(default=None, repr=False)    # data per equation, read by the statement
    cancel: Any = dc_field(default=None, repr=False)  # callable: rhs cancellation ratios
    noise: Any = dc_field(default=None, repr=False)   # callable: rounding response (r052k3)
    _conditioning = ""    # accuracy of a nearly singular system (conditioning.judge_answer)

    def __post_init__(self) -> None:
        self._tails = solution_statement(self.plan, self.coeffs, self.rhs, self.cancel, self.noise,
                                         reduced=self.reduced, newton=False)

    @property
    def max_residual(self) -> float:
        """Largest relative residual over the groups."""
        # np.max keeps a NaN group residual; Python's max hid one after a finite group
        # (max(1e-16, nan) is 1e-16: audit "assurances")
        return float(np.max([r for _, r in self.residuals])) if self.residuals else 0.0

    def grid(self, name: str) -> np.ndarray:
        """Values of a variable on its (non-dealiased) collocation grid."""
        return self.plan.to_grid(name, self.coeffs[name])

    def coordinate(self, name: str) -> np.ndarray:
        """Points of coordinate ``name`` of the grid of ``grid()`` (same as Simulation.coordinate;
        disk, annulus, cylinder, sphere, ball, shell: the plan's own grids)."""
        coords = list(self.plan.domain.coordsys.coords)
        c = next((c for c in coords if c.name == name), None)
        if c is None or self.plan.domain.basis(c) is None:
            raise KeyError(f"no basis along {name!r} in {self.plan.domain!r}")
        space = getattr(self.plan, "space", None)
        if space is not None and hasattr(space, "grids"):
            # curvilinear plans (hunt): the reference transforms have no polar or
            # spherical basis, so this raised NotImplementedError where Simulation.coordinate works;
            # a copy, as there (the sphere's theta is a cached grid of the plan)
            return np.array(space.grids(False)[coords.index(c)], copy=True)
        return T.grid(self.plan.domain.basis(c), dealias=False)

    def explain(self) -> str:
        """Space solved in, number of groups and the worst residual."""
        worst = (max(self.residuals, key=lambda r: (bool(np.isnan(r[1])), r[1]))   # NaN first
                 if self.residuals else ("-", 0.0))
        text = (f"LBVP solution ({'symmetry subspace' if self.reduced else 'full space'}): "
                f"{len(self.residuals)} group(s), max relative residual {worst[1]:.2e} "
                f"[{worst[0]}] (sparse LU, scipy SuperLU)")
        floor = ncc_floor_text(self.plan, worst[1])        # digits claimed honestly
        tails = self._tails.statement()
        inter = interface_text(self.plan.problem)          # the rule that was imposed
        return (text + (f"\n  {floor}" if floor else "") + (f"\n  {tails}" if tails else "")
                + (f"\n  {self._conditioning}" if self._conditioning else "")
                + (f"\n  {inter}" if inter else ""))


def interface_text(problem: Problem) -> str | None:
    """The interface conditions of a compound interval imposed by the problem (equations with
    one-sided traces), in one line: which quantities are continuous at which interface; None
    without an interface. A flux (k*dx(u)) appears as written: with a coefficient that jumps
    there it replaces the continuity of the derivative."""
    rows = []
    for eq in problem.equations:
        sides = [n for n in eq.lhs.walk() if isinstance(n, E.Interpolate) and n.side]
        if sides:
            rows.append(f"[{str(eq.lhs)} = {eq.rhs}]")
    if not rows:
        return None
    return ("interface conditions (compound interval; continuity of the value and derivatives, "
            "or of the flux where a coefficient jumps): " + "; ".join(rows))


def _ncomp(tensorsig) -> int:
    n = 1
    for cs in tensorsig:
        n *= cs.dim
    return n


def operator_fields(problem: Problem) -> frozenset:
    """Given (non-unknown) fields that appear on a left-hand side: coefficients of the operator,
    built into the matrices when the plan is made."""
    V = frozenset(problem.variables)
    return frozenset(f for eq in problem.equations for f in eq.lhs.free_fields()) - V


def data_snapshot(ncc: Mapping | None) -> dict:
    """The constructor data of a plan, arrays copied: data changed in place by the caller after
    discretization is then seen as new data by ``current_plan``."""
    import dataclasses

    def copy(d: Any) -> Any:
        if isinstance(d, np.ndarray):
            return d.copy()
        if isinstance(d, FieldData) and isinstance(d.data, (np.ndarray, list, tuple)):
            return dataclasses.replace(d, data=np.array(d.data))
        return d
    return {f: copy(d) for f, d in (ncc or {}).items()}


def _same_data(old: Any, new: Any) -> bool:
    """True when ``new`` is the data ``old`` already bound: the same object (a callable, a
    number; a method of the same object), or a NumPy array (bare or in a ``FieldData`` of the same
    layout) of the same dtype, shape and values."""
    if old is new or (callable(old) and callable(new) and _same_callable(old, new)):
        return True
    if isinstance(old, FieldData) and isinstance(new, FieldData):
        return (old.field == new.field and old.layout == new.layout
                and _same_data(old.data, np.array(new.data) if isinstance(new.data, (list, tuple))
                               else new.data))
    if isinstance(old, np.ndarray) and isinstance(new, np.ndarray):
        return old.dtype == new.dtype and old.shape == new.shape and bool(np.array_equal(old, new))
    return False


def evaluate_data(plan: Any, ncc: Mapping | None, values: Any) -> dict:
    """``values(field, data)`` of the constructor data; the calls that give a coefficient of the
    operator are recorded (``plan._calls``), and those of a right-hand side too when no ``solve(data)``
    gives it again (a time stepper keeps the values of its plan)."""
    given_again = isinstance(plan.problem, LBVP)
    ops, out = operator_fields(plan.problem), {}
    for f, d in (ncc or {}).items():
        with plan._calls.recording() if f in ops or not given_again else nullcontext():
            out[f] = values(f, d)
    return out


def current_plan(plan: Any, data: Mapping[E.Field, Any] | None = None) -> tuple[Any, dict]:
    """``(plan, data)`` to compute with now, inside a session (``conatus._calls.Session``): ``plan``
    itself when its operator still has the coefficients asked for, else a plan of the same class built
    with the new ones; ``data`` completed by the data bound at discretization.

    The operator is current when the data of its fields are those bound (the same object, or equal
    arrays: ``_same_data``), its parameters too, and every user callable that entered it (data of a
    given field, function of ``m.function``) returns the same bits as then (``plan._calls``).

    Every cache of a plan (group matrices, NCC operators, factorizations) depends on its
    coefficients, so the plan is built again when one changes: feeding the new values to the
    right-hand side only gave ``q*u = q`` the solution of ``2u = 4`` after q: 2 -> 4, with residual
    0. The plan itself is unchanged (a cache may share it). The last plan built is kept (one slot):
    the same new coefficients use its matrices and factorizations again. A function that differs
    at every call (random) gives a new plan each time, with the values of this session."""
    session = _SOURCE.get()
    src, new = plan._ncc_src, dict(data or {})
    ops = operator_fields(plan.problem)
    full = {**src, **new}

    def current(p: Any) -> bool:
        return (all(_same_data(p._ncc_src.get(f), d) for f, d in full.items() if f in ops)
                and (p is plan or dict(p.params) == dict(plan.params)) and p._calls.same(session))
    memo = getattr(plan, "_rebound", None)
    for p in (plan, memo):
        if p is not None and current(p):
            return p, full
    fresh = type(plan)(plan.problem, ncc=full, params=plan.params, **plan._plan_kw)
    plan._rebound = fresh
    return fresh, full


def up_to_date(plan: Any) -> Any:
    """The plan that what is built from ``plan`` now starts from (a time stepper, an eigenvalue
    solve): ``current_plan`` in the session in use, or in one of its own. What was built from
    ``plan`` before keeps its operators."""
    if _SOURCE.get() is not None:
        return current_plan(plan)[0]
    with Session().use():
        return current_plan(plan)[0]


def one_version(solve: Any) -> Any:
    """Decorator of ``solve(data, reduced)`` of a plan: the whole solve is in one session, on the
    current plan (``current_plan``), with every datum given: those of the call, else those bound."""
    @functools.wraps(solve)
    def run(self: Any, data: Mapping[E.Field, Any] | None = None, reduced: bool | None = None) -> Any:
        if not isinstance(self.problem, LBVP):
            return solve(self, data, reduced)                # refused there
        with shared():
            plan, data = current_plan(self, data)
            judge_sources(plan, data)
            return solve(plan, data, reduced)
    return run


class Plan:
    """Discretized problem: layout, groups, matrices on demand, rank checks, LBVP solve."""

    ASSEMBLY = ("direct", "wavenumber_interpolation")

    def __init__(self, problem: Problem, ncc: Mapping[E.Field, Any] | None = None,
                 params: Mapping[str, Any] | None = None, ncc_cutoff: float | None = None,
                 assembly: str = "direct", ncc_tail_tol: float = NCC_TAIL_TOL) -> None:
        if assembly not in self.ASSEMBLY:
            raise OptionError(f"discretize(assembly={assembly!r}): assembly must be one of "
                              f"{self.ASSEMBLY}",
                              fix="assembly='direct' compiles every group")
        from .terrain_plan import has_terrain
        if has_terrain(problem):
            # the flat discretizer would read xi as z (a flat channel): never silently
            raise DiscretizationError("Plan(...) of a problem on a terrain-following mapped "
                                      "domain: use discretize(problem) (TerrainPlan, metric "
                                      "terms included)")
        self.problem = problem
        # constructor data kept to rebuild the plan when solve(data) changes a coefficient
        self._ncc_src = data_snapshot(ncc)
        self._plan_kw = dict(ncc_cutoff=ncc_cutoff, assembly=assembly, ncc_tail_tol=ncc_tail_tol)
        # "direct": every group compiled from the IR. "wavenumber_interpolation": the group
        # matrices are polynomials in the Fourier wavenumbers (degree = differential order along
        # each periodic direction), so each class of groups is compiled at (d+1)^m nodes and
        # interpolated, verified at an independent group.
        self.assembly = assembly
        self._interp: dict = {}
        self.params = dict(params or {})
        self.ncc_cutoff = us.check_cutoff(ncc_cutoff)
        # any NCC whose sampled Chebyshev tail exceeds ncc_tail_tol (or the
        # declared ncc_cutoff if larger) is refused (DiscretizationError when the group is assembled).
        self.ncc_tail_tol = us.check_tail_tol(ncc_tail_tol)
        dom = None
        for v in problem.variables:
            dom = Domain.union(dom, v.domain)
        for eq in problem.equations:
            dom = Domain.union(dom, eq.domain)
        self.domain = dom
        self.layout = Layout(dom)
        zmap = getattr(self.layout.zbasis, "map", None)
        if zmap is not None and (isinstance(problem, IVP) or problem.symmetry is not None):
            # the time steppers' transforms and the parity masks assume an affine interval
            raise DiscretizationError(
                f"mapped basis {self.layout.zbasis!r}: supported for EVP, LBVP and NLBVP only "
                "(IVP and symmetry subspaces on mapped intervals are not implemented)")
        zfam = self.layout.zfam
        if zfam is not None and problem.symmetry is not None and any(
                g.coord == self.layout.zcoord for g in problem.symmetry.generators):
            raise DiscretizationError(
                f"symmetry subspace along {self.layout.zcoord.name} on {self.layout.zbasis!r}: "
                "parity masks are implemented for Fourier and Chebyshev T axes only",
                fix="declare the reflection on a Fourier axis, or drop the subspace")
        self.variables = problem.variables
        self.eigenvalue = problem.eigenvalue if isinstance(problem, EVP) else None
        # every supplied coefficient must appear in the problem: a stray key is almost always a
        # typo or a stale field, and ignoring it would silently change the physics
        used = frozenset(f for eq in problem.equations for side in (eq.lhs, eq.rhs)
                         for f in side.free_fields())
        stray = [f.name for f in (ncc or {}) if f not in used]
        if stray:
            raise DiscretizationError(
                f"ncc given for field(s) not used by the problem: {', '.join(sorted(stray))}")
        # same rule for parameter values: a key that names no Parameter of the
        # problem used to be ignored, and the value declared on the Parameter used instead
        check_param_keys(self.params, problem_parameter_names(problem), where="discretize")
        check_param_values(self.params, where="discretize")
        self._calls = Record()              # the user callables in the operator, with their values
        with self._calls.recording():       # the divergence tau suits the values and data of this plan
            self.problem = problem = at_values(problem, self.params, ncc)
        # later writes checked too (review of the inputs audit: a plain dict took NaN or a typo)
        self.params = PlanParams(self.params, problem_parameter_names(problem), "plan.params", problem)
        self._params_assembled: dict = {}   # the values of the first assembly (param_keys)
        self._ncc_data = evaluate_data(self, ncc, self._as_grid)
        #: fields given by their coefficients, as the iterates of Newton: each coefficient has its own rounding
        self._by_coeffs = {f for f, d in (ncc or {}).items() if isinstance(d, FieldData) and d.layout == "coeff"}
        # compound interval: do the compiled interface conditions hold for these values and data?
        self.params.data = {f: d if callable(d) and not isinstance(d, FieldData) else self._ncc_data[f]
                            for f, d in (ncc or {}).items()}
        with self._calls.recording():       # a jump that appears between two grid points is a change
            judge_interfaces(problem, self.params, self.params.data)
        judge_wall_values(self, problem)
        # the callables themselves: resolution.data_alias_probe samples them off the grid
        self._ncc_callables = {f: d for f, d in (ncc or {}).items()
                               if callable(d) and not isinstance(d, (np.ndarray, FieldData))}
        # coefficient data of a field is an exact polynomial (not a grid sample): no tail to judge
        # when it multiplies an unknown as is (e.g. the Newton iterate of an NLBVP)
        self._ncc_exact = frozenset(f for f, d in (ncc or {}).items()
                                    if isinstance(d, FieldData) and d.layout == "coeff")
        self._ncc_floor: dict = {}       # (expr, comp) -> rounding of its coefficients
        self.ncc_reports: dict = {}
        self._cache: dict = {}
        self.taus = frozenset(
            f for eq in problem.equations for n in eq.lhs.walk() if isinstance(n, E.Lift)
            for f in n.free_fields() & frozenset(problem.variables))
        zc = self.layout.zcoord
        self.eq_kind = []
        for eq in problem.equations:
            if self.layout.zdep_of(eq.domain):
                self.eq_kind.append("bulk")
            elif zc is not None and any(isinstance(n, E.Interpolate) and n.coord == zc
                                        for n in eq.lhs.walk()):
                self.eq_kind.append("boundary")
            elif self.layout.zbasis is None and any(self.layout.fdep_of(eq.domain)):
                self.eq_kind.append("bulk")
            else:
                self.eq_kind.append("constraint")
        self._projected, self._extra_rows = self._read_projections()         # per equation
        self._galerkin = self._read_galerkin()
        judge_growth(self, problem)

    def _read_projections(self) -> tuple[list, list]:
        """The equations to project whole (projection.py), and the extra rows each equation is written with:
        those of the projected ones, or of two or more coefficients on one term. Chebyshev axes, whole or in
        pieces; Hermite and Laguerre axes (projected ones only); Jacobi and infinite axes keep their rows."""
        L, eqs = self.layout, self.problem.equations
        if L.zbasis is None or getattr(L.zbasis, "map", None) is not None or (
                L.zfam is not None and not hasattr(L.zfam, "extended")):
            self._warn_products_cut()
            return [None] * len(eqs), [0] * len(eqs)
        if isinstance(L.zbasis, (Hermite, Laguerre)):
            levels, factors, top = unbounded_equations(eqs, frozenset(self.variables), L.zcoord, self._varies,
                                                       isinstance(L.zbasis, Laguerre))
            return levels, [0 if level is None else factors * self._degree() + top for level in levels]
        known = (L.zcoord,), frozenset(self.variables), self._varies
        levels, factors = projected_equations(eqs, known[1], known[0], self._varies)
        counts = [term_factors(eq.lhs, *known) for eq in eqs]
        return levels, [self._degree() * (factors if level is not None else n if n > 1 else 0)
                        for level, n in zip(levels, counts, strict=True)]

    def _warn_products_cut(self) -> None:
        """Legendre, ultraspherical and Jacobi axes: warn of an equation that multiplies two or more coefficients on
        one term, when one of its data varies strongly. The size compared is (largest / median value)^2, the
        ratio of the extreme values of an exponential; a coefficient that is zero somewhere is not strong."""
        from .jacobi_family import JacobiFamily
        fam = self.layout.zfam
        if self.layout.zbasis is None or not isinstance(fam, JacobiFamily):
            return
        known = (self.layout.zcoord,), frozenset(self.variables), self._varies
        for i, eq in enumerate(self.problem.equations):
            if term_factors(eq.lhs, *known) < 2:
                continue
            for f in sorted(eq.lhs.free_fields() & self._ncc_data.keys(), key=str):
                size = np.abs(np.asarray(self._ncc_data[f]))
                middle = float(np.median(size))
                if self._varies(f) and float(size.max()) > np.sqrt(PRODUCT_RATIO) * middle:
                    warn_user(f"equation {i} multiplies two or more coefficients that vary along {self.layout.zcoord.name}"
                               f" on one term, and {f} varies by a factor above {PRODUCT_RATIO:.0f}. On a Legendre, "
                               "ultraspherical or Jacobi axis each product is cut at N before the next one: this "
                               "can give modes that grow and are not in the problem, more so at a larger N. Give "
                               "the product as one coefficient, computed before (g for dz(rho)/rho), or use a "
                               "Chebyshev axis", CorrectnessWarning)
                    break

    def _read_galerkin(self) -> GalerkinTaus | None:
        """The taus of a half line made of the conditions (galerkin_tau.py), or None."""
        wanted = [i for i, level in enumerate(self._projected) if level is not None]
        if not wanted or not isinstance(self.layout.zbasis, Laguerre):
            return None
        found = read_galerkin_taus(self, wanted)
        if found.why is not None:
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user(f"half line {self.layout.zcoord.name}: {found.why}, so the taus are the last functions of the "
                       "basis and not those of the conditions, and the discrete problem can have growing modes "
                       "that the equations do not have. Compare eigenvalues() at two resolutions: a growth rate that "
                       "changes with N is not one of the problem.", CorrectnessWarning)
        elif found.cut is not None:
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user(f"half line {self.layout.zcoord.name}: {found.cut}. The discrete problem can have growing modes that "
                       "the equations do not have. Write the two equations as one.", CorrectnessWarning)
        return found

    def _varies(self, a: E.Expr) -> bool:
        """Whether the known factor ``a`` varies along the bounded axis."""
        return varies_along(a, self.layout.zdep_of, self._constant_along_z)

    def _degree(self) -> int:
        """Highest degree of a coefficient along the bounded axis (of any piece)."""
        L = self.layout
        return max(getattr(getattr(L.zfam, "basis", None), "sizes", (L.nz,))) - 1

    def _trace_rows(self, x: E.Expr) -> int:
        """Extra rows that hold ``x``, read at a wall or integrated, whole (Chebyshev axes, mapped ones
        included; the families without ``extended`` cut it at N)."""
        fam = self.layout.zfam
        if fam is not None and not hasattr(fam, "extended"):
            return 0
        return trace_factors(x, frozenset(self.variables), self._varies) * self._degree()

    def _constant_along_z(self, f: E.Field) -> bool:
        """Whether the data of ``f`` are equal, exactly, along each piece of the bounded axis."""
        if f not in self._ncc_data:
            return False
        g = np.moveaxis(np.asarray(self._ncc_data[f]),
                        f.rank + self.domain.coordsys.coords.index(self.layout.zcoord), 0)
        fam = self.layout.zfam
        ends = np.cumsum(getattr(getattr(fam, "basis", None), "sizes", [g.shape[0]]))
        return all(bool(np.all(p == p[:1])) for p in np.split(g, ends[:-1]))

    # ------------------------------------------------------------------ data helpers
    def _grid_shape(self, dom: Domain | None, tensorsig: tuple) -> tuple:
        comps = tuple(cs.dim for cs in tensorsig)
        return comps + tuple(dom.basis(c).size if (dom is not None and dom.has(c)) else 1
                             for c in self.domain.coordsys.coords)

    def _as_grid(self, f: E.Field, d: Any) -> np.ndarray:
        """Data -> grid values on the (non-dealiased) N-point grid of the field's domain."""
        coords = self.domain.coordsys.coords
        shape = self._grid_shape(f.domain, f.tensorsig)
        if callable(d) and not isinstance(d, (np.ndarray, FieldData)):
            grids = []
            for i, c in enumerate(coords):
                b = f.domain.basis(c) if f.domain is not None else None
                g = T.grid(b, dealias=False) if b is not None else np.zeros(1)
                sh = [1] * len(coords)
                sh[i] = g.size
                grids.append(g.reshape(sh))
            return on_grid(call(d, *grids), f.rank, shape, f, d).copy()
        if isinstance(d, FieldData):
            out = on_grid(np.asarray(d.data), f.rank, shape, f).copy()
            if d.layout == "grid":
                return out
            for i, c in enumerate(coords):
                b = f.domain.basis(c)
                if b is not None:
                    out = T.backward(out, b, axis=f.rank + i, dealias=False)
            return out
        raise TypeError(f"data for {f.name}: pass a FieldData (explicit layout) or a callable of "
                        "the coordinate grids; bare arrays are ambiguous")

    def _eval_grid(self, e: E.Expr, dom: Domain | None, data: Mapping[E.Field, np.ndarray],
                   perturb: Any = None) -> np.ndarray:
        shape = self._grid_shape(dom, e.tensorsig)
        if not e.free_fields() and e.domain is None:
            v = ReferenceEvaluator(self.domain).evaluate(e, {}, self.params)
        else:
            # the grid of every node, not only of the result: integ(b) or b(z=0.3) has a smaller
            # domain than b (an LBVP for a scalar w = integ(b) raised a bare
            # AttributeError); a reduced axis comes back with length 1 and broadcasts to the
            # equation's shape
            full = Domain.union(dom, e.domain)
            for x in e.walk():
                full = Domain.union(full, x.domain)
            ev = ReferenceEvaluator(full or self.domain, perturb)
            v = ev.evaluate(e, data, self.params)
        self._refuse_unbounded_constant(np.asarray(v), dom, len(e.tensorsig))
        return np.broadcast_to(v, shape).copy()

    def _refuse_unbounded_constant(self, v: np.ndarray, dom: Domain | None, rank: int) -> None:
        """Data constant along a Hermite or Laguerre axis of ``dom`` (a number, a parameter, a
        function of the other coordinates) is not representable there: the functions decay at
        infinity. Its projection was a different, decaying function, solved without a warning
        (b08: the line's bounded solution u = 1 of u'' - u = -1 came out as 0.53).
        Refused, as a constant tau or gauge on such an axis already was."""
        if dom is None or not v.size or not np.any(v):
            return
        from .families import _no_constant
        for i, c in enumerate(self.domain.coordsys.coords):
            b = dom.basis(c)
            if (isinstance(b, (Hermite, Laguerre)) and b.size > 1
                    and (v.ndim <= rank + i or v.shape[rank + i] == 1)):
                raise _no_constant(b)

    def _to_coeffs(self, g: np.ndarray, dom: Domain | None, rank: int) -> np.ndarray:
        for i, c in enumerate(self.domain.coordsys.coords):
            b = dom.basis(c) if dom is not None else None
            if b is not None:
                g = T.forward(g, b, axis=rank + i, dealias=False)
        return g

    def to_grid(self, name: str, coeffs: np.ndarray) -> np.ndarray:
        """Grid values (non-dealiased grid) of variable ``name`` from its coefficient array."""
        v = next(v for v in self.variables if v.name == name)
        g = coeffs
        for i, c in enumerate(self.domain.coordsys.coords):
            b = v.domain.basis(c)
            if b is not None:
                g = T.backward(g, b, axis=v.rank + i, dealias=False)
        return g

    def _ncc_series(self, f: E.Expr, comp: tuple, data: Mapping[E.Field, np.ndarray],
                    perturb: Any = None) -> np.ndarray:
        """Coefficients along the bounded axis (first axis; the other directions flattened) of the
        component ``comp`` of the coefficient ``f`` evaluated with ``data``."""
        g = self._eval_grid(f, f.domain, data, perturb)
        c = self._ncc_transform(g[comp] if comp else g, f.domain)
        return c if perturb is None else perturb.stopped(c, pieces=getattr(self.layout.zfam, "sizes", None))

    def _ncc_transform(self, g: np.ndarray, dom: Domain) -> np.ndarray:
        zc = self.layout.zcoord
        axis = self.domain.coordsys.coords.index(zc)
        if self.layout.zfam is not None:          # polynomial (Hermite/Laguerre) or per-piece data
            c = self.layout.zfam.ncc_forward(g, axis)
        else:
            c = T.forward(g, dom.basis(zc), axis=axis, dealias=False)
        return np.moveaxis(c, axis, 0).reshape(c.shape[axis], -1)

    def _ncc_rounding(self, f: E.Expr, comp: tuple, varies: bool) -> CoefficientRounding:
        """The rounding of the coefficients of ``f``, measured when a check asks for it."""
        def vary(noises, x=f):
            g = self._eval_grid(x, f.domain, {y: self._noisy_data(y, noises.get(y)) for y in x.free_fields()})
            return self._ncc_transform(g[comp] if comp else g, f.domain)[:, 0]

        return CoefficientRounding(lambda p: self._ncc_series(f, comp, self._rounded_data(f, p), p)[:, 0], vary,
                                   f.free_fields(), varies,
                                   terms=[functools.partial(vary, x=t) for t in added_terms(f)])

    def _rounded_data(self, f: E.Expr, perturb: Any) -> Mapping[E.Field, np.ndarray]:
        """The data of the fields of ``f``; with ``perturb``, those given by their coefficients along the bounded
        axis (the solution of a linear system) are changed by eps x the largest one x random numbers in every
        coefficient. Rounding of that size on the grid values alone leaves sqrt(N) times less in each."""
        zc = self.layout.zcoord
        if perturb is None or not self._by_coeffs & f.free_fields():
            return self._ncc_data
        data = dict(self._ncc_data)
        for x in sorted(self._by_coeffs & f.free_fields(), key=lambda x: x.name):
            if x.domain is None or not x.domain.has(zc):
                continue
            b, axis = x.domain.basis(zc), x.rank + self.domain.coordsys.coords.index(zc)
            c = T.forward(np.asarray(data[x]), b, axis=axis, dealias=False)
            size = np.max(np.abs(c), axis=axis, keepdims=True)
            noise = np.finfo(float).eps * size * perturb.rng.uniform(-1.0, 1.0, c.shape)
            data[x] = data[x] + T.backward(noise, b, axis=axis, dealias=False)
        return data

    def _ncc_at_rounding(self, key: tuple, report: Any) -> bool:
        """True when the tail of the coefficient reported under ``key`` is the rounding of its evaluation:
        it says nothing about the accuracy of the coefficient. Measured here, for ``explain()`` only."""
        if any(getattr(r, "hidden", False) for r in getattr(report, "reps", (report,))):
            return False
        for (f, comp), rounding in self._ncc_floor.items():
            if (str(f), comp) == key and (f, comp) in self._cache:
                a = np.abs(self._cache[(f, comp)])
                starts = getattr(self.layout.zfam, "offsets", (0,))        # the pieces of a compound interval
                return rounding.trusted(float(a.max())) and all(
                    np.max(a[s:e][-3:]) <= np.max(rounding.level[s:e][rounding_window(e - s)])
                    for s, e in zip(starts, (*starts[1:], a.size), strict=True))
        return False

    def _noisy_data(self, x: E.Field, noise: Any) -> np.ndarray:
        """The data of the field ``x`` changed by ``noise`` (rounding.data_noise; None: as given)."""
        g = np.asarray(self._ncc_data[x])
        zc = self.layout.zcoord
        if noise is None or x.domain is None or not x.domain.has(zc):
            return g
        axis = x.rank + self.domain.coordsys.coords.index(zc)
        c = (self.layout.zfam.ncc_forward(g, axis) if self.layout.zfam is not None else
             T.forward(g, x.domain.basis(zc), axis=axis, dealias=False))
        # the constant and the linear part along the bounded axis (on every piece of a compound interval)
        first = np.asarray(getattr(self.layout.zfam, "offsets", (0,)))
        before = (slice(None),) * (axis - x.rank)
        after = (slice(None),) * (g.ndim - axis - 1)
        y = T.grid(x.domain.basis(zc), dealias=False)
        y = (2.0 * y - y.max() - y.min()) / max(float(np.ptp(y)), np.finfo(float).tiny)
        shapes = np.polynomial.chebyshev.chebvander(y, 3).T.reshape(4, *(1,) * (axis - x.rank), -1, *(1,) * len(after))
        return noise(g, c, (*before, first, *after), (*before, first + 1, *after), shapes)

    @recorded
    def _ncc_coeffs(self, f: E.Expr, comp: tuple) -> np.ndarray:
        key = (f, comp)
        if key in self._cache:
            return self._cache[key]
        missing = [x for x in f.free_fields() if x not in self._ncc_data]
        if missing:
            raise DiscretizationError(
                f"non-constant coefficient '{f}': no data for {', '.join(m.name for m in missing)} "
                "(pass ncc={field: FieldData(...)})")
        dom = f.domain
        g = self._eval_grid(f, dom, self._ncc_data)
        g = g[comp] if comp else g
        if not np.all(np.isfinite(g)):
            # e.g. 1/cosh(y)**2 overflowing on a mapped grid (y up to ~1e4): NaN would reach the
            # matrices and only surface (if at all) as a failed factorization downstream
            raise DiscretizationError(
                f"non-constant coefficient '{f}' has non-finite values on the grid "
                f"({int(np.sum(~np.isfinite(g)))} points): rewrite its data (e.g. 1 - tanh(y)**2 "
                "instead of 1/cosh(y)**2)")
        zc = self.layout.zcoord
        if zc is not None and dom is not None and dom.has(zc):
            self._ncc_floor[key] = self._ncc_rounding(f, comp, bool(np.max(np.abs(g - np.ravel(g)[0]))
                                                                > OFFSET_ROUNDING * np.finfo(float).eps * np.max(np.abs(g))))
            if self.layout.zfam is not None:
                along = np.moveaxis(g, self.domain.coordsys.coords.index(zc), 0)
                self._ncc_floor[key].samples = along.reshape(len(along), -1)[:, 0]
            c = self._ncc_transform(g, dom)
            # one column: the compiler has refused a coefficient that depends on a Fourier direction
            out = c[:, 0]
        else:
            out = np.asarray(g).reshape(-1)[:1]
        self._cache[key] = out
        return out

    # ------------------------------------------------------------------ layout per group
    def var_layouts(self, group) -> list[ObjLayout]:
        """Where each variable sits in the group vector (columns)."""
        out, off = [], 0
        for v in self.variables:
            fdep = self.layout.fdep_of(v.domain)
            z = self.layout.zdep_of(v.domain)
            ol = ObjLayout(v.name, _ncomp(v.tensorsig), fdep, z, off, self.layout.nf(fdep, group),
                           self.layout.nz if z else 1)
            out.append(ol)
            off += ol.size
        return out

    def eq_layouts(self, group) -> list[ObjLayout]:
        """Where each equation sits in the group vector (rows)."""
        out, off = [], 0
        for i, eq in enumerate(self.problem.equations):
            fdep = self.layout.fdep_of(eq.domain)
            z = self.layout.zdep_of(eq.domain)
            ol = ObjLayout(f"eq{i}", eq.n_components, fdep, z, off, self.layout.nf(fdep, group),
                           self.layout.nz if z else 1)
            out.append(ol)
            off += ol.size
        return out

    @property
    def groups(self) -> tuple:
        """The mode groups (one Fourier wavenumber per periodic direction)."""
        return self.layout.groups

    # ------------------------------------------------------------------ assembly
    def _assemble(self, group) -> GroupMatrices:
        check_assembled_params(self)          # cached groups hold the first values
        key = ("full", group)
        if key in self._cache:
            return self._cache[key]
        if self.assembly == "wavenumber_interpolation":
            gm = self._assemble_interpolated(group)
            if gm is not None:
                self._cache[key] = gm
                return gm
        return self._assemble_direct(group, key)

    # -- wavenumber interpolation -------------------------------------------------------
    def _fourier_degrees(self) -> tuple[int, ...]:
        """Polynomial degree of the group matrices in each periodic wavenumber: the largest
        differential order of the equations (LHS, unknown-dependent terms) along that direction."""
        fs = self.problem.variables
        return tuple(max(eq.lhs.order_in(d.coord, fs) for eq in self.problem.equations)
                     for d in self.layout.fdirs)

    def _interp_class(self, cls: tuple[bool, ...]):
        """Nodes and node matrices of one class of groups (which directions have k = 0)."""
        if cls in self._interp:
            return self._interp[cls]
        degs = self._fourier_degrees()
        nodes = []
        for d, zero, deg in zip(self.layout.fdirs, cls, degs, strict=True):
            if zero:
                nodes.append(None)
                continue
            ks = sorted({it.k for it in d.items if it.k != 0.0 and (it.k > 0 or d.complex)})
            if len(ks) < deg + 2:     # need the nodes plus one independent check point
                self._interp[cls] = None
                return None
            # Chebyshev (second-kind) nodes on [k_min, k_max]: the node matrices are compiled at
            # synthetic wavenumbers, so the nodes need not be groups; equispaced nodes (first
            # version) lost ~1e5 x eps at degree 6 over k in [0.5, 32]
            a, b = ks[0], ks[-1]
            t = np.cos(np.pi * np.arange(deg + 1) / deg) if deg else np.array([1.0])
            nodes.append(sorted(float(v) for v in 0.5 * (a + b) + 0.5 * (b - a) * t))
        self._interp[cls] = dict(nodes=nodes, mats={}, checked=False)
        return self._interp[cls]

    def _synthetic(self, group, ks) -> tuple:
        """Group with the same index structure as ``group`` and wavenumbers ``ks``."""
        return tuple(it if k is None else GroupItem(it.kind, it.index, float(k), it.indices)
                     for it, k in zip(group, ks, strict=True))

    def _assemble_interpolated(self, group) -> GroupMatrices | None:
        cls = tuple(it.zero for it in group)
        if all(cls):
            return None
        info = self._interp_class(cls)
        if info is None:
            return None
        from itertools import product as _prod
        axes = [range(len(n)) if n is not None else [None] for n in info["nodes"]]
        combos = list(_prod(*axes))
        for c in combos:          # node matrices, compiled once per class
            if c not in info["mats"]:
                ks = [None if i is None else info["nodes"][a][i] for a, i in enumerate(c)]
                g = self._synthetic(group, ks)
                info["mats"][c] = self._assemble_direct(g, ("node", cls, c))
        ref = info["mats"][combos[0]]
        # Lagrange weights of the target wavenumbers, per periodic direction
        w = {}
        for a, (n, it) in enumerate(zip(info["nodes"], group, strict=True)):
            if n is None:
                continue
            for i, ki in enumerate(n):
                others = [kj for j, kj in enumerate(n) if j != i]
                w[(a, i)] = float(np.prod([(it.k - kj) / (ki - kj) for kj in others]))
        L = M = None
        for c in combos:
            wc = float(np.prod([w[(a, i)] for a, i in enumerate(c) if i is not None]))
            if wc == 0.0:
                continue
            gm = info["mats"][c]
            L = gm.L * wc if L is None else L + gm.L * wc
            M = gm.M * wc if M is None else M + gm.M * wc
        L, M = L.tocsr(), M.tocsr()
        L.eliminate_zeros()
        M.eliminate_zeros()
        gm = GroupMatrices(group, self.layout.group_label(group) + " [interpolated]", L, M,
                           ref.rows, ref.cols, ref.row_index, ref.col_index, ref.lam)
        if not info["checked"]:     # once per class: exact reconstruction at a real group
            is_node = all(n is None or it.k in n for n, it in zip(info["nodes"], group, strict=True))
            if not is_node:
                direct = self._assemble_direct(group, ("check", group))
                for A, B, name in ((gm.L, direct.L, "L"), (gm.M, direct.M, "M")):
                    scale = max(abs(B).max(), 1e-300)
                    err = abs(A - B).max() / scale if (A - B).nnz else 0.0
                    if err > 1e-11:
                        raise DiscretizationError(
                            f"wavenumber interpolation of {name} failed at {direct.label}: "
                            f"relative error {err:.1e} > 1e-11 (matrices not polynomial of the "
                            "declared degree?): use assembly='direct'")
                info["checked"] = True
                info["check_group"] = direct.label
        return gm

    def _compilers(self, group) -> Any:
        """``compiler(extra, cut)``: the compiler of a group with ``extra`` more rows (projection.py); ``cut``: each
        product cut when it is complete."""
        made: dict[tuple, Compiler] = {}

        def compiler(extra: int, cut: bool = False) -> Compiler:
            if (extra, cut) not in made:
                made[extra, cut] = Compiler(
                    self.layout, group, self.variables, self._ncc_coeffs, self.ncc_reports,
                    self.params, self.eigenvalue, self.ncc_cutoff, self.ncc_tail_tol,
                    ncc_exact=self._ncc_exact, ncc_floor=self._ncc_floor, extra=extra, whole=whole, cut=cut)
            return made[extra, cut]

        def whole(comp: Compiler, x: E.Expr) -> Compiler:
            n = self._trace_rows(x)
            return compiler(max(n, comp.extra)) if n > comp.extra or comp.cut else comp
        return compiler

    def _compiler(self, group) -> Compiler:
        """The compiler of a group."""
        return self._compilers(group)(0)

    def _assemble_direct(self, group, key) -> GroupMatrices:
        vls, els = self.var_layouts(group), self.eq_layouts(group)
        nrow = sum(e.size for e in els)
        ncol = sum(v.size for v in vls)
        vpos = {v: (vl, _comps(v.tensorsig)) for v, vl in zip(self.variables, vls, strict=True)}
        comp_index = {v: {c: k for k, c in enumerate(cl)} for v, (vl, cl) in vpos.items()}
        pieces: dict[str, list] = {"L": [], "M": []}   # (row0, col0, block); dtype chosen after
        compiler = self._compilers(group)
        galerkin = self._galerkin if self._galerkin is not None and self._galerkin.why is None else None
        functions = condition_functions(self, group) if galerkin is not None else {}
        lams: dict = {}
        rows: list = []
        for i, (eq, el) in enumerate(zip(self.problem.equations, els, strict=True)):
            taus = self._projected[i]             # level of the taus of a projected equation
            extra = self._extra_rows[i]
            comp = compiler(extra, taus is None and extra > 0)      # cut: projection.WholeProducts
            if taus is not None and isinstance(self.layout.zbasis, Laguerre):
                taus = comp.tau_level = 0 if galerkin is not None else taus
            fL = comp.compile(eq.lhs, "L")
            fM = comp.compile(eq.lhs, "M") if isinstance(self.problem, (IVP, EVP)) else {}
            if (isinstance(self.problem, IVP)
                    and any(isinstance(n, E.TimeDerivative) for n in eq.lhs.walk())
                    and not any(e.blocks for e in fM.values())):
                raise DiscretizationError(
                    f"equation [{i}] contains a time derivative but its mass operator M is "
                    "empty: refusing (would silently drop dt)")
            for ci, c in enumerate(_comps(eq.lhs.tensorsig)):
                ents = [f[c] for f in (fL, fM) if c in f]
                lam = None
                if el.zdep:
                    lam = max([e.lam for e in ents if e.lam is not None], default=0)
                lams[(i, c)] = lam
                r0 = el.offset + ci * el.block
                rows += [(i, c, self.eq_kind[i])] * el.block
                for f, target in ((fL, "L"), (fM, "M")):
                    if c not in f:
                        continue
                    e = comp.broadcast(f[c], el.fdep, el.zdep)
                    if el.zdep:
                        e = comp.convert(e, lam)
                    if extra and el.zdep:      # the rows above N: eliminated with further taus, or cut (level lam)
                        P = projection(self.layout, extra, lam if taus is None else taus, lam)
                        P = sp.kron(sp.identity(el.nf), P, format="csr")
                        e = e.copy_with({k: (P @ b).tocsr() for k, b in e.blocks.items()})
                    if galerkin is not None and target == "L" and (i in galerkin.own or i in galerkin.emptied):
                        kept = {k: b for k, b in e.blocks.items() if k not in galerkin.pairs}
                        if i in galerkin.own:
                            kept |= tau_blocks(self, functions, (galerkin.own[i], c), lam)
                        e = e.copy_with(kept)
                    for (v, vc), blk in e.blocks.items():
                        vl, _ = vpos[v]
                        c0 = vl.offset + comp_index[v][vc] * vl.block
                        if blk.shape != (el.block, vl.block):
                            raise DiscretizationError(
                                f"internal shape mismatch in equation [{i}] for {v.name}: "
                                f"{blk.shape} vs {(el.block, vl.block)}")
                        if blk.nnz:
                            pieces[target].append((r0, c0, blk.tocoo()))
        # complex as soon as the layout or any coefficient is complex: never drop an imaginary part
        cplx = self.layout.complex or any(np.iscomplexobj(b.data)
                                          for ps in pieces.values() for _, _, b in ps)
        dtype = complex if cplx else float

        def build(ps):
            if not ps:
                return sp.csr_matrix((nrow, ncol), dtype=dtype)
            r = np.concatenate([b.row + r0 for r0, _, b in ps])
            c = np.concatenate([b.col + c0 for _, c0, b in ps])
            d = np.concatenate([b.data.astype(dtype) for _, _, b in ps])
            A = sp.coo_matrix((d, (r, c)), shape=(nrow, ncol)).tocsr()
            A.sum_duplicates()
            return A
        Lb, Mb = build(pieces["L"]), build(pieces["M"])
        cols = []
        for v, vl in zip(self.variables, vls, strict=True):
            kind = "tau" if v in self.taus else ("field" if (vl.zdep or any(vl.fdep)) else "constant")
            for c in _comps(v.tensorsig):
                cols += [(v.name, c, kind)] * vl.block
        gm = GroupMatrices(group, self.layout.group_label(group), Lb, Mb, rows,
                           cols, np.arange(nrow), np.arange(ncol), lams)
        if key[0] == "full":
            self._cache[key] = gm
        return gm

    # ------------------------------------------------------------------ symmetry subspace
    def _keep_masks(self, group) -> tuple[np.ndarray, np.ndarray]:
        pb = self.problem
        sym = pb.symmetry
        vls, els = self.var_layouts(group), self.eq_layouts(group)
        col_keep = np.ones(sum(v.size for v in vls), bool)
        row_keep = np.ones(sum(e.size for e in els), bool)
        dropped_eqs = {j for (_, j, _) in pb.redundant_bcs}
        for R in sym.generators:
            kind, info = self._reflection_kind(R)
            for v, vl in zip(self.variables, vls, strict=True):
                p = sym.parity(v, R)
                for ci, c in enumerate(_comps(v.tensorsig)):
                    pc = component_parity(p, v.tensorsig, c, R)
                    sl = slice(vl.offset + ci * vl.block, vl.offset + (ci + 1) * vl.block)
                    col_keep[sl] &= self._parity_ok(pc, vl, group, kind, info)
            for i, (eq, el) in enumerate(zip(pb.equations, els, strict=True)):
                p = pb.equation_parities[i][R]
                # a trace at a non-fixed point along R (e.g. u(x=-1)) is not an R-symmetric
                # object: its image is the mirror BC. Keep one of each mirror pair.
                paired = any(isinstance(n, E.Interpolate) and n.coord == R.coord
                             and not R.is_fixed(n.position, n.args[0].domain.basis(n.coord))
                             for n in eq.lhs.walk())
                for ci, c in enumerate(_comps(eq.lhs.tensorsig)):
                    sl = slice(el.offset + ci * el.block, el.offset + (ci + 1) * el.block)
                    if i in dropped_eqs or (p is None and not paired):
                        row_keep[sl] = False
                        continue
                    if paired:
                        continue
                    pc = component_parity(p, eq.lhs.tensorsig, c, R)
                    row_keep[sl] &= self._parity_ok(pc, el, group, kind, info)
        return row_keep, col_keep

    def _reflection_kind(self, R) -> tuple[str, Any]:
        L = self.layout
        if L.zcoord == R.coord:
            R.centre(L.zbasis)
            return "z", None
        for i, d in enumerate(L.fdirs):
            if d.coord == R.coord:
                if not isinstance(d.basis, RealFourier):
                    raise NotImplementedError(
                        "reflection along a ComplexFourier direction: coefficients k and -k are "
                        "linked, use RealFourier (cos/sin) for symmetry subspaces")
                a, Lx = d.basis.bounds[0], d.basis.length
                x0 = R.centre(d.basis)
                s = (x0 - a) % Lx
                if min(abs(s), abs(s - Lx / 2), abs(s - Lx)) > 1e-12 * Lx:
                    raise NotImplementedError(
                        f"{R!r}: reflection centre must be x = a or a + L/2 on the periodic "
                        "interval (other centres need a phase shift, not implemented)")
                return "fourier", i
        return "none", None

    def _parity_ok(self, p, ol: ObjLayout, group, kind: str, info) -> np.ndarray:
        n = ol.block
        if kind == "z":
            if not ol.zdep:
                return np.full(n, p == 1)
            z = np.arange(ol.nz)
            par = np.where(z % 2 == 0, 1, -1)
            return np.tile(par == p, ol.nf)
        if kind == "fourier":
            i = info
            if not ol.fdep[i]:
                return np.full(n, p == 1)
            fidx = self.layout.fourier_indices(ol.fdep, group)
            ok = np.array([(1 if fi[i] % 2 == 0 else -1) == p for fi in fidx], bool)
            return np.repeat(ok, ol.nz)
        return np.full(n, p == 1)   # constant along the mirror direction

    def matrices(self, group=None, reduced: bool | None = None) -> GroupMatrices:
        """Public M, L, boundary rows, tau columns of one group (default: the first)."""
        group = self.groups[0] if group is None else group
        full = self._assemble(group)
        if reduced is None:
            reduced = self.problem.symmetry is not None
        if not reduced:
            return full
        if self.problem.symmetry is None:
            raise SymmetryError("no symmetry subspace declared on the problem")
        rk, ck = self._keep_masks(group)
        ri, ci = np.nonzero(rk)[0], np.nonzero(ck)[0]
        return GroupMatrices(group, full.label + " [symmetry subspace]",
                             full.L[ri][:, ci].tocsr(), full.M[ri][:, ci].tocsr(),
                             [full.rows[i] for i in ri], [full.cols[j] for j in ci], ri, ci,
                             full.lam, reduced=True)

    def embed(self, x_red: np.ndarray, group=None) -> np.ndarray:
        """E: symmetry-subspace group vector -> full group vector (zeros elsewhere)."""
        group = self.groups[0] if group is None else group
        gm = self.matrices(group, reduced=True)
        out = np.zeros(self._assemble(group).L.shape[1], dtype=np.result_type(x_red, float))
        out[gm.col_index] = x_red
        return out

    def project(self, x_full: np.ndarray, group=None) -> np.ndarray:
        """P: full group vector -> subspace coefficients. P E = I; E P = I on the subspace."""
        group = self.groups[0] if group is None else group
        return np.asarray(x_full)[self.matrices(group, reduced=True).col_index]

    # ------------------------------------------------------------------ rank
    def rank_report(self, group=None, reduced: bool | None = None,
                    operator: str = "L") -> GroupRank:
        """Rank report of one group (default: the first) for ``operator`` "L" or "M"."""
        gm = self.matrices(group, reduced)
        A = gm.L if operator == "L" else gm.M
        unk: dict = {}
        for _, _, k in gm.cols:
            unk[k] = unk.get(k, 0) + 1
        eqs: dict = {}
        for _, _, k in gm.rows:
            eqs[k] = eqs.get(k, 0) + 1
        srank = int(structural_rank(sp.csr_matrix(abs(A) > 0, dtype=float))) if A.shape[0] else 0
        numerical, hint = "not checked (not square)", ""
        solvable, weak = False, frozenset()
        if A.shape[0] == 0 and A.shape[1] == 0:
            numerical = "empty block (nothing in this group)"
        elif A.shape[0] == A.shape[1] and srank == A.shape[0]:
            if A.shape[0] <= NUMERICAL_RANK_MAX:
                # The rank of D1 A D2 is the rank of A for any diagonal D1, D2, but the singular
                # values are not: a verdict read on one scaling follows the scale of an equation
                # or the unit of an unknown. The verdict is the best over ``rank_scalings`` (lot
                # u53, review u53_adv B1); the next is tried only when the previous one sees a
                # deficiency, so a full-rank system in unit 1 costs one SVD.
                best = None
                for Ad, cs in rank_scalings(A.toarray(), equation_of_rows(gm, A.shape[0]),
                                            unknown_of_cols(gm, A.shape[1])):
                    s = np.linalg.svd(Ad, compute_uv=False)
                    tol = s[0] * max(A.shape) * 1e-13 if s.size else 0
                    k = int(np.sum(s <= tol))
                    if best is None or k < best[0] or (k == best[0] and s[-1] * best[2][0] > best[2][-1] * s[0]):
                        best = (k, Ad, s, cs)
                    if k == 0:
                        break
                k, Ad, s, cs = best
                if k:
                    numerical = f"deficient ({k})"
                    solvable = scaled_condition(A.toarray()) <= SCALED_CONDITION_MAX
                    _, _, vh = np.linalg.svd(Ad)
                    null = cs * vh[-1]            # null vector of A (columns scaled back)
                    names = sorted({gm.cols[j][0] for j in np.nonzero(abs(null) > 1e-6 * abs(null).max())[0]})
                    hint = (f"dimension {k}, involves {', '.join(names)}: missing gauge condition "
                            "(pure Neumann, pressure level) or a parameter sitting on an eigenvalue")
                else:
                    numerical = f"full (sigma_min/sigma_max = {s[-1] / s[0]:.1e})"
                    weak = frozenset(gm.cols[j][0] for j in weakly_determined(
                        cs, unknown_of_cols(gm, A.shape[1])))
            else:
                numerical = f"skipped (size {A.shape[0]} > {NUMERICAL_RANK_MAX}; structural only)"
        rep = GroupRank(gm.label, unk, eqs, srank, numerical, hint)
        rep._judge = rep if solvable else weak or None
        return rep

    def check(self, reduced: bool | None = None) -> list[GroupRank]:
        """Rank report of every group; raises RankError on the first failure."""
        return _check_groups(self, reduced)

    # ------------------------------------------------------------------ LBVP solve
    def _rhs_coeffs(self, data: Mapping[E.Field, np.ndarray]) -> list[np.ndarray]:
        out = []
        for eq in self.problem.equations:
            dom = eq.domain
            g = self._eval_grid(eq.rhs, dom, data)
            out.append(self._to_coeffs(g, dom, eq.rhs.rank))
        return out

    def _group_rhs(self, group, rhs: list[np.ndarray], gm_full: GroupMatrices) -> np.ndarray:
        els = self.eq_layouts(group)
        dt = complex if (self.layout.complex or any(np.iscomplexobj(r) for r in rhs)) else float
        b = np.zeros(sum(e.size for e in els), dtype=dt)
        coords = self.domain.coordsys.coords
        zc = self.layout.zcoord
        fax = [coords.index(d.coord) for d in self.layout.fdirs]
        for i, (eq, el) in enumerate(zip(self.problem.equations, els, strict=True)):
            r = rhs[i]
            fidx = self.layout.fourier_indices(el.fdep, group)
            for ci, c in enumerate(_comps(eq.lhs.tensorsig)):
                rc = r[c] if c else r
                r0 = el.offset + ci * el.block
                for fj, fi in enumerate(fidx):
                    idx = [0] * len(coords)
                    for a, j in zip(fax, fi, strict=True):
                        idx[a] = j
                    if el.zdep:
                        idx[coords.index(zc)] = slice(None)
                        zv = np.asarray(rc[tuple(idx)])
                        zv = self.layout.zconv(gm_full.lam[(i, c)]) @ zv
                        b[r0 + fj * el.nz: r0 + (fj + 1) * el.nz] = zv
                    else:
                        b[r0 + fj] = rc[tuple(idx)]
        return b

    @one_version
    def solve(self, data: Mapping[E.Field, Any] | None = None,
              reduced: bool | None = None) -> LBVPSolution:
        """Solve an LBVP group by group (sparse LU, after the rank check): ``data`` gives the
        right-hand-side fields (those given at discretization are used too); the residual of every
        group is returned with the solution."""
        if not isinstance(self.problem, LBVP):
            raise DiscretizationError("solve() is for LBVPs; use IVPSolver(plan, ...) for an IVP and "
                                      "conatus.solvers.eigenvalues(plan, ...) for an EVP")
        if reduced is None:
            reduced = self.problem.symmetry is not None
        gdata = {f: self._as_grid(f, d) for f, d in (data or {}).items()}
        # data supplied at discretization (ncc=...) also feeds the right-hand side (one_version): a
        # native LBVP with a given source (m.given(f=...); lap(u) = f) failed with "no data bound for
        # field f" although f had data; data passed here take precedence
        judge: dict = {}
        _check_groups(self, reduced, judge)       # refuse before any factorization
        rhs = self._rhs_coeffs(gdata)
        errors: dict = dict.fromkeys(judge, {})   # label -> forward error of a group to judge
        seen = LargestAnswer()
        out, residuals = self._solve_rhs(rhs, reduced, errors, seen)
        note = judge_answer(judge, errors, out, lambda r: _refuse_rank(r, self.problem)) if judge else ""
        sol = LBVPSolution(out, residuals, self, reduced, rhs, cancel=lambda: rhs_cancellation(
            rhs, self.problem, lambda i, t: float(np.abs(np.asarray(self._to_coeffs(
                self._eval_grid(t, self.problem.equations[i].domain, gdata),
                self.problem.equations[i].domain, t.rank))).max(initial=0.0))),
            noise=lambda: rounding_response(lambda r: self._solve_rhs(r, False)[0], self._rhs_coeffs,
                                            gdata, out, rhs))
        sol._conditioning = note
        judge_solve(self, reduced, seen)
        return sol

    def _solve_rhs(self, rhs: list, reduced: bool, errors: dict | None = None,
                   seen: LargestAnswer | None = None) -> tuple[dict, list]:
        """The group solves of ``solve`` for the per-equation right-hand sides ``rhs``: the
        coefficients by variable and the relative residual of every group (shared
        with the rounding-response solve of the tail check). ``errors``: the groups (labels)
        whose forward error is wanted; filled in (``conditioning.forward_error``). ``seen``: keeps the largest
        answers (``conditioning.judge_solve``)."""
        cplx = self.layout.complex or any(np.iscomplexobj(r) for r in rhs)
        out = {v.name: np.zeros(self._grid_shape(v.domain, v.tensorsig),
                                dtype=complex if cplx else float) for v in self.variables}
        residuals = []
        data_size = np.array([np.abs(np.asarray(r)).max(initial=0.0) for r in rhs])
        outside = _OutsideSubspace(self.problem.equations, float(data_size.max(initial=0.0)))
        for g in self.groups:
            full = self._assemble(g)
            gm = self.matrices(g, reduced)
            b_full = self._group_rhs(g, rhs, full)
            if reduced:
                rk, ck = self._keep_masks(g)
                b = b_full[rk]
            else:
                b = b_full
            if gm.L.shape[0] == 0:
                if reduced:
                    outside.add(gm.label, full, b_full, np.zeros(full.L.shape[1]), rk)
                continue
            A = gm.L.tocsc()
            if np.iscomplexobj(b) and not np.iscomplexobj(A.data):
                A = A.astype(complex)
            # D7: LU of the system scaled per (equation, unknown) block, residual per
            # equation (equation_scale.py)
            nz: list = []
            x = solve_scaled(A, b, gm, nz)
            residuals.append((gm.label, equation_residual(A, x, b, gm, nz[0] if nz else None)))
            if seen is not None:
                seen.see(g, gm, x)
            if errors and gm.label in errors:
                moved = [m and m[0] for m in self._at_rounding_distance(g, reduced)]
                errors[gm.label] = forward_error(gm, x, b, data_size, moved)
            xf = np.zeros(full.L.shape[1], dtype=x.dtype)
            xf[gm.col_index] = x                                    # E: subspace -> full space
            if reduced:
                outside.add(gm.label, full, b_full, xf, rk)
            if np.iscomplexobj(xf) and not cplx:
                # A complex LHS (e.g. i*omega*u) with real data and a real layout gives a complex
                # solution (gallery, "complex LBVP"); it used to be cast into real arrays (imaginary part dropped
                # with only a numpy ComplexWarning). Promote instead of discarding.
                cplx = True
                out = {k: a.astype(complex) for k, a in out.items()}
            self._scatter_group(g, xf, out)
        outside.refuse()
        if not cplx:
            out = {k: np.real(v) for k, v in out.items()}
        return out, residuals

    def _coefficients(self) -> list:
        return list(dict.fromkeys(f for f, _ in self._ncc_floor))

    def _at_rounding_distance(self, group: Any, reduced: bool, only: E.Expr | None = None, tail: bool = False) -> list:
        """(L, M) of ``group`` with its variable coefficients at rounding distance
        (``conditioning.at_rounding_distance``), or the coefficient ``only``; empty without variable coefficients.
        ``tail``: with what their series lose by stopping at N besides.
        Kept like the matrices, and reused with them by the next identical simulate() (model/plan_cache.py)."""
        kept = ("rounded", group, reduced, only, tail)
        if kept in self._cache:
            return self._cache[kept]

        def perturbed(seed, calls, lost):
            view = copy.copy(self)
            view._calls = calls
            # the plan with its own caches, without the checks that the coefficients have passed
            view._interp, view.ncc_reports, view.ncc_tail_tol, view.assembly = {}, {}, np.inf, "direct"
            view._cache = {key: self._ncc_series(*key, self._ncc_data, Perturbation(seed, relative=True, lost=lost)
                                                 if only in (None, key[0]) else None)[:, 0] for key in self._ncc_floor}
            return view
        if not self._ncc_floor:
            return []
        self._cache[kept] = at_rounding_distance(perturbed, group, reduced, self._calls, tail)
        return self._cache[kept]

    def _known_to(self, f: E.Expr, least: float = 1e-3) -> tuple | None:
        """(share, place): the largest error of the coefficient ``f`` over its value on the grid of the bounded axis (at
        least ``least`` times the largest one), from rounding and from what its series lose at N. Only ``f`` is
        evaluated, no matrix is formed. The place on a shifted path is the real part of its point. None when it cannot be said."""
        zc = self.layout.zcoord
        axis = f.rank + self.domain.coordsys.coords.index(zc)
        try:
            with Held(self._calls).recording(), np.errstate(all="ignore"):
                exact = self._eval_grid(f, f.domain, self._ncc_data)
                off = np.max([np.abs(self._eval_grid(f, f.domain, self._ncc_data, Perturbation(
                    seed, relative=True, lost=[0.0])) - exact) for seed in range(COEFFICIENT_DRAWS)], axis=0)
        except (DiscretizationError, OptionError):
            return None
        size = np.abs(np.moveaxis(exact, axis, -1))    # beside a point where f changes sign: the value next to it
        near = np.pad(size, [(0, 0)] * (size.ndim - 1) + [(1, 1)])
        size = np.moveaxis(np.maximum(size, np.maximum(near[..., :-2], near[..., 2:])), -1, axis)
        size = np.maximum(size, least * size.max(initial=0.0))
        share = np.divide(off, size, out=np.where(off > 0, np.inf, 0.0), where=size > 0)
        share = np.max(share, axis=tuple(i for i in range(share.ndim) if i != axis))
        at = int(np.argmax(share))
        z = np.ravel(T.grid(self.domain.basis(zc), False))
        return (float(share[at]), float(z[at].real)) if share.size == z.size and np.isfinite(share[at]) else None

    def _worst_known(self, f: E.Expr) -> str:
        """Where the coefficient ``f`` is known worst, and how well: the end of a sentence ("" when it cannot be said)."""
        known = self._known_to(f)
        if known is None or known[0] <= 0:
            return ""
        return (f" ({f} is known to about {ROUNDING_SAFETY * known[0]:.0e} of its value near {self.layout.zcoord.name} = "
                f"{known[1]:.2g})")

    def _scatter_group(self, group, x: np.ndarray, out: dict) -> None:
        """Write the full group vector ``x`` into the coefficient arrays ``out`` (by variable)."""
        coords = self.domain.coordsys.coords
        zc = self.layout.zcoord
        fax = [coords.index(d.coord) for d in self.layout.fdirs]
        for v, vl in zip(self.variables, self.var_layouts(group), strict=True):
            fidx = self.layout.fourier_indices(vl.fdep, group)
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

    def resolution_report(self, state, **kw):
        """Spectral-tail resolution report of ``state`` (``conatus.resolution``); read-only."""
        from ..resolution import resolution_report
        return resolution_report(self, state, **kw)

    # ------------------------------------------------------------------ explain
    def explain(self) -> str:
        """Bases, groups, equation spaces, NCC reports and the rank report of the first group."""
        L = self.layout
        lines = [f"Discretization plan for {self.problem.kind} '{self.problem.name}'",
                 f"  domain: {self.domain!r}"]
        if getattr(self.problem, "doubling_note", None):
            lines.append("  " + self.problem.doubling_note)
        for d in L.fdirs:
            lines.append(f"  {d.coord.name}: {type(d.basis).__name__}, {len(d.items)} groups "
                         "(separable, one block per wavenumber)")
        if L.zfam is not None:
            lines.append("  " + L.zfam.explain())
        elif L.zbasis is not None:
            lines.append(f"  {L.zbasis.coord.name}: Chebyshev T, N={L.nz}, Olver–Townsend "
                         "ultraspherical operators (banded), generalized tau with lifts")
            if getattr(L.zbasis, "map", None) is not None:
                lines.append(f"  mapped coordinate: {L.zbasis.map.explain()}; d/d{L.zbasis.coord.name}"
                             " = (dxi/dy) d/dxi, the metric multiplied as a non-constant coefficient")
            lines.append("  NCC resolution: " + (
                us.ncc_policy(self.ncc_tail_tol, self.ncc_cutoff)))
        g0 = self.groups[0]
        gm = self._assemble(g0)
        lines.append(f"  group size (first group): {gm.shape[0]} x {gm.shape[1]}, "
                     f"nnz(L) = {gm.L.nnz}")
        for (i, c), lam in sorted(gm.lam.items(), key=lambda t: (t[0][0], t[0][1])):
            zname = L.zbasis.coord.name if L.zbasis is not None else "z"
            if L.zfam is None:
                space = f"constant along {zname}" if lam is None else ("T" if lam == 0 else f"C^({lam})")
            else:
                space = (f"constant along {zname}" if lam is None else
                         {"Hermite (whole line)": "psi_n",
                          "Laguerre (half line)": f"L^({lam})_n e^(-y/2)"}.get(
                              L.zfam.kind, (f"P^({L.zfam.a + lam:g},{L.zfam.b + lam:g})"
                                            if lam else L.zfam.coeffs_name)
                              if hasattr(L.zfam, "coeffs_name") else
                              ("T per piece" if lam == 0 else f"C^({lam}) per piece")))
            whole = (", the whole product with the varying coefficient projected on the taus' family"
                     if self._projected[i] is not None else
                     ", the products of its varying coefficients written whole" if self._extra_rows[i] else "")
            if self._galerkin is not None and self._galerkin.why is None and (
                    self._projected[i] is not None or i in self._galerkin.own):
                whole = (", its taus act in the equation of the rate" if i in self._galerkin.emptied else
                         ", taus: the functions of the conditions (tested on the functions that meet them)")
            lines.append(f"  equation [{i}]{list(c) if c else ''}: {self.eq_kind[i]}, rows in "
                         f"{space}{whole}")
        if self.ncc_reports:
            lines.append("  non-constant coefficients:")
            for rep in self.ncc_reports.values():
                lines.append("    " + rep.explain())
        lines.append("  RHS data: projected by interpolation on N Gauss–Chebyshev / uniform nodes"
                     if L.zfam is None else
                     "  RHS data: projected by Gauss quadrature on the N-point grid of each axis")
        if self.problem.symmetry is not None:
            red = self.matrices(g0, True)
            lines.append(f"  symmetry subspace: first group {red.shape[0]} x {red.shape[1]} "
                         f"(full {gm.shape[0]} x {gm.shape[1]}); symmetry-breaking modes are "
                         "not represented")
        lines.append(self.rank_report(g0).explain())
        return "\n".join(lines)

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import plan_html
        return plan_html(self)


def _warn_false_growth(problem: Problem) -> None:
    """Warn about hand-written lifts in a family that creates false
    growing modes (conatus/ir/tau_family.py), and about equations for which no family is known to be free of them:
    of order eight or more, and of order six on an interval in pieces. The matrices are built as written."""
    concerned = concerned_lifts(problem)
    high = max((order for t, _, order in concerned if not isinstance(t.basis, AnnulusBasis)), default=0)
    if high >= 8:
        warn_user(
            f"an equation of order {high} across the walls, whose time derivative (or eigenvalue) is not on its "
            "unknown alone, can keep modes that grow although the solution decays: in the measurements, on an "
            "interval in pieces, and on one interval at some resolutions. Compare the growth rates or the run at two "
            "resolutions. See docs/site/guide/taus.md", CorrectnessWarning)
    six = sorted({t.basis.coord.name for t, _, order in concerned
                  if 6 <= order < 8 and isinstance(t.basis, CompoundChebyshev)})
    if six:
        warn_user(
            f"an equation of order 6 along {', '.join(six)}, whose time derivative (or eigenvalue) is not on its unknown "
            "alone, on an interval in pieces: whatever the family of the taus, modes that grow although the solution "
            "decays were measured, and a run with a small time step can follow them. Use one interval (none was found "
            "there). See docs/site/guide/taus.md", CorrectnessWarning)
    beams = growing_beams(problem)
    if beams:
        warn_user(
            f"{', '.join(beams)}: a beam equation (dt(q) - v = 0, dt(v) + ... + a fourth derivative of q) on an "
            "interval in pieces or between two circles keeps, at this number of modes, modes that grow although the "
            "solution does not; a long run can follow them. Use one interval, or fewer modes. "
            "See docs/site/guide/taus.md", CorrectnessWarning)
    for basis, order in unclean_annuli(problem):
        warn_user(
            f"a time-dependent equation of order {order} between radii {basis.bounds[0]:g} and {basis.bounds[1]:g}: modes that grow "
            "although the solution decays were measured whatever the family of the taus, depending on the ratio of the radii, the wall "
            "conditions and the resolution, and a run with a small time step can follow them. Compare the growth rates or the run at two "
            "resolutions. See docs/site/guide/taus.md", CorrectnessWarning)
    for basis in growing_annuli(problem):
        warn_user(
            f"a time-dependent equation of order 4 or more between radii {basis.bounds[0]:g} and {basis.bounds[1]:g}, with a second derivative "
            "prescribed on the inner circle, or a condition there that is not read as clamped (q = 0 and dr(q) = 0): at a ratio of the "
            f"radii below {ANNULUS_CLEAN:g}, modes that grow although the solution decays were measured whatever the family of the taus, and a run with a small time step can follow them. Use a larger inner radius, or "
            "an L-stable scheme (RK222, SBDF2) with a larger step. See docs/site/guide/taus.md", CorrectnessWarning)
    for basis, need in coarse_annuli(problem):
        warn_user(
            f"{basis.size} modes along {basis.coord.name} are few for radii {basis.bounds[0]:g} and "
            f"{basis.bounds[1]:g} in a time-dependent equation of order 4 or more: the slowest decay rates measured there were off by 1e-5 to 5e-2 "
            f"with clamped circles, and can be wrong altogether, or a mode can grow, with a second derivative prescribed. Take at least {need}. See docs/site/guide/taus.md", ResolutionWarning)
    lifts = [(t, level) for t, level, _ in concerned if t.lam < level]
    if not lifts:
        return
    names = ", ".join(dict.fromkeys(str(t.args[0]) for t, _ in lifts))
    lam, level = lifts[0][0].lam, lifts[0][1]
    family = "Chebyshev modes" if lam == 0 else f"modes of the derivative basis lam={lam}"
    kind = ("of a time-dependent equation of order 4 or more between two circles"
            if isinstance(lifts[0][0].basis, AnnulusBasis) else
            "of a beam equation (dt(q) - v = 0, dt(v) + ... + lap(lap(q)) = 0)" if level == BEAM_LEVEL else
            "of an equation of order 4 or more whose time derivative (or eigenvalue) acts on second derivatives or on "
            "another unknown, as in dt(lap(q)) - lap(lap(q))")
    warn_user(
        f"the tau terms {names} are lifted into the last {family} {kind}: this choice can create modes that grow although "
        "the solution decays, and a run with a small time step can overflow or be wrong before it "
        f"does. Lift them with lift(tau, basis, -k, lam={level}). "
        "See docs/site/guide/taus.md", CorrectnessWarning)


def discretize(problem: Problem, ncc: Mapping[E.Field, Any] | None = None,
               params: Mapping[str, Any] | None = None, ncc_cutoff: float | None = None,
               assembly: str = "direct", ncc_tail_tol: float = NCC_TAIL_TOL) -> Plan:
    """Build the discretization plan of a problem (matrices are assembled lazily per group).
    ``assembly="wavenumber_interpolation"`` compiles each class of Fourier groups at a few
    wavenumbers and interpolates (exact for these polynomial matrices; checked once per class).
    Problems on a terrain-following mapped domain (``TerrainChebyshev``) get a
    ``TerrainPlan`` (all Fourier modes coupled by the metric, one sparse system).
    Problems on PolarCoordinates get a ``PolarPlan`` (groups by azimuthal wavenumber m, regular
    disk/annulus bases; same public face). An LHS with conj() of an unknown (R-linear) is
    discretized as the equivalent doubled system (X, conj X), declared (``conjugate.py``).
    Non-constant coefficients: one whose sampled Chebyshev tail exceeds ``ncc_tail_tol``
    (declared default ``conatus.tolerances.NCC_TAIL_TOL``) is refused with the resolution to use;
    ``ncc_cutoff=c`` declares a truncation (coefficients below c max|a| dropped, sampled tails up
    to c accepted), reported by ``plan.explain()`` (every plan: Cartesian, polar, spherical)."""
    from .conjugate import conjugate_doubling, has_lhs_conj
    from .terrain_plan import TerrainPlan, has_terrain
    _warn_false_growth(problem)
    if has_terrain(problem):          # mapped domain: one coupled system, metric implicit
        return TerrainPlan(problem, ncc=ncc, params=params, ncc_cutoff=ncc_cutoff,
                           assembly=assembly, ncc_tail_tol=ncc_tail_tol)
    if has_lhs_conj(problem):
        problem = conjugate_doubling(problem)
    if problem.variables and problem.variables[0].domain.coordsys.kind in ("Polar", "Cylindrical"):
        from .polar_plan import PolarPlan
        return PolarPlan(problem, ncc=ncc, params=params, ncc_cutoff=ncc_cutoff, assembly=assembly,
                         ncc_tail_tol=ncc_tail_tol)
    if problem.variables and problem.variables[0].domain.coordsys.kind in ("S2", "Spherical"):
        from .sphere_plan import SpherePlan  # sphere, shell, ball
        return SpherePlan(problem, ncc=ncc, params=params, ncc_cutoff=ncc_cutoff, assembly=assembly,
                          ncc_tail_tol=ncc_tail_tol)
    return Plan(problem, ncc=ncc, params=params, ncc_cutoff=ncc_cutoff, assembly=assembly,
                ncc_tail_tol=ncc_tail_tol)


def _report_takes(plan: Any) -> bool:
    """Whether ``conatus.resolution_report`` reads this plan (Cartesian, Fourier and polynomial axes)."""
    from ..ir.tails import basis_family
    if not isinstance(plan, Plan) or getattr(plan, "is_polar", False) or getattr(plan, "is_sphere", False):
        return False
    try:
        for c in plan.domain.coordsys.coords:
            if plan.domain.basis(c) is not None:
                basis_family(plan.domain.basis(c))
    except UnsupportedError:
        return False
    return True


def more_modes(plan: Any, report: str, flagged: list[str]) -> str:
    """What to do about an unresolved direction: the scale of a Hermite or Laguerre basis before more
    points; ``report``: the call that estimates how many, for a plan it takes; ``flagged``: the texts
    "u along x: ..." of the unresolved directions."""
    dom = getattr(plan, "domain", None)
    bases = [dom.basis(c) for c in dom.coordsys.coords] if dom is not None else []
    first = ("on the line or half line try first another scale= of the basis, of the order of the width of "
             "the solution, then " if any(isinstance(b, (Hermite, Laguerre)) and f" along {b.coord.name}:" in t
                                     for b in bases for t in flagged) else "")
    return first + (f"raise N along these directions ({report} estimates how many modes)" if _report_takes(plan)
                    else "compare with a result at a larger N along these directions")
