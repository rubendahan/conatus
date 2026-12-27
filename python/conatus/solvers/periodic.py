"""Newton for NLBVPs on periodic (all-Fourier) domains, with a declared phase condition.

The Newton step of ``NewtonSolver`` is a per-wavenumber LBVP: it refuses a Jacobian whose
coefficients vary along a Fourier direction ("couples wavenumbers"), which is exactly the case of
any x-dependent steady state (rolls, fronts, cellular patterns). This solver treats the coupled
problem directly (gallery gap, Swift–Hohenberg rolls):

* unknowns: all represented Fourier coefficients of every variable (RealFourier pairs
  [cos_n, -sin_n] without msin_0; ComplexFourier without the Nyquist entry), plus the scalar
  unknowns (fields without any coordinate, e.g. an amplitude);
* residual F_h(c): every equation F = LHS - RHS evaluated by the reference evaluator on the
  dealiased grid of the bases (M = floor(N * dealias) points, the declared factor, never changed)
  and projected back on the N retained modes (the truncation is the dealiasing projection);
* Jacobian: the IR's exact Fréchet derivative F'(U)[dv], evaluated column by column on the same
  grid, i.e. the exact derivative of F_h: a **dense coupled Jacobian** (declared, size n); fine for
  the 1D and small 2D patterns it is meant for, not for DNS-size states;
* translation invariance: along a Fourier direction on which no coefficient field depends, every
  x-shift of a solution is a solution and F_h' is singular. A ``PhaseCondition`` must then be
  declared (refused otherwise, with the fix in the message). It adds one equation p(u) = 0 and one
  unknown mu, the Lagrange multiplier of a co-moving-frame term mu * d_x(u) added to one declared
  equation: F(u) + mu d_x u = 0, p(u) = 0. For a steady state mu -> 0 (reported); a nonzero mu is
  a travelling wave and is refused as a steady solution (``allow_drift=True`` keeps it, declared).

Update x <- x + damping * dx with the declared damping (never adapted); the residual of every
iterate is reported (``explain()``). Chebyshev directions are refused explicitly (use
``NewtonSolver``, whose Newton step is banded, for Fourier x Chebyshev problems with
x-independent iterates).
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.linalg as sla

from ..discretize.compiler import _comps
from ..discretize.param_keys import check_param_keys, problem_parameter_names
from ..ir import expr as E
from ..ir.bases import ComplexFourier, RealFourier
from ..ir.coords import Coordinate
from ..ir.domain import Domain
from ..ir.problem import NLBVP, ProblemError
from ..reference import transforms as T
from ..reference.evaluate import FieldData, ReferenceEvaluator, on_grid
from .._deprecation import renames
from ..resolution import SOLVE_TAIL_TOL, solution_tails
from ..tolerances import REQUIRED, require
from .nlbvp import (NEWTON_DAMPING, NEWTON_DRIFT_SLACK, NEWTON_MAX_ITERATIONS, NewtonIteration, NewtonNotConverged,
                    UnknownAccuracy, _equation_terms, _pieces, _FLOOR_ERROR, _ROUNDING_FACTOR,
                    _EXTRA_STEPS, _FIRST, _ROUNDING_SAMPLES, _ROUNDING_SEED, _VANISHED, _rounded, _stalled_text, _StepScales, _trend, _Trend, block_relative_residual)
from ..errors import CorrectnessWarning, OptionError
from .._repr import compact_repr

__all__ = ["PhaseCondition", "PeriodicNewtonSolver", "PeriodicNLBVPSolution"]

#: rounding level of a computed residual row, ROUNDING_FACTOR x eps (conatus._tolerances_internal:
#: 1e3 x eps, the convention of NCC_ROUNDING and IMAG_ROUNDOFF)
_ROUNDING = 1e3 * float(np.finfo(float).eps)
#: a Newton step of at most this many eps x the largest coefficient of an unknown (its offset
#: included) is at the rounding of the stored numbers (as in solvers.nlbvp)
_STEP_ROUNDING = 4.0
#: an unknown whose part without its constant is at most this many eps x its largest coefficient is
#: a constant up to rounding, measured against its whole size ('s 1e3 eps took
#: Bratu u = 0.09 under an offset 1e12, 390 eps of it, for a constant and "converged" it 1 % off)
_CONSTANT_ROUNDING = 64.0
#: whole terms this many times the offset-free terms of an equation: an offset cancels
_CANCEL_RATIO = 10.0
#: a phase whose uncertainty at the last iterate (the residual over the smallest singular value
#: along the shift, ``_weak_pinning``) exceeds max(tol, this) is undetermined (decided
#: on the uncertainty reached), refused only where sigma_min / sigma_max is also at most
#: max(this, sqrt(tol)) (r052k2's bound, a precondition since the review of r052k6); along the shift means |cos| >=
#: _SHIFT_ALIGNMENT between the singular vector and d_x u
_WEAK_PINNING = float(np.sqrt(np.finfo(float).eps))
_SHIFT_ALIGNMENT = 0.5
#: a Newton step lies along a near-free mode of the Jacobian when its component along the mode
#: found by inverse iteration is at least this fraction of it (as in solvers.nlbvp)
_DRIFT_SHARE = 0.5
#: inverse iterations for that mode, from the step itself
_DRIFT_ITERATIONS = 2
#: an unconverged solve whose last residual is this many times the smallest one met returns
#: the iterate with the smallest residual, not the last (never a drifted iterate)
_DRIFTED = 10.0
#: a solve whose corrections moved every unknown by at most this many tol x its size gets a note:
#: its size may hold an x-dependent background that the tests read as size (review
#: r052k_adv 4: T = theta + c cos 2x)
_BACKGROUND_NOTE = 100.0


@dataclass(frozen=True)
class PhaseCondition:
    """Fix the shift along a periodic ``coord`` by one linear condition on ``field``.

    kind="sin1": the (-sin) coefficient of the first harmonic along ``coord`` (mean mode along the
    other directions) vanishes, i.e. the first harmonic is a pure cosine (RealFourier only).
    kind="reference": int field * d_coord(reference) dV = 0 (the classical orthogonality to the
    shifted reference; ``reference`` is a callable of the grids, or None for the initial guess).
    ``equation``: index of the equation receiving the multiplier term mu * d_coord(field); it
    must be given when the problem has several equations on the full domain (never guessed).
    """

    field: E.Field
    coord: Coordinate
    kind: str = "sin1"
    reference: Any = None
    equation: int | None = None

    def explain(self) -> str:
        what = (f"(-sin) coefficient of mode 1 of {self.field.name} along {self.coord.name} = 0"
                if self.kind == "sin1" else
                f"int {self.field.name} d_{self.coord.name}(u_ref) dV = 0 (u_ref = "
                + ("initial guess" if self.reference is None else "given reference") + ")")
        return f"phase condition along {self.coord.name}: {what}"


@dataclass
class PeriodicNLBVPSolution:
    __repr__ = compact_repr   # one line, arrays by shape
    coeffs: dict[str, np.ndarray]
    iterations: list[NewtonIteration]
    converged: bool
    multipliers: dict[str, float]
    solver: PeriodicNewtonSolver
    notes: list[str] = field(default_factory=list)     # e.g. the offset rounding floor
    #: per unknown, the absolute error it is known to (``UnknownAccuracy``); empty when no iterate passed the tests
    accuracy: dict[str, UnknownAccuracy] = field(default_factory=dict)

    @property
    def residual(self) -> float:
        return self.iterations[-1].residual

    def grid(self, name: str) -> np.ndarray:
        """Values of a variable on its N-point (non-dealiased) grid."""
        v = self.solver._var(name)
        g = self.coeffs[name]
        for i, b in self.solver._axes(v):
            g = T.backward(g, b, axis=v.rank + i, dealias=False)
        return g

    def value(self, name: str) -> complex | float:
        a = np.asarray(self.coeffs[name]).ravel()
        if a.size != 1:
            raise OptionError(f"{name} is not a scalar unknown", fix='name a scalar (constant) unknown')
        return a[0]

    def harmonic(self, name: str, coord: Coordinate, n: int) -> float:
        """Amplitude |c_n| of the n-th harmonic of a scalar field along ``coord`` (mean mode along
        the others): sqrt(cos_n^2 + sin_n^2) for RealFourier, 2|c_n| for ComplexFourier."""
        v = self.solver._var(name)
        c = np.asarray(self.coeffs[name])
        idx = [0] * c.ndim
        ax = self.solver.coords.index(coord)
        b = v.domain.basis(coord)
        if isinstance(b, RealFourier):
            idx[ax] = 2 * n
            a = c[tuple(idx)]
            idx[ax] = 2 * n + 1
            return float(np.hypot(a, c[tuple(idx)]))
        idx[ax] = n
        return float(2 * abs(c[tuple(idx)]))

    def explain(self) -> str:
        lines = [f"Periodic NLBVP solution: {'converged' if self.converged else 'NOT converged'} "
                 f"in {len(self.iterations) - 1} Newton iterations, final |F_h| = "
                 f"{self.residual:.2e} (relative {self.iterations[-1].rel_residual:.2e})"]
        for n, m in self.multipliers.items():
            lines.append(f"  multiplier {n} (co-moving drift) = {m:.2e}  (0 for a steady state)")
        lines += [it.explain() for it in self.iterations]
        lines += [f"  accuracy {a.text(n)}" for n, a in self.accuracy.items()]
        lines += [f"  {n}" for n in self.notes]
        return "\n".join(lines)


class PeriodicNewtonSolver:
    """Newton with a dense coupled Jacobian for an NLBVP on an all-Fourier domain.

    ``tol`` is required (on max |F_h| / scale and on the last step); each unknown of the solution
    states its absolute error, ``solution.accuracy[name].error`` (as ``NewtonSolver``).
    ``phase``: one PhaseCondition per translation-invariant periodic direction (required there).
    ``ncc``: fixed coefficient fields (callables of the grids or FieldData), as for discretize.
    """

    @renames("conatus.solvers.periodic:PeriodicNewtonSolver.__init__")
    def __init__(self, problem: NLBVP, *, tol: float = REQUIRED, damping: float = NEWTON_DAMPING,
                 max_iterations: int = NEWTON_MAX_ITERATIONS,
                 phase: Sequence[PhaseCondition] | PhaseCondition | None = None,
                 ncc: Mapping[E.Field, Any] | None = None, params: Mapping[str, Any] | None = None,
                 allow_drift: bool = False) -> None:
        if not isinstance(problem, NLBVP):
            from ..errors import InputTypeError
            raise InputTypeError(f"PeriodicNewtonSolver takes an NLBVP, got {type(problem).__name__}",
                                 fix="NLBVP([u, ...]) with its equations; an IVP is time-stepped, an "
                                     "LBVP solved by discretize(pb).solve()")
        if not (0 < damping <= 1):
            from ..errors import OptionError
            raise OptionError(f"PeriodicNewtonSolver: damping={damping!r} must be in (0, 1]",
                              fix="damping=1.0 (full Newton step) or a smaller step, e.g. 0.5")
        tol = require(tol, "tol", where="PeriodicNewtonSolver()", suggest="tol=1e-10",
                      why="tol is the accuracy of the solution: Newton stops when max |F_h| / "
                          "scale <= tol, and the residual of every iterate is reported")
        if not tol > 0 or isinstance(max_iterations, bool) or not isinstance(
                max_iterations, (int, np.integer)) or max_iterations < 1:
            from ..errors import OptionError
            raise OptionError(f"PeriodicNewtonSolver: tol={tol!r} > 0 and an integer "
                              f"max_iterations={max_iterations!r} >= 1 are required",
                              fix="tol=1e-10, max_iterations=20 (the residual of every "
                                  "iterate is reported)")
        self.problem = problem
        # self.tolerance: the v0.1 attribute name, kept (read by scripts); tol is the argument
        self.tol = self.tolerance = tol
        self.damping, self.max_iterations = damping, max_iterations
        self.params = dict(params or {})
        # this solver evaluates the IR directly (no discretize): check the keys here
        check_param_keys(self.params, problem_parameter_names(problem), where="PeriodicNewtonSolver")
        self.allow_drift = allow_drift
        self.phase = [phase] if isinstance(phase, PhaseCondition) else list(phase or [])
        V = frozenset(problem.variables)
        dom = None
        for v in problem.variables:
            dom = Domain.union(dom, v.domain)
        for eq in problem.equations:
            dom = Domain.union(dom, eq.domain)
        if dom is None or not dom.bases:
            raise ProblemError("PeriodicNewtonSolver: the problem has no periodic direction")
        bad = [b for b in dom.bases if not isinstance(b, (RealFourier, ComplexFourier))]
        if bad:
            raise NotImplementedError(
                f"PeriodicNewtonSolver: non-periodic basis {bad[0]!r}. Only all-Fourier domains "
                "are handled (dense coupled Jacobian); use NewtonSolver (banded Newton step) when "
                "the iterate does not vary along the Fourier directions")
        kinds = {type(b) for b in dom.bases}
        if len(kinds) > 1:
            raise NotImplementedError("PeriodicNewtonSolver: mixed RealFourier/ComplexFourier "
                                      "domains are not supported (use one kind)")
        self.domain = dom
        self.coords = dom.coordsys.coords
        self.complex = ComplexFourier in kinds
        for v in problem.variables:
            if v.domain is not None and v.domain.bases and v.domain != dom:
                raise ProblemError(f"variable {v.name}: must live on the full domain or be a "
                                   "scalar (no coordinate); partial domains are not supported")
        # fine (dealiased) evaluation domain: same bases with M = grid_size points, dealias 1
        fine = [type(b)(b.coord, b.grid_size, b.bounds, dealias=1) for b in dom.bases]
        self.fine = Domain(dom.coordsys, fine)
        self.ev = ReferenceEvaluator(self.fine)
        # fixed coefficient fields: every non-variable field of the equations needs data
        used = frozenset(f for eq in problem.equations for s in (eq.lhs, eq.rhs)
                         for f in s.free_fields()) - V
        given = dict(ncc or {})
        stray = [f.name for f in given if f not in used]
        if stray:
            raise ProblemError(f"ncc given for field(s) not used by the problem: {sorted(stray)}")
        missing = [f.name for f in used if f not in given]
        if missing:
            raise ProblemError(f"no data for coefficient field(s) {sorted(missing)} (pass ncc=)")
        self.fixed = {f: self._fine_data(f, d) for f, d in given.items()}
        # translation invariance, direction by direction (only fields can carry x-dependence).
        # Decided from the operator (review r051q2_adv C3): a coefficient field declared
        # on x whose variation along x leaves the operator unchanged (w = 0 * cos x, or a variation
        # at rounding of the equation's terms) does not break the symmetry; it used to suppress the
        # phase condition, and Newton "converged" with an arbitrary phase.
        # Lot r052k2 (review r052i_adv 2a): decided by equivariance, F(u; T_a w) = F(u; w) for
        # shifts a along x, not by removing each coefficient's variation: (w^2 + v^2 - 1) u with
        # w = cos x, v = sin x is invariant although w and v vary.
        self.invariant, self.inert, self._broken = [], {}, []
        for b in dom.bases:
            c = b.coord
            on_c = [f for f in used if f.domain is not None and f.domain.has(c)]
            dep = sorted(f.name for f in on_c)
            pinned = any(isinstance(n, (E.Interpolate, E.Lift)) and getattr(n, "coord", None) == c
                         for eq in problem.equations for n in eq.lhs.walk())
            if dep and not pinned and self._equivariant(c, on_c):
                self.inert[c.name] = dep
                dep = []
            if not (dep or pinned):
                self.invariant.append(c)
            elif dep and not pinned:
                self._broken.append((c, dep))      # broken by coefficients only: see _weak_pinning
        declared = [p.coord for p in self.phase]
        missing = [c.name for c in self.invariant if c not in declared]
        if missing:
            inert = "; ".join(f"along {k}, the coefficient(s) {', '.join(v)} depend on it but leave "
                              "the operator unchanged, to rounding, when shifted along it (zero data, or "
                              "coefficients that enter only through a shift-invariant combination such "
                              "as w^2 + v^2 with w = cos x, v = sin x)"
                              for k, v in self.inert.items() if k in missing)
            raise ProblemError(
                f"the problem is invariant under translations along {', '.join(missing)} (no "
                "coefficient breaks the symmetry" + (f": {inert}" if inert else "") + "): every "
                "shift of a solution is a solution and the Jacobian is singular. Declare one "
                "phase=PhaseCondition(field, coord, ...) per such direction (e.g. kind='sin1': "
                "pure-cosine first harmonic)")
        if len(set(declared)) != len(declared):
            raise ProblemError("two phase conditions along the same direction")
        full_eqs = [i for i, eq in enumerate(problem.equations)
                    if eq.domain is not None and eq.domain == dom]
        self._phase_eq = []
        for p in self.phase:
            if p.field not in V or p.field.domain != dom:
                raise ProblemError(f"phase condition: {p.field.name} must be an unknown on the "
                                   "full domain")
            if p.kind not in ("sin1", "reference"):
                raise OptionError(f"phase condition kind must be 'sin1' or 'reference', got {p.kind!r}",
                                  fix="PhaseCondition(kind='sin1', ...) or PhaseCondition(kind='reference', ...)")
            if p.kind == "sin1" and not isinstance(dom.basis(p.coord), RealFourier):
                raise ProblemError("phase kind 'sin1' needs RealFourier along the direction; use "
                                   "kind='reference' on ComplexFourier")
            i = p.equation
            if i is None:
                if len(full_eqs) != 1:
                    raise ProblemError(f"{len(full_eqs)} equations on the full domain: say which one "
                                       "receives the multiplier term with PhaseCondition(equation=i)")
                i = full_eqs[0]
            if problem.equations[i].lhs.tensorsig != p.field.tensorsig:
                raise ProblemError(f"equation [{i}] and {p.field.name} have different tensor ranks")
            self._phase_eq.append(i)
        # Fréchet derivative of every equation in the direction of perturbation fields d<name>
        self.pert = {v: E.Field("d_" + v.name, v.domain, v.tensorsig, v.dtype)
                     for v in problem.variables}
        self.F = [E.add(eq.lhs, E.neg(eq.rhs)) for eq in problem.equations]
        self.dF = [f.linearize(None, dict(self.pert)) for f in self.F]
        # the scale of each unknown where the nonlinear terms cancel (as NewtonSolver)
        self._step_scales = _StepScales(problem, [_equation_terms(eq, V) for eq in problem.equations], V)
        # unknown / equation layouts (masks of represented coefficients)
        self.var_slices, n = {}, 0
        for v in problem.variables:
            m = self._mask(v.domain, v.tensorsig)
            self.var_slices[v.name] = (slice(n, n + int(m.sum())), m)
            n += int(m.sum())
        self.n_fields = n
        self.eq_masks = [self._mask(eq.domain, eq.lhs.tensorsig) for eq in problem.equations]
        n_eq = sum(int(m.sum()) for m in self.eq_masks)
        if n_eq != n:
            raise ProblemError(f"non-square system: {n_eq} equation coefficients for {n} unknown "
                               "coefficients (phase conditions add one equation and one "
                               "multiplier each)")
        self.size = n + len(self.phase)
        # constant part of every field unknown (r051q2_adv C2 mean-free): the
        # coefficient of mode 0 along every direction, per component. Scalar unknowns (no basis)
        # are kept whole. A constant offset T = T0 + theta cancels in the equation's terms (r T and
        # r T0), so the scales are read with it removed (``_row_terms``).
        # each component of an unknown and of an equation is judged on its own (``nlbvp._pieces``): its place in the
        # stacked vector, the components one after the other
        self.part_slices: dict[str, slice] = {}
        for v in problem.variables:
            sl, names = self.var_slices[v.name][0], _pieces(v)
            k = (sl.stop - sl.start) // len(names)
            self.part_slices.update({nm: slice(sl.start + j * k, sl.start + (j + 1) * k) for j, (nm, _) in enumerate(names)})
        self.row_parts: list[tuple[int, tuple, slice]] = []       # (equation, component, rows)
        for i, eq in enumerate(problem.equations):
            rows, comps = self._eq_rows(i), _comps(eq.lhs.tensorsig)
            k = (rows.stop - rows.start) // len(comps)
            self.row_parts += [(i, c, slice(rows.start + j * k, rows.start + (j + 1) * k)) for j, c in enumerate(comps)]
        # the nonlinear and constant terms of the equations with several components (``_written_size``)
        self._written_terms = [(i, t) for i, eq in enumerate(problem.equations) if eq.lhs.rank
                               for t in _equation_terms(eq, V) if t.degrees(V) != frozenset({1}) and not t.is_zero()]
        self._written_rows = np.zeros(n)
        self._mean = np.zeros(n, bool)
        for v in problem.variables:
            sl, m = self.var_slices[v.name]
            if v.domain is None or not v.domain.bases:
                continue
            sel = np.zeros(m.shape, bool)
            sel[(slice(None),) * v.rank + (0,) * (m.ndim - v.rank)] = True
            self._mean[sl] = sel[m]

    def _equivariant(self, c, fields) -> bool:
        """True when the operator is equivariant under translations along ``c``, to rounding:
        F(u; T_a w) = F(u; w) for a smooth test state u (low modes, fixed seed) and shifts T_a of
        the coefficient fields declared on ``c`` by a whole number of fine-grid points (exact: the
        values are permuted, not interpolated), each equation judged against its largest additive
        term (``_ROUNDING`` of it). Shifting the coefficients with u fixed is the same test as
        F(T_a u; w) = T_a F(u; w) (the derivatives commute with T_a), with the derivatives of u
        evaluated once: both residuals use the same u, so their rounding cancels exactly (a shift
        of u compares two roundings of the derivatives, eps k^4 at the fine grid's top mode).
        Two shifts, one grid point and about 0.38 of the period (a coefficient with a period that
        divides one shift is still seen by the other). Then a coefficient constant along c, zero
        (w = 0 * cos x) or entering only through a shift-invariant combination ((w^2 + v^2) u with
        w = cos x, v = sin x; the test, F(u; w) against F(u; mean_c w), took it
        for a real dependence) cannot fix a phase, and the problem is translation invariant along
        c. A residual that is not finite (log, sqrt of the test data) cannot be judged: False,
        the declared dependence stands."""
        # first version, a one-point shift of u: 3e-10 at M = 64, 1.6e-6 at M = 512 beside a
        # bound of 1.5e-11 (probe/probe2.py)
        rng = np.random.default_rng(20261218)
        dtype = complex if self.complex else float
        ax = self.coords.index(c)
        bind = dict(self.fixed)
        for v in self.problem.variables:
            shape = self._shape(v.domain, v.tensorsig)
            coef = np.zeros(shape, dtype)
            low = tuple(slice(None) for _ in v.tensorsig) + tuple(slice(0, min(8, n)) for n in shape[v.rank:])
            blk = rng.standard_normal(coef[low].shape)
            coef[low] = blk + 1j * rng.standard_normal(blk.shape) if self.complex else blk
            bind[v] = np.asarray(self._to_fine(np.where(self._mask(v.domain, v.tensorsig), coef, 0), v))
        M = self.fine.basis(c).size
        shifts = sorted({1, max(1, int(round(0.381966 * M)))})
        moved = []
        for sh in shifts:
            st = dict(bind)
            for f in fields:
                d = np.asarray(bind[f])
                a = f.rank + ax
                if d.ndim > a and d.shape[a] > 1:
                    st[f] = np.roll(d, sh, axis=a)
            moved.append(st)
        try:
            with np.errstate(all="ignore"):
                for eq in self.problem.equations:
                    f = E.add(eq.lhs, E.neg(eq.rhs))
                    a = np.asarray(self.ev.evaluate(f, bind, self.params))
                    terms = f.args if isinstance(f, E.Add) else (f,)
                    for st in moved:
                        b_ = np.asarray(self.ev.evaluate(f, st, self.params))
                        S = max(float(np.abs(np.asarray(self.ev.evaluate(t, d_, self.params))).max(initial=0.0))
                                for t in terms for d_ in (bind, st))
                        D = float(np.abs(b_ - a).max(initial=0.0))
                        if not (np.isfinite(S) and np.isfinite(D)) or D > _ROUNDING * S:
                            return False
        except OptionError:
            # exp(U - c w) overflows on test data far from c w: not judged (it stopped the solver's set-up)
            return False
        return True

    def _weak_pinning(self, A: np.ndarray, coeffs: Mapping[str, np.ndarray], R: np.ndarray) -> str:
        """Refuse a state whose phase along a direction is fixed only weakly by its coefficients
        (review r052i_adv 2b), decided on the phase uncertainty reached (review r052k_adv 3): w = eps sin x in Swift-Hohenberg pins the phase at order eps^2 only,
        and Newton "converged" at the guess's phase; but an additive a cos(x + 0.4) pins it at
        first order, and r052k2's bound on sigma alone, max(sqrt(eps), sqrt(tol)), refused it at
        a loose tol (a = 1e-6, tol 1e-6) although Newton finds -0.4 there.

        With the equilibrated Jacobian at the last iterate (rows, then columns, scaled), its
        smallest singular value sigma along the shift d_c u (|cos| >= ``_SHIFT_ALIGNMENT`` between
        the singular vector and the equilibrated shift y) and the equilibrated residual r_e reached,
        the phase is uncertain by about |r_e| / sigma x cos / |y| (radians). Above max(tol,
        ``_WEAK_PINNING``) the phase is undetermined: refused, with the fix. Between tol and that
        bound: returned as a note (the phase known to that accuracy only). Run on the last iterate,
        converged or not, and before the singular-Jacobian refusal.

        The refusal needs a Jacobian that is near-singular along the shift as well: sigma_min /
        sigma_max at most max(sqrt(eps), sqrt(tol)) (r052k2's bound, kept as a precondition). A
        strongly pinned pattern (1e-3 cos(x + 0.4): sigma ratio 0.06) returned unconverged after a
        few iterations has a large residual and so a large uncertainty, but its phase is not weakly
        fixed: the uncertainty is then a note (and is in the warning of the unconverged return),
        never a refusal (review of r052k6, B2). Where sigma_min / sigma_max is at most sqrt(eps)
        the phase is refused whatever the residual (pinned at eps^2 by eps sin x u: undetermined to
        half the digits, converged or not). No uncertainty is stated from a residual that is
        exactly 0."""
        if not self._broken:
            return ""
        declared = {p.coord for p in self.phase}
        todo = [(c, dep) for c, dep in self._broken if c not in declared]
        if not todo:
            return ""
        Ae, col, rdiv, dead = self._equilibrated(A, scales=True)
        _, s, vh = np.linalg.svd(Ae)
        eps = float(np.finfo(float).eps)
        re = np.where(dead, 0.0, np.asarray(R) / rdiv)
        nr_raw = float(np.linalg.norm(re))
        nr = max(nr_raw, eps)
        near = s[-1] <= max(_WEAK_PINNING, float(np.sqrt(self.tolerance))) * s[0]
        # sigma_min / sigma_max at most sqrt(eps): undetermined to half the digits whatever the
        # residual (eps sin x u pins the phase at eps^2: refused converged or not, r052k2's case)
        lost = s[-1] <= _WEAK_PINNING * s[0]
        vmin = vh[-1].conj()
        bind = self._bindings(coeffs)
        notes = []
        for c, dep in todo:
            g = np.zeros(A.shape[1], vmin.dtype)
            for v in self.problem.variables:
                if v.domain is None or not v.domain.has(c):
                    continue
                sl, m = self.var_slices[v.name]
                dv = self.ev.evaluate(E.diff(v, c), bind, self.params)
                dv = np.broadcast_to(dv, self._fine_shape(v))
                g[sl] = np.asarray(self._from_fine(dv, v.domain, v.rank))[m]
            y = g * col                               # the shift in the equilibrated unknowns
            ny = float(np.linalg.norm(y))
            if not ny > 0:
                continue
            cos = abs(np.vdot(y, vmin)) / ny
            if cos < _SHIFT_ALIGNMENT:
                continue
            dphi = nr / s[-1] * cos / ny if s[-1] > 0 else np.inf
            bound = max(self.tolerance, _WEAK_PINNING)
            if lost or (near and dphi > bound):
                raise ProblemError(
                    f"the phase along {c.name} is fixed only weakly: the coefficient(s) {', '.join(dep)} "
                    f"break the translation symmetry, but the Jacobian at the last Newton iterate is "
                    f"nearly singular along the shift d{c.name}(u) (equilibrated sigma_min/sigma_max = "
                    f"{s[-1] / s[0]:.1e}), and with the residual reached the phase is uncertain by about "
                    f"{dphi:.1e} rad (above {bound:.1e} = max(tol, sqrt(eps))): it is undetermined to "
                    "working accuracy. If the operator is symmetric up to these coefficients (they are "
                    f"meant to vanish), declare phase=PhaseCondition(field, {c.name}, ...) along {c.name} "
                    "(e.g. kind='sin1'); if the coefficients are meant to pin the phase, strengthen them: "
                    "a phase condition on an operator that is not symmetric adds a drift term mu "
                    f"d{c.name}(u) to the equation and solves a different problem")
            if nr_raw > 0 and dphi > self.tolerance:
                notes.append(f"the phase along {c.name} is pinned only weakly by {', '.join(dep)}: "
                             f"it is known to about {dphi:.1e} rad, above tol = {self.tolerance:g}")
        return "; ".join(notes)

    # ------------------------------------------------------------------ layout helpers
    def _var(self, name: str) -> E.Field:
        return next(v for v in self.problem.variables if v.name == name)

    def _axes(self, x) -> list[tuple[int, Any]]:
        dom = x.domain if isinstance(x, E.Expr) else x
        return [(i, dom.basis(c)) for i, c in enumerate(self.coords)
                if dom is not None and dom.has(c)]

    def _shape(self, dom: Domain | None, tensorsig) -> tuple:
        comps = tuple(cs.dim for cs in tensorsig)
        return comps + tuple(dom.basis(c).size if (dom is not None and dom.has(c)) else 1
                             for c in self.coords)

    def _mask(self, dom: Domain | None, tensorsig) -> np.ndarray:
        """Represented coefficients: RealFourier drops msin_0 (index 1), ComplexFourier Nyquist."""
        m = np.ones(self._shape(dom, tensorsig), bool)
        r = len(tensorsig)
        for i, b in self._axes(dom):
            sl = [slice(None)] * m.ndim
            sl[r + i] = 1 if isinstance(b, RealFourier) else b.size // 2
            m[tuple(sl)] = False
        return m

    def _to_fine(self, c: np.ndarray, x) -> np.ndarray:
        for i, b in self._axes(x):
            c = T.backward(c, b, axis=x.rank + i, dealias=True)
        return c

    def _from_fine(self, g: np.ndarray, dom: Domain | None, rank: int) -> np.ndarray:
        out = np.asarray(g)
        if not self.complex and np.iscomplexobj(out):
            _negligible_imag(out)                       # refuses a genuine imaginary part
            out = out.real
        for i, b in self._axes(dom):
            out = T.forward(out, b, axis=rank + i, dealias=True)
        return out

    def _fine_data(self, f: E.Field, d: Any) -> np.ndarray:
        """Coefficient-field data on the fine grid (callable of the fine grids, or FieldData)."""
        if isinstance(d, FieldData):
            c = np.asarray(d.data)
            if d.layout == "grid":
                for i, b in self._axes(f):
                    c = T.forward(c, b, axis=f.rank + i, dealias=False)
            return self._to_fine(np.broadcast_to(c, self._shape(f.domain, f.tensorsig)), f)
        if callable(d):
            grids = [self.ev.grid(c) if f.domain is not None and f.domain.has(c)
                     else np.zeros([1] * len(self.coords)) for c in self.coords]
            return on_grid(d(*grids), f.rank, self._fine_shape(f), f, d)
        return on_grid(d, f.rank, self._fine_shape(f), f) if f.rank else np.asarray(d)

    def _coeffs_of_guess(self, v: E.Field, d: Any) -> np.ndarray:
        shape = self._shape(v.domain, v.tensorsig)
        dtype = complex if self.complex else float
        if d is None:
            return np.zeros(shape, dtype)
        if not v.domain or not v.domain.bases:
            return np.full(shape, d, dtype=dtype)
        g = np.broadcast_to(self._fine_data(v, d), self._fine_shape(v)).astype(dtype)
        return self._from_fine(g, v.domain, v.rank).astype(dtype)

    def _fine_shape(self, v: E.Field) -> tuple:
        comps = tuple(cs.dim for cs in v.tensorsig)
        return comps + tuple(b.size if (v.domain is not None and v.domain.has(b.coord)) else 1
                             for b in self.fine.bases)

    def pack(self, coeffs: Mapping[str, np.ndarray]) -> np.ndarray:
        x = np.zeros(self.n_fields, complex if self.complex else float)
        for v in self.problem.variables:
            sl, m = self.var_slices[v.name]
            x[sl] = np.asarray(coeffs[v.name])[m]
        return x

    def unpack(self, x: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for v in self.problem.variables:
            sl, m = self.var_slices[v.name]
            a = np.zeros(m.shape, x.dtype)
            a[m] = x[sl]
            out[v.name] = a
        return out

    # ------------------------------------------------------------------ residual and Jacobian
    def _bindings(self, coeffs: Mapping[str, np.ndarray]) -> dict:
        b = dict(self.fixed)
        for v in self.problem.variables:
            b[v] = self._to_fine(np.asarray(coeffs[v.name]), v)
        return b

    def _project(self, vals: list[np.ndarray]) -> np.ndarray:
        """Equation values on the fine grid -> retained coefficients, stacked."""
        out = []
        for eq, m, g in zip(self.problem.equations, self.eq_masks, vals, strict=True):
            shape = tuple(cs.dim for cs in eq.lhs.tensorsig) + tuple(
                b.grid_size if (eq.domain is not None and eq.domain.has(b.coord)) else 1
                for b in self.domain.bases)
            g = np.broadcast_to(g, shape)
            c = self._from_fine(g, eq.domain, eq.lhs.rank)
            out.append(np.asarray(c)[m])
        return np.concatenate(out)

    def residual(self, coeffs: Mapping[str, np.ndarray], mu: Sequence[float] = ()) -> np.ndarray:
        """F_h(c) (retained coefficients of every equation), with the multiplier terms."""
        bind = self._bindings(coeffs)
        vals = [self.ev.evaluate(f, bind, self.params) for f in self.F]
        for m, p, i in zip(mu, self.phase, self._phase_eq, strict=True):
            vals[i] = vals[i] + m * self.ev.evaluate(E.diff(p.field, p.coord), bind, self.params)
        return self._project(vals)

    def jacobian(self, coeffs: Mapping[str, np.ndarray], mu: Sequence[float] = ()) -> np.ndarray:
        """Exact dF_h/dc, column by column (dense, n x n), including mu * d_x on the phase rows."""
        bind = self._bindings(coeffs)
        n = self.n_fields
        J = np.zeros((n, n), complex if self.complex else float)
        zero = {self.pert[v]: np.zeros(self._fine_shape(v)) for v in self.problem.variables}
        for v in self.problem.variables:
            sl, m = self.var_slices[v.name]
            idx = np.argwhere(m)
            for col, ix in zip(range(sl.start, sl.stop), idx, strict=True):
                e = np.zeros(m.shape, complex if self.complex else float)
                e[tuple(ix)] = 1.0
                b2 = {**bind, **zero, self.pert[v]: self._to_fine(e, v)}
                vals = [self.ev.evaluate(d, b2, self.params) for d in self.dF]
                for mm, p, i in zip(mu, self.phase, self._phase_eq, strict=True):
                    if p.field == v:
                        vals[i] = vals[i] + mm * self.ev.evaluate(E.diff(self.pert[v], p.coord),
                                                                  b2, self.params)
                J[:, col] = self._project(vals)
        return J

    def _phase_rows(self, coeffs0: Mapping[str, np.ndarray]) -> np.ndarray:
        """Linear phase functionals P (one row per condition, over the field unknowns)."""
        n = self.n_fields
        P = np.zeros((len(self.phase), n), complex if self.complex else float)
        for k, p in enumerate(self.phase):
            sl, m = self.var_slices[p.field.name]
            ax = p.field.rank + self.coords.index(p.coord)
            if p.kind == "sin1":
                sel = np.zeros(m.shape, bool)
                idx = [0] * m.ndim
                idx[ax] = 3                              # msin_1 along coord, mode 0 elsewhere
                sel[tuple(idx)] = True
                P[k, sl] = sel[m].astype(float)
            else:
                ref = (coeffs0[p.field.name] if p.reference is None
                       else self._coeffs_of_guess(p.field, p.reference))
                dref = self.ev.evaluate(E.diff(p.field, p.coord),
                                        {p.field: self._to_fine(np.asarray(ref), p.field)}, self.params)
                w = np.prod([b.length / b.grid_size for b in self.fine.bases])
                idx = np.argwhere(m)
                for j, ix in zip(range(sl.start, sl.stop), idx, strict=True):
                    e = np.zeros(m.shape, P.dtype)
                    e[tuple(ix)] = 1.0
                    P[k, j] = np.sum(self._to_fine(e, p.field) * dref) * w
        return P

    # ------------------------------------------------------------------ Newton
    def solve(self, guess: Mapping[E.Field, Any], *,
              require_convergence: bool = True) -> PeriodicNLBVPSolution:
        """Newton from ``guess`` (field -> callable of the grids / FieldData / number)."""
        missing = [v.name for v in self.problem.nonlinear_variables() if v not in guess]
        if missing:
            raise ProblemError(f"initial guess required for {missing} (they enter nonlinearly)")
        coeffs = {v.name: self._coeffs_of_guess(v, guess.get(v)) for v in self.problem.variables}
        P = self._phase_rows(coeffs)
        n, q = self.n_fields, len(self.phase)
        x = self.pack(coeffs)
        mu = np.zeros(q, x.dtype)
        iterations: list[NewtonIteration] = []
        converged = False
        self._floor_note = ""
        step_ok, prev_step, stalls, rounding_note, stuck = False, None, 0, "", 0
        # offset-free size of each unknown in the guess: the step test's size is never below it
        # (an unknown that converges to 0 has no size of its own)
        self._guess_size = {}
        for nm, sl in self.part_slices.items():
            if sl.stop > sl.start:
                self._guess_size[nm] = float(np.abs(np.where(self._mean[sl], 0.0, x[sl])).max())
        acc = acc_abs = coarse = step = 0.0
        coarse_note, drift_note = "", ""
        x0 = x.copy()
        best = candidate = held = fallback = None
        guard_hit = False
        steps: list[float] = []                      # the drift test compares steps one full
        window = math.ceil(1.0 / self.damping)       # step's contraction apart (NEWTON_DRIFT_SLACK)
        unsure, accuracy = "", {}
        self._own_ratio, self._own_step = 0.0, None
        good, extra = True, 0
        self._step_scales.reset()
        self._last_steps: dict[str, float] = {}
        self._look(x)
        refused = None
        for k in range(self.max_iterations + 1):
            cf = self.unpack(x)
            R = np.concatenate([self.residual(cf, mu), P @ x])
            J = self.jacobian(cf, mu)
            G = np.zeros((n, q), x.dtype)
            for j, (p, i) in enumerate(zip(self.phase, self._phase_eq, strict=True)):
                vals = [np.zeros(1)] * len(self.F)
                vals[i] = self.ev.evaluate(E.diff(p.field, p.coord), self._bindings(cf), self.params)
                G[:, j] = self._project(vals)
            A = np.block([[J, G], [P, np.zeros((q, q))]]) if q else J
            res = float(np.abs(R).max(initial=0.0))
            self._written_rows = self._written_size(cf)
            rel, worst, floor = self._relative(R, J, G, P, x, mu, detail=True)
            iterations.append(NewtonIteration(k, res, rel, None, worst))
            if np.isfinite(rel) and (best is None or rel < best[0]):
                best = (rel, k, x.copy(), mu.copy())
            # rounding of each unknown read from its equations (review r052k_adv 2:
            # a multiplier tau that is 0 at the solution sat at 1e-18 against its own zero size)
            tw, _ = self._row_terms(R, J, G, x, mu, mean_free=False)
            self._var_rounding = {}
            aJ = np.abs(J)
            for nm, sl in self.part_slices.items():
                if sl.stop <= sl.start:
                    continue
                cm = aJ[:, sl].max(axis=1)
                for _, _, rows in self.row_parts:
                    # per equation, not per row: a multiplier enters only the mean row, where the
                    # terms of an odd pattern vanish; its scale is its equation's
                    c = float(cm[rows].max(initial=0.0))
                    if c > 0:
                        rv = _ROUNDING * float(np.maximum(tw[rows], self._written_rows[rows]).max()) / c
                        self._var_rounding[nm] = min(self._var_rounding.get(nm, np.inf), rv)
            # at k = 0 only a guess already at rounding is accepted (review R1: a
            # loose scale accepted the guess itself); otherwise at least one Newton correction.
            # When the rounding floor of an equation exceeds tol x its offset-free terms (a large
            # constant offset), a residual at that floor certifies nothing about tol:
            # the last Newton step must then be below tol x the size of each unknown.
            # for k > 0 the residual test AND the step test (last full step below tol x
            # each unknown's size without its constant, or at the rounding of the stored numbers)
            # AND the accuracy the rounding of the unknowns allows within tol
            # (review r052k_adv 4): after a single correction, only with a residual at
            # rounding as well: a step measured against an x-dependent background (T = theta + c
            # cos 2x, c = 1e6 to 1e9) is below tol x c after one correction while theta is 0.46 to
            # 2.9 off; a second correction is then required
            if k == 1 and rel <= self.tolerance and step_ok and acc <= self.tolerance and rel > _ROUNDING:
                guard_hit = True             # the guard below changes the outcome: said by a note
            passed = (rel <= min(self.tolerance, _ROUNDING) and not floor) if k == 0 else (
                      rel <= self.tolerance and step_ok and acc <= self.tolerance
                      and (k > 1 or rel <= _ROUNDING))
            if passed and k == 0:
                passed = self._confirmed(A, R, x, _ROUNDING)
                known = self._judged(A, x, mu, _FIRST)
                if self._step_scales.vanishes([nm for v in self.problem.nonlinear_variables() for nm, _ in _pieces(v)]):
                    passed, known = True, (self._step_scales.unseen(self._sizes(x)), _VANISHED, True)
                passed = passed and known[2]
            elif passed:
                # the step that passed was taken with the previous Jacobian; the step of
                # this iterate, with its own, decides (as NewtonSolver)
                passed = self._confirmed(A, R, x)
                if not passed and (fallback is None or self._own_ratio < fallback[-2]):
                    # kept with its own step, for the case where none passes this one; judged only if it is returned
                    fallback = (x, mu, A, R, J, G, self._own_step, self._last_steps, _trend(self._own_ratio, steps, window),
                                self._own_ratio, k)
                if passed:
                    known = self._judged(A, x, mu, _trend(self._own_ratio, steps, window))
                    rounded, near = self._settled(known[0], x, x0)
                    passed = k == self.max_iterations or (not self._step_scales.unmet and (rounded or near or extra >= _EXTRA_STEPS)) or (
                        len(steps) >= window and self._own_ratio >= (1 - NEWTON_DRIFT_SLACK) * steps[-window])
                    held = None if passed else (x, mu, A, R, J, G, *known, self._own_ratio, k)
                    if not passed and not self._step_scales.unmet:
                        extra += 1
            if held is not None and held[-1] < k and not passed:
                # an iterate passed and the solver went on for more; this one no longer passes: rounding when
                # its step is about as small (as ``NewtonSolver``)
                self._confirmed(A, R, x)
                if self._own_step is not None and self._own_ratio <= _FLOOR_ERROR * held[-2]:
                    x, mu, A, R, J, G, accuracy, unsure, good, _, _ = held
                    converged = good
                    break
                if fallback is None or held[-2] < fallback[-2]:
                    fallback = held
                held = None
            if passed:
                accuracy, unsure, good = known
                converged = good
                if not good:
                    break
                if floor and coarse:
                    coarse_note = (
                        f"an unknown varies by only {1 / coarse:.0f} eps of its largest coefficient "
                        f"(below {_CONSTANT_ROUNDING:g} eps): judged as a constant, against its whole size; "
                        f"its variation is known only to about {coarse:.1e} of itself")
                if floor and k > 0 and step > self.tolerance:
                    rounding_note = (
                        f"converged at the rounding of the stored numbers: the last Newton step was "
                        f"at most {_STEP_ROUNDING:g} eps x the largest coefficient of each unknown, and that "
                        f"rounding is {acc:.1e} x its size without the constant part ({acc_abs:.1e} in "
                        f"absolute terms), within tol = {self.tolerance:g}")
                break
            if floor:
                self._floor_note = floor
            if k == self.max_iterations:
                break
            s = np.linalg.svd(self._equilibrated(A), compute_uv=False)
            if s[-1] <= s[0] * A.shape[0] * np.finfo(float).eps * 10:
                if held is not None or fallback is not None:
                    refused = k
                    break              # an iterate passed before this one was refused: it is the answer
                # a phase pinned only weakly by the coefficients gets its own message (
                # since the step test applies, Newton slides along the shift instead of stopping)
                self._weak_pinning(A, cf, R)
                hist = "\n".join(it.explain() for it in iterations)
                raise ProblemError(
                    f"Newton iterate k={k}: bordered Jacobian numerically singular (equilibrated sigma_min/sigma_max "
                    f"= {s[-1] / s[0]:.1e}): a continuous symmetry without phase condition, or a "
                    f"phase condition that does not fix it (e.g. 'sin1' on a zero first harmonic)\n{hist}")
            lu = sla.lu_factor(A)
            d = sla.lu_solve(lu, -R)
            full_steps = {nm: d[:n][sl] for nm, sl in self.part_slices.items()}
            self._last_steps = {nm: float(np.abs(a).max(initial=0.0)) for nm, a in full_steps.items()}
            self._step_scales.advance(full_steps, self.damping)
            grows = False
            if len(steps) >= window:
                st_full, at_r, _, _, _ = self._step_ratio(d[:n], x + d[:n])
                grows = not (st_full <= self.tolerance or at_r) and \
                    st_full >= (1 - NEWTON_DRIFT_SLACK) * steps[-window]
            if candidate is not None:
                if grows and (res >= (1 - NEWTON_DRIFT_SLACK * self.damping) * candidate[5] or rel == 0):
                    # the step after the candidate does not shrink either and the residual (max |F|,
                    # not the excess over rounding, often 0 here) has stopped decreasing, or is at
                    # rounding where its decrease is noise (1e-6 cos 2x u at tol 1e-13): a drift
                    x, mu, drift_note, A, R = candidate[:5]
                    accuracy, unsure, good = candidate[6:]
                    converged = good
                    iterations[-1].step = float(np.abs(d).max())
                    break
                candidate = None
            if grows and rel <= self.tolerance and acc <= self.tolerance:
                # (review r052k_adv 5): the residual passes and the step neither passes
                # nor shrinks (near a fold the steps shrink and are real corrections): judged by its
                # part outside the Jacobian's near-free mode. The iterate before the step is the
                # candidate, accepted when the next step does not shrink either (a multiplicative
                # 1e-6 cos 2x pinning drifted 40 steps; one growing step can be Newton still
                # converging along a mode pinned at first order, 1e-5 cos(x + 0.4) at tol 1e-6)
                note = self._drift(lu, d, A, R, J, G, P, x, mu)
                if note:
                    known = self._accuracy(A, x, mu, d[:n], _FIRST)
                    self._look(x)
                    candidate = (x.copy(), mu.copy(), note, A, R, res, known,
                                 *self._step_scales.verdict(self._sizes(x), known, self.tolerance, weak=True))
            x = x + self.damping * d[:n]
            mu = mu + self.damping * d[n:]
            iterations[-1].step = float(np.abs(d).max())
            # the full correction |d| bounds the error left after a (possibly damped) step
            step, at_rounding, acc, acc_abs, coarse = self._step_ratio(d[:n], x)
            steps.append(step)
            # a step at the rounding of the stored numbers certifies the accuracy that
            # rounding allows; it meets tol when that accuracy does (and only then)
            step_ok = step <= self.tolerance or at_rounding
            at_floor = bool(floor) and rel <= self.tolerance
            # at the rounding: an unreachable tol stops at once; a residual above tol stops
            # after three such steps (an unknown going to 0 may still shrink, review B)
            stuck = stuck + 1 if at_rounding and rel > self.tolerance else 0
            if at_rounding and (acc > self.tolerance or stuck >= 3):
                # nothing left to correct and tol out of reach: stop, say what is reached
                got = max(acc, rel)
                rounding_note = (
                    f"the Newton steps reached the rounding of the stored numbers (step "
                    f"{iterations[-1].step:.1e}, at most {_STEP_ROUNDING:g} eps x the largest coefficient): the "
                    f"accuracy reached is {got:.1e} x the size of each unknown without its constant part "
                    f"({acc_abs:.1e} in absolute terms; rounding of the unknowns {acc:.1e}, residual "
                    f"{rel:.1e}), above tol = {self.tolerance:g}; pass tol >= {got:.1e}"
                    + (", or write the equations for the deviation from the constant (theta = T - T0)"
                       if self._offset else "")
                    + (", or write the equations for the deviation from the background (theta = T - c w)"
                       if self._step_scales.ratio else ""))
                break
            # at the offset floor, above the rounding: two steps in a row that do not shrink are
            # a stall (a damped step shrinks by 1 - damping < 1, so it never stalls here)
            stalls = stalls + 1 if (at_floor and not at_rounding and prev_step is not None
                                     and step >= prev_step) else 0
            if stalls >= 2:
                rounding_note = _stalled_text(self._last_steps, self._step_scales, self.tolerance)
                break
            prev_step = step if at_floor and not at_rounding else None
        if not converged and held is not None:
            # the steps stopped shrinking while the iterates still passed
            x, mu, A, R, J, G, accuracy, unsure, good, _, _ = held
            converged, rounding_note = good, ""
        elif not converged and good and fallback is not None:
            x, mu, A, R, J, G, accuracy, unsure, good, _, _ = fallback
            if isinstance(good, _Trend):                  # its own step, the steps and their trend: not judged yet
                self._own_step, self._last_steps = accuracy, unsure
                accuracy, unsure, good = self._judged(A, x, mu, good)
            converged, rounding_note = good, ""
        if refused is not None and converged:
            unsure, good = self._step_scales.refused([nm for v in self.problem.nonlinear_variables() for nm, _ in _pieces(v)], accuracy, unsure, good, refused)
            converged = good
        if not good and not converged:
            rounding_note = unsure
        if not converged and not rounding_note and len(steps) > window and \
                steps[-1] >= (1 - NEWTON_DRIFT_SLACK) * min(steps[:-window]):
            rounding_note = _stalled_text(self._last_steps, self._step_scales, self.tolerance)     # out of iterations in the noise
        drifted_note = ""
        if not converged and refused is None and best is not None and iterations and best[1] < iterations[-1].k:
            last = iterations[-1].rel_residual
            if not (np.isfinite(last) and last <= _DRIFTED * best[0]):
                # the iterates left the solution: the closest one is returned
                x, mu = best[2], best[3]
                drifted_note = (f"not converged, and the last iterate's residual ({last:.1e}) is above "
                                f"{_DRIFTED:g} x the smallest met ({best[0]:.1e}, iterate k = {best[1]}): "
                                f"that iterate is returned, not the last")
        mult = {f"mu_{p.coord.name}": complex(m) if self.complex else float(np.real(m))
                for p, m in zip(self.phase, mu, strict=True)}
        sol = PeriodicNLBVPSolution(self.unpack(x), iterations, converged, mult, self)
        if self._floor_note:
            sol.notes.append(self._floor_note)
        sol.notes += [n for n in (rounding_note, coarse_note, drift_note, drifted_note) if n]
        sol.accuracy = accuracy
        if converged:
            unsure = unsure or self._step_scales.owed(self._sizes(x), accuracy, self.tolerance)
            if unsure:
                sol.notes.append(unsure)
                warnings.warn(CorrectnessWarning("; ".join(q for q in (f"PeriodicNewtonSolver: converged, but {unsure}", drift_note) if q)),
                              stacklevel=2)
            self._tails(sol)
        # converged or not: since a weakly pinned phase is seldom "converged" (the step
        # along the shift does not shrink below tol), and the refusal with its fix is the answer
        pin_note = self._weak_pinning(A, self.unpack(x), R)
        if pin_note:
            sol.notes.append(pin_note)
        if converged and guard_hit:
            moved = self._step_ratio(x - x0, x)[0]
            if moved <= _BACKGROUND_NOTE * self.tolerance:
                # (review r052k_adv 4): one correction passed every test but the
                # residual was above rounding (the guard asked for another), and the corrections
                # stayed within a few hundred tol of the size: the size may hold an x-dependent
                # background (T = theta + c cos 2x: the size is c and tol x c is all the step and
                # residual tests can see of theta). Only then: an ordinary re-solve from a nearby
                # guess converges at once or after one correction at rounding, without the note
                # (review of r052k6)
                sol.notes.append(
                    f"the Newton corrections moved every unknown by at most {moved:.1e} x its size (its "
                    "largest coefficient without the constant part); tol is relative to that size, so "
                    "if an unknown carries a large x-dependent background (T = theta + c w), the "
                    "deviation theta is accurate only to tol x c: write the equations for theta to "
                    "measure it")
        if not converged and not require_convergence:
            # a returned iterate that is not converged is said by a warning
            last = iterations[-1].rel_residual
            got = max(acc, step if k > 0 else 0.0, last if np.isfinite(last) else np.inf)
            warnings.warn(CorrectnessWarning(
                f"PeriodicNewtonSolver: NOT converged to tol = {self.tolerance:g} in "
                f"{len(iterations) - 1} iteration(s); the last iterate is returned "
                f"(require_convergence=False). Accuracy reached: about {got:.1e} x the size of each "
                "unknown without its constant part (largest of the last relative residual, the last "
                "Newton step and the rounding bound). "
                + (f"{pin_note[0].upper()}{pin_note[1:]}. " if pin_note else "")
                + (rounding_note if rounding_note else "See explain() for the iteration table.")),
                stacklevel=2)
        if require_convergence and not converged:
            raise NewtonNotConverged(sol.explain())
        if converged and not self.allow_drift:
            # the drift term mu d_x u against the terms of the equation that carries it (lot
            # |mu| was compared with tol max(1, max|x|), a speed against a state floored
            # at 1, so the verdict changed with the units of u and of time)
            for j, (m, i) in enumerate(zip(mu, self._phase_eq, strict=True)):
                rows = self._eq_rows(i)
                dterm = abs(complex(m)) * float(np.abs(G[rows, j]).max(initial=0.0))
                # the equation's N-independent scale, as in the convergence test
                eq_scale = max(s for s, part in zip(self._scales(R, J, G, x, mu), self.row_parts, strict=True) if part[0] == i)
                # (review r052k_adv 3): against max(tol, rounding) x the terms, not 1e3
                # tol: a phase condition declared on an operator that is not symmetric (pinned by
                # a cos(x + 0.4), a = 1e-4) "converged" with mu = -1.1e-4 and phase 0 instead of
                # -0.4 at tol 1e-6
                if dterm > max(self.tolerance, _ROUNDING) * eq_scale:
                    raise ProblemError(
                        f"converged with a drift multiplier {abs(complex(m)):.3e} (drift term |mu| "
                        f"max|d u| = {dterm:.3e}, above max(tol, rounding) x the terms of equation [{i}], "
                        f"{eq_scale:.3e}): the state is a travelling one, or the phase condition was "
                        "declared on an operator that is not symmetric (coefficients that pin the phase), "
                        "where it adds the drift term and solves a different problem. Pass "
                        "allow_drift=True to accept a travelling wave; drop the phase condition when the "
                        "coefficients pin the phase\n" + sol.explain())
        return sol

    def _equilibrated(self, A: np.ndarray, scales: bool = False):
        """The bordered matrix for the singularity test: rows, then columns, divided
        by their largest entry, so that an equation written x 1e12 beside an O(1) phase row, or
        the k^4 growth of the high-mode rows, no longer reads as singular (the f403 rule of the
        banded plans); exact singularity is unchanged by the scaling.

        Before scaling, a row of an equation whose every entry is at rounding (ROUNDING_FACTOR x
        eps) of the largest entry of the same column within that equation's rows is set to zero.
        Column j of J is one evaluation of F'(u)[e_j] projected on the modes, so the transforms
        leave ~eps x (its largest value) in every row: such a row is analytically zero (e.g. the
        mean row of steady forced Burgers, 0.1 u'' - u u_x + sin x = 0, a one-parameter family).
        Scaling its noise up to O(1) hid the singular Jacobian (adversarial review of r051q2, C1:
        40 diverging iterations instead of the refusal). The reference is the column within the
        equation, not the equation's largest row, which at large N is the k^4 top-mode row (that
        would zero the physical mode-1 row of Swift-Hohenberg at N = 2048)."""
        A = np.array(A, copy=True)
        off = 0
        for m in self.eq_masks:
            k = int(m.sum())
            if k:
                blk = np.abs(A[off:off + k])
                cm = blk.max(axis=0)
                noise = np.all(blk <= _ROUNDING * cm[None, :], axis=1)
                A[off:off + k][noise] = 0.0
            off += k
        r = np.abs(A).max(axis=1)
        dead = ~(r > 0)
        rdiv = np.where(dead, 1.0, r)
        A = A / rdiv[:, None]
        col = np.where((c := np.abs(A).max(axis=0)) > 0, c, 1.0)
        # scales=True: also the column divisors, x = y / col in the scaled unknowns y;
        # and the row divisors and the rows set to zero, to scale a residual alike
        return (A / col[None, :], col, rdiv, dead) if scales else A / col[None, :]

    def _eq_rows(self, i: int) -> slice:
        """Rows of equation i in the stacked residual."""
        off = sum(int(m.sum()) for m in self.eq_masks[:i])
        return slice(off, off + int(self.eq_masks[i].sum()))

    def _sizes(self, x: np.ndarray) -> dict[str, tuple[float, float, float, float]]:
        """Per component of the unknowns: last full step, size without the constant part, largest coefficient, rounding
        read from its equations (``_StepScales.verdict``)."""
        eps, out = float(np.finfo(float).eps), {}
        for nm, sl in self.part_slices.items():
            if sl.stop > sl.start:
                full = float(np.abs(x[sl]).max())
                free = float(np.abs(np.where(self._mean[sl], 0.0, x[sl])).max())
                size = free if free > _CONSTANT_ROUNDING * eps * full else full
                out[nm] = (self._last_steps.get(nm, 0.0), max(size, self._guess_size.get(nm, 0.0)), full,
                           self._var_rounding.get(nm, 0.0))
        return out

    def _confirmed(self, A: np.ndarray, R: np.ndarray, x: np.ndarray, bound: float | None = None) -> bool:
        """True when the full Newton step of the iterate ``x``, with its own Jacobian, passes the step
        and rounding tests. A singular Jacobian has no step: the weak-pinning note says it."""
        s = np.linalg.svd(self._equilibrated(A), compute_uv=False)
        if s[-1] <= s[0] * A.shape[0] * np.finfo(float).eps * 10:
            self._own_step = None
            return True
        d = self._own_step = np.linalg.solve(A, -R)[:self.n_fields]
        step, at_rounding, acc, _, _ = self._step_ratio(d, x + self.damping * d)
        self._own_ratio = step
        self._step_scales.advance({nm: d[sl] for nm, sl in self.part_slices.items()}, self.damping)
        if (step <= (self.tolerance if bound is None else bound) or at_rounding) and acc <= self.tolerance:
            self._last_steps = {nm: float(np.abs(d[sl]).max(initial=0.0)) for nm, sl in self.part_slices.items()}
            return True
        return False

    def _accuracy(self, A: np.ndarray, x: np.ndarray, mu: np.ndarray, d: np.ndarray | None,
                  trend: _Trend) -> dict[str, UnknownAccuracy]:
        """The absolute error of the state per component of the unknowns, as ``NewtonSolver._accuracy``; ``d`` its full step
        (None: the Jacobian is singular, and nothing limits the error)."""
        eps, n, shrink = float(np.finfo(float).eps), self.n_fields, trend.shrink
        grow = 1 / (1 - shrink) if shrink < 1 - 1 / _FLOOR_ERROR else _FLOOR_ERROR
        parts = []
        if d is not None:
            rng, t = np.random.default_rng(_ROUNDING_SEED), eps * (np.abs(A) @ np.abs(np.concatenate([x, mu])))
            bind = self._bindings(self.unpack(x))
            plain = [self.ev.evaluate(f, bind, self.params) for f in self.F]
            for i in range(_ROUNDING_SAMPLES):
                noise = self._project([self.ev.evaluate(_rounded(f, rng), bind, self.params) - v
                                       for f, v in zip(self.F, plain, strict=True)])
                b = t * (rng.choice((-1.0, 1.0), t.size) if i else 1.0) + np.concatenate([noise, np.zeros(t.size - n)])
                parts.append(np.linalg.solve(A, b)[:n])
            parts.insert(0, d)
        grids = [self.unpack(p) for p in parts]
        out = {}
        for v, (nm, c) in [(q, piece) for q in self.problem.variables for piece in _pieces(q)]:
            sl = self.part_slices[nm]
            if sl.stop <= sl.start:
                continue
            full, free = float(np.abs(x[sl]).max()), float(np.abs(np.where(self._mean[sl], 0.0, x[sl])).max())
            big = [float(np.abs(self._to_fine(g[v.name], v)[c]).max()) for g in grids]
            rnd = _ROUNDING_FACTOR * max(big[1:]) + _STEP_ROUNDING * eps * full if big else np.inf
            far = big[0] * trend.longer if big else np.inf         # as ``NewtonSolver._accuracy``
            err = (1 if far <= rnd else grow) * far + rnd if big and np.isfinite(big).all() else np.inf
            out[nm] = UnknownAccuracy(err, self._step_scales.known(nm, err), free if free > _CONSTANT_ROUNDING * eps * full
                                      else full, big[0] if big else np.inf, rnd)
        return out

    def _judged(self, A: np.ndarray, x: np.ndarray, mu: np.ndarray,
                trend: _Trend) -> tuple[dict[str, UnknownAccuracy], str, bool]:
        """(accuracy, what to warn of, whether it is converged) of a state that passed the tests."""
        known = self._accuracy(A, x, mu, self._own_step, trend)
        self._look(x)                   # the cancellation at this state, not at the guess
        return known, *self._step_scales.verdict(self._sizes(x), known, self.tolerance, trend)

    def _settled(self, known: Mapping[str, UnknownAccuracy], x: np.ndarray, x0: np.ndarray) -> tuple[bool, bool]:
        """As ``NewtonSolver._settled``: (the last steps are within the stated rounding, the stated error is
        within tol x the way from the guess ``x0``)."""
        a = [(known[nm], float(np.abs(x[sl] - x0[sl]).max())) for nm, sl in self.part_slices.items() if nm in known]
        return all(q.step <= q.rounding for q, _ in a), all(q.error <= self.tolerance * way for q, way in a)

    def _tails(self, sol: PeriodicNLBVPSolution) -> None:
        """Warn when a direction of an unknown has too few modes, and note the check, as ``NewtonSolver`` does
        (``conatus.resolution.solution_tails``). Each unknown is divided by its own size (a power of 2), so that one in a
        small unit is judged like the others; one whose rounding hides a tail of ``SOLVE_TAIL_TOL`` is noted, not judged."""
        kept, noise = {}, []
        for v in self.problem.variables:
            a = np.asarray(sol.coeffs[v.name])
            top = float(np.abs(a).max(initial=0.0))
            rounding = max((sol.accuracy[nm].rounding for nm, _ in _pieces(v) if nm in sol.accuracy), default=0.0)
            if rounding > SOLVE_TAIL_TOL * top > 0:
                noise.append(v.name)
            elif top > 0:
                kept[v] = a / 2.0 ** math.frexp(top)[1]
        if kept:
            view = SimpleNamespace(variables=tuple(kept), domain=self.domain, problem=self.problem)
            tails = solution_tails(view, {v.name: a for v, a in kept.items()})
            tails.warn()
            if text := tails.statement():
                sol.notes.append(text)
        if noise:
            sol.notes.append("resolution check: not judged, at the rounding of the equations: " + ", ".join(noise))

    def _look(self, x: np.ndarray) -> None:
        """Set the cancellation ratios of the nonlinear terms at ``x`` (``_StepScales.look``)."""
        if self._step_scales.sums or self._step_scales.bent:
            c = self.unpack(x)
            self._step_scales.look(lambda e, fields: self.ev.evaluate(e, {**self.fixed, **fields}, self.params),
                              {v: self._to_fine(np.asarray(c[v.name]), v) for v in self.problem.variables})

    def _step_ratio(self, dx: np.ndarray, x: np.ndarray) -> tuple[float, bool, float, float, float]:
        """The Newton step test and where the step stands against the rounding of
        the stored numbers (as ``NewtonSolver._step_ratio``). Returns, over the components of the unknowns:
        the largest full correction plus eps x the largest coefficient, over the size (the
        largest coefficient without the constant part: an offset T0 is not the size of T - T0;
        the largest coefficient when the unknown is a constant up to rounding); whether every
        correction is at most ``_STEP_ROUNDING`` eps x the largest coefficient, offset included
        (nothing left to correct); the accuracy that rounding allows, eps x the largest
        coefficient over the size, and the same in absolute terms; and, for an unknown judged as a
        constant although its variation is above the rounding, eps x its largest coefficient over
        that variation (0 otherwise)."""
        eps = float(np.finfo(float).eps)
        out, at_rounding, acc, acc_abs, coarse = 0.0, True, 0.0, 0.0, 0.0
        for nm, sl in self.part_slices.items():
            if sl.stop <= sl.start:
                continue
            xs = x[sl]
            full = float(np.abs(xs).max())
            free = float(np.abs(np.where(self._mean[sl], 0.0, xs)).max())
            size = free if free > _CONSTANT_ROUNDING * eps * full else full
            # plus the spacing of the numbers that hold it (eps |x|): a step below it is lost
            # when added (T = 1e9 + theta carries theta to 1e-7 only), so it certifies nothing
            change = float(np.abs(dx[sl]).max())
            st = change + eps * full
            rho = getattr(self, "_var_rounding", {}).get(nm, 0.0)
            if full <= rho and change <= rho:
                # (review r052k_adv 2, D7): value and step at the rounding of the
                # unknown's equations (a multiplier or a field that is zero at the solution): converged
                continue
            if full > 0:
                # the step against the larger of this size and the guess's; the accuracy bound
                # uses this size
                ssz = max(size, getattr(self, "_guess_size", {}).get(nm, 0.0))
                out = max(out, st / ssz if ssz > 0 else np.inf)
                acc = max(acc, eps * full / size if size > 0 else np.inf)
                acc_abs = max(acc_abs, eps * full)
            at_rounding = at_rounding and change <= _STEP_ROUNDING * eps * full
            if free <= _CONSTANT_ROUNDING * eps * full and free > _STEP_ROUNDING * eps * full:
                # judged as a constant although it varies above the rounding: say how coarsely
                # its variation is known (an offset >= 1e13 x an O(0.1) deviation)
                coarse = max(coarse, eps * full / free)
        return out, at_rounding, acc, acc_abs, coarse

    def _drift(self, lu, d, A, R, J, G, P, x, mu) -> str:
        """The step d split into its part along the near-free mode of the bordered Jacobian (inverse
        iteration from d, ``_DRIFT_ITERATIONS`` solves with the same factors) and the rest (lot
        r052k6, as ``NewtonSolver._drift``). Returns the note when the part along the mode is most
        of the step (``_DRIFT_SHARE``), moving along it changes the residual by at most tol x each
        equation's scale, and the rest passes the step test; "" otherwise."""
        n = self.n_fields
        nd = float(np.linalg.norm(d))
        if not nd > 0:
            return ""
        nv = d / nd
        for _ in range(_DRIFT_ITERATIONS):
            nv = sla.lu_solve(lu, nv)
            nn = float(np.linalg.norm(nv))
            if not (nn > 0 and np.isfinite(nn)):
                return ""
            nv = nv / nn
        dn = np.vdot(nv, d) * nv
        ra = np.abs(A).max(axis=1)
        sigma = float(np.max(np.abs(A @ nv) / np.where(ra > 0, ra, 1.0)))
        share = float(np.linalg.norm(dn)) / nd
        self._drift_diag = {"share": share, "sigma": sigma}
        if share < _DRIFT_SHARE:
            return ""
        rd = A @ dn
        scales = self._scales(R, J, G, x, mu)
        res, scale = {}, {}
        for i, (_, _, rows) in enumerate(self.row_parts):
            if rows.stop > rows.start:
                res[i] = float(np.abs(rd[rows]).max())
                scale[i] = scales[i]
        xt = np.where(self._mean, 0.0, x)
        for j in range(len(self.phase)):
            row = np.abs(P[j])
            res[f"p{j}"] = float(abs(rd[n + j]))
            scale[f"p{j}"] = max(float(row @ np.abs(xt)), float(row.max(initial=0.0)) * float(np.abs(xt).max()))
        rel_d, _ = block_relative_residual(res, scale)
        if not rel_d <= self.tolerance:
            return ""
        dp = d - dn
        sp_, at_r, _, _, _ = self._step_ratio(dp[:n], x + dp[:n])
        if not (sp_ <= self.tolerance or at_r):
            return ""
        sa, _, _, _, _ = self._step_ratio(dn[:n], x + dn[:n])
        return (f"converged with one direction determined only weakly: the last Newton step lies along a "
                f"near-free mode of the Jacobian (moving the state along it changes the residual by "
                f"{rel_d:.1e} x the equations' terms, within tol = {self.tolerance:g}), so the state is "
                f"known along that mode only to about {sa:.1e} x the size of the unknowns (a pattern "
                f"pinned only weakly, for instance); the rest of the step ({sp_:.1e}) is within tol. "
                "The iterate before that step is returned.")

    def _scales(self, R, J, G, x, mu) -> list:
        """Scale of each component of the equations (``row_parts``) as the convergence test reads it (``_relative``)."""
        t, rho = self._row_terms(R, J, G, x, mu)
        tf, _ = self._row_terms(R, J, G, x, mu, mean_free=False)
        out = []
        for _, _, rows in self.row_parts:
            s_free, s_full = self._equation_scale(t, rho, rows), self._equation_scale(tf, rho, rows)
            out.append(max(s_free, min(s_full, float(rho[rows].max(initial=0.0)) / self.tolerance)))
        return out

    def _row_terms(self, R, J, G, x, mu, mean_free: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Per field row i: the size of the solution's own terms t_i and their rounding floor rho_i.

        t_i = (|J| |x|)_i + (|G| |mu|)_i + |F - J x - G mu|_i: the terms of the row at the iterate
        itself (the linear part, the multiplier term and the constant and nonlinear remainder).
        For a resolved state the high-mode coefficients are small, so k^4 |x_k| stays small and
        the largest t_i over an equation does not grow with N (review R1).

        rho_i = ROUNDING_FACTOR x eps x [(|J| |x|_v)_i + (|G| |mu|)_i + |F - J x - G mu|_i],
        |x|_v the largest coefficient of each variable put on every coefficient of it: the
        rounding of the transforms (~ eps ||J_i|| max|u|) that the residual of a high-mode row
        carries whatever the solution. A residual at or below rho_i is the evaluation's rounding:
        it corresponds to an error of the coefficients at their own rounding (kept the
        k^4 max|u| row terms in the SCALE of the whole equation to avoid a stall at 5e-13 > tol
        = 1e-13; that scale grew as (N/2)^4 and accepted a 30 % error at N = 256)."""
        n = self.n_fields
        lin = J @ x + (G @ mu if mu.size else 0.0)
        rem = np.abs(R[:n] - lin) + (np.abs(G) @ np.abs(mu) if mu.size else 0.0)
        xu = np.abs(x).astype(float)
        for sl in self.part_slices.values():
            if sl.stop > sl.start:
                xu[sl] = float(np.abs(x[sl]).max())
        aJ = np.abs(J)
        rho = _ROUNDING * (aJ @ xu + rem + self._written_rows)
        if mean_free and self._mean.any():
            # (r051q2_adv C2): the terms without the constant part xbar of each
            # unknown, |J| |x - xbar| + |F - J (x - xbar) - G mu| + |G| |mu|. For T = T0 + theta,
            # F = f(T - T0): r T and r T0 left a scale r T0 (1e8 at T0 = 1e9), and a 30 %-off
            # amplitude was "converged" after one step at tol = 1e-10.
            xt = np.where(self._mean, 0.0, x)
            lin = J @ xt + (G @ mu if mu.size else 0.0)
            rem = np.abs(R[:n] - lin) + (np.abs(G) @ np.abs(mu) if mu.size else 0.0)
            return aJ @ np.abs(xt) + rem, rho
        return aJ @ np.abs(x) + rem, rho

    def _written_size(self, coeffs: Mapping[str, np.ndarray]) -> np.ndarray:
        """Per row, the largest value of the nonlinear and constant terms of its component of an equation with several, as
        they are written: where the component is zero they cancel, and leave the rounding of that size. 0 elsewhere."""
        out = np.zeros(self.n_fields)
        if self._written_terms:
            bind = self._bindings(coeffs)
            size: dict[tuple, float] = {}
            for i, t in self._written_terms:
                val = np.abs(np.asarray(self.ev.evaluate(t, bind, self.params)))
                for c in _comps(t.tensorsig):
                    size[i, c] = max(size.get((i, c), 0.0), float(val[c].max(initial=0.0)))
            for i, c, rows in self.row_parts:
                out[rows] = size.get((i, c), 0.0)
        return out

    def _equation_scale(self, t, rho, rows) -> float:
        """N-independent scale of one equation: the largest of its rows' own terms above their
        rounding floor (a row whose terms are only rounding, e.g. k^4 eps max|u| at a high mode
        of a resolved state, does not set the scale)."""
        return float(np.maximum(t[rows] - rho[rows], 0.0).max(initial=0.0))

    def _relative(self, R, J, G, P, x, mu, detail: bool = False):
        """Relative residual, each equation and each phase condition against the size of its own
        terms (GPT review GL9: one scale ||J||_inf ||x||_inf for the whole system let an
        unrelated v = 1e12 accept an unsolved field after 0 iterations).

        Field rows (review R1): equation e gives max_{i in e} max(|F_i| - rho_i, 0)
        / S_e, with S_e the largest own term of its rows (``_row_terms``, ``_equation_scale``),
        which does not grow with N; rho_i the rounding floor of row i, so the k^4 rounding of the
        high-mode rows neither stalls Newton nor enters the scale. 0.5.0 to 0.5.1-dev used
        max_i (|J| |x|_v)_i, the k_max^4 max|u| term of the top-mode row: at N = 256 a
        Swift-Hohenberg guess 30 % off was "converged" at iteration 0.
        Phase rows (P x = 0): |P| |x|, and at least max_j |P_kj| times the largest coefficient of
        the field (a selector row such as 'sin1' has a single term)."""
        n = self.n_fields
        t, rho = self._row_terms(R, J, G, x, mu)
        scales = self._scales(R, J, G, x, mu)
        excess = np.maximum(np.abs(R[:n]) - rho, 0.0)
        res, scale, floor, cancel = {}, {}, [], False
        for p, (i, c, rows) in enumerate(self.row_parts):
            if rows.stop > rows.start:
                key = f"equation [{i}] {str(self.problem.equations[i])[:60]}"
                if self.problem.equations[i].lhs.rank:
                    key += f", component {c}"
                res[key] = float(excess[rows].max())
                scale[key] = scales[p]
                free = self._equation_scale(t, rho, rows)
                top = float(rho[rows].max(initial=0.0))
                if scales[p] > free:
                    floor.append(f"equation [{i}]: rounding floor {top:.1e} = {top / free if free > 0 else np.inf:.1e} "
                                 "x its terms without the constant part of the unknowns")
        for j, p in enumerate(self.phase):
            sl, _ = self.var_slices[p.field.name]
            row = np.abs(P[j])
            key = f"phase condition [{j}] on {p.field.name}"
            res[key] = float(abs(R[n + j]))
            # the field's size without its constant part ('sin1' was judged against T0)
            xs = np.where(self._mean[sl], 0.0, x[sl])
            size = float(np.abs(xs).max(initial=0.0))
            if not size > _ROUNDING * float(np.abs(x[sl]).max(initial=0.0)):
                size = float(np.abs(x[sl]).max(initial=0.0))
            xt = np.where(self._mean, 0.0, x)
            scale[key] = max(float(row @ np.abs(xt)), float(row.max(initial=0.0)) * size)
        rel, worst = block_relative_residual(res, scale)
        if not detail:
            return rel, worst
        # an offset exists when the constant part of an unknown is _CANCEL_RATIO x its variation
        # (review r052i_adv 1c: the offset text came with no offset at tol < 2e-13)
        for sl in self.part_slices.values():
            if sl.stop > sl.start:
                xs = np.abs(x[sl])
                mfree = float(np.where(self._mean[sl], 0.0, xs).max())
                cancel = cancel or float(np.where(self._mean[sl], xs, 0.0).max()) > _CANCEL_RATIO * mfree
        self._offset = cancel
        if not floor:
            note = ""
        elif cancel:
            note = (f"tolerance tol = {self.tolerance:g} is below the rounding of the constant part of "
                    "the unknowns (" + "; ".join(floor) + "): the residual cannot certify tol, so the "
                    "last Newton step must be below tol x each unknown's size and the rounding must allow "
                    "tol; if it does not, write the equations for the deviation from the constant "
                    "(theta = T - T0) or loosen tol")
        else:
            note = (f"tolerance tol = {self.tolerance:g} is below the rounding of the residual "
                    f"({_ROUNDING:.1e} x the terms of the equations: " + "; ".join(floor) + "): the last "
                    "Newton step decides; loosen tol if it does not converge")
        return rel, worst, note

    def explain(self) -> str:
        dims = ", ".join(f"{b.coord.name}: {type(b).__name__} N={b.size}, dealias {b.dealias:g} "
                         f"(grid M={b.grid_size})" for b in self.domain.bases)
        lines = [f"PeriodicNewtonSolver for NLBVP '{self.problem.name}'",
                 f"  domain: {dims}",
                 f"  unknowns: {self.n_fields} represented coefficients"
                 + (f" + {len(self.phase)} multiplier(s)" if self.phase else ""),
                 "  residual: F = LHS - RHS on the dealiased grid, projected on the N retained modes",
                 f"  Jacobian: exact Fréchet derivative of the IR, dense coupled matrix of size "
                 f"{self.size} (wavenumbers coupled by the x-dependent iterate)",
                 "  translation-invariant directions: "
                 + (", ".join(c.name for c in self.invariant) or "none")]
        for p, i in zip(self.phase, self._phase_eq, strict=True):
            lines.append(f"  {p.explain()}; multiplier term mu*d_{p.coord.name}({p.field.name}) "
                         f"in equation [{i}] (co-moving frame; mu reported, ~0 for a steady state)")
        lines.append("  convergence: every equation and phase condition against the size of its own "
                     "terms, max (|F_h| - rounding floor) / max (|J| |x| + |G| |mu| + |F_h - J x - G mu|) "
                     "over its rows (the terms of the iterate, independent of N); the floor is "
                     "1e3 eps (|J| |x|_v + ...), |x|_v the largest coefficient of each variable; "
                     "the terms are read without the constant part of each unknown (an offset "
                     "T = T0 + theta cancels); where the floor exceeds tol x those terms, the last "
                     "Newton step must also be below tol x each unknown's size; "
                     "at least one Newton correction unless the guess is at rounding")
        lines.append(f"  tolerance (largest of those ratios) = {self.tolerance:g}, damping = "
                     f"{self.damping:g} (fixed), max_iterations = {self.max_iterations}")
        return "\n".join(lines)


def _negligible_imag(a: np.ndarray) -> bool:
    """Real-layout values that came out complex only by round-off (e.g. FFT derivatives)."""
    re = float(np.abs(a.real).max(initial=0.0))
    im = float(np.abs(a.imag).max(initial=0.0))
    if im > 1e3 * np.finfo(float).eps * max(re, 1.0):
        raise OptionError(f"residual has an imaginary part {im:.1e} on a real layout (refused)",
                          fix="give real data (guess, forcing) for a real layout, or declare the problem complex")
    return True

