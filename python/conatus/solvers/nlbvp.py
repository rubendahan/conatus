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

import functools
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..discretize.compiler import _comps
from ..discretize.plan import Plan, RankError, discretize
from ..discretize.ultraspherical import held_hidden
from ..ir import expr as E
from ..ir.problem import LBVP, NLBVP, ProblemError, _terms
from ..ir.domain import Domain
from ..discretize.equation_scale import block_scale, equation_of_rows, unknown_of_cols
from ..reference.evaluate import FieldData, ReferenceEvaluator
from .._deprecation import renames
from ..tolerances import NCC_TAIL_TOL, REQUIRED, require
from .._repr import compact_repr

__all__ = ["NewtonSolver", "NewtonIteration", "NLBVPSolution", "UnknownAccuracy", "NewtonNotConverged", "pack_group",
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


from ..errors import (ConatusError, CorrectnessWarning, NewtonNotConverged, OptionError, UnderResolvedWarning,  # noqa: E402
                      warn_user)     # public classes: conatus.errors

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
#: A Newton step "does not shrink" when it is at least 1 - NEWTON_DRIFT_SLACK times the step
#: ceil(1 / damping) iterations before it (the previous one for the full step). A damped step contracts
#: by 1 - damping per iteration (1 - damping / 2 along a fold), so the steps compared are one full
#: step's worth of contraction apart. Two such steps in a row with a residual that has stopped
#: decreasing, past tol, mark a drift along a near-free mode. Both per-iteration rules failed: a fixed
#: 0.9 took every step at damping <= 0.3 for a drift (Bratu near its fold 2.7e-7 off), and
#: 1 - 0.1 damping is within the noise of a step whose residual is at rounding (4 to 25 x tol off at
#: tol <= 1e-12).
NEWTON_DRIFT_SLACK = 0.1
#: A converged NewtonSolver state warns when the tau terms could move it, along the direction the equations
#: determine least, by more than this many times the size of the unknowns. Measured: at most 4e-12
#: on 605 Bratu, Berman, cubic and Lane-Emden solves, folds and damping included, 3e-4 on resolved
#: Allen-Cahn fronts, 0.07 and more on fronts whose position came from the guess (median 1.5).
NEWTON_TRUNCATION_MOVE = 3e-3


def _one_warning(solve: Callable) -> Callable:
    """A Newton solve warns once that a coefficient cannot be judged under a large constant, not at each
    step. Said beside a stated accuracy too, which covers the rounding and not what it may hide."""
    @functools.wraps(solve)
    def run(self: Any, *args: Any, **kw: Any) -> Any:
        with held_hidden() as held:
            try:
                return solve(self, *args, **kw)
            finally:                      # also when the solve raises: this may be the cause
                if held:
                    name, text = list(held.items())[-1]
                    others = ", ".join(n for n in held if n != name)
                    warn_user(text + (f". The same holds for {others}" if others else ""), UnderResolvedWarning)
    return run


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


@dataclass(frozen=True)
class UnknownAccuracy:
    """The absolute error one unknown of a Newton solve is known to.

    ``error``: estimate, in absolute terms (largest value on the grid), of the distance to the solution of the
    discrete equations, from the last full Newton step and the rounding of the equations' terms. It is usually too large,
    not always: weakest for equations of order 3 and 4, where the true error was up to 28 times larger.
    The truncation error (too few modes) is not in it. ``length``: how far this unknown moves before the
    equations change, read from how fast Newton's steps shrank (None: too few steps, or a linear unknown).
    ``size``: its variation, the largest coefficient without the constant part. ``step``: its last full step.
    ``rounding``: the part of ``error`` that comes from the rounding."""
    error: float
    length: float | None
    size: float
    step: float
    rounding: float = 0.0

    def text(self, name: str) -> str:
        """One line for ``explain()``."""
        ln = "not measured" if self.length is None else f"{self.length:.1e}"
        return (f"{name}: error about {self.error:.1e} (absolute, discrete equations); the equations change "
                f"over {ln}, variation {self.size:.1e}, last step {self.step:.1e}")

    def explain(self) -> str:
        """The error and what it was estimated from, in one line."""
        return self.text("this unknown")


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
    #: per unknown, the absolute error it is known to (``UnknownAccuracy``); empty when no iterate passed the tests
    accuracy: dict = dc_field(default_factory=dict)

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
        lines += [f"  accuracy {a.text(n)}" for n, a in self.accuracy.items()]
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
#: a Newton step whose quadratic part is at most this fraction of it is in the quadratic regime
_CONTRACTION = 0.25
#: samples of the rounding of a solution, and the factor on the largest. Measured on 259 solves with 10
#: seeds each: the largest of 6 falls to 0.26 of its usual value (0.02 for 3, 0.43 for 12), hence 4; the true error
#: was at most 0.4 of the largest of 6
_ROUNDING_SAMPLES, _ROUNDING_FACTOR = 6, 4.0
#: the signs of the samples: a fixed seed, so the same state gives the same statement at each call
_ROUNDING_SEED = 0
#: the error left where the steps stop shrinking, over the last step (5 to 10 measured, 8 writings)
_FLOOR_ERROR = 10.0
#: an answer is held right within this many tol x the size it is compared with
_BAR = 10.0
#: a step at most this fraction of an earlier one has contracted; above it, within the stated rounding, it wanders
_HALVED = 0.5
#: a step this many times shorter than the length of the quadratic regime is well inside it
_INSIDE = 0.1
#: inverse iterations for the least determined direction of a converged state
_WEAK_ITERATIONS = 6
#: a Newton step lies along a near-free mode of the Jacobian when its component along the mode
#: found by inverse iteration is at least this fraction of it
_DRIFT_SHARE = 0.5
#: inverse iterations for that mode, from the step itself (the step is J^-1 r, one already done)
_DRIFT_ITERATIONS = 2
#: an unconverged solve whose last residual is this many times the smallest one met returns
#: the iterate with the smallest residual, not the last (never a drifted iterate)
_DRIFTED = 10.0


#: operators linear in their single argument, taken inside a sum by ``_split_sum``
_LINEAR_NODES = (E.Differentiate, E.Gradient, E.Divergence, E.Laplacian, E.Curl, E.Component, E.Conj,
                 E.Interpolate, E.Integrate)


def _split_sum(t: E.Expr, V: frozenset, alone: bool) -> list[E.Expr]:
    """The term ``t`` as the sum its factor hides: K (u'' + u - u^3) is K u'', K u and
    -K u^3, and so are -(...), 2 (...), f(x) (...) and dx(...) of a sum.

    The scale of an equation is the size of its terms; kept whole, the product is one term whose
    value is the residual itself, and an accurate solution read as a cancellation ("linearized
    terms 1.6e10 x its own terms", refused). Split only where that happens: a linear part beside a
    nonlinear one, or a term ``alone`` in its equation (taus aside). An affine expression beside
    other terms, r (T - c w), stays one term: its value is the size of the deviation it stands for."""
    d = t.degrees(V)
    if d in (frozenset({0}), frozenset({1})) or not (alone or (1 in d and d - frozenset({0, 1}))):
        return [t]
    if isinstance(t, (E.Mul, E.Dot, E.Cross)):
        dep = [i for i, a in enumerate(t.args) if a.depends_on(V)]
        if len(dep) != 1:
            return [t]                               # a product of unknowns keeps its form
        i = dep[0]
    elif isinstance(t, _LINEAR_NODES):
        i = 0
    else:
        return [t]
    arg = t.args[i]
    parts = list(arg.args) if isinstance(arg, E.Add) else _split_sum(arg, V, alone)
    if len(parts) < 2:
        return [t]
    if isinstance(t, E.Integrate) and any(p.domain is None or not all(p.domain.has(c) for c in t.coords)
                                          for p in parts):
        return [t]                                   # the integral of a constant is not integ(constant)
    out: list[E.Expr] = []
    for p in parts:
        out += _split_sum(t.rebuild([*t.args[:i], p, *t.args[i + 1:]]), V, alone)
    return out


def _equation_terms(eq, V: frozenset) -> tuple[E.Expr, ...]:
    """The terms of F = lhs - rhs, the sums behind a factor written out (``_split_sum``)."""
    terms = list(_terms(eq.lhs)) + [E.neg(t) for t in _terms(eq.rhs)]
    body = [t for t in terms if not t.is_zero() and not any(isinstance(n, E.Lift) for n in t.walk())]
    out: list[E.Expr] = []
    for t in terms:
        out += _split_sum(t, V, len(body) == 1)
    return tuple(_terms(E.add(*out)))


def _inner_sums(e: E.Expr, V: frozenset, inside: bool = False) -> list[E.Expr]:
    """The sums under a nonlinear operation in ``e``: the T - c w of (T - c w)^3. The sum of K (u'' + exp(u)) is
    the equation itself and cancels at every solution, so it says nothing of a background."""
    if not e.depends_on(V):
        return []
    out = [e] if inside and isinstance(e, E.Add) else []
    for a in e.args:
        out += _inner_sums(a, V, inside or not (isinstance(e, E.Add) or a.degrees(V) == e.degrees(V)))
    return out


_DERIVATIVES = (E.Differentiate, E.Gradient, E.Divergence, E.Laplacian, E.Curl)


def _is_deviation(e: E.Expr, V: frozenset) -> bool:
    """True for a sum like T - c w, s T - s c w or U - B, which can be the deviation of an unknown: linear in the
    unknowns, not of their derivatives, none times data. What remains of an expanded (T - c w)^3 or of T' - c w' is
    not the size of T - c w. ``_StepScales._told`` then compares the constants the unknowns are multiplied by."""
    return e.degrees(V) <= {0, 1} and not any(t.free_fields() - V for t in e.args if t.depends_on(V)) \
        and not any(isinstance(n, _DERIVATIVES) and n.depends_on(V) for n in e.walk())


def _pieces(v: E.Field) -> list[tuple[str, tuple]]:
    """(name, index of the component) of each component of the unknown ``v``, judged each on its own: with one scale
    for a vector, u_y = 1e10 hid an error of 72 % of u_x = O(1). A scalar keeps its name; so does a tensor of one component."""
    comps = _comps(v.tensorsig)
    if len(comps) == 1:
        return [(v.name, comps[0])]
    return [(f"{v.name}[{','.join(cs.coords[i].name for cs, i in zip(v.tensorsig, c, strict=True))}]", c) for c in comps]


class _Trend(NamedTuple):
    """How the step of an iterate compares with those before it."""

    #: over the one a full step's contraction before it (1 when there is none, 0 after a zero step)
    shrink: float = 0.0
    #: it is no longer shorter than those before
    wanders: bool = False
    #: long and short steps alternate, and both kinds shrink (a front moved along its nearly free mode, then corrected)
    paired: bool = False
    #: the step before over this one, when that one was longer than the one before it: a long step can follow a short one
    longer: float = 1.0


#: the first iterate: no step to compare with
_FIRST = _Trend(1.0)
#: a state judged without its steps (the candidate of a drift)
_NO_TREND = _Trend()


class _StepScales:
    """How far each unknown moves before the equations change, read from Newton's own steps.

    With T = theta + c cos 2x the size of T is c, and a step of tol x c passes every test made on T
    while theta is O(1) wrong. Near a solution |d_k+1| = |d_k|^2 / (2 l), with l the length over which
    the nonlinear terms change the Jacobian. l is that of theta, whatever the background, the factor and
    the writing of the equation (measured: 0.5 for the cubic v'' = v^3 in 8 writings, c = 0 to 1e8), so
    the stated error is compared with tol x l as well as with tol x size, and a solution above either
    is never silent. A cancellation can always be written so that no rule sees it (P = U * U as an
    unknown of its own), so ``ratio`` (terms that cancel inside one equation, where they can be seen)
    never silences anything: it selects the correction form of the step (``NewtonSolver._cancels``), the
    advice in the messages, and whether a solution that is warned of is converged (``verdict``)."""

    def __init__(self, problem, terms, V: frozenset) -> None:
        self.V = V
        self.sums: list[tuple[tuple, E.Expr | None]] = []
        seen: set = set()
        for eq, eq_terms in zip(problem.equations, terms, strict=True):
            for t in [*_terms(eq.lhs), *_terms(eq.rhs)]:
                for e in _inner_sums(t, V):
                    if e not in seen:
                        seen.add(e)
                        self.sums.append((tuple(e.args), e))
            var = [t for t in eq_terms if t.depends_on(V) and not any(isinstance(n, E.Lift) for n in t.walk())
                   and (t.degrees(V) != frozenset({1}) or t.free_fields() - V)]
            if any(t.degrees(V) - frozenset({0, 1}) for t in var):
                # term by term, products included: U (U - 2 c w) alone cancels only once differentiated
                parts = tuple(q for t in var for q in _terms(t.linearize(None, {v: v for v in V})))
                if len(parts) > 1:
                    self.sums.append((parts, None))
        #: the nonlinear terms, when an unknown in them has several components: some may enter linearly only
        self.bent = [t for eq_terms in terms for t in eq_terms if t.degrees(V) - frozenset({0, 1}) or len(t.degrees(V)) > 1]
        if all(len(_pieces(f)) == 1 for t in self.bent for f in t.free_fields() & V):
            self.bent = []
        #: the group of each component of the unknowns: those an equation, or a chain of equations, ties together
        self.group: dict[str, int] = {}
        for i, eq in enumerate(problem.equations):
            tied = {nm for f in (eq.lhs.free_fields() | eq.rhs.free_fields()) & V for nm, _ in _pieces(f)}
            joined = {self.group[nm] for nm in tied if nm in self.group}
            self.group.update({nm: i for nm in tied} | {nm: i for nm, g in self.group.items() if g in joined})
        self.reset()

    def reset(self) -> None:
        """Forget the steps and the cancellations: a new solve."""
        self._factors: dict[E.Expr, dict] = {}                    # what ``_told`` found, the parameters fixed
        self._seen: dict[tuple, dict] = {}                        # what ``_sees`` found
        self._weights: dict[E.Expr, dict] = {}    # per sum that is a deviation, what one unit of each unknown makes in it
        self.unmet = False                        # the last ``verdict`` asks for more steps
        self.linear: frozenset = frozenset()      # components of the unknowns that enter no nonlinear term
        self.length: dict[str, float] = {}
        self._read: dict[str, list[tuple[float, float]]] = {}    # (step, the l read from it)
        self._last: dict[str, np.ndarray] = {}
        self.ratio: dict[str, float] = {}
        self.where: dict[str, str] = {}
        self.deviation: dict[str, float] = {}     # the ratios of the sums that are a deviation (``_is_deviation``)
        self.guessed: dict[str, float] = {}       # size over the deviation, guessed from any sum: only warned of

    def advance(self, steps: Mapping[str, np.ndarray], damping: float) -> None:
        """One more full Newton step per unknown. After x + a d (a the damping) the next step is
        (1 - a) d + q, with q = a (2 - a) |d|^2 / (2 l) from the quadratic terms and the change of the
        Jacobian. l is read from it, and the largest kept, where |q| <= a |d| / 4: before that the
        steps are not quadratic yet, and at the rounding they no longer are."""
        for nm, d in steps.items():
            d = np.asarray(d)
            if nm in self._last:
                p = self._last[nm]
                h, q = float(np.abs(p).max(initial=0.0)), float(np.abs(d - (1 - damping) * p).max(initial=0.0))
                if h > 0 and q <= _CONTRACTION * damping * h:
                    ln = damping * (2 - damping) * h * h / (2 * q) if q > 0 else np.inf
                    self.length[nm] = max(self.length.get(nm, 0.0), ln)
                    self._read.setdefault(nm, []).append((h, ln))
            self._last[nm] = np.array(d, copy=True)

    def known(self, name: str, error: float) -> float | None:
        """l of an unknown whose error is ``error``, from its steps longer than ``_LENGTH_CLEAR`` x that error
        (steps of rounding give any l); None when there is none."""
        return max((ln for h, ln in self._read.get(name, ()) if h > _LENGTH_CLEAR * error), default=None)

    def _sees(self, parts: tuple, evaluate, state: Mapping) -> dict[tuple, frozenset]:
        """Per component of the sum of ``parts``, the components of the unknowns (``_pieces``) it depends on: each is
        changed alone at a random state. All of them where that state cannot be evaluated; none where the parts cancel at
        that state too: a sum that is zero whatever the unknowns are says nothing of their size."""
        if parts not in self._seen:
            fields = sorted({f for p in parts for f in p.free_fields()} & self.V, key=lambda f: f.name)
            every = frozenset(nm for f in fields for nm, _ in _pieces(f))
            out = {k: every for k in _comps(parts[0].tensorsig)}
            if len(every) > len(fields):
                rng = np.random.default_rng(_ROUNDING_SEED)
                base = {f: rng.uniform(0.5, 1.5, np.shape(a)) for f, a in state.items()}
                try:
                    ref, found = [np.asarray(evaluate(p, base)) for p in parts], {k: set() for k in out}
                    for f in fields:
                        for nm, c in _pieces(f):
                            a = base[f].copy()
                            a[c] *= rng.uniform(0.5, 1.5, a[c].shape)
                            for p, r in zip(parts, ref, strict=True):
                                v = np.asarray(evaluate(p, {**base, f: a}))
                                for k in out:
                                    if np.any(v[k] != r[k]):
                                        found[k].add(nm)
                    for k in out:
                        big = max(float(np.abs(r[k]).max(initial=0.0)) for r in ref)
                        if len(parts) > 1 and float(np.abs(sum(r[k] for r in ref)).max(initial=0.0)) <= _ROUNDING * big:
                            found[k] = set()
                    out = {k: frozenset(q) for k, q in found.items()}
                except ConatusError:
                    pass
            self._seen[parts] = out
        return self._seen[parts]

    def _told(self, node: E.Expr, evaluate, state: Mapping) -> dict[tuple, frozenset]:
        """The unknowns whose deviation the sum ``node`` measures: T for T - c w and for s T - s c w, U and B for
        U - B, only P for P - 2 c U + c^2 (P = U^2 an unknown): those times about the smallest constant in the sum. Per
        component of the sum, the components of the unknowns."""
        if node not in self._factors:
            size: dict[tuple, dict] = {k: {} for k in _comps(node.tensorsig)}
            if _is_deviation(node, self.V):
                for t in node.args:
                    for f in t.free_fields() & self.V:
                        for nm, c in _pieces(f):
                            one = {g: np.zeros_like(np.asarray(a)) for g, a in state.items()}
                            one[f][c] = 1
                            v = np.abs(np.asarray(evaluate(t, one)))
                            for k, q in size.items():
                                if (big := float(v[k].max(initial=0.0))) > 0:
                                    q[nm] = max(q.get(nm, 0.0), big)
            self._weights[node] = size
            self._factors[node] = {k: frozenset(nm for nm, b in q.items() if _HALVED * b <= min(q.values()))
                                   for k, q in size.items()}
        return self._factors[node]

    def look(self, evaluate, state: Mapping) -> None:
        """Set the cancellation ratios at an iterate, per component of the unknowns; ``evaluate(expr, fields)`` gives
        grid values."""
        if self.bent and not self._seen:
            seen = {nm for t in self.bent for q in self._sees((t,), evaluate, state).values() for nm in q}
            self.linear = frozenset(nm for f in self.V for nm, _ in _pieces(f)) - seen
        self.ratio, self.where, self.deviation, self.guessed = {}, {}, {}, {}
        for parts, node in self.sums:
            vals = [np.asarray(evaluate(p, state)) for p in parts]
            sees = self._sees(parts, evaluate, state)
            # (T - c w)^n written out leaves (deviation / size)^n of its terms, and its linearization at T, applied to
            # T itself, n T (T - c w)^(n - 1): one power less (``parts`` without a node)
            deg = max((max(p.degrees(self.V)) for p in parts), default=1)
            power = max(deg if node is not None else deg - 1, 1)
            single = node is not None and deg <= 1
            told = self._told(node, evaluate, state) if single else sees
            for k, mine in sees.items():
                one = [v[k] for v in vals]
                total = float(np.abs(sum(one)).max(initial=0.0))
                big = max(float(np.abs(v - np.mean(v)).max(initial=0.0)) for v in one)
                if not big > 0:
                    continue
                c = big / total if total > 0 else np.inf
                whole = single and told[k] == mine
                for nm in mine:
                    if whole and c > self.deviation.get(nm, _CANCEL_RATIO):
                        self.deviation[nm] = c
                    if nm in told[k] and np.isfinite(c) and c > _CANCEL_RATIO:
                        self.guessed[nm] = max(self.guessed.get(nm, 1.0), c ** (1 / power))
                    if c > self.ratio.get(nm, _CANCEL_RATIO):
                        self.ratio[nm] = c
                        self.where[nm] = str(node) if node is not None else " + ".join(str(p) for p in parts)

    def verdict(self, state: Mapping[str, tuple[float, float, float, float]],
                accuracy: Mapping[str, UnknownAccuracy], tol: float, trend: _Trend = _NO_TREND,
                weak: bool = False) -> tuple[str, bool]:
        """(what to warn of, "" when tol is met; whether the state is still converged).

        Never "" when the stated error is above tol x min(size, l, what remains of the unknown after the
        cancellation seen in the equations). The stated error is an estimate, often above the true
        error, so a state that passed the tests on the size stays converged, and the error is said, except when: the equations show a hidden deviation
        and the last step or the rounding of the stored numbers is above tol x its size, or the error as large as it; the error is as large as l;
        the steps never shrank (in both, nothing says that a solution is near); l was not measured and the error is
        above ``_BAR`` x tol x the largest value of the unknown, background included; l was not measured and terms
        cancel in a way that does not show the size of the deviation (written out by hand). With l measured the
        steps did contract (a fold at a tol near the rounding), and a state held only weakly along one
        direction (``weak``, accepted by ``_drift``) says so in its own note.

        A step within the stated rounding is noise, not a correction still to be made: it is held to ``_BAR`` x tol
        instead of tol, as is the rounding of the stored numbers (``_STEP_ROUNDING`` eps x the largest coefficient).
        Once it wanders it is the difference of two iterates about equally far from the solution, so half of it is the
        error. Steps that shrink two by two (``_Trend.paired``) did shrink.

        An unknown whose steps show no l (a background carried as an unknown hardly moves) is judged twice. Whether the
        iteration goes on (``unmet``) and whether the state is converged are decided with the shortest l of the whole
        problem, the strictest. What is said is decided with the l it can share (``_lent``): the shortest one can belong
        to another equation, in another unit. The second never adds a warning."""
        own = {nm: np.inf if nm in self.linear else accuracy[nm].length for nm in state}
        shortest = min((q for q in own.values() if q is not None and q > 0), default=None)
        strict = {nm: shortest if q is None else q for nm, q in own.items()}
        first, failed, lost = self._judge(state, accuracy, tol, trend, weak, own, strict)
        self.unmet = bool(first)
        lent = self._lent(own, {nm: q[1] for nm, q in state.items()})
        said = first if lent == strict else self._judge(state, accuracy, tol, trend, weak, own, lent, failed, lost)[0]
        return "; ".join(text for nm, text in said.items() if nm in first), not failed

    def _lent(self, own: Mapping[str, float | None], size: Mapping[str, float]) -> dict[str, float | None]:
        """l of each unknown, borrowed where its own steps show none. From an unknown in the same deviation (U - B, s U -
        s B): the change of the sum is the same, so its l times the ratio of their factors. Else from the unknowns tied to
        it by the equations (``group``): l over the size, the only comparison between two units. Else None."""
        out = dict(own)
        sums = [q for w in self._weights.values() for q in w.values()]
        for _ in own:                             # U - B and B - C: as many turns as there are unknowns
            for q in sums:
                lend = [out[m] * q[m] for m in q if out.get(m) is not None and out[m] > 0]
                for nm in q:
                    if nm in own and own[nm] is None and lend:
                        ln = min(lend) / q[nm]
                        out[nm] = ln if out[nm] is None else min(out[nm], ln)
        for nm in own:
            if out[nm] is None:
                out[nm] = min((own[m] / size[m] * size[nm] for m in own if own[m] is not None and own[m] > 0 and size[m] > 0
                               and size[nm] > 0 and self.group.get(m, m) == self.group.get(nm, nm)), default=None)
        return out

    def _judge(self, state: Mapping[str, tuple[float, float, float, float]], accuracy: Mapping[str, UnknownAccuracy],
               tol: float, trend: _Trend, weak: bool, own: Mapping[str, float | None], lengths: Mapping[str, float | None],
               failed: frozenset = frozenset(), lost: frozenset | None = None) -> tuple[dict[str, str], frozenset, frozenset]:
        """The rules of ``verdict`` with l = ``lengths``: (what to warn of per unknown, the unknowns for which the state is
        not converged, those for which nothing says that a solution is near). ``failed`` and ``lost``: the same, already
        decided; the text then follows them."""
        out: dict[str, str] = {}
        bad, far = set(), set()
        for nm, (step, size, full, rho) in state.items():
            a, hint = accuracy[nm], ""
            if full <= rho and step <= rho:
                continue
            length = lengths[nm]
            hidden = nm in self.deviation
            left = size / self.deviation[nm] if hidden else size      # the size of the deviation
            scale = min(left, np.inf if length is None else length)
            if nm not in failed and hidden and left <= _LENGTH_CLEAR * a.error and length is not None and a.error <= tol * min(size, length):
                # what remains may be zero, or a small deviation wrong by its own size: right for the equations, whose
                # length l is met, and said
                out[nm] = (f"what remains of {nm} once {self.where[nm][:60]} is formed ({left:.1e}) is not much larger than "
                           f"its error ({a.error:.1e}): whether it is zero cannot be judged")
                continue
            # l not measured: fine for a guess that is the solution, not for a deviation that cancels out of sight
            unseen = length is None and (nm in self.where or step > _ROUNDING * size)
            # a deviation that cannot be sized: silent only when the error is small for the size its sums suggest
            guess = size / self.guessed.get(nm, 1.0)
            small = hidden or a.error <= _BAR * tol * guess
            if nm not in failed and not unseen and small and a.error <= tol * scale:
                continue
            if nm in self.where:
                hint = f"; terms of {self.where[nm][:60]} cancel: write the equations for the deviation from what cancels"
            # what the error is compared with, for the reader
            against = f"the deviation of {nm} from what cancels with it is of size {left:.1e}" if hidden else \
                f"what the terms that cancel leave suggests a deviation of {nm} of size about {guess:.1e}" if guess < size else \
                f"{nm} is of size {size:.1e}" + (", but terms with it cancel and the size of what they leave is not known"
                                                 if nm in self.where else "")
            if length is None:
                against += f"; too few steps shrank to tell what change of {nm} alters the equations"
            elif length < (left if hidden else guess):
                against += f"; a change of {nm} by {length:.1e} already alters the equations" + (
                    "" if own[nm] is not None else " (read from the unknowns it is tied to: its own steps do not show it)")
            if not np.isfinite(a.error):
                out[nm] = f"the Jacobian is singular at the last iterate: nothing limits the error of {nm}{hint}"
                bad.add(nm)
                continue
            # its own l: the one borrowed from another unknown does not judge a large decoupled one
            astray = a.error >= own[nm] if own[nm] is not None else \
                trend.shrink >= 1 - 1 / _FLOOR_ERROR and a.step > a.rounding and not trend.paired
            # the tests of the unknown with the size of its deviation: the last step, and the rounding of the stored
            # numbers; and nothing is known of a deviation smaller than its stated error
            error = a.step + a.rounding if trend.paired else a.error
            beyond = own[nm] is None and not weak and error > _BAR * tol * full
            last = a.step if a.step > a.rounding else a.step * (_HALVED if trend.wanders else 1) / _BAR
            # terms cancel, by how much of the unknown is not seen, and no step shows l: no scale to judge the error on
            blind = nm in self.where and not small and length is None
            if astray or beyond or blind or (hidden and (
                    max(last, _STEP_ROUNDING * _EPS * full / _BAR) > tol * left or a.error >= left)):
                bad.add(nm)
            if astray or blind if lost is None else nm in lost:
                far.add(nm)
            out[nm] = (f"{nm} is known to about {a.error:.1e} in absolute terms (last step and rounding of the equations), more "
                       f"than tol = {tol:g} asks for (the accuracy reached is {a.error / least if (least := min(scale, guess)) > 0 else np.inf:.1e} x "
                       f"what it is compared with): {against}"
                       + ("; nothing says that a solution is near" if nm in far else "") + hint)
        return out, frozenset(bad), frozenset(far)

    @staticmethod
    def owed(state: Mapping[str, tuple[float, float, float, float]], accuracy: Mapping[str, UnknownAccuracy],
             tol: float) -> str:
        """What a converged solution must be warned of, whatever accepted it: the unknowns of the nonlinear terms whose
        stated error is above tol x their size; "" when there is none. An unknown that is zero, known to the
        rounding of its equations, has no size to compare with."""
        zero = _FLOOR_ERROR * _ROUNDING_FACTOR
        return "; ".join(
            f"{nm} is known to about {accuracy[nm].error:.1e} in absolute terms, more than tol = {tol:g} asks for (its size is "
            f"{size:.1e})" for nm, (_, size, full, rho) in state.items()
            if nm in accuracy and not (accuracy[nm].error <= tol * size or (full <= rho and accuracy[nm].error <= zero * rho)))

    def refused(self, names, accuracy: Mapping[str, UnknownAccuracy], unsure: str, good: bool, k: int) -> tuple[str, bool]:
        """The verdict (``verdict``) of an iterate returned only because the Jacobian of a later one, iterate k, was
        refused: not converged unless every unknown of the nonlinear terms has shown its l."""
        if not good or all(accuracy[nm].length is not None for nm in names if nm in accuracy and nm not in self.linear):
            return unsure, good
        why = (f"the Jacobian of iterate k = {k} was refused, the iterate returned is an earlier one that passed the "
               "tests, and too few steps shrank to tell over what length the equations change: nothing says that a "
               "solution is near")
        return f"{why}; {unsure}" if unsure else why, False

    def vanishes(self, names) -> bool:
        """True when what the equations see of every unknown is zero to its rounding (T = c w in an equation for
        T - c w): the state is the solution, and no step can improve it."""
        return bool(names) and all(self.ratio.get(nm, 0.0) >= 1 / (_CONSTANT_ROUNDING * _EPS) for nm in names)

    @staticmethod
    def unseen(state: Mapping[str, tuple[float, float, float, float]]) -> dict[str, UnknownAccuracy]:
        """The statement of a state that ``vanishes``: the rounding of the terms that cancel."""
        out = {}
        for nm, (_, size, full, _) in state.items():
            e = _CONSTANT_ROUNDING * _EPS * full
            out[nm] = UnknownAccuracy(e, None, size, 0.0, e)
        return out

    def at_noise(self, name: str, step: float) -> bool:
        """True when a step that no longer shrinks can be blamed on rounding: Newton had contracted
        quadratically and the step is far inside the length where it does. Past a fold (no solution)
        the steps wander at O(1) and never do."""
        return step <= _INSIDE * self.length.get(name, 0.0)


def _rounded(e: E.Expr, rng: np.random.Generator) -> E.Expr:
    """``e`` with every term of every sum in it multiplied by 1 +- eps, signs from ``rng``: evaluated
    beside ``e``, the difference is one sample of the rounding of the equation as it is written. The
    matrix alone does not show it: 3 k^2 w^2 U - 3 k w U^2 has a Jacobian of O(1) and terms of size c^3."""
    if not e.args or isinstance(e, E.Lift):
        return e
    args = [_rounded(a, rng) for a in e.args]
    if isinstance(e, E.Add):
        args = [E.mul(1 + _EPS * float(rng.choice((-1.0, 1.0))), a) for a in args]
    elif all(a is b for a, b in zip(args, e.args, strict=True)):
        return e
    return e.rebuild(args)


#: what a converged state whose deviation is zero to rounding says
_VANISHED = ("the state equals what it is compared with in the equations, to the rounding of the terms that cancel: a "
             "deviation below that rounding is not seen")


def _trend(step: float, steps: list[float], window: int) -> _Trend:
    """The trend of ``step`` after ``steps``; a full step's contraction takes ``window`` damped ones."""
    if len(steps) < window:
        return _FIRST
    shrink = step / steps[-window] if steps[-window] > 0 else 0.0
    paired = len(steps) >= 3 * window and steps[-window] <= _HALVED * min(step, steps[-3 * window]) \
        and step <= _HALVED * steps[-2 * window]
    before = steps[-window]
    longer = before / step if step > 0 and len(steps) >= 2 * window and step <= _HALVED * before \
        and steps[-2 * window] <= _HALVED * before else 1.0
    return _Trend(shrink, shrink > _HALVED, paired, longer)


def _real_if(a: np.ndarray, like: np.ndarray) -> np.ndarray:
    """``a`` in the number type of the state ``like`` (the parts of a real state are real)."""
    return a if np.iscomplexobj(like) else np.real(a)


def _row_scaled_residual(L, res: np.ndarray, x: np.ndarray, b: np.ndarray,
                         mean: np.ndarray | None = None):
    """(|res|, |A| |x| + |b|, the same terms without the constant part) row by row, each row
    in units of its own largest coefficient; ``res`` is the residual A x - b.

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
    r = np.abs(res) / rn
    t = (abs(L) @ np.abs(x) + np.abs(b)) / rn
    if mean is None or not np.any(mean):
        return r, t, t
    xbar = np.where(mean, x, 0)
    tf = (abs(L) @ np.abs(x - xbar) + np.abs(b - L @ xbar)) / rn
    return r, t, np.minimum(tf, t)


def _stalled_text(steps: Mapping[str, float], scales: _StepScales, tol: float) -> str:
    """Why the steps stopped shrinking above tol, when rounding is the reason ("" otherwise)."""
    bad = [nm for nm in scales.ratio if scales.at_noise(nm, steps.get(nm, np.inf))]
    if not bad:
        return ""
    nm = max(bad, key=lambda n: steps[n])
    return (f"the Newton steps stopped shrinking at {steps[nm]:.1e} in {nm} (absolute): that is the accuracy reached, and "
            f"tol = {tol:g} is out of reach, because the terms of {scales.where[nm][:60]} cancel to 1/{scales.ratio[nm]:.0e} of "
            "their size or less and leave their rounding; write the equations for the deviation from what cancels, "
            "or loosen tol")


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


#: iterates in a row whose own Newton step, with their own Jacobian, passes before "converged"
_CONFIRMING_STEPS = 1
#: Newton steps taken at most, once tol is met, to bring the stated error below tol x the way from the guess
_EXTRA_STEPS = 3
#: a step this many times longer than the stated error is a real one, from which l can be read
_LENGTH_CLEAR = 100.0


class _ScaledFactors:
    """Sparse LU of a group's Jacobian A on the block-scaled matrix D_r A D_c (``block_scale``: one
    power of two per equation and per unknown), so that the pivots, hence the rounding of a step,
    do not depend on a factor of an equation or on a unit: with K = 1e12 before the
    cubic equation u'' = 2 u^3 the steps of the unscaled factors stayed at 1e-7."""

    def __init__(self, A, gm) -> None:
        s = block_scale(A, equation_of_rows(gm, A.shape[0]), unknown_of_cols(gm, A.shape[1]))
        self.dr, self.dc = (np.ones(A.shape[0]), np.ones(A.shape[1])) if s is None else s
        self.lu = spla.splu(sp.csc_matrix(sp.diags(self.dr) @ A @ sp.diags(self.dc)))

    def solve(self, b: np.ndarray) -> np.ndarray:
        """A^-1 b."""
        return self.dc * self.lu.solve(self.dr * b)

    def iterate(self, v: np.ndarray) -> np.ndarray:
        """One inverse iteration of the scaled matrix on a vector of the unknowns: the near-free
        mode it finds is the same whatever multiplies an equation (A^-1 v with rows K = 1e12
        answers to the boundary rows alone)."""
        return self.dc * self.lu.solve(v / self.dc)


class NewtonSolver:
    """Newton for an NLBVP. The tolerance ``tol`` is required; damping and iteration budget have declared defaults.

    ``tol`` is relative: the residual to the terms of each equation, and the last Newton step to the size of each
    unknown and to the length over which the equations change. What a converged solution guarantees is
    absolute: ``solution.accuracy[name].error`` estimates the distance of each unknown to the solution of the
    discrete equations (``UnknownAccuracy`` says where it is weakest). A small deviation carried by a large unknown (T = theta + 1e6 w) is known to that
    absolute error, not to tol of itself. When the error is more than tol asks for, a ``CorrectnessWarning``
    gives it.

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
        terms = [_equation_terms(eq, V) for eq in problem.equations]
        # the unknowns of the terms that are not linear, the sums behind a factor written out
        # (in K (lap(p) + u^2) = 0 the unknown p is linear, with K as without)
        held = {f for ts in terms for t in ts if t.degrees(V) - frozenset({0, 1}) or len(t.degrees(V)) > 1
                for f in t.free_fields() & V}
        self.nonlinear = tuple(v for v in problem.variables if v in held)
        self._step_scales = _StepScales(problem, terms, V)
        self.base = {v: E.Field(f"U_{v.name}", v.domain, v.tensorsig, v.dtype)
                     for v in self.nonlinear}
        #: (unknown, name, index) of each component of the nonlinear unknowns, and (equation, index) of each of the equations
        self.pieces = [(v, nm, c) for v in self.nonlinear for nm, c in _pieces(v)]
        self.eq_parts = [(i, c) for i, eq in enumerate(problem.equations) for c in _comps(eq.lhs.tensorsig)]
        self._part = {q: p for p, q in enumerate(self.eq_parts)}
        around = dict(self.base)
        self.newton = LBVP(problem.variables, name=f"Newton step of {problem.name}")
        # the same system with the linearized nonlinear terms multiplied by a parameter set to 0
        # and only the constant terms on the right (review r052i_adv 1a): its matrix
        # is the linear terms alone and its right-hand side the constant terms, so the residual
        # r = A x - b splits into the linear terms, the nonlinear terms t(U) themselves and the
        # constants, and each equation is judged against those, not against the linearization
        # t'(U) U, which a background U = c z + u makes c times too large
        off = E.Parameter(_SPLIT_PARAM, 0.0)
        # per equation, -(its nonlinear and constant terms) at U: the correction form of the step
        # (D05H-5, ``_cancels``)
        self._value_rhs: list[E.Expr] = []
        # the same with the constants, term by term: what the rounding of the equation is sampled on
        self._written: list[E.Expr] = []
        #: for an equation with several components, its nonlinear and constant terms one by one: their size, per component
        self._written_terms: dict[int, list[E.Expr]] = {}
        self._split = LBVP(problem.variables, name=f"linear terms of {problem.name}")
        self._split_cache: dict | None = None
        self.linear_terms = 0
        self.nonlinear_terms = 0
        for eq, eq_terms in zip(problem.equations, terms, strict=True):
            lhs_parts, rhs_parts, lin_only, const_only, values = [], [], [], [], []
            for t in eq_terms:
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
                    values.append(t.substitute(self.base))
                else:
                    rhs_parts.append(E.neg(t))
                    const_only.append(E.neg(t))
            lhs = E.add(*lhs_parts) if lhs_parts else None
            if lhs is None or lhs.is_zero():
                raise ProblemError(f"equation '{eq}' has a vanishing Jacobian row")
            rhs = E.add(*rhs_parts) if rhs_parts else 0
            self.newton.add_equation((lhs, rhs))
            self._written.append(E.add(*values, *(E.neg(t) for t in const_only)) if values or const_only else E.as_expr(0))
            if eq.lhs.rank:
                self._written_terms[len(self._written) - 1] = [t for t in (*values, *const_only) if not t.is_zero()]
            self._value_rhs.append(E.neg(E.add(*values)) if values else E.as_expr(0))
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

    @_one_warning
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
        start, extra = coeffs, 0
        iterations: list[NewtonIteration] = []
        converged = False
        plan = probe
        floor_note, step_ok, prev_step, stalls = "", False, None, 0
        rounding_note, coarse_note, stuck = "", "", 0
        self._last_steps: dict[str, float] = {}
        confirmed = 0
        unsure, accuracy, good, held_weakly = "", {}, True, ""
        best = candidate = held = fallback = None
        steps: list[float] = []
        window = math.ceil(1.0 / self.damping)      # iterations of one full step's contraction
        self._step_scales.reset()
        acc = acc_abs = coarse = step = reach = 0.0
        # offset-free size of each nonlinear unknown in the guess: the step test's size is never
        # below it, so an unknown that converges to 0 (trivial state) can pass the step test
        self._guess_size = {nm: self._free_size(v, np.asarray(coeffs[v.name])[c]) for v, nm, c in self.pieces}
        refused = None
        for k in range(self.max_iterations + 1):
            try:
                plan, ncc = self._checked_plan(coeffs, k, iterations)
            except RankError:
                if held is None and fallback is None:
                    raise
                refused = k
                break                  # an iterate passed before this one was refused: it is the answer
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
            reach = acc
            if k == 0:
                ok = rel <= min(self.tolerance, _ROUNDING) and not floor
            else:
                ok = rel <= self.tolerance and step_ok and reach <= self.tolerance
            ahead = None
            if ok and k == 0:
                # the residual of a guess on a background is at the rounding of the background: its step tells
                new = {n: a.copy() for n, a in coeffs.items()}
                raw_step = self._step(plan, targets, new)
                self._advance(coeffs, new)
                ahead = (new, raw_step, self._step_ratio(coeffs, new))
                ok = ahead[2][1] or ahead[2][0] <= _ROUNDING
                passed = self._judged(plan, coeffs, _FIRST)
                if self._step_scales.vanishes([nm for _, nm, _ in self.pieces]):
                    ok, passed = True, (self._step_scales.unseen(self._sizes(coeffs)), _VANISHED, True)
                ok = ok and passed[2]
            elif ok:
                # the step that passed was taken with the previous Jacobian; the one
                # of this iterate can be 1e4 times softer along a weak direction. Its own step decides
                new = {n: a.copy() for n, a in coeffs.items()}
                raw_step = self._step(plan, targets, new)
                self._advance(coeffs, new)
                ahead = (new, raw_step, self._step_ratio(coeffs, new))
                ok = (ahead[2][1] or (ahead[2][0] <= self.tolerance and not (floor and self._cancel))) \
                    and ahead[2][2] <= self.tolerance
                if not ok:
                    # it passed the tests on the size; kept with its own step, for the case where none passes this one
                    # (near a fold at a tol close to the rounding). Its error is only worked out if it is returned
                    if fallback is None or ahead[2][0] < fallback[-1]:
                        fallback = (coeffs, self._last_groups, self._last_steps, _trend(ahead[2][0], steps, window), ahead[2][0])
                confirmed = confirmed + 1 if ok else 0
                ok = ok and confirmed >= _CONFIRMING_STEPS
                if ok:
                    # go on while the steps shrink (quadratically: one or two more), then say it
                    passed = self._judged(plan, coeffs, _trend(ahead[2][0], steps, window))
                    rounded, near = self._settled(passed[0], coeffs, start)
                    # the stated rounding is often too large: below it a step may still be a real one, so with tol
                    # out of reach only the steps themselves end the iteration
                    ok = k == self.max_iterations or (not self._step_scales.unmet and (rounded or near or extra >= _EXTRA_STEPS)) \
                        or (len(steps) >= window and ahead[2][0] >= (1 - NEWTON_DRIFT_SLACK) * steps[-window])
                    held = None if ok else (coeffs, *passed, ahead[2][0])
                    extra += not ok and not self._step_scales.unmet
            else:
                confirmed = 0
            if held is not None and confirmed == 0:
                # an iterate passed and the solver went on for more; this one no longer passes. Its step tells
                # rounding (about as small: the iterate that passed is the answer) from a solution further away
                if ahead is None:
                    new = {n: a.copy() for n, a in coeffs.items()}
                    raw_step = self._step(plan, targets, new)
                    self._advance(coeffs, new)
                    ahead = (new, raw_step, self._step_ratio(coeffs, new))
                if ahead[2][0] <= _FLOOR_ERROR * held[4]:
                    coeffs, accuracy, unsure, good, _ = held
                    converged = good
                    break
                if fallback is None or held[-1] < fallback[-1]:
                    fallback = held
                held = None
            if ok:
                accuracy, unsure, good = passed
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
                        f"at most {_STEP_ROUNDING:g} eps x the largest coefficient of each unknown, and the "
                        f"accuracy that rounding allows, {reach:.1e} x each unknown's size without its "
                        f"constant part ({acc_abs:.1e} in absolute terms), is within tol = {self.tolerance:g}")
                break
            if k == self.max_iterations:
                break
            if ahead is None:
                new = {n: a.copy() for n, a in coeffs.items()}
                ahead = (new, self._step(plan, targets, new), None)
                self._advance(coeffs, new)
                ahead = (*ahead[:2], self._step_ratio(coeffs, new))
            new, iterations[-1].step = ahead[:2]
            step, at_rounding, acc, acc_abs, coarse = ahead[2]
            step_prev = steps[-window] if len(steps) >= window else None
            steps.append(step)
            reach = acc
            # a step at the rounding of the stored numbers leaves nothing
            # to correct; it passes the step test, and the accuracy bound then decides
            # under a floor set by terms that cancel (offset, background) the size of an unknown
            # need not be the size the equations see (U = c z + u: c), so only a step at the
            # rounding passes there (review r052i_adv 1a: c = 1e9, tol 1e-6 "converged" 2.4e-5 off
            # with steps below tol x c)
            step_ok = at_rounding or (step <= self.tolerance and not (floor and self._cancel))
            grows = (step_prev is not None and not step_ok
                     and step >= (1 - NEWTON_DRIFT_SLACK) * step_prev)
            if candidate is not None:
                if grows and rel >= candidate[2]:
                    # the step after the candidate does not shrink either and the residual has
                    # stopped decreasing: a drift, not progress (a damped or fold step lowers it;
                    # no slack here: with one, Bratu at lambda_c (1 - 1e-8), damping 0.05, tol
                    # 1e-13 stopped 4.1e-12 off instead of 1e-13)
                    coeffs, rounding_note, _, accuracy, unsure, good = candidate
                    converged, held_weakly = good, rounding_note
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
                    known = self._accuracy(plan, coeffs, _FIRST)
                    candidate = (coeffs, drift, rel, known,
                                 *self._step_scales.verdict(self._sizes(coeffs), known, self.tolerance, weak=True))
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
                    f"absolute terms), above tol = {self.tolerance:g}; pass "
                    f"tol >= {got:.1e}" + (", or write the equations for the deviation from the offset or "
                                          "background (u = U - c)" if self._cancel or self._step_scales.ratio else ""))
                break
            # at the offset floor, above the rounding: two steps in a row that do not shrink are
            # a stall (a damped step shrinks by 1 - damping < 1, so it never stalls here)
            # (only at the floor of terms that cancel: a tol below the rounding of the residual leaves the steps
            # of a near-fold wandering about tol, and the next one can pass)
            at_floor = bool(floor) and self._cancel and rel <= self.tolerance
            stalls = stalls + 1 if (at_floor and not at_rounding and prev_step is not None
                                     and step >= prev_step) else 0
            if stalls >= 2:
                rounding_note = _stalled_text(self._last_steps, self._step_scales, self.tolerance)
                break
            prev_step = step if at_floor and not at_rounding else None
        if not converged and held is not None:
            # the steps stopped shrinking while the iterates still passed
            coeffs, accuracy, unsure, good, _ = held
            converged, rounding_note = good, ""
        elif not converged and good and fallback is not None:
            # the checks below read the plan and the scales of the state returned, not of the last iterate
            coeffs = fallback[0]
            plan, ncc = self._plan(coeffs)
            _, _, _, eq_scale, _ = self._residuals(plan, ncc, coeffs, dtype)
            if isinstance(fallback[3], _Trend):           # not judged yet
                self._last_groups, self._last_steps = fallback[1:3]
                accuracy, unsure, good = self._judged(plan, coeffs, fallback[3])
            else:
                accuracy, unsure, good = fallback[1:4]
            converged, rounding_note = good, ""
        if refused is not None and converged:
            unsure, good = self._step_scales.refused([nm for _, nm, _ in self.pieces], accuracy, unsure, good, refused)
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
        sol.accuracy = accuracy
        if converged:
            unsure = unsure or self._step_scales.owed(self._sizes(coeffs), accuracy, self.tolerance)
            if unsure:
                sol.notes.append(unsure)
                warnings.warn(CorrectnessWarning("; ".join(q for q in (f"NewtonSolver: converged, but {unsure}", held_weakly) if q)),
                              stacklevel=2)
            move, where = self._truncation_move(plan, coeffs, eq_scale)
            if move > NEWTON_TRUNCATION_MOVE:
                far = ("the position along " + where + " is not determined" if move > 1 else
                       f"the truncation error does not exclude a move of up to {move:.1e} x the size of the "
                       f"unknowns along {where}")
                text = (f"at this resolution {far}; the position may come from the initial guess. Compare with a larger "
                        "N; if it still depends on the guess, impose a symmetry or a condition that fixes the position")
                sol.notes.append(text)
                warnings.warn(CorrectnessWarning(f"NewtonSolver: converged, but {text}"), stacklevel=2)
        got = None
        if not converged and iterations:
            # the accuracy reached, for the warning of a returned iterate
            last = iterations[-1].rel_residual
            got = max(reach, step if k > 0 else 0.0, last if np.isfinite(last) else np.inf)
        self._conclude(sol, converged, plan, coeffs, guess0, require_convergence, rounding_note, got)
        return sol

    def _advance(self, old: Mapping[str, np.ndarray], new: Mapping[str, np.ndarray]) -> None:
        """Hand the full Newton step old -> new to the step scales (``_StepScales``)."""
        d = {nm: (np.asarray(new[v.name])[c] - np.asarray(old[v.name])[c]) / self.damping for v, nm, c in self.pieces}
        self._last_steps = {nm: float(np.abs(a).max(initial=0.0)) for nm, a in d.items()}
        self._step_scales.advance(d, self.damping)

    def _sizes(self, coeffs: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float, float, float]]:
        """Per component of the nonlinear unknowns: last full step, size without the constant part, largest coefficient,
        rounding read from its equations (``_StepScales.verdict``)."""
        out = {}
        for v, nm, c in self.pieces:
            a = np.asarray(coeffs[v.name])[c]
            if a.size:
                full, free = float(np.abs(a).max()), self._free_size(v, a)
                size = free if free > _CONSTANT_ROUNDING * _EPS * full else full
                out[nm] = (self._last_steps.get(nm, 0.0), max(size, self._guess_size.get(nm, 0.0)), full,
                           self._var_rounding.get(nm, 0.0))
        return out

    def _accuracy(self, plan: Plan, coeffs: Mapping[str, np.ndarray], trend: _Trend) -> dict[str, UnknownAccuracy]:
        """The absolute error of the state ``coeffs`` per unknown, component by component (``UnknownAccuracy``), from the step taken at
        it (``_last_groups``) and its rounding.

        The step d is the distance to the solution when the next is much shorter: d / (1 - shrink), with
        shrink (``trend``) its ratio to the step before, and at most ``_FLOOR_ERROR`` d, the factor used where the
        steps no longer shrink. Where long and short steps alternate, d is the longer of the last two. A rounding that repeats itself from one iterate to the next does not show
        in d: it is measured by solving with the factors for eps x the terms of each row (|A| |x|, and those of
        the linear part before they cancel in A), with random signs, plus a sample of the rounding of the
        nonlinear and constant terms as they are written (``_rounded``)."""
        eps, shrink = _EPS, trend.shrink
        grow = 1 / (1 - shrink) if shrink < 1 - 1 / _FLOOR_ERROR else _FLOOR_ERROR
        zero = {v.name: np.zeros_like(np.asarray(coeffs[v.name])) for v in self.problem.variables}
        dtype = np.result_type(*(a.dtype for a in zero.values()), *(X.dtype for *_, X in self._last_groups))
        parts = [{n: a.astype(dtype) for n, a in zero.items()} for _ in range(1 + _ROUNDING_SAMPLES)]
        rng = np.random.default_rng(_ROUNDING_SEED)
        eqs = [(eq, e) for eq, e in zip(plan.problem.equations, self._written, strict=True)]
        plain = [None if e.is_zero() else plan._eval_grid(e, eq.domain, self._gdata) for eq, e in eqs]
        noise = [[np.zeros(plan._grid_shape(eq.domain, eq.rhs.tensorsig)) if v is None else plan._to_coeffs(
            plan._eval_grid(_rounded(e, rng), eq.domain, self._gdata) - v, eq.domain, eq.rhs.rank)
            for (eq, e), v in zip(eqs, plain, strict=True)] for _ in parts[1:]]
        for (g, gm, lu, x, X), t in zip(self._last_groups, self._row_sizes, strict=True):
            _unpack(plan, g, X - x, parts[0])
            for i, p in enumerate(parts[1:]):
                sign = rng.choice((-1.0, 1.0), t.size) if i else 1.0     # the first without a sign: nothing averages
                _unpack(plan, g, lu.solve(eps * t * sign + plan._group_rhs(g, noise[i], gm)).astype(dtype), p)
        out = {}
        for v in self.problem.variables:
            whole = np.asarray(coeffs[v.name])
            if not whole.size:
                continue
            grids = [np.abs(plan.to_grid(v.name, _real_if(p[v.name], whole))) for p in parts]
            for nm, c in _pieces(v):
                a, big = whole[c], [float(q[c].max()) for q in grids]
                full, free = float(np.abs(a).max()), self._free_size(v, a)
                rnd = _ROUNDING_FACTOR * max(big[1:]) + _STEP_ROUNDING * eps * full
                # a step within the rounding is noise, and noise does not have to shrink
                far = big[0] * trend.longer
                err = (1 if far <= rnd else grow) * far + rnd if np.isfinite(big).all() else np.inf
                out[nm] = UnknownAccuracy(err, self._step_scales.known(nm, err),
                                          free if free > _CONSTANT_ROUNDING * eps * full else full, big[0], rnd)
        return out

    def _judged(self, plan: Plan, coeffs: Mapping[str, np.ndarray],
                trend: _Trend) -> tuple[dict[str, UnknownAccuracy], str, bool]:
        """(accuracy, what to warn of, whether it is converged) of a state that passed the tests."""
        known = self._accuracy(plan, coeffs, trend)
        return known, *self._step_scales.verdict(self._sizes(coeffs), known, self.tolerance, trend)

    def _settled(self, known: Mapping[str, UnknownAccuracy], coeffs: Mapping[str, np.ndarray],
                 start: Mapping[str, np.ndarray]) -> tuple[bool, bool]:
        """(the last steps are within the stated rounding, the stated error is within tol x the way from the
        guess), over the nonlinear unknowns. The second only decides when to stop: a deviation hidden by a
        large background shows in no size, but Newton moved by about as much."""
        a = [(known[nm], float(np.abs(np.asarray(coeffs[v.name])[c] - np.asarray(start[v.name])[c]).max(initial=0.0)))
             for v, nm, c in self.pieces if nm in known]
        return all(q.step <= q.rounding for q, _ in a), all(q.error <= self.tolerance * way for q, way in a)

    def _look(self, plan: Plan, coeffs: Mapping[str, np.ndarray]) -> None:
        """Set the cancellation ratios of the nonlinear terms at ``coeffs`` (``_StepScales.look``)."""
        if not (self._step_scales.sums or self._step_scales.bent):
            return
        data = {f: plan._as_grid(f, d) for f, d in self.fixed.items()}

        def evaluate(e, fields):
            dom = plan.domain
            for x in e.walk():
                dom = Domain.union(dom, x.domain)
            return ReferenceEvaluator(dom).evaluate(e, {**data, **fields}, self.params)
        self._step_scales.look(evaluate, {v: plan.to_grid(v.name, np.asarray(coeffs[v.name])) for v in self.problem.variables})

    def _step_ratio(self, old: Mapping[str, np.ndarray],
                    new: Mapping[str, np.ndarray]) -> tuple[float, bool, float, float, float]:
        """The Newton step test and where the step stands against the rounding of
        the stored numbers. Returns, over the components of the nonlinear unknowns:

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
        for v, nm, c in self.pieces:
            a, b = np.asarray(new[v.name])[c], np.asarray(old[v.name])[c]
            if not a.size:
                continue
            full, fr = float(np.abs(a).max()), self._free_size(v, a)
            size = fr if fr > _CONSTANT_ROUNDING * _EPS * full else full
            change = float(np.abs(a - b).max()) / self.damping
            st = change + _EPS * full
            rho = getattr(self, "_var_rounding", {}).get(nm, 0.0)
            if full <= rho and change <= rho:
                # (review r052k_adv 2, D7): an unknown whose value and step are both at
                # the rounding of its equations (a multiplier or a field that is zero at the
                # solution) is converged; its own zero size is no scale (step / size ~ 1 forever)
                continue
            if full > 0:
                # the step against the larger of this size and the guess's (an unknown that
                # converges to 0 has no size of its own); the accuracy bound uses this size
                ssz = max(size, getattr(self, "_guess_size", {}).get(nm, 0.0))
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
        """Largest coefficient of ``a`` (the unknown ``v``, or one component of it) without its constant part."""
        a = np.asarray(a)
        if not a.size:
            return 0.0
        free = np.array(a, copy=True)
        if v.domain is not None and v.domain.bases:
            free[(..., *(0,) * len(v.domain.coordsys.coords))] = 0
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

    def _cancels(self, plan: Plan, coeffs: Mapping[str, np.ndarray]) -> bool:
        """True when a nonlinear unknown carries an offset (its constant part more than
        ``_CANCEL_RATIO`` x its variation, itself above rounding) or its nonlinear terms cancel (a background, ``_StepScales``).

        The step is then computed as a correction, F'(U) d = -F(U), with F the terms as written.
        F'(U) X = F'(U) U - F(U) is the same system, but holds the offset c twice: in the matrix,
        whose coefficients are cut at rounding, and in the products of the right-hand side, which
        are not. What is cut comes back multiplied by c: the rounding of an iterate grew 8 times
        per iteration at c = 1e6 and 1e4 times at c = 1e9, until its coefficient was refused as
        unresolved (d05h cheb_cubic_robin). Without such a cancellation the step is unchanged."""
        for v, _, c in self.pieces:
            a = np.asarray(coeffs[v.name])[c]
            if v.domain is None or not v.domain.bases or not a.size:
                continue
            free = self._free_size(v, a)
            const = float(np.abs(a[(0,) * a.ndim]))
            if const > _CANCEL_RATIO * free and free > _CONSTANT_ROUNDING * _EPS * const:
                return True
        return bool(self._step_scales.ratio)

    def _residuals(self, plan: Plan, ncc: dict, coeffs: Mapping[str, np.ndarray], dtype):
        """(overflow, raw max |A x - b|, residual and scale per component of each equation (``eq_parts``), targets) at
        the iterate; targets are the (group, matrices, b, x, correction) to step (b = -F for a
        correction, ``_cancels``); overflow stops at the first group whose A x or b is not finite. Also sets ``self._floor`` (the floor note)."""
        gdata = {f: plan._as_grid(f, d) for f, d in ncc.items()}
        rhs = plan._rhs_coeffs(gdata)
        raw = 0.0
        eq_res: dict[int, float] = {}
        eq_scale: dict[int, float] = {}
        eq_free: dict[int, float] = {}
        targets = []
        self._floor = ""
        self._gdata, self._row_sizes = gdata, []             # for the rounding of the state (``_accuracy``)
        self._look(plan, coeffs)
        # rounding of each unknown read from its equations: _ROUNDING x the
        # smallest, over the equations it enters, of the equation's whole terms over its largest
        # coefficient there;
        # a value and a step below it are the rounding of the equations, not a size
        self._var_rounding: dict[str, float] = {}
        var_terms: dict = {}
        # a component that is zero has terms of rounding only; what cancels in its equation says how large that is
        written: dict[int, float] = {}
        for i, ts in self._written_terms.items():
            for t in ts:
                val = np.abs(plan._eval_grid(t, plan.problem.equations[i].domain, gdata))
                for c in _comps(plan.problem.equations[i].lhs.tensorsig):
                    written[self._part[i, c]] = max(written.get(self._part[i, c], 0.0), float(val[c].max(initial=0.0)))
        in_rows: dict[int, float] = {}
        largest = {}                               # size of each component, as in ``_step_ratio``
        for v in plan.variables:
            for nm, c in _pieces(v):
                a = np.asarray(coeffs[v.name])[c]
                full, free = float(np.abs(a).max(initial=0.0)), self._free_size(v, a)
                largest[nm] = free if free > _CONSTANT_ROUNDING * _EPS * full else full
        parts = self._split_parts(plan, ncc)
        value_rhs = None
        if parts is not None and self._cancels(plan, coeffs):
            value_rhs = [plan._to_coeffs(plan._eval_grid(e, eq.domain, gdata), eq.domain, eq.rhs.rank)
                         if not e.is_zero() else np.zeros(plan._grid_shape(eq.domain, eq.rhs.tensorsig))
                         for eq, e in zip(plan.problem.equations, self._value_rhs, strict=True)]
        for gi, g in enumerate(plan.groups):
            gm = plan._assemble(g)
            if gm.L.shape[0] == 0:
                continue
            b = plan._group_rhs(g, rhs, gm)
            x = _pack(plan, g, coeffs, np.result_type(b, gm.L.dtype, dtype))
            Ax = gm.L @ x
            if not (np.all(np.isfinite(Ax)) and np.all(np.isfinite(b))):
                return True, raw, eq_res, eq_scale, targets
            res, correction = Ax - b, False
            if value_rhs is not None and parts[gi][0].shape == gm.L.shape:
                Ll, bc = parts[gi]                   # F = (linear terms) + (nonlinear terms) - (constants)
                res = Ll @ x - plan._group_rhs(g, value_rhs, gm) - (0 if bc is None else bc)
                correction = True
            r, t, tf = _row_scaled_residual(gm.L, res, x, b, _mean_entries(plan, g, x.size))
            raw = max(raw, float(np.max(np.abs(res))))
            aL = abs(gm.L).tocsc() if sp.issparse(gm.L) else np.abs(gm.L)
            rnl = np.asarray(aL.max(axis=1).todense()).ravel() if sp.issparse(aL) else aL.max(axis=1)
            eqs = self._row_parts(gm)
            for v, vl in zip(plan.variables, plan.var_layouts(g), strict=True):
                if not vl.size:
                    continue
                for ci, (nm, _) in enumerate(_pieces(v)):
                    blk = aL[:, vl.offset + ci * vl.block:vl.offset + (ci + 1) * vl.block]
                    cm = np.asarray(blk.max(axis=1).todense()).ravel() if sp.issparse(blk) else blk.max(axis=1)
                    own = blk @ np.abs(x[vl.offset + ci * vl.block:vl.offset + (ci + 1) * vl.block])
                    for e in np.unique(eqs[cm > 0]):
                        m = eqs == e
                        if plan.problem.equations[self.eq_parts[e][0]].lhs.rank:
                            # u_y linear in y: its equation holds the rounding of its zero coefficients only
                            in_rows[int(e)] = max(in_rows.get(int(e), 0.0), float(np.max(cm[m] / rnl[m])) * largest[nm])
                        if nm != v.name and int(e) not in written and np.all(t[m] * rnl[m] - own[m] <= _ROUNDING * own[m]):
                            continue             # u_y = 0 at a wall: no term but the component itself, nothing to compare it with
                        tc = var_terms.setdefault((nm, int(e)), [written.get(int(e), 0.0), 0.0])
                        tc[0] = max(tc[0], float(np.max(t[m] * rnl[m])))
                        tc[1] = max(tc[1], float(np.max(cm[m])))
            for e in np.unique(eqs):
                m = eqs == e
                eq_res[int(e)] = max(eq_res.get(int(e), 0.0), float(np.max(r[m])))
                eq_scale[int(e)] = max(eq_scale.get(int(e), 0.0), float(np.max(t[m])))
                eq_free[int(e)] = max(eq_free.get(int(e), 0.0), float(np.max(tf[m])))
                if int(e) in written:
                    in_rows[int(e)] = max(in_rows.get(int(e), 0.0), written[int(e)] / float(np.max(rnl[m])))
            targets.append((g, gm, -res if correction else b, x, correction))
            sizes = abs(gm.L) @ np.abs(x)
            if parts is not None and parts[gi][0].shape == gm.L.shape:
                sizes = sizes + abs(parts[gi][0]) @ np.abs(x) + (0 if parts[gi][1] is None else np.abs(parts[gi][1]))
            self._row_sizes.append(sizes)
        # the scale of each equation: its linearized terms without the constant part of the unknowns
        #, never below the rounding of its whole terms over tol (a residual there is
        # rounding: the step test and the accuracy bound then decide). What a background hides in
        # that scale the residual cannot certify: the steps do (``_StepScales``
        # read the own terms of the equation here, which depend on how it is written).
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
            s_ = max(free, min(full, _ROUNDING * full / self.tolerance))
            if s_ > free:
                ratio = full / free if free > 0 else np.inf
                cancel = cancel or ratio > _CANCEL_RATIO
                floor.append(f"{self._eq_name(e)[:40]}: rounding floor {_ROUNDING * full:.1e} = "
                             f"{_ROUNDING * full / free if free > 0 else np.inf:.1e} x its own terms"
                             + (f" (its linearized terms are {ratio:.1e} x those)" if ratio > _CANCEL_RATIO else ""))
            size = in_rows.get(e, 0.0)
            eq_scale[e] = max(s_, min(size, _ROUNDING * size / self.tolerance))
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
        for g, gm, b, x, correction in targets:
            A = gm.L.tocsc()
            if np.iscomplexobj(b) and not np.iscomplexobj(A.data):
                A = A.astype(complex)
            lu = _ScaledFactors(A, gm)
            X = x + lu.solve(b) if correction else lu.solve(b)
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
                nvec = lu.iterate(nvec)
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
            eqs = self._row_parts(gm)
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

    def _truncation_move(self, plan: Plan, coeffs: Mapping[str, np.ndarray],
                         eq_scale: Mapping[int, float]) -> tuple[float, str]:
        """How far the terms the truncated equations leave out could move the state along its least
        determined direction, in units of the size of the unknowns, and that direction in
        words. The tau terms of a converged state are the residual its resolution cannot remove; a
        unit move along the weakest direction of the Jacobian (inverse iteration with the factors of
        the last step) changes the residual by g; the bound is tau / g. A front held by
        exponentially small wall forces is pinned by the truncation long before it is resolved: the
        discrete equations have true solutions anywhere, and the residual, the step and the rounding all
        pass. It is a bound, not an error: 1e-12 on a resolved problem, folds included."""
        taus = {f.name for eq in self.problem.equations for t in (eq.lhs, eq.rhs) for n in t.walk()
                if isinstance(n, E.Lift) for f in n.free_fields()} - {v.name for v in self.nonlinear}
        size = {v.name: self._free_size(v, np.asarray(coeffs[v.name])) or float(np.abs(coeffs[v.name]).max(initial=0.0))
                for v in self.nonlinear if np.size(coeffs[v.name])}
        worst, where = 0.0, ""
        for g, gm, lu, x, X in self._last_groups:
            xt = np.zeros_like(x)
            for v, vl in zip(plan.variables, plan.var_layouts(g), strict=True):
                # a tau at the rounding of its equations is no truncation (``_accuracy`` holds the rounding)
                for ci, (nm, _) in enumerate(_pieces(v) if v.name in taus else ()):
                    own = slice(vl.offset + ci * vl.block, vl.offset + (ci + 1) * vl.block)
                    if np.abs(X[own]).max(initial=0.0) > self._var_rounding.get(nm, 0.0):
                        xt[own] = X[own]
            if not np.any(xt):
                continue
            rn = np.asarray(abs(gm.L).max(axis=1).todense()).ravel() if sp.issparse(gm.L) else np.abs(gm.L).max(axis=1)
            rn = np.where(rn > 0, rn, 1.0)
            eqs = self._row_parts(gm)

            def rel(y, L=gm.L, rn=rn, eqs=eqs):
                rd = np.abs(L @ y) / rn
                return block_relative_residual({int(e): float(rd[eqs == e].max()) for e in np.unique(eqs)}, eq_scale)[0]
            weak = None
            for w in (X - x, np.random.default_rng(0).standard_normal(x.size)):
                grow = 0.0
                for _ in range(_WEAK_ITERATIONS):
                    nw = float(np.linalg.norm(w))
                    if not (nw > 0 and np.isfinite(nw)):
                        break
                    w = lu.iterate(w / nw)
                    grow = float(np.linalg.norm(w))
                if np.isfinite(grow) and grow > 0 and (weak is None or grow > weak[0]):
                    weak = (grow, w / grow)
            if weak is None:
                continue
            part = {n: np.zeros_like(np.asarray(coeffs[n]), dtype=np.result_type(coeffs[n], weak[1])) for n in coeffs}
            _unpack(plan, g, weak[1], part)
            moved = {n: float(np.abs(part[n]).max(initial=0.0)) / s for n, s in size.items() if s > 0}
            unit = max(moved.values(), default=0.0)
            if not unit > 0:
                continue
            gain = rel(weak[1] / unit)
            move = rel(xt) / gain if gain > 0 else np.inf
            if move > worst:
                nm = max(moved, key=lambda n: moved[n])
                worst, where = move, f"the direction the equations determine least (mostly {nm})"
        return worst, where

    def _conclude(self, sol: NLBVPSolution, converged: bool, plan: Plan,
                  coeffs: Mapping[str, np.ndarray], guess0: float,
                  require_convergence: bool, rounding_note: str = "",
                  got: float | None = None) -> None:
        """Notes of a converged solution (trivial state, tails); refusal of a non-converged one
        unless the caller asked for the last iterate."""
        if converged:
            self._trivial_note(sol, guess0)
            from ..discretize.plan import solution_statement
            tails = solution_statement(plan, coeffs, tol=self.tol, problem=self.problem).statement()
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

    def _row_parts(self, gm) -> np.ndarray:
        """The component of the equations (index in ``eq_parts``) of each row of a group."""
        return np.fromiter((self._part[row[0], tuple(row[1])] for row in gm.rows), dtype=int, count=len(gm.rows))

    def _eq_name(self, p: int) -> str:
        """The equation of ``eq_parts[p]``, as written (for the iteration table)."""
        return f"equation [{self.eq_parts[p][0]}] {str(self.problem.equations[self.eq_parts[p][0]])[:60]}"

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
                 "  convergence: for every equation, max |F_h| / max (|A| |x| + |b|) over its rows "
                 "(rows in their own unit, the constant part of the unknowns out); and the full Newton "
                 "step of the returned state below tol x each unknown's size without its constant part "
                 "(or at the rounding of the stored numbers); and eps x each unknown's largest coefficient "
                 "within tol of that size. The steps go on until they are also below tol x the length over "
                 "which they show the equations to change; where they stop above it, the solution comes "
                 "back with a warning. What is guaranteed is the absolute error of each unknown, "
                 "solution.accuracy, for the discrete equations. At iteration 0 only a residual and a step at "
                 "1e3 eps are accepted",
                 f"  tolerance (largest of those ratios) = {self.tolerance:g}, "
                 f"damping = {self.damping:g} (fixed), "
                 f"max_iterations = {self.max_iterations}",
                 "  linear-only unknowns (taus...) start at 0: Newton solves for them exactly",
                 "  Newton system per iteration:"]
        lines += ["    " + s for s in self.newton.explain().splitlines()]
        return "\n".join(lines)
