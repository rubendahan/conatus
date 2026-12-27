"""Parametric pencils: assemble once, evaluate L(p), M(p) for any parameter values.

When a Parameter enters the equations as a Laurent polynomial (p, p**2, 1/p, 1/(a*Re), ...),
the discrete matrices are Laurent polynomials in it:

    L(p) = sum_e (p/p0)^e C_e ,   M(p) = sum_e (p/p0)^e D_e .

The exponent set of each parameter is read off the IR (``laurent_exponents``).
The coefficient matrices are recovered from plans built at the roots of unity
p = p0 exp(2 i pi k/m) (a discrete Fourier transform, perfectly conditioned), then checked
against a directly assembled plan at an independent real point: the reconstruction error is
reported and a mismatch is refused. A coefficient entry is discarded only when it is at
rounding level for that entry (``ENTRY_DROP_TOL`` times its largest modulus over the sample
plans); the discarded entries are counted, and an evaluation where their largest possible
contribution exceeds ``RECON_TOL`` of the pencil is refused (otherwise a
whole coefficient matrix 1e-14 times the largest entry of the pencil would be deleted as
"identically zero", and the eigenvalue 1e-14 r would read 0 at r = 1e14). A parameter entering
non-polynomially is refused with a message (rebuild the plan per value instead).

``ParametricEVP`` then evaluates spectra, tracks one eigenpair by bordered Newton, and gives
exact matrix derivatives d/dp for sensitivities. ``critical`` finds a neutral parameter value
(growth = 0) and optionally minimizes it over other parameters (Re_c, alpha_c).
"""
from __future__ import annotations

import itertools
import math
import numbers
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from typing import Any

import numpy as np
import scipy.linalg as sl
import scipy.optimize as so

from .._deprecation import renames
from ..discretize.divergence_tau import frozen
from ..discretize.layout import GroupItem
from ..discretize.param_keys import judge_interfaces, problem_parameter_names
from ..discretize.wall_value import judge_again, not_judged
from ..discretize.plan import discretize
from ..errors import ConvergenceError, OptionError, ParameterError, RankError, SpectralError, did_you_mean
from ..ir import expr as E
from ..ir.problem import EVP, ProblemError
from ..tolerances import NCC_TAIL_TOL, REQUIRED, require
from .evp import EVPResult, drift_ratios, solve_dense
from .plan_evp import pencil_rank

__all__ = ["laurent_exponents", "ParametricEVP", "TrackedMode", "CriticalPoint", "critical"]

RECON_TOL = 1e-10
#: Relative step of the central difference of the divergence tau's coefficient in a parameter (its term is
#: of the size of the truncation error, so the 1e-10 of this difference is far below rounding).
TAU_STEP = 1e-5
#: A Laurent coefficient entry is discarded when its modulus is at most this times the largest
#: modulus of the same matrix entry over the sample plans (rounding of the DFT). The threshold is
#: per entry, not a global amplitude threshold.
ENTRY_DROP_TOL = 1e-13
#: Largest relative change of an exact derivative allowed from the discarded entries.
DERIVATIVE_TOL = 1e-8
# Declared defaults (listed in conatus.tolerances.DECLARED, shown by explain()):
TRACK_TOL = 1e-13               # bordered-Newton stop |d sigma| <= TRACK_TOL max(|sigma|, 1): at the
                                # attainable floor, the residual of the tracked pair is returned
TRACK_MAX_ITERATIONS = 30       # iteration cap of track(): reaching it raises ConvergenceError
MULTIPLICITY_TOL = 1e-8         # singular values <= this x scale: multiple eigenvalue (declared note)
#: track(): a bordered-Newton correction (of the eigenvalue, or of the vector relative to its
#: size) larger than TRACK_CONTRACTION_MAX times the previous one means the iteration does not
#: contract from its start: the start is outside the convergence region of the mode it was given,
#: and the converged pair may lie on another branch (CorrectnessWarning and note).
#: (18/12/2026): Orr-Sommerfeld Re = 1e4, alpha 0.5 -> 1.5 converged to 0.36105-0.09307i, the
#: branch is at 0.25059-0.03281i, with an empty note. Measured on 22 jumps of that pencil (alpha
#: steps 0.01 to 1.5): the 3 jumps to another branch reach a ratio 1.45 to 3.7; 16 of the 19 that
#: stay on the branch stay below 0.8, the other three (1.09, 1.8 and 7.6, after 8 to 19 wandering
#: iterations, alpha 1 -> 1.6, 1.8, 2.0) are warned although their result is right.
#: Ratios are judged only while both corrections are above TRACK_JUMP_FLOOR x the stop
#: (TRACK_TOL relative): near the stop, rounding sets the ratio.
TRACK_CONTRACTION_MAX = 1.0
TRACK_JUMP_FLOOR = 1e3
#: track(): in every field (column group of an unknown, component; taus excluded) that carries the
#: mode, the converged eigenvector must overlap the start vector, |x0_f^H x_f| / (|x0_f| |x_f|), by
#: at least TRACK_OVERLAP_MIN (and so must the sum of these terms over the fields, divided by
#: their number, which sees the fields' relative phase turn); below it the mode may belong to another
#: branch: the step is subdivided (step halving), or warned when its start values are unknown.
#: Each field is normalised by its own norm, so a change of unit of a field does not move it
#: (main's decision, review g53: an overlap over all unknowns is unit-dependent). Alone it misses
#: a contracting jump whose eigenfunction barely turns (Orr-Sommerfeld Re 1e4, N 64, alpha 1 -> 1.8
#: from 0.936352-0.063252i: 0.959 in v, steps along a branch 0.911 and above); step halving
#: catches that one by its eigenvalue.
TRACK_OVERLAP_MIN = 0.8
#: ... a field carries the mode when its norm, in the units that balance the pencil
#: (evp.unit_column_factors, exact units), is at least TRACK_FIELD_SHARE times the largest field's,
#: in the start and in the converged vector: a field at rounding level has no direction to compare.
TRACK_FIELD_SHARE = 1e-6
#: track() step halving (review g53, main's decision): the eigenvalue of one step and of two half
#: steps must agree within TRACK_HALVING_TOL x (|sigma_start| + |sigma_step - sigma_start|), else
#: the interval is halved again, at most TRACK_HALVING_DEPTH levels (2**depth steps). The reference
#: scales with the eigenvalue, so neither a field unit nor the time unit moves the verdict (review
#: g53 pass 2: a floor of 1 switched halving off when sigma ~ 1e-6, and 3 jumps went silent).
TRACK_HALVING_TOL = 1e-7
TRACK_HALVING_DEPTH = 6
#: At unchanged parameters (least_stable(), and the modes critical() computes afresh) the refined pair is
#: returned only when its residual (largest over the equations, each relative to the norm of its row times the
#: largest unknown, every unknown in its own unit) is not above that of the pair it started from, or is below TRACK_RESIDUAL_FLOOR x eps, where rounding
#: orders the two. Measured on 2298 refinements: with 100 the start is kept in none of 160 ordinary ones
#: and in every one that the refinement spoiled (1e-6 to 50 times the eigenvalue); 1e4 missed one of those.
#: Limit: a pair followed to other parameter values is not compared with anything. With rates far below 1 in
#: the time unit, critical() ended on such a pair in 1 of 394 thresholds (0.012 % off, verified=True).
TRACK_RESIDUAL_FLOOR = 100.0
# parameter values of the vectors a pencil returned, kept for step halving (oldest dropped first)
_ORIGINS_KEPT = 4096


def _vector_key(x: np.ndarray) -> bytes:
    """Digest of a vector's entries (the key of its recorded parameter values)."""
    import hashlib
    return hashlib.blake2b(np.ascontiguousarray(x, dtype=complex).tobytes(),
                           digest_size=16).digest()


def _check_start(start: Any, end: Mapping[str, Any]) -> None:
    """Refuse a ``start=`` of track() that is not a mapping of finite numbers covering ``end``."""
    from ..errors import InputTypeError, ParameterError
    if not isinstance(start, Mapping):
        raise InputTypeError(f"track(start=...): {type(start).__name__} given, a mapping of the "
                             "parameter values of (sigma, x) expected",
                             fix="start={" + ", ".join(f"{k!r}: ..." for k in end) + "}")
    missing = [k for k in end if k not in start]
    if missing:
        raise ParameterError(f"track(start=...): no value for {missing}",
                             why="the step is checked by halving between the start and the new "
                                 "values of every parameter",
                             fix="give every parameter of the pencil in start")
    bad = [k for k in end if isinstance(start[k], bool) or not isinstance(start[k], numbers.Number)
           or not np.isfinite(complex(start[k]))]
    if bad:
        raise InputTypeError(f"track(start=...): the values of {bad} are not finite numbers "
                             f"({', '.join(repr(start[k]) for k in bad)})",
                             fix="pass the parameter values as numbers")


def _halving_start(start: Mapping[str, Any] | None, end: Mapping[str, Any]) -> dict | None:
    """The start values for step halving, or None: unknown, other parameters, not numbers, or
    the same values."""
    if not isinstance(start, Mapping) or not set(end) <= set(start):
        return None
    if not all(isinstance(start[k], numbers.Number) and isinstance(end[k], numbers.Number)
               for k in end):
        return None
    if all(start[k] == end[k] for k in end):
        return None
    return {k: start[k] for k in end}


def _fmt_values(v: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} = {v[k]:.6g}" if isinstance(v[k], numbers.Real) else f"{k} = {v[k]}"
                     for k in v)
PATH_TOL = 1e-6                 # deformed contour: the mode found again within this (relative)
PATH_SEPARATION = 0.05          # ... or within this fraction of its distance to the next eigenvalue
PATH_DRIFT = 1e-2               # ... and never beyond this (relative to the spectrum's median modulus)
MODE_SWITCH_TOL = 1e-8          # critical(): another mode more unstable by more than this: refused
CRITICAL_MAX_ITERATIONS = 50    # critical(): cap of the Newton polish of the neutral parameter
BRACKET_SCAN_POINTS = 8         # critical(): interior points scanned to name sub-brackets of a refused bracket
OVER_EDGE_FRACTION = 1e-6       # critical(over=): a minimum this close (x width) to an end of over is at the edge
OVER_SCAN_POINTS = 9            # critical(over=): points of the over interval scanned before the local refinements


def laurent_exponents(x: E.Expr, p: E.Parameter) -> frozenset[int] | None:
    """Exponents of ``p`` in ``x`` seen as a Laurent polynomial in p; None if it is not one."""
    if isinstance(x, E.Parameter):
        return frozenset({1}) if x == p else frozenset({0})
    if not x.args:
        return frozenset({0})
    kids = [laurent_exponents(a, p) for a in x.args]
    if any(k is None for k in kids):
        return None
    if isinstance(x, E.Add):
        return frozenset().union(*kids)
    if isinstance(x, E.Power):
        (b,) = kids
        if b == frozenset({0}):
            return b
        e = x.exponent
        if not (isinstance(e, numbers.Integral) or (isinstance(e, float) and e.is_integer())):
            return None
        e = int(e)
        if e < 0:
            if len(b) != 1:
                return None          # 1/(p + 1) is not a Laurent polynomial in p
            return frozenset({next(iter(b)) * e})
        out = frozenset({0})
        for _ in range(e):
            out = frozenset(i + j for i in out for j in b)
        return out
    if isinstance(x, E.UnaryFunction):          # exp(p), sin(p)...: not a Laurent polynomial
        return kids[0] if kids[0] == frozenset({0}) else None
    if isinstance(x, E.Conj) and kids[0] != frozenset({0}) and np.iscomplexobj(np.zeros(1, p.dtype)):
        return None
    # products and multilinear operators: Minkowski sum; unary linear operators: the child's set
    out = frozenset({0})
    for k in kids:
        out = frozenset(i + j for i in out for j in k)
    return out


@dataclass
class TrackedMode:
    """One eigenpair (L + sigma M) x = 0 followed by bordered Newton; y is the left vector."""

    sigma: complex
    x: np.ndarray
    y: np.ndarray | None
    residual: float
    iterations: int
    values: dict
    note: str = ""
    # resolution of the mode: its spectral tail (None: not
    # measured: least_stable() with a drift test, no tau, spurious='none') and the warning sentence above
    # conatus.tolerances.UNRESOLVED_TAIL_TOL ("" otherwise)
    tail: float | None = None
    unresolved_note: str = ""
    # (right basis X, left basis Y) of the eigenspace when the eigenvalue is multiple (column 0 of
    # X is x); None for a simple eigenvalue. ParametricEVP.sensitivity reads the branch slopes
    # from it (GPT numerical review GL6)
    eigenspace: tuple | None = dc_field(default=None, repr=False, compare=False)
    # |d sigma| of the last bordered-Newton step (the accuracy track() can claim; step halving)
    last_correction: float = dc_field(default=0.0, repr=False, compare=False)

    def __repr__(self) -> str:
        vals = ", ".join(f"{k}={float(np.real(v)):.10g}" for k, v in self.values.items())
        return (f"TrackedMode(sigma={self.sigma:.10g} at {vals}, residual {self.residual:.1e}, "
                f"{self.x.size} coefficients"
                + (", UNDER-RESOLVED" if self.unresolved_note else "") + ")")

    def explain(self) -> str:
        return (f"TrackedMode sigma = {self.sigma:.12e} at {self.values}: residual {self.residual:.1e} "
                f"after {self.iterations} bordered-Newton iterations"
                + ("" if self.y is None else "; left vector available (sensitivities)")
                + ("" if self.tail is None else f"; spectral tail {self.tail:.1e}")
                + (f"\n  WARNING: {self.unresolved_note}" if self.unresolved_note else "")
                + (f"\n  {self.note}" if self.note else ""))


def _field_overlap(x0: np.ndarray, x: np.ndarray, groups: np.ndarray, factors: np.ndarray,
                   fields: np.ndarray) -> float:
    """Overlap of two eigenvectors that does not depend on the unit of a field: the smaller of
    (1) the least |x0_f^H x_f| / (|x0_f| |x_f|) over the fields f (column groups among the
    ``fields`` columns) that carry the mode in both vectors (TRACK_FIELD_SHARE of the largest
    field, in the balanced units ``factors``), and (2) |sum_f x0_f^H x_f / (|x0_f| |x_f|)| / (number
    of those fields), each field normalised by its own norm: (2) also sees the relative phase of the
    fields turn. 1 when no field qualifies."""
    ids = np.unique(groups[fields])
    if not ids.size:
        return 1.0

    def share(v):
        nb = np.array([np.linalg.norm(factors[fields & (groups == g)] * v[fields & (groups == g)])
                       for g in ids])
        return nb / nb.max() if nb.max() > 0 else nb
    carry = (share(x0) >= TRACK_FIELD_SHARE) & (share(x) >= TRACK_FIELD_SHARE)
    if not carry.any():
        return 1.0
    terms = []
    for g in ids[carry]:
        sel = fields & (groups == g)
        a, b = x0[sel], x[sel]
        terms.append(np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    terms = np.asarray(terms)
    return float(min(np.abs(terms).min(), abs(terms.sum()) / terms.size))


def _track_jump_note(corrections: list[tuple[float, float]], tol: float, size: float,
                     start: complex, end: complex, overlap: float = 1.0) -> str:
    """The sentence of a possible branch jump of track(), "" when Newton contracted from the start
    and the converged vector overlaps the start vector by at least TRACK_OVERLAP_MIN.

    ``corrections``: (|d sigma|, |d x| / |x|) of each step. Newton started inside the convergence
    region of the mode it was given reduces its corrections at every step (quadratically near the
    end). A correction larger than TRACK_CONTRACTION_MAX times the previous one, while both are
    above the rounding band (TRACK_JUMP_FLOOR x tol, relative to ``size`` for sigma), means the
    start was outside that region: the iteration wandered and the pair it converged to may belong
    to another branch."""
    worst = 0.0
    for (s0, x0), (s1, x1) in zip(corrections[:-1], corrections[1:], strict=True):
        if s0 > TRACK_JUMP_FLOOR * tol * size and s1 > TRACK_JUMP_FLOOR * tol * size:
            worst = max(worst, s1 / s0)
        if x0 > TRACK_JUMP_FLOOR * tol and x1 > TRACK_JUMP_FLOOR * tol:
            worst = max(worst, x1 / x0)
    why = []
    if worst > TRACK_CONTRACTION_MAX:
        why.append(f"the bordered Newton did not contract from the start (a correction "
                   f"{worst:.2g} x the previous one, above TRACK_CONTRACTION_MAX = "
                   f"{TRACK_CONTRACTION_MAX:g})")
    if not overlap >= TRACK_OVERLAP_MIN:                  # NaN counts as a jump
        why.append(f"the converged eigenvector overlaps the start vector by {overlap:.2f} "
                   f"(|x0^H x| / (|x0| |x|) field by field, each field normalised by its own "
                   f"norm, below TRACK_OVERLAP_MIN = {TRACK_OVERLAP_MIN:g})")
    if not why:
        return ""
    return ("possible branch jump: " + " and ".join(why) + f"; sigma moved from {start:.6g} to "
            f"{end:.6g} in {len(corrections)} iterations, so the converged mode may belong to "
            "another branch; track in smaller parameter steps from the last converged mode")


GROWTH = {"real": lambda s: s.real, "imag": lambda s: s.imag}

#: Growth of a mode read off the name of its eigenvalue when the model does not declare it
#:: a growth rate exp(s t) grows with Re s; a phase speed c of
#: exp(i alpha (x - c t)) grows with Im c (alpha > 0). Any other name must be declared
#: (``m.eigenvalue("omega", growth="imag")`` or ``critical(..., growth=...)``): never guessed.
GROWTH_BY_NAME = {"s": "real", "sigma": "real", "lam": "real", "lmbda": "real",
                  "lambda_": "real", "c": "imag"}
_GROWTH_WHY = {"real": "growth rate, mode exp({e} t): growth = Re {e}",
               "imag": "phase speed, mode exp(i alpha (x - {e} t)): growth = Im {e}"}


def _growth(g) -> Callable[[complex], float]:
    if isinstance(g, str):
        if g not in GROWTH:
            raise OptionError(f"growth={g!r}", fix="growth='real' (exp(s t)), 'imag' (phase "
                              "speed, exp(i alpha (x - c t))) or a callable of sigma"
                              + did_you_mean(g, GROWTH))
        return GROWTH[g]
    if not callable(g):
        raise OptionError(f"growth={g!r}", fix="growth='real', 'imag' or a callable of sigma")
    return g


def growth_convention(name: str | None, declared: Any = None,
                      why: str | None = None) -> tuple[Any, str]:
    """(growth, sentence) for an eigenvalue ``name``: the declared one first (``why``: the
    sentence when the construction fixes it, e.g. a linearization), else ``GROWTH_BY_NAME``
    (a v0.1 guess: ``m.eigenvalue`` warns); (None, reason) when neither decides."""
    if declared is not None and why:
        return declared, why
    if declared is not None:
        what = ({"real": f"Re {name}", "imag": f"Im {name}"}.get(declared, declared)
                if isinstance(declared, str) else f"growth({name}), a callable")
        return declared, f"growth = {what}, declared with the eigenvalue {name}"
    g = GROWTH_BY_NAME.get(name or "")
    if g is None:
        return None, f"eigenvalue {name!r}: its growth convention is not declared"
    return g, (_GROWTH_WHY[g].format(e=name) + f" (inferred from the name {name!r}, "
               "conatus.solvers.parametric.GROWTH_BY_NAME)")


class ParametricEVP:
    """Pencil L(p) + sigma M(p) of one group, assembled once for all values of ``params``.

    ``derived``: parameter-only expressions that are not Laurent polynomials (e.g. ``sqrt(Ta)``)
    declared as independent pencil coordinates g = f(params): each is replaced by an internal
    parameter, L and M are Laurent polynomials in it, and its value (and d g / d p, by exact
    symbolic differentiation) is computed from the user's parameters. Undeclared non-Laurent
    dependence is refused, as before.

    ``wavenumbers``: {coordinate name: Parameter} makes the wavenumber of a Fourier direction a
    continuous pencil parameter (no rediscretization for a sweep in k). The group matrices are
    polynomials in k of degree = the differential order along that direction; they are built at
    synthetic wavenumbers with the index structure of the chosen group (default: the first group
    with k > 0 along these directions), so the domain length along them plays no role (declared).

    ``spurious``: ``"tail"`` (default): :meth:`least_stable` and :func:`critical`
    select only modes that pass the spectral-tail test (``conatus.solvers.spurious``; spurious tau
    modes and unresolved modes fail it); ``"none"`` switches it off.
    """

    def __init__(self, problem: EVP, params: Sequence[E.Parameter], *,
                 ncc: Mapping[E.Field, Any] | None = None, group=None, reduced: bool | None = None,
                 fixed: Mapping[str, Any] | None = None, ncc_cutoff: float | None = None,
                 ncc_tail_tol: float = NCC_TAIL_TOL,
                 derived: Sequence[E.Expr] = (), wavenumbers: Mapping[str, E.Parameter] | None = None,
                 spurious: str = "tail") -> None:
        if not isinstance(problem, EVP):
            raise TypeError("ParametricEVP needs an EVP")
        problem.check()
        self.source = problem
        self.wavenumbers = dict(wavenumbers or {})
        self.params = tuple(params) + tuple(p for p in self.wavenumbers.values() if p not in params)
        self.ncc, self.fixed, self.ncc_cutoff = ncc, dict(fixed or {}), ncc_cutoff
        # growth convention of the eigenvalue (declared on the problem by the native layer,
        # else read off its name); declared values of the parameters (native layer only:
        # Model.parametric fills it with the model's values); optional drift pencil (set_drift)
        self.growth, self.growth_note = growth_convention(
            problem.eigenvalue.name if problem.eigenvalue is not None else None,
            getattr(problem, "growth", None), getattr(problem, "growth_why", None))
        self.declared: dict[str, Any] = {}
        self.drift: tuple | None = None
        # native layer: the same pencil at 2N/3, built when a far mode is in doubt without a drift pencil
        self._coarser: Callable[[], ParametricEVP | None] | None = None
        # spectral-tail spurious-mode flag of least_stable / critical: "tail"
        # (default) or "none"; set by m.parametric(spurious=) / lin.parametric(spurious=)
        from .spurious import check_spurious
        self.spurious = check_spurious(spurious, "ParametricEVP")
        self.ncc_tail_tol = ncc_tail_tol                  # as discretize(ncc_tail_tol=)
        self._group, self.reduced = group, reduced
        for p in self.params:
            if p == problem.eigenvalue:
                raise ProblemError("the eigenvalue is not a pencil parameter")
            if p.value is None or p.value == 0:
                raise ProblemError(f"parameter {p.name} needs a nonzero nominal value (it sets the scale)")
        # declared functions of parameters -> internal pencil coordinates g_i
        self.derived: dict[str, E.Expr] = {}
        # the divergence tau (discretize/divergence_tau.py): this pencil has coefficient 1, and
        # _at_values gives the one with a coefficient where the values need it
        self._tau_rules = {i: r.at(r.values, self.ncc) for i, r in getattr(problem, "divergence_taus", {}).items()}
        self._tau_factors = dict(getattr(problem, "_tau_factors", {}))     # {parameter: rule}
        self._scaled: ParametricEVP | None = None
        self._declared_derived = tuple(derived)
        problem = frozen(problem, dict.fromkeys(self._tau_rules, 0.0))
        subst = {}
        for d in derived:
            d = E.as_expr(d)
            if d.free_fields() or not d.free_parameters() <= set(self.params):
                raise ProblemError(f"derived '{d}' must depend on the pencil parameters only")
            g = E.Parameter(f"[{d}]", _eval_param_expr(d, {q.name: q.value for q in self.params}))
            if g.value == 0:
                raise ProblemError(f"derived '{d}' vanishes at the nominal values (it sets the scale)")
            self.derived[g.name] = d
            subst[d] = g
        self.problem = _substituted(problem, subst) if subst else problem
        # parameters still present after the substitution (a pencil parameter used only through a
        # derived coordinate, e.g. Ta in sqrt(Ta), is not a key discretize accepts)
        self._pnames = problem_parameter_names(self.problem)
        self._g = tuple(subst.values()) + tuple(E.Parameter(n, 1.0) for n in self._tau_factors)
        kparams = set(self.wavenumbers.values())
        self._pen = tuple(p for p in self.params if p not in kparams) + self._g
        self.p0 = {p.name: p.value for p in self.params + self._g}
        self.exponents: dict[str, tuple[int, ...]] = {}
        for p in self._pen:
            ex = frozenset()
            for eq in self.problem.equations:
                e = laurent_exponents(eq.lhs, p)
                if e is None:
                    raise ProblemError(
                        f"parameter {p.name} does not enter equation '{eq}' as a Laurent polynomial: "
                        "no parametric pencil (declare the offending function of parameters with "
                        "derived=[...], or rebuild the plan per value)")
                ex |= e
            self.exponents[p.name] = tuple(range(min(ex), max(ex) + 1))
        if self.wavenumbers:
            with not_judged():
                plan = discretize(self.problem, ncc=self.ncc, params={**self.fixed, **{
                    q.name: q.value for q in self._pen if q.name in self._pnames}},
                    ncc_cutoff=self.ncc_cutoff, ncc_tail_tol=self.ncc_tail_tol)
            fnames = [d.coord.name for d in plan.layout.fdirs]
            unknown = [n for n in self.wavenumbers if n not in fnames]
            if unknown:
                raise ProblemError(f"wavenumbers: {unknown} are not Fourier directions ({fnames})")
            self._kaxis = {n: fnames.index(n) for n in self.wavenumbers}
            degs = plan._fourier_degrees()
            for n, q in self.wavenumbers.items():
                self.exponents[q.name] = tuple(range(0, degs[self._kaxis[n]] + 1))
        self._pen = self._pen + tuple(self.wavenumbers.values())
        # the parameters read by the last judgement of the interface conditions, and their values
        self._judged: dict[str, Any] | None = None
        self._build()
        from ..discretize.conditioning import judge_rates
        try:
            said = judge_rates(*self._layout_of[:2], self.gm0)
        except RankError as error:              # a pencil of check_path gives no eigenvalue to the user: what is
            if not getattr(self.source, "_compared_only", False):      # returned comes from another one, judged itself
                raise
            said = "not refused, this pencil is only compared with: " + str(error).split("\n")[0]
        if said:
            self.rank_check = f"{self.rank_check}; {said}"
        # the given callables sampled off the grid, once, at the first plan
        from ..resolution import _aliased_text, data_alias_probe, warn_aliased
        aliased = _aliased_text(data_alias_probe(self._layout_of[0]))
        self.data_note = ("input data is not resolved by this grid: " + "; ".join(aliased)
                          if aliased else "")
        warn_aliased(aliased)

    # ------------------------------------------------------------------ assembly
    def _plan_mats(self, values: Mapping[str, Any]):
        kn = {q.name for q in self.wavenumbers.values()}
        with not_judged():                      # the values at the walls: at the point asked for (matrices)
            plan = discretize(self.problem, ncc=self.ncc,
                              params={**self.fixed, **{k: v for k, v in values.items()
                                                       if k not in kn and k in self._pnames}},
                              ncc_cutoff=self.ncc_cutoff, ncc_tail_tol=self.ncc_tail_tol)
        group = self._group
        if group is None:
            if self.wavenumbers:     # first group with k > 0 along every wavenumber direction
                axes = list(self._kaxis.values())
                group = next(g for g in plan.groups if all(g[a].k > 0 for a in axes))
            else:
                group = plan.groups[0]
        elif callable(group):
            group = next(g for g in plan.groups if group(g))
        if self.wavenumbers:
            # synthetic group: same index structure, wavenumber = the parameter value (complex at
            # the roots of unity; plan._synthetic casts to float and would drop the imaginary part)
            group = list(group)
            for n, q in self.wavenumbers.items():
                it = group[self._kaxis[n]]
                group[self._kaxis[n]] = GroupItem(it.kind, it.index, values[q.name], it.indices)
            group = tuple(group)
        self._group_used = group
        gm = plan.matrices(group, self.reduced)
        if not hasattr(self, "_layout_of"):
            # layout of the pencil's vectors for the spectral-tail test
            self._layout_of = (plan, group, bool(getattr(gm, "reduced", False)))
        return gm

    def _build(self) -> None:
        names = [p.name for p in self._pen]
        ms = [len(self.exponents[n]) for n in names]
        grids = [_unit_roots(m, 1) for m in ms]
        Ls = Ms = None
        self.n_plans = 0
        for idx in itertools.product(*(range(m) for m in ms)):
            vals = {n: self.p0[n] * grids[i][k] for i, (n, k) in enumerate(zip(names, idx, strict=True))}
            gm = self._plan_mats(vals)
            self.n_plans += 1
            if Ls is None:
                self.gm0 = gm
                n = gm.shape
                Ls = np.zeros(tuple(ms) + n, complex)
                Ms = np.zeros(tuple(ms) + n, complex)
            Ls[idx] = gm.L.toarray()
            Ms[idx] = gm.M.toarray()
        Lsamp, Msamp = Ls, Ms                  # the sample plans (entry sizes for ENTRY_DROP_TOL)
        # DFT along each parameter axis: C_e = (1/m) sum_k L(t_k) t_k^{-e}
        for ax, (n, m) in enumerate(zip(names, ms, strict=True)):
            e = np.array(self.exponents[n])
            F = _unit_roots(m, -1, e) / m
            Ls = np.moveaxis(np.tensordot(F, np.moveaxis(Ls, ax, 0), axes=(1, 0)), 0, ax)
            Ms = np.moveaxis(np.tensordot(F, np.moveaxis(Ms, ax, 0), axes=(1, 0)), 0, ax)
        self._coef = {}
        scale = max(np.abs(Ls).max(), np.abs(Ms).max(), 1e-300)
        dropped = 0
        self.n_entries_dropped = 0
        # exponent -> (largest discarded |entry| of each row of L, of M): the bound is kept row by
        # row (GPT numerical review GL1: one global bound per exponent, divided by the largest
        # entry of the whole pencil, let a second equation multiplied by 1e10 hide an O(1) error
        # in the first, and the instability +1 was returned as -1 with no refusal)
        self._dropped_bound: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        axes = tuple(range(len(ms)))
        ampL, ampM = np.abs(Lsamp).max(axis=axes), np.abs(Msamp).max(axis=axes)
        for idx in itertools.product(*(range(m) for m in ms)):
            ex = tuple(self.exponents[n][i] for n, i in zip(names, idx, strict=True))
            C, D = Ls[idx].copy(), Ms[idx].copy()
            rows = []
            for X, amp in ((C, ampL), (D, ampM)):
                low = (np.abs(X) <= ENTRY_DROP_TOL * amp) & (X != 0)
                rows.append(np.where(low, np.abs(X), 0.0).max(axis=1))
                if low.any():
                    self.n_entries_dropped += int(low.sum())
                    X[low] = 0
            if rows[0].any() or rows[1].any():
                self._dropped_bound[ex] = (rows[0], rows[1])
            if not (C.any() or D.any()):
                dropped += 1
                continue
            self._coef[ex] = (C, D)
        # real pencil: real matrices at real parameter values (wavenumbers make RealFourier real)
        self.real = not (np.iscomplexobj(self.gm0.L.data) or np.iscomplexobj(self.gm0.M.data))
        # independent real check point, never a sampling point
        check = {p.name: p.value * (1.0 + 0.137 * (i + 1)) for i, p in enumerate(self.params)}
        gm = self._plan_mats(self._internal(check))
        L, M = self._evaluate(check)
        # np.max and "not <=": a NaN entry of L(p) or M(p) is no pass (review of the audit
        # "assurances": Python's max(1e-17, nan) and nan > tol both hid it)
        # row by row, relative to the row's largest entry over the sample plans (GL1: relative to
        # the largest entry of the whole pencil, an equation multiplied by 1e10 hid the others)
        rowamp = np.maximum(ampL.max(axis=1), ampM.max(axis=1))
        dev = np.maximum(np.abs(L - gm.L.toarray()).max(axis=1), np.abs(M - gm.M.toarray()).max(axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(rowamp > 0, dev / np.where(rowamp > 0, rowamp, 1.0),
                           np.where(dev > 0, np.inf, 0.0))
        err = float(np.max(np.append(rel, float(np.max(dev, initial=0.0)) / scale)))
        if not err <= RECON_TOL:
            raise ProblemError(f"parametric pencil reconstruction error {err:.1e} > {RECON_TOL:.0e}")
        self.recon_error, self.n_terms, self.n_dropped = err, len(self._coef), dropped
        self.rank_check = pencil_rank(gm)

    # ------------------------------------------------------------------ evaluation
    def _internal(self, values: Mapping[str, Any]) -> dict:
        """User values -> values of every pencil coordinate (derived ones computed)."""
        missing = [p.name for p in self.params if p.name not in values]
        if missing:
            raise ParameterError(
                f"values missing for parameters {missing} (no default is assumed)",
                where="ParametricEVP call with " + (", ".join(f"{k}=" for k in values) or "no values"),
                why="the pencil parameters are declared symbols without a nominal value",
                fix="pass every pencil parameter by name, e.g. "
                    + ", ".join(f"{p.name}=..." for p in self.params)
                    + did_you_mean(next(iter(set(values) - {p.name for p in self.params}), ""),
                                   [p.name for p in self.params]))
        # a name that is not a pencil parameter was ignored, and with the native layer the
        # declared value was used instead (audit inputs: P.least_stable(re=5000)
        # solved at Re = 1e4); values are finite numbers (NaN reached LAPACK, "5000" a bare
        # TypeError)
        names = [p.name for p in self.params]
        stray = [k for k in values if k not in names]
        if stray:
            raise ParameterError(f"{stray[0]!r} is not a parameter of this pencil."
                                 + did_you_mean(str(stray[0]), names),
                                 why="a value given under another name would be ignored and "
                                     "another value used",
                                 fix="pencil parameters: " + ", ".join(names))
        for k in names:
            v = values[k]
            ok = isinstance(v, numbers.Number) and not isinstance(v, bool)
            if ok:
                z = complex(v)
                ok = math.isfinite(z.real) and math.isfinite(z.imag)
            if not ok:
                raise ParameterError(f"{k}={v!r} is not a finite number",
                                     fix=f"a finite value for {k}")
        out = {p.name: values[p.name] for p in self.params}
        for g, d in self.derived.items():
            out[g] = _eval_param_expr(d, out)
        for g, rule in self._tau_factors.items():
            out[g] = self._tau_amount(rule, out)
        return out

    def _tau_amount(self, rule: Any, values: Mapping[str, Any]) -> float:
        """The factor of the divergence tau's term at these values. A wavenumber that is a parameter
        counts at its value, another periodic direction at the largest one of the grid."""
        k2 = sum(abs(values[self.wavenumbers[c].name]) ** 2 if c in self.wavenumbers else v
                 for c, v in rule.k2.items())
        names = {p.name for p in self.params}
        at = {**self.fixed, **{k: v.real if isinstance(v, complex) else v for k, v in values.items() if k in names}}
        why = rule.ratio(at, k2)[2]
        if why and why != rule.ratio()[2]:              # not said for the declared values
            rule.at(at).warn(late=True)
        return rule.amount(at, k2)

    def _at_values(self, values: Mapping[str, Any]) -> ParametricEVP:
        """The pencil whose divergence tau suits these values: this one with coefficient 1, else one with
        the coefficient as a further coordinate (built at first use). The choice reads the values
        only, never the ones before."""
        if not self._tau_rules or not any(self._tau_amount(r, self._internal(values))
                                          for r in self._tau_rules.values()):
            return self
        if self._scaled is None:
            names = {i: f"[divergence tau {i}]" for i in self._tau_rules}
            src = frozen(self.source, {i: E.Parameter(n, 1.0) for i, n in names.items()})
            src._compared_only = getattr(self.source, "_compared_only", False)
            src._tau_factors = {names[i]: r for i, r in self._tau_rules.items()}
            self._scaled = ParametricEVP(
                src, self.params, ncc=self.ncc, group=self._group, reduced=self.reduced, fixed=self.fixed,
                ncc_cutoff=self.ncc_cutoff, ncc_tail_tol=self.ncc_tail_tol, derived=self._declared_derived,
                wavenumbers=self.wavenumbers, spurious=self.spurious)
        return self._scaled

    def _t(self, values: Mapping[str, Any]) -> dict:
        v = self._internal(values)
        return {p.name: v[p.name] / self.p0[p.name] for p in self._pen}

    def matrices(self, **values) -> tuple[np.ndarray, np.ndarray]:
        """Dense L, M at the given parameter values (all parameters must be given). Refused where
        the coefficient entries discarded at rounding level (ENTRY_DROP_TOL) could contribute
        more than RECON_TOL of the pencil, or where the interface conditions of a compound interval
        that the pencil holds are not those of its equations at these values."""
        here = self._at_values(values)
        here._judge_walls(values)
        return here._evaluate(values)

    def _judge_walls(self, values: Mapping[str, Any]) -> None:
        """The values imposed at walls where the diffusion vanishes, at this point of the pencil."""
        judge_again(self._layout_of[0], {**self.fixed, **self._internal(values)})

    def _evaluate(self, values: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """``matrices`` of this pencil, with its own coefficient of the divergence tau."""
        t = self._t(values)
        now = {**self.fixed, **values}
        if self._judged is None or any(now.get(n) != v for n, v in self._judged.items()):
            data = getattr(self._layout_of[0].params, "data", None)
            self._judged = {n: now.get(n) for n in judge_interfaces(self.problem, now, data)}
        names = [p.name for p in self._pen]
        L = np.zeros(self.gm0.shape, complex)
        M = np.zeros(self.gm0.shape, complex)
        for ex, (C, D) in self._coef.items():
            w = np.prod([t[n] ** e for n, e in zip(names, ex, strict=True)])
            L += w * C
            M += w * D
        if self._dropped_bound:
            # row by row (GPT review GL1): the discarded entries of a row against that row of the
            # evaluated pencil, |L| and |M| times the eigenvalue unit (a row of L that vanishes at
            # this value, s u = p u at p = 0, is measured against its M entry), so the answer does
            # not depend on a factor on another equation or on an unrelated block
            from .._kernels.pencil import eigen_scale
            bL = sum(abs(np.prod([t[n] ** e for n, e in zip(names, ex, strict=True)])) * b[0]
                     for ex, b in self._dropped_bound.items())
            bM = sum(abs(np.prod([t[n] ** e for n, e in zip(names, ex, strict=True)])) * b[1]
                     for ex, b in self._dropped_bound.items())
            unit = eigen_scale(L, M)
            bound_r = bL + unit * bM
            size_r = np.maximum(np.abs(L).max(axis=1), unit * np.abs(M).max(axis=1))
            # and against the terms of the row before they cancel: at a neutral point the row
            # s u = (r - (1 - q^2)^2) u vanishes with the eigenvalue unit, and rounding of the
            # coefficients is measured against the terms that cancel (as in _check_partial)
            for ex, (C, D) in self._coef.items():
                w = abs(np.prod([t[n] ** e for n, e in zip(names, ex, strict=True)]))
                size_r = np.maximum(size_r, w * np.maximum(np.abs(C).max(axis=1),
                                                           unit * np.abs(D).max(axis=1)))
            with np.errstate(divide="ignore", invalid="ignore"):
                rel = np.where(size_r > 0, bound_r / np.where(size_r > 0, size_r, 1.0),
                               np.where(bound_r > 0, np.inf, 0.0))
            worst = int(np.argmax(rel))
            if not rel[worst] <= RECON_TOL:
                raise ParameterError(
                    f"parametric pencil at {values}: coefficient entries discarded at rounding "
                    f"level could contribute up to {rel[worst]:.1e} of row {worst} of the pencil "
                    f"here (refused above RECON_TOL = {RECON_TOL:.0e})",
                    why="the pencil was reconstructed from plans at the nominal values "
                        f"{ {p.name: p.value for p in self.params} }; entries below rounding "
                        "there are amplified by the powers of the parameter ratios at these values",
                    fix="build the pencil with nominal values closer to these (the model's "
                        "parameter values), or solve this point directly")
        if self.real and all(np.isrealobj(v) for v in t.values()):
            return L.real, M.real
        return L, M

    def _partial(self, j: int, t: dict) -> tuple[np.ndarray, np.ndarray]:
        """Exact d/dq of L, M for the j-th pencil coordinate q (term by term)."""
        names = [p.name for p in self._pen]
        dL = np.zeros(self.gm0.shape, complex)
        dM = np.zeros(self.gm0.shape, complex)
        for ex, (C, D) in self._coef.items():
            if ex[j] == 0:
                continue
            # d/dp (p/p0)^e = e (p/p0)^(e-1) / p0: finite at p = 0 for e >= 1 (the former
            # (p/p0)^e * e / p gave 0/0 = NaN there; gallery)
            w = np.prod([t[n] ** (e - 1 if k == j else e) for k, (n, e) in enumerate(zip(names, ex, strict=True))])
            w = w * ex[j] / self.p0[names[j]]
            dL += w * C
            dM += w * D
        self._check_partial(j, t, dL, dM)
        return dL, dM

    def _check_partial(self, j: int, t: dict, dL: np.ndarray, dM: np.ndarray) -> None:
        """Refuse a derivative that the coefficients discarded at rounding level could change by
        more than DERIVATIVE_TOL: differentiation divides them by the nominal value, so an
        accurate pencil does not imply an accurate derivative."""
        if not self._dropped_bound:
            return
        names = [p.name for p in self._pen]

        def weight(ex: tuple, skip: int | None = None) -> float:
            return abs(np.prod([t[n] ** (e - 1 if k == skip else e)
                                for k, (n, e) in enumerate(zip(names, ex, strict=True))]))
        p0 = abs(self.p0[names[j]])
        n = dL.shape[0]
        # row by row, as in matrices() (GPT review GL1: a global size let another equation's scale
        # hide the error of a row)
        bound = sum((ex[j] * weight(ex, j) / p0 * (b[0] + b[1]) for ex, b in
                     self._dropped_bound.items() if ex[j]), np.zeros(n))
        size = np.maximum(np.abs(dL).max(axis=1), np.abs(dM).max(axis=1))
        for ex, (C, D) in self._coef.items():
            size = np.maximum(size, weight(ex) * np.maximum(np.abs(C).max(axis=1),
                                                            np.abs(D).max(axis=1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(size > 0, bound / np.where(size > 0, size, 1.0),
                           np.where(bound > 0, np.inf, 0.0))
        worst = float(np.max(rel, initial=0.0))
        if not worst <= DERIVATIVE_TOL:
            raise ParameterError(
                f"derivative along {names[j]}: coefficient entries discarded at rounding level "
                f"could change a row of it by {worst:.1e} (refused above DERIVATIVE_TOL = "
                f"{DERIVATIVE_TOL:.0e})",
                why=f"the nominal value {self.p0[names[j]]!r} makes the {names[j]} coefficient "
                    "small enough to be discarded, and the derivative divides by it",
                fix="build the pencil with a nominal value of the order of the parameter's "
                    "range; the derivative is then exact")

    def derivative(self, name: str, **values) -> tuple[np.ndarray, np.ndarray]:
        """Exact dL/dp, dM/dp (term by term; chain rule through the derived coordinates, whose
        derivatives are symbolic), no finite differences."""
        if name not in {p.name for p in self.params}:
            raise ParameterError(f"unknown parameter {name!r}",
                                 why="not a parameter of this pencil: "
                                     + ", ".join(p.name for p in self.params),
                                 fix="use one of the pencil parameters."
                                     + did_you_mean(name, [p.name for p in self.params]))
        here = self._at_values(values)
        if here is not self:
            return here.derivative(name, **values)
        t = self._t(values)
        pen = [p.name for p in self._pen]
        dL = np.zeros(self.gm0.shape, complex)
        dM = np.zeros(self.gm0.shape, complex)
        if name in pen:
            a, b = self._partial(pen.index(name), t)
            dL, dM = dL + a, dM + b
        if self.derived:
            v = self._internal(values)
            p = next(q for q in self.params if q.name == name)
            for g, d in self.derived.items():
                dg = _eval_param_expr(_dparam(d, p), v)
                if dg != 0:
                    a, b = self._partial(pen.index(g), t)
                    dL, dM = dL + dg * a, dM + dg * b
        for g, rule in self._tau_factors.items():
            h = TAU_STEP * abs(values[name])
            up, down = (self._tau_amount(rule, {**values, name: values[name] + e}) for e in (h, -h))
            if h and up and down and up != down:
                a, b = self._partial(pen.index(g), t)
                dL, dM = dL + (up - down) / (2 * h) * a, dM + (up - down) / (2 * h) * b
        return dL, dM

    def solve(self, *, left: bool = False, **values) -> EVPResult:
        """All eigenvalues (dense QZ) at the given values, in the solver's order, with the spectral-tail
        test of ``eigenvalues()``: ``res.order()[0]`` is the least stable mode by the declared growth, tau and
        unresolved modes (spectral tail) are flagged and ranked last, and a set-aside or unresolved
        first mode is said with a warning. Every mode is returned: the drift pencil of
        :meth:`set_drift` is applied by :meth:`least_stable` and :func:`critical`."""
        from .plan_evp import _annotate
        from .spurious import check_selected, flag
        r = self._solve(values, left)
        _annotate(r, self._layout_of[0], False)
        if self.growth is not None:
            r.growth, r.growth_note = self.growth, self.growth_note
        if self.drift is not None and r.filter_note is not None:
            r.filter_note = ("every mode returned: the drift pencil is applied by least_stable() and "
                             "critical(), not by solve()")
        layout = self._tail_layout() if self.spurious == "tail" else None
        flag(r, layout, "spectral-tail spurious-mode flag off (spurious='none')"
             if self.spurious != "tail" else self._tail_why,
             None if layout is None or r.vectors is None else self._unit_scale(r.vectors.shape[0]))
        r._faster_with = {"coarser": lambda: self._coarser_spectrum(r._at)}
        check_selected(r)
        del r._faster_with
        return r

    def _solve(self, values: Mapping[str, Any], left: bool = False) -> EVPResult:
        """:meth:`solve` without its checks, for the callers that make their own selection."""
        L, M = self.matrices(**values)
        from .._kernels.pencil import pencil_groups
        r = solve_dense(L, M, left=left, label=f"{self.gm0.label} at {values}",
                        groups=pencil_groups(self.gm0) if hasattr(self.gm0, "rows") else None)
        r.log.insert(0, self.rank_check)
        r._at = dict(values)
        if r.vectors is not None:
            for j in range(r.vectors.shape[1]):
                self._remember(values, r.vectors[:, j])
        return r

    @renames("conatus.solvers.parametric:ParametricEVP.track")
    def track(self, sigma: complex, x: np.ndarray, *, left: bool = True, tol: float = TRACK_TOL,
              max_iterations: int = TRACK_MAX_ITERATIONS, start: Mapping[str, Any] | None = None,
              **values) -> TrackedMode:
        """Follow the eigenpair near (sigma, x) at new parameter values by bordered Newton.

        A multiple (semisimple) eigenvalue, e.g. the (cos, sin) pair of a RealFourier group of a
        reflection-symmetric problem, makes the bordered matrix singular (it used to raise, or
        with rcond just above zero only warn). This is detected (rcond < eps), the eigenspace is
        read off the SVD of L + sigma M, and the returned vector is a *declared* member of it: the
        one continuing the given x (w^H x = 1 with w = x in the balanced units of the fields, and orthogonal to the rest of the
        eigenspace), obtained by Gauss-Newton with one border row per extra dimension. The
        multiplicity and this choice are stated in ``TrackedMode.note``.

        ``tol`` / ``max_iterations``: declared defaults :data:`TRACK_TOL` (stop at the attainable
        floor, residual returned) and :data:`TRACK_MAX_ITERATIONS` (cap: raises when reached).
        ``maxit`` is the refused former name of ``max_iterations`` (refused since 0.3).

        Step halving: when the parameter values of (sigma, x) are known (``start``, or recorded by
        this pencil when x came out of its solve() or track()), the step is also taken as two half
        steps. If their eigenvalue and that of the single step differ by more than
        TRACK_HALVING_TOL x (|sigma| + |sigma_step - sigma|), or the single step tripped the
        contraction or the eigenvector-overlap test, the interval is halved again, down to
        TRACK_HALVING_DEPTH levels. Agreement there returns the subdivided result, said in the
        note; no agreement at the cap warns (CorrectnessWarning) that the branch was not followed
        reliably and returns the best estimate. The test compares eigenvalues, so it does not
        depend on the units of the fields or of time. ``start`` must be a mapping of finite numbers
        covering the tracked parameters (refused otherwise). Unknown start values: one step, whose
        contraction and overlap tests warn, and the note says it was not checked by halving.

        A mode followed whose spectral tail is above ``SPURIOUS_TAIL_TOL`` (a tau mode, or one this
        pencil does not resolve) is said in ``TrackedMode.unresolved_note`` and warned."""
        m = self._track(sigma, x, left=left, tol=tol, max_iterations=max_iterations, start=start,
                        **values)
        from ..tolerances import SPURIOUS_TAIL_TOL
        self._judge_tail(m, "the mode followed by track(), a tau mode of the discretization or one this "
                         f"N does not hold (tail above SPURIOUS_TAIL_TOL = {SPURIOUS_TAIL_TOL:g})",
                         SPURIOUS_TAIL_TOL)
        return m

    def _track(self, sigma: complex, x: np.ndarray, *, left: bool = True, tol: float = TRACK_TOL,
               max_iterations: int = TRACK_MAX_ITERATIONS, start: Mapping[str, Any] | None = None,
               **values) -> TrackedMode:
        """:meth:`track` without the verdict on the spectral tail (callers that judge it themselves)."""
        self._pencils: dict | None = {}
        try:
            return self._track_steps(sigma, x, left, tol, max_iterations, start, values)
        finally:
            self._pencils = None

    def _track_steps(self, sigma: complex, x: np.ndarray, left: bool, tol: float,
                     max_iterations: int, start: Mapping[str, Any] | None,
                     values: Mapping[str, Any]) -> TrackedMode:
        """The single step of :meth:`_track` and its halving."""
        from ..errors import CorrectnessWarning, _warn_user
        if start is not None:
            _check_start(start, values)
        else:
            start = self._origin(x)
        full, jump = self._newton(sigma, x, left, tol, max_iterations, values)
        if start is not None and all(start.get(k) == v for k, v in values.items()):
            full, jump = self._not_worse(sigma, x, left, tol, values, full, jump)
        a = _halving_start(start, values)
        if a is None:
            if jump:
                _warn_user(f"track() at {values}: " + jump, CorrectnessWarning)
            unchecked = "" if start is not None and all(
                start.get(k) == v for k, v in values.items()) else (
                "step not checked by step halving: the parameter values of (sigma, x) are not "
                "known (x was not returned by this pencil's solve() or track(); pass start=)")
            full.note = "; ".join(t for t in (full.note, jump, unchecked) if t)
            self._remember(full.values, full.x)
            return full
        mode, ok, steps, depth = self._follow(sigma, x, a, dict(values), full, jump, 0, left,
                                              tol, max_iterations, True)
        if steps > 1:
            what = (f"step halving: one step from {_fmt_values(a)} reached sigma = "
                    f"{full.sigma:.10g}, {steps} steps (depth {depth}) reach {mode.sigma:.10g}"
                    + (f"; the single step: {jump}" if jump else ""))
            if ok:
                text = (f"the step was subdivided ({what}); each subdivided step agrees with its "
                        f"two halves within TRACK_HALVING_TOL = {TRACK_HALVING_TOL:g}: that "
                        "branch is returned")
            else:
                text = (f"branch not followed reliably ({what}); the halves still disagree at "
                        f"TRACK_HALVING_DEPTH = {TRACK_HALVING_DEPTH}: the best estimate is "
                        "returned; track in smaller parameter steps")
                _warn_user(f"track() at {values}: " + text, CorrectnessWarning)
            mode.note = "; ".join(t for t in (mode.note, text) if t)
        self._remember(mode.values, mode.x)
        return mode

    def _not_worse(self, sigma: complex, x: np.ndarray, left: bool, tol: float, values: Mapping[str, Any],
                   full: TrackedMode, jump: str) -> tuple[TrackedMode, str]:
        """(mode, jump sentence): the refined pair ``full``, or the pair (sigma, x) it started from when that one
        solves the same pencil better. A refinement can spoil a pair: with |sigma| far below the rate of the
        time unit in use, the rows held by sigma M are at rounding level in L + sigma M, hundreds of
        singular values look like zero, and Newton is led to a least-squares compromise that is no
        eigenvalue (0.5 % off without a word, or 50 times off)."""
        from .._kernels.pencil import row_residual
        L, M, _, _, ufac = self._balanced(values)[:5]
        before, after = row_residual(L, M, np.array([complex(sigma), full.sigma]),
                                     np.column_stack([ufac * x, ufac * full.x]))
        if after <= max(before, TRACK_RESIDUAL_FLOOR * np.finfo(float).eps):       # NaN: the start is kept
            return full, jump
        kept, _ = self._newton(sigma, x, left, tol, 0, values, refine=False)
        # the false null space that led Newton astray is no proof of a multiple eigenvalue
        doubt = "" if kept.eigenspace is None else (
            f"{kept.eigenspace[0].shape[1]} singular values of L + sigma M are at rounding level: the eigenvalue may "
            "be multiple, or only small in this time unit; sensitivity() and branch_slopes() are to be checked "
            "in a time unit where the eigenvalue is near 1")
        kept.note = "; ".join(t for t in (doubt, (
            f"the computed eigenpair is returned without Newton refinement, which made it worse (largest relative "
            f"residual of an equation {before:.1e} before, {after:.1e} after)")) if t)
        return kept, ""

    def _follow(self, sigma, x, a, b, full, jump, depth, left, tol, max_iterations, at_end):
        """(mode at b, agreed, number of steps, depth reached) following (sigma, x) from the
        values a to b; ``full`` / ``jump``: the single step a -> b and its jump sentence. A step
        is accepted when its two halves reach the same eigenvalue and it tripped no jump test."""
        m = {k: (a[k] + b[k]) / 2 for k in b}
        h1, j1 = self._newton(sigma, x, False, tol, max_iterations, m)
        h2, _ = self._newton(h1.sigma, h1.x, left and at_end, tol, max_iterations, b)
        ref = abs(sigma) + abs(full.sigma - sigma)          # no floor: unit-free (D7)
        # ... but never finer than the three Newton runs deliver: TRACK_JUMP_FLOOR x their last
        # sigma corrections, in sigma's own units (main's decision, review g53 pass 3: a band
        # tol max(|sigma|, 1) brought the floor of 1 back and missed the jumps at time unit 1e-9;
        # without a band a mode crossing sigma = 0, as critical() follows, was halved to the cap)
        band = TRACK_JUMP_FLOOR * (full.last_correction + h1.last_correction
                                   + h2.last_correction)
        agree = abs(full.sigma - h2.sigma) <= TRACK_HALVING_TOL * ref + band
        if agree and not jump:
            return full, True, 1, depth
        if depth + 1 >= TRACK_HALVING_DEPTH:
            return h2, False, 2, depth + 1
        r1, ok1, n1, d1 = self._follow(sigma, x, a, m, h1, j1, depth + 1, left, tol,
                                       max_iterations, False)
        f2, j2 = self._newton(r1.sigma, r1.x, left and at_end, tol, max_iterations, b)
        r2, ok2, n2, d2 = self._follow(r1.sigma, r1.x, m, b, f2, j2, depth + 1, left, tol,
                                       max_iterations, at_end)
        return r2, ok1 and ok2, n1 + n2, max(d1, d2)

    def _remember(self, values: Mapping[str, Any], x: np.ndarray) -> None:
        """Record the parameter values of a vector this pencil returned (for step halving)."""
        memo = self.__dict__.setdefault("_origins", {})
        memo[_vector_key(x)] = dict(values)
        while len(memo) > _ORIGINS_KEPT:
            memo.pop(next(iter(memo)))

    def _origin(self, x: np.ndarray) -> dict | None:
        """The parameter values of a vector this pencil returned, None if unknown."""
        return self.__dict__.get("_origins", {}).get(_vector_key(x))

    def _balanced(self, values: Mapping[str, Any]) -> tuple:
        """The pencil at ``values`` as :meth:`_newton` solves it: (L, M) balanced, (L, M) in the user's
        units, column factors, row factors, which columns are fields, column groups. The last two are
        kept during one :meth:`_track`: step halving returns to the end point of the whole step. Not
        to be written to."""
        kept = getattr(self, "_pencils", None)
        key = _values_key(values)
        if kept is not None and key in kept:
            return kept[key]
        L, M = self.matrices(**values)
        L, M = L.astype(complex), M.astype(complex)
        n = L.shape[0]
        # fields (column groups of the unknowns, taus apart) and their exact units: Newton runs on
        # the pencil balanced by them (columns), by its rows, and with each tau column scaled to
        # unit largest entry, so neither its path (normalisation, singular-border test) nor the
        # jump checks depend on the unit of a field or the scale of an equation (review g53,
        # main's decision D7: a second field in units 1e-6 had set off the multiplicity branch,
        # through the tau columns whose factor stayed 1 while the fields' moved)
        from .._kernels.pencil import _abs_csc, _infer_groups, pencil_groups, unit_column_factors
        aL, aM = _abs_csc(L), _abs_csc(M)
        pg = pencil_groups(self.gm0) if hasattr(self.gm0, "rows") else None
        cgroups = np.asarray(pg[1]) if pg is not None else _infer_groups(aL, aM)[1]
        # a tau or lift column is a residual, its size and phase are no direction of the mode (on
        # Orr-Sommerfeld they turn by 90 degrees along a branch); a converged mode the taus
        # dominate is caught by the spectral-tail test below
        cols = getattr(self.gm0, "cols", None)
        if cols is not None and len(cols) == n:
            fcols = np.array([c[2] != "tau" for c in cols])
        else:
            from .._kernels.pencil import _lift_columns
            fcols = ~_lift_columns(aL, aM)
        ufac = np.asarray(unit_column_factors(L, M, pg, every=True), float).copy()
        Lr, Mr = L, M                              # the pencil in the user's units
        L, M = L / ufac, M / ufac                  # field columns in balanced units
        absf = np.maximum(np.abs(L[:, fcols]).max(axis=1, initial=0.0),
                          np.abs(M[:, fcols]).max(axis=1, initial=0.0))
        absa = np.maximum(np.abs(L).max(axis=1, initial=0.0), np.abs(M).max(axis=1, initial=0.0))
        rsc = np.where(absf > 0, absf, np.where(absa > 0, absa, 1.0))
        L, M = L / rsc[:, None], M / rsc[:, None]
        tcol = np.maximum(np.abs(L[:, ~fcols]).max(axis=0, initial=0.0),
                          np.abs(M[:, ~fcols]).max(axis=0, initial=0.0))
        tcol[tcol == 0] = 1.0
        L[:, ~fcols] /= tcol
        M[:, ~fcols] /= tcol
        ufac[~fcols] *= tcol                       # x_b = ufac x, every column
        out = (L, M, Lr, Mr, ufac, rsc, fcols, cgroups)
        if kept is not None:
            while len(kept) >= 2:
                kept.pop(next(iter(kept)))
            kept[key] = out
        return out

    def _newton(self, sigma: complex, x: np.ndarray, left: bool, tol: float,
                max_iterations: int, values: Mapping[str, Any],
                refine: bool = True) -> tuple[TrackedMode, str]:
        """One bordered-Newton step to ``values``: (mode, sentence of the contraction and overlap
        tests, "" when neither fired). ``refine`` False: the pair as given, with its left vector."""
        L, M, Lr, Mr, ufac, rsc, fcols, cgroups = self._balanced(values)
        n = L.shape[0]
        # the floor of the relative stop test and of the multiplicity scale stays 1 in the unit of
        # the eigenvalue (critic review of the invariance audit: a floor from the pencil, eps
        # ||L|| / ||M||, or from the tracked eigenvalue, made the stop test unattainable near a
        # neutral mode, sigma -> 0, and critical() failed on four gallery cases; the attainable
        # accuracy of sigma is condition-dependent: recorded as a remaining fragile item).
        # tried evp.eigen_scale here: the Swift-Hohenberg threshold of
        # test_track_multiple then failed (bordered Newton singular), so the unit stays 1; the
        # starting value comes from the balanced dense solve, accurate in any unit
        unit = 1.0
        xb = ufac * np.asarray(x, complex)
        xf = np.where(fcols, xb, 0)
        w = xf / np.vdot(xf, xf)                   # w^H x = 1 over the fields, balanced units
        x = xb / np.vdot(w, xb)
        x_start = x.copy()                         # for the eigenvector-overlap check
        s = np.complex128(sigma)                   # one type, refined or not
        extra = np.zeros((0, n), complex)          # extra border rows (multiple eigenvalue)
        note = ""
        corrections: list[tuple[float, float]] = []  # (|d sigma|, |d x|/|x|) per step (jump check)
        it = 0
        for it in range(1, max_iterations + 1 if refine else 1):  # noqa: B007 -- read after the loop
            A = L + s * M
            J = np.zeros((n + 1 + extra.shape[0], n + 1), complex)
            J[:n, :n] = A
            J[:n, n] = M @ x
            J[n, :n] = w.conj()
            J[n + 1:, :n] = extra.conj()
            rhs = np.concatenate([-(A @ x), [1.0 - np.vdot(w, x)], -(extra.conj() @ x)])
            if extra.shape[0]:
                d = np.linalg.lstsq(J, rhs, rcond=None)[0]
            else:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", sl.LinAlgWarning)
                        d = sl.solve(J, rhs)
                except (sl.LinAlgWarning, np.linalg.LinAlgError):
                    scale = np.linalg.norm(L, 1) + max(abs(s), unit) * np.linalg.norm(M, 1)
                    extra, note = self._eigenspace_rows(A, x, scale)
                    continue
            x = x + d[:n]
            s = s + d[n]
            # the vector correction over the fields: a tau entry is a residual, not the mode
            corrections.append((abs(d[n]), float(np.linalg.norm(d[:n][fcols])
                                                 / np.linalg.norm(x[fcols]))))
            if abs(d[n]) <= tol * max(abs(s), unit) and np.linalg.norm(d[:n]) <= 1e3 * tol * np.linalg.norm(x):
                break
            if abs(d[n]) <= tol * max(abs(s), unit) and not extra.shape[0]:
                break
        else:
            if refine:
                raise ConvergenceError(
                    f"eigenpair tracking did not converge in {max_iterations} iterations at {values}",
                    why="the starting eigenpair is too far from the tracked mode at these values "
                        "(large parameter step, or a mode crossing)",
                    fix="track in smaller parameter steps from the last converged mode, or restart "
                        "from least_stable(...) at the new values")
        overlap = _field_overlap(x_start, x, cgroups, np.ones(n), fcols)
        jump = _track_jump_note(corrections, tol, max(abs(s), unit), complex(sigma), s, overlap)
        A = L + s * M                              # balanced pencil
        y = None
        if left and not extra.shape[0]:
            # A^H y = 0 with (M x)^H y = 1; the border column x spans null(A) = range(A^H)^perp
            K = np.zeros((n + 1, n + 1), complex)
            K[:n, :n] = A.conj().T
            K[:n, n] = x / np.linalg.norm(x)
            K[n, :n] = (M @ x).conj()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", sl.LinAlgWarning)
                    y = sl.solve(K, np.concatenate([np.zeros(n), [1.0]]), check_finite=False)[:n]
            except (sl.LinAlgWarning, np.linalg.LinAlgError):
                # Newton converged in one linear step without meeting the singular border: the
                # multiplicity shows up here (same detection and declared choice as above)
                scale = np.linalg.norm(L, 1) + max(abs(s), unit) * np.linalg.norm(M, 1)
                extra, note = self._eigenspace_rows(A, x, scale)
        space = None
        if left and extra.shape[0]:
            # left eigenspace Y (last left singular vectors); y in it with y^H M [x, X2] = e1^T
            m = extra.shape[0] + 1
            U, sv, Vh = np.linalg.svd(A)
            Y = U[:, -m:]
            X = np.column_stack([x] + [v for v in extra])
            G = Y.conj().T @ (M @ X)
            y = Y @ np.linalg.solve(G.conj().T, np.eye(m)[:, 0])
            space = (X / ufac[:, None], Y / rsc[:, None])
        # back to the user's units: x_b = ufac x, and y^H A = 0 with A_b = A / (rsc ufac): y = y_b / rsc
        x = x / ufac
        y = None if y is None else y / rsc
        L, M = Lr, Mr
        A = L + s * M
        nrm = np.linalg.norm(L, 1) + abs(s) * np.linalg.norm(M, 1)
        # nrm = 0 (L = 0 and s = 0, a scalar neutral mode): no relative scale, A x / ||x|| as it is
        res = float(np.linalg.norm(A @ x) / ((nrm if nrm > 0 else 1.0) * np.linalg.norm(x)))
        if space is not None:
            out = TrackedMode(s, x, y, res, it, dict(values), note, eigenspace=space)
        else:
            out = TrackedMode(s, x, y, res, it, dict(values), note)
        out.last_correction = corrections[-1][0] if corrections else 0.0
        return out, jump

    @staticmethod
    def _eigenspace_rows(A: np.ndarray, x: np.ndarray, scale: float) -> tuple[np.ndarray, str]:
        """Rows fixing the member of a multiple eigenvalue's eigenspace (declared choice)."""
        sv, V = np.linalg.svd(A)[1:]
        V = V.conj().T
        small = sv <= MULTIPLICITY_TOL * scale          # relative to ||L|| + max(|sigma|, 1) ||M||
        m = int(small.sum())
        if m < 2:
            raise np.linalg.LinAlgError(
                "bordered Newton singular but L + sigma M has a simple null space: the pencil is "
                "singular or the eigenvalue is defective (not tracked)")
        N = V[:, -m:]                                   # eigenspace basis at the current sigma
        xn = x / np.linalg.norm(x)
        others = N - np.outer(xn, xn.conj() @ N)        # the eigenspace minus the tracked direction
        Q, R = np.linalg.qr(others)
        keep = np.abs(np.diag(R)) > MULTIPLICITY_TOL
        rows = Q[:, keep][:, :m - 1].T
        note = (f"eigenvalue of multiplicity {m} (singular values <= MULTIPLICITY_TOL = "
                f"{MULTIPLICITY_TOL:g} x scale; semisimple, singular values "
                f"{', '.join(f'{v:.1e}' for v in sv[-m:])}): the tracked vector is the eigenspace "
                "member continuing the given x (orthogonal to the rest of the eigenspace), a "
                "declared choice; sensitivity() returns a branch slope only when this member lies "
                "on a branch (branch_slopes() gives them all)")
        return rows, note

    def set_drift(self, fine: ParametricEVP, *, drift_tol: float = REQUIRED) -> ParametricEVP:
        """Resolution-drift test (it removes tau modes and also physical modes the
        coarse pencil does not resolve): a mode is admissible
        only if the pencil ``fine`` (same problem and parameters, finer resolution) has an
        eigenvalue within ``drift_tol`` times the mode's size (:func:`~conatus.solvers.evp.drift_ratios`)
        at the same parameter values, as ``eigenvalues(drift=)``. Used by :meth:`least_stable` and
        :func:`critical` in place of a hand-written ``select`` bound. Returns self."""
        from .evp import check_drift_tol
        drift_tol = check_drift_tol(drift_tol, "ParametricEVP.set_drift()")   # given and in range
        if not isinstance(fine, ParametricEVP):
            raise OptionError("set_drift(fine): a ParametricEVP of the same problem at a finer "
                              "resolution", fix="m.parametric(N, over=..., drift=N2, "
                              "drift_tol=1e-6)")
        if {p.name for p in fine.params} != {p.name for p in self.params}:
            raise OptionError("set_drift(fine): the two pencils have different parameters "
                              f"({sorted(p.name for p in fine.params)} vs "
                              f"{sorted(p.name for p in self.params)})")
        if fine.gm0.shape[0] <= self.gm0.shape[0]:
            from ..errors import ResolutionError
            raise ResolutionError(
                f"set_drift(fine): the drift pencil is not finer ({fine.gm0.shape[0]} unknowns "
                f"against {self.gm0.shape[0]})",
                why="the drift test keeps the modes found again at a FINER resolution",
                fix="m.parametric(N, over, drift=N2, drift_tol=1e-6) with N2 > N, e.g. 3N/2")
        from .evp import check_drift_parity
        check_drift_parity(self.source, fine.source, "set_drift(fine)")
        self.drift = (fine, float(drift_tol))
        return self

    def resolve_growth(self, growth: Any = None) -> tuple[Callable[[complex], float], str]:
        """(growth function, sentence) for ``growth`` (None: the declared or inferred
        convention of the eigenvalue, refused if neither decides)."""
        if growth is not None:
            return _growth(growth), (f"growth {growth!r} given" if isinstance(growth, str)
                                     else "growth given as a callable")
        if self.growth is None:
            name = self.problem.eigenvalue.name
            raise OptionError(
                f"the growth of the eigenvalue {name!r} is not declared",
                why="which part of the eigenvalue measures growth depends on how the mode is "
                    "written (exp(s t): Re s; exp(i alpha (x - c t)): Im c; exp(-i omega t): "
                    "Im omega); it decides which physics is solved, so it is never guessed",
                fix=f"growth='real' or growth='imag' in this call, or declare it once: "
                    f"m.eigenvalue({name!r}, growth='imag')")
        return _growth(self.growth), self.growth_note

    def admissible(self, r: EVPResult, values: Mapping[str, Any],
                   select: Callable | None = None,
                   growth: Callable | None = None) -> tuple[np.ndarray, str]:
        """(mask of admissible modes of ``r``, sentence): ``select`` if given, the spectral-tail
        test (``spurious='tail'``) and the drift test of :meth:`set_drift` if set. With
        ``growth`` (a callable of sigma), the sentence also says when the spectral-tail test set
        aside a mode of larger growth than every mode it kept (a selection that could otherwise
        jump to another branch without a word)."""
        keep = np.ones(r.values.size, bool) if select is None else np.asarray(select(r.values), bool)
        notes = [] if select is None else [f"select() kept {int(keep.sum())} of {keep.size}"]
        tail_ok = np.ones(keep.size, bool)
        if self.spurious == "tail":
            layout = self._tail_layout()
            if layout is not None and r.vectors is not None and r.values.size:
                from ..tolerances import SPURIOUS_TAIL_TOL
                from .spurious import spectral_tails
                tails = spectral_tails(layout, r.vectors, self._unit_scale(r.vectors.shape[0]))
                tail_ok = ok = tails <= SPURIOUS_TAIL_TOL
                notes.append(f"spectral-tail test passed {int((keep & ok).sum())} of {keep.size} "
                             f"(SPURIOUS_TAIL_TOL = {SPURIOUS_TAIL_TOL:g})")
                if growth is not None and (keep & ~ok).any():
                    gv = np.array([growth(v) for v in r.values])
                    best = np.max(np.where(keep & ok, gv, -np.inf))
                    above = np.nonzero(keep & ~ok & (gv > best))[0]
                    if above.size:
                        j = int(above[np.argmax(gv[above])])
                        notes.append(
                            f"the spectral-tail test set aside {above.size} mode(s) of larger "
                            f"growth than every mode it kept (largest: sigma = {r.values[j]:.10g}, "
                            f"growth {gv[j]:.3e}, tail {tails[j]:.1e}): spurious tau or "
                            "unresolved modes; raise N, or spurious='none' to select them")
                keep = keep & ok
            elif self._tail_why:
                notes.append(self._tail_why)
        if self.drift is not None:
            fine, tol = self.drift
            hi = fine._solve(values)
            if hi.values.size:
                d = drift_ratios(r.values, hi.values)       # unit-free (audit invariance)
                ok = d <= tol
                r._drift_pair = (hi, ok)     # read by _judge_pairing, for the mode selected only
            else:
                ok = np.zeros(r.values.size, bool)
            notes.append(f"drift test kept {int((keep & ok).sum())} of {keep.size} (resolution "
                         f"drift <= {tol:.0e} against the finer pencil "
                         f"[{fine.gm0.label}] size {fine.gm0.shape})")
            keep = keep & ok
        r._filters = select, tail_ok                    # read by _faster_aside
        return keep, "; ".join(notes) + (f" finite modes ({r.n_infinite} infinite)"
                                         if notes else "")

    def _pair_modes(self, r: EVPResult, hi: EVPResult, ok: np.ndarray) -> np.ndarray:
        """The modes ``ok`` of ``r`` (kept by the drift test) paired one to one with the eigenvalues of
        the finer pencil (:func:`~conatus.solvers.spurious.check_drift_modes`): the marks go to
        ``r.drift_unconfirmed``; returned: the modes of a group with more modes than finer eigenvalues.
        No warning here: only the mode selected matters."""
        from .spurious import check_drift_modes
        fine, tol = self.drift
        r.drift_unconfirmed = np.zeros(r.values.size, bool)
        kept, crowded = np.flatnonzero(ok), np.zeros(r.values.size, bool)
        if not kept.size:
            return crowded
        a, b, compared = self._tail_layout(), fine._tail_layout(), None
        if a is not None and b is not None and r.vectors is not None and hi.vectors is not None:
            compared = (a, b, self._unit_scale(r.vectors.shape[0]), fine._unit_scale(hi.vectors.shape[0]))
        sub = r.select(kept, "drift test")
        check_drift_modes(sub, hi, compared, tol, complete=True, warn=False)
        r.drift_unconfirmed[kept] = sub.drift_unconfirmed
        crowded[kept] = sub._drift_crowded
        return crowded

    def _judge_pairing(self, r: EVPResult, i: int, m: TrackedMode, what: str) -> str:
        """The sentence (also a CorrectnessWarning) when the mode ``i`` of ``r``, the selected mode
        ``m``, belongs to a group with more kept modes than finer eigenvalues (:meth:`_pair_modes`); ""
        otherwise. The mode is named by its index: at a steady onset the eigenvalues are 0 to rounding
        and no scale can be read off them. Two modes at one value: which of them was selected is
        decided by rounding, so every mode of the group is judged, not only the one marked."""
        pair = getattr(r, "_drift_pair", None)
        if pair is None:
            return ""
        if not self._pair_modes(r, *pair)[i]:
            return ""
        vals = ", ".join(f"{k} = {float(np.real(v)):.10g}" for k, v in m.values.items())
        text = (f"{what} ({self.problem.eigenvalue.name} = {m.sigma:.10g} at {vals}) is in doubt: "
                "more modes kept by the drift test stand there than the finer pencil has eigenvalues, "
                "so one of them is an unresolved mode that fell on the eigenvalue of another one, and "
                "its own eigenvalue is elsewhere; raise N and the drift resolution to separate them")
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(text, CorrectnessWarning)
        return text

    def _faster_aside(self, r: EVPResult, i: int, keep: np.ndarray, g: Callable[[complex], float],
                      what: str) -> tuple[str, bool, str]:
        """(sentence, sign lost, line on the far modes) for the mode ``i`` of ``r`` that :meth:`admissible` selected.

        The sentence is empty unless a mode grows faster: one that the filters set aside, or a resolved mode of
        the drift pencil that no kept mode reproduces. ``sign lost``: the mode ``i`` does not grow and that
        other mode does. The line on the far modes counts the faster modes far outside the kept spectrum that are
        resolved on neither grid: it goes to the note, never to a warning. A mode refused by ``select=`` is the
        caller's choice and is not named. The rule and its thresholds are those of ``eigenvalues()``
        (:mod:`~conatus.solvers.spurious`)."""
        from .spurious import (FAR_BOTH, FAR_FINER, FAR_ONE, FAR_RESIZED, by_tail_sentence, far_sentence, faster_modes,
                               faster_sentence, no_eigenvalue_near, rounded_sentence, rounding_errors, spectral_tails)
        select, tail_ok = r._filters
        chosen = np.ones(r.values.size, bool) if select is None else np.asarray(select(r.values), bool)
        lead, g_lead = complex(r.values[i]), float(g(r.values[i]))
        out = np.flatnonzero(chosen & ~keep & np.isfinite(r.values))
        gv = np.array([g(s) for s in r.values[out]], dtype=float)

        def tails_of(pencil, res, places):
            layout = None if res.vectors is None else pencil._tail_layout()
            return None if layout is None else lambda js: spectral_tails(
                layout, res.vectors[:, places[js]], pencil._unit_scale(res.vectors.shape[0]))

        def rounded_of(pencil, res, places):
            if res.vectors is None:
                return None
            L, M = pencil.matrices(**r._at)
            test = no_eigenvalue_near(L, M, res.values)
            return None if test is None else lambda js: test(places[js])

        def errors_of(pencil, res, places):
            if res.vectors is None or r.vectors is None:
                return None

            def allowed(js):                             # the matrices are asked for only when two growths are close
                here = rounding_errors(*self.matrices(**r._at), r, self._groups())
                there = here if res is r else rounding_errors(*pencil.matrices(**r._at), res, pencil._groups())
                return np.full(len(js), np.inf) if here is None or there is None else there(places[js]) + here([i])
            return allowed

        def coarser():
            found = self._coarser_spectrum(r._at)
            if found is None:
                return None
            s = found[0] if select is None else found[0][np.asarray(select(found[0]), bool)]
            return s, np.array([g(v) for v in s], dtype=float), found[1]

        pair, move = getattr(r, "_drift_pair", None), None
        finer, gf, finer_tails, finer_rounded, finer_errors, tol = np.zeros(0, complex), np.zeros(0), None, None, None, 0.0
        if pair is not None and pair[0].values.size:
            hi, (fine, tol) = pair[0], self.drift
            places = np.arange(hi.values.size) if select is None else np.flatnonzero(select(hi.values))
            finer, finer_tails = hi.values[places], tails_of(fine, hi, places)
            finer_rounded, move = rounded_of(fine, hi, places), self._tau_growth(fine)
            finer_errors = errors_of(fine, hi, places)
            gf = np.array([g(s) for s in finer], dtype=float)
        f = faster_modes(r.values[keep], g_lead, r.values[out], gv, tails_of(self, r, out), finer, gf, finer_tails, tol,
                         move, coarser, rounded_of(self, r, out), finer_rounded, errors_of(self, r, out), finer_errors)
        r._far = np.zeros(r.values.size, bool)          # read by critical()
        r._far[out[f.far]] = True
        r._rounded = np.zeros(r.values.size, bool)
        r._rounded[out[f.rounded]] = True
        name = self.problem.eigenvalue.name
        far_line = (far_sentence(name, r.values[out[f.far]], gv[f.far], FAR_RESIZED if f.resized
                                 else FAR_BOTH if finer.size else FAR_ONE)
                    if f.far.any() else
                    far_sentence(name, finer[f.far_finer], gf[f.far_finer], FAR_FINER) if f.far_finer.any() else "")
        if f.by_tail:
            far_line = "; ".join(t for t in (far_line, by_tail_sentence(f.by_tail)) if t)
        if f.rounded.any() or f.rounded_finer.any():
            far_line = "; ".join(t for t in (far_line, rounded_sentence(name, np.concatenate(
                [r.values[out[f.rounded]], finer[f.rounded_finer]]))) if t)
        faster, finer, gf = f.aside, finer[f.finer], gf[f.finer]
        if not faster.any() and not finer.size:
            return "", False, far_line
        gs, js = gv[faster], out[faster]
        how = "" if not js.size else (
            "failed the spectral-tail test" if not tail_ok[js[int(np.argmax(gs))]]
            else "moved between the two resolutions")
        top = max([*gs, *gf])
        return (faster_sentence(name, what, lead, g_lead, r.values[js], gs, how, finer, gf),
                bool(g_lead <= 0 < top), far_line)

    def _groups(self) -> Any:
        """The column groups of the unknowns (``pencil_groups``), None when the pencil does not know them."""
        from .._kernels.pencil import pencil_groups
        return pencil_groups(self.gm0) if hasattr(self.gm0, "rows") else None

    def _coarser_pencil(self) -> ParametricEVP | None:
        """The pencil at 2N/3 of the native layer, built once; None when there is none or that grid cannot
        hold the problem (the far modes stay in doubt)."""
        if self._coarser is None:
            return None
        if not hasattr(self, "_small"):
            from ..errors import ConatusError
            try:
                self._small = self._coarser()
            except ConatusError:
                self._small = None
        return self._small

    def _tau_growth(self, finer: ParametricEVP, lowest: bool = False) -> float | None:
        """Growth of a tau mode from this grid to that of ``finer`` (``spurious.tau_growth``)."""
        from .spurious import grid_sizes, tau_growth
        return tau_growth(self._layout_of[0], grid_sizes(self._tail_layout()), grid_sizes(finer._tail_layout()),
                          lowest)

    def _coarser_spectrum(self, values: Mapping[str, Any]) -> tuple | None:
        """(eigenvalues at ``values`` on the grid 2N/3, growth of a tau mode from there to this grid), or None."""
        small = self._coarser_pencil()
        growth = None if small is None else small._tau_growth(self, lowest=True)
        return (small._solve(values).values, growth) if growth else None

    def _judge_rounding(self, r: EVPResult, i: int, what: str) -> str:
        """Without a drift pencil: the sentence (also a CorrectnessWarning) when the mode ``i`` of ``r`` is an
        eigenvalue that rounding decides (:func:`~conatus.solvers.spurious.rounding_test`), "" otherwise."""
        from .._kernels.pencil import pencil_groups
        from .spurious import CONDITION_MAX_SIZE, ROUNDED_TOL, rounding_test
        if self.drift is not None or r.vectors is None or r.vectors.shape[0] > CONDITION_MAX_SIZE:
            return ""
        groups = pencil_groups(self.gm0) if hasattr(self.gm0, "rows") else None
        if not rounding_test(*self.matrices(**r._at), r, groups)(np.array([i]))[0]:
            return ""
        text = (f"{what}, {self.problem.eigenvalue.name} = {r.values[i]:.10g}, is not established: rounding alone can "
                f"change it by more than ROUNDED_TOL = {ROUNDED_TOL:g} of its size, as it does an infinite eigenvalue "
                "of the pencil that comes out finite; give drift=3N/2 (such eigenvalues are removed), or change N")
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user("least_stable(): " + text, CorrectnessWarning)
        return text

    def _tail_layout(self):
        """Layout of the pencil's vectors for the spectral-tail test (None: not applicable, the
        reason in ``_tail_why``, said by :meth:`admissible`)."""
        if not hasattr(self, "_tail"):
            from .spurious import tail_layout
            try:
                plan, group, reduced = self._layout_of
                self._tail, self._tail_why = tail_layout(plan, group, reduced)
            except Exception as exc:  # noqa: BLE001 -- detection only: no layout, no flag, said by admissible
                self._tail = None
                self._tail_why = f"spectral-tail test not run ({type(exc).__name__}: {exc})"
        return self._tail

    def _values(self, values: Mapping[str, Any]) -> tuple[dict, list[str]]:
        """``values`` completed by the model's declared values (native layer), with the names
        taken from the model (logged)."""
        out = dict(values)
        used = []
        for p in self.params:
            if p.name not in out and p.name in self.declared:
                out[p.name] = self.declared[p.name]
                used.append(f"{p.name} = {self.declared[p.name]:g}")
        return out, used

    def least_stable(self, *, growth: Any = None, select=None, **values) -> TrackedMode:
        """Full QZ, admissible modes (``select`` and the drift test of :meth:`set_drift`,
        logged), the one of largest growth, tracked once more to get its left vector.
        ``growth``: 'real', 'imag' or a callable of sigma; None (default): the convention
        declared with the eigenvalue or read off its name (``GROWTH_BY_NAME``), else refused."""
        g, gnote = self.resolve_growth(growth)
        values, used = self._values(values)
        r = self._solve(values)
        keep, knote = self.admissible(r, values, select, growth=g)
        if not keep.any():
            raise ConvergenceError(f"no admissible mode at {values} ({knote})",
                                   fix="widen select=, check the drift resolution, or raise N (every mode failing "
                                       "the spectral-tail test is unresolved; spurious='none' "
                                       "turns that test off)")
        gv = np.array([g(v) for v in r.values])
        i = int(np.argmax(np.where(keep, gv, -np.inf)))
        m = self._polished(r, i, values)
        pnote = self.check_path(values, m.sigma, g, select)
        doubt = self._judge_pairing(r, i, m, "the least stable mode")
        aside, _, far = self._faster_aside(r, i, keep, g, f"the mode returned at {_fmt_values(values)}")
        if aside:
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user("least_stable(): " + aside, CorrectnessWarning)
        rounded = self._judge_rounding(r, i, "the least stable mode")
        m.note = "; ".join(t for t in (m.note, doubt, rounded, aside, far, knote, gnote, (
            "declared values of the model: " + ", ".join(used)) if used else "", pnote) if t)
        self._judge_resolution(m, "the least stable mode")
        return m

    def _polished(self, r: EVPResult, i: int, values: Mapping[str, Any]) -> TrackedMode:
        """The mode ``i`` of the spectrum ``r`` at ``values`` after one :meth:`_track` there (left vector,
        last digits). At a defective or nearly defective eigenvalue (two modes with almost one
        eigenvector) Newton has no regular system to solve: the QZ pair is returned as it is, without a
        left vector, and a CorrectnessWarning says so."""
        try:
            return self._track(r.values[i], r.vectors[:, i], **values)
        except np.linalg.LinAlgError as err:
            note = (f"{self.problem.eigenvalue.name} = {r.values[i]:.10g} is a defective or nearly defective "
                    "eigenvalue (two modes with almost one eigenvector): the QZ eigenpair is returned "
                    "without Newton refinement and without a left vector (no sensitivity); its error is of "
                    "the order of the square root of rounding times the size of the pencil, or more "
                    f"({err})")
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user(f"least_stable() at {_fmt_values(values)}: " + note, CorrectnessWarning)
            return TrackedMode(complex(r.values[i]), r.vectors[:, i], None, float(r.residuals[i]), 0,
                               dict(values), note)

    def _contour_companion(self, factor: float = 0.5):
        """The same pencil on a path whose shift is ``factor`` times each map's ``contour`` (0.5:
        half as much, -1: the opposite side; None when no map is shifted), built once per factor;
        ``_companion_why`` says why it could not be built."""
        cache = self.__dict__.setdefault("_companions", {})
        if factor in cache:
            return cache[factor]
        from ..ir.maps import is_mapped
        self._companion_why = ""
        cache[factor] = None
        shifted = [b for v in self.source.variables for b in getattr(v.domain, "bases", ())
                   if is_mapped(b) and b.map.contour]
        if not shifted:
            return None
        if self.derived:
            self._companion_why = ("path independence not checked: declared derived coordinates "
                                   "(derived=) are not rebuilt on the second path")
            return None
        import copy
        src, ncc, params, fixed, wn, group = copy.deepcopy(
            (self.source, self.ncc, self.params, self.fixed, self.wavenumbers, self._group))
        seen = set()
        for v in src.variables:
            for b in getattr(v.domain, "bases", ()):
                if is_mapped(b) and b.map.contour and id(b.map) not in seen:
                    seen.add(id(b.map))
                    b.map.contour = b.map.contour * factor
        src._compared_only = True
        cache[factor] = ParametricEVP(src, params, ncc=ncc, group=group, reduced=self.reduced,
                                      fixed=fixed, ncc_cutoff=self.ncc_cutoff,
                                      ncc_tail_tol=self.ncc_tail_tol, wavenumbers=wn,
                                      spurious=self.spurious)
        return cache[factor]

    def check_path(self, values: Mapping[str, Any], sigma: complex, growth: Callable,
                   select=None) -> str:
        """Path independence of a mode selected on a deformed contour (``contour=`` of a mapped
        basis), judged on the growth. A constant shift of the path is valid only
        when it does not cross the critical point of the mode (U' > 0 for a shift down); on the
        wrong side the decaying mirror of an unstable mode is returned in its place (U = -tanh y,
        contour = 0.4: -0.375i for +0.375i; with stratification J = 0.1 .. 0.248 the half path
        holds the mirror too, so comparing with it alone accepted -c_i: review r051s2_adv, A).
        Three tests, each refused with SpectralError:

        1. Found again on the path shifted by half as much: the nearest eigenvalue there lies
           within d <= max(PATH_TOL s, min(PATH_SEPARATION x its distance to the next eigenvalue,
           PATH_DRIFT s)), s = max(|sigma|, the median modulus of that spectrum). d is the
           discretization difference of the two paths measured on this mode (4.2e-7 .. 4.4e-4 on
           the Taylor-Goldstein gallery cases, next eigenvalue >= 0.115 away; run r051s2_probe1).
        2. No admissible mode on the half path grows faster than growth(sigma) + 2 d + PATH_TOL s.
        3. The opposite side (the path shifted by -contour): with real coefficients the
           eigenvalues of the undeformed problem come in mirror pairs of opposite growth (c and
           conj(c) for growth = Im c; s and -conj(s) for growth = Re s), and the side that crosses
           the critical point holds the other member. When the mirror of sigma is found there
           (test 1's tolerance) and grows faster than sigma by more than twice its own distance
           to the mirror plus the tolerance of test 2, sigma is the decaying member: the contour
           is on the wrong side. Not applied for a growth given as a callable (logged).

        The sentence for the log is returned ("" without a deformed path)."""
        comp = self._contour_companion(0.5)
        if comp is None:
            return getattr(self, "_companion_why", "")
        from .._scales import spectral_scale

        def found(vals: np.ndarray, target: complex) -> tuple[int, float, float]:
            """(index of the nearest, its distance, the tolerance of test 1)."""
            dist = np.abs(vals - target)
            order = np.argsort(dist)
            if not order.size:
                return -1, np.inf, 0.0
            sc = max(abs(sigma), spectral_scale(vals))
            gap = float(dist[order[1]]) if order.size > 1 else np.inf
            tol = max(PATH_TOL * sc, min(PATH_SEPARATION * gap, PATH_DRIFT * sc))
            return int(order[0]), float(dist[order[0]]), tol

        def refuse(what: str):
            raise SpectralError(
                f"deformed contour: the mode {sigma:.10g} selected at {dict(values)} is not "
                "independent of the path: " + what,
                why="a constant shift of the path is valid only when it does not cross the "
                    "critical point of a mode: with U' < 0 at the critical layer the shift must "
                    "be upward (contour < 0), with U' of both signs no constant shift is valid",
                fix="reverse the sign of contour= where the base flow decreases, or use "
                    "contour=0 with a viscous problem")

        rc = comp._solve(values)
        g0 = growth(sigma)
        _, d, tol = found(rc.values, sigma)
        if d > tol:
            refuse(f"on the path shifted by half as much it is not found again (nearest {d:.1e} "
                   f"away, tolerance {tol:.1e}: PATH_TOL = {PATH_TOL:g} relative, "
                   f"PATH_SEPARATION = {PATH_SEPARATION:g} of the distance to the next eigenvalue, "
                   f"at most PATH_DRIFT = {PATH_DRIFT:g} relative)")
        sc = max(abs(sigma), spectral_scale(rc.values))
        tol_g = 2 * d + PATH_TOL * sc
        if self.drift is None:
            keep, _ = comp.admissible(rc, dict(values), select, growth=growth)
            if keep.any():
                gmax = float(max(growth(v) for v in rc.values[keep]))
                if gmax > g0 + tol_g:
                    refuse(f"on the path shifted by half as much an admissible mode grows faster "
                           f"(growth {gmax:.6g}, {gmax - g0:.1e} above, tolerance {tol_g:.1e})")
        # the mirror of sigma: growth reversed, the other part kept
        if growth(1j) == 1 and growth(1) == 0:
            mirror = np.conj(sigma)
        elif growth(1) == 1 and growth(1j) == 0:
            mirror = -np.conj(sigma)
        else:
            return (f"path independence checked: the mode found again within {d:.1e} on the path "
                    "shifted by half the contour, and no admissible mode less stable there "
                    f"(growth tolerance {tol_g:.1e}); side of the contour not checked (growth "
                    "given as a callable: its mirror is not known)")
        opp = self._contour_companion(-1.0)
        side = "side of the contour not checked (no opposite path)"
        flat = self._contour_companion(0.0)
        real, why_real = (False, "no undeformed path") if flat is None else \
            _real_up_to_phases(*flat.matrices(**values))
        if opp is not None and not real:
            side = ("side of the contour not checked: the undeformed pencil is complex "
                    f"({why_real}), so its eigenvalues need not come in mirror pairs")
        elif opp is not None:
            ro = opp._solve(values)
            j, dm, tol_m = found(ro.values, mirror)
            if j >= 0 and dm <= tol_m:
                gm = float(growth(ro.values[j]))
                if gm > g0 + 2 * dm + tol_g:
                    refuse(f"on the opposite side of the path its mirror {ro.values[j]:.10g} is "
                           f"found (within {dm:.1e}) and grows faster (growth {gm:.6g} against "
                           f"{g0:.6g}): the contour is on the wrong side of the critical point "
                           "and the decaying member of a mirror pair was selected")
                side = (f"its mirror on the opposite side of the path found within {dm:.1e}, "
                        f"growth {gm:.6g}: not larger")
            else:
                side = "its mirror is not on the opposite side of the path"
        return (f"path independence checked: the mode found again within {d:.1e} on the path "
                "shifted by half the contour, no admissible mode less stable there (growth "
                f"tolerance {tol_g:.1e}); {side}")

    def _mode_tail(self, x: np.ndarray) -> float | None:
        """Spectral tail of the vector ``x`` of this pencil (None when the tail test does not
        apply: spurious='none', no tau, no wall-normal axis)."""
        if self.spurious != "tail":
            return None
        layout = self._tail_layout()
        if layout is None:
            return None
        from .spurious import spectral_tails
        x = np.asarray(x).reshape(-1, 1)
        return float(spectral_tails(layout, x, self._unit_scale(x.shape[0]))[0])

    def _unit_scale(self, n: int):
        """Unit factor of each vector entry for the spectral-tail test (the unknowns are
        compared in their own units), from the pencil at the base values; None if unavailable."""
        if not hasattr(self, "_uscale"):
            from .._kernels.pencil import pencil_groups
            from .spurious import unit_scale
            gm = self.gm0
            self._uscale = unit_scale(gm.L, gm.M, pencil_groups(gm) if hasattr(gm, "rows")
                                      else None, gm.L.shape[1])
        u = self._uscale
        return u if u is not None and u.shape == (n,) else None

    def _judge_resolution(self, m: TrackedMode, what: str) -> None:
        """Y1: without a drift pencil, the tail of the selected mode ``m`` against
        ``UNRESOLVED_TAIL_TOL``; above it ``m.unresolved_note`` and one ResolutionWarning."""
        if self.drift is not None:
            return
        from .spurious import tail_level
        self._judge_tail(m, what, tail_level(self._tail_layout())[1], tail_level(self._tail_layout()))

    def _judge_tail(self, m: TrackedMode, what: str, level: float,
                    named: tuple[str, float] | None = None) -> None:
        """Set ``m.tail``; above ``level``, ``m.unresolved_note`` and one ResolutionWarning, which names the level ``named``."""
        m.tail = self._mode_tail(m.x)
        if m.tail is not None and m.tail > level:
            from ..errors import ResolutionWarning, _warn_user
            from .spurious import unresolved_sentence
            vals = ", ".join(f"{k} = {float(np.real(v)):.10g}" for k, v in m.values.items())
            m.unresolved_note = unresolved_sentence(
                f"{what} ({self.problem.eigenvalue.name} = {m.sigma:.10g} at {vals})", m.tail, level=named)
            _warn_user(m.unresolved_note, ResolutionWarning)

    def sensitivity(self, mode: TrackedMode, name: str) -> complex:
        """d sigma / d p = - y^H (dL + sigma dM) x / (y^H M x), with exact dL, dM.

        At a multiple (semisimple) eigenvalue the slopes of the branches are the eigenvalues of
        the projected derivative -(Y^H M X)^-1 Y^H (dL + sigma dM) X (:meth:`branch_slopes`); the
        tracked vector is one declared member of the eigenspace, so the quotient above is a
        branch slope only when that member is an eigenvector of the projected derivative. It is
        returned then; otherwise the scalar is refused with the slopes in the message (GPT
        numerical review GL6: I + p B with B^2 = 5 I gave +-1 for the slopes +-sqrt(5))."""
        if mode.y is None:
            raise ValueError("mode tracked without its left vector (track(..., left=True))")
        if mode.eigenspace is not None:
            K = self._projected_derivative(mode, name)
            off = float(np.abs(K[1:, 0]).max(initial=0.0))
            if off <= MULTIPLICITY_TOL * max(float(np.abs(K).max()), np.finfo(float).tiny):
                return complex(K[0, 0])
            from ..errors import SpectralError
            slopes = np.linalg.eigvals(K)
            raise SpectralError(
                f"sensitivity along {name}: sigma = {mode.sigma:.10g} has multiplicity "
                f"{K.shape[0]} and the tracked vector (a declared member of the eigenspace) is not "
                "on a branch: the branches through it have the slopes "
                + ", ".join(f"{v:.10g}" for v in slopes),
                why="at a multiple eigenvalue d sigma / dp is not one number: each branch has its "
                    "own slope, the eigenvalues of the derivative projected on the eigenspace",
                fix="ParametricEVP.branch_slopes(mode, name) for all of them, or track a mode "
                    "at a parameter value off the degeneracy")
        dL, dM = self.derivative(name, **mode.values)
        _, M = self.matrices(**mode.values)
        x, y = mode.x, mode.y
        return complex(-(y.conj() @ ((dL + mode.sigma * dM) @ x)) / (y.conj() @ (M @ x)))

    def _projected_derivative(self, mode: TrackedMode, name: str) -> np.ndarray:
        """-(Y^H M X)^-1 Y^H (dL + sigma dM) X on the eigenspace (X, Y) of a multiple mode."""
        X, Y = mode.eigenspace
        dL, dM = self.derivative(name, **mode.values)
        _, M = self.matrices(**mode.values)
        G = Y.conj().T @ (M @ X)
        D = Y.conj().T @ ((dL + mode.sigma * dM) @ X)
        return -np.linalg.solve(G, D)

    def branch_slopes(self, mode: TrackedMode, name: str) -> np.ndarray:
        """Slopes d sigma / dp of every branch through the eigenvalue of ``mode``: one value for a
        simple eigenvalue, the eigenvalues of the projected derivative at a semisimple multiple
        one (first-order perturbation theory; GPT numerical review GL6)."""
        if mode.eigenspace is None:
            return np.array([self.sensitivity(mode, name)])
        return np.linalg.eigvals(self._projected_derivative(mode, name))

    def explain(self) -> str:
        ex = ", ".join(f"{n}: exponents {e[0]}..{e[-1]} (nominal {self.p0[n]})"
                       for n, e in self.exponents.items())
        if self.derived:
            ex += "; declared functions of parameters (independent pencil coordinates, exact " \
                  "symbolic derivatives): " + ", ".join(f"{g} = {d}" for g, d in self.derived.items())
        if self._tau_rules:
            ex += "; divergence tau: coefficient 1, or at the values that need it the one of " \
                  "discretize (plan.explain()), with the same rule"
        if self.wavenumbers:
            ex += ("; wavenumber parameters " + ", ".join(
                f"k_{n} = {q.name}" for n, q in self.wavenumbers.items())
                + f" (matrices polynomial in k, index structure of group "
                  f"[{self.gm0.label.split(' [')[0]}], synthetic wavenumbers; the domain length "
                  "along these directions is not used)")
        return (f"ParametricEVP [{self.gm0.label}] size {self.gm0.shape}: {ex}; "
                f"{self.n_terms} coefficient matrices from {self.n_plans} plans at roots of unity "
                f"({self.n_dropped} matrices and {self.n_entries_dropped} entries at rounding level "
                f"discarded: |entry| <= {ENTRY_DROP_TOL:g} x its largest modulus over the plans; "
                "an evaluation where they could exceed RECON_TOL of the pencil is refused); "
                "reconstruction error at an "
                f"independent real point {self.recon_error:.1e} (refused above {RECON_TOL:.0e}); "
                f"{self.rank_check}; "
                + (f"WARNING: {self.data_note}; " if self.data_note else "")
                + "mode tracking: bordered Newton, declared defaults "
                f"TRACK_TOL = {TRACK_TOL:g}, TRACK_MAX_ITERATIONS = {TRACK_MAX_ITERATIONS}")


@dataclass
class CriticalPoint:
    """Neutral value of ``parameter`` (growth = 0), minimized over ``over`` if given."""

    parameter: str
    value: float
    over: dict
    mode: TrackedMode
    evaluations: int
    log: list[str] = dc_field(default_factory=list)
    growth: float = float("nan")          # growth(sigma) of the tracked mode at the critical point
    verified: bool = False                # full QZ confirmed the tracked mode is the least stable
    # resolution of the critical mode: "" or the warning
    # sentence (its tail exceeds UNRESOLVED_TAIL_TOL and no drift pencil checked it)
    unresolved_note: str = ""
    # minimum over ``over`` at an end of its interval (audit "assurances"): "" or the
    # warning sentence (a constrained minimum, not the critical value over every value of over)
    edge_note: str = ""
    # the growth convention used (a callable of sigma), so that verify() measures the growth of
    # the critical mode instead of reading the recorded value
    growth_rule: Callable[[complex], float] | None = dc_field(default=None, repr=False)
    # every sign change found by the scan of the bracket ({"bracket": (a, b), "returned": bool})
    # and the direction of the returned crossing (H7)
    crossings: list = dc_field(default_factory=list)
    direction: str = ""
    # estimated |error| of ``value`` from the rounding of the growth over its slope (at least the
    # requested tolerance when the slope is resolved), and the warning sentence when it is coarser
    # than requested ("" otherwise; review r051s2_adv, D-ii: multiple roots)
    accuracy: float = float("nan")
    accuracy_note: str = ""

    def __repr__(self) -> str:
        # one line (earlier versions: the dataclass repr printed every eigenvector)
        o = "".join(f", {k}={v:.10g}" for k, v in self.over.items())
        return (f"CriticalPoint({self.parameter}_c={self.value:.10g}{o}, growth "
                f"{self.growth:.1e}, residual {self.mode.residual:.1e}, verified={self.verified}"
                + (", CRITICAL MODE UNDER-RESOLVED" if self.unresolved_note else "")
                + (", MINIMUM AT THE EDGE OF over" if self.edge_note else "")
                + (f", ACCURACY ONLY {self.accuracy:.1e}" if self.accuracy_note else "")
                + "; .explain() for the log)")

    def explain(self) -> str:
        o = ", ".join(f"{k}={v:.10g}" for k, v in self.over.items())
        warn = [f"WARNING: {n}" for n in (self.edge_note, self.unresolved_note,
                                           self.accuracy_note) if n]
        return (f"CriticalPoint {self.parameter}_c = {self.value:.10g}" + (f" at {o}" if o else "")
                + f" ({self.evaluations} neutral-curve evaluations)\n  "
                + "\n  ".join(warn + self.log + [self.mode.explain()]))


def critical(pevp: ParametricEVP, parameter: str, *, bracket: tuple[float, float],
             growth: Callable[[complex], float] | str | None = None,
             select: Callable[[np.ndarray], np.ndarray] | None = None,
             over: Mapping[str, tuple[float, float]] | None = None,
             values: Mapping[str, float] | None = None, xtol: float = REQUIRED,
             start: float | None = None, over_start: float | None = None,
             atol: float | None = None, over_points: int = OVER_SCAN_POINTS) -> CriticalPoint:
    """Neutral ``parameter`` (growth(sigma) = 0 for the least stable selected mode).

    ``growth`` (None by default): the convention declared with the eigenvalue
    (``m.eigenvalue("c", growth="imag")``) or read off its name (``GROWTH_BY_NAME``: ``s``,
    ``sigma`` -> Re, phase speed ``c`` -> Im), logged; an undeclared name is refused. Parameters
    of the pencil missing from ``values`` take the model's declared values (native layer, logged).

    The least stable mode is chosen once by a full QZ among the admissible modes (the drift test
    of ``m.parametric(N, over, drift=N2, drift_tol=)`` / ``P.set_drift``, which removes the modes not
    found again at the finer resolution, and/or ``select``; the counts are logged), then
    followed by bordered Newton; the neutral value is found by Newton on growth with the exact
    sensitivity, safeguarded by the bracket. With ``over`` the neutral value is minimized over
    one other parameter: it is computed at ``over_points`` equally spaced points of the interval
    (ends included; the least stable mode is selected afresh at each), every local minimum of
    that scan is refined by bounded Brent between its neighbours, and the smallest refined value
    is returned; the log lists the local minima found. A minimum narrower than the scan spacing
    can be missed (raise ``over_points``). The final mode is re-checked against a full QZ: if
    another admissible mode is less stable there, the result is refused. ``verified`` refers to
    that check of the mode at the returned point.

    ``start`` is where the mode is first selected and Newton starts (default: the bracket
    midpoint, logged as such); ``over_start``, if given, is added to the points of the ``over``
    scan. Convergence: |dp| <= xtol |p| + atol, with atol = 1e-3 xtol (hi - lo)
    unless given (declared in the log): a pure relative test never ends at p = 0. ``xtol`` has no
    default: it sets how many digits of the critical value are returned.
    """
    xtol = require(xtol, "xtol", where="critical()", suggest="xtol=1e-9",
                   why="xtol is the relative precision of the returned critical value (Newton and "
                       "Brent stop at |dp| <= xtol |p| + atol): how many digits you get is your "
                       "choice; 1e-9 is ample for a neutral curve, 1e-6 for a quick survey")
    growth, gnote = pevp.resolve_growth(growth)
    (oname, (olo, ohi)), = (over or {"_": (None, None)}).items()
    if over is None:
        oname = None
    skip = {parameter} | ({oname} if oname else set())
    values, used = pevp._values({**{p.name: None for p in pevp.params if p.name in skip},
                                 **dict(values or {})})
    values = {k: v for k, v in values.items() if k not in skip}
    lo, hi = bracket
    if not lo < hi:
        raise OptionError(f"critical(): bracket={bracket} must satisfy lo < hi",
                          fix=f"bracket=({min(lo, hi)!r}, {max(lo, hi)!r})")
    p_start = 0.5 * (lo + hi) if start is None else float(start)
    if not lo <= p_start <= hi:
        raise OptionError(f"critical(): start {p_start} lies outside the bracket {bracket}",
                          fix="a start inside the bracket, or no start (bracket midpoint)")
    atol = 1e-3 * xtol * (hi - lo) if atol is None else float(atol)
    log: list[str] = [
        f"start: {parameter} = {p_start:.10g} ({'bracket midpoint (default)' if start is None else 'given'})"
        + (f", {oname} = {over_start:.10g} (given)" if oname is not None and over_start is not None else ""),
        f"tolerance: |d{parameter}| <= {xtol:g} |{parameter}| + {atol:.3g}",
        gnote] + (["declared values of the model: " + ", ".join(used)] if used else [])
    state: dict = {}
    count = [0]
    spectra: dict = {}         # values -> _Leading: no spectrum is computed twice in one call
    hidden: list = []          # (parameter value, over value, sentence): points where the sign of the growth is lost
    blind: list = []           # parameter values where no mode passed the filters
    neutrals: dict = {}        # over value -> (neutral value, mode, the state it left)

    def leading(vals) -> _Leading:
        key = _values_key(vals)
        if key not in spectra:
            r = pevp._solve(vals)
            keep, knote = pevp.admissible(r, vals, select, growth=growth)
            g = np.array([growth(s) for s in r.values])
            i = int(np.argmax(np.where(keep, g, -np.inf))) if keep.any() else -1
            # without a kept mode there is no spectrum to tell the tau modes by, and no sign was read
            text, lost, _ = ("", False, "") if i < 0 else pevp._faster_aside(
                r, i, keep, growth, f"the mode selected at {_fmt_values(vals)}")
            if i < 0:
                blind.append(float(np.real(vals[parameter])))
            if lost:
                hidden.append((float(np.real(vals[parameter])), vals.get(oname), text))
            spectra[key] = _Leading(r.values, keep, knote, g, i,
                                    None if i < 0 else r.vectors[:, i].copy(), text if lost else "")
        return spectra[key]

    def least_stable(vals) -> TrackedMode:
        r = leading(vals)
        knote = r.note
        if r.index < 0:
            raise ConvergenceError(f"critical(): no admissible mode at {vals} ({knote})",
                                   fix="widen select=, check the drift resolution, or raise N (every mode failing "
                                       "the spectral-tail test is unresolved; spurious='none' "
                                       "turns that test off)")
        if "filter" not in state and knote:
            state["filter"] = knote
        pevp._remember(vals, r.vector)
        try:
            return pevp._track(r.values[r.index], r.vector, **vals)
        except np.linalg.LinAlgError as err:
            raise ConvergenceError(
                f"critical(): the least stable mode at {_fmt_values(vals)}, {pevp.problem.eigenvalue.name} = "
                f"{r.values[r.index]:.10g}, is a defective or nearly defective eigenvalue",
                why="two modes have almost one eigenvector there, so Newton has no regular system to "
                    f"solve and the mode cannot be followed ({err})",
                fix="least_stable() returns that mode as computed; read the sign of its growth on both "
                    "sides of the threshold, or remove the coupling that makes the pair defective") from err

    def growth_at(q: float, mode: TrackedMode, vals: dict) -> float:
        return float(growth(pevp._track(mode.sigma, mode.x, left=False,
                                       **{**vals, parameter: q}).sigma))

    def max_growth(vals) -> float:
        """Growth of the least stable admissible mode at ``vals`` (full QZ; -inf if none)."""
        return leading(vals).largest_growth()

    def check_ends(vals, scan: bool = True) -> None:
        """The envelope (growth of the least stable admissible mode, full QZ) at both ends and at
        BRACKET_SCAN_POINTS interior points of the bracket, on every call (-PH4: the
        inner calls of over= checked the ends only, and Newton from the midpoint returned the
        neutral point of the mode least stable there: an island of instability at lower values,
        or a second lobe with another slope, was missed). The sign changes name the sub-brackets
        holding neutral points. The growth of the same sign at both ends is refused, with the
        sub-brackets named, even when the scan finds sign changes inside (with values=
        Newton started at the midpoint and returned the upper-branch neutral point Re = 31956 of
        Orr-Sommerfeld at alpha = 1 as verified, with the growth negative at both ends of
        (5000, 40000); two neutral points are inside, and which branch is meant is the caller's
        choice). A sign change twice between two scan points is not seen (said in the
        log)."""
        geo = lo > 0 and hi >= 4 * lo           # wide positive brackets (Re, Ra): geometric scan
        qs = (np.geomspace if geo else np.linspace)(lo, hi, BRACKET_SCAN_POINTS + 2)
        qs[0], qs[-1] = lo, hi
        gs = [max_growth({**vals, parameter: float(q)}) for q in qs]
        lost = [(float(q), t) for q in qs if (t := leading({**vals, parameter: float(q)}).sign_lost)]
        g_lo, g_hi = gs[0], gs[-1]
        state["ends_g"] = (g_lo, g_hi)
        cross = _sign_changes(qs, gs)
        state["scan"] = (qs, gs, cross)
        state["ends"] = (f"bracket ends (least stable admissible mode, full QZ): growth "
                         f"{g_lo:.3e} at {parameter} = {lo:.10g}, {g_hi:.3e} at {parameter} = "
                         f"{hi:.10g}; {len(cross)} sign change(s) at the {len(qs)} scan points")
        if cross and np.sign(g_lo) * np.sign(g_hi) <= 0:
            return
        raise _bracket_error(parameter, lo, hi, g_lo, g_hi, gnote, vals,
                             select is None and pevp.drift is None,
                             what="the least stable admissible mode", crossings=cross,
                             scan=len(qs), lost=lost)

    def refine(vals, a: float, b: float, ga: float, gb: float) -> tuple[float, TrackedMode]:
        """The neutral point in the sub-bracket (a, b) of a sign change of the envelope. The mode
        is selected afresh at the end where the envelope is larger (the unstable end) and
        followed; its root is accepted only when a full QZ there finds no admissible mode less
        stable. Otherwise (a mode switch inside the sub-bracket, or tracking that fails near an
        exceptional point) the envelope itself is bisected, a full QZ at each
        point, and the mode is selected at the root."""
        tol_p = xtol * max(abs(a), abs(b)) + atol

        def polish(p: float, m: TrackedMode) -> tuple[float, TrackedMode]:
            """Newton steps on growth with the exact sensitivity after Brent, inside (a, b): Brent
            stops within tol_p of the root, so the growth there is slope x tol_p (5e-11 at the
            Brusselator Turing point for xtol = 1e-9); one Newton step leaves the square of it, as
            the Newton iteration of earlier versions did. A step that leaves (a, b),
            does not decrease |growth| or cannot be taken (multiple eigenvalue) is not applied."""
            for _it in range(CRITICAL_MAX_ITERATIONS):
                g0 = growth(m.sigma)
                if g0 == 0:
                    break
                try:
                    ds = pevp.sensitivity(m, parameter)
                except (SpectralError, ValueError):
                    break
                dg = growth(m.sigma + ds) - growth(m.sigma)       # growth is R-linear in sigma
                if dg == 0 or not np.isfinite(dg):
                    break
                pn = p - g0 / dg
                if not (min(a, b) <= pn <= max(a, b)):
                    break
                try:
                    mn = pevp._track(m.sigma, m.x, **{**vals, parameter: pn})
                except (ConvergenceError, sl.LinAlgError, np.linalg.LinAlgError):
                    break
                if not abs(growth(mn.sigma)) < abs(g0):
                    break
                p, m = pn, mn
            return p, m
        pe = a if ga >= gb else b
        try:
            mode = least_stable({**vals, parameter: pe})

            done: dict = {}                       # brentq evaluates both ends again

            def gfun(q, mode=mode, done=done):
                if float(q) not in done:
                    done[float(q)] = growth_at(q, mode, vals)
                return done[float(q)]
            fa, fb = gfun(a), gfun(b)
            if np.sign(fa) * np.sign(fb) <= 0:
                p = a if fa == 0 else b if fb == 0 else so.brentq(gfun, a, b, xtol=tol_p)
                m = pevp._track(mode.sigma, mode.x, **{**vals, parameter: p})
                p, m = polish(p, m)
                from .._scales import spectral_floor
                r = leading(m.values)
                gmax = r.largest_growth()
                if gmax <= growth(m.sigma) + MODE_SWITCH_TOL * max(abs(m.sigma),
                                                                   spectral_floor(r.values)):
                    return p, m
                state.setdefault("notes", []).append(
                    f"mode switch in ({a:.6g}, {b:.6g}): the envelope was bisected")
        except (ConvergenceError, sl.LinAlgError, np.linalg.LinAlgError) as err:
            state.setdefault("notes", []).append(
                f"tracking in ({a:.6g}, {b:.6g}) stopped ({type(err).__name__}: an exceptional "
                "point or a mode switch): the envelope was bisected")
        p = so.brentq(lambda q: max_growth({**vals, parameter: float(q)}), a, b, xtol=tol_p)
        return polish(p, least_stable({**vals, parameter: p}))

    def neutral(ov=None, fresh: bool = False, scan: bool = False) -> tuple[float, TrackedMode]:
        """The lowest neutral value of ``parameter`` in the bracket (at ``ov`` of over=): every
        sign change of the envelope scan is a candidate, the lowest is refined and verified."""
        count[0] += 1
        if ov is not None and ov in neutrals:        # the start of a refinement, and the minimum found
            p, mode, left = neutrals[ov]
            mode = replace(mode, values={**mode.values, oname: ov})     # the number as the caller wrote it
            state.update(left, mode=mode)
            return p, mode
        vals = dict(values)
        if oname is not None:
            vals[oname] = ov
        check_ends(vals, scan)
        qs, gs, cross = state["scan"]
        # the side of instability, fixed at the first evaluation: unstable below
        # the neutral value (a viscosity, a diffusivity, 1/Re) makes the critical value the
        # largest neutral value, and the critical point over= a maximum, not a minimum
        if "sense" not in state:
            state["sense"] = -1.0 if (gs[0] > 0 and gs[-1] <= 0) else 1.0
        a, b = cross[0] if state["sense"] > 0 else cross[-1]
        i, j = int(np.searchsorted(qs, a)), int(np.searchsorted(qs, b))
        p, mode = refine(vals, a, b, gs[i], gs[j])
        state["p"], state["mode"] = p, mode
        if ov is not None:
            neutrals[ov] = p, mode, {k: state[k] for k in ("p", "mode", "ends_g", "scan", "ends")}
        return p, mode

    if oname is None:
        pc, mode = neutral(scan=True)
        ov_best = {}
    else:
        xatol_over = xtol * max(abs(olo), abs(ohi))
        x_best, scan_log = _minimize_over(neutral, oname, parameter, olo, ohi, over_points,
                                          over_start, xatol_over, lambda: state.get("ends_g"),
                                          sense=lambda: state.get("sense", 1.0))
        log += scan_log
        pc, mode = neutral(x_best, fresh=True, scan=True)
        ov_best = {oname: float(x_best)}
        # a bounded minimizer that stops at an end of over found no interior minimum there (audit
        # "assurances": Swift-Hohenberg over q in (1.2, 1.5) returned r_c = 0.1936 at
        # q = 1.2 as the critical point, verified, for r_c = 0 at q = 1): said, never hidden
        # The bounded Brent never evaluates an end: it stops within about its own tolerance
        # (3 (xatol + sqrt(eps) |end|), scipy fminbound) of it, so the edge test includes that
        # distance (review of the audit: with xtol = 1e-6 the minimum stopped 5.9e-7
        # from q = 1.2, beyond 1e-6 x the width 0.3, and was not said)
        x_ov, width = float(x_best), float(ohi - olo)
        end = olo if x_ov - olo <= ohi - x_ov else ohi
        edge_tol = max(OVER_EDGE_FRACTION * width,
                       3 * (xatol_over + np.sqrt(np.finfo(float).eps) * abs(end)))
        if abs(x_ov - end) <= edge_tol:
            ext = "minimum" if state.get("sense", 1.0) > 0 else "maximum"
            edge_note = (f"the {ext} over {oname} lies at the end {oname} = {end:.10g} of the "
                         f"declared interval ({olo:.10g}, {ohi:.10g}) (within {edge_tol:.2g}: "
                         f"OVER_EDGE_FRACTION = {OVER_EDGE_FRACTION:g} of its width, or the "
                         f"minimizer's tolerance): a constrained {ext}, not a {ext} of "
                         f"the neutral curve; the critical {parameter} over every {oname} may lie "
                         f"outside: widen over= around {end:.6g}")
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user(edge_note, CorrectnessWarning)
        else:
            edge_note = ""
    # every sign change of the scan, and the direction of the returned one (H7)
    qs, gs, cross = state.get("scan", ((), (), []))
    # the least stable branch at a multiple eigenvalue (GL6: sensitivity() refuses a scalar
    # there when the tracked member is not on a branch)
    dgdp = max(growth(mode.sigma + v) - growth(mode.sigma)
               for v in pevp.branch_slopes(mode, parameter))
    direction = ("growth increases through 0 as " + parameter + " increases" if dgdp > 0 else
                 "growth decreases through 0 as " + parameter + " increases" if dgdp < 0 else
                 "growth flat at the crossing")
    crossings = [{"bracket": c, "returned": c[0] <= pc <= c[1]} for c in cross]
    scan_line = (f"scan of {len(qs)} points of the bracket (BRACKET_SCAN_POINTS = "
                 f"{BRACKET_SCAN_POINTS} interior): {len(cross)} sign change(s) of the growth of the "
                 "least stable admissible mode, in " + ", ".join(f"({a:.6g}, {b:.6g})" for a, b in cross)
                 + f"; the returned {parameter}_c = {pc:.10g}: {direction}")
    log.append(scan_line)
    log += list(dict.fromkeys(state.get("notes", [])))
    if len(cross) > 1:
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(f"critical(): the growth changes sign {len(cross)} times in the bracket "
                   f"({lo:.6g}, {hi:.6g}) at the scan points; the returned {parameter}_c = {pc:.10g} "
                   f"is the {'lowest' if state.get('sense', 1.0) > 0 else 'highest (unstable below)'} ({direction}): the others are listed in "
                   "CriticalPoint.crossings",
                   CorrectnessWarning)
    # verification: full QZ at the critical point, tracked mode must be the least stable one
    r = pevp._solve(mode.values)
    keep, cnote = pevp.admissible(r, mode.values, select, growth=growth)
    g = np.array([growth(s) for s in r.values])
    gmax = float(np.max(np.where(keep, g, -np.inf)))
    from .._scales import spectral_floor
    if gmax > growth(mode.sigma) + MODE_SWITCH_TOL * max(abs(mode.sigma), spectral_floor(r.values)):
        # typed (a local import of ConvergenceError here made the name local to
        # critical(), and its closures raised NameError instead of ConvergenceError); (review H15; ConvergenceError is a RuntimeError, as before)
        raise ConvergenceError(f"mode switch: another admissible mode has growth {gmax:.3e} > 0 at "
                               f"the critical point {mode.values}",
                               why="the tracked mode is not the least stable admissible mode there, "
                                   "so its neutral point is not the critical point",
                               fix="track the other mode (start the search near it), or narrow "
                                   "the range searched")
    # deformed contour: the critical mode must not depend on the path
    pnote = pevp.check_path(mode.values, mode.sigma, growth, select)
    if pnote:
        log.append(pnote)
    # modes set aside by the filters (tail flag, drift pencil) that grow faster than the critical
    # mode there (an under-resolved physical instability at r = 1e-4 was flagged and
    # r_c = 6.467 of another mode returned as verified): said, warned, and verified is False
    aside = ~keep & np.isfinite(g)
    # (r is the spectrum at the values of the mode: the nearest kept eigenvalue is the mode itself)
    here = int(np.argmin(np.where(keep, np.abs(r.values - mode.sigma), np.inf)))
    unseen, _, far = pevp._faster_aside(r, here, keep, growth, f"the critical mode at {parameter}_c = {pc:.10g}")
    if keep.any():             # far outside the kept spectrum: those that _faster_aside names, only
        from .spurious import SET_ASIDE_FAR
        chosen = np.ones(keep.size, bool) if select is None else np.asarray(select(r.values), bool)
        aside &= (chosen & ~r._far) | (np.abs(r.values) <= SET_ASIDE_FAR * float(np.abs(r.values[keep]).max()))
    aside &= ~r._rounded
    verified = True
    if aside.any() and float(g[aside].max()) > growth(mode.sigma) + MODE_SWITCH_TOL * max(
            abs(mode.sigma), spectral_floor(r.values)):
        j = int(np.argmax(np.where(aside, g, -np.inf)))
        verified = False
        msg = (f"critical(): at {parameter}_c = {pc:.10g} a mode set aside by the spurious-mode "
               f"filters ({cnote or 'select='}) grows faster than the critical mode: "
               f"{r.values[j]:.10g} (growth {g[j]:.6g}); an under-resolved physical mode is set "
               "aside as a spurious one is, so this neutral point is not established (raise N, "
               "or the drift resolution)")
        log.append(msg)
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(msg, CorrectnessWarning)
    # the critical mode among more kept modes than finer eigenvalues: not established
    doubt = pevp._judge_pairing(r, here, mode, f"the critical mode at {parameter}_c = {pc:.10g}")
    if doubt:
        verified = False
        log.append(doubt)
    # a faster resolved mode of the finer grid, at the critical point itself
    if far:
        log.append(far)
    if verified and unseen:
        verified = False
        log.append(unseen)
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user("critical(): " + unseen, CorrectnessWarning)
    # the growth read as negative on the stable side of the critical point, where another mode grows: the
    # onset may lie there (seen at the points computed by the search, those of over= included)
    sense = state.get("sense", 1.0)

    def onset(ov) -> float:    # of the same value of over=: its curve may lie above pc and the hidden mode below
        return pc if oname is None else neutrals[ov][0] if ov in neutrals else sense * np.inf

    side = [(q, t) for q, ov, t in hidden if (onset(ov) - q) * sense > 0]
    if side:
        verified = False
        msg = (f"critical(): the critical value may lie before {parameter}_c = {pc:.10g}: at {len(side)} of the points "
               f"computed on the stable side{'' if oname is None else ' of the neutral curve'} the mode selected does "
               f"not grow and another one does. At "
               f"{parameter} = {side[0][0]:.10g}: {side[0][1]}")
        log.append(msg)
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(msg, CorrectnessWarning)
    if blind:
        log.append(f"no admissible mode at {len(blind)} of the points computed ({parameter} from {min(blind):.6g} to "
                   f"{max(blind):.6g}): the growth is not known there (raise N or the drift resolution)")
    if select is None and pevp.drift is None:
        if pevp.spurious != "tail":
            what = "no spurious-mode rejection (spurious='none')"
        elif pevp._tail_layout() is None:
            what = ("no spurious-mode rejection: " + (pevp._tail_why or "the spectral-tail test "
                                                      "does not apply (no tau)"))
        else:
            what = "spurious modes: spectral-tail test only"
        log.append(what
                   + " (no drift pencil, no select): m.parametric(N, over, drift=N2, drift_tol=) "
                   "or P.set_drift(...) is the stronger filter")
    log += [state.get("ends", ""), state.get("filter", ""),
            ("at the critical point: " + cnote) if "set aside" in cnote else "", pevp.explain(),
            f"verification: full QZ at the critical point, tracked mode is the least stable "
            f"admissible one (max growth {gmax:.1e}), residual {mode.residual:.1e}"]
    # Y1 (earlier versions: N = 24 OS gave Re_c = 5037.6 for 5772.2 as a normal
    # result): without a drift pencil, the tail of the critical mode is printed and judged
    pevp._judge_resolution(mode, f"the critical mode at {parameter}_c = {pc:.10g}")
    if mode.tail is not None:
        from .spurious import tail_level
        tail_name, tail_bar = tail_level(pevp._tail_layout())
        log.append(f"spectral tail of the critical mode {mode.tail:.1e} (under-resolved above "
                   f"{tail_name} = {tail_bar:g}; the residual does not show it)")
    # achieved accuracy (review r051s2_adv, D-ii: a triple root (r - 1)^3 returned r_c = 1.0000072
    # for xtol = 1e-9 with nothing said): the rounding of the growth over its slope at the root
    acc, acc_note = _achieved_accuracy(lambda q: growth_at(q, mode, _fixed_values(values, oname, ov_best)),
                                       float(pc), growth(mode.sigma), dgdp, xtol * abs(pc) + atol,
                                       lo, hi, parameter)
    if acc_note:
        log.append(acc_note)
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(acc_note, CorrectnessWarning)
    cp = CriticalPoint(parameter, float(pc), ov_best, mode, count[0], [s for s in log if s],
                       float(growth(mode.sigma)), verified, mode.unresolved_note,
                       edge_note if oname is not None else "", growth, crossings, direction)
    cp.accuracy, cp.accuracy_note = acc, acc_note
    return cp


@dataclass
class _Leading:
    """What critical() keeps of the spectrum at one set of values: the eigenvalues, which are
    admissible (and the sentence about it), their growth, and the admissible mode of largest growth
    (``index``, -1 if none, with its vector)."""

    values: np.ndarray
    keep: np.ndarray
    note: str
    growth: np.ndarray
    index: int
    vector: np.ndarray | None
    sign_lost: str = ""        # what to say when that mode does not grow and one set aside does

    def largest_growth(self) -> float:
        return float(self.growth[self.index]) if self.index >= 0 else -np.inf


def _values_key(values: Mapping[str, Any]) -> tuple:
    """Hashable key of a set of parameter values, exact (no two different values share one)."""
    return tuple(sorted((k, complex(v)) for k, v in values.items()))


def _fixed_values(values: Mapping[str, float], oname: str | None, ov_best: dict) -> dict:
    """The fixed values of the other parameters at the returned critical point."""
    return {**dict(values), **({oname: ov_best[oname]} if oname is not None else {})}


#: Points p + j h (j = +-1, +-2, h = the requested tolerance) where the growth is evaluated to
#: measure its rounding at the critical point (:func:`_achieved_accuracy`).
ACCURACY_PROBES = (-2, -1, 1, 2)
#: At the edge d of the interval where the sign of the growth is not settled, a simple root has
#: |growth| <= |slope| (d + e), e <= d the error of the computed root, so at most 2 |slope| d; a
#: multiple root has |growth| far above |slope| d (the slope at the computed root vanishes with
#: the error: 6 for the triple root of the tests). Above this ratio the root is called multiple.
MULTIPLE_ROOT_RATIO = 3.0


def _achieved_accuracy(g_at: Callable[[float], float], p: float, g0: float, slope: float,
                       requested: float, lo: float, hi: float, parameter: str) -> tuple[float, str]:
    """(estimated |error| of the critical value, warning sentence or ""). The growth is evaluated
    at p + j h (j in ACCURACY_PROBES, h = the requested tolerance, inside the bracket); its
    scatter about a straight line is the rounding level of the growth there (the eigenvalue
    solver and the coefficients of the problem alike: (r - 1)^3 written expanded cancels to
    about 1e-15). The error of the root is that rounding over the exact slope dgrowth/dp (from
    the sensitivity), at least the requested tolerance. A simple root has a slope far above the
    rounding and nothing is said; at a multiple root the slope vanishes (error ~ rounding^(1/m)),
    the first-order estimate is replaced by the half-width of the interval about p where the sign
    of the growth is not settled (|growth| <= 3 x rounding), found by doubling, and the achieved
    accuracy is stated with a CorrectnessWarning. The accuracy returned is never below the
    requested tolerance (the bracket search stops there) nor below the first-order estimate. The
    warning calls the root multiple only when the growth at the edge of the unsettled interval
    exceeds MULTIPLE_ROOT_RATIO times the slope times its half-width (the growth is not linear
    there); otherwise the root is simple and the request was below the rounding of the growth over
    its slope (review r052h_adv, 3a/3b). A point where the growth
    cannot be evaluated (tracking fails) is skipped."""
    h = requested if requested > 0 else np.finfo(float).eps * max(abs(p), np.finfo(float).tiny)
    js, gs = [0.0], [float(g0)]
    for j in ACCURACY_PROBES:
        q = p + j * h
        if not lo <= q <= hi:
            continue
        try:
            gq = float(g_at(q))
        except (ConvergenceError, SpectralError, sl.LinAlgError, np.linalg.LinAlgError, ValueError):
            continue
        if np.isfinite(gq):
            js.append(float(j))
            gs.append(gq)
    js_a, gs_a = np.array(js), np.array(gs)
    floor = 4 * np.finfo(float).eps * float(np.abs(gs_a).max(initial=0.0))
    if js_a.size >= 3:
        coef = np.polyfit(js_a, gs_a, 1)
        noise = float(np.abs(gs_a - np.polyval(coef, js_a)).max())
    else:
        noise = float(np.abs(gs_a).max(initial=0.0))
    noise = max(noise, floor, abs(float(g0)))
    acc = noise / abs(slope) if slope != 0 and np.isfinite(slope) else np.inf
    if acc <= requested:
        return float(max(acc, requested)), ""
    first = acc
    # the first-order estimate is low at a multiple root (by m at multiplicity m): the interval
    # where the sign of the growth is not settled is found by doubling d until |growth| > 3 x
    # rounding with opposite signs at p - d and p + d (or the bracket is reached)

    def settled(q: float) -> float | None:
        if not lo <= q <= hi:
            return np.nan                       # outside the bracket: bounded by it
        try:
            v = float(g_at(q))
        except (ConvergenceError, SpectralError, sl.LinAlgError, np.linalg.LinAlgError, ValueError):
            return None
        return v if abs(v) > 3 * noise else None
    d = acc if np.isfinite(acc) else requested
    edge = np.nan
    for _k in range(60):
        gm, gp = settled(p - d), settled(p + d)
        if gm is not None and gp is not None and (np.isnan(gm) or np.isnan(gp) or gm * gp < 0):
            acc = max(acc, d) if np.isfinite(acc) else d
            edge = float(np.nanmax([abs(gm), abs(gp)])) / d if not (np.isnan(gm) and np.isnan(gp)) \
                else np.nan
            break
        d *= 2.0
    what = (f"about {acc:.1e} ({acc / max(abs(p), np.finfo(float).tiny):.1e} relative)"
            if np.isfinite(acc) else "not established (the growth has no slope there)")
    simple = (np.isfinite(first) and np.isfinite(edge) and slope != 0
              and edge <= MULTIPLE_ROOT_RATIO * abs(slope))
    if simple:
        why = (f"the root is simple (slope {slope:.2e} per unit of {parameter}) and the request is "
               f"below the rounding of the growth there, {noise:.1e} (scatter of the growth at "
               f"{len(js)} points {h:.1e} apart), over that slope; a looser xtol gives the same "
               "value")
    else:
        why = (f"the growth is flat at the crossing (slope {slope:.2e} per unit of {parameter}, "
               f"a multiple root) while its rounding there is {noise:.1e} (scatter of the growth "
               f"at {len(js)} points {h:.1e} apart); more digits need the growth computed with "
               "less rounding (e.g. coefficients written without cancellation)")
    return float(acc), (
        f"critical(): the achieved accuracy of {parameter}_c = {p:.10g} is {what}, coarser than the "
        f"requested {requested:.1e} (xtol |p| + atol): {why}")


def _minimize_over(neutral: Callable, oname: str, parameter: str, olo: float, ohi: float,
                   points: int, over_start: float | None, xatol: float,
                   ends: Callable[[], tuple[float, float] | None] = lambda: None,
                   sense: Callable[[], float] = lambda: 1.0) -> tuple[float, list[str]]:
    """The ``over`` value minimizing ``neutral(q)[0]`` on [olo, ohi] and the log lines (review
    0.1.1, F6: a single bounded Brent on the whole interval converged to the local minimum
    r_c = 0.01098 at q = 0.496 and returned it, verified, while r_c = -2.1e-5 at q = -0.604).

    The neutral value is computed at ``points`` equally spaced points (ends included, plus
    ``over_start``), each with the least stable mode selected afresh; every local minimum of
    the scan is refined by bounded Brent between its two neighbours, and the smallest refined
    value wins. A scan point where no neutral value is found is logged and warned about (the
    minimum is then unchecked there), unless the growth at both ends of the bracket has the
    sign it has below the neutral value at the scan points that succeeded: the neutral value
    there lies above the bracket, so it is not a lower minimum (logged only). ``ends()`` gives
    the growth at the two ends of the bracket of the last evaluation. None at all re-raises
    the first refusal."""
    from ..errors import CorrectnessWarning, _warn_user, check_count
    points = check_count(points, "over_points", "critical()", minimum=3)
    qs = sorted(set(np.linspace(olo, ohi, points).tolist()
                    + ([float(over_start)] if over_start is not None else [])))
    vals, failed, first_err, below, failed_ends = [], [], None, set(), []
    for q in qs:
        try:
            vals.append(neutral(q, fresh=True)[0])
            e = ends()
            if e is not None:
                below.add(float(np.sign(e[0])))
        except (ConvergenceError, ParameterError) as err:  # ParameterError: pencil refused there
            vals.append(np.nan)
            failed.append(q)
            failed_ends.append(ends())
            first_err = first_err or err
    vals = np.array(vals, float)
    if np.all(np.isnan(vals)):
        raise first_err
    # unstable below the neutral value: the critical value is the largest neutral
    # value over the interval; the search below minimizes sg * neutral
    sg = float(sense())
    vals = sg * vals
    spacing = (ohi - olo) / (points - 1)
    log = [f"minimum over {oname}: neutral {parameter} at {len(qs)} points of ({olo:.10g}, "
           f"{ohi:.10g}) (OVER_SCAN_POINTS = {points}, spacing {spacing:.3g}); a minimum "
           "narrower than the spacing is not seen (raise over_points)"]
    # a failed point whose growth has, at both ends, the sign found below the neutral value:
    # its neutral value is above the bracket, not a lower minimum
    sb = next(iter(below)) if len(below) == 1 else None
    above = [q for q, e in zip(failed, failed_ends, strict=True)
             if sb is not None and e is not None and np.sign(e[0]) == np.sign(e[1]) == sb]
    unknown = [q for q in failed if q not in above]
    if above:
        log.append(f"no neutral {parameter} inside the bracket at {oname} = "
                   + ", ".join(f"{q:.6g}" for q in above)
                   + f": the growth there has, at both ends, its sign below the neutral value, "
                     f"so the neutral {parameter} lies above the bracket (not a lower minimum)")
    if unknown:
        msg = (f"critical(over=): no neutral {parameter} found at {oname} = "
               + ", ".join(f"{q:.6g}" for q in unknown)
               + f" (bracket or pencil refused there): the minimum over {oname} is not checked at those "
                 "points")
        log.append(msg)
        _warn_user(msg, CorrectnessWarning)
    fin = np.where(np.isnan(vals), np.inf, vals)
    cands = [i for i in range(len(qs)) if np.isfinite(fin[i])
             and (i == 0 or fin[i] <= fin[i - 1]) and (i == len(qs) - 1 or fin[i] <= fin[i + 1])]
    found = []
    for i in cands:
        a, b = qs[max(i - 1, 0)], qs[min(i + 1, len(qs) - 1)]
        neutral(qs[i], fresh=True)                 # the mode of this minimum, then Brent
        try:
            opt = so.minimize_scalar(lambda q: sg * neutral(q)[0], bounds=(a, b),
                                     method="bounded", options={"xatol": xatol})
        except (ConvergenceError, ParameterError) as err:  # the bracket reaches a refused point
            log.append(f"refinement near {oname} = {qs[i]:.6g} stopped ({type(err).__name__}); "
                       "the scan point is kept")
            found.append((float(fin[i]), float(qs[i]), False))
            continue
        x, v = float(opt.x), float(opt.fun)
        if fin[i] < v:                             # the scan point itself is lower: keep it
            x, v = float(qs[i]), float(fin[i])
        found.append((v, x, bool(opt.success)))
    found.sort()
    ext = "minima" if sg > 0 else "maxima (unstable below the neutral value)"
    log.append(f"local {ext} of the scan refined ({len(found)}): " + "; ".join(
        f"{parameter} = {sg * v:.10g} at {oname} = {x:.10g}"
        + ("" if ok else " (bounded Brent did not report success)") for v, x, ok in found)
        + ((f"; the {'smallest' if sg > 0 else 'largest'} is returned") if len(found) > 1 else ""))
    if not found[0][2]:
        _warn_user(f"critical(over=): the bounded minimizer did not converge near {oname} = "
                   f"{found[0][1]:.6g}", CorrectnessWarning)
    return found[0][1], log


def _real_up_to_phases(L: np.ndarray, M: np.ndarray, tol: float = 1e-10) -> tuple[bool, str]:
    """Whether the pencil (L, M) is real after a phase on each row and each column, judged on its
    entries: diag(e^{-i r}) (L, M) diag(e^{-i c}) real to tol x the largest modulus of each matrix.
    Then L + s M and its conjugate have the same eigenvalues, the mirror pairs of check_path test 3
    (Taylor-Goldstein carries i alpha on the buoyancy and is real for b -> i b). The phases are
    propagated over the nonzero entries (a spanning forest of the row-column graph) and every entry
    is checked; (True, "") or (False, the largest imaginary part left, relative)."""
    A = np.concatenate([np.asarray(L, complex), np.asarray(M, complex)], axis=0)
    n = L.shape[0]
    scale = np.concatenate([np.full(n, np.abs(L).max(initial=0.0)),
                            np.full(n, np.abs(M).max(initial=0.0))])
    scale = np.where(scale > 0, scale, 1.0)
    big = np.abs(A) > tol * scale[:, None]
    rows, cols = A.shape
    # a row of M is the same equation as the row of L: they share one phase
    rph = np.full(n, np.nan)
    cph = np.full(cols, np.nan)
    ang = np.angle(A)
    for start in range(n):
        if not np.isnan(rph[start]):
            continue
        rph[start] = 0.0
        stack = [("r", start)]
        while stack:
            kind, k = stack.pop()
            if kind == "r":
                for rr in (k, k + n):
                    for j in np.flatnonzero(big[rr]):
                        if np.isnan(cph[j]):
                            cph[j] = ang[rr, j] - rph[k]
                            stack.append(("c", j))
            else:
                for rr in np.flatnonzero(big[:, k]):
                    i = rr % n
                    if np.isnan(rph[i]):
                        rph[i] = ang[rr, k] - cph[k]
                        stack.append(("r", i))
    cph = np.where(np.isnan(cph), 0.0, cph)
    R = np.exp(-1j * np.concatenate([rph, rph]))[:, None] * A * np.exp(-1j * cph)[None, :]
    err = float((np.abs(R.imag) / scale[:, None]).max(initial=0.0))
    return (err <= tol, "" if err <= tol else f"imaginary part {err:.1e} of the largest entry "
            "left after the best row and column phases")


def _sign_changes(qs, gs) -> list[tuple[float, float]]:
    """Sub-brackets (q_i, q_j) of the scan where the growth changes sign: consecutive scan points
    with a nonzero growth of opposite signs (the zeros between them inside). A growth exactly 0 at
    an interior scan point is a crossing only when its nonzero neighbours have opposite signs: a
    touching zero, (r - 1)^2 (r - 2) at the scan point r = 1, is never unstable and counted twice
    before (r_c = 1 returned for the onset 2: review r051s2_adv, D-i). A zero at an end of the
    bracket is a crossing there."""
    sg = [0.0 if g == 0 else float(np.sign(g)) for g in gs]      # -inf (no admissible mode): -1
    nz = [i for i, v in enumerate(sg) if v != 0]
    out = []
    if sg and sg[0] == 0 and len(qs) > 1:
        out.append((float(qs[0]), float(qs[nz[0]] if nz else qs[-1])))
    for i, j in zip(nz[:-1], nz[1:], strict=True):
        if sg[i] != sg[j]:
            out.append((float(qs[i]), float(qs[j])))
    if len(sg) > 1 and sg[-1] == 0 and (not out or out[-1][1] != float(qs[-1])):
        out.append((float(qs[nz[-1]] if nz else qs[0]), float(qs[-1])))
    return out


def _bracket_error(parameter: str, lo: float, hi: float, g_lo: float, g_hi: float,
                   gnote: str, vals: Mapping[str, Any], unfiltered: bool, *,
                   what: str = "the tracked mode", crossings: list | None = None,
                   scan: int = 0, lost: list | None = None) -> ConvergenceError:
    """The refusal of a bracket without a sign change of the growth (earlier versions: it used to be
    SciPy's raw "f(a) and f(b) must have different signs"), with a suggested bracket: the
    sub-brackets of a coarse scan that hold a sign change (``crossings``), else
    the secant through the two ends."""
    def state(g: float) -> str:
        if g == -np.inf:        # max_growth() of an end where every mode was set aside
            return "no admissible mode there (every mode set aside by the filter: raise N or the drift resolution)"
        return f"{g:.3e}, " + ("growing" if g > 0 else ("decaying" if g < 0 else "neutral"))
    sugg = ""
    if crossings:
        subs = ", ".join(f"({a:.6g}, {b:.6g})" for a, b in crossings)
        sugg = (f"; a scan of {scan} points finds {len(crossings)} sign change"
                f"{'s' if len(crossings) > 1 else ''} inside, for {parameter} in {subs}"
                + (" (several neutral points: choose the branch)" if len(crossings) > 1 else "")
                + f": try bracket=({crossings[0][0]:.6g}, {crossings[0][1]:.6g})")
    elif crossings is not None and scan:
        sugg = f"; a scan of {scan} points finds no sign change inside either"
    if not crossings and np.isfinite(g_lo) and np.isfinite(g_hi) and g_hi != g_lo:
        # the zero of the secant through the two ends: where the sign change probably lies
        pz = lo - g_lo * (hi - lo) / (g_hi - g_lo)
        w = hi - lo
        sugg += (f"; the secant through the two ends crosses zero near {parameter} = {pz:.6g}: "
                f"try bracket=({pz - 0.5 * w:.6g}, {pz + 0.5 * w:.6g})")
    others = ", ".join(f"{k} = {v:g}" for k, v in vals.items() if k != parameter)
    if lost:                   # the sign read there is that of a slower mode: no statement about the bracket
        return ConvergenceError(
            f"critical(): the sign of the growth is not established in the bracket ({lo:g}, {hi:g}) of {parameter}"
            + (f" at {others}" if others else "") + f": at {len(lost)} of the {scan} points examined "
            f"({', '.join(f'{q:.6g}' for q, _ in lost)}) the mode selected does not grow, while a mode that "
            "grows was set aside or is present on the finer grid only",
            why=lost[0][1],
            fix="raise N and the drift resolution, then search again")
    return ConvergenceError(
        f"critical(): the growth of {what} has the same sign at both ends of the "
        f"bracket ({parameter} = {lo:g}: {state(g_lo)}; {parameter} = {hi:g}: "
        f"{state(g_hi)})" + (f" at {others}" if others else ""),
        why=f"a neutral value needs a sign change of the growth inside the bracket ({gnote})",
        fix="move or widen the bracket" + sugg + "; if the growth sign looks wrong, check the "
            "growth convention (growth='real' for exp(s t), 'imag' for a phase speed c)"
            + ("; no spurious-mode rejection is active, so the tracked mode may be a tau mode: "
               "m.parametric(N, over, drift=N2, drift_tol=1e-6)" if unfiltered else ""))


# ---------------------------------------------------------------------- parameter expressions
def _unit_roots(m: int, sign: int, e=None) -> np.ndarray:
    """``exp(sign 2 i pi e k / m)`` (``e`` = 1 by default, k = 0..m-1) with the parts that are
    0 or +-1 written exactly (np.exp(1j pi) = -1 + 1.2e-16 i): the DFT of an entry that does not
    depend on the parameter is then exactly 0 for m = 1, 2, 4, rather than rounding noise that
    ENTRY_DROP_TOL has to discard (and bound at every evaluation)."""
    k = np.arange(m)
    ph = np.outer(np.ones(1) if e is None else np.asarray(e), k)
    w = np.exp(sign * 2j * np.pi * ph / m)
    re, im = w.real.copy(), w.imag.copy()
    for part in (re, im):
        for v in (0.0, 1.0, -1.0):
            part[np.abs(part - v) <= SNAP] = v
    w = re + 1j * im
    return w[0] if e is None else w


#: |part - v| <= SNAP (v = 0, +-1) makes a part of a root of unity exactly v (_unit_roots)
SNAP = 4 * np.finfo(float).eps


def _eval_param_expr(d: E.Expr, values: Mapping[str, Any]) -> complex | float:
    """Numeric value of a parameter-only expression (constant folding by the IR builders)."""
    e = d.substitute({p: E.Constant(values[p.name]) for p in d.free_parameters()})
    if not isinstance(e, E.Constant):
        raise ProblemError(f"cannot evaluate '{d}' from the parameter values")
    v = e.value
    return v.real if isinstance(v, complex) and v.imag == 0 and not np.iscomplexobj(
        [values[p.name] for p in d.free_parameters()]) else v


def _dparam(d: E.Expr, p: E.Parameter) -> E.Expr:
    """Exact symbolic d/dp of a parameter-only expression (sum, product, power, pointwise f)."""
    if d == p:
        return E.Constant(1)
    if p not in d.free_parameters():
        return E.Constant(0)
    if isinstance(d, E.Add):
        return E.add(*(_dparam(a, p) for a in d.args))
    if isinstance(d, E.Mul):
        return E.add(*(E.mul(*(d.args[:i] + (_dparam(a, p),) + d.args[i + 1:]))
                       for i, a in enumerate(d.args)))
    if isinstance(d, E.Power):
        b = d.args[0]
        return E.mul(d.exponent, E.power(b, d.exponent - 1), _dparam(b, p))
    if isinstance(d, E.UnaryFunction):
        u = d.args[0]
        der = E._FUNCS[d.func][3]
        if der is None:
            raise ProblemError(f"'{d}': {d.func} is not differentiable (derived parameter)")
        return E.mul(der(u), _dparam(u, p))
    raise ProblemError(f"derived parameter '{d}': cannot differentiate {type(d).__name__}")


def _substituted(problem: EVP, subst: Mapping[E.Expr, E.Expr]) -> EVP:
    """Copy of an EVP with sub-expressions replaced (declared derived parameters)."""
    out = EVP(problem.variables, problem.eigenvalue,
              name=f"{problem.name} [derived: {', '.join(str(k) for k in subst)}]")
    for eq in problem.equations:
        out.add_equation((eq.lhs.substitute(subst), eq.rhs))
    out._tau_log = list(problem._tau_log)
    return out
