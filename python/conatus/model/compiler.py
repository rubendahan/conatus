"""Compile a native :class:`~conatus.model.Model` into the IR (the expert layer) at a resolution.

Every automatic choice is made by a fixed rule and recorded (``Compiled.explain()``); anything the
rules cannot decide is refused with the explicit override. Rules:

* **Split** (IVP): a term linear in the unknowns (constant, parameter or declared ``given``
  coefficients) goes to the implicit side, a nonlinear term or a source to the explicit side;
  ``dt(...)`` must be linear. ``implicit(...)`` / ``explicit(...)`` in the text override (a
  nonlinear term cannot be implicit). A linear term whose coefficient holds the time t stays
  explicit unless the user wrote it as such on the left (then refused: L is factored once).
  EVP: every term linear; LBVP: sources to the right side; NLBVP: kept as written (Newton
  linearizes everything).
* **Taus**: each condition constrains one unknown ``f``; its tau goes to the equation where ``f``
  has its highest order along the wall coordinate (unique, else refused unless ``into=``); taus
  are lifted into the modes N-1, N-2, ... of that equation in declaration order; vector
  conditions give vector taus (componentwise). Curvilinear recipes are those of the
  hand-written problems of the repository (``Geometry.recipe``).
* **Incompressibility**: a scalar unknown entering only through ``grad`` and without condition,
  paired with the one time-algebraic scalar equation holding ``div`` of a vector unknown of the
  same momentum equation, gets a gauge tau in that equation and ``integ(p) = 0``; with walls, the
  divergence tau of the recipe is added (Cartesian: ``dot(n, lift(tau_u_last, -1))``).

The conditions, taus and gauge are placed by :mod:`conatus.model.taus`; helpers shared by both
modules are in :mod:`conatus.model._compile_base`. This module re-exports their names.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np

from ..discretize.divergence_tau import attach
from ..errors import (BoundaryConditionError, DefaultChoiceWarning, EquationError, NonlinearLHSError,
                      warn_user, did_you_mean)
from ..ir import (EVP, IVP, LBVP, NLBVP, Add, Constant, Domain, Field, Mul, Parameter, TimeDerivative,
                  VectorField, add, as_expr, integ, mul, neg)
from ..ir import Conj
from ..ir.expr_algebra import split_coeff
from ..ir.bases import AnnulusBasis, Hermite, Laguerre
from ..ir.parse import Namespace, parse_equation, parse_expr
from . import sincos as _sincos
from ..ir.expr_base import NONPOLY
from .geometry import DEFAULT_DEALIAS, WEIGHTED_DEALIAS
from ._compile_base import (  # noqa: F401 (re-export: moved to _compile_base.py)
    TauRecord, _DOC, _UNICODE, _coord_args, _g, _on_all_grids, _text,
)
from .taus import (  # noqa: F401 (re-export: moved to taus.py)
    _RULES, _TRACE_SAFE, _condition_exprs, _curved_wall_tensors, _interface_conditions,
    _merge_component_conditions, _normal_mode_pressure_like, _occurrences, _place_taus,
    _pressure_like, _resolve_into, _symbolic_value, _takes_time, _wall_traces,
)

__all__ = ["Compiled", "compile_model", "TauRecord", "dealias_factor", "default_dealias_map"]

_EQ_DOC = "docs/site/guide/equations.md"           # the time t in equations (_check_time)

def _terms(e):
    return list(e.args) if isinstance(e, Add) else ([] if e.is_zero() else [e])


# W1 (0.5.2 d12): the problem kind and the IMEX split read the degrees of a
# whole term, so a linear operator applied to (unknown + known data), lap(u - g), dz(dz(u) - 1),
# integ(psi - cc), had degrees {0, 1}: an LBVP was called an NLBVP and an IVP stepped the whole
# term explicitly (and refused the wall conditions of u). Such terms are distributed before any
# classification, so that lap(u - g) is exactly lap(u) - lap(g). Only nodes linear in each of
# their arguments are distributed, over an argument that is a sum of mixed degrees, and a product
# (mul, dot, cross, outer) only when its other factors hold no unknown: (U + u)*dx(u) keeps its
# form (its split was already right: nonlinear, explicit). dt() is not distributed.
_UNARY_LINEAR = frozenset({"Differentiate", "Gradient", "Divergence", "Laplacian", "Curl",
                           "Integrate", "Interpolate", "Component", "Conj"})
_MULTILINEAR = frozenset({"Mul", "Dot", "Cross", "Outer"})
# bases whose integral of a constant is the constant times bounds[1] - bounds[0]
_PLAIN_BASES = frozenset({"RealFourier", "ComplexFourier", "Chebyshev", "Legendre", "Ultraspherical",
                          "Jacobi", "CompoundChebyshev"})


class _NoSplit(Exception):
    """A summand that cannot be taken out of its operator exactly: the node is kept whole."""


def _integ_part(node, t):
    """The integral of one summand ``t`` of ``node``'s operand over ``node.coords``: a summand
    constant along some of them (a parameter, data of fewer coordinates) is multiplied by their
    lengths, on a Cartesian domain of plain bases only (else _NoSplit)."""
    dom = node.args[0].domain
    have = [c for c in node.coords if t.domain is not None and t.domain.has(c)]
    miss = [c for c in node.coords if c not in have]
    if miss:
        if type(dom.coordsys).__name__ != "CartesianCoordinates":
            raise _NoSplit
        length = 1.0
        for c in miss:
            b = dom.basis(c)
            if b is None or type(b).__name__ not in _PLAIN_BASES:
                raise _NoSplit
            length *= float(b.length)
        if not np.isfinite(length):
            raise _NoSplit
        t = mul(length, t)
    return integ(t, have) if have else t


# D7 (0.5.3 findings D05H-1/-2): the structural rules of the compiler (the taus'
# lap(f) of the shell recipe, the pressure seen only through grad(p), the constraint div(u) of
# a velocity) read the operator applied to an unknown. An unknown written in another unit,
# lap(u/1e12), grad(p/a), div(u/a), hid it behind a number: the same model was refused as soon as
# one unknown changed unit. The rules now read a VIEW of the equations in which a numeric factor
# of an operand that holds an unknown is taken out of every linear operator (lap(c*u) is exactly
# c*lap(u); conj(c*u) is conj(c)*conj(u); a product dot/cross/outer only when it is linear), so
# that no decision depends on the unit of an unknown. The equations themselves are not rewritten
# (review u53_adv B3: the identity hash of a checkpoint is that of the equations as compiled, so
# rewriting dt(u) - div(0.01*grad(u)) refused the restart of a 0.5.1 checkpoint); only an equation
# that a rule could not read as written (the shell's lap(u/a), refused before) takes the view.
_PULL_MULTILINEAR = frozenset({"Dot", "Cross", "Outer"})


def _pull_numbers(e, V):
    """``e`` with the numeric factor of every operand that holds an unknown of ``V`` taken out of
    the linear operator applied to it (comment above). Returns ``e`` itself when nothing moves."""
    if not e.args:
        return e
    new = [_pull_numbers(a, V) for a in e.args]
    if not all(n is a for n, a in zip(new, e.args, strict=True)):
        e = e.rebuild(new)
    name = type(e).__name__
    if name not in _UNARY_LINEAR and name not in _PULL_MULTILINEAR:
        return e
    if name in _PULL_MULTILINEAR and sum(a.depends_on(V) for a in e.args) != 1:
        return e                    # a nonlinear product (u.grad(u)) keeps its written form
    c: complex = 1
    args = list(e.args)
    for i, a in enumerate(args):
        if isinstance(a, Mul) and isinstance(a.args[0], Constant) and a.depends_on(V):
            k, rest = split_coeff(a)
            c *= np.conj(k) if name == "Conj" else k
            args[i] = rest
    if all(n is a for n, a in zip(args, e.args, strict=True)):
        return e
    return mul(c, e.rebuild(args))


def _distribute(e, V):
    """``e`` with every linear operator applied to a sum of mixed degrees in the unknowns ``V``
    distributed over that sum (W1; module comment above ``_UNARY_LINEAR``)."""
    if not e.args:
        return e
    new = [_distribute(a, V) for a in e.args]
    if not all(n is a for n, a in zip(new, e.args, strict=True)):
        e = e.rebuild(new)
    name = type(e).__name__
    if name not in _UNARY_LINEAR and name not in _MULTILINEAR:
        return e
    for i, a in enumerate(e.args):
        if not isinstance(a, Add) or len(a.degrees(V)) < 2:
            continue
        if name in _MULTILINEAR and any(b.depends_on(V) for j, b in enumerate(e.args) if j != i):
            continue
        try:
            if name == "Integrate":
                parts = [_integ_part(e, t) for t in a.args]
            else:
                parts = [e.rebuild(list(e.args[:i]) + [t] + list(e.args[i + 1:])) for t in a.args]
        except _NoSplit:
            return e
        return add(*(_distribute(p, V) for p in parts))
    return e


# r052a2: provenance of each term of a side after W1, decided where the term is created. IR nodes
# are immutable and compared by structure, so the origin is kept in a table keyed by the term's
# canonical part (the key under which ``add`` merges like terms, ``split_coeff``): a term that
# results from merging a user's term with a distributed one carries both origins.
_USER_LHS, _USER_RHS = "user_lhs", "user_rhs"
_DIST_LHS, _DIST_RHS = "distributed_from_lhs", "distributed_from_rhs"


def _distribute_side(side, V, own: str, dist: str):
    """(``side`` distributed as ``_distribute`` does, {canonical term: frozenset of origins}): a
    term the user wrote and W1 left as is gets ``own``, every term W1 produced gets ``dist``."""
    terms = _terms(side)
    if not terms:
        return side, {}
    parts, origins = [], {}
    for term in terms:
        d = _distribute(term, V)
        tag = own if d is term else dist
        for q in _terms(d):
            key = split_coeff(q)[1]
            origins[key] = origins.get(key, frozenset()) | {tag}
        parts.append(d)
    if all(d is t for d, t in zip(parts, terms, strict=True)):
        return side, origins
    return add(*parts), origins


def _origins_of(t, origins: dict) -> frozenset:
    """The origins of one term of a split side (empty if unknown)."""
    return origins.get(split_coeff(t)[1], frozenset())


def _distribute_eq(eq, V):
    """The equation ``eq`` with both sides distributed (``_distribute``)."""
    lhs, rhs = _distribute(eq.lhs, V), _distribute(eq.rhs, V)
    if lhs is eq.lhs and rhs is eq.rhs:
        return eq
    return type(eq)(lhs, rhs)


# W2 (0.5.2 d05/d11): the written gauge of a closed geometry is recognised
# by taus._place_taus as the literal row integ(q) = rhs. A row that is a nonzero number times the
# full integral of one scalar unknown (2*integ(psi) = 0, 0 = integ(psi), integ(psi)/(4*pi**2) = c,
# integ(2*psi) = 0, integ(integ(psi, x), y) = 0) is divided by that number here, before the taus.
def _gauge_form(lhs, V):
    """(c, q) when ``lhs`` is c * integ(q) over every coordinate of the scalar unknown q, with c
    a nonzero number (products of numbers and nested integrals unfolded); else None."""
    c, coords, x = 1.0 + 0j, set(), lhs
    while True:
        if isinstance(x, Mul):
            nums = [a for a in x.args if isinstance(a, Constant)]
            rest = [a for a in x.args if not isinstance(a, Constant)]
            if len(rest) != 1:
                return None
            for a in nums:
                c *= a.value
            x = rest[0]
        elif type(x).__name__ == "Integrate":
            coords |= set(x.coords)
            x = x.args[0]
        else:
            break
    if (not isinstance(x, Field) or x not in V or x.rank != 0 or x.domain is None
            or not coords or coords != set(x.domain.coords) or c == 0):
        return None
    return (c.real if c.imag == 0 else c), x


def _canonical_gauge(lhs, rhs, V, label):
    """(lhs, rhs) of one split equation, a written gauge brought to integ(q) = rhs / c
    (``_gauge_form``); every other equation unchanged."""
    form = _gauge_form(lhs, V)
    if form is None or as_expr(rhs).depends_on(V):
        return lhs, rhs
    c, q = form
    if any(type(n).__name__ == "Integrate" for n in as_expr(rhs).walk()):
        # integ(psi) - integ(cc*one) = 0 ended in a bare AttributeError (7D d05): the integral of
        # data on the right of a gauge row has no evaluation in the native layer
        raise EquationError(
            f"equation '{label}': the integral of given data on the right of the gauge "
            f"integ({q.name}) = ...",
            where=f"{lhs} = {rhs}",
            why="a gauge row is one number; the native layer does not evaluate the integral of a "
                "given field into it",
            fix=f"write its value as a number or a parameter expression, e.g. integ({q.name}) = "
                "cc*4*pi**2 for the mean cc on a 2*pi x 2*pi torus", doc=_DOC)
    if c == 1 and lhs == integ(q):
        return lhs, rhs
    return integ(q), (mul(1 / c, rhs) if not as_expr(rhs).is_zero() else rhs)


@dataclass
class Compiled:
    """The IR problem of a model at one resolution, with the record of every automatic choice.

    Expert access: ``problem`` (IR Problem), ``ncc`` (data of the given fields), ``fields``
    (name -> IR Field, taus included), ``params`` (name -> Parameter), ``bases``."""

    model: Any
    N: dict
    dealias: dict
    kind: str
    problem: Any
    ncc: dict
    fields: dict
    params: dict
    eigenvalue: Any
    coordsys: Any
    bases: dict
    domain: Any
    labels: list
    split: list = dc_field(default_factory=list)          # per equation: list of (term, side, why)
    taus: list = dc_field(default_factory=list)
    gauge: list = dc_field(default_factory=list)
    notes: list = dc_field(default_factory=list)
    dealias_default: bool = True                        # dealias=None: the degree rule
    degree: int = 1                 # highest product degree of a term (unknowns + given fields)
    # highest polynomial degree in the unknowns only (Hermite/Laguerre floor); set by
    # compile_model, unannotated so that it is not a constructor argument (frozen API surface)
    unknown_degree = 1
    nonpoly: list = dc_field(default_factory=list)      # terms not polynomial in unknowns/givens
    overrides: dict = dc_field(default_factory=dict)    # per-call parameter values (simulate(Ra=))
    # equation number -> its divergence tau rule; not a constructor argument (frozen API surface)
    divergence_taus: dict = dc_field(default_factory=dict, init=False, repr=False)
    parity: list = dc_field(default_factory=list)       # sine/cosine axis: parity of each unknown
    symmetry: Any = None                                # its SymmetrySubspace (None otherwise)
    time: Any = None              # the time Parameter "t" when the model uses it, else None
    illposed: list = dc_field(default_factory=list)    # IVP: ill-posed implicit terms (wellposed.py)

    def discretize(self, **kw):
        """``conatus.discretize`` of the compiled problem with the given-field data."""
        from ..discretize import discretize
        return discretize(self.problem, ncc=self.ncc or None, **kw)

    def decisions(self, symbolic: bool = False) -> list[str]:
        """Every automatic decision, one line each (``symbolic``: modes as N_c - k)."""
        m = self.model
        out = [f"Problem kind: {self.kind} ({self._kind_reason()})"]
        head = {"IVP": ("implicit", "explicit"), "EVP": ("operator", "-"),
                "LBVP": ("operator (left)", "data (right)"), "NLBVP": ("as written", "as written")}
        imp, exp = head[self.kind]
        out.append("Term placement" + (" (IMEX split, automatic; override with implicit(...) / "
                                        "explicit(...))" if self.kind == "IVP" else "") + ":")
        for i, rows in enumerate(self.split):
            out.append(f"  [{i}] {self.labels[i]}")
            for term, side, why in rows:
                out.append(f"      {imp if side == 'L' else exp:9s} {term}   ({why})")
        out += [f"  warning: {t}" for t in self.illposed]
        wall = m.geometry.wall_coord
        if self.taus:
            out.append("Boundary conditions -> tau terms (automatic, deterministic):")
            for t in self.taus:
                if t.piece is not None:           # compound interval: mode of one piece
                    n_p = self.bases[wall].sizes[t.piece]
                    mode = (f"N_{wall},{t.piece}{t.mode}" if symbolic else
                            f"{n_p + t.mode} (N_{wall},{t.piece}{t.mode}) of piece {t.piece}")
                elif symbolic:
                    mode = f"N_{wall}{t.mode}"
                else:
                    mode = f"{self.bases[wall].size + t.mode} (N_{wall}{t.mode})"
                lam = f", derivative basis lam={t.lam}" if t.lam else ""
                out.append(f"  {t.condition} at {t.boundary}: {t.name} lifted into mode {mode}"
                           f"{lam} of [{t.target}] {self.labels[t.target]} -- {t.rule}")
        elif wall is None:
            out.append("No boundary (no tau term).")
        if self.time is not None:
            out.append(f"Time: {self.time.name} appears in the data of the equations or conditions "
                       "(right-hand sides evaluated at each stage time; time-dependent boundary "
                       "values: see the solver's 'boundary data' line)")
        out += self.parity
        for g in self.gauge:
            out.append(g)
        for n in self.notes:
            out.append(n)
        deal = ", ".join(f"{c}: {_frac(v)}" for c, v in self.dealias.items())
        out.append(f"Dealiasing: {deal}" + (f" ({dealias_rule_text(self.degree, self.bases, self.unknown_degree)}; override with "
                                             "dealias=)" if self.dealias_default else " (given)"))
        if self.nonpoly:
            out.append("  not polynomial in the unknowns and given fields (no dealiasing factor removes their "
                       "aliasing; resolve them, check the spectral tails): "
                       + ", ".join(self.nonpoly[:4]) + (" ..." if len(self.nonpoly) > 4 else ""))
        if self.overrides:
            m = self.model
            out.append("Parameters for this call (the model's own values unchanged): " + ", ".join(
                f"{k} = {v:g} (model: {m.params[k]:g})" for k, v in self.overrides.items()))
        out.append("Bases: " + "; ".join(repr(b) for b in self.bases.values()))
        return out

    def summary(self) -> list[str]:
        """The decisions of :meth:`decisions` in a few lines, in the words of the model: the
        problem kind, which terms the time stepper treats explicitly (by equation label), the
        conditions by boundary, the gauge, the dealiasing and every warning; the per-term split,
        the tau names and modes and the bases are left to ``explain(full=True)`` (the default text does not lead with tau lifting and solver buckets)."""
        out = [f"Problem: {self.kind} ({self._kind_reason()})"]
        rows = [(i, term, side, why) for i, rs in enumerate(self.split) for term, side, why in rs]
        if self.kind == "IVP":
            n_imp = sum(1 for _i, _t, side, _w in rows if side == "L")
            exp = [(i, t, w) for i, t, side, w in rows if side == "R"]
            nonlin = list(dict.fromkeys(self.labels[i] for i, _t, w in exp
                                        if w.startswith("nonlinear")))
            source = list(dict.fromkeys(self.labels[i] for i, _t, w in exp
                                        if w.startswith("source")))
            line = f"Time stepping: {n_imp} linear term(s) implicit"
            if nonlin:
                line += "; nonlinear terms explicit (" + ", ".join(nonlin) + ")"
            if source:
                line += "; source terms explicit (" + ", ".join(source) + ")"
            out.append(line)
            marked = [f"{t} [{self.labels[i]}]" for i, t, w in exp if w.startswith("linear")]
            if marked:
                out.append("  linear terms explicit by your explicit(...): " + ", ".join(marked))
        if self.taus:
            by_wall: dict[str, list[str]] = {}
            for t in self.taus:
                by_wall.setdefault(t.boundary, []).append(t.condition)
            out.append("Boundary conditions: " + "; ".join(f"{b}: {', '.join(c)}"
                                                         for b, c in by_wall.items())
                       + " (tau method, placed automatically)")
        gauge = " ".join(self.gauge)
        fixed = sorted(set(re.findall(r"integ\((\w+)\) = 0", gauge)))
        if fixed:
            out.append("Gauge: " + ", ".join(f"the mean of {v} is fixed (integ({v}) = 0)"
                                             for v in fixed))
        elif self.gauge:
            out.append(f"Gauge: {len(self.gauge)} automatic decision(s)")
        out += self.parity
        deal = ", ".join(f"{c}: {_frac(v)}" for c, v in self.dealias.items())
        out.append(f"Dealiasing: {deal}" + (f" (declared default for products of degree "
                                             f"{max(int(self.degree), 1)})"
                                             if self.dealias_default else " (given)"))
        weighted = _weighted_axes(self.bases)
        if weighted and self.unknown_degree > 1:
            out.append(f"  approximate along {', '.join(weighted)}: products of Hermite/Laguerre "
                       "functions are not alias-free at any factor (resolve the fields, check the "
                       "spectral tails)" + ("; default there max(2, (p+1)/2), which lowers the "
                                            "aliasing of a quadratic product 10-100x against 3/2"
                                            if self.dealias_default else ""))
        out += [f"  warning: {t}" for t in self.illposed]
        if self.nonpoly:
            out.append("  warning: not polynomial in the unknowns and given fields (no dealiasing factor removes "
                       "their aliasing): " + ", ".join(self.nonpoly[:4])
                       + (" ..." if len(self.nonpoly) > 4 else ""))
        if self.overrides:
            m = self.model
            out.append("Parameters for this call (the model's own values unchanged): " + ", ".join(
                f"{k} = {v:g} (model: {m.params[k]:g})" for k, v in self.overrides.items()))
        if self.time is not None:
            out.append(f"Time: {self.time.name} appears in the data (evaluated at each stage time)")
        if self.notes:
            out.append(f"{len(self.notes)} further note(s) on the conditions or the geometry: "
                       "explain(full=True)")
        return out

    def _kind_reason(self) -> str:
        return {"IVP": "a time derivative dt() appears",
                "EVP": f"eigenvalue {self.eigenvalue.name if self.eigenvalue else '?'} declared",
                "LBVP": "no dt(), linear in the unknowns",
                "NLBVP": "no dt(), nonlinear in the unknowns"}[self.kind]

    def explain(self, *, full: bool = False) -> str:
        """Resolution and the automatic decisions: a summary (:meth:`summary`) by default;
        ``full=True``: every decision (taus, gauge, term-by-term split) and the IR problem."""
        lines = [f"Compiled model '{self.problem.name}' at N = "
                 + ", ".join(f"{c}: {n}" for c, n in self.N.items())]
        if not full:
            return "\n".join(lines + self.summary()
                             + ["(compiler decisions and the IR problem: explain(full=True))"])
        lines += self.decisions()
        lines.append("")
        lines.append("IR problem (expert layer):")
        lines.append(self.problem.explain())
        return "\n".join(lines)


def _frac(v: float) -> str:
    return {1.5: "3/2", 1.0: "1", 2.0: "2"}.get(float(v), f"{v:g}")


# ------------------------------------------------------------------------------------------------
# namespace
# ------------------------------------------------------------------------------------------------

def _core(x) -> tuple:
    """Non-numeric factors of a product (numbers dropped), to recognise a marked term whatever
    number multiplies it; () for a pure number."""
    args = list(x.args) if isinstance(x, Mul) else [x]
    return tuple(sorted(str(a) for a in args if not isinstance(a, Constant)))


class _Markers:
    """``explicit(...)`` / ``implicit(...)`` in equation text: record the marked expressions."""

    def __init__(self) -> None:
        self.marks: dict[str, list] = {"explicit": [], "implicit": []}
        self.used: set = set()
        self.V: frozenset = frozenset()          # the unknowns, set by compile_model

    def make(self, kind: str) -> Callable:
        def mark(e):
            # distributed as the equation is (W1), so that explicit(lap(u - g)) still
            # names the terms lap(u) and -lap(g) it becomes
            e = _distribute(as_expr(e), self.V)
            self.marks[kind].append(e)
            return e
        mark.__name__ = kind
        return mark

    def kind_of(self, term, record: bool = True) -> str | None:
        for kind, lst in self.marks.items():
            for j, e in enumerate(lst):
                parts = [e] + (list(e.args) if isinstance(e, Add) else [])
                facs = list(term.args) if isinstance(term, Mul) else []
                # a sign or number moved onto the marked product (-explicit(2*a*f/E) is the
                # term -2*E**-1*a*f) is still the marked term (native2)
                if any(term == p or p in facs or _core(term) == _core(p) for p in parts):
                    if record:
                        self.used.add((kind, j))
                    return kind
        return None

    def unused(self) -> list[str]:
        return [str(e) for kind, lst in self.marks.items() for j, e in enumerate(lst)
                if (kind, j) not in self.used]


def _macro(name: str, args: tuple[str, ...], body: str, ns_values: dict) -> Callable:
    def call(*vals):
        if len(vals) != len(args):
            raise TypeError(f"{name} takes {len(args)} argument(s), got {len(vals)}")
        return parse_expr(body, Namespace.of(ns_values, dict(zip(args, vals, strict=True)), layer="native"))
    call.__name__ = name
    return call


# ------------------------------------------------------------------------------------------------
# compilation
# ------------------------------------------------------------------------------------------------

def dealias_factor(degree: int, weighted: bool = False, unknown_degree: int | None = None) -> float:
    """Default dealiasing factor of the native layer for a highest polynomial degree ``degree``
    of the terms in the unknowns: (p + 1)/2, so that a product of p fields
    truncated at N modes is computed without aliasing on Fourier and polynomial bases (3/2 for
    quadratic, 2 for cubic), and never below the historical 3/2 (linear models keep 3/2: their
    coefficient products are computed on the same grids as before).

    ``weighted=True``: the axis is Hermite or Laguerre. No factor makes products exact there
    (the functions carry a Gaussian or exponential weight: a product is not in the span of the
    first modes); the factor reduces aliasing only. For products of the unknowns (p >= 2) the
    floor is then 2 (the aliasing error of a quadratic product drops from
    ~1e-1 to ~1e-2 for unit spectra and from ~1e-3 to ~1e-5 for decaying ones); a linear
    model (p = 1) keeps 3/2 on every axis.

    ``degree`` counts the spatially varying given fields as factors;
    ``unknown_degree`` (default ``degree``) is the degree in the unknowns alone, which decides
    the weighted-axis floor (a model linear in the unknowns keeps 3/2 there)."""
    p = max(int(degree), 1)
    q = p if unknown_degree is None else max(int(unknown_degree), 1)
    floor = WEIGHTED_DEALIAS if (weighted and q >= 2) else DEFAULT_DEALIAS
    return max(floor, (p + 1) / 2)


def default_dealias_map(geometry, degree: int, unknown_degree: int | None = None) -> dict[str, float]:
    """Per-coordinate default factor (dealias=None): ``dealias_factor`` with the Hermite /
    Laguerre floor on the geometry's whole-line and half-line axes."""
    weighted = set(geometry._weighted_coords())
    return {c: dealias_factor(degree, c in weighted, unknown_degree) for c in geometry.coord_names}


def _weighted_axes(bases: Mapping | None) -> list[str]:
    """Coordinates whose basis is Hermite or Laguerre (products not alias-free at any factor)."""
    out = []
    for c, b in (bases or {}).items():
        if isinstance(b, (Hermite, Laguerre)):
            out.append(str(c))
    return out


def dealias_rule_text(degree: int, bases: Mapping | None = None,
                      unknown_degree: int | None = None) -> str:
    """The sentence explain() prints for a default dealiasing factor; ``bases`` (coordinate ->
    basis) names the Hermite/Laguerre axes, where it is approximate (and floored at 2 for
    products of the unknowns), and the radius of an annulus, where a derivative brings 1/r."""
    f = _frac(dealias_factor(degree))
    p = max(int(degree), 1)
    text = (f"declared default {f} of the native layer: max(3/2, (p+1)/2) for the highest "
            f"polynomial degree p = {p} of the equations in the unknowns and the given fields; "
            "on Fourier and polynomial bases a product of p fields, each truncated at the N "
            "modes of the resolution, is then computed without aliasing (a given field that is "
            "not resolved at N modes is truncated first: check its spectral tail)")
    rings = [str(c) for c, b in (bases or {}).items() if isinstance(b, AnnulusBasis)]
    if rings:
        text += (f"; along {', '.join(rings)} (annulus) that holds for products without a derivative: a derivative "
                 "brings 1/r, not a polynomial, and leaves a small aliasing that a larger padding reduces (dealias=2)")
    weighted = _weighted_axes(bases)
    if weighted:
        fw = _frac(dealias_factor(degree, True, unknown_degree))
        text += (f"; approximate on the Hermite/Laguerre axis {', '.join(weighted)} (products of "
                 "Hermite or Laguerre functions are not alias-free at any factor: resolve the "
                 "fields and check the spectral tails)")
        if (p if unknown_degree is None else unknown_degree) >= 2:
            text += (f"; there the default is {fw} = max(2, (p+1)/2), because the factor only "
                     "reduces aliasing on these axes and 2 instead of 3/2 lowers the error of a "
                     "quadratic product by one to two decades")
    return text


def _max_degree(raw, V, G=frozenset()) -> tuple[int, int, list[str]]:
    """(highest polynomial degree of a term in the unknowns and the spatially varying given
    fields ``G``, the same in the unknowns alone, terms that are not polynomial in them).

    A given field enters a pseudospectral product exactly like an unknown (its coefficients are
    truncated at the same N modes), so U*u*u is a cubic product (counting the
    unknowns only gave 3/2 and aliased cos(7x)^3 at N = 16). Counting every given field is
    conservative. A non-polynomial function of given fields alone (exp(G), 1/G) is one more
    factor, like a given field; a term not polynomial in the unknowns is listed."""
    p, q, nonpoly = 1, 1, []
    G = frozenset(G)
    vars_ = frozenset(V) | G
    for eq in raw:
        for side in (eq.lhs, eq.rhs):
            for t in _terms(side):
                t, stand_ins = _given_functions_as_factors(t, G)
                for d in t.degrees(vars_ | stand_ins):
                    if d >= NONPOLY:
                        nonpoly.append(str(t))
                    else:
                        p = max(p, d)
                q = max([q] + [d for d in t.degrees(V) if d < NONPOLY])
    return p, q, nonpoly


def _given_functions_as_factors(e, G: frozenset):
    """(``e`` with every non-polynomial function of given fields alone replaced by a stand-in
    field, the stand-ins).

    ``exp(G)``, ``sqrt(G)`` or ``1/G`` is a known coefficient like ``G`` itself: one factor of the
    product, evaluated on the grid. Without this, ``exp(G)*u**3`` was "not polynomial" and lost the
    degree 3 of its unknowns (default factor 3/2 instead of 2 on v0.1.0); it
    now counts as a product of four fields."""
    if not G:
        return e, frozenset()
    mapping: dict = {}

    def visit(x):
        ff = x.free_fields()
        if ff and ff <= G and max(x.degrees(G)) >= NONPOLY:
            if x not in mapping:
                f0 = min(ff, key=lambda f: f.name)
                mapping[x] = Field(f"_given_function_{len(mapping)}", f0.domain, x.tensorsig)
            return
        for a in x.args:
            visit(a)

    visit(e)
    if not mapping:
        return e, frozenset()
    return e.substitute(mapping), frozenset(mapping.values())


def compile_model(model, N, dealias=None, *, check_conditions: bool = True,
                  params: dict | None = None) -> Compiled:
    """Build the IR problem of ``model`` at resolution ``N`` (see module docstring).
    ``check_conditions=False``: parse and split only (declaration-time probe, no problem).
    ``params``: validated values of declared parameters for this compilation only.
    ``dealias=None``: the factor follows the highest polynomial degree of the equations,
    found by the declaration-time probe (``dealias_factor``)."""
    geo = model.geometry
    res = geo.resolution(N)
    degree = getattr(model, "_degree", None) or 1
    deal = (geo.dealias_map(dealias) if dealias is not None
            else default_dealias_map(geo, degree, getattr(model, "_unknown_degree", None)))
    cs, bases, D = geo.build(res, deal)
    names = geo.coord_names
    fields, unknowns, ncc, pending = _declare_fields(model, geo, res, deal, cs, bases, D)
    V = frozenset(unknowns)
    overrides = dict(params or {})
    params = {k: Parameter(k, overrides.get(k, v),
                           dtype=complex if isinstance(overrides.get(k, v), complex) else np.float64)
              for k, v in model.params.items()}
    eig = Parameter(model.eig, dtype=complex) if model.eig else None
    markers = _Markers()
    markers.V = V
    values, tpar = _native_values(model, names, params, eig, fields, markers)
    ns = Namespace.of(values, layer="native")
    labels = [lab for lab, _ in model.eqs]
    raw, plain, origins = _parse_equations(model, values, ns, markers)
    kind = _problem_kind(raw, V, eig)
    # the quantities that change during a run (r052a2): only the time t of the native layer.
    # A given field is data of the coordinates (_coord_args refuses an argument t), a parameter
    # is frozen for a run (timestep.run_checks.check_params_unchanged refuses a change).
    varying = frozenset({tpar}) if tpar is not None else frozenset()
    split: list = []
    eqs: list[tuple[Any, Any]] = []
    for i, (eq, lab) in enumerate(zip(raw, labels, strict=True)):
        lhs, rhs, rows = _split(eq, V, kind, markers, lab, fields, plain[i],
                                origins=origins[i], varying=varying)
        lhs, rhs = _canonical_gauge(lhs, rhs, V, lab)
        eqs.append((lhs, rhs))
        split.append(rows)
    unused = markers.unused()
    if unused:
        raise EquationError(f"implicit(...)/explicit(...) must wrap whole terms; not applied to: "
                            f"{', '.join(unused)}",
                            fix="write explicit(...) around a complete term (a product with its "
                                "coefficients), e.g. -explicit(2*cross(ez, u))", doc=_DOC)

    # given fields that vary in space count as factors of a product (constants do not)
    spatial_given = frozenset(f for f in ncc if f.domain is not None and f.domain.bases)
    pdeg, qdeg, nonpoly = _max_degree(raw, V, spatial_given)
    comp = Compiled(model, res, deal, kind, None, ncc, fields, params, eig, cs, bases, D, labels,
                    split=split, dealias_default=dealias is None, degree=pdeg, nonpoly=nonpoly,
                    overrides=overrides)
    comp._time_candidate = tpar
    comp.unknown_degree = qdeg
    _sincos.settle_parity(comp, pending, eqs, varying, probe=not check_conditions)
    if not check_conditions:
        return comp
    if kind == "IVP":                # backward diffusion / negative viscosity
        from .wellposed import check_ill_posed
        comp.illposed = check_ill_posed(comp, eqs, labels, _terms)
    comp.problem = _build_problem(comp, model, kind, eig, eqs, unknowns, V, ns)
    _check_time(comp, tpar)
    _warn_constant_t(comp)
    _drop_trace_only_givens(comp)
    return comp


def _declare_fields(model, geo, res, deal, cs, bases, D):
    """(fields by name, unknowns, given-field data, fields without an exact parity): the IR fields
    of the unknowns and of the given fields, a given on a sine/cosine axis with its checked parity
    (``sincos.settle_parity`` decides on the last)."""
    names = geo.coord_names
    fields: dict[str, Field] = {}
    unknowns: list[Field] = []
    for h in model.unknowns:
        f = VectorField(h.name, D) if h.rank == 1 else Field(h.name, D)
        fields[h.name] = f
        unknowns.append(f)
    ncc: dict = {}
    pending: dict = {}
    sincos = geo.sincos_coord
    probe = Compiled(model, res, deal, "?", None, {}, {}, {}, None, cs, bases, D, [])
    for g in model.givens:
        if callable(g.value):
            args = _coord_args(g.value, names, f"given {g.name}")
            dom = Domain(cs, [bases[c] for c in names if c in args])
            data = _on_all_grids(g.value, args, names)
        else:
            dom, data = Domain(cs, []), (lambda v: (lambda *grids: np.asarray(v)))(g.value)
        sym = left = None
        if sincos is not None:       # a coefficient on a sine/cosine axis has a checked parity
            R = _sincos.reflection(geo, cs)
            p, data, left = _sincos.data_parity(probe, data, g.rank, f"given {g.name}", R=R)
            sym = {R: p}
        f = (VectorField(g.name, dom, symmetry=sym) if g.rank == 1
             else Field(g.name, dom, symmetry=sym))
        fields[g.name] = f
        ncc[f] = data
        if left is not None:
            pending[f] = left
    return fields, unknowns, ncc, pending


def _native_values(model, names, params, eig, fields, markers):
    """(names the equation text may use, the time parameter or None): parameters, the
    eigenvalue, fields, the time "t", the explicit/implicit markers, macros and functions."""
    values: dict[str, Any] = {}
    values.update(params)
    if eig is not None:
        values[eig.name] = eig
    values.update(fields)
    # the time "t": a name of the native layer unless the model uses it for something else
    # (coordinate, unknown, given field, parameter); used only in right-hand-side data
    tpar = None
    if "t" not in values and "t" not in names:
        tpar = values["t"] = Parameter("t", 0.0)
    values["explicit"], values["implicit"] = markers.make("explicit"), markers.make("implicit")
    for name, args, body, _ in model.macros:
        values[name] = _macro(name, args, _text(body), values)
    values.update(getattr(model, "functions", {}))       # m.function(...): pointwise builders
    return values, tpar


def _parse_equations(model, values, ns, markers):
    """(parsed equations, per equation the terms parsed without markers or None, per equation
    the provenance tables (lhs, rhs) of ``_distribute_side``): a lift() written by hand is
    refused."""
    raw, plain, origins = [], [], []
    for lab, text in model.eqs:
        n_marks = sum(len(v) for v in markers.marks.values())
        eq = parse_equation(_text(text), ns)
        # the parser adds like terms, so a marked term and an
        # unmarked one of the same form become one term (explicit(2*dx(c)) + 3*dx(c) is 5*dx(c));
        # the cores of the equation parsed with the markers set to zero find such a merge
        if sum(len(v) for v in markers.marks.values()) > n_marks:
            saved = values["explicit"], values["implicit"]
            values["explicit"] = values["implicit"] = lambda e: as_expr(0)
            try:
                eq0 = parse_equation(_text(text), Namespace.of(values, layer="native"))
            finally:
                values["explicit"], values["implicit"] = saved
            eq0 = _distribute_eq(eq0, markers.V)
            plain.append(tuple(({str(t) for t in _terms(side)}, {_core(t) for t in _terms(side)})
                               for side in (eq0.lhs, eq0.rhs)))
        else:
            plain.append(None)
        if any(type(n).__name__ == "Lift" for side in (eq.lhs, eq.rhs) for n in side.walk()):
            raise BoundaryConditionError(
                f"equation '{lab}' contains lift(): the native layer places the tau terms itself",
                where=text, why="a hand-written lift would add a second tau for the same condition",
                fix="remove the lift() terms and declare the conditions with at(...); for a "
                    "hand-made tau formulation use the IR (expert layer): conatus.expert.IVP/EVP",
                doc=_DOC)
        lhs, o_lhs = _distribute_side(eq.lhs, markers.V, _USER_LHS, _DIST_LHS)
        rhs, o_rhs = _distribute_side(eq.rhs, markers.V, _USER_RHS, _DIST_RHS)
        origins.append((o_lhs, o_rhs))
        raw.append(eq if (lhs is eq.lhs and rhs is eq.rhs) else type(eq)(lhs, rhs))
    return raw, plain, origins


def _problem_kind(raw, V, eig) -> str:
    """EVP with an eigenvalue (dt() refused), IVP with dt(), else NLBVP or LBVP."""
    has_dt = any(isinstance(n, TimeDerivative) for eq in raw for s in (eq.lhs, eq.rhs)
                 for n in s.walk())
    nonlinear = any(t.degrees(V) != frozenset({1}) and t.degrees(V) != frozenset({0})
                    for eq in raw for s in (eq.lhs, eq.rhs) for t in _terms(s))
    if eig is not None:
        if has_dt:
            raise EquationError("an eigenvalue problem cannot contain dt()",
                                why=f"the eigenvalue {eig.name} stands for the time derivative",
                                fix=f"write {eig.name}*u where the evolution equation has dt(u), "
                                    "or declare the IVP and use Model.linearize(...)", doc=_DOC)
        return "EVP"
    if has_dt:
        return "IVP"
    return "NLBVP" if nonlinear else "LBVP"


def _build_problem(comp, model, kind, eig, eqs, unknowns, V, ns):
    """The IR problem: conditions placed (parities on a sine/cosine axis, else taus), then the
    problem of the given kind with its equations."""
    sym = None
    if model.geometry.sincos_coord is not None:   # sine/cosine axis: parities, no tau
        variables, equations, sym = _sincos.place_parity(comp, eqs, unknowns, V, ns)
    else:
        variables, equations = _place_taus(comp, eqs, unknowns, V, ns)
    name = model.name
    if kind == "IVP":
        pb = IVP(variables, name=name, symmetry=sym)
    elif kind == "EVP":
        pb = EVP(variables, eigenvalue=eig, name=name, symmetry=sym)
    elif kind == "LBVP":
        pb = LBVP(variables, name=name, symmetry=sym)
    else:
        pb = NLBVP(variables, name=name, symmetry=sym)
    for lhs, rhs in equations:
        pb.add_equation((lhs, rhs))
    attach(pb, comp.divergence_taus)
    return pb


def _drop_trace_only_givens(comp: Compiled) -> None:
    """A given used only through its wall trace (A22) needs no data: dropped from comp.ncc."""
    traced = comp.__dict__.get("_traced", set())
    if traced:
        pb = comp.problem
        used = {f for eq in pb.equations for side in (eq.lhs, as_expr(eq.rhs))
                for f in side.free_fields()}
        for f in traced - used:
            comp.ncc.pop(f, None)


def _warn_constant_t(comp: Compiled) -> None:
    """A time-dependent model that declares ``t`` itself, as a parameter or a given field, and
    uses it in its equations or boundary values: ``t`` is then that constant, not the time (the native time is ``t`` only when the model does not use the name), so a forcing ``sin(t)``
    stays frozen at its declared value for the whole run. Said with a DefaultChoiceWarning
    naming the value (review of the inputs audit: it ran without a word)."""
    if comp.kind != "IVP":
        return
    model = comp.model
    what = None
    if "t" in model.params:
        what = f"the parameter t = {model.params['t']!r}"
        used = any(p.name == "t" for eq in comp.problem.equations for side in (eq.lhs, eq.rhs)
                   for p in as_expr(side).free_parameters())
    elif any(g.name == "t" for g in model.givens):
        what = "the given field t"
        used = any(f.name == "t" for eq in comp.problem.equations for side in (eq.lhs, eq.rhs)
                   for f in as_expr(side).free_fields())
    if what is None or not used:
        return
    warn_user(f"model {model.name!r}: 't' in the equations or boundary values is {what}, a "
               "constant, not the time: a forcing such as sin(t) keeps its value for the whole "
               "run. The time of a model is 't' only when the model does not declare the name "
               "itself; rename the declaration (e.g. t0) to use the time, or keep it if a "
               "constant was meant", DefaultChoiceWarning)


def _check_time(comp: Compiled, tpar) -> None:
    """The time t of the native layer: allowed in the right-hand sides of a time-dependent
    model (forcing, boundary values), refused on the implicit side (L would change with time)
    and in models without dt()."""
    if tpar is None:
        return
    pb = comp.problem
    used = [k for k, eq in enumerate(pb.equations)
            if tpar in eq.lhs.free_parameters() or tpar in as_expr(eq.rhs).free_parameters()]
    if not used:
        return
    # a field named like the time (T, t_): the t may be a typo
    dym = did_you_mean("t", [n for n in comp.fields if not n.startswith("tau_")])
    if comp.kind != "IVP":
        raise EquationError(
            f"the time t appears in a {comp.kind} model (no dt())." + dym, where=comp.labels[0] if
            used[0] < len(comp.labels) else "conditions",
            why="t is the time of a time-dependent model; a boundary-value or eigenvalue problem "
                "has no time", fix="add dt(...) to make it an IVP, or declare a parameter: "
                                    "cn.Model(geometry, ..., t0=...) and use that name", doc=_EQ_DOC)
    for k in used:
        if tpar in pb.equations[k].lhs.free_parameters():
            raise EquationError(
                f"the time t multiplies an unknown in an implicit term of equation {k}." + dym,
                why="implicit terms build the matrix L, assembled and factorized once: it cannot "
                    "change with time", fix="mark the term explicit(...) (evaluated at each stage "
                                            "time with the right-hand side)", doc=_EQ_DOC)
    comp.time = tpar


def _why_linear(t, fields: dict, V) -> str:
    coeffs = sorted(f.name for f in t.free_fields() - V)
    if coeffs:
        return "linear, non-constant coefficient " + ", ".join(coeffs)
    return "linear, constant coefficients"


def _split(eq, V, kind: str, markers: _Markers, label: str, fields: dict, plain=None, *,
           origins=None, varying=frozenset()):
    """(implicit LHS, explicit RHS, records) of one equation (module docstring rules).
    ``plain``: for an equation with markers, per side (lhs, rhs), the terms and the cores of the
    terms of the equation parsed with its marked expressions set to zero. ``origins``: the
    provenance tables (lhs, rhs) of ``_distribute_side``; ``varying``: the parameters that
    change during a run (the time t of an IVP)."""
    if kind == "NLBVP":
        rows = [(str(t), "L", "NLBVP: every term kept as written") for t in _terms(eq.lhs)]
        rows += [(str(t), "R", "NLBVP: every term kept as written") for t in _terms(eq.rhs)]
        return eq.lhs, eq.rhs, rows
    left, right, rows = [], [], []
    for si, (sign, side) in enumerate(((1, eq.lhs), (-1, eq.rhs))):
        for t in _terms(side):
            deg = t.degrees(V)
            # a term found as such in the equation without its markers is unmarked (dt(c) -
            # 2*lap(c) = explicit(-lap(c)): -2*lap(c) has the core of the marked term)
            unmarked = plain is not None and str(t) in plain[si][0]
            mark = None if unmarked else markers.kind_of(t)
            has_dt = any(isinstance(n, TimeDerivative) for n in t.walk())
            moved = "; moved from the right side" if sign < 0 else ""
            where = f"equation '{label}', term '{t}'"
            if (plain is not None and mark is not None and deg == frozenset({1})
                    and _core(t) in plain[si][1]):
                raise EquationError(
                    f"{mark}(...) term merged with an unmarked term of the same form: '{t}'",
                    where=where,
                    why="the parser adds like terms (explicit(2*dx(c)) + 3*dx(c) is 5*dx(c)), so "
                        "the marked part and the unmarked part can no longer be told apart; "
                        "taking the sum as marked would move the unmarked part to the other side "
                        "of the time stepper",
                    fix="write the term once, with its whole coefficient, marked or unmarked",
                    doc=_DOC)
            # conj(u) is antilinear: no complex matrix holds it, so an IVP steps it explicitly
            antilinear = (kind == "IVP" and not has_dt and mark != "implicit"
                          and any(isinstance(n, Conj) and n.args[0].depends_on(V)
                                  for n in t.walk()))
            if deg == frozenset({1}) and antilinear:
                right.append(t if sign < 0 else neg(t))
                rows.append((str(right[-1]), "R", "antilinear (conjugate of an unknown), explicit"
                             + ("; moved from the left side" if sign > 0 else "")))
                continue
            # r052a2: a linear term whose coefficient changes during the run (the time t) is never
            # moved to the implicit side, whose matrix is factored once: it stays explicit where
            # it was written (the right side), or where W1 took it out of a left-hand term that
            # was not linear as written (R*(cos(t)*dx(u) + 1)). A left-hand term written so by
            # the user (or marked implicit) stays on the left and _check_time refuses it; so does
            # a left-hand term of unknown origin, or one merged from a user's term and a
            # distributed one (its provenance holds user_lhs).
            tvar = sorted(p.name for p in t.free_parameters() & varying) if varying else []
            tags = _origins_of(t, origins[si]) if origins is not None else frozenset()
            lhs_own = sign > 0 and (not tags or _USER_LHS in tags)
            if (deg == frozenset({1}) and tvar and kind == "IVP" and not has_dt
                    and mark != "implicit" and not lhs_own):
                right.append(t if sign < 0 else neg(t))
                rows.append((str(right[-1]), "R", "linear, coefficient varies in time ("
                             + ", ".join(tvar) + "), explicit"
                             + (", marked explicit" if mark == "explicit" else "")
                             + ("; moved from the left side" if sign > 0 else "")))
                continue
            if deg == frozenset({1}):
                if mark == "explicit":
                    if has_dt or kind != "IVP":
                        raise EquationError(f"explicit(...) on '{t}'", where=where,
                                            why="a time derivative, and every term of an "
                                                "EVP/LBVP operator, is implicit by definition",
                                            fix="remove the explicit(...) marker", doc=_DOC)
                    right.append(t if sign < 0 else neg(t))
                    rows.append((str(right[-1]), "R", "linear, marked explicit"
                                 + ("; moved from the left side" if sign > 0 else "")))
                else:
                    left.append(t if sign > 0 else neg(t))
                    why = _why_linear(t, fields, V) + (", marked implicit" if mark else "")
                    rows.append((str(left[-1]), "L", why + moved))
                continue
            if mark == "implicit":
                raise NonlinearLHSError(f"implicit(...) on the nonlinear term '{t}'", where=where,
                                        why="only terms linear in the unknowns have a matrix",
                                        fix="remove the marker (the term is explicit)", doc=_DOC)
            if has_dt:
                raise NonlinearLHSError(f"time derivative in a nonlinear term '{t}'", where=where,
                                        why="dt() must act linearly on the unknowns",
                                        fix="write dt(u) alone and move the rest to the right side",
                                        doc=_DOC)
            if kind == "EVP":
                raise EquationError(f"term '{t}' is not linear in the unknowns", where=where,
                                    why="an eigenvalue problem is linear and homogeneous",
                                    fix="linearize the model about a base state "
                                        "(Model.linearize(about=...)) or remove the term",
                                    doc=_DOC)
            right.append(t if sign < 0 else neg(t))
            why = ("source term (no unknown)" if deg == frozenset({0})
                   else f"nonlinear, degree(s) {sorted(deg)} in the unknowns")
            if mark == "explicit":
                why += ", marked explicit"
            rows.append((str(right[-1]), "R", why + ("; moved from the left side" if sign > 0
                                                      else "")))
    if not left:
        raise EquationError(f"equation '{label}' has no term linear in the unknowns",
                            where=str(eq),
                            why="each equation needs an implicit (matrix) part to be solved for",
                            fix="check the equation; a purely nonlinear relation is not a "
                                "time-stepped or eigenvalue equation", doc=_DOC)
    return add(*left), (add(*right) if right else 0), rows
