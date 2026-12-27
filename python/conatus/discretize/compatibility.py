"""Compatibility of the data of a boundary-value problem closed by a gauge constant.

A problem that fixes an unknown only up to a constant (pure Neumann conditions, a pressure in an
incompressible flow, a mean on a periodic box) has a solution only for data that satisfy a
compatibility condition: the source integrated over the domain equals the flux through the
boundary. The square form of such a problem adds a gauge (``integ(p) = 0``) and a constant unknown
to the equation (``div(u) + tau_p = q``). For compatible data the constant is zero to rounding. For
other data it takes the value of the defect: the system is solved to rounding, for another source.
The residual cannot show it, because the constant is part of the solution. This module does.

``gauge_defects`` finds, after a solve, the constant unknowns that are such multipliers and above
the rounding of the terms that determine them:

* a constant c is a linear functional of the right-hand sides, c = y . b with A^T y = e_c. It is a
  compatibility multiplier when y is zero on the gauge rows (no gauge value moves it): c is then
  the left null vector of the ungauged problem applied to the data. A constant that a condition
  determines (a pressure gradient fixed by a flow rate) has y nonzero there and is an ordinary
  unknown, never reported;
* zero weights are not enough: an unknown that an additional wall condition determines (a heat
  source found from a wall flux, the pressure of a squeeze film) has them too, on the gauge or the
  walls of another part of the problem. Without the column of a multiplier the equations lose no
  rank: they still hold a free level, which the gauge fixes. So (``_role``) a gauge row must shift
  one unknown by a constant (others may follow it: B = 2 T, S'' = T), and the conditions that
  determine c must be no more than the order of the unknowns they act on. Where one of the two
  fails, c is an unknown, or the matrix cannot tell (``GaugeDefect.certain``; a problem written in
  first order, T' = q and q' + c = g, is there): then ``explain()`` names it and nothing is
  warned. It is left unsaid only when a gauge moves it or no row can be a gauge;
* its rounding level is that of the sum y . b: ``GAUGE_ROUNDING`` eps x the sum of |y_i| times the
  terms of row i, (|A| |x|)_i. The rows of the mean group alone can hold nothing but the rounding
  of other wavenumbers (f = sin x) or of right-hand-side terms that cancel: the scale is then the
  largest term of the equation over all groups, and over its additive right-hand-side terms.

Above rounding, a constant is judged by its size: r = its term over the largest term of the equation
that holds it, the constant part of the equation left out (a source of mean 1e6 that a flux
balances does not hide a defect of 0.3). Data that N does not resolve have a mean known only to
their truncation, so a small r says nothing against the data. Up to ``SOLVE_TAIL_TOL``, the level at
which a solution is called under-resolved, r is a line of ``explain()``; above it, a warning, whose
text names both causes.

An equation whose terms are all within ``DATA_ROUNDING`` eps of the largest datum of the problem holds
nothing but the rounding of a formula (``(1 + c) - 1 - c`` for zero): its constant is not a defect.

A gauge constant can depend on some of the coordinates (``dz(dz(u)) + tc(x) = f`` with ``integ(u, z) = 0``
is one compatibility condition per x). Every unknown that lacks a coordinate of the problem and is
not a lifted tau is examined, wavenumber by wavenumber. One case is not found: a constant whose
value also depends on the gauge of another unknown (a'' + ta = b + f, where the level of b is itself
a gauge). Its weights have the structure of a pressure gradient that a flow rate determines, which
must not be reported.

All but the last are ratios of an equation's own terms: they depend on no unit and no equation's scale.
"""
# Provenance: findings 7E-6 (round 7, pure-Neumann gauge) and H8C-C5 (Stokes script of
# Dedalus) (0.5.3); tests/discretize/test_gu53_compatibility.py, acceptance F1190. The
# judgement by size replaces an estimate of the truncation of the data, which failed both ways
# (review gu53_adv, P1-B1 and P1-N4).
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from ..ir.expr import Gradient, Interpolate
from ..ir.symmetry import rounding_of_data
from .equation_scale import solution_functionals

__all__ = ["GaugeDefect", "gauge_defects", "SolveStatement"]

#: a gauge constant at most GAUGE_ROUNDING x eps x the terms that determine it is rounding
GAUGE_ROUNDING = 64.0
#: weight of a gauge value on the constant, relative to the largest weight of the block-scaled
#: system, at or below which the constant does not depend on the gauge
GAUGE_INDEPENDENT = 1e-9
#: a gauge row fixes the level of an unknown when a unit datum in it moves one coefficient of that
#: unknown, and its other ones by at most this fraction (block-scaled system)
LEVEL_ALONE = 1e-6
#: a nonlinear solve satisfies its equations to its tolerance, not to rounding: its gauge
#: constants are reported above this fraction of the terms
NEWTON_DEFECT = 1e-8


@dataclass(frozen=True)
class GaugeDefect:
    """A gauge constant that is not zero to rounding (``gauge_defects``)."""

    name: str            # the constant unknown
    value: complex       # its value (the largest one, when it depends on a coordinate)
    relative: float      # its term over the largest varying term of the equation it is in
    equations: tuple     # indices of the equations that hold it
    text: str            # those equations, as written
    level: float         # above it the defect is warned, not only named
    tail: float = 0.0    # largest spectral tail measured on the solution and its data
    certain: bool = True # False: it can also be an unknown that an additional condition determines

    @property
    def warned(self) -> bool:
        """Whether it is a defect for certain, above the level of an under-resolved solution."""
        return self.certain and self.relative > self.level

    def explain(self) -> str:
        """The defect, where it went and what to do."""
        from ..resolution import SOLVE_TAIL_TOL
        v = self.value
        val = f"{v.real:.6g}" if abs(v.imag) <= abs(v) * np.finfo(float).eps else f"{v:.6g}"
        if not self.certain:
            return (f"the constant {self.name} = {val} ({self.relative:.1e} of the largest varying term "
                    f"of its equation) in {self.text} is either an unknown that one of the conditions "
                    "determines, and this is its value, or a constant added to close the problem: it "
                    "should then be zero, and the data are not compatible. The equations do not tell "
                    "which")
        head = (f"the gauge constant {self.name} = {val} ({self.relative:.1e} of the largest varying "
                "term of its equation) is not zero")
        if not self.warned:
            return (f"{head}. The data satisfy the compatibility condition of this problem to that, "
                    f"below {self.level:g}, the level at which a solution is called under-resolved. "
                    "Data given to few digits or cut by N do this, and so does a small "
                    "incompatibility: a larger N tells them apart")
        cut = (f"a spectral tail of {self.tail:.1e} was measured" if self.tail > SOLVE_TAIL_TOL
               else "no large spectral tail was measured")
        return (f"DATA NOT COMPATIBLE to {self.relative:.1e}, {head}. Either the right-hand sides and "
                "boundary data do not satisfy the compatibility condition of this problem (a source "
                "integrates to the flux through the boundary; a force that nothing balances has zero "
                f"mean), or N does not resolve them ({cut}). {self.name} makes up the difference in "
                f"{self.text}: the solution returned is that of the changed equation, and the "
                f"residual does not show it. Correct the data or raise N; if {self.name} is an "
                "unknown you want (a uniform sink that balances given fluxes), this is its value")


class SolveStatement:
    """What a direct solve says about its answer: the spectral tails
    (``conatus.resolution.SolutionTails``, whose attributes are read through) and the
    gauge constants found by ``gauge_defects``."""

    def __init__(self, tails: Any, defects: list[GaugeDefect], unchecked: str = "") -> None:
        self.tails, self.defects, self.unchecked = tails, defects, unchecked

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "tails":     # not yet set while unpickling
            raise AttributeError(name)
        return getattr(self.tails, name)

    def statement(self) -> str:
        """The lines of ``explain()``."""
        lines = ["compatibility check: " + d.explain() for d in self.defects]
        if self.unchecked:
            lines.append(f"compatibility check: not run ({self.unchecked})")
        tails = self.tails.statement()
        return "\n  ".join(lines + ([tails] if tails else []))


def _scatter(plan: Any) -> Callable | None:
    """The method that writes a group vector into the coefficient arrays (public on the curved
    plans); None for a plan of one coupled system."""
    return getattr(plan, "scatter_group", None) or getattr(plan, "_scatter_group", None)


def _full(plan: Any, group: Any) -> Any:
    """The full matrices of one group (of the whole system on a mapped domain)."""
    return plan.matrices(reduced=False) if group is None else plan._assemble(group)


def _group_vectors(plan: Any, groups: list, coeffs: Mapping[str, Any]) -> list[np.ndarray]:
    """The full group vectors of ``coeffs``. Every plan writes a group vector into the coefficient
    arrays (``_scatter``); writing the positions 1, 2, ... once gives the inverse map."""
    write = _scatter(plan)
    if write is None:                                    # one coupled system: components in order
        return [np.concatenate([np.ravel(coeffs[v.name][c]) for v in plan.variables
                                for c in coeffs[v.name]])]
    sizes = [_full(plan, g).L.shape[1] for g in groups]
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    pos = {v.name: np.zeros(np.shape(coeffs[v.name]), dtype=complex) for v in plan.variables}
    for g, o, n in zip(groups, off[:-1], sizes, strict=True):
        if n:
            write(g, np.arange(o + 1, o + n + 1, dtype=complex), pos)
    x = np.zeros(int(off[-1]), dtype=complex)
    for name, p in pos.items():
        at = np.nonzero(p)
        x[p[at].real.astype(np.int64) - 1] = np.asarray(coeffs[name])[at]
    return [x[a:b] for a, b in zip(off[:-1], off[1:], strict=True)]


def _equation_terms(gm: Any, x: np.ndarray, n_eq: int, mean: bool = False) -> np.ndarray:
    """Per equation, the largest (|A| |x|)_i over its rows in one group. ``mean``: without the
    constant part of a differential equation, the first row of each of its components."""
    out = np.zeros(n_eq)
    if not gm.L.shape[0]:
        return out
    terms, first = abs(gm.L) @ np.abs(x), set()
    if mean:
        for i, r in enumerate(gm.rows):
            key = (r[0], str(r[1]))
            if r[2] == "bulk" and key not in first:
                first.add(key)
                terms[i] = 0.0
    np.maximum.at(out, np.array([r[0] for r in gm.rows], dtype=int), terms)
    return out


def _balance_size(plan: Any, gm: Any, x: np.ndarray, n_eq: int, mean: bool) -> np.ndarray:
    """Per equation of a Cartesian plan, the largest coefficient of A x (the data) in the basis of the
    unknowns; ``mean``: without the constant one. The rows are written in a basis whose functions grow
    with their degree (C_n^(2) after two derivatives), where the coefficients of the same data are
    smaller by about n: |x - 0.1| read three times too small beside its constant."""
    out = np.zeros(n_eq)
    zconv = getattr(getattr(plan, "layout", None), "zconv", None)
    if zconv is None or not getattr(gm, "lam", None):
        return out
    b = gm.L @ x
    for (e, comp), lam in gm.lam.items():
        if lam is None:                                  # no coefficients along the walls' axis
            continue
        rows = [i for i, r in enumerate(gm.rows) if r[2] == "bulk" and (r[0], r[1]) == (e, comp)]
        S = sp.csc_matrix(zconv(lam))
        if not rows or S.shape[0] != S.shape[1] or len(rows) % S.shape[0]:
            continue
        t = np.abs(spsolve(S, b[rows].reshape(-1, S.shape[0]).T).reshape(S.shape[0], -1))
        out[e] = max(out[e], float(t[int(mean):].max(initial=0.0)))
    return out


@dataclass(frozen=True)
class _Structure:
    """What the equations say about their unknowns, for ``_role``."""

    names: set          # unknowns that can be gauge constants
    gauges: set         # equations that can be gauges
    order: dict         # unknown -> its highest derivative across the walls (0 for a pressure)
    pressures: set      # unknowns that enter the equations under a gradient only
    taus: set           # names of the lifted taus
    flat: set           # unknowns that depend on no coordinate


def _role(w: np.ndarray, respond: Callable, gm: Any, j: int, n_const: int, st: _Structure) -> int:
    """What the constant of column ``j`` is (``w``: its weights on the rows of the block-scaled
    system, ``respond``: ``solution_functionals``): 2, a compatibility multiplier; 1, that or an
    unknown determined by a condition; 0, an ordinary unknown.

    A multiplier leaves a free level behind when its column is removed: some gauge row, of weight
    zero, shifts an unknown by a constant, and others follow. The gauges are the rows of
    ``st.gauges``, none of which may move the constant, or a point value (``p(z=0) = 0``, a boundary
    row). A row that moves the same unknown at another place of the group (the walls of the sine part,
    seen from the cosine part) is no gauge of it; when no other row is left the role is 0, and in
    every other doubtful case 1. The level alone
    does not tell (T_zz = u with a gauge on T, beside a u that three conditions determine): the
    conditions that determine the constant are counted against the order of the unknowns they act
    on, together and unknown by unknown."""
    zero = np.abs(w) <= GAUGE_INDEPENDENT * np.abs(w).max(initial=0.0)
    kind = np.array([r[2] for r in gm.rows])
    gauge = np.array([r[0] in st.gauges for r in gm.rows])
    if not np.all(zero[gauge]):
        return 0
    var = [(c[0], str(c[1])) for c in gm.cols]

    same = np.array([v[0] == var[j][0] for v in var])
    parts: dict = {}                                     # the columns of each unknown of the bulk
    for c, v in enumerate(var):
        if v[0] not in st.taus and v[0] not in st.names:
            parts.setdefault(v, []).append(c)

    def level(i: int) -> str | None:                     # the unknown that row i alone fixes
        v = np.abs(respond(i))
        at = int(np.argmax(v))
        alone = at != j and np.sum(v > LEVEL_ALONE * v[at]) == 1
        return var[at][0] if alone and var[at][0] not in st.taus else None

    def free(i: int) -> bool:                            # row i can be a gauge
        v = np.abs(respond(i))
        return not np.any(v[same] > LEVEL_ALONE * v.max())

    def shifts(i: int) -> bool:                          # and shifts an unknown by a constant
        v = np.abs(respond(i))
        return free(i) and any(np.sum(v[c] > LEVEL_ALONE * max(v[c].max(), LEVEL_ALONE * v.max())) == 1
                               for c in parts.values())
    walls = np.nonzero(zero & (kind == "boundary"))[0]
    rows_of_gauges = np.nonzero(gauge)[0]
    levels = [q for q in map(level, rows_of_gauges) if q]
    if not levels and not any(level(i) or shifts(i) for i in (*rows_of_gauges, *walls)):
        return int(any(free(i) for i in (*rows_of_gauges, *walls)))
    label = [(r[0], str(r[1])) for r in gm.rows]
    used = {label[i] for i in np.nonzero(~zero)[0]}
    rows = [i for i, e in enumerate(label) if e in used]
    L = sp.csr_matrix(gm.L)
    acted = {var[c] for c in np.unique(L[rows].nonzero()[1]) if c != j}
    on: dict = {}                    # condition -> the unknowns in it
    for i in rows:
        if kind[i] == "boundary":
            on.setdefault(label[i], set()).update(
                var[c] for c in L[[i]].nonzero()[1] if c != j and var[c][0] not in st.taus)
    alone = [next(iter(v)) for v in on.values() if len(v) == 1]
    if (len(on) <= sum(st.order.get(q, 0) for q, _ in acted if q not in st.taus)
            and all(alone.count(v) <= st.order.get(v[0], 0) for v in set(alone) if v[0] not in st.pressures)):
        return 2
    if len(levels) >= n_const and set(levels) & st.pressures:      # Darcy: the wall flux is all there is
        return 2
    return 1


def _bases(f: Any) -> int:
    """Number of coordinates a field or an equation depends on."""
    return 0 if f.domain is None else len(f.domain.bases)


def _outside_gradient(e: Any, v: Any) -> bool:
    """Whether the unknown ``v`` enters ``e`` other than under a gradient."""
    return e == v or (not isinstance(e, Gradient) and any(_outside_gradient(a, v) for a in e.args))


def _structure(plan: Any) -> _Structure:
    """The gauge constants and gauges a problem can have: both lack a coordinate of the problem; a
    lifted tau and a boundary condition do not count."""
    eqs = plan.problem.equations
    kinds = getattr(plan, "eq_kind", None) or [       # a mapped domain labels its rows only
        "boundary" if any(isinstance(n, Interpolate) for n in e.lhs.walk()) else "" for e in eqs]
    full = max([_bases(v) for v in plan.variables] + [_bases(e) for e in eqs])
    walls = {n.coord for e in eqs for n in e.lhs.walk() if isinstance(n, Interpolate)}
    bulk = [e.lhs for i, e in enumerate(eqs) if _bases(e) == full and kinds[i] != "boundary"]
    taus = set(plan.taus)
    unknowns = [v for v in plan.variables if v not in taus]
    order = {v.name: max((e.order_in(c, [v]) for e in bulk for c in walls), default=0) for v in unknowns}
    pressures = {v.name for v in unknowns if _bases(v) == full and order[v.name] <= 1
                 and not any(_outside_gradient(e, v) for e in bulk)}
    order = {v.name: 0 if v.name in pressures else order[v.name] * max(
        (len(getattr(b, "pieces", ())) or 1 for b in (v.domain.bases if v.domain else ())), default=1)
        for v in unknowns}                               # an interface holds conditions too
    return _Structure({v.name for v in unknowns if _bases(v) < full},
                      {i for i, e in enumerate(eqs) if _bases(e) < full and kinds[i] != "boundary"},
                      order, pressures, {v.name for v in taus},
                      {v.name for v in plan.variables if not _bases(v)})


def _scales(plan: Any, groups: list, coeffs: Mapping[str, Any], mean: Any, n_eq: int,
            cancel: Callable[[], list] | None) -> tuple[np.ndarray, np.ndarray, float]:
    """Over all groups: (per equation, its largest term, times the cancellation of its right-hand
    side; per equation, its largest term without the constant part; the largest datum of the
    problem)."""
    every, varying, largest = np.zeros(n_eq), np.zeros(n_eq), 0.0
    for g, x in zip(groups, _group_vectors(plan, groups, coeffs), strict=True):
        gm = _full(plan, g)
        largest = max(largest, float(np.abs(gm.L @ x).max(initial=0.0)))
        every = np.maximum(every, _equation_terms(gm, x, n_eq))
        varying = np.maximum(varying, np.maximum(_equation_terms(gm, x, n_eq, mean=g is mean),
                                                 _balance_size(plan, gm, x, n_eq, g is mean)))
    if cancel:
        every = every * np.array([max(1.0, r) if r else 1.0 for r in cancel()])
    return every, varying, largest


def gauge_defects(plan: Any, coeffs: Mapping[str, Any], *, reduced: bool = False,
                  cancel: Callable[[], list] | None = None, newton: bool = False,
                  tol: float | None = None, tail: float = 0.0) -> list[GaugeDefect]:
    """The gauge constants of a solved problem that are not zero to rounding (module docstring);
    empty for compatible data and for a problem without a gauge constant. ``reduced``: solved in
    the declared symmetry subspace. ``cancel``: per equation, the largest additive term of the
    right-hand side over the right-hand side (``plan.rhs_cancellation``). ``newton``: the
    coefficients come from a nonlinear solve (``NEWTON_DEFECT``), stopped at ``tol``: nothing
    below it is a defect, and the level of the warning is at least ``tol``. ``tail``: the largest
    spectral tail measured, for the text."""
    from ..resolution import SOLVE_TAIL_TOL
    tol = tol or 0.0
    st = _structure(plan)
    names, flat = st.names, st.flat
    if not any(np.any(np.asarray(coeffs[n])) for n in names):
        return []
    groups = [None] if _scatter(plan) is None else list(plan.groups)     # None: one coupled system
    # the group of the constant part of every field; the only one that holds a full constant
    mean = groups[0] if len(groups) == 1 else next(
        (g for g in groups if any(c[0] in flat for c in _full(plan, g).cols)), groups[0])
    looked = groups if names - flat else [mean]
    level = max(GAUGE_ROUNDING * float(np.finfo(float).eps), NEWTON_DEFECT if newton else 0.0, tol)
    n_eq = len(plan.problem.equations)
    scales = None
    best: dict[str, tuple] = {}
    for g, xg in zip(looked, _group_vectors(plan, looked, coeffs), strict=True):
        if not np.all(np.isfinite(xg)):
            return []                           # NaN is reported by the residual and the tails
        if not any(xg[j] for j, c in enumerate(_full(plan, g).cols) if c[0] in names):
            continue
        gm = plan.matrices(g, reduced)
        x = xg[gm.col_index]
        cols = [j for j, c in enumerate(gm.cols) if c[0] in names]
        A = sp.csc_matrix(gm.L)
        row_eq = np.array([r[0] for r in gm.rows], dtype=int)
        terms = abs(A) @ np.abs(x)
        by_eq = _equation_terms(gm, x, n_eq)
        found = []                              # (column, its largest term in each equation)
        for j in cols:
            c = A[:, [j]].tocoo()
            if not x[j] or not c.nnz:
                continue
            if gm.cols[j][0] not in flat and any(gm.rows[i][2] != "bulk" for i in c.row):
                continue                        # it enters a condition: a surface unknown
            own: dict[int, float] = {}
            for i, a in zip(c.row, np.abs(c.data * x[j]), strict=True):
                e = int(row_eq[i])
                own[e] = max(own.get(e, 0.0), float(a))
            if any(a > level * by_eq[e] for e, a in own.items()):
                found.append((j, own))
        if not found:
            continue
        Y, W, respond = solution_functionals(A, gm, [j for j, _ in found])
        respond = lru_cache(maxsize=None)(respond)       # the same rows for every constant of the group
        for k, (j, own) in enumerate(found):
            y = np.abs(Y[:, k])
            role = _role(W[:, k], respond, gm, j, len(cols), st) if np.all(np.isfinite(y)) else 0
            if not role:
                continue
            t = float(abs(x[j]))
            if t <= level * float(y @ terms):
                continue
            # the scale of the data this group does not hold: other groups, cancelling terms
            if scales is None:
                scales = _scales(plan, groups, coeffs, mean, n_eq, cancel)
            if all(scales[0][e] <= rounding_of_data(scales[2]) for e in own):
                continue                        # nothing in its equation but the rounding of a formula
            weight = np.zeros(n_eq)
            np.maximum.at(weight, row_eq, y)
            if t <= level * float(weight @ scales[0]):
                continue
            rel = max(a / max(float(scales[1][e]), a) for e, a in own.items())
            if rel > best.get(gm.cols[j][0], (0.0,))[0]:
                best[gm.cols[j][0]] = (rel, tuple(sorted(own)), role == 2)
    out: list[GaugeDefect] = []
    for name, (rel, eqs, certain) in best.items():
        val = np.ravel(np.asarray(plan.to_grid(name, coeffs[name])))
        val = complex(val[int(np.argmax(np.abs(val)))])
        text = ", ".join(f"equation [{e}] {str(plan.problem.equations[e])[:90]}" for e in eqs)
        out.append(GaugeDefect(name, val, rel, eqs, text, max(SOLVE_TAIL_TOL, tol), tail,
                               certain))
    return out
