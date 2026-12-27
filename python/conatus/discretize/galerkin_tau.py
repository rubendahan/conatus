"""The taus of the equations on a half line.

On a half line the solution is a sum of N functions ``phi_n = L_n(y) exp(-y/2)`` that meet the ``m`` conditions
``B_j q = 0`` at the wall, and the residual of the equation is a combination of ``m`` tau functions and of
``phi_n, n >= N``. The usual tau functions are the last ones, ``phi_(N-1), ...``: the equation is then tested on the
functions of degree below ``N - m``, which are not those the solution is made of. With a coefficient that grows,
``y*dy(q)``, this gives a real growth rate of the order of ``N^2`` that the equation does not have, at every scale and
with every condition; with a constant one, ``dy(q)``, a false growth while the layer at the wall is not resolved.

Here the tau functions are the conditions themselves:

    tau_j(y) = sum_(n < N) (B_j phi_n) phi_n(y)

The residual is then orthogonal to every function that the solution can be (Galerkin's method), so with ``A`` the
operator, ``Re(rate) <= max Re <q, A q> / <q, q>`` over the functions that meet the conditions, whatever the
polynomial coefficient, the order and the conditions, and also for a system of equations. This bounds the growth; the
accuracy is that of the functions, spectral once the solution is resolved.

This holds for a tau in the equation that gives the rate of the unknown. An equation written as several,

    dt(q) = y^2 w + p dy(q) ,   w = lap(q) + tau ,

puts ``y^2 tau`` in the rate, which is not orthogonal to the solution, and had growing modes (rates 59, 99 and 167 at
N = 16, 32, 64 for p = 12). An equation that only defines an unknown (``w = lap(q)``, ``w = y*dy(q)``) can hold on all
the functions, so it keeps no tau: the conditions act where the rate is given (:func:`_moved`), and the matrices have
the rates of the one equation. The rate may stand on another name (``dt(z)``, ``z = q``). So do a streamfunction and its vorticity, with both conditions on the streamfunction.

The bound itself can be positive where the conditions leave the value free, ``dy(q) = 0`` or ``q = a dy(q)``: for ``m0 q'' +
m1 q'`` it holds (m0'(0) - m1(0)) q(0)^2 / 2, a drift that leaves the wall or a diffusion that grows from it. Rates above zero, false,
are found there (1.3, 0.69 and 0.34 for q'' - 12 q', scale 0.5); wall_value.py warns.

Written in the basis ``L^(q)_n`` of an equation of order ``q``, such a function has only its last ``q`` coefficients for
a condition at the wall (``B phi_n`` is a polynomial of ``n`` of degree below ``q``, which ``q`` differences cancel): the
matrices keep their size and their bands.

Every problem on a half line is written so. With constant coefficients the last functions give no false growth in a
diffusion ``dt(q) = lap(q)`` with a value or a flux at the wall, but they overestimate the growth, up to 50 times, that a
Robin condition of the other sign (``q + a*dy(q) = 0``, a > 0) really has, when ``a`` is not resolved.

What cannot be written this way is in :attr:`GalerkinTaus.why`, and a warning says it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..ir import expr as E
from .projection import _orders, _own, varying_factor

__all__ = ["GalerkinTaus", "condition_functions", "read_galerkin_taus", "tau_blocks"]


def _lifts(x: E.Expr, coord: Any, inside: bool = False) -> list[tuple[E.Lift, bool]]:
    """The tau terms of ``x``, each with whether an operator or a factor is applied to it."""
    if isinstance(x, E.Lift):
        return [(x, inside)]
    inside = inside or not isinstance(x, E.Add)
    return [t for a in x.args for t in _lifts(a, coord, inside)]


def _rated(x: E.Expr, unknowns: frozenset, eigenvalue: Any) -> set:
    """The unknowns under a time derivative or in a product with the eigenvalue."""
    if isinstance(x, E.TimeDerivative):
        return set(x.free_fields() & unknowns)
    if eigenvalue is not None and isinstance(x, E.Mul) and any(eigenvalue in a.free_parameters() for a in x.args):
        return set(x.free_fields() & unknowns)
    return set().union(*(_rated(a, unknowns, eigenvalue) for a in x.args))


@dataclass
class GalerkinTaus:
    """``own``: equation -> the unknown it is tested against (those without a tau are left out). ``emptied``: the
    equations whose taus act in another one. ``cut``: what the bound does not hold for (:func:`_flux_cut`). ``pairs``: (tau, its component) -> (condition, its
    component). ``why``: the reason when the taus stay the last functions, else None."""
    own: dict[int, Any]
    pairs: dict[tuple, tuple]
    why: str | None = None
    emptied: frozenset = frozenset()
    cut: str | None = None


def _defines(lhs: E.Expr, unknowns: frozenset, conditioned: set, given: bool = False) -> list:
    """The unknowns ``w`` that the equation ``lhs = ...`` gives on all the functions: one term, ``w`` or numbers times
    ``w``. An unknown with a condition of its own is not one of them. ``given``: with any given factor in place of numbers."""
    terms = lhs.args if isinstance(lhs, E.Add) else (lhs,)
    out = []
    for w in lhs.free_fields() & unknowns - conditioned:
        mine = [t for t in terms if w in t.free_fields()]
        if len(mine) == 1 and (mine[0] == w or isinstance(mine[0], E.Mul) and w in mine[0].args
                               and all(a == w or (not a.free_fields() & unknowns if given else
                                                  not a.free_fields() and a.domain is None) for a in mine[0].args)):
            out.append(w)
    return out


def _moved(plan: Any, i: int, q: Any, unknowns: frozenset, conditioned: set) -> int:
    """The equation where the taus of equation ``i``, whose conditions are on ``q``, act: the one that gives the rate of
    ``q``, or of ``z`` with ``z = q``, when ``i`` only defines another unknown; or the one that gives the rate of the unknown
    defined and holds its derivatives (vorticity and streamfunction, whose conditions are all on the streamfunction; a source that
    evolves by itself does not count). ``i`` itself otherwise."""
    lhs = [eq.lhs if plan.eq_kind[j] == "bulk" else None for j, eq in enumerate(plan.problem.equations)]
    if _rated(lhs[i], unknowns, plan.eigenvalue):
        return i
    defined = _defines(lhs[i], unknowns - frozenset(plan.taus), conditioned)
    rated = {j: _rated(e, unknowns, plan.eigenvalue) for j, e in enumerate(lhs) if e is not None}
    lifted = {j for j in rated if _lifts(lhs[j], plan.layout.zcoord)}
    fields, coord = unknowns - frozenset(plan.taus), plan.layout.zcoord
    same = [z for j, e in enumerate(lhs) if e is not None and not rated[j] and j not in lifted
            and q in (pair := e.free_fields() & fields) and len(pair) == 2 and e.order_in(coord, pair) == 0
            and set(_defines(e, pair, set())) == pair for z in pair - {q}]
    for w in defined:
        for v in (q, *same, *([w] if any(w in on and lhs[j].order_in(coord, [w]) for j, on in rated.items()) else [])):
            to = [j for j, on in rated.items() if v in on]
            if len(to) == 1 and rated[to[0]] == {v} and (v == w or to[0] not in lifted) and (
                    lhs[to[0]].tensorsig == lhs[i].tensorsig):
                return to[0]
    return i


def _wall_order(x: E.Expr, on: frozenset, coord: Any) -> int:
    """Highest derivative along ``coord`` of the unknowns ``on`` in ``x``, traces included; -1 without them."""
    if not x.free_fields() & on:
        return -1
    return max((_wall_order(a, on, coord) for a in x.args), default=0) + _own(x, (coord,))


def _flux_cut(plan: Any, i: int, to: int, q: Any, unknowns: frozenset, conditioned: set) -> str | None:
    """``w = mu*dy(q)`` holds the N first functions of a product that has more, so its value at the wall is not zero where
    the flux is. ``dy(w)`` in the rate then adds ``q(0) w(0)`` to the bound, except when the conditions give ``q`` itself (and
    its derivatives below the order of ``w`` in the rate)."""
    coord, eqs = plan.layout.zcoord, plan.problem.equations
    if not varying_factor(eqs[i].lhs, unknowns, plan._varies):
        return None
    given = {_wall_order(eq.lhs, frozenset((q,)), coord) for j, eq in enumerate(eqs) if plan.eq_kind[j] != "bulk"}
    for w in _defines(eqs[i].lhs, unknowns - frozenset(plan.taus), conditioned):
        if not set(range(_wall_order(eqs[to].lhs, frozenset((w,)), coord))) <= given:
            return (f"{w.name} is a product with a coefficient that varies, cut at the {plan.layout.nz} functions of the basis, and "
                    f"equation [{to}] takes its derivative while the conditions leave {q.name} free at the wall")
    return None


def _factor_kept(plan: Any, i: int, unknowns: frozenset, conditioned: set) -> str | None:
    """``m*w = m*lap(q)`` with a given ``m``: divided by ``m`` it would be a definition; as written it keeps its tau."""
    lhs = [eq.lhs for eq in plan.problem.equations]
    fields = unknowns - frozenset(plan.taus)
    if _rated(lhs[i], unknowns, plan.eigenvalue) or not any(_rated(e, unknowns, plan.eigenvalue) for e in lhs):
        return None
    with_factor = set(_defines(lhs[i], fields, conditioned, given=True)) - set(_defines(lhs[i], fields, conditioned))
    if not with_factor:
        return None
    return f"equation [{i}] defines {min(w.name for w in with_factor)} with a given factor, so its conditions act in it and not in the rate"


def read_galerkin_taus(plan: Any, wanted: list[int]) -> GalerkinTaus:
    """The conditions that give the taus of the equations ``wanted`` of a plan on a half line."""
    coord = plan.layout.zcoord
    unknowns = frozenset(plan.variables)
    own: dict[int, Any] = {}
    taus: list[tuple[int, Any, tuple]] = []                      # (equation, tau, component)
    emptied: dict[int, int] = {}                                 # equation -> the one where its taus act
    conditioned = {f for j, eq in enumerate(plan.problem.equations) if plan.eq_kind[j] != "bulk"
                   for f in eq.lhs.free_fields() & unknowns}

    def no(reason: str) -> GalerkinTaus:
        return GalerkinTaus({}, {}, reason)

    for i in wanted:
        lhs = plan.problem.equations[i].lhs
        lifts = _lifts(lhs, coord)
        if not lifts:
            continue                                             # no condition is imposed through this equation
        fields = [t.args[0] for t, _ in lifts]
        if any(inside for _, inside in lifts):
            return no(f"equation [{i}] applies an operator or a factor to a tau term")
        if any(getattr(t, "lam", 0) for t, _ in lifts):
            return no(f"equation [{i}] chooses the level of its tau terms (lam=)")
        if any(not isinstance(f, E.Field) or f.tensorsig != lhs.tensorsig for f in fields):
            return no(f"a tau term of equation [{i}] is not a tau of the same rank alone")
        if any((f, c) in [t[1:] for t in taus] for f in fields for c in _components(f)):
            return no(f"a tau of equation [{i}] is used twice")
        hidden = frozenset(plan.taus) | set(fields)
        order = {v: _orders(lhs, (coord,), frozenset((v,)), plan._varies)[0]
                 for v in lhs.free_fields() & unknowns - hidden if plan.layout.zdep_of(v.domain)}
        rated = [v for v in _rated(lhs, unknowns, plan.eigenvalue) if v in order]
        top = [v for v, k in order.items() if k == max(order.values())]
        # dt(p) - lap(q) = 0, a wave equation with p = dt(q): the conditions are on q, and p meets them too
        top = [v for v in rated if v in top] or ([] if rated and max(order.values()) < 2 else top)
        if len(top) != 1 or top[0] in own.values() or top[0].tensorsig != lhs.tensorsig:
            return no(f"equation [{i}] does not say of which unknown it gives the evolution")
        own[i] = top[0]
        taus += [(i, f, c) for f in fields for c in _components(f)]
        to = _moved(plan, i, top[0], unknowns, conditioned)
        if to != i:
            emptied[i] = to
    if len(set(emptied.values())) != len(emptied) or set(emptied) & set(emptied.values()):
        return no("several equations define unknowns from the same one")
    cuts = [_flux_cut(plan, i, to, own[i], unknowns, conditioned) for i, to in emptied.items()]
    cuts += [_factor_kept(plan, i, unknowns, conditioned) for i in own if i not in emptied]
    for i, to in emptied.items():
        own[to] = own.pop(i)
    taus = [(emptied.get(i, i), f, c) for i, f, c in taus]
    if not taus:
        return no("no tau term")
    # the conditions, compiled at the largest wavenumbers, where no term is zero by symmetry
    group = plan.groups[-1]
    comp = plan._compiler(group)
    mine = set(own.values())
    rows: dict[tuple, set] = {}                                  # (condition, component) -> {(unknown, component)}
    for j, eq in enumerate(plan.problem.equations):
        if plan.eq_kind[j] == "bulk" or not eq.lhs.free_fields() & mine:
            continue
        if _rated(eq.lhs, unknowns, plan.eigenvalue):
            return no(f"condition [{j}] holds the time derivative or the eigenvalue")
        for c, e in comp.compile(eq.lhs, "L").items():
            on = {k for k, b in e.blocks.items() if b.nnz and k[0] in mine}
            if on:
                rows[(j, c)] = on
                for k in on:
                    b = e.blocks[k]
                    if np.iscomplexobj(b.data) and abs(_transposed(plan, group, (j, c), k) - b.conj().T).max() != 0:
                        if not any(np.iscomplexobj(p) for p in plan.params.values()):
                            return no(f"condition [{j}] has a complex coefficient")
    if len(rows) != len(taus):
        return no(f"{len(taus)} tau terms for {len(rows)} conditions on the same unknowns")
    pairs: dict[tuple, tuple] = {}
    left = dict(rows)
    for i, f, c in taus:                                         # first a condition on this component alone
        key = (own[i], c)
        near = sorted(left, key=lambda r: (left[r] != {key}, key not in left[r], r))
        r = near[0]
        if plan.layout.fdep_of(plan.problem.equations[r[0]].lhs.domain) != plan.layout.fdep_of(f.domain):
            return no(f"the tau {f.name} and condition [{r[0]}] do not depend on the same coordinates")
        pairs[(f, c)] = r
        del left[r]
    return GalerkinTaus(own, pairs, emptied=frozenset(emptied), cut=next((c for c in cuts if c), None))


def _components(f: E.Expr) -> list[tuple]:
    from .plan import _comps
    return _comps(f.tensorsig)


def _mirror(group: tuple) -> tuple:
    return tuple(replace(g, k=-g.k) if g.kind == "complex" else g for g in group)


def _transposed(plan: Any, group: tuple, condition: tuple, on: tuple) -> sp.csr_matrix:
    """The conjugate transpose of one condition on one component of an unknown. On complex Fourier modes it is the
    transpose of the row at the opposite wavenumbers: no value of a parameter is conjugated, so the matrices keep their
    form in the parameters."""
    lhs = plan.problem.equations[condition[0]].lhs
    return plan._compiler(_mirror(group)).compile(lhs, "L")[condition[1]].blocks[on].T.tocsr()


def condition_functions(plan: Any, group: tuple) -> dict[tuple, dict]:
    """For each tau, component by component of the unknowns, the coefficients of its function in this group."""
    comp = plan._compiler(_mirror(group))
    rows = {j: comp.compile(plan.problem.equations[j].lhs, "L") for j in {r[0] for r in plan._galerkin.pairs.values()}}
    return {tau: {on: b.T.tocsr() for on, b in rows[j][c].blocks.items()} if c in rows[j] else {}
            for tau, (j, c) in plan._galerkin.pairs.items()}


def tau_blocks(plan: Any, functions: dict, on: tuple, lam: int) -> dict[tuple, sp.csr_matrix]:
    """The columns of the taus in the equation of the unknown and component ``on``, whose rows are of level ``lam``."""
    fam, out = plan.layout.zfam, {}
    for tau, parts in functions.items():
        B = parts.get(on)
        if B is None or not B.nnz:
            continue
        U = sp.kron(sp.identity(B.shape[0] // fam.N), fam.conversion_chain(0, lam), format="csr")
        col = (U @ B).tocsr()
        # q differences of a polynomial of n of degree below q: what is left there is the rounding of its N terms
        rounding = (abs(U) @ abs(B)).tocsr() * (fam.N * np.finfo(float).eps)
        out[tau] = col.multiply(abs(col) > rounding).tocsr()
        out[tau].eliminate_zeros()
    return out
