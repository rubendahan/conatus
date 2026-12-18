"""Interface conditions of a compound interval (``cn.walls(a, c, b)``) when a given coefficient is
discontinuous at an interface.

Without a jump, an unknown ``f`` of order ``q`` along the wall coordinate is continuous at each
interface with its derivatives up to ``q - 1`` (:func:`conatus.model.taus._interface_conditions`).
With a coefficient ``k`` that jumps there, that rule is wrong: ``dx(k*dx(u)) = 0`` with
``k = 1 | K`` has the weak solution with ``u`` and the flux ``k*dx(u)`` continuous
(``u(0) = K/(K+1)`` on [-1, 1] with ``u(-1) = 0``, ``u(1) = 1``), while continuity of ``dx(u)``
gave ``u(0) = 1/2`` with a zero residual.

The rule used here, for the equation that receives the conditions of ``f``:

* peel the divergence form: ``E = dx(H_1) + R_1``, ``H_1 = dx(H_2) + R_2``, ... as long as a
  derivative along the wall coordinate acts on an expression holding a discontinuous given
  (``p`` levels; ``dx(...)`` times factors constant along the wall, and ``lap``/``div`` of a
  Cartesian geometry written with ``dx``);
* ``H_p`` has order ``r = q - p`` in ``f``; every remainder ``R_j`` has order ``<= r`` and holds no
  derivative of a discontinuous given (it is then a bounded function);
* the conditions are: ``f`` and its derivatives up to ``r - 1`` continuous, and the fluxes
  ``H_1, ..., H_p`` continuous (q conditions, as before). This is the weak form of the equation:
  ``dx(H_1) = rhs - R_1`` is bounded, so ``H_1`` is continuous, and so on inwards.

Refused with a :class:`~conatus.errors.BoundaryConditionError` naming the coefficient and the
interface: a derivative of a discontinuous given outside that structure (``dx(k)*dx(u)``), and a
discontinuous coefficient on the highest derivative of an equation not in divergence form
(``k*dx(dx(u))``: the intended flux is not known). Coefficients that are continuous at every
interface leave the conditions exactly as before (same expressions, same order)."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import BoundaryConditionError, UnsupportedError
from ..ir import (Add, Divergence, Field, Gradient, Mul, TimeDerivative, add, diff, mul,
                  neg)
from ..ir.expr_calculus import Differentiate, Laplacian

#: Relative size of the difference of the one-sided values of a given at an interface above which
#: it is discontinuous there (values and, where the equation differentiates it, derivatives).
#: The one-sided values are those of the Chebyshev interpolant of each piece at its resolution (the
#: representation the solver uses); a continuous given represented to NCC_TAIL_TOL = 1e-8 differs
#: by far less, a jump of a coefficient by far more. Declared in tolerances.DECLARED.
JUMP_RTOL = 1e-6

_DOC = "docs/site/guide/compound_intervals.md"


class _NotExpandable(Exception):
    pass


# ------------------------------------------------------------------------------------------------
# one-sided values of the given fields
# ------------------------------------------------------------------------------------------------

def _depths(e: Any, coord: Any, depth: int = 0, out: dict | None = None) -> dict:
    """Largest number of derivatives along ``coord`` applied to each field of ``e``."""
    out = {} if out is None else out
    if isinstance(e, Field):
        out[e] = max(out.get(e, 0), depth)
        return out
    own = 0
    if isinstance(e, Differentiate) and e.coord == coord:
        own = 1
    elif isinstance(e, Laplacian) and coord.system == e.coordsys:
        own = 2
    elif isinstance(e, (Gradient, Divergence)) and coord.system == e.coordsys:
        own = 1
    for a in e.args:
        _depths(a, coord, depth + own, out)
    return out


def _piece_ends(comp: Any, data: Any, coord: Any, piece: tuple, side: int, nder: int):
    """Values and derivatives (orders 0..nder) of the Chebyshev interpolant of ``data`` on one
    piece (a, b, N) at its end ``side`` (+1: b, -1: a), at the grid points of the other
    coordinates; and the largest |value| on the piece."""
    from ..reference.transforms import grid
    a, b, n = piece
    names = comp.model.geometry.coord_names
    w = names.index(coord.name)
    t = -np.cos(np.pi * (np.arange(n) + 0.5) / n)                 # Gauss-Chebyshev, ascending
    x = a + (b - a) * (t + 1) / 2
    grids = []
    for i, c in enumerate(names):
        g = x if i == w else np.asarray(grid(comp.bases[c], dealias=False))
        grids.append(np.reshape(g, [-1 if j == i else 1 for j in range(len(names))]))
    v = np.asarray(data(*grids))
    shape = np.broadcast_shapes(v.shape, tuple(len(np.ravel(g)) for g in grids))
    v = np.moveaxis(np.broadcast_to(v, shape), len(shape) - len(names) + w, -1).reshape(-1, n)
    T = np.cos(np.arange(n)[:, None] * np.arccos(t)[None, :])        # T_m(t_k)
    c = (2.0 / n) * (v @ T.T)
    c[:, 0] /= 2
    out = []
    for s in range(nder + 1):
        cs = np.polynomial.chebyshev.chebder(c, s, scl=2.0 / (b - a), axis=1) if s else c
        out.append(np.polynomial.chebyshev.chebval(float(side), cs.T))
    return out, float(np.max(np.abs(v))) if v.size else 0.0


def given_jumps(comp: Any, coord: Any, cpos: float, fields: Any, depth: dict) -> dict:
    """{given: text} for every given of ``fields`` (callables of the wall coordinate) that is
    discontinuous at the interface ``cpos``: its value, or a derivative of order below the number
    of derivatives the equations apply to it, differs on the two sides."""
    basis = comp.bases[coord.name]
    j = list(basis.interfaces).index(cpos)
    (a0, b0), (a1, b1) = basis.pieces[j], basis.pieces[j + 1]
    below, above = (a0, b0, basis.sizes[j]), (a1, b1, basis.sizes[j + 1])
    L = min(b0 - a0, b1 - a1)
    out = {}
    for g in sorted(fields, key=lambda f: f.name):
        data = comp.ncc.get(g)
        if not callable(data) or g.domain is None or not g.domain.has(coord):
            continue
        nder = max(depth.get(g, 0) - 1, 0)
        try:
            lo, s_lo = _piece_ends(comp, data, coord, below, +1, nder)
            hi, s_hi = _piece_ends(comp, data, coord, above, -1, nder)
        except Exception as e:  # noqa: BLE001 -- user data: any failure is refused below
            # the solver evaluates the given on its own grid, where it may work, so a skip here
            # left a jump at the interface unseen (review of 0.5.1, item 13: the A03 answer)
            from ..errors import OptionError
            msg = str(e).splitlines()[0][:160] if str(e) else ""
            raise OptionError(
                f"{g.name}: the given cannot be evaluated next to the interface "
                f"{coord.name} = {cpos:g} ({type(e).__name__}: {msg}), "
                "so a jump of it there cannot be checked",
                why="a coefficient that jumps at an interface needs the interface conditions of a "
                    "discontinuous coefficient; one that cannot be evaluated off the solver's "
                    "grid cannot be checked for a jump",
                fix=f"give {g.name} as a function of {coord.name} that accepts any array of points "
                    "(not values tabulated on the grid nodes)",
                doc="docs/site/guide/compound_intervals.md") from e
        scale = max(s_lo, s_hi)
        for s in range(nder + 1):
            d = np.abs(hi[s] - lo[s])
            ref = max(float(np.max(np.abs(hi[s]))), float(np.max(np.abs(lo[s]))), scale / L ** s)
            if not np.all(np.isfinite(d)) or ref == 0:
                continue
            if float(np.max(d)) > JUMP_RTOL * ref:
                what = g.name if s == 0 else f"d{coord.name}{'^' + str(s) if s > 1 else ''}({g.name})"
                if np.size(lo[s]) == 1:
                    txt = f"{what} = {_num(lo[s])} below, {_num(hi[s])} above"
                else:
                    txt = f"{what} jumps by up to {float(np.max(d)):.3g}"
                out[g] = txt
                break
    return out


def _num(v: Any) -> str:
    v = complex(np.ravel(v)[0])
    return f"{v.real:.6g}" if v.imag == 0 else f"{v:.6g}"


# ------------------------------------------------------------------------------------------------
# divergence form
# ------------------------------------------------------------------------------------------------

def _has(e: Any, J: Any) -> bool:
    return any(n in J for n in e.walk())


def _component(V: Any, c: Any) -> Any:
    """Component ``c`` of a Cartesian vector expression built from grad, products and sums."""
    if isinstance(V, Gradient) and not V.coordsys.curvilinear and V.args[0].rank == 0:
        return diff(V.args[0], c)
    if isinstance(V, Add):
        return add(*(_component(a, c) for a in V.args))
    if isinstance(V, Mul):
        tens = [a for a in V.args if a.rank > 0]
        if len(tens) == 1:
            return mul(*[a for a in V.args if a.rank == 0], _component(tens[0], c))
    raise _NotExpandable(str(V))


def _expand(e: Any, J: Any) -> Any:
    """``e`` with every lap/div/grad that acts on a discontinuous given written with partial
    derivatives (Cartesian), so that the derivative along the wall coordinate is explicit."""
    if not e.args or not _has(e, J):
        return e
    if isinstance(e, Laplacian) and not e.coordsys.curvilinear and e.args[0].rank == 0:
        X = _expand(e.args[0], J)
        return add(*(diff(diff(X, c), c) for c in e.coordsys.coords))
    if isinstance(e, Divergence) and not e.coordsys.curvilinear and e.args[0].rank == 1:
        V = e.args[0]
        return add(*(diff(_expand(_component(V, c), J), c) for c in e.coordsys.coords))
    if isinstance(e, (Laplacian, Divergence, Gradient)):
        raise _NotExpandable(str(e))
    new = [_expand(a, J) for a in e.args]
    return e if all(n is a for n, a in zip(new, e.args, strict=True)) else e.rebuild(new)


def _terms(e: Any) -> list:
    return list(e.args) if isinstance(e, Add) else ([] if e.is_zero() else [e])


def _flux_part(t: Any, coord: Any):
    """``(c, Y)`` when the term is ``c * d_coord(Y)`` with ``c`` constant along ``coord``."""
    if isinstance(t, Differentiate) and t.coord == coord:
        return None, t.args[0]
    if isinstance(t, Mul):
        ds = [a for a in t.args if isinstance(a, Differentiate) and a.coord == coord]
        rest = [a for a in t.args if not (isinstance(a, Differentiate) and a.coord == coord)]
        if len(ds) == 1 and all(a.domain is None or not a.domain.has(coord) for a in rest):
            return mul(*rest), ds[0].args[0]
    return None


def _bad_derivative(e: Any, coord: Any, J: Any):
    """A derivative along ``coord`` of an expression holding a discontinuous given, or None."""
    for n in e.walk():
        if isinstance(n, Differentiate) and n.coord == coord and _has(n.args[0], J):
            return n
    return None


def _display(H: Any) -> Any:
    """The flux with a leading minus sign removed (its continuity is the same condition)."""
    return neg(H) if str(H).startswith("-") else H


def interface_rule(comp: Any, coord: Any, cpos: float, f: Any, q: int, i: int, eqs: list,
                   V: Any, J: dict):
    """The q interface conditions of ``f`` at ``cpos`` when the givens ``J`` (``{field: text}``)
    are discontinuous there, as ``(kind, expr)`` pairs: ``("value", d)`` for continuity of
    ``d = d^m f`` and ``("flux", H)`` for continuity of the flux ``H``; None when the plain rule
    (value and derivatives up to q - 1) is the right one. Refuses what has no sound rule."""
    wall = coord.name
    label = comp.labels[i]
    names = ", ".join(sorted(g.name for g in J))
    detail = "; ".join(J[g] for g in sorted(J, key=lambda g: g.name))
    where = f"interface {wall} = {_g(cpos)}: {detail}"
    lhs, rhs = eqs[i]
    if not (_has(lhs, J) or _has(_as_expr(rhs), J)):
        return None
    try:
        E = _expand(lhs, J)
        R0 = _expand(_as_expr(rhs), J)
    except _NotExpandable as err:
        raise BoundaryConditionError(
            f"[{i}] {label}: {names} is discontinuous at the interface {wall} = {_g(cpos)} and "
            f"appears in {err}, which is not written with derivatives along {wall}",
            where=where, why="the interface conditions of a compound interval follow the "
            "divergence form of the equation (continuity of the flux); this operator is not "
            "expanded into one on this geometry",
            fix=f"write the term with d{wall}(...), e.g. d{wall}(k*d{wall}(u)) for div(k*grad(u))",
            doc=_DOC) from None
    if f.rank > 0:
        raise UnsupportedError(
            f"{f.name}: a vector unknown on a compound interval with {names} discontinuous at "
            f"{wall} = {_g(cpos)}", where=where,
            why="the flux rule at an interface is derived for scalar unknowns only",
            fix="write the components as scalar unknowns, or use one interval per region with "
                "your own matching conditions in the IR (expert layer)", doc=_DOC)
    if E.order_in(coord, [f]) != q:
        raise BoundaryConditionError(
            f"{f.name}: its order {q} along {wall} is not reached in [{i}] {label}, the equation "
            f"that receives its conditions, and {names} is discontinuous at {wall} = {_g(cpos)}",
            where=where, why="the flux at the interface is read from the equation of highest "
                             "order of the unknown",
            fix=f"send the conditions of {f.name} to the equation where it has order {q} (into=)",
            doc=_DOC)
    # peel the divergence form
    X, fluxes, rests = E, [], [R0]
    while True:
        D, R = [], []
        for t in _terms(X):
            fp = _flux_part(t, coord)
            (D if fp is not None else R).append(fp if fp is not None else t)
        if not any(_has(Y, J) for _, Y in D):
            break
        X = add(*(Y if c is None else mul(c, Y) for c, Y in D))
        rests.append(add(*R))
        fluxes.append(X)
    p = len(fluxes)
    H = X
    for part in rests + [H]:
        bad = _bad_derivative(part, coord, J)
        if bad is not None:
            raise BoundaryConditionError(
                f"[{i}] {label}: {bad} differentiates {names}, discontinuous at the interface "
                f"{wall} = {_g(cpos)}, outside a divergence form", where=where,
                why="the derivative of a jump is a Dirac mass at the interface; each piece "
                    "would drop it and the interface conditions would not follow from the "
                    "equation (a zero residual with a wrong solution)",
                fix=f"write the equation in divergence form, e.g. d{wall}(k*d{wall}({f.name})) "
                    f"instead of k*d{wall}(d{wall}({f.name})) + d{wall}(k)*d{wall}({f.name}): the "
                    f"flux k*d{wall}({f.name}) is then continuous", doc=_DOC)
    if p == 0:
        top = [t for t in _terms(E) if t.order_in(coord, [f]) == q and _has(t, J)]
        if q >= 2 and top:
            raise BoundaryConditionError(
                f"[{i}] {label}: the highest derivative of {f.name} along {wall} is multiplied by "
                f"{names}, discontinuous at the interface {wall} = {_g(cpos)}, and the equation "
                "is not in divergence form", where=where,
                why="the interface conditions then depend on the flux you mean: d" + wall
                    + f"(k*d{wall}({f.name})) makes k*d{wall}({f.name}) continuous, "
                    f"k*d{wall}(d{wall}({f.name})) taken literally makes d{wall}({f.name}) "
                    "continuous; they give different solutions",
                fix=f"write the divergence form, e.g. d{wall}(k*d{wall}({f.name})), or divide "
                    f"the equation by the coefficient so that the highest derivative has a "
                    "continuous one", doc=_DOC)
        return None
    r = H.order_in(coord, [f])
    low = [(j, part) for j, part in enumerate(rests) if part.order_in(coord, [f]) > r]
    if r != q - p or low:
        raise BoundaryConditionError(
            f"[{i}] {label}: with {names} discontinuous at the interface {wall} = {_g(cpos)} the "
            f"equation is not of the form d{wall}^{p}(flux) + lower-order terms in {f.name}",
            where=where, why="the interface conditions are the continuity of the fluxes and of "
                             f"{f.name} up to the order below the flux; terms of higher order "
                             "outside the divergence would carry a Dirac mass",
            fix=f"write every term of order above {r} in {f.name} inside the derivative", doc=_DOC)
    for flux in fluxes:
        if comp.eigenvalue is not None and any(n == comp.eigenvalue for n in flux.walk()) \
                or any(isinstance(n, TimeDerivative) for n in flux.walk()):
            raise UnsupportedError(
                f"[{i}] {label}: the flux {_display(flux)} at the interface {wall} = {_g(cpos)} "
                "contains the eigenvalue or a time derivative", where=where,
                why="an interface condition is a condition on the unknowns at one time",
                fix="move the eigenvalue or dt() term outside the derivative", doc=_DOC)
        lin = add(*(t for t in _terms(flux) if t.free_fields() & V))
        if not lin.is_zero() and lin.degrees(V) != frozenset({1}):
            raise UnsupportedError(
                f"[{i}] {label}: the flux {_display(flux)} at the interface {wall} = {_g(cpos)} is "
                "nonlinear in the unknowns", where=where,
                why="the interface conditions of the native layer are linear",
                fix="write the problem in the IR (expert layer) with your own conditions",
                doc=_DOC)
    out = []
    d = f
    for _m in range(r):
        out.append(("value", d))
        d = diff(d, coord)
    for flux in reversed(fluxes):
        out.append(("flux", flux))
    note = (f"Interface {wall} = {_g(cpos)}: {detail} (discontinuous); [{i}] {label} is in "
            f"divergence form, so {f.name}"
            + (f" and its derivatives up to order {r - 1}" if r > 1 else "")
            + (" is continuous and " if r >= 1 else " ")
            + ("the flux " if p == 1 else "the fluxes ")
            + ", ".join(str(_display(x)) for x in reversed(fluxes))
            + (" is" if p == 1 else " are") + " continuous (weak form); continuity of "
            + f"d{wall}{'^' + str(q - 1) if q > 2 else ''}({f.name}) would be wrong there")
    return out, note


def _as_expr(x: Any) -> Any:
    from ..ir import as_expr
    return as_expr(x)


def _g(v: float) -> str:
    return f"{v:g}"


__all__ = ["JUMP_RTOL", "given_jumps", "interface_rule"]
