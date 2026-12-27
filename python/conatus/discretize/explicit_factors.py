"""Known factors of the explicit terms along a line or a half line.

A time stepper holds a given field ``Z(y)`` by its coefficients on the functions of the axis. On a line and a half line these
functions decay (``exp(-y^2/2)``, ``exp(-y/2)``), so ``Z = y`` or ``1 + exp(-y)`` has no such series: the one cut at N is
another function between the points where it was read, and ``explicit(Z*dy(q))`` was wrong by up to 10 % without a word.

Only the product with an unknown must decay. So on these axes the evaluator multiplies the values of the given functions
themselves, taken on its grid (:class:`GridFactors`), and nothing is expanded but the product.

What still goes through the series is judged when the time stepper is built (:func:`judge_explicit_factors`): the argument of
a derivative of given data, a source (a term without an unknown, ``cos(Z)``), a factor given as an array, a function of the unknowns that is not zero
with them and is not in a product (``dt(q) = exp(q)``), a factor times a number taken from the unknowns (``Z*q(y=0)``,
``Z*integ(q)``). Refused when the last coefficients are above ``EXPLICIT_FACTOR_TAIL_TOL`` of the largest; a warning above
the ``ncc_tail_tol`` of the plan. A source that is only rough (an array, or values that decay) has a warning: it is exact at
the points of the grid. One that does not decay is exact there too, but its derivatives are not. ``every``: the same for every factor, for the evaluators that hold them all by
coefficients (adjoint, batches of runs)."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np

from .._calls import call
from ..errors import DiscretizationError, OptionError, ParameterError, UnderResolvedWarning, warn_user
from ..ir import expr as E
from ..ir.bases import Hermite, Laguerre
from ..ir.domain import Domain
from ..reference import transforms as T
from ..reference.evaluate import ReferenceEvaluator, on_grid
from ..tolerances import EXPLICIT_FACTOR_TAIL_TOL
from .rounding import rounding_window

__all__ = ["GridFactors", "judge_explicit_factors", "unbounded_axes"]

_CALCULUS = (E.Differentiate, E.Gradient, E.Divergence, E.Laplacian, E.Curl, E.Integrate, E.Interpolate)
#: times, in steps, at which a factor that holds the time is judged: the start, the first steps, and later ones that are
#: no simple fraction of a period
TIMES = (0.0, 0.731, 1.0, 2.0, 17.3, 1031.7, 33719.1)
#: sizes given to a number taken from the unknowns: the state is not known when the solver is built, nor its sign
SIZES = (1.0, -1.0, 0.1, -0.1, 10.0, -10.0)
#: rounding of the difference of two series, in eps times the largest coefficient
DIFFERENCE_ROUNDING = 64.0
_ON_GRID = (E.Mul, E.Dot, E.Outer, E.Cross, E.UnaryFunction, E.Power, E.Conj)


def unbounded_axes(domain: Any) -> list[tuple[int, Any]]:
    """(index of the coordinate, basis) of the Hermite and Laguerre axes."""
    return [(i, b) for i, b in enumerate(domain.basis(c) for c in domain.coordsys.coords)
            if isinstance(b, (Hermite, Laguerre))]


def parameter_values(x: E.Expr, params: Mapping[str, Any]) -> tuple:
    """(name, value) of every parameter of ``x`` now, the time included: what the values of ``x`` depend on beside the
    given fields. ``params`` is keyed by name; a parameter that has no value anywhere is refused, never read as None."""
    out = []
    for p in sorted(x.free_parameters(), key=lambda p: p.name):
        value = params.get(p.name, p.value)
        if value is None:
            raise ParameterError(f"no value for parameter {p.name}", where=f"Parameter('{p.name}') in the factor {x}",
                                 why="explicit terms are evaluated with numbers", fix=f"give {p.name} a value")
        out.append((p.name, repr(np.asarray(value).tolist())))
    return tuple(out)


class GridFactors:
    """Values on the dealiased grid of the expressions without an unknown, from the given functions. Those that
    a product of ``sides`` (the right-hand sides, None: zero) takes are read, and refused if not finite, at once; the others
    when an evaluation needs them: the coefficient of an implicit term may have no value on that finer grid."""

    def __init__(self, plan: Any, evaluator: Any, sides: list) -> None:
        self._domain, self._evaluator = plan.domain, evaluator
        self._given = {f: plan._ncc_callables.get(f) for f in plan._ncc_data}
        self._axes = unbounded_axes(plan.domain)
        self._cache: dict = {}
        # read once, here, as the coefficients of the time stepper are
        self._leaves: dict = {}
        for f in sorted(_multiplied(sides), key=lambda f: f.name):
            if self._sampled(f):
                self._leaves[f] = self._function(f, self._given[f])

    def _sampled(self, f: E.Field) -> bool:
        """Whether ``f`` is given by a function and depends on an unbounded axis."""
        return self._given.get(f) is not None and f.domain is not None and any(f.domain.has(b.coord) for _, b in self._axes)

    def holds(self, x: E.Expr) -> bool:
        """Whether ``x`` depends on an unbounded axis and on given fields only."""
        fields = x.free_fields()
        return bool(fields) and x.domain is not None and all(f in self._given for f in fields) and any(
            x.domain.has(b.coord) for _, b in self._axes)

    def _function(self, f: E.Field, d: Callable) -> np.ndarray:
        """The function ``d`` of a given field at the points of the grid along the unbounded axes; along the others, as
        every field of an explicit term, its series."""
        bases = [f.domain.basis(c) for c in self._domain.coordsys.coords]
        grids = []
        for i, b in enumerate(bases):
            g = np.zeros(1) if b is None else T.grid(b, dealias=isinstance(b, (Hermite, Laguerre)))
            grids.append(g.reshape([-1 if j == i else 1 for j in range(len(bases))]))
        for b, g in zip(bases, grids, strict=True):
            if not np.all(np.isfinite(g)):
                raise DiscretizationError(
                    f"the grid of the products along {b.coord.name} ({g.size} points for {b.size} modes) goes beyond the numbers "
                    f"of double precision, and an explicit term multiplies {f.name} on it",
                    fix=f"fewer modes along {b.coord.name}, or write the term implicitly")
        shape = tuple(g.size for g in grids)
        with np.errstate(all="ignore"):
            raw = call(d, *grids)
        out = on_grid(raw, f.rank, tuple(cs.dim for cs in f.tensorsig) + shape, f, d)
        for i, b in enumerate(bases):
            if b is not None and not isinstance(b, (Hermite, Laguerre)):
                out = T.backward(T.forward(out, b, axis=f.rank + i, dealias=False), b, axis=f.rank + i, dealias=True)
        if not np.all(np.isfinite(out)):
            raise DiscretizationError(f"the given field {f.name} is not finite at a point of the grid of the products, where an "
                                      "explicit term multiplies it", fix="give a function that is finite on the whole axis")
        return out

    def _leaf(self, f: E.Field, ev: Callable) -> np.ndarray:
        if f in self._leaves:
            return self._leaves[f]
        if self._sampled(f):
            self._leaves[f] = self._function(f, self._given[f])
            return self._leaves[f]
        return self._host(self._evaluator.to_grid(ev(f), f.rank))

    def _host(self, a: Any) -> np.ndarray:
        return a.get() if hasattr(a, "get") else np.asarray(a)

    def values(self, x: E.Expr, ev: Callable, params: Mapping) -> Any:
        """Values of ``x`` (:meth:`holds`), all its axes present; ``ev``: the coefficients of a node."""
        key = parameter_values(x, params)
        if x not in self._cache or self._cache[x][0] != key:
            factors, evaluator = self, self._evaluator

            class Evaluator(ReferenceEvaluator):
                def _eval_node(self, x: Any, inner: Any, bindings: Mapping, params: Mapping) -> np.ndarray:
                    if isinstance(x, E.Field):
                        return factors._leaf(x, ev)
                    if isinstance(x, _CALCULUS):
                        return factors._host(evaluator.to_grid(evaluator._full(ev(x), x), x.rank))
                    return super()._eval_node(x, inner, bindings, params)
            out = Evaluator(SimpleNamespace(coordsys=self._domain.coordsys)).evaluate(x, {}, params)
            self._cache[x] = (key, evaluator.xp.asarray(out))
        return self._cache[x][1]


def _multiplied(sides: list) -> set:
    """The fields that a product or a pointwise function of ``sides`` takes on the grid."""
    out: set = set()
    for n in (n for side in sides if side is not None for n in side.walk()):
        if isinstance(n, (E.UnaryFunction, E.Power)) or isinstance(n, _ON_GRID) and sum(bool(a.free_fields()) for a in n.args) > 1:
            out |= n.free_fields()
    return out


def _by_series(x: E.Expr, unknowns: frozenset, arrays: frozenset, every: bool, on_grid: bool = False,
               source: bool = True) -> Iterator[tuple[E.Expr, bool]]:
    """The expressions of ``x`` that are held by their coefficients though they may not decay (module docstring), and
    whether each is a source: a term of the equation, without an unknown. ``arrays``: the fields without a function;
    ``every``: all the factors; ``on_grid``: only the values of ``x`` are used."""
    if not x.free_fields() & unknowns:
        if x.free_fields() and (every or not on_grid):
            yield x, source and not on_grid
        if on_grid and every:
            return
        for n in x.walk():
            if isinstance(n, _CALCULUS) and n.args[0].free_fields():
                yield n.args[0], False
            elif on_grid and isinstance(n, E.Field) and n in arrays:
                yield n, False
        return
    varying = [a for a in x.args if a.free_fields() or a.domain is not None]
    if isinstance(x, E.Mul) and len(varying) == 1:               # a number times one factor: held as that factor is
        yield from _by_series(varying[0], unknowns, arrays, every, on_grid, source)
        return
    pointwise = isinstance(x, (E.UnaryFunction, E.Power))
    if isinstance(x, _ON_GRID) and (every or not (on_grid and pointwise)):
        yield x, False                                           # expanded there
    inside = isinstance(x, _ON_GRID) or on_grid and isinstance(x, E.Add)
    source = source and isinstance(x, E.Add)
    args = list(x.args)
    if isinstance(x, E.Add) and not on_grid:                     # tanh(Z + 1) - tanh(Z) decays, its two terms do not
        given = [a for a in args if not a.free_fields() & unknowns]
        if len(given) > 1:
            args = [a for a in args if a.free_fields() & unknowns] + [sum(given[1:], given[0])]
    for a in args:
        yield from _by_series(a, unknowns, arrays, every, inside, source)


class _WithNumbers(ReferenceEvaluator):
    """Evaluates at unknowns = 0, except what is taken from them and does not depend on ``coord`` (``q(y=0)``, ``integ(q)``):
    such numbers are not zero in a run. Each is ``size`` times a value of its own between 0.5 and 1.5, so that two of them
    do not cancel."""

    def __init__(self, plan: Any, x: E.Expr, coord: Any, unknowns: frozenset, size: float) -> None:
        domain = x.domain
        for n in x.walk():
            domain = Domain.union(domain, n.domain)
        super().__init__(domain)
        self._plan, self._coord, self._unknowns, self._size, self._count = plan, coord, unknowns, size, 0

    def _eval_node(self, x: Any, ev: Any, bindings: Mapping, params: Mapping) -> np.ndarray:
        if (x.domain is None or not x.domain.has(self._coord)) and x.free_fields() & self._unknowns:
            shape = self._plan._grid_shape(x.domain, x.tensorsig)
            components = shape[:x.rank]
            k = self._count + np.arange(int(np.prod(components))).reshape(components + (1,) * (len(shape) - x.rank))
            self._count += k.size
            return np.broadcast_to(self._size * (0.5 + (k * (np.sqrt(5) - 1) / 2) % 1), shape)
        return super()._eval_node(x, ev, bindings, params)


def _tail(plan: Any, x: E.Expr, axis: int, coord: Any, data: Mapping, unknowns: frozenset) -> float:
    """Relative tail of the series of ``x`` along the coordinate ``coord`` (number ``axis``), at unknowns = 0, and of what
    the numbers taken from them add to it, the worst of SIZES: apart, so that the size of the given data does not hide
    it. 0 for what is zero or cannot be evaluated: an overflow, or log(q) at q = 0, which the evaluator refuses if it happens in the run."""
    rank = len(x.tensorsig)

    def values(size: float) -> np.ndarray | None:
        try:
            with np.errstate(all="ignore"):
                g = np.asarray(_WithNumbers(plan, x, coord, unknowns, size).evaluate(x, data, plan.params))
        except (OptionError, ParameterError):
            return None
        return g if np.all(np.isfinite(g)) else None

    def coefficients(g: np.ndarray) -> np.ndarray:
        plan._refuse_unbounded_constant(g, x.domain, rank)
        g = np.broadcast_to(g, plan._grid_shape(x.domain, x.tensorsig))
        return np.moveaxis(np.abs(plan._to_coeffs(g, x.domain, rank)), rank + axis, 0)

    zero, worst, rounding = values(0.0), 0.0, 0.0
    if zero is not None and np.any(zero):
        c = coefficients(zero)
        worst = float(c[rounding_window(len(c))].max() / c.max())
        rounding = DIFFERENCE_ROUNDING * np.finfo(float).eps * float(c.max())
    if any((n.domain is None or not n.domain.has(coord)) and n.free_fields() & unknowns for n in x.walk()):
        for g in map(values, SIZES):
            if g is None:
                continue
            c = coefficients(g if zero is None else g - zero)
            if c.max() > rounding:
                worst = max(worst, float((c[rounding_window(len(c))].max() - rounding) / c.max()))
    return worst


def _only_rough(plan: Any, x: E.Expr, axis: int, basis: Any, data: Mapping, arrays: frozenset) -> bool:
    """Whether the source ``x`` holds an array that varies, or is small at the outer tenth of the points."""
    if any(np.ptp(np.abs(data[f])) > 0 or np.ptp(np.angle(data[f])) > 0 for f in x.free_fields() & arrays):
        return True
    with np.errstate(all="ignore"):
        g = np.moveaxis(np.abs(plan._eval_grid(x, x.domain, data)), len(x.tensorsig) + axis, 0)
    n = max(len(g) // 10, 2)
    edge = max(g[-n:].max(), g[:n].max() if isinstance(basis, Hermite) else 0.0)
    return bool(edge <= EXPLICIT_FACTOR_TAIL_TOL * g.max())


def judge_explicit_factors(plan: Any, sides: list, every: bool = False, time: str | None = None, dt: float = 1.0,
                           times: Iterable[float] | None = None, refuse: bool = True, said: set | None = None) -> bool:
    """Refuse or warn, for the right-hand sides ``sides`` (None: zero) of a time stepper of step ``dt`` built on ``plan``;
    returns whether given data without an unknown move with the time.

    ``time``: name of the parameter that is the time. What holds an unknown is judged once, at TIMES x ``dt``, the worst
    deciding: no other time is read, one that is not a multiple of the step would make the answer depend on the unit of time.
    Given data that move are judged at the start only, then with ``times``, those of a run, when it begins (a pulse that
    is right for the whole run is not refused for where it would be later); ``refuse=False``: a warning only. ``said``: what
    has had its warning, kept by the caller.
    A source that is only rough (:func:`_only_rough`) is not refused: it is exact at the points where it is given."""
    axes = unbounded_axes(plan.domain)
    if not axes:
        return False
    unknowns = frozenset(plan.variables)
    arrays = frozenset(f for f in plan._ncc_data if f not in plan._ncc_callables)
    data = {**plan._ncc_data, **{v: np.zeros(plan._grid_shape(v.domain, v.tensorsig)) for v in unknowns}}
    seen: set = set()
    said = set() if said is None else said
    moves = False
    for i, side in enumerate(sides):
        for x, source in () if side is None else _by_series(side, unknowns, arrays, every):
            if (x, source) in seen or x.domain is None or not any(x.domain.has(b.coord) for _, b in axes):
                continue
            seen.add((x, source))
            clock = [p for p in x.free_parameters() if p.name == time]
            moving = bool(clock) and not every and not x.free_fields() & unknowns
            moves |= moving
            if times is not None and not moving:
                continue
            read = list(times) if times is not None else [0.0] if moving else [k * dt for k in TIMES]
            # a parameter with its own value and not a number: exp(1e9 t) must overflow in the evaluation, not here
            at = [x.substitute(dict.fromkeys(clock, E.Parameter(f"{time} (judged)", t))) for t in read] if clock else [x]
            for axis, b in axes:
                if not x.domain.has(b.coord):
                    continue
                tails = [_tail(plan, e, axis, b.coord, data, unknowns) for e in at]
                tail = max(tails)
                kind = "Hermite" if isinstance(b, Hermite) else "Laguerre"
                name = f"{x}, in an explicit term of equation [{i}],"
                when = "" if not clock else (f" (the largest at {len(at)} times, at t = {read[tails.index(tail)]:g})")
                rough = source and tail > EXPLICIT_FACTOR_TAIL_TOL and _only_rough(plan, at[tails.index(tail)], axis, b, data, arrays)
                if tail > EXPLICIT_FACTOR_TAIL_TOL and refuse and not rough:
                    raise DiscretizationError(
                        f"{name} is not represented along the unbounded axis {b.coord.name}: relative tail {tail:.1e} of its "
                        f"{b.size} {kind} coefficients"
                        + (f" (read at unknowns = 0, their values at a point and integrals up to {max(SIZES):g} of both signs)"
                           if x.free_fields() & unknowns else "") + when,
                        why=f"it is held here by its series on the {kind} functions, which decay: what does not decay (y, a "
                            "constant plus a layer, exp(q)) becomes another function between the points, and its derivatives "
                            "are wrong at the points too",
                        fix=("a factor that decays; or " if every else
                             "give the coefficient as a function of the coordinates, and the derivative of given data as data; write "
                             "out a product whose factors decay only together (Z*W*q(y=0) + W*q for (Z*q(y=0) + q)*W); or ")
                        + f"a finite interval that ends beyond the solution (walls(a, b) along {b.coord.name})"
                        + ("; or a shorter run" if times is not None else ""))
                level = (i, x, axis, tail > EXPLICIT_FACTOR_TAIL_TOL)        # a small tail does not silence a large one
                if tail > plan.ncc_tail_tol and level not in said:
                    said.add(level)
                    warn_user(f"{name} is under-resolved along {b.coord.name}: relative tail {tail:.1e} of its {b.size} {kind} "
                              f"coefficients{when} (accepted silently up to ncc_tail_tol = {plan.ncc_tail_tol:g}). The term is wrong by "
                              "about that much" + (" between the points of the grid" if rough else "")
                              + "; more modes or another scale reduce it", UnderResolvedWarning)
    return moves
