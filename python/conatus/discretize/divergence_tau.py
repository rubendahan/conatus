"""Coefficient of the divergence tau of an incompressible flow between walls.

The native recipe adds the last velocity tau to the continuity equation, ``b div(u) + c tau = 0`` in
the last wall mode; the same tau stands in the momentum equation. Eliminating it leaves the feedback
``(b / c) div(u)`` on the momentum of the last mode, which only viscosity damps. With ``V`` the
coefficient of the viscous term (``V lap(u)`` in the equation as written), ``L`` half the distance
between the walls, ``N`` the wall modes and ``k`` the horizontal wavenumber, the discrete problem has
a growing mode that the equations do not have when

    x(k) / c = b L (k L)^2 / (V N^3) / c

is above a number measured between 5.4 (small ``k L``) and 17 (``k L`` = 100) for N = 16 to 128, and
4.7 at the lowest in 400 random channels between flat walls (N = 12): measured, not a law. In units where
every coefficient is 1, ``b L / V`` is the Reynolds number, so an ordinary run with a fine horizontal grid is concerned, and so is any flow written in SI units.

The coefficient belongs to the discretization: the continuous problem does not have it, and it moves
the discrete solution at truncation level only. ``c`` is 1, and the compiled equations are those of
earlier versions, while ``x`` at the largest ``k`` of the grid is below :data:`DIVERGENCE_TAU_LIMIT`.
Above, ``c(k) = 1 + x(k) / DIVERGENCE_TAU_LIMIT``: ``x / c`` stays below the limit in every group, a
group of small ``k`` keeps a coefficient near 1, and ``c`` is never below 1. The term is written in
the equations (``c - 1`` as a horizontal Laplacian), so every solver, residual and backend has it. On
a mapped domain (a horizontal derivative is not diagonal there) one ``c`` is used, that of the largest
``k``.

``b`` and ``V`` are read from the compiled equations: the response to a plane wave along the wall
coordinate. A factor without unknowns (a parameter, a given field, any function, power, product or sum of
them, ``sqrt(Pr/Ra)``) is evaluated at its values, not recognised by its form. On a mapped domain ``L`` is
half the largest physical gap and a given field is read at its physical points. Of a coefficient that
varies, the largest ``b`` and the smallest ``V`` on the grid count, but no less than the mean of ``V``
divided by ``N^2``, for a viscosity that is zero on a grid point. With ``V`` zero or small inside the
channel (2 z^2, 2 (z - 0.5)^2, 0.1 + 2 z^2; N = 24 to 96) growth was seen down to ``x / c`` = 22 on the
minimum and none below 20; on the mean the onset falls with ``N``, to 0.05 at N = 96. No ``c`` was found too
large for stability (Stokes flow decays alike for c = 1e2 to 1e8); for accuracy there is one,
:data:`DIVERGENCE_TAU_LARGE`. Some positive coefficients (exp(2 z)) give growing modes to the diffusion of a
scalar too: that is not this tau, and no ``c`` changes it. A viscous term on the right side (explicit) is
subtracted when that lowers ``V``. A viscosity that vanishes at a wall is another matter
(``wall_value``): no ``c`` changes it. When ``V`` cannot be read, ``c`` stays 1, and ``explain()`` and a warning say so on every
grid: nothing is concluded from the size of what was not read. Every path without a computed ``x`` ends in
that warning, a viscosity that is zero too: nothing damps the feedback then, the growth rate falls as ``1 /
c`` and no finite ``c`` removes it.

What damps the feedback is the total viscosity, implicit and explicit together. An explicit viscous term
without a number (a factor that varies in time or holds an unknown) may take part of the implicit one back:
``V`` is then the implicit one divided by :data:`UNKNOWN_CONTRAST`, and a warning names the term, that limit
and the factor to write on ``div(u)`` when the total falls lower.

``c`` is a function of the values of the parameters and of the given fields: the compiled problem carries
its rule (:class:`DivergenceTau`), every plan applies it again to its own values and data
(:func:`at_values`, with the calls of the user's functions recorded by the plan, which is built again when
one of them changes), and so does the parametric pencil. One value has one coefficient whatever the values
before it. A steady problem has no
growing mode and keeps coefficient 1."""
from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from .._calls import call
from ..errors import CorrectnessWarning
from ..ir import Add, Constant, Field, Mul, Parameter, add, as_expr, diff, mul
from ..ir.bases import Chebyshev, FourierBasis
from ..ir.expr_algebra import (Component, Conj, Cross, Dot, Outer, Power, UnaryFunction,
                               cartesian_cross_table, neg)
from ..ir.expr_base import UnitVector
from ..ir.expr_calculus import Curl, Differentiate, Divergence, Gradient, Laplacian, TimeDerivative
from ..ir.terrain import FINE_MIN, TerrainChebyshev

__all__ = ["DIVERGENCE_TAU_LIMIT", "DIVERGENCE_TAU_LARGE", "DivergenceTau", "at_values", "frozen",
           "attach", "stabilize", "warn_if_outside", "wave_response"]

#: Largest x / c (module docstring): about half of the smallest measured onset of the growing mode.
DIVERGENCE_TAU_LIMIT = 2.5
#: Why there is no coefficient: nothing damps the flow (a zero viscosity given to a plan).
ZERO = "is zero"
#: A total viscosity down to this fraction of the implicit one is allowed for when an explicit part has no number.
UNKNOWN_CONTRAST = 100.0
#: Above this coefficient the solution was seen to lose digits: explain() says so.
DIVERGENCE_TAU_LARGE = 1e6
#: At least so many points of each periodic coordinate hold a given coefficient (all those of the wall axis).
_SAMPLES = 8


class _Unread(Exception):
    """A term that holds the unknown in a form that is not read."""


def _plus(a: dict, b: dict) -> dict:
    out = dict(a)
    for p, v in b.items():
        out[p] = out[p] + v if p in out else v
    return out


def wave_response(e: Any, wave: dict, coord: Any, given: dict, values: Mapping = MappingProxyType({}),
                  unread: set | None = None) -> dict[int, np.ndarray]:
    """``{p: array}``: the factor of ``q^p`` in ``e`` when each field of ``wave`` is its constant array
    times ``exp(q z)``, ``z`` = ``coord``, and every other unknown is zero. ``given``: the values of the
    given fields (tensor axes first, then the grid); ``values``: of parameters, by name, before the
    declared ones. A factor without unknowns is evaluated point by point; one that cannot be (the derivative
    of a coefficient, a parameter without value) is NaN and named in ``unread``. The derivative of a
    coefficient that a product rule would give is left out (it is of lower order in ``q``)."""
    unread = set() if unread is None else unread

    def factor(e: Any) -> np.ndarray:
        """The values of an expression without unknowns."""
        if isinstance(e, Constant):
            return lift_axes(np.asarray(e.value), len(e.tensorsig))
        if isinstance(e, Parameter):
            v = values.get(e.name, e.value)
            if v is None or v != v:
                unread.add(e.name)
            return np.asarray(np.nan if v is None else v)                   # an eigenvalue: no number
        if isinstance(e, Field):
            if e not in given:
                raise _Unread(f"no values of {e.name}")
            return given[e]
        if isinstance(e, UnitVector):
            return lift_axes(np.eye(e.coordsys.dim)[e.index], 1)
        if isinstance(e, Add):
            return functools.reduce(np.add, map(factor, e.args))
        if isinstance(e, Mul):          # at most one factor is a tensor
            return functools.reduce(np.multiply, map(factor, e.args))
        if isinstance(e, (Dot, Cross, Outer)):
            return product(e, *map(factor, e.args), *(len(x.tensorsig) for x in e.args))
        if isinstance(e, Component):
            return factor(e.args[0])[e.index]
        with np.errstate(all="ignore"):         # a value outside the domain gives NaN: said
            if isinstance(e, Power):
                return np.power(factor(e.args[0]) + 0.0, e.exponent)
            if isinstance(e, UnaryFunction):
                return np.asarray(e.numpy_func(factor(e.args[0]) + 0.0))
        if isinstance(e, Conj):
            return np.conj(factor(e.args[0]))
        unread.add(str(e))
        return np.full(tuple(cs.dim for cs in e.tensorsig) + (1,) * ngrid, np.nan)

    def moves(e: Any) -> bool:
        return bool(e.free_fields() & set(wave))

    def rec(e: Any) -> dict[int, np.ndarray]:
        if not moves(e) or isinstance(e, TimeDerivative):
            return {}                   # a source, or a term of another unknown, zero here
        if isinstance(e, Field):
            return {0: lift_axes(np.asarray(wave[e], dtype=float), len(e.tensorsig))}
        if isinstance(e, Add):
            out: dict = {}
            for a in e.args:
                out = _plus(out, rec(a))
            return out
        if isinstance(e, (Mul, Dot, Cross, Outer)):
            if sum(map(moves, e.args)) > 1:
                raise _Unread(str(e))
            sides = [rec(a) if moves(a) else {0: factor(a)} for a in e.args]
            if isinstance(e, Mul):
                out = {0: np.asarray(1.0)}
                for r in sides:
                    out = {p + q: x * y for p, x in out.items() for q, y in r.items()}
                return out
            ra, rb = (len(x.tensorsig) for x in e.args)
            return {p + q: product(e, x, y, ra, rb) for p, x in sides[0].items() for q, y in sides[1].items()}
        if isinstance(e, Component):
            return {p: v[e.index] for p, v in rec(e.args[0]).items()}
        if not isinstance(e, (Differentiate, Gradient, Divergence, Laplacian, Curl)):
            raise _Unread(str(e))
        inner, i = rec(e.args[0]), coord.index
        if isinstance(e, Differentiate):
            return {p + 1: v for p, v in inner.items()} if e.coord == coord else {}
        if isinstance(e, Laplacian):
            return {p + 2: v for p, v in inner.items()}
        if isinstance(e, Divergence):
            return {p + 1: v[i] for p, v in inner.items()}
        if isinstance(e, Gradient):
            return {p + 1: np.stack([v if j == i else 0 * v for j in range(coord.system.dim)])
                    for p, v in inner.items()}
        rank = len(e.args[0].tensorsig)
        n = np.eye(coord.system.dim)[i]
        if coord.system.dim == 2:       # curl(psi) = (d_b psi, -d_a psi); curl(u) = d_a u_b - d_b u_a
            return {p + 1: (np.stack([n[1] * v, -n[0] * v]) if rank == 0 else n[0] * v[1] - n[1] * v[0])
                    for p, v in inner.items()}
        return {p + 1: cross3(coord.system, lift_axes(n, 1), v) for p, v in inner.items()}

    ngrid = max((v.ndim - len(f.tensorsig) for f, v in given.items()), default=0)

    def lift_axes(v: np.ndarray, rank: int) -> np.ndarray:
        return v.reshape(v.shape[:rank] + (1,) * ngrid)

    def cross3(cs: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out = [0 * (x[0] * y[0]) for _ in range(3)]
        for (i, j), (k, s) in cartesian_cross_table(cs).items():
            out[k] = out[k] + s * x[i] * y[j]
        return np.stack(out)

    def product(e: Any, x: np.ndarray, y: np.ndarray, ra: int, rb: int) -> np.ndarray:
        if isinstance(e, Cross):
            if len(x) != 3:
                raise _Unread(str(e))
            return cross3(e.args[0].tensorsig[0], x, y)
        la, lb = "abcd"[:ra], "efgh"[:rb]
        if isinstance(e, Dot):
            lb = la[-1] + lb[1:]
            return np.einsum(f"{la}...,{lb}...->{la[:-1]}{lb[1:]}...", x, y)
        return np.einsum(f"{la}...,{lb}...->{la}{lb}...", x, y)
    return rec(e)


def _given_values(bases: dict, ncc: Mapping, used: set) -> dict:
    """The given fields among ``used`` on some grid points of each periodic coordinate, all the wall ones and
    the walls themselves (first and last): a viscosity may vanish there, and the grid holds no wall."""
    from ..reference.transforms import backward, forward, grid
    nd, axes, pick, wall = len(bases), [], [], None
    for i, b in enumerate(bases.values()):
        x = np.asarray(grid(b, dealias=False)).ravel()
        if isinstance(b, FourierBasis):
            pick.append(np.arange(0, x.size, max(1, x.size // _SAMPLES)))
            x = x[pick[i]]
        else:
            wall = i, b
            pick.append(np.argsort(x))
            x = x[pick[i]]
            ends = b.bounds if np.all(np.isfinite(b.bounds)) else (x[0], x[-1])
            x = np.concatenate([ends[:1], x, ends[1:]])
        axes.append(x.reshape([-1 if j == i else 1 for j in range(nd)]))
    if wall and isinstance(wall[1], TerrainChebyshev):          # the physical height of each point
        flat = [x for i, x in enumerate(axes) if i != wall[0]]
        low, high = (np.asarray(f(*flat)) for f in (wall[1].terrain.bottom, wall[1].terrain.top))
        axes[wall[0]] = low + (high - low) * (1 + axes[wall[0]]) / 2
    shape = np.broadcast_shapes(*(x.shape for x in axes))

    def on_grid(f: Field, data: Any) -> np.ndarray:
        """Values given on the grid, or coefficients, at the same points."""
        rank, form = len(f.tensorsig), getattr(data, "layout", "grid")
        own = [b if f.domain is not None and f.domain.has(b.coord) else None for b in bases.values()]
        v = np.asarray(getattr(data, "data", data) if hasattr(data, "layout") else data)
        v = np.broadcast_to(v, tuple(cs.dim for cs in f.tensorsig) + tuple(b.size if b else 1 for b in own))
        for i, b in enumerate(own):
            if b is not None and form == "coeff":
                v = backward(v, b, axis=rank + i, dealias=False)
        for i, b in enumerate(own):
            if b is None:
                continue
            ends = None
            if wall and i == wall[0]:
                ends = np.take(v, [pick[i][0], pick[i][-1]], axis=rank + i)
                if type(b) is Chebyshev:                        # its series at the walls
                    c = np.moveaxis(forward(v, b, axis=rank + i, dealias=False), rank + i, -1)
                    ends = np.moveaxis(np.stack([c @ (-1.0) ** np.arange(b.size), c.sum(axis=-1)], axis=-1), -1, rank + i)
            v = np.take(v, pick[i], axis=rank + i)
            if ends is not None:
                v = np.concatenate([np.take(ends, [0], axis=rank + i), v, np.take(ends, [1], axis=rank + i)], axis=rank + i)
        return v

    out = {}
    for f, data in ncc.items():
        if f not in used:
            continue
        rank = len(f.tensorsig)
        if callable(data) and not isinstance(data, np.ndarray) and not hasattr(data, "layout"):
            v = call(data, *axes)
            if rank == 1 and isinstance(v, (tuple, list)):
                v = [np.broadcast_to(np.asarray(c), shape) for c in v]
            v = np.asarray(v)
            if v.ndim == rank:
                v = v.reshape(v.shape + (1,) * nd)
        else:
            v = on_grid(f, data)
        v = np.array(np.broadcast_to(v, tuple(cs.dim for cs in f.tensorsig) + shape))
        if wall:                                 # a formula without a value at the wall itself: its neighbour
            x = np.moveaxis(v, rank + wall[0], 0)
            for end, near in ((0, 1), (-1, -2)):
                x[end] = np.where(np.isfinite(x[end]), x[end], x[near])
        out[f] = v
    return out


def _terms(e: Any) -> Iterator[Any]:
    """The terms of a sum, a factor in front of a sum distributed."""
    if isinstance(e, Add):
        for a in e.args:
            yield from _terms(a)
    elif isinstance(e, Mul) and sum(isinstance(a, Add) for a in e.args) == 1:
        inner = next(a for a in e.args if isinstance(a, Add))
        for a in inner.args:
            yield from _terms(mul(*(a if x is inner else x for x in e.args)))
    else:
        yield e


def _at(v: np.ndarray, rank: int, i: int) -> Any:
    return v[i] if rank else v


class DivergenceTau:
    """The coefficient of one divergence tau as a function of the parameters.

    ``continuity``: the left side as written; ``momentum``: (left, right) sides of the equation of the
    velocity ``w`` (or of its wall-normal component); ``gauge``: the constant tau of the pressure, or 0;
    ``corr``: the divergence tau; ``mode``: the other velocity components of a normal-mode model, whose
    factors in the continuity equation give k (then one coefficient, as on a mapped domain); ``time``: the
    parameter that stands for the time, which has no single value."""

    def __init__(self, continuity: Any, momentum: tuple, gauge: Any, corr: Any, w: Field, coord: Any,
                 bases: dict, ncc: Mapping, mode: tuple = (), time: Any = None) -> None:
        self.time = {} if time is None else {time.name: np.nan}          # no value is its value
        self.continuity, self.momentum = continuity, tuple(as_expr(e) for e in momentum)
        self.w, self.coord, self.mode = w, coord, mode
        self.basis = bases[coord.name]
        fourier = {c: b for c, b in bases.items() if isinstance(b, FourierBasis)}
        #: the largest squared wavenumber along each periodic coordinate
        self.k2 = {c: (np.pi * b.size / b.length) ** 2 for c, b in fourier.items()}
        self.uniform = bool(mode) or isinstance(self.basis, TerrainChebyshev)
        self.plain = add(continuity, gauge, corr)
        self.term = corr if self.uniform else add(
            *(neg(diff(diff(corr, b.coord), b.coord)) for b in fourier.values()))
        #: half the distance between the walls: on a mapped domain, the largest physical one
        self.half = self.basis.length / 2
        if isinstance(self.basis, TerrainChebyshev):
            t = self.basis.terrain
            g = t._grids(FINE_MIN)
            self.half = float(np.max(t.top(*g) - t.bottom(*g))) / 2
        self.bases = dict(bases)
        self.used = {f for e in (continuity, *self.momentum) for f in e.free_fields()}
        #: the parameters and the data of this rule: the declared values, then those of a plan (``at``)
        self.values: dict = {}
        self.given: dict = {}
        self.why = ""
        self._last: tuple = ()
        #: explicit viscous terms without a number (a factor that varies in time, or an unknown)
        self.left_out: list[str] = []
        self.size = self.low = 0.0      # b and V of the last reading
        self._read(ncc)

    def _read(self, ncc: Mapping) -> None:
        self.why = ""
        if any(f in self.used for f in ncc):
            try:
                self.given = {**self.given, **_given_values(self.bases, ncc, self.used)}
            except Exception as e:  # noqa: BLE001 -- user data: said, never guessed
                self.why = self._unread(e)

    def at(self, values: Mapping | None, ncc: Mapping | None = None) -> DivergenceTau:
        """The same rule at these values of the parameters (the declared ones for the others) and with these
        data of the given fields."""
        new = any(f in self.used for f in ncc or {})
        if not new and dict(values or {}) == self.values:
            return self
        out = copy.copy(self)
        out.values, out._last = dict(values or {}), ()
        if new:
            out._read(ncc or {})
        return out

    # ------------------------------------------------------------------------ the rule
    def _unread(self, e: Exception) -> str:
        said = str(e).splitlines()[0][:80] if str(e) else type(e).__name__
        return f"could not be read ({said})"

    def _viscosity(self, values: Mapping, unread: set) -> np.ndarray:
        """The coefficient of the second wall derivative of ``w`` in its momentum equation at each point,
        read on a tangential component of a vector (the normal one would count ``grad(div(u))`` too)."""
        rank, dim = len(self.w.tensorsig), self.coord.system.dim
        t = 1 if self.coord.index == 0 else 0
        wave = {self.w: np.eye(dim)[t] if rank else np.asarray(1.0)}

        def second(e: Any) -> Any:
            r = wave_response(e, wave, self.coord, self.given, {**values, **self.time}, unread)
            if any(p > 2 for p in r):
                raise _Unread("a derivative of order above 2")
            return -_at(r[2], rank, t) if 2 in r else 0.0
        lhs, rhs = self.momentum
        implicit = total = second(lhs)
        self.left_out = []
        if not np.all(np.isfinite(implicit)):
            return np.asarray(implicit)
        named, unread = unread, set()           # what is not read on the right does not name the left
        for term in _terms(rhs):
            try:
                part = second(term)
                read = bool(np.all(np.isfinite(part)))
            except _Unread:             # advection for one: of lower order along the wall axis
                part, read = 0.0, term.order_in(self.coord, [self.w]) < 2
            if read:
                total = total - part
            else:
                self.left_out.append(str(term))
        implicit, total = np.abs(implicit), np.abs(total)
        if np.any(implicit != 0):
            low = np.minimum(implicit, total)
            # the readable part of a sum may take all of the implicit one back: V (g(T) - 1) lap(u)
            return np.maximum(low, implicit / UNKNOWN_CONTRAST) if self.left_out else low
        if self.left_out:
            named |= set(self.left_out)
            return np.asarray(np.nan)
        return total

    def _divergence(self, values: Mapping) -> tuple[float, float]:
        """(b, k^2 of a normal-mode model)"""
        rank = len(self.w.tensorsig)
        wave = np.eye(self.coord.system.dim)[self.coord.index] if rank else np.asarray(1.0)
        values = {**values, **self.time}
        r = wave_response(self.continuity, {self.w: wave}, self.coord, self.given, values)
        size = float(np.max(np.abs(r[1]))) if 1 in r else 0.0
        k2 = 0.0
        for f in self.mode if size else ():
            r = wave_response(self.continuity, {f: np.asarray(1.0)}, self.coord, self.given, values)
            k2 += float(np.max(np.abs(r.get(0, 0.0)))) ** 2 / size ** 2
        return size, k2

    def ratio(self, values: Mapping | None = None, k2: float | None = None) -> tuple[float, float, str]:
        """(alpha, the largest k^2, why there is no alpha): x(k) = DIVERGENCE_TAU_LIMIT alpha k^2 at these
        values of the parameters (None: those of the rule)."""
        values = self.values if values is None else values
        k2 = sum(self.k2.values()) if k2 is None else k2
        if k2 == 0 and not self.mode:
            return 0.0, k2, ""          # no horizontal wavenumber: x is zero
        if not np.isfinite(self.half):
            return 0.0, k2, "has no scale on an unbounded interval"
        if self.why:
            return 0.0, k2, self.why
        key = (k2, tuple(sorted((str(n), v) for n, v in values.items())))
        if self._last and self._last[0] == key:
            return self._last[1]
        alpha, why, unread = 0.0, "", set()
        try:
            visc = self._viscosity(values, unread)
            size, mode2 = self._divergence(values)
            k2 = mode2 if self.mode else k2
            if not (np.all(np.isfinite(visc)) and np.isfinite(size) and np.isfinite(k2)):
                why = "has no number" + (f" ({', '.join(sorted(unread))[:80]})" if unread else "")
            elif size == 0:
                why = "was read, but not the factor of div(u) in the continuity equation"
            else:
                low = max(float(np.min(visc)), float(np.mean(visc)) / self.basis.size ** 2)
                low /= UNKNOWN_CONTRAST if self.left_out else 1.0
                alpha, why = (self._alpha(size, low), "") if low > 0 else (0.0, ZERO)
                self.size, self.low = size, low
        except Exception as e:  # noqa: BLE001 -- an unread term: said, never guessed
            why = self._unread(e)
        self._last = (key, (alpha, k2, why))
        return alpha, k2, why

    def holds(self) -> float:
        """The smallest total viscosity at which x / c is DIVERGENCE_TAU_LIMIT with the coefficient kept."""
        alpha, k2, _ = self.ratio()
        return self._alpha(self.size, 1.0) * k2 / (1 + alpha * k2 if alpha * k2 > 1 else 1.0)

    def waits(self) -> bool:
        """Whether only a value to be given later is missing: a parameter of the implicit terms without
        value (time has none and is never one of them), a field without data."""
        names = {p.name for e in (self.continuity, self.momentum[0]) for p in e.free_parameters() if p.value is None}
        fields = {f for f in self.used if getattr(f, "name", "") and f"no values of {f.name}" in self.ratio()[2]}
        return bool(fields) or bool(names - set(self.values)) and self._readable(names)

    def _readable(self, names: set) -> bool:
        return not self.ratio({**dict.fromkeys(names, 1.0), **self.values})[2]

    def _alpha(self, size: float, visc: float) -> float:
        return size * self.half ** 3 / (visc * self.basis.size ** 3 * DIVERGENCE_TAU_LIMIT)

    def amount(self, values: Mapping | None = None, k2: float | None = None) -> float:
        """The factor A of ``term`` at these values: 0 (coefficient 1) in the safe range, else alpha, or
        alpha k^2 with one coefficient."""
        alpha, k2, _ = self.ratio(values, k2)
        return 0.0 if alpha * k2 <= 1 else (alpha * k2 if self.uniform else alpha)

    def lhs(self, amount: Any) -> Any:
        """The left side of the continuity equation with ``plain + amount term``."""
        return self.plain if isinstance(amount, float) and amount == 0 else add(self.plain, mul(amount, self.term))

    def mapped(self, mapping: Mapping) -> DivergenceTau:
        """The same rule for a problem whose variables are renamed (a linearization)."""
        out = copy.copy(self)
        out.plain, out.term = self.plain.substitute(mapping), self.term.substitute(mapping)
        return out

    # ------------------------------------------------------------------------ what is said
    def text(self) -> str:
        """A sentence for ``explain()``, or "" with coefficient 1 in the safe range."""
        alpha, k2, why = self.ratio()
        if why:
            return f"coefficient 1: the viscous term of the momentum equation {why}"
        aside = (f"; for a total viscosity down to {self.holds():.3g}: no number for the explicit "
                 f"{', '.join(self.left_out)}" if self.left_out else "")
        if not self.amount():
            return "coefficient 1" + aside if aside else ""
        top = 1 + alpha * k2
        out = (f"with coefficient {top:.3g}" if self.uniform else
               f"with coefficient 1 + {alpha:.3g} k^2 (k the horizontal wavenumber; up to {top:.3g} on this grid)")
        out += ", so that viscosity damps it in the last wall mode"
        if top > DIVERGENCE_TAU_LARGE:
            out += "; above about 1e6 the solution loses digits: use more points between the walls"
        return out + aside

    def fault(self, late: bool = False) -> str:
        """What a warning says when the coefficient could not be computed, or "". ``late``: every value has
        been given (a plan), so none is waited for."""
        _, k2, why = self.ratio()
        if not why and self.left_out:
            return (f"the viscous term {self.left_out[0][:80]} is explicit and has no number here (it holds the time "
                    "or an unknown). The coefficient of the divergence tau suits a total viscosity, implicit and "
                    f"explicit together, down to {self.holds():.3g}. If it falls lower anywhere in the run, the "
                    "discrete problem may have a growing mode that the equations do not have: write the continuity "
                    f"equation as f*div(u) = 0 with f at most {1 / (self._alpha(1.0, 1.0) * k2):.3g} times the "
                    "smallest total viscosity.")
        if not why or not late and self.waits():
            return ""
        return (f"the viscous term of the momentum equation {why}, so the divergence tau keeps coefficient "
                "1. The discrete problem may have a growing mode that the equations do not have, on a fine "
                "horizontal grid or with a small viscosity: compare with a run with more points between the "
                "walls (or fewer horizontal modes).")

    def warn(self, late: bool = False) -> None:
        """The warning of ``fault``, if any."""
        said = self.fault(late)
        if said:
            warnings.warn(said, CorrectnessWarning, stacklevel=2)


# ---------------------------------------------------------------------------- problems with rules
def attach(problem: Any, rules: dict[int, DivergenceTau]) -> None:
    """Give ``problem`` its rules ({equation number: rule}) and the left sides that its identity names
    (``io._identity.equations_hash``: the equations with coefficient 1)."""
    problem.divergence_taus = dict(rules)
    problem.plain_divergence_tau = {
        problem.equations[i].lhs.structural_hash: r.plain for i, r in rules.items()
        if problem.equations[i].lhs != r.plain}


def stabilize(problem: Any, row: int, momentum: int, w: Field, corr: Any, bases: list, ncc: Mapping | None = None,
              mode: tuple = ()) -> Any:
    """``problem``, whose equation ``row`` is written by hand as ``div(u) + corr + gauge = 0`` with ``corr``
    the last velocity tau in the last wall mode, with the coefficient and the rule of the native recipe.
    ``momentum``: the number of the equation of ``w`` (the velocity, or its wall-normal component);
    ``mode``: the other components of a normal-mode problem. The equation is unchanged in the safe range."""
    eq = problem.equations
    coord = next(b.coord for b in bases if not isinstance(b, FourierBasis))
    rule = DivergenceTau(eq[row].lhs, (eq[momentum].lhs, eq[momentum].rhs), 0, corr, w, coord,
                         {b.coord.name: b for b in bases}, ncc or {}, mode)
    rule.plain = eq[row].lhs                             # it holds corr already
    rule.warn()
    if rule.amount():
        eq[row] = type(eq[row])(rule.lhs(rule.amount()), eq[row].rhs)
    attach(problem, {row: rule})
    return problem


def _with(problem: Any, lhs: dict[int, Any]) -> Any:
    from ..ir.problem import Equation
    out = copy.copy(problem)
    out.equations = [Equation(lhs[i], eq.rhs) if i in lhs else eq for i, eq in enumerate(problem.equations)]
    return out


def frozen(problem: Any, amounts: dict[int, Any] | None = None) -> Any:
    """A copy without rules: ``discretize`` keeps its coefficients at any value of the parameters.
    ``amounts``: the factor of each rule's term (a number or an expression); None: as compiled."""
    rules = getattr(problem, "divergence_taus", {})
    if not rules:
        return problem
    out = _with(problem, {i: rules[i].lhs(a) for i, a in (amounts or {}).items()})
    out.divergence_taus, out.plain_divergence_tau = {}, {}
    return out


def at_values(problem: Any, params: Mapping[str, Any] | None = None, ncc: Mapping | None = None) -> Any:
    """``problem`` with the coefficients of these values of the parameters and data of the given fields (every
    plan calls it with its own); itself when they are its own."""
    rules = getattr(problem, "divergence_taus", {})
    if not rules:
        source = getattr(problem, "doubled_from", None)         # the system (X, conj X) of such a problem
        if not getattr(source, "divergence_taus", {}):
            return problem
        from .conjugate import conjugate_doubling
        new = at_values(source, params, ncc)
        return problem if new is source else conjugate_doubling(new)
    new = {i: r.at(params, ncc) for i, r in rules.items()}
    for i, r in new.items():
        if r.fault(late=True) != rules[i].fault():
            r.warn(late=True)
    lhs = {i: r.lhs(r.amount()) for i, r in new.items()}
    if all(problem.equations[i].lhs == e for i, e in lhs.items()) and not any(r.ratio()[2] for r in new.values()):
        return problem
    out = _with(problem, lhs)
    attach(out, new)
    return out


def warn_if_outside(rules: Mapping[int, DivergenceTau], params: Mapping[str, Any], where: str) -> bool:
    """Warn (and return True) when these values need a larger coefficient than the one compiled in."""
    for r in rules.values():
        alpha, k2, why = r.ratio(params)
        if why and why != r.ratio()[2]:
            r.at(params).warn(late=True)
            return True
        held = r.amount()               # at the values it was built with
        if alpha * k2 > 1 + (held if r.uniform else held * k2):
            warnings.warn(
                f"{where}: at {', '.join(f'{k} = {v:g}' for k, v in params.items())} the divergence tau needs "
                f"the coefficient {1 + alpha * k2:.3g}, and this system keeps the one of the values it was "
                "built with: the discrete problem may have a growing mode that the equations do not have. "
                "Build the system again near these values, or use more points between the walls.",
                CorrectnessWarning, stacklevel=2)
            return True
    return False
