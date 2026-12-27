"""How an unknown evolves in a system of equations, read from the operator and not from the way it is written.

For one equation of a linear system and its unknown q of highest order along a coordinate, all other unknowns are
eliminated with the other equations. What is left is one scalar operator on q,

    S(s, D) q = 0,      s: time derivative (or eigenvalue),   D: derivative along the coordinate,

and :func:`evolution` returns the powers s^k D^j of S with k >= 1 and j >= 0. ``dt(q) + lap(lap(q))`` has s;
``dt(lap(q)) - lap(lap(q))`` has s D^2; a beam ``dt(q) - v = 0``, ``dt(v) + lap(lap(q)) = 0`` has s^2. A factor, a sign,
a bracket, the order of the terms or of the equations, an equation split in several ones or a term of lower order
such as ``a*q`` or ``U*dx(q)`` do not change them.

The elimination is done with exact arithmetic: the numbers of the equations are taken modulo a prime, and every
parameter, coefficient field and wavenumber is replaced by a fixed pseudo-random number (a cancellation that holds
whatever their values is seen, no other is). Coefficients are frozen: the derivative of a coefficient belongs to a
term of lower order. S is a series in 1/D for D larger than any power of s."""
from __future__ import annotations

import hashlib
import itertools
from collections.abc import Iterable
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .coords import Coordinate
from .expr import (Add, Component, Conj, Constant, Cross, Curl, Differentiate, Divergence, Dot, Expr, Field, Gradient,
                   Integrate, Interpolate, Laplacian, Lift, Mul, Outer, Parameter, Power, TimeDerivative, UnitVector)

__all__ = ["Evolution", "evolution"]

PRIME = 33554393                      # below 2^25: a product of two series of LENGTH terms fits in 64 bits
UNIT = next(r for r in (pow(a, (PRIME - 1) // 4, PRIME) for a in range(2, 99)) if r * r % PRIME == PRIME - 1)
"""Stands for the imaginary unit."""

STEP = 16                             # D = X^STEP, s = X: one series in 1/X holds the powers of both
LENGTH = 24 * STEP


class Evolution(NamedTuple):
    """``order``: highest derivative along the coordinate in the equation; ``highest``: the unknowns that have it;
    ``terms``: the pairs (j, k) of the terms s^k D^j, k >= 1, j >= 0, that act on one of them; ``complete``: False
    when the other equations do not determine the other unknowns or hold an operator that is not read here (``terms``
    is then empty). ``row``: the terms (unknown, j, k) of the equation alone. ``inverse``: n > 0 when what evolves is
    the unknown integrated n times (:func:`_inverse`), 0 otherwise."""

    order: int
    highest: frozenset[Field]
    terms: frozenset[tuple[int, int]]
    complete: bool
    row: frozenset[tuple[Field, int, int]]
    inverse: int = 0

    @property
    def derivatives(self) -> bool:
        """Two derivatives of q or more evolve, and not as the damping of a beam (:attr:`rate`)."""
        return any(j >= 2 for j, _ in self.terms) and not self.rate

    @property
    def rate(self) -> bool:
        """The rate of q evolves (a beam), not its derivatives: s^2 without s^2 D^2. In an equation of order four a term
        s D^2 is a damping of the beam, ``dt(q) - c*lap(q) - v = 0``."""
        return any(k >= 2 for _, k in self.terms) and not any(
            j >= 2 and (k >= 2 or self.order != 4) for j, k in self.terms)

    @property
    def itself(self) -> bool:
        """q evolves, not its rate nor its derivatives."""
        return bool(self.terms) and not self.derivatives and not self.rate


class _Unread(Exception):
    """A node whose operator is not known here."""


def _random(*key: object) -> int:
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "big") % (PRIME - 1) + 1


def _number(value: complex) -> int:
    def one(x: float) -> int:
        f = Fraction(x)
        return f.numerator * pow(f.denominator, -1, PRIME) % PRIME
    c = complex(value)
    return (one(c.real) + UNIT * one(c.imag)) % PRIME


# A polynomial in D and s: {(j, k): coefficient}. An expression: {component: {unknown component, or None: polynomial}}.

def _plus(*polys: dict) -> dict:
    out: dict = {}
    for p in polys:
        for e, c in p.items():
            out[e] = (out.get(e, 0) + c) % PRIME
    return {e: c for e, c in out.items() if c}


def _times(p: dict, q: dict) -> dict:
    out: dict = {}
    for (a, b), c in p.items():
        for (d, e), f in q.items():
            out[a + d, b + e] = (out.get((a + d, b + e), 0) + c * f) % PRIME
    return {e: c for e, c in out.items() if c}


def _sum(*rows: dict) -> dict:
    keys = dict.fromkeys(k for r in rows for k in r)
    out = {k: _plus(*(r[k] for r in rows if k in r)) for k in keys}
    return {k: p for k, p in out.items() if p}


def _scale(p: dict, row: dict) -> dict:
    return {k: v for k, v in ((k, _times(p, q)) for k, q in row.items()) if v}


def _product(a: dict, b: dict) -> dict:
    if set(b) <= {None}:
        a, b = b, a
    if not set(a) <= {None}:
        raise _Unread("a product of unknowns")
    return _scale(a.get(None, {}), b)


class _Reader:
    def __init__(self, coord: Coordinate, V: frozenset[Field], eigenvalue: Parameter | None) -> None:
        self.coord, self.V, self.eigenvalue = coord, V, eigenvalue

    def d(self, c: Coordinate) -> dict:
        return {(1, 0): 1} if c == self.coord else {(0, 0): _random("wavenumber", c.name)}

    def lap(self, system: object) -> dict:
        return _plus(*(_times(self.d(c), self.d(c)) for c in system.coords))

    def __call__(self, e: Expr) -> dict:
        shape = [range(cs.dim) for cs in e.tensorsig]
        indices = list(itertools.product(*shape))
        if isinstance(e, Field) and e in self.V:
            return {i: {(e, i): {(0, 0): 1}} for i in indices}
        if isinstance(e, (Lift, Integrate, Interpolate)):
            return {i: {} for i in indices}                  # a tau, an average, a trace: no derivative acts there
        unknown = bool(e.free_fields() & self.V)
        if isinstance(e, Constant):
            c = _number(e.value)
            return {i: {None: {(0, 0): c}} if c else {} for i in indices}
        if e is self.eigenvalue or isinstance(e, Parameter) and e == self.eigenvalue:
            return {(): {None: {(0, 1): 1}}}
        if isinstance(e, UnitVector):
            return {i: {None: {(0, 0): 1}} if i == (e.index,) else {} for i in indices}
        if isinstance(e, Add):
            parts = [self(a) for a in e.args]
            return {i: _sum(*(p[i] for p in parts)) for i in indices}
        if isinstance(e, (Mul, Outer)):
            out = {(): {None: {(0, 0): 1}}}
            for a in e.args:
                part = self(a)
                out = {i + j: _product(x, y) for i, x in out.items() for j, y in part.items()}
            return out
        if isinstance(e, Component):
            a = self(e.args[0])
            return {i: a[(e.index, *i)] for i in indices}
        if isinstance(e, Dot):
            a, b = (self(x) for x in e.args)
            n = len(e.args[0].tensorsig) - 1
            return {i: _sum(*(_product(a[(*i[:n], m)], b[(m, *i[n:])]) for m in range(e.args[0].tensorsig[-1].dim)))
                    for i in indices}
        if isinstance(e, Cross):
            a, b = (self(x) for x in e.args)
            minus = {(0, 0): PRIME - 1}
            return {(i,): _sum(_product(a[((i + 1) % 3,)], b[((i + 2) % 3,)]),
                               _scale(minus, _product(a[((i + 2) % 3,)], b[((i + 1) % 3,)]))) for i in range(3)}
        if isinstance(e, Power) and float(e.exponent).is_integer():
            base = self(e.args[0]).get((), {})
            if set(base) <= {None}:
                p, n = base.get(None, {}), int(e.exponent)
                if n < 0 and set(p) == {(0, 0)}:
                    p, n = {(0, 0): pow(p[0, 0], -1, PRIME)}, -n
                if 0 <= n <= 8:
                    out = {(0, 0): 1}
                    for _ in range(n):
                        out = _times(out, p)
                    return {(): {None: out} if out else {}}
        if unknown:
            return self.operator(e, indices)
        if self.eigenvalue is not None and self.eigenvalue in e.free_parameters():
            raise _Unread("a function of the eigenvalue")
        return {i: {None: {(0, 0): _random(str(e), i)}} for i in indices}

    def operator(self, e: Expr, indices: list) -> dict:
        a = self(e.args[0])
        if isinstance(e, TimeDerivative):
            return {i: _scale({(0, 1): 1}, a[i]) for i in indices}
        if isinstance(e, Conj):
            return a
        if isinstance(e, Differentiate):
            return {i: _scale(self.d(e.coord), a[i]) for i in indices}
        if isinstance(e, Laplacian):
            return {i: _scale(self.lap(e.coordsys), a[i]) for i in indices}
        if isinstance(e, Gradient):
            return {i: _scale(self.d(e.coordsys.coords[i[0]]), a[i[1:]]) for i in indices}
        if isinstance(e, Divergence):
            return {i: _sum(*(_scale(self.d(c), a[(m, *i)]) for m, c in enumerate(e.coordsys.coords))) for i in indices}
        if isinstance(e, Curl):
            d = [self.d(c) for c in e.coordsys.coords]
            minus = [_times({(0, 0): PRIME - 1}, p) for p in d]
            if len(d) == 3:
                return {(i,): _sum(_scale(d[(i + 1) % 3], a[((i + 2) % 3,)]), _scale(minus[(i + 2) % 3], a[((i + 1) % 3,)]))
                        for i in range(3)}
            if e.args[0].rank == 0:
                return {(0,): _scale(d[1], a[()]), (1,): _scale(minus[0], a[()])}
            return {(): _sum(_scale(d[0], a[(1,)]), _scale(minus[1], a[(0,)]))}
        raise _Unread(type(e).__name__)


class _Series:
    """sum of c[n] X^(top - n), known to the length of c; None stands for zero."""

    __slots__ = ("top", "c")

    def __init__(self, top: int, c: np.ndarray) -> None:
        self.top, self.c = top, c

    @staticmethod
    def of(p: dict) -> _Series | None:
        if not p:
            return None
        at = {STEP * j + k: v for (j, k), v in p.items()}
        top = max(at)
        c = np.zeros(LENGTH, dtype=np.int64)
        for e, v in at.items():
            c[top - e] = v
        return _Series(top, c)

    def times(self, o: _Series) -> _Series:
        n = min(len(self.c), len(o.c))
        return _Series(self.top + o.top, np.convolve(self.c[:n], o.c[:n])[:n] % PRIME)

    def over(self, o: _Series) -> _Series:
        n = min(len(self.c), len(o.c))
        first, out, back = pow(int(o.c[0]), -1, PRIME), np.zeros(n, dtype=np.int64), o.c[1:n][::-1]
        for i in range(n):
            known = int(out[:i] @ back[n - 1 - i:] % PRIME) if i else 0
            out[i] = (int(self.c[i]) - known) * first % PRIME
        return _Series(self.top - o.top, out)


def _minus(a: _Series | None, b: _Series | None) -> _Series | None:
    if b is None:
        return a
    if a is None:
        return _Series(b.top, -b.c % PRIME)
    top, low = max(a.top, b.top), max(a.top - len(a.c), b.top - len(b.c))
    out = np.zeros(max(top - low, 0), dtype=np.int64)
    for x, sign in ((a, 1), (b, -1)):
        n = min(len(x.c), x.top - low)
        if n > 0:
            out[top - x.top:top - x.top + n] += sign * x.c[:n]
    out %= PRIME
    nonzero = np.flatnonzero(out)
    return _Series(top - int(nonzero[0]), out[nonzero[0]:]) if len(nonzero) else None


def _eliminate(target: dict, others: list[dict], q: object) -> dict | None:
    """The operator on ``q`` left in the row ``target``, {(j, k): 1}, j < 0 for the powers of 1/D; None when the other rows do not determine the
    other unknowns."""
    rows = [{k: _Series.of(p) for k, p in r.items()} for r in others]
    goal = {k: _Series.of(p) for k, p in target.items()}
    for u in dict.fromkeys(k for r in (goal, *rows) for k in r if k != q):
        pivots = [r for r in rows if r.get(u) is not None]
        if not pivots:
            continue
        pivot = max(pivots, key=lambda r: r[u].top)
        rows = [r for r in rows if r is not pivot]
        for r in (*rows, goal):
            if r.get(u) is not None:
                f = r[u].over(pivot[u])
                for k, x in pivot.items():
                    if x is not None:
                        r[k] = None if k == u else _minus(r.get(k), x.times(f))
    if any(x is not None for k, x in goal.items() if k != q):
        return None
    s = goal.get(q)
    if s is None:
        return {}
    if s.top - len(s.c) >= -STEP // 2:
        return None                                           # not enough terms left
    out = {}
    for n in np.flatnonzero(s.c):
        j = (s.top - int(n) + STEP // 2) // STEP
        out[j, s.top - int(n) - STEP * j] = 1
    return out


def _inverse(left: dict, order: int) -> int:
    """n > 0 when the operator ``left`` reads D^order + s D^-n: ``dt(q) - lap(lap(g)) = 0``, ``g - lap(q) = 0`` gives
    D^4 - s D^-2 on g, an equation of order 6 for q. 0 when s comes from the expansion of another equation in time, as
    in slow convection, ``lap(lap(psi)) + dx(T) = 0``, ``dt(T) - lap(T) = dx(psi)``: 1/(s - D^2) has every power
    of s, and with s as large as D^(order + n) those would outweigh D^order."""
    first = [j for j, k in left if k == 1]
    if not first or any(j >= 0 and k >= 1 for j, k in left):
        return 0
    n = -max(first)
    return n if all(j + k * (order + n) <= order for j, k in left if k >= 1) else 0


def evolution(lhs: Expr, coord: Coordinate, unknowns: Iterable[Field], eigenvalue: Parameter | None = None,
              others: Iterable[Expr] | None = None) -> Evolution:
    """How the unknown of highest order of the equation ``lhs = ...`` evolves. ``others``: left-hand sides of the
    other equations (None: not known)."""
    V = frozenset(f for f in unknowns if f.domain is not None and f.domain.has(coord))
    return _evolution(lhs, coord, V, eigenvalue, tuple(others or ()))


def _written(lhs: Expr, coord: Coordinate, V: frozenset[Field], eigenvalue: Parameter | None) -> list[dict]:
    """The row of an equation with an operator not read here, term by term as it is written."""
    out: dict = {}
    for t in lhs.args if isinstance(lhs, Add) else (lhs,):
        moves = any(isinstance(n, TimeDerivative) for n in t.walk()) or (
            eigenvalue is not None and eigenvalue in t.free_parameters())
        for f in t.free_fields() & V:
            out.setdefault((f, ()), {})[t.order_in(coord, (f,)), int(moves)] = 1
    return [out]


@lru_cache(maxsize=128)
def _evolution(lhs: Expr, coord: Coordinate, V: frozenset[Field], eigenvalue: Parameter | None,
               others: tuple[Expr, ...]) -> Evolution:
    read = _Reader(coord, V, eigenvalue)
    complete = True
    try:
        mine = [r for r in read(lhs).values() if set(r) - {None}]
    except _Unread:
        mine, complete = _written(lhs, coord, V, eigenvalue), False
    rest: list[dict] = []
    try:
        for x in others:
            if x.free_fields() & V and x.domain is not None and x.domain.has(coord):
                rest += read(x).values()
    except _Unread:
        complete = False
    for r in (*mine, *rest):
        r.pop(None, None)
    row = frozenset((u[0], j, k) for r in mine for u, p in r.items() for j, k in p)
    order = max((j for _, j, _ in row), default=0)
    terms: set = set()
    inverse = 0
    for n, r in enumerate(mine if complete else ()):
        for q in [u for u, p in r.items() if max(j for j, _ in p) == order]:
            left = _eliminate(r, [x for i, x in enumerate(mine) if i != n] + rest, q)
            if left is None:
                complete = False
            else:
                terms |= {(j, k) for j, k in left if k >= 1 and j >= 0}
                inverse = max(inverse, _inverse(left, order))
    return Evolution(order, frozenset(f for f, j, _ in row if j == order), frozenset(terms) if complete else frozenset(),
                     complete, row, inverse if complete and not terms else 0)
