"""Projection of an equation whose highest derivative has a coefficient that varies between the walls.

An equation of order q is written in the ultraspherical space C^(q) and its conditions are lifted
with tau terms, by default the last Chebyshev polynomials T_(N-1), T_(N-2). Its residual should then
be a combination of T_n, n >= N-q: the equation holds on all the lower ones. With constant
coefficients the N rows kept say exactly that. A product with a varying coefficient has more than
N rows; cutting them leaves a residual that is no longer of that form, and the operator of a
diffusion with a smooth positive coefficient then has growing modes, faster with more points.

Here the product is written with all its rows, on N + ``extra`` modes. The rows N, N+1, ... are met
by the next functions T_N, T_(N+1), ... of the same family: they are eliminated by a triangular
solve, which only changes the last 2 (q - level) of the N rows, ``level`` being the space of the
taus. The size of the system and its bandwidth stay the same, and an equation without such a
coefficient is not concerned: its matrices are bitwise what they were.

A condition (the value at a wall of ``mu*dz(q)``, an integral of ``mu*q``) reads its product with all
the rows too, whatever the equation: with the product cut at N the condition imposed is another one,
of the size of the last modes times N^2, and the flux form ``mu*dz(q) = 0`` had growing modes.

Two coefficients on one term, ``dz(rho)/rho*u``, are two products. With the first one cut at N, the
modes it loses would come back multiplied by the second one, 1/rho: false entries 1e3 times the right
ones, and growing modes, when rho varies by 1e8. Such an equation is written with all its rows too
(``term_factors``), and each product is cut once, when it is complete (``WholeProducts``). Not later: a Newton
Jacobian must lose the modes that its residual loses, and the terms are to be those of one coefficient.
"""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_banded

from ..ir import expr as E
from . import ultraspherical as us
from .layout import lam_of

__all__ = ["WholeProducts", "curved_rows", "embedding", "extended_size", "projection", "projected_equations", "size_projection", "term_factors",
           "trace_factors", "unbounded_equations", "varies_along", "varying_factor", "wider"]


class WholeProducts:
    """For the compilers (``vars``: the unknowns; ``_varies_on``: the domain has the bounded axis; ``_cut``: an
    entry without its rows above N). With ``cut``, the outermost product of several coefficients is formed with
    all its rows and cut there, in its own space: the rows are those of the product given as one coefficient."""

    cut = False
    _inside = 0

    def _product_rule(self, x: E.Expr, rule: Any) -> dict:
        varies = self.cut and any(self._varies_on(a.domain) for a in x.args if not a.depends_on(self.vars))
        self._inside += varies
        try:
            out = rule(x)
        finally:
            self._inside -= varies
        return {c: self._cut(e) for c, e in out.items()} if varies and not self._inside else out


def _pieces(layout: Any) -> tuple[int, ...]:
    """Modes of each piece of the bounded axis (one piece on a plain interval)."""
    return tuple(getattr(layout.zfam.basis, "sizes", (layout.nz,))) if layout.zfam is not None else (layout.nz,)


def extended_size(layout: Any, extra: int) -> int:
    """Rows along the bounded axis with ``extra`` more modes in each piece."""
    return layout.nz + extra * len(_pieces(layout)) if extra else layout.nz


def embedding(layout: Any, extra: int) -> sp.csr_matrix:
    """The unknown's modes as modes of the larger space, piece by piece."""
    return sp.block_diag([sp.eye(n + extra, n) for n in _pieces(layout)], format="csr")


def projection(layout: Any, extra: int, level: int, lam: int) -> sp.csr_matrix:
    """Rows of the larger space in C^(lam) -> the rows of the equation, the others eliminated with
    further functions of the taus' space C^(level), piece by piece."""
    if hasattr(layout.zfam, "projection"):                   # Hermite and Laguerre functions
        return layout.zfam.projection(extra, level, lam)
    return sp.block_diag([size_projection(n, extra, level, lam) for n in _pieces(layout)],
                         format="csr")


@lru_cache(maxsize=64)
def size_projection(n: int, extra: int, level: int, lam: int) -> sp.csr_matrix:
    """``projection`` of one interval with ``n`` modes: [I, -U12 U22^-1], where U = [[U11, U12],
    [0, U22]] is the conversion C^(level) -> C^(lam) (upper triangular, 2 (lam - level) bands)."""
    eye = sp.eye(n, n + extra, format="csr")
    if extra == 0 or lam <= level:
        return eye
    U = us.conversion_chain(n + extra, level, lam).tocsr()
    coupling, kept = U[:n, n:].tocsr(), U[n:, n:].tocsr()
    rows = np.flatnonzero(np.diff(coupling.indptr))
    if rows.size == 0:
        return eye
    band = min(2 * (lam - level), extra - 1)
    lower = np.zeros((band + 1, extra))              # the transpose of U22, in band storage
    for k in range(band + 1):
        lower[k, :extra - k] = kept.diagonal(k)
    G = solve_banded((band, 0), lower, coupling[rows].toarray().T).T
    fill = sp.csr_matrix((-G.ravel(), (np.repeat(rows, extra),
                                       np.tile(np.arange(n, n + extra), rows.size))),
                         shape=eye.shape)
    return (eye + fill).tocsr()


def varies_along(x: E.Expr, depends: Any, constant: Any) -> bool:
    """Whether a known factor varies along the bounded axis. ``depends(domain)``: the domain has that
    axis; ``constant(field)``: its sampled values are all equal along each piece of it. A given
    function that returns one value is a constant: its equation is assembled as with a number."""
    if not depends(x.domain):
        return False
    return any(depends(n.domain) and not (isinstance(n, E.Field) and constant(n))
               for n in x.walk() if not n.args)


def trace_factors(x: E.Expr, unknowns: frozenset, varies: Any) -> int:
    """Number of varying coefficients multiplied together with an unknown in ``x``, the argument of a
    value at a point or of an integral: each adds up to N - 1 to the degree of the product."""
    if not x.free_fields() & unknowns:
        return 0
    inner = max((trace_factors(a, unknowns, varies) for a in x.args), default=0)
    if isinstance(x, (E.Mul, E.Dot)):
        inner += sum(1 for a in x.args if not a.free_fields() & unknowns and varies(a))
    return inner


def _own(x: E.Expr, coords: tuple) -> int:
    return max(x._own_order(c) for c in coords)


def _orders(x: E.Expr, coords: tuple, unknowns: frozenset, varies: Any, joined: bool = False) -> tuple[int, int, int]:
    """(order of ``x`` along ``coords``; highest order of a term with a varying coefficient, -1:
    none; number of varying coefficients multiplied together), for the terms in the unknowns."""
    if not x.free_fields() & unknowns:
        return -1, -1, 0
    if isinstance(x, (E.Interpolate, E.Integrate)) and coords[0] in (
            x.coords if isinstance(x, E.Integrate) else (x.coord,)):
        return 0, -1, 0                                          # a number along the axis
    if not x.args:
        return 0, -1, 0                                          # an unknown itself
    inner = [_orders(a, coords, unknowns, varies, joined) for a in x.args]
    order, top, count = (max(v) for v in zip(*inner, strict=True))
    if isinstance(x, (E.Mul, E.Dot, E.Cross, E.Outer)):
        k = sum(1 for a in x.args if not a.free_fields() & unknowns and varies(a))
        if k:
            count += 1 if joined else k
            if order > 0 and isinstance(x, (E.Mul, E.Dot)):            # a product with the unknown itself is cut before it is differentiated
                top = order
    own = _own(x, coords)
    return order + own, top + own if top >= 0 else top, count


def term_factors(x: E.Expr, coords: tuple, unknowns: frozenset, varies: Any, joined: bool = False) -> int:
    """Largest number of varying coefficients multiplied together on one term of the equation ``x``. ``joined``: the
    known factors of one product count as one, for a compiler that multiplies them on the grid first."""
    return _orders(x, coords, unknowns, varies, joined)[2]


def curved_rows(equations: Iterable, unknowns: frozenset, coord: Any, depends: Any, n: int) -> list[int]:
    """Extra radial rows of each equation of a disk, annulus, cylinder, ball or shell: none, or enough to hold
    the products of two or more coefficients that vary with r (``depends(domain)``: the domain has r). A
    coefficient brings the degree n - 1, and one more for each index of a tensor on a disk (at most 2)."""
    counts = [term_factors(eq.lhs, (coord,), unknowns, lambda a: varies_along(a, depends, lambda f: False))
              for eq in equations]
    return [c * (n + 1) if c > 1 else 0 for c in counts]


def wider(ops: Any, extra: int) -> Any:
    """The radial operators ``ops`` of a curved domain with ``extra`` more modes (kept: they cache matrices)."""
    if not extra:
        return ops
    key = ("wider", extra)
    if key not in ops._cache:
        ops._cache[key] = type(ops)(ops.N + extra, *((ops.R,) if hasattr(ops, "R") else (ops.ri, ops.ro)))
    return ops._cache[key]


def _tau_levels(x: E.Expr, coords: tuple) -> Iterable[int]:
    """Levels of the tau terms of an equation that are not under a derivative along ``coords``."""
    if isinstance(x, E.Lift):
        yield int(getattr(x, "lam", 0) or 0) or lam_of(x.basis)
    elif not _own(x, coords):
        for a in x.args:
            yield from _tau_levels(a, coords)


def projected_equations(equations: Iterable, unknowns: frozenset, coords: tuple, varies: Any,
                        ) -> tuple[list[int | None], int]:
    """For each equation, the level of its taus if it must be projected whole, else None; and the
    number of varying coefficients multiplied together in them (their degrees add up).

    ``coords``: the bounded axis, then the other axes whose derivatives also differentiate along
    it (all of them on a mapped domain). An equation is concerned when the coefficient of its
    highest derivative varies along that axis (``varies``: test of a known factor, varies_along)
    and its taus are in a lower space than its rows. A coefficient inside the derivatives,
    lap(mu*q), is not one of these: the equation is one for mu*q, whose rows are not cut, and its
    projection would add growing modes when mu is small at a wall.
    The test reads the equation and the given functions, never a parameter: the matrices of one
    problem at several parameter values are assembled alike."""
    out: list[int | None] = []
    factors = 0
    for eq in equations:
        order, top, count = _orders(eq.lhs, coords, unknowns, varies)
        levels = list(_tau_levels(eq.lhs, coords))
        if order > 0 and top == order and levels and min(levels) < order:
            out.append(min(levels))
            factors = max(factors, count)
        else:
            out.append(None)
    return out, factors


def varying_factor(x: E.Expr, unknowns: frozenset, varies: Any) -> bool:
    """Whether a varying coefficient multiplies an unknown, or a derivative of one, in ``x``."""
    if not x.free_fields() & unknowns:
        return False
    if isinstance(x, (E.Mul, E.Dot, E.Cross, E.Outer)) and any(
            not a.free_fields() & unknowns and varies(a) for a in x.args):
        return True
    return any(varying_factor(a, unknowns, varies) for a in x.args)


def unbounded_equations(equations: Iterable, unknowns: frozenset, coord: Any, varies: Any, taus: bool = False,
                        ) -> tuple[list[int | None], int, int]:
    """The same as ``projected_equations`` on an axis of Hermite or Laguerre functions, and the highest order. A
    coefficient grows with the coordinate there, so every term with one counts, not the highest derivative only, and
    one is enough for all the equations: the rates of a system are those of the whole. ``taus``: write the taus again
    too, whatever the coefficients. The levels are those of taus that are the last functions of the family;
    galerkin_tau.py replaces them on a half line."""
    eqs = list(equations)
    out: list[int | None] = [None] * len(eqs)
    if not taus and not any(varying_factor(eq.lhs, unknowns, varies) for eq in eqs):
        return out, 0, 0
    factors = top = 0
    for i, lhs in enumerate(eq.lhs for eq in eqs):
        order, _, count = _orders(lhs, (coord,), unknowns, varies)
        levels = list(_tau_levels(lhs, (coord,)))
        if order > 0 and (levels or varying_factor(lhs, unknowns, varies)):
            out[i] = 0 if not levels else min(levels) or (order + 1) // 2
            factors, top = max(factors, count), max(top, order)
    return out, factors, top
