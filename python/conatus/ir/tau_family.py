"""Polynomial family of the tau terms of an equation on an interval.

By default the taus of an equation multiply the last Chebyshev polynomials T_(N-1), T_(N-2), ...
For one kind of equation that choice creates modes that grow although every solution decays:

    dt(lap(q)) = nu lap(lap(q)),   q = 0 and dz(q) = 0 at a wall

(a streamfunction, a wall-normal velocity). With taus in T the discrete problem has one false growing mode
per wavenumber and parity (one in all with a single clamped wall), at a rate of 0.6 to 1 nu N^4 / h^4 (h: half width), and a run
with a small time step ends in overflow. With taus in the Gegenbauer family C^(2) it has none.

For D^4 u = s D^2 u with clamped walls this is a theorem: the eigenvalues are real, negative and
distinct if and only if the index g of the family satisfies 1/2 < g <= 7/2; g = 0 (Chebyshev T) has
two positive ones (M. Charalambides and F. Waleffe, "Gegenbauer tau methods with and without
spurious eigenvalues", SIAM J. Numer. Anal. 47, 48-68, 2008, doi 10.1137/070704228). C^(2) is
inside that range. With a wavenumber, advection, a varying viscosity, one stress-free wall, a sixth-order
operator or an interval in pieces, C^(2) is supported by measurement, not by the theorem.

A beam or a plate, dt(q) - v = 0 and dt(v) + lap(lap(q)) = 0, is another case: q_tt evolves. C^(2) gives it false growing
modes with a free end or in pieces, taus in T as soon as it is damped by a term in lap(dt(q)); taus in C^(1) have
none in one piece, and few with a thin piece. Measured, not proved (:data:`BEAM_LEVEL`).

Between two circles (annulus, Taylor-Couette) the rows of an equation of order k, multiplied by a power of r, are written in
C^(k), and taus in that family replace its last rows: that is the rule there, C^(4) at order 4, as C^(2) is the usual family at order 2.
The rule is empirical and stops at order 4 (and 6 for dt(lap(lap(q)))): the other equations of order 6 and 8 tried have growing
modes with every level tried, and keep C^(2) with a warning (:func:`unclean_annuli`).
It holds too for dt(q) + lap(lap(q)) = 0, for which taus in T are right on an interval. Measured, not proved, for these two
equations at order 4: no false growing mode at 20 ratios of the radii from 0.1 to 0.95, 16 to 128 radial modes, clamped, stress-free,
lap(q) = 0 and mixed walls. Every other level tried has some: C^(2) at ratios up to 0.55 (dt(lap(q)): 96 modes) and, for dt(q) with one
clamped wall, from 0.7; C^(3) up to 0.7; C^(5) at all. C^(4) needs at most 4 radial modes more than C^(2) or C^(3) for the
slowest rate to 1e-6 from a ratio of 0.3 on. Below 0.1 see :data:`ANNULUS_CLEAN`."""
from __future__ import annotations

from collections.abc import Iterable
from math import ceil, sqrt
from typing import Any

from .bases import AnnulusBasis, CompoundChebyshev, Jacobi, Ultraspherical
from .coords import Coordinate
from .expr import Expr, Field, Interpolate, Lift, Parameter, TimeDerivative
from .principal import Evolution, evolution

__all__ = ["BEAM_LEVEL", "FALSE_GROWTH_LEVEL", "HIGH_ORDER_LEVEL", "coarse_annuli", "concerned_lifts", "evolves", "evolves_itself", "growing_annuli", "growing_beams", "has_false_growth_in_T", "is_beam",
           "tau_level", "unclean_annuli"]

FALSE_GROWTH_LEVEL = 2
"""Level of the family C^(level) used where taus in T create false growing modes."""

HIGH_ORDER_LEVEL = 3
"""The same for an equation of order eight or more, where C^(2) still creates some."""

BEAM_LEVEL = 1
"""The same for a beam of order four on an interval (:func:`is_beam`). Measured on q_tt + a q_t - c lap(q_t) + lap(lap(q)) = 0
in four writings, a up to 50, c from 1e-6 to 5 and one c of the wrong sign, clamped, hinged and free walls, 16 to 64 modes per piece, cells with growing
modes that stay under a perturbation of the matrices by rounding: one interval, C^(1) 0 of 255, T 120, C^(2) 65; cuts at 0.2 or at -0.3
and 0.4, 3 of 440, T 227, C^(2) more than half; a piece of a twentieth of the interval, 25 of 255, T 147.
Without damping both are clean, except for a thin piece, where C^(1) has fewer too."""

BEAM_DAMPED_MODES, BEAM_THIN_DAMPED_MODES, BEAM_THIN_MODES, BEAM_THIN = 64, 32, 48, 0.1
BEAM_ANNULUS = ((0.9, 64), (0.7, 32), (0.5, 24), (0.3, 16), (0.0, 12))
"""Sizes from which :func:`growing_beams` speaks: pieces, and (smallest ratio of the radii, modes) between two circles."""

ANNULUS_CLEAN = 0.1
"""Between two circles, below this ratio C^(4) keeps growing modes too when a second derivative is prescribed on the inner circle (stress-free at
0.02, lap(q) = 0 at 0.02 and 0.05); clamped there, none."""

ANNULUS_RESOLVED = 7.0
"""Below this value of N sqrt(ratio of the radii) the slowest rates with C^(4) were off by 1e-5 to 5e-2 with clamped circles,
by 100 % and with growing modes where lap(q) = 0 on an inner circle of 0.02 or 0.05 (0.5.2, with C^(2) and its growing modes:
up to 300 times less)."""


def evolves(term: Expr, eigenvalue: Parameter | None) -> bool:
    """``term`` holds a time derivative or the ``eigenvalue``."""
    return any(isinstance(n, TimeDerivative) for n in term.walk()) or (
        eigenvalue is not None and eigenvalue in term.free_parameters())


def has_false_growth_in_T(lhs: Expr, coord: Coordinate, unknowns: Iterable[Field],
                          eigenvalue: Parameter | None = None, others: Iterable[Expr] | None = None) -> bool:
    """True when taus in the last T_n can give the equation ``lhs = ...`` false growing modes.

    The equation is of order four or more along ``coord``, for an unknown q, and once the other unknowns are eliminated
    with the ``others`` (left-hand sides of the other equations of the problem) two derivatives of q or more evolve:
    ``dt(lap(q)) - lap(lap(q))``, or the same with ``w = lap(q)`` or ``g = lap(lap(q))`` in equations of their own. The
    operator is read (:mod:`conatus.ir.principal`), so that a factor, a bracket or a term of lower order does not count.

    ``dt(q) + lap(lap(q))``, a beam (``dt(q) - v = 0``, ``dt(v) + lap(lap(q)) = 0``: v is the rate of q; C^(2)
    gives it growing modes with a free end or in pieces, and it takes C^(1), :func:`is_beam`), an equation without inertia
    (``lap(lap(q)) + dx(T) = 0``, T evolving), second-order equations and steady problems are not concerned. The boundary
    conditions are not read: with stress-free walls taus in T have no false growing mode, but at a very small step the
    solve amplifies rounding errors, and C^(2) removes that too.

    When ``others`` is None, or does not determine the other unknowns, the equation is read alone: it is taken as
    concerned if another unknown than q evolves in it, or if nothing does and it holds another unknown."""
    others = None if others is None else tuple(others)
    e = evolution(lhs, coord, unknowns, eigenvalue, others)
    if e.order < 4:
        return False
    if e.complete:
        return e.derivatives
    own = [(f, j) for f, j, k in e.row if k]
    if own:
        return any(j >= 2 or f not in e.highest for f, j in own)
    return any(f not in e.highest for f, _, _ in e.row) and (others is None or any(evolves(x, eigenvalue) for x in others))


def evolves_itself(lhs: Expr, coord: Coordinate, unknowns: Iterable[Field],
                   eigenvalue: Parameter | None = None, others: Iterable[Expr] | None = None) -> bool:
    """True for an equation of order four or more along ``coord`` whose unknown of highest order is what evolves, not its
    derivatives nor its rate: ``dt(q) + lap(lap(q)) = 0``, in one equation or in several.

    Between two circles with a small ratio of the radii the usual C^(2) gives such an equation false growing modes
    too (measured); on an interval taus in T are right for it."""
    e = evolution(lhs, coord, unknowns, eigenvalue, others)
    own = [(f, j) for f, j, k in e.row if k]
    return e.order >= 4 and (e.itself if e.complete else bool(own) and all(j < 2 and f in e.highest for f, j in own))


def is_beam(lhs: Expr, coord: Coordinate, unknowns: Iterable[Field],
            eigenvalue: Parameter | None = None, others: Iterable[Expr] | None = None) -> bool:
    """True for a beam of order four, ``dt(q) - v = 0`` and ``dt(v) + lap(lap(q)) = 0`` where v is the rate of q, with or
    without terms of lower order: ``a*v``, ``U*dx(q)``, ``c*lap(q)`` in the first equation."""
    e = evolution(lhs, coord, unknowns, eigenvalue, others)
    return e.order == 4 and e.rate


def _rows_are_enough(e: Evolution) -> bool:
    """True for the equations between two circles for which taus in C^(order) had no growing mode at any ratio of the radii from 0.1 to
    0.95: order 4, and order 6 when four derivatives evolve. An empirical list, from dt(q) + lap(lap(q)), dt(lap(q)) - lap(lap(q)) and
    dt(lap(lap(q))) - lap(lap(lap(q))). For the others tried, C^(order) has some:
    dt(q) - lap^3(q), dt(lap(q)) + lap^3(q), dt(q) + lap^4(q), dt(lap(q)) - lap^4(q), dt(lap^2(q)) + lap^4(q), dt(lap^3(q)) - lap^4(q).
    Those keep C^(2), :func:`unclean_annuli`."""
    evolving = max([j for j, _ in e.terms] if e.complete else [j for f, j, k in e.row if k and f in e.highest], default=0)
    return e.order == 4 or e.order == 6 and evolving == 4


def tau_level(lhs: Expr, basis: Any, unknowns: Iterable[Field],
              eigenvalue: Parameter | None = None, others: Iterable[Expr] | None = None) -> int:
    """Level ``lam`` of ``lift(tau, basis, -k, lam=...)`` for the taus that Conatus places itself
    in the equation ``lhs = ...``. On an interval, :data:`FALSE_GROWTH_LEVEL` or :data:`HIGH_ORDER_LEVEL` for an equation of
    :func:`has_false_growth_in_T`, :data:`BEAM_LEVEL` for one of :func:`is_beam`. Between two circles, the order of the equation
    when it is 4 (or 6, :func:`_rows_are_enough`), for one of :func:`has_false_growth_in_T` or :func:`evolves_itself`. 0 for the others: they keep the usual family of the caller.
    Disk, spherical and Laguerre bases have their own rule and are not decided here; the lifts of an ``Ultraspherical`` basis are
    already in its own C^(lam)."""
    known = None if others is None else list(others)
    if isinstance(basis, AnnulusBasis):
        arguments = (lhs, basis.coord, unknowns, eigenvalue, known)
        concerned = has_false_growth_in_T(*arguments) or evolves_itself(*arguments)
        e = evolution(*arguments)
        return e.order if concerned and _rows_are_enough(e) else 0
    if isinstance(basis, (Jacobi, CompoundChebyshev)) and not isinstance(basis, Ultraspherical):
        high = evolution(lhs, basis.coord, unknowns, eigenvalue, known).order >= 8
        level = HIGH_ORDER_LEVEL if high else FALSE_GROWTH_LEVEL
    else:
        return 0
    if has_false_growth_in_T(lhs, basis.coord, unknowns, eigenvalue, known):
        return level
    return BEAM_LEVEL if is_beam(lhs, basis.coord, unknowns, eigenvalue, known) else 0


def concerned_lifts(problem: Any) -> list[tuple[Lift, int, int]]:
    """The lifts of ``problem`` in the equations that do not keep the usual family, on the bases
    that :func:`tau_level` decides, each with the level to use and the order of its equation; their ``lam`` tells the level in use."""
    eigenvalue = getattr(problem, "eigenvalue", None)
    out = []
    for eq in problem.equations:
        for n in eq.lhs.walk():
            if isinstance(n, Lift):
                others = [x.lhs for x in problem.equations if x is not eq]
                level = tau_level(eq.lhs, n.basis, problem.variables, eigenvalue, others)
                if level:
                    e = evolution(eq.lhs, n.basis.coord, problem.variables, eigenvalue, others)
                    out.append((n, level, e.order))
    return out


def coarse_annuli(problem: Any) -> list[tuple[AnnulusBasis, int]]:
    """Annulus bases of the concerned equations with too few modes (:data:`ANNULUS_RESOLVED`),
    each with the number of modes to reach."""
    bases = {lift.basis for lift, level, _ in concerned_lifts(problem) if isinstance(lift.basis, AnnulusBasis) and level >= 4}
    out = []
    for basis in bases:
        need = ceil(ANNULUS_RESOLVED / sqrt(basis.bounds[0] / basis.bounds[1]))
        if basis.size < need:
            out.append((basis, need))
    return out


def growing_annuli(problem: Any) -> list[AnnulusBasis]:
    """Annulus bases of the concerned equations where growing modes were measured with every level tried (:data:`ANNULUS_CLEAN`), unless
    the inner circle is known to be clamped."""
    bases = {t.basis for t, level, _ in concerned_lifts(problem) if isinstance(t.basis, AnnulusBasis) and level >= 4}
    return [b for b in bases if b.bounds[0] < ANNULUS_CLEAN * b.bounds[1] and not _clamped_inside(problem, b)]


def _clamped_inside(problem: Any, b: AnnulusBasis) -> bool:
    """True when the conditions on the inner circle hold no derivative above the first, and prescribe each unknown of highest order and
    its first derivative by conditions on that unknown alone. ``w - 2/a*dr(q) = 0`` with ``w = lap(q)`` is a second derivative that
    the condition does not show."""
    variables, eigenvalue = frozenset(problem.variables), getattr(problem, "eigenvalue", None)
    orders: dict = {}
    for eq in problem.equations:
        inside = [n for n in eq.lhs.walk() if isinstance(n, Interpolate) and n.coord == b.coord and n.position == b.bounds[0]]
        if inside:
            high = max(n.args[0].order_in(b.coord) for n in inside)
            if high >= 2:
                return False
            orders.setdefault(frozenset(eq.lhs.free_fields() & variables), set()).add(high)
    highest = {f for eq in problem.equations if any(isinstance(n, Lift) and n.basis == b for n in eq.lhs.walk())
               for e in [evolution(eq.lhs, b.coord, variables, eigenvalue, [x.lhs for x in problem.equations if x is not eq])]
               if e.order >= 4 for f in e.highest}
    return all(orders.get(frozenset({f})) == {0, 1} for f in highest)


def unclean_annuli(problem: Any) -> list[tuple[AnnulusBasis, int]]:
    """Annulus bases, each with the order of the equation, where no family is known to be free of growing modes
    (:func:`_rows_are_enough`)."""
    eigenvalue = getattr(problem, "eigenvalue", None)
    out = {}
    for eq in problem.equations:
        for basis in {n.basis for n in eq.lhs.walk() if isinstance(n, Lift) and isinstance(n.basis, AnnulusBasis)}:
            arguments = (eq.lhs, basis.coord, problem.variables, eigenvalue, [x.lhs for x in problem.equations if x is not eq])
            e = evolution(*arguments)
            if e.order >= 4 and e.inverse:                      # an equation of higher order written as two
                out[basis] = e.order + e.inverse
            elif not _rows_are_enough(e) and (has_false_growth_in_T(*arguments) or evolves_itself(*arguments)):
                out[basis] = e.order
    return list(out.items())


def growing_beams(problem: Any) -> list[str]:
    """Beams and plates, ``dt(q) - v = 0`` and ``dt(v) + ... + lap(lap(q)) = 0``, at sizes where growing modes that
    the equation does not have were measured, whatever the family of the taus (0 to 3): on an interval in pieces, with a term in the rate of q (damping) from
    :data:`BEAM_DAMPED_MODES` modes in a piece, and with a piece thinner than :data:`BEAM_THIN` of the interval from
    :data:`BEAM_THIN_DAMPED_MODES`, undamped then from :data:`BEAM_THIN_MODES`; between two circles from the size of
    :data:`BEAM_ANNULUS`. The unknowns q."""
    eigenvalue = getattr(problem, "eigenvalue", None)
    out = []
    for eq in problem.equations:
        for basis in (eq.lhs.domain.bases if eq.lhs.domain is not None else ()):
            if not isinstance(basis, (CompoundChebyshev, AnnulusBasis)):
                continue
            e = evolution(eq.lhs, basis.coord, problem.variables, eigenvalue, [x.lhs for x in problem.equations if x is not eq])
            if e.order >= 4 and e.rate and _beam_grows(basis, any(k == 1 for _, k in e.terms)):
                out += sorted(q.name for q in e.highest)
    return out


def _beam_grows(basis: AnnulusBasis | CompoundChebyshev, damped: bool) -> bool:
    if isinstance(basis, AnnulusBasis):
        ratio = basis.bounds[0] / basis.bounds[1]
        return basis.size >= next(size for smallest, size in BEAM_ANNULUS if ratio >= smallest)
    x, largest = basis.breakpoints, max(basis.sizes)
    thin = min(b - a for a, b in zip(x, x[1:], strict=False)) < BEAM_THIN * (x[-1] - x[0])
    few = BEAM_THIN_DAMPED_MODES if damped else BEAM_THIN_MODES
    return damped and largest >= BEAM_DAMPED_MODES or thin and largest >= few
