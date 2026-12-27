"""Whether an equation can hold a value imposed on its unknown at a wall where its diffusion vanishes.

Near a wall, with ``s`` the distance to it, the terms of highest order of an evolution equation are
``m0(s) q'' + m1(s) q'``. With ``m0 > 0`` up to the wall, a value of ``q`` can be imposed there. With
``m0(0) = 0`` this depends on both coefficients (the integral tests of W. Feller for the end point of a
one-dimensional diffusion; for smooth coefficients they reduce to the values below). What the equation holds is
not always what polynomials reach: with ``p = m1(0) / m0'(0)`` its solutions go like ``s^(1 - p)`` at the wall.

=================== ===================================== =========================================
at the wall         the equation, value given             this discretisation
=================== ===================================== =========================================
``p <= 0``          holds it (``mu*lap(q)``, ``mu = s``)  right (*)
``0 < p < 1/2``     holds it                              right, slowly: see below
``1/2 <= p < 1``    holds it                              wrong: another solution, or growing modes
``p >= 1``          does not (``div(s*grad(q))``)         wrong, with growing modes
``m0' = 0, m1 > 0`` does not: carries ``q`` out           wrong
``m0' = 0, m1 < 0`` holds it: carries the value in        right (*)
``m0' = m1 = 0``    gives the wall value itself (``s^2``) right if the value given is that one
=================== ===================================== =========================================

(*) between flat walls, where the grid resolves the layer at the wall where the drift leaves; at a curved wall a drift that enters
gives growing modes (both below, at :data:`ENTRY_MODES`).

Second column: closed forms with Bessel functions. Third: ``s q'' + p q'`` on (0, 1) with ``q = 0`` at both ends against
them, N = 16 to 128, p from -2.5 to 0.9. At p = 1/2 the discrete problem gives the solution without the condition, above it
has modes that grow like ``N^2``. Below, the largest error of ``-s q'' - p q' = 1`` relative to the answer is about
``4 / (1 - 2 p) N^(-2 (1 - p))`` (:data:`SLOW_ERROR`; between 0.5 and 1.2 times that for p from 0.05 to 0.49; 27 % at p = 0.45
and N = 64); the slowest rate of decay is 4 to 30 times closer. Near 1/2 (p = 0.499) the error stays as large as the answer.

A coefficient that goes to zero like a power ``a`` of ``s`` that is no integer (``s^1.5``) is not a polynomial either.
``s^a q'' + c s^(a - 1) q'`` had growing modes for a = 0.3 to 1.75 when c was 1/2 or more, never for c = 0.1 to 0.45 or a = 2.5
(N = 16 to 64): the limit of ``p`` again. ``div(mu*grad(q))``, where c = a, had some for a = 0.72 to 1.8 and none for 0.3 to 0.7
and 1.85 to 3.5: its two terms are cut alike. Both a and c are read at the points of the grid next to the wall: a warning
from c = :data:`LEAST_SLOPE` on (from a = :data:`ROUGH_POWER` on in the divergence form) for a < 2. From 2 on the equation gives
the wall value itself. Below these limits polynomials reach the value slowly, as for a = 1: the figure above with c for p, plus
``4 N^(-2 (2 - a))`` for a > 1, was 0.3 to 3 times the largest error (a = 0.3 to 1.75, c = 0.1 to 0.45, N = 16 to 128); in the
divergence form with a < 0.7, ``4 N^(-2 (1 - a))`` was 1/4 to 2.2 times it. ``mu*lap(q)``, c = 0, gets no warning.
On most grids such a coefficient is refused before, as not resolved (``ncc_tail_tol``): the warnings come when the user accepts
the tail, and on fine grids.

``m0`` has here the sign that damps. A value imposed where it cannot be gives the discrete problem modes
that grow like ``N^2`` and that the equation does not have: refused (from ``p = 1/2``). Where the equation gives the wall value
itself a warning says when the condition is right. A coefficient that is not zero at the wall but too small
for the grid does as a zero one. With ``d`` the distance over which it doubles (``m0(0) / m0'(0)`` for a linear
profile) and ``L`` the distance between the walls, no growing mode was found for ``N^2 d / L`` above 1.63 (4031
random profiles, N = 16 to 128, scalar and velocity, value and mixed conditions): a warning below
:data:`UNRESOLVED_WALL`. ``(d + s) q'' + p q'`` grew for p = 0.55 to 1 with N^2 d up to 0.3, not for p = 0.4 and 0.5: the same
limit 1/2 for the warning. ``mu*lap(q)`` never grew and gets none.

The coefficients are measured, never recognised by their form: the operator is applied to ``1``, ``s`` and
``s^2/2``, so the derivative of a product counts. Only ratios are compared: no unit enters. A factor on the
equation changes nothing: ``r^2 dt(q) - r dz(r dz(q)) = 0`` is judged like ``r dt(q) - dz(r dz(q)) = 0``. The powers
of ``s`` common to all its coefficients are divided out, and what is left is compared with the coefficient of
``dt(q)``. A condition is compared with its own size: ``1e-12 q = 0`` is a condition on the value. Read: the equation
that holds ``dt(q)`` (or the eigenvalue times ``q``) and a condition on the value of ``q`` (of a tangential
component of a vector), at the walls of flat, joined and mapped domains, annuli and shells, and at the outer
wall of a disk or a ball, never at ``r = 0`` (where the coordinate is singular, not the coefficient). On a
joined interval each end of each piece is read with the length and the modes of the piece; an interface, where
the value is continuous, gets warnings only. On a mapped domain each column is read along its own height. On
mapped and curved domains a coefficient is read when it is given as a function, not as an array.

A condition that mixes the value and the derivative (``q - dz(q) = 0``) is judged like one on the value, with a
warning in place of the refusal: growth was measured with it too when the coefficient is small at the wall.

A condition on the derivative alone, ``dz(q) = 0``, gives the solution without a condition from p = 1/2 on, with an error
that falls like 1/N^2. In time a drift that leaves the domain gives it growing modes when it outweighs the diffusion next to
the wall: when ``D = s m1 / m0`` stays above 10 for ``s`` between 8 and 20 times 1/N^2 (:data:`NEAR_WALL`). One number for every
profile, p for a simple zero, ``b s / s^2`` for a double one (a drift ``b`` of 1e-9 is harmless at every N in use, b = 0.1 from
about N = 48 on), ``b s / d`` for a coefficient ``d`` above zero. Hence a warning from :data:`CARRIED_NEAR` on (and p
above 10) and, where m0(0) = 0, a refusal from :data:`CARRIED_AWAY` on: in 300 random models, N = 16 to 96, the 458 pairs (model, N)
with a growing mode were all refused or warned; of the 839 whose slowest rate was right to 5 %, 64 were warned, none refused (with a
simple zero for p, which does not depend on N). With m0(0) above zero more modes help: a warning. ``dz(dz(q)) = 0`` had no growing
mode for p up to 120 and for ``s^2 q'' + b q'``, b = 0.01 to 10. Where the drift enters it leaves the value free: refused or
said (``_Wall.free_grows``); below ``-D`` = :data:`FREE_QUIET` the drift is too weak to matter. A steady problem is right for p > 0;
where the drift enters a condition on a derivative leaves the value free there too: a warning. Where the coefficient of
``dt(q)`` is zero at the wall as well the equation gives ``q' = 0`` itself. This is right for p up to 60, and leaves the value free
where the drift enters: from p = -1 down a warning, where the discrete problem still gives the smooth solution (rates that do
not depend on N), and a refusal from :data:`FREE_GROWTH` down (growing modes for p = -1.7 to -20, N to 160). A coefficient of
``dt(q)`` that is small at the wall acts as a zero one when it grows by more than :data:`LIGHT` between the wall and 8/N^2. A mixed
condition may have growing modes from p = -1.55 down: a warning.

A value where the drift ``b`` enters, at a curved wall (annulus, disk, pipe, shell, ball): the discrete problem has modes that grow like
N^2 when the coefficient there is zero, or below about ``b / N^2``. The equation has none, its rates are all negative. Where the
coefficient varies and is zero there, this is no layer to resolve: more modes make it worse, and between flat walls the same
coefficient gives none. For a constant coefficient the cause is not known: a layer that the grid does not resolve at the other wall,
or at the centre, is not excluded. In 4393 pairs (model, N) with the coefficients ``d``, ``d + s``, ``d + s^2`` and ``d + s^3``, N = 12 to 96, 1593 had such a mode:
with ``N^2 d / (b L)`` up to 1.18 (0.56 but for a constant coefficient), with a simple zero from ``-D`` = 13 on, with a higher one from 3.35
on. Hence a warning while ``N^2 d / (b L)`` is below :data:`ENTRY_MODES`, and at a zero from ``-D`` = :data:`CARRIED_NEAR` (simple) or
:data:`ENTRY_ZERO` on: all of the 1593, and 347 of the 2049 whose slowest rate was right to 5 % (many of these have growing modes with more
modes). The limits were set on these pairs. In a further set of 300 random models, not used for that and with balls, all of the 607
pairs on curved walls with a growing mode were warned, and 102 of 634 right ones; both come from one generator (a constant drift,
these four forms, a gap of 1). More modes cure a coefficient above zero, never a zero one. A condition that mixes value and slope there
was not measured. Where another unknown may change the drift, which is then read without it, the limit on ``N^2 d / (b L)`` is
:data:`ENTRY_DOUBT` times larger: in 250 random models with ``lap(q)`` in the equation of the other unknown, not used to set it, all of 539
pairs on curved walls with a growing mode were warned, and 102 of 624 right ones.

Between flat walls, a value at both, the drift from 0.01 to 100, 91 of 994 such pairs grew. In 10 the coefficient was ``d + s`` with d below
4e-4: said (:data:`UNRESOLVED_WALL`). In the other 81 nothing is said here: ``N^2 d / (b L)``, with ``d`` the coefficient at the wall
where the drift LEAVES, was at most 1.8, for a constant coefficient (78) or one that varies (3). Above 1.8 no other pair grew, also
with a zero where the drift enters. For a constant coefficient the run (under-resolved) and ``eigenvalues()`` say it.

When the equation of a scalar holds the wall derivative of another unknown, the diffusion and drift of the scalar decide
alone if it does not come back through the other one at their order (:func:`_way_back`). Otherwise, and with a free number
in the equation (a wall-normal velocity and its pressure, a free source), a warning says that this was not decided.

An unknown that stands for a flux or a gradient, ``w - mu*dz(q) = 0``, ``2*w - dz(q) = 0``, is replaced by its definition first
(:func:`_without_fluxes`); on a half line ``w - lap(q) = 0`` too.

On a half line the taus are Galerkin's (galerkin_tau.py), so a value imposed adds no growing mode, and what is reached
differs: for every ``p < 1`` the error of ``-s q'' - p q' + q = f`` falls like ``N^-(1 - p)``, 0.07 to 1 times that for p from 0.05 to 0.9 and N = 16 to 128 (23 % at
p = 0.6, N = 32). So a value is refused from ``p = 1`` on (wrong by as much as the answer, at every N) and warned for
``0 < p < 1``. Read there: a coefficient given as a function, on one ``scale`` from the wall. Not read there: a small coefficient, a
equation that holds another unknown. A condition that leaves the value free can give growing modes there: the rates of the
equation of the unknown alone are then compared with the most that a solution can grow (:func:`_false_growth`).

An integral of the unknown over the walls' coordinate, or its value at one point, is one number for the whole height: a
source for the terms of highest order, not a part of ``m0`` or ``m1``. Applied to ``1``, ``s`` and ``s^2/2`` it would add a
constant to ``m0`` and hide its zero, so these terms are left out (:func:`_local`). They do not stop the division by a
power of ``s`` either: a source that the power does not divide leaves the solutions near the wall as they are, and ``s dt(q)
- s dz(s dz(q)) = integ(q)`` holds no value there, in any unit of length. In a condition an integral is left out in the same way: ``q(0) + integ(q) = 0`` holds the
value. An integral along the walls depends on the height: it counts for the mean, not for the waves, and both are judged.

Not read, and nothing is said: a coefficient that depends on the time or on an unknown, a coefficient that holds an integral
or a trace of given data on a mapped or curved domain, an equation of
order above two, a nonlinear steady problem or a steady one coupled to another unknown. A steady linear problem is refused in the same cases (``-div(s*grad(q)) = 1`` with ``q = 0`` is
wrong by 1 at every ``N``), and gets only the warnings of ``0 < p < 1/2``, of a power that is no integer and of a value left free.
An equation whose coefficients do not vary along the walls' coordinate, without a first derivative along it, costs nothing.

The verdict is that of the parameters of the plan; it is given again when a parameter read here has another value:
before the first matrix of a plan whose ``params`` changed (:func:`judge_again`), at each value of a parametric pencil."""
from __future__ import annotations

import copy
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.linalg as sla
from numpy.polynomial import chebyshev as C

from .._calls import call
from ..errors import BoundaryConditionError, CorrectnessWarning
from ..ir import Field, Mul, Zero, add, mul, neg, power
from ..ir.bases import (AnnulusBasis, Chebyshev, CompoundChebyshev, FourierBasis, Laguerre, ShellBasis, _Radial,
                        _SphericalRadial)
from ..ir.expr_calculus import Integrate, Interpolate, Lift, TimeDerivative
from ..ir.terrain import TerrainChebyshev
from .divergence_tau import _SAMPLES, _terms
from .projection import projection

__all__ = ["UNRESOLVED_WALL", "judge_again", "judge_growth", "judge_wall_values", "not_judged", "unbounded_piece", "wall_coefficients"]

#: Below this value of N^2 d / L the layer at the wall is not resolved (module docstring).
UNRESOLVED_WALL = 2.0
#: A coefficient at the wall below this fraction of its largest value is zero there.
WALL_ZERO = 1e-10
#: Chebyshev coefficients below this fraction of the largest are rounding: a derivative would amplify them.
SERIES_ROUNDING = 1e-14
#: Distances to the wall at which a small coefficient is followed (fractions of the length of the piece).
NEAREST, NEAR_POINTS = 1e-14, 2000
#: At most so many columns along each periodic coordinate of a mapped domain.
FINE_SAMPLES = 32
#: Two measures of a layer within this factor are the same layer (m0 and its square, in lap(mu*q), differ by 2.4).
SAME_LAYER = 4.0
#: Relative difference below which m1 / m0 and the rate of m0 / m are equal (the divergence form): both are quotients
#: of numbers near WALL_ZERO, with a rounding error of about SERIES_ROUNDING / WALL_ZERO.
SAME_FORM = 1e-3
#: From this ratio of m1 to m0' on, a value at the wall is not reached by polynomials (module docstring).
UNREACHED = 0.5
#: From this value of s m1 / m0 next to the wall on, a condition on the derivative may have growing modes, and from the second
#: one on it has them, or a wrong rate (module docstring).
CARRIED_OUT, CARRIED_AWAY = 10.0, 20.0
#: The first figure as compared with the ratio next to the wall, a little lower: some growing modes were found just
#: below 10 there.
CARRIED_NEAR = 9.5
#: "Next to the wall": these multiples of 1/N^2, in lengths of the interval; the smallest value there counts.
NEAR_WALL = (8.0, 10.0, 15.0, 20.0)
#: The coefficient of dt(q) at the first of these distances over its wall value: up to the first figure the modes above grow,
#: from the second on they do not (they start between).
LIGHT, LIGHTER = 1.5, 3.0
#: Where the drift enters a coefficient with no simple zero, dz(dz(q)) = 0 leaves the value free; its modes grow no faster than the
#: drift itself below this value of -s m1 / m0 next to the wall: nothing is said.
FREE_QUIET = 1e-3
#: With a coefficient d above zero at the wall, N^2 d / (m1 L) above this gives errors below 0.3 % over 12000 steps with a value
#: imposed there (m1 / m0' from 1 to 40, N = 24 to 128; four times less, 2 to 90 %), and with a zero derivative a slowest rate
#: right to 1 % in nine cases of ten.
LAYER_MODES = 8.0
#: At a curved wall where the drift ``b`` enters, a value has no growing mode with N^2 d / (b L) from the first figure on, d the
#: coefficient there; where it has a zero of order two or more, none with -s m1 / m0 next to the wall below the second one.
ENTRY_MODES, ENTRY_ZERO = 1.25, 2.0
#: The first figure is that many times larger where another unknown may change the drift, which is read without it: one growing mode
#: at 1.47 was found (a disk, a constant coefficient).
ENTRY_DOUBT = 2.0
#: Where the coefficient of dt(q) vanishes too: up to this ratio the equation gives q' = 0 and leaves the value free; up to
#: the second one the discrete problem has growing modes for it (some at -1.7, none at -1.6), and up to the third one a mixed
#: condition may have some (at -1.55, none at -1.5).
FREE_VALUE, FREE_GROWTH, FREE_MIXED = -1.0, -1.65, -1.5
#: What the reading of that ratio may be wrong by: at most 3e-9 was found, N = 16 to 1024, for coefficients that the grid
#: resolves (one that it does not resolve is not read as zero at the wall).
RATIO_ERROR = 1e-7
#: The flux mu*dz(q) of an unknown defined by it, w = 0 at the wall, is no condition on the slope when mu is there below this fraction
#: of its size: none of 127 (model, N) pairs with mu(0) from 1e-7 to 0.1 and a drift that leaves had a growing mode.
FLUX_ZERO = 1e-2
#: A power of the distance is read at the points next to the wall when it is the same, to this fraction, between the
#: first and the second and between the second and the third, and is no integer to SMOOTH_POWER.
SAME_POWER, SMOOTH_POWER = 0.01, 0.05
#: The power is read where the coefficient is more than this fraction of its largest value: the rounding of the
#: derivatives grows with N and hides it below.
READ_POWER = 1e-5
#: Below the power 2 the discrete problem may have growing modes from this value of s m1 / m0 on (0 for mu*lap(q)), and
#: in the divergence form, where it is the power, from ROUGH_POWER on.
LEAST_SLOPE, ROUGH_POWER = 0.45, 0.7
#: The error where polynomials reach the value slowly: SLOW_ERROR / (1 - 2 p) N^(-2 (1 - p)) of the answer; said as a
#: number up to LARGE_ERROR, as "as large as the answer" above.
SLOW_ERROR, LARGE_ERROR = 4.0, 0.5
#: Points at least on the interval read next to the wall of a half line.
HALF_LINE_POINTS = 32
#: At most so many powers of the distance to the wall are divided out of an equation.
MOST_POWERS = 8

#: Never taken for a coefficient that cannot be read: a mistake of this file or of the evaluator would switch the
#: check off in silence.
FAULTS = (AttributeError, NameError)

_LATER: ContextVar[bool] = ContextVar("wall_values_judged_later", default=False)


@contextmanager
def not_judged() -> Iterator[None]:
    """The plans built inside are judged by their caller (:func:`judge_wall_values` with ``params``): the sample plans
    of a parametric pencil have complex parameters, which are no values of the problem."""
    token = _LATER.set(True)
    try:
        yield
    finally:
        _LATER.reset(token)


def _number(n: Any, coord: Any, traces: bool = True) -> bool:
    """Whether ``n`` is an integral over ``coord`` or (``traces``) a value at one point of it: one number for the whole
    height."""
    return isinstance(n, Integrate) and coord in n.coords or traces and isinstance(n, Interpolate) and n.coord == coord


def _local(e: Any, fields: Any, coord: Any, traces: bool = True) -> Any:
    """``e`` without the numbers (:func:`_number`) made of ``fields``, nor lifts of them."""
    out = {n: Zero(n.tensorsig) for n in e.walk() if n.free_fields() & frozenset(fields) and (
        _number(n, coord, traces) or isinstance(n, Lift) and any(_number(k, coord, traces) for k in n.walk()))}
    if not out:
        return e
    for n in reversed(list(e.walk())):      # inner ones first. The integral along the walls of what is left out: zero has no length to integrate over
        if n not in out and isinstance(n, Integrate) and n.args[0].substitute(out).is_zero():
            out[n] = Zero(n.tensorsig)
    return e.substitute(out)


def _waves(e: Any, v: Field) -> Any:
    """``e`` (already local) for the waves along the walls: without the integrals and traces of ``v`` along them."""
    out = {n: Zero(n.tensorsig) for n in e.walk() if isinstance(n, (Integrate, Interpolate)) and v in n.free_fields()}
    return e.substitute(out) if out else e


class _Points:
    """Gauss-Chebyshev points along the wall coordinate (``x`` in -1..1 at the points, in any order) in one
    ``length`` (a number, or one per column of a mapped domain) and the values of an expression there: arrays
    with the tensor axes first, then one axis per coordinate.

    ``nodes``: the points of the grid that holds the coefficients, when these are finer (:func:`_finer`).
    ``plain``: the pointwise evaluator of a flat domain, for a derivative along the walls. Without it such a
    derivative is zero: the test functions depend on the wall coordinate alone, and on a curved domain the terms
    of curvature are ``m0`` times a lower derivative, zero where ``m0`` is.
    ``domain``: the one of the plan, for the lengths along the walls. ``whole(e, params)``: the value of an integral or
    a trace of given data, over all the pieces; None where it is not known."""

    def __init__(self, coord: Any, x: np.ndarray, length: Any, plain: Any = None, nodes: Any = None, *, domain: Any,
                 whole: Any = None) -> None:
        self.coord, self.x, self.length, self.plain = coord, np.ravel(x), length, plain
        self.domain, self.whole = domain, whole
        self.nodes = self.x if nodes is None else nodes
        self.rounding = SERIES_ROUNDING
        self.nd = len(coord.system.coords)
        n = self.x.size
        # x_j = cos((2 j + 1) pi / 2n): the angles from integers, or the error of k arccos(x) grows with k and
        # hides a zero at the wall from about 256 points on
        j = np.rint(np.arccos(np.clip(self.x, -1, 1)) * n / np.pi - 0.5).astype(int)
        k = np.arange(n)[:, None]
        self.table = np.cos((k * (2 * j + 1) % (4 * n)) * np.pi / (2 * n))
        self.to_series = self.table * np.where(k == 0, 1.0, 2.0) / n

    def column(self, v: np.ndarray) -> np.ndarray:
        """One value per point, shaped to its axis."""
        return v.reshape([-1 if i == self.coord.index else 1 for i in range(self.nd)])

    def series(self, f: np.ndarray, axis: int) -> np.ndarray:
        """Chebyshev coefficients along ``axis`` (moved first), without their rounding."""
        c = np.tensordot(self.to_series, np.moveaxis(f, axis, 0), axes=1)
        return np.where(np.abs(c) > self.rounding * np.abs(c).max(), c, 0.0)

    def evaluate(self, e: Any, v: Field, bindings: Mapping, params: Mapping, others: frozenset = frozenset(),
                 end: float | None = None) -> np.ndarray:
        """Values of ``e``, linear in the unknowns, with ``others`` (taus included) zero: a term that holds one
        of them and not ``v`` is not evaluated. ``e`` holds no integral of ``v`` over the walls' coordinate (:func:`_local`).
        ``end``: the end (-1 or 1) where a trace along that coordinate is taken, 0 for the values over the whole interval in place
        of a trace; without it a trace of given data is taken where it stands (``whole``)."""
        from ..reference.evaluate import ReferenceEvaluator
        points = self

        class Evaluator(ReferenceEvaluator):
            def __init__(self) -> None:
                super().__init__(points.domain)     # for the lengths along the walls; the points are not its grid

            def _eval_node(self, x: Any, ev: Any, bindings: Mapping, params: Mapping) -> np.ndarray:
                if x.free_fields() & others and v not in x.free_fields():
                    return np.zeros(tuple(cs.dim for cs in x.tensorsig) + (1,) * points.nd)
                if v not in x.free_fields() and _number(x, points.coord, traces=end is None):
                    if points.whole is None:
                        raise NotImplementedError("an integral or a trace of given data on a mapped or curved domain")
                    return points.whole(x, params)
                if isinstance(x, TimeDerivative):           # the coefficient of dt(q)
                    return ev(x.args[0])
                if isinstance(x, Field):
                    a = np.asarray(bindings[x], dtype=float if np.isrealobj(bindings[x]) else complex)
                    return a if a.ndim else np.full(tuple(cs.dim for cs in x.tensorsig) + (1,) * points.nd, a)
                return super()._eval_node(x, ev, bindings, params)

            def _diff(self, f: np.ndarray, coord: Any, rank: int, order: int = 1) -> np.ndarray:
                axis = rank + coord.index
                # one length per column: every component of a gradient gets a value per column
                zero = np.zeros(np.broadcast_shapes(f.shape, np.shape(points.length)))
                if f.ndim <= axis or f.shape[axis] == 1 or not np.any(f - np.take(f, [0], axis)):
                    return zero
                if coord != points.coord:
                    return zero if points.plain is None else points.plain._diff(f, coord, rank, order)
                c = points.series(f, axis)
                for _ in range(order):
                    c = C.chebder(c, axis=0)
                out = np.moveaxis(np.tensordot(points.table[:len(c)].T, c, axes=1), 0, axis)
                return out * (2 / points.length) ** order

            def _interp(self, f: np.ndarray, coord: Any, pos: float, rank: int, side: Any = None) -> np.ndarray:
                axis = rank + coord.index
                if f.shape[axis] == 1:
                    return f
                if coord == points.coord and end is not None:
                    return f if end == 0 else np.expand_dims(C.chebval(end, points.series(f, axis)), axis)
                if coord == points.coord or points.plain is None:
                    raise NotImplementedError("the trace of a varying factor")
                return points.plain._interp(f, coord, pos, rank, side)

            def _integrate(self, f: np.ndarray, coord: Any, rank: int) -> np.ndarray:
                b = self._basis(coord)
                if coord == points.coord or not isinstance(b, FourierBasis):
                    raise NotImplementedError(f"an integral along {coord.name}")
                if f.ndim <= rank + coord.index:
                    return f * b.length
                return f.mean(axis=rank + coord.index, keepdims=True) * b.length        # equally spaced points
        return np.asarray(Evaluator().evaluate(e, bindings, params))


def _varies(e: Any, coord: Any, unknowns: frozenset) -> bool:
    """Whether a given field of ``e`` varies along ``coord``."""
    return any(f.domain is not None and f.domain.has(coord) for f in e.free_fields() - unknowns)


@dataclass(frozen=True)
class _Wall:
    """The coefficients at one wall, per column, in the distance to it divided by the length of the piece."""

    m0: np.ndarray          #: coefficient of q'' at the wall
    slope: np.ndarray       #: its derivative
    m1: np.ndarray          #: coefficient of q'
    big: np.ndarray         #: the largest |m0|, with the sign of its mean
    layer: np.ndarray       #: distance over which m0 doubles (inf: it does not)
    divided: np.ndarray     #: at that distance m1 >= m0' / 2: refused at m0 = 0 (UNREACHED)
    held: np.ndarray        #: where the coefficient of dt(q) is not zero at the wall
    power: np.ndarray       #: the power of the distance that m0 follows, when it is no integer (0 otherwise)
    share: np.ndarray       #: s m1 / m0 next to the wall
    whole: np.ndarray       #: where m1 = m0' there, the divergence form
    out: np.ndarray         #: the smallest value of s m1 / m0 over NEAR_WALL / N^2, the drift counted positive when it leaves
    enters: np.ndarray      #: minus the largest one: positive where the drift enters
    light: np.ndarray       #: the coefficient of dt(q) at the first of these distances over its wall value

    @property
    def read(self) -> bool:
        return all(np.all(np.isfinite(a)) for a in (self.m0, self.slope, self.m1, self.big))

    @property
    def zero(self) -> np.ndarray:
        """Where m0 is zero at the wall."""
        return (np.abs(self.m0) <= WALL_ZERO * np.abs(self.big)) & (self.big != 0)

    @property
    def simple(self) -> np.ndarray:
        """Where its derivative is not."""
        return np.abs(self.slope) > WALL_ZERO * np.abs(self.big)

    @property
    def lost(self) -> np.ndarray:
        """Where no value can be imposed. m1 = m0' in the divergence form: equal up to rounding is equal; a
        coefficient that changes sign next to the wall is not judged."""
        small, sign = WALL_ZERO * np.abs(self.big), np.sign(self.big)
        slope, m1 = self.slope * sign, self.m1 * sign
        return self.zero & (self.power == 0) & np.where(self.simple, (m1 >= slope - small) & (slope > 0), m1 > small)

    @property
    def ratio(self) -> np.ndarray:
        """m1 / m0' where m0 has a simple zero (0 elsewhere)."""
        simple = self.zero & self.simple & (self.power == 0)
        return np.where(simple, self.m1 / np.where(simple, self.slope, 1.0), 0.0)

    @property
    def unreached(self) -> np.ndarray:
        """Where the equation holds a value that polynomials do not reach."""
        return ~self.lost & (self.ratio >= UNREACHED - RATIO_ERROR)

    def carried(self, away: bool = False) -> np.ndarray:
        """Where the drift that leaves the domain outweighs the diffusion next to the wall, so that a condition on the derivative
        may have growing modes; ``away``: where it has them whatever N (never where the coefficient of dt(q) is as good as
        zero: there the equation itself gives a zero derivative)."""
        some = self.held & (self.light <= LIGHTER) & (self.out > CARRIED_NEAR)
        # a slope of the other sign beside a coefficient that is positive next to the wall is the error of the interpolant
        simple = self.zero & self.simple & (self.power == 0) & (self.ratio > 0)
        some = some & (~simple | (self.ratio > CARRIED_OUT * (1 + RATIO_ERROR)))
        if not away:
            return some
        strong = np.where(simple, self.ratio, self.out) >= CARRIED_AWAY * (1 - RATIO_ERROR)
        return some & self.zero & strong & (self.light <= LIGHT)

    def entry(self, n2: float, modes: float) -> np.ndarray:
        """Where, at a curved wall, a value may have growing modes because the drift that enters outweighs the diffusion next to the
        wall; ``n2`` = N^2, ``modes`` the limit on N^2 d / (b L)."""
        sign, least = np.sign(self.big), NEAR_WALL[0] / modes                # the figure of a constant coefficient at that limit
        least = np.where(self.zero, np.where(self.simple, CARRIED_NEAR, ENTRY_ZERO), least)
        return self.held & (self.big != 0) & (self.enters > least) & (n2 * self.m0 * sign < -modes * self.m1 * sign)

    def idle(self, limit: float) -> np.ndarray:
        """Where the coefficient of dt(q) vanishes too and the drift enters with ``m1 / m0'`` up to ``limit``: both solutions
        near the wall, 1 and s^(1 - p), then have the zero derivative that the equation gives."""
        return self.free & ~self.held & np.where(self.simple, self.ratio <= limit + RATIO_ERROR, True)

    @property
    def free(self) -> np.ndarray:
        """Where the drift enters: the equation needs the value, and a condition on the second derivative does not give it."""
        enters = self.zero & (self.power == 0) & (self.m1 * np.sign(self.big) < -WALL_ZERO * np.abs(self.big))
        return enters & (self.simple | ~self.held | (self.enters > FREE_QUIET))

    @property
    def free_grows(self) -> np.ndarray:
        """Where the discrete problem then has modes that grow faster than the drift: always, except with a coefficient of dt(q) that
        is not zero and a moderate drift (none for a simple zero and ratios from -0.02 to -3, some at -50)."""
        return self.free & ~(self.held & np.where(self.simple, self.ratio > -CARRIED_OUT, self.enters < CARRIED_AWAY))

    def slow_error(self, n2: float) -> np.ndarray:
        """The error to expect with ``n2`` = N^2 where polynomials reach the value slowly (module docstring), 0 elsewhere. The
        real part of a complex ratio gives its size."""
        plain = (self.power > 0) & self.whole
        c = np.where(plain, self.power, np.where(self.power > 0, self.share, self.ratio))
        below = np.where(self.power > 0, (self.power < 2) & ~self.rough, ~self.lost & ~self.unreached) & (c > SAME_FORM)
        c = np.where(below, c, 0.0)
        part = np.where(self.power > 1, n2 ** np.minimum(self.power - 2, 0.0), 0.0)
        return np.where(below, SLOW_ERROR * (n2 ** (c.real - 1) / np.where(plain, 1.0, np.abs(1 - 2 * c)) + part), 0.0)

    @property
    def given(self) -> np.ndarray:
        """Where the equation gives the wall value itself."""
        smooth = self.zero & ~self.simple & (np.abs(self.m1) <= WALL_ZERO * np.abs(self.big))
        return self.held & np.where(self.power > 0, self.power > 2, smooth)

    @property
    def rough(self) -> np.ndarray:
        """Where a power that is no integer may give growing modes, or a value that the equation does not hold."""
        return (self.power > 0) & (self.power < 2) & (self.share >= LEAST_SLOPE) & ~(self.whole & (self.power < ROUGH_POWER))

    def resolved(self, n: float) -> np.ndarray:
        """``n^2`` times the thickness of the layer of a small coefficient (inf without such a layer)."""
        return np.where(~self.zero & self.divided & (self.big != 0), self.layer * n ** 2, np.inf)


def _less_one_power(c: np.ndarray, end: float) -> np.ndarray:
    """The Chebyshev series ``c``, zero at the wall ``x = end``, divided by ``s = (1 - end x) / 2``."""
    n, q = len(c), np.zeros((len(c) + 1,) + c.shape[1:], dtype=c.dtype)
    for k in range(n - 1, 0, -1):               # (x - end) q = c, from x T_k = (T_{k+1} + T_{k-1}) / 2
        q[k - 1] = 2 * c[k] + 2 * end * q[k] - q[k + 1]
    q[0] /= 2
    return -2 * end * q[:n]


def wall_coefficients(e: Any, v: Field, points: _Points, upper: bool, unknowns: frozenset, data: Mapping,
                      params: Mapping, mass: Any = None, rest: Any = None, factor: bool = False, n2: float = np.inf) -> _Wall:
    """The coefficients of the terms ``e`` at one end of ``points``. ``mass``: the term in time, when its coefficient
    varies along the walls' coordinate; ``rest``: the terms without a derivative; ``factor``: the equation may hold a
    factor that vanishes at the wall (never when ``dt(q)`` has a constant coefficient); ``n2``: N^2, in modes of the piece."""
    rank, axis = len(v.tensorsig), points.coord.index
    s = points.column((1 - points.x) / 2 if upper else (1 + points.x) / 2)
    t = 1 if axis == 0 else 0

    def applied(e: Any, p: np.ndarray) -> np.ndarray:
        value = p
        if rank:
            value = np.zeros((points.nd,) + p.shape)
            value[t] = p
        out = points.evaluate(e, v, {**data, v: value}, params, unknowns - {v})
        out = out[t] if rank else out
        return np.broadcast_to(out, np.broadcast_shapes(out.shape, s.shape))

    def two() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zeroth, first, second = applied(e, np.ones_like(s)), applied(e, s), applied(e, s ** 2 / 2)
        return (points.series(second - s * first + s ** 2 / 2 * zeroth, axis), points.series(first - s * zeroth, axis),
                zeroth)
    c0, c1, zeroth = two()
    end = 1.0 if upper else -1.0
    grid = lambda c: np.moveaxis(C.chebval(points.x, c), -1, 0)  # noqa: E731
    size = lambda c: np.abs(grid(c)).max(axis=0)  # noqa: E731
    gone = lambda c, scale, least=WALL_ZERO: np.abs(C.chebval(end, c)) <= least * scale  # noqa: E731
    ct = None if mass is None else points.series(applied(mass, np.ones_like(s)), axis)
    # a factor (d + s)^2 with d^2 taken for zero leaves d, not zero, in the other coefficients
    loose = WALL_ZERO if ct is None else 2 * WALL_ZERO ** 0.5
    c2, reduced = None, False                                   # the coefficient of q: read when it decides
    for _ in range(MOST_POWERS if factor else 0):
        big = size(c0)
        common = (big > 0) & gone(c0, big) & gone(c1, np.maximum(size(c1), big), loose)
        if ct is not None:
            common = common & gone(ct, size(ct), loose)
        if not np.any(common):
            break
        if c2 is None:
            c2 = points.series(zeroth + (0 if rest is None else applied(rest, np.ones_like(s))), axis)
        common = common & gone(c2, np.maximum(size(c2), big), loose)
        if not np.any(common):
            break
        reduced = True
        c0, c1, c2 = (np.where(common, _less_one_power(c, end), c) for c in (c0, c1, c2))
        ct = None if ct is None else np.where(common, _less_one_power(ct, end), ct)
    slope = -end * 2 * C.chebder(c0, axis=0)                    # s = (1 -+ x) / 2
    m0 = grid(c0)
    big = np.abs(m0).max(axis=0) * np.where(m0.mean(axis=0) < 0, -1.0, 1.0)
    at, sign = C.chebval(end, c0), np.sign(big)
    held = np.ones(np.shape(at), bool) if ct is None else ~gone(ct, size(ct))
    # the first distance at which m0 is twice its wall value, and the form of the terms there
    near = np.geomspace(NEAREST, 1.0, NEAR_POINTS)
    x = end * (1 - 2 * near)
    first_of = lambda grown: np.where(grown.any(axis=-1), near[np.argmax(grown, axis=-1)], np.inf)  # noqa: E731
    pick = lambda f, d: np.take_along_axis(  # noqa: E731
        f, np.argmax(near >= np.minimum(d, 1.0)[..., None], axis=-1)[..., None], axis=-1)[..., 0]
    # the drift against the diffusion next to the wall, as far as the modes see it
    close = np.minimum(np.array(NEAR_WALL) / n2, 1.0)
    a, b = (C.chebval(end * (1 - 2 * close), c) * sign[..., None] for c in (c0, c1))
    if np.iscomplexobj(a) or np.iscomplexobj(b):                # a wave, not a drift against a diffusion
        real = np.all(np.abs(np.imag(a)) <= WALL_ZERO * np.abs(a)) and np.all(np.abs(np.imag(b)) <= WALL_ZERO * np.abs(b))
        a, b = np.real(a), np.real(b) * real
    drift = b * close / np.maximum(a, SERIES_ROUNDING * np.abs(big)[..., None] + (big == 0)[..., None])
    light = np.ones(np.shape(at))
    if ct is not None:
        first, wall = np.abs(C.chebval(end * (1 - 2 * close[0]), ct)), np.abs(C.chebval(end, ct))
        light = np.where(wall > 0, first / np.where(wall > 0, wall, 1.0), np.inf)
    small = WALL_ZERO * np.abs(big)
    a, b, da = (C.chebval(x, c) * sign[..., None] for c in (c0, c1, slope))
    raw = layer = first_of(a >= 2 * np.abs(at)[..., None])
    divided = (pick(b, layer) >= (UNREACHED - SAME_FORM) * pick(da, layer) - small) & (pick(da, layer) > 0)
    if ct is not None:
        # with a coefficient m of dt(q): the diffusivity is m0 / m, and w = exp(integral of m1 / m0) is what no factor
        # on the equation changes (w = mu for div(mu*grad(q)))
        with np.errstate(all="ignore"):
            m, dm = C.chebval(x, ct), C.chebval(x, -end * 2 * C.chebder(ct, axis=0))
            h, rate = np.where(a > 0, b / a, 0.0), da / a - dm / m
            grown = np.abs(a / m)
            by_ratio = first_of(grown >= 2 * grown[..., :1])
            log_w = np.cumsum(np.diff(near) * (h[..., 1:] + h[..., :-1]) / 2, axis=-1)
            by_w = first_of(np.concatenate([np.zeros_like(h[..., :1]), log_w], axis=-1) >= np.log(2))
        # by_w alone: no thin layer without a coefficient that is small at the wall
        by_w = np.where(raw <= SAME_LAYER * by_w, by_w, np.inf)
        layer = np.where(by_ratio <= SAME_LAYER * by_w, by_ratio, by_w)
        divided = np.isfinite(layer) & (
            pick(h, layer) >= (UNREACHED - SAME_FORM) * np.abs(pick(rate, layer))) & (
            pick(h, layer) > 0)
    if reduced:
        power, share, whole = _power(c0, c1, slope, ct, points, end, big)
    else:                   # with every coefficient: those of s^1.5 below SERIES_ROUNDING count in a second derivative
        points.rounding = 0.0
        p0, p1, _ = two()
        points.rounding = SERIES_ROUNDING
        power, share, whole = _power(p0, p1, -end * 2 * C.chebder(p0, axis=0), ct, points, end, big)
    return _Wall(at, C.chebval(end, slope), C.chebval(end, c1), big, layer, divided, held, power, share, whole,
                 drift.min(axis=-1), -drift.max(axis=-1), light)


def _power(c0: np.ndarray, c1: np.ndarray, slope: np.ndarray, ct: np.ndarray | None, points: _Points, end: float,
           big: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The power of the distance that ``m0 / m`` follows at the three points next to the wall where it is more than
    rounding (0 for an integer, or no power), ``s m1 / m0`` at the second of them, and whether ``m1 = m0'`` there."""
    d = (1 - end * points.nodes) / 2
    near = np.argsort(d)
    d = d[near]
    v0, v1, dv = (np.moveaxis(C.chebval(points.nodes[near], c), -1, 0) * np.sign(big) for c in (c0, c1, slope))
    above = np.abs(v0) > READ_POWER * np.abs(big)
    first = int(np.max(np.argmax(above, axis=0)))
    none = np.zeros(np.shape(big))
    if first + 3 > len(d):
        return none, none, none > 0
    d, v0, v1, dv = (a[first:first + 3] for a in (d, v0, v1, dv))
    with np.errstate(all="ignore"):
        ratio = v0 if ct is None else v0 / np.abs(np.moveaxis(C.chebval(points.nodes[near][first:first + 3], ct), -1, 0))
        one, two = (np.log(ratio[k + 1] / ratio[k]) / np.log(d[k + 1] / d[k]) for k in (0, 1))
        share = d[1] * v1[1] / v0[1]
        follows = np.all(ratio > 0, axis=0) & (one > 0) & (np.abs(one - two) <= SAME_POWER * np.abs(one)) & (
            np.abs(one - np.rint(one)) > SMOOTH_POWER)
    return (np.where(follows, one.real, none), np.where(np.isfinite(share), share, none),
            np.abs(v1[1] - dv[1]) <= SAME_FORM * np.abs(dv[1]))


def _size(e: Any, v: Field, p: _Piece, params: Mapping, probes: list) -> float:
    """The size of a condition: its largest value on ``probes``, over the whole interval in place of the wall alone: the flux
    ``mu*dz(q)`` with ``mu`` zero at the wall is a condition whose value there is rounding."""
    out = 0.0
    for q in probes:
        try:
            out = max(out, float(np.abs(p.points.evaluate(e, v, {**p.data, v: q}, params, end=0.0)).max()))
        except NotImplementedError:
            continue
    return out


def _probes(v: Field, p: _Piece) -> tuple[list, np.ndarray, np.ndarray]:
    """The constant and the wall coordinate, in every component, and these two in the tangential one."""
    points, rank = p.points, len(v.tensorsig)
    one, line = np.ones((1,) * points.nd), points.column((1 + points.x) / 2)
    every = [one, line]
    if rank:
        every = [np.stack([q if i == j else 0 * q for i in range(points.nd)]) for q in every for j in range(points.nd)]
        tangential = 1 if points.coord.index == 0 else 0
        one, line = every[tangential], every[points.nd + tangential]
    return every, one, line


def _imposed(problem: Any, v: Field, p: _Piece, params: Mapping) -> Iterator[tuple[bool, Any, str]]:
    """(upper end?, equation, kind) of the conditions at the walls of ``p`` on ``v`` (a tangential component of a
    vector): "value", "mixed" (value and derivative), "slope" (first derivative alone), "second" (second derivative
    alone) or "nothing" (a derivative times a coefficient that vanishes there). The value is found by applying the condition to a constant, and compared with what the condition gives for every
    component, constant or linear in the wall coordinate; the slope by applying it to the wall coordinate."""
    points, ends = p.points, [z if is_wall else None for z, is_wall in zip(p.ends, p.walls, strict=True)]
    coord, others = points.coord, frozenset(problem.variables) - {v}
    every, one, line = _probes(v, p)
    for eq in problem.equations:
        e = _local(eq.lhs, [v], coord, traces=False)
        if v not in e.free_fields() or (eq.lhs.domain is not None and eq.lhs.domain.has(coord)):
            continue
        at = {n.position for n in e.walk() if isinstance(n, Interpolate) and n.coord == coord}
        if len(at) != 1 or eq.lhs.free_fields() & others:
            continue
        place = at.pop()
        side = [w is not None and w == place for w in ends]
        if not any(side):
            continue
        order = e.order_in(coord, [v])
        end = 1.0 if side[1] else -1.0          # the trace of a function that varies: a flux mu*dz(q)
        try:
            value = points.evaluate(e, v, {**p.data, v: one}, params, end=end)
        except FAULTS:
            raise
        except Exception:  # noqa: BLE001 -- a factor not known here (time): taken as holding the value
            value = one
        if np.any(value) and np.abs(value).max() > WALL_ZERO * _size(e, v, p, params, every):
            yield side[1], eq, "mixed" if order else "value"
        elif order in (1, 2):
            try:
                slope = points.evaluate(e, v, {**p.data, v: line}, params, end=end)
            except FAULTS:
                raise
            except Exception:  # noqa: BLE001 -- as above
                slope = one
            size, replaced = _size(e, v, p, params, every), getattr(eq, "replaced", False)
            if np.abs(slope).max() > (FLUX_ZERO if replaced else WALL_ZERO) * size:
                if order == 1:
                    yield side[1], eq, "slope"
            elif replaced:                      # the flux w = 0 with w = mu*dz(q), mu = 0 there: no condition on q
                continue
            elif order == 2 and np.any(points.evaluate(e, v, {**p.data, v: line ** 2}, params, end=end)):
                yield side[1], eq, "second"
            elif size and e is eq.lhs:          # mu*dz(q) = 0 itself: rounding times dz(q). With an integral that is the condition
                yield side[1], eq, "nothing"


def _coupled(e: Any, v: Field, unknowns: frozenset, coord: Any) -> set[str]:
    """The names of the unknowns, beside ``v`` and the lifted taus, that ``e`` holds and that may hold the condition: a free
    radius, a free source, in a steady problem (``coord`` None) any field. Otherwise only an unknown that does not
    vary along ``coord``, for a scalar ``v`` (one number holds no slip in one group only)."""
    free = {u for u in unknowns - {v} if coord is None or (
        not v.tensorsig and not (u.domain is not None and u.domain.has(coord)))}
    return {u.name for a in _terms(e) if not any(isinstance(n, Lift) for n in a.walk()) for u in a.free_fields() & free}


def _closed_elsewhere(problem: Any, v: Field, coord: Any, place: Any) -> bool:
    """Whether a condition on ``v`` holds away from the wall ``place``. A steady problem with all its conditions at one
    degenerate wall is right: the value there chooses one of its smooth solutions (Lane-Emden, f(0) = 1)."""
    for eq in problem.equations:
        e = eq.lhs
        if v in e.free_fields() and not (e.domain is not None and e.domain.has(coord)):
            at = {n.position for n in e.walk() if isinstance(n, Interpolate) and n.coord == coord}
            if at != {place}:
                return True
    return False


def _left(problem: Any, coord: Any, wave: bool) -> list:
    """The left sides of ``problem`` without the integrals over ``coord`` and the traces of the unknowns (:func:`_local`), as
    the waves along the walls feel them with ``wave`` (:func:`_waves`)."""
    fields = [u for u in problem.variables if u.domain is not None and u.domain.has(coord)]
    left = [_local(eq.lhs, fields, coord) for eq in problem.equations]
    for u in fields if wave else ():
        left = [_waves(e, u) for e in left]
    return left


def _way_back(problem: Any, v: Field, coord: Any, smooths: Any, wave: bool = False) -> float:
    """The order at which ``v`` comes back into its own equation through the wall derivatives of other unknowns there.

    An unknown ``w`` with a diffusion of its own that is not zero at the wall is smoother than its sources by two orders
    (``smooths(terms, w)``: one where that diffusion has a simple zero). With ``dz(w)`` in the equation of ``q`` and a term of
    order ``i`` in ``q`` in that of ``w``, ``q`` comes back at order ``i - 1``. Up to 0 this is below the diffusion and the
    drift of ``q``: they decide alone. At 1 it changes the drift (``p`` becomes ``p - c d`` with ``c dz(w)`` and ``d dz(dz(q))``,
    measured). An unknown whose equations do not hold ``q`` is a source. One without such an equation, a pressure, may hold the condition itself: infinite.
    An integral over ``coord`` or a trace of ``v`` or ``w`` is a number: it brings nothing back (:func:`_left`)."""
    fields = [u for u in problem.variables if u.domain is not None and u.domain.has(coord)]
    sigma = getattr(problem, "eigenvalue", None)
    in_time = lambda a: bool(a.time_order()) if sigma is None else sigma in a.free_parameters()  # noqa: E731
    left = _left(problem, coord, wave)

    def own(u: Field) -> Any:
        found = [e for e in left if e.order_in(coord, [u]) >= 2]
        evolving = [e for e in found if any(u in a.free_fields() and in_time(a) for a in _terms(e))]
        found = evolving or found
        return found[0] if len(found) == 1 and found[0].order_in(coord, [u]) == 2 else None

    def without(u: Field) -> bool:
        """Whether the equations that determine ``u``, other than that of ``v``, do not hold ``v``."""
        rest = [eq.lhs.free_fields() | eq.rhs.free_fields() for eq, e in zip(problem.equations, left, strict=True)
                if e is not equation]
        tied, known = {u}, 0
        while len(tied) > known:
            known = len(tied)
            tied |= {f for held in rest if held & tied for f in held & set(problem.variables)}
        return v not in tied

    def back(e: Any, of: Field, gain: float, seen: tuple, least: int) -> float:
        if seen and any(in_time(a) and a.free_fields() & set(fields) - {of} for a in _terms(e)):
            return np.inf                       # dt(q) in the equation of w counts as its diffusion
        out = gain + e.order_in(coord, [v]) if seen and v in e.free_fields() else -np.inf
        for u in fields:
            if u == v or u in seen or u not in e.free_fields() or e.order_in(coord, [u]) < least:
                continue
            if not seen and without(u):
                continue
            its = own(u)
            if its is None:
                return np.inf
            terms = add(*(a for a in _terms(its) if a.order_in(coord, [u]) and not in_time(a)))
            out = max(out, back(its, u, gain + e.order_in(coord, [u]) - smooths(terms, u), (*seen, u), 0))
        return out
    equation = own(v)
    return np.inf if equation is None else back(equation, v, 0, (), 1)


def _alone(problem: Any, v: Field, coord: Any, p: _Piece, upper: bool, params: Mapping, wave: bool) -> bool:
    """Whether the diffusion and the drift of ``v`` decide at this end, whatever the other unknowns do; for the waves along the
    walls with ``wave``."""
    def smooths(terms: Any, u: Field) -> int:
        w = wall_coefficients(terms, u, p.points, upper, frozenset(problem.variables), p.data, params)
        if not w.read or np.any((w.big == 0) | (w.power > 0) | w.zero & ~w.simple):
            return 0
        return 1 if np.any(w.zero) else 2
    return _way_back(problem, v, coord, smooths, wave) <= 0


def _governing(problem: Any, v: Field, coord: Any) -> tuple[Any, Any, Any, str, bool] | str | None:
    """(terms with a wall derivative of ``v``, left minus right; its term in time, 0 in a steady problem; its other
    terms that hold ``v`` alone, None without; the names of the other unknowns that may change the verdict, "" without;
    whether one is a free number, not a field) of the equation of ``v``, without its integrals and traces of ``v``
    (:func:`_local`), or why it is not read."""
    unknowns, sigma = frozenset(problem.variables), getattr(problem, "eigenvalue", None)
    left = [_local(eq.lhs, [v], coord) for eq in problem.equations]     # nothing is left of the conditions
    holding = [e for e in left if e.order_in(coord, [v]) >= 2]
    if problem.kind == "LBVP" and len(holding) != 1:
        return "a steady problem with several equations of its order" if holding else None
    for eq, lhs in zip(problem.equations, left, strict=True):
        terms = list(_terms(lhs))
        mass = [a for a in terms if v in a.free_fields() and (
            a.time_order() if sigma is None else sigma in a.free_parameters())]
        if not mass and problem.kind != "LBVP" or lhs.order_in(coord, [v]) < 2:
            continue
        if lhs.order_in(coord, [v]) > 2:                 # another count of conditions: not read
            return "an equation of order above two"
        free = _coupled(eq.lhs, v, unknowns, None if problem.kind == "LBVP" else coord)
        if free and problem.kind == "LBVP":
            return "a steady equation that holds another unknown"
        alone = lambda a: v in a.free_fields() and not a.free_fields() & (unknowns - {v})  # noqa: E731
        kept = [a for a in terms if a not in mass and a.order_in(coord, [v])]
        rest = [a for a in terms if a not in mass and alone(a) and not a.order_in(coord, [v])]
        fields = {u for u in unknowns - {v} if u.domain is not None and u.domain.has(coord)}      # not the taus
        near = [] if v.tensorsig else list(_terms(_local(lhs, fields, coord)))
        others = () if v.tensorsig else sorted({u.name for a in near for u in fields if a.order_in(coord, [u])} | free)
        for a in _terms(eq.rhs):                # explicit terms count too; advection by an unknown is not read
            if alone(a) and a.is_linear_in([v]):
                a = _local(a, [v], coord)
            order = a.order_in(coord, [v])
            if order and a.is_linear_in([v]) and not a.free_fields() & (unknowns - {v}):
                kept.append(neg(a))
            elif order >= 2:
                return "a diffusion that depends on an unknown"
            elif not order and alone(a) and a.is_linear_in([v]):
                rest.append(neg(a))
        return add(*kept), add(*mass), add(*rest) if rest else None, ", ".join(others), bool(free)
    return None


@dataclass(frozen=True)
class _Piece:
    """One interval of the wall coordinate: its points, the coefficients on them, the positions of its ends as
    the conditions name them, and which ends are walls."""

    points: _Points
    data: Mapping
    ends: tuple[float, float]
    walls: tuple[bool, bool]
    modes: int                  #: modes of the interval of the basis that holds it
    share: float = 1.0          #: its part of that interval
    at: str = ""                #: the values of the parameters read, for the messages


def _finer(points: _Points, data: Mapping) -> tuple[_Points, Mapping]:
    """``points`` and ``data`` on twice as many points, by the interpolant that the discrete problem uses. The check
    differentiates coefficient times ``s`` and ``s^2/2``: of a higher degree than the grid holds, which was read there as a
    wrong value next to the wall for every coefficient that is not resolved (``s^1.5``)."""
    n = 2 * points.x.size
    x = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    fine = {}
    for f, d in data.items():
        d = np.asarray(d)
        axis = len(f.tensorsig) + points.coord.index
        fine[f] = d if d.ndim <= axis or d.shape[axis] == 1 else np.moveaxis(
            C.chebval(x, points.series(d, axis)), -1, axis)
    return _Points(points.coord, x, points.length, points.plain, points.x, domain=points.domain, whole=points.whole), fine


def _flat(plan: Any, basis: Any) -> list[_Piece]:
    """The pieces of a flat domain: one Chebyshev interval, or those of a joined one."""
    from ..reference.evaluate import ReferenceEvaluator
    from ..reference.transforms import grid
    if getattr(basis, "map", None) is not None:
        return []
    joined = isinstance(basis, CompoundChebyshev)
    intervals = list(zip(basis.pieces, basis.offsets, basis.sizes, strict=True)) if joined else [
        (basis.bounds, 0, basis.size)]
    z, axis, out = np.ravel(grid(basis, dealias=False)), basis.coord.index, []
    plain = ReferenceEvaluator(plan.domain)
    whole = lambda e, params: plain.evaluate(e, plan._ncc_data, params)  # noqa: E731
    for k, ((a, b), start, n) in enumerate(intervals):
        part = slice(start, start + n)
        data = {f: np.asarray(d)[(...,) + tuple(part if i == axis and np.shape(d)[len(f.tensorsig) + i] > 1 else slice(None)
                                                for i in range(len(basis.coord.system.coords)))]
                for f, d in plan._ncc_data.items()}
        points, data = _finer(_Points(basis.coord, 2 * (z[part] - a) / (b - a) - 1, b - a, plain, domain=plan.domain, whole=whole),
                              data)
        out.append(_Piece(points, data, (a, b), (k == 0, k == len(intervals) - 1), n))
    return out


def _sampled(plan: Any, basis: Any, sources: Mapping) -> list[_Piece]:
    """The piece of a mapped domain (the physical height, column by column) or of a radius: from one wall to the
    other, or the outer half of a disk or a ball, whose centre is no wall. Coefficients given as functions
    are read there, at some points of each other coordinate; arrays are not."""
    from ..reference.evaluate import on_grid
    low, high = basis.bounds
    mapped = isinstance(basis, TerrainChebyshev)
    hollow = mapped or isinstance(basis, (AnnulusBasis, ShellBasis))
    a, share = (low, 1.0) if hollow else (high / 2, 0.5)
    x = np.cos(np.pi * (np.arange(basis.size) + 0.5) / basis.size)
    coord, grids = basis.coord, []
    for c in coord.system.coords:
        other = next((o for o in plan.domain.bases if o.coord == c), None)
        if c == coord:
            g = a + (high - a) * (1 + x) / 2
        elif isinstance(other, FourierBasis):
            m = min(other.size, FINE_SAMPLES if mapped else _SAMPLES)
            g = other.bounds[0] + other.length * np.arange(m) / m
        else:                                       # a colatitude
            g = np.pi * (np.arange(_SAMPLES) + 0.5) / _SAMPLES
        grids.append(g.reshape([-1 if j == c.index else 1 for j in range(len(coord.system.coords))]))
    length: Any = high - a
    if mapped:
        flat = [g for i, g in enumerate(grids) if i != coord.index]
        bottom, top = (np.asarray(f(*flat)) for f in (basis.terrain.bottom, basis.terrain.top))
        length = top - bottom
        grids[coord.index] = bottom + length * (1 + grids[coord.index]) / 2
    grids = np.broadcast_arrays(*grids)
    shape = grids[0].shape
    data = {}
    for f, d in sources.items():
        if not callable(d) or hasattr(d, "layout"):
            continue
        data[f] = on_grid(d(*grids), f.rank, tuple(cs.dim for cs in f.tensorsig) + shape, f, d)
    points, data = _finer(_Points(coord, x, length, domain=plan.domain), data)
    return [_Piece(points, data, (low, high), (hollow, True), basis.size, share)]


def _without_fluxes(problem: Any) -> Any:
    """``problem`` with an unknown defined by an equation of its own, ``w - mu*dz(q) = 0``, replaced by that definition in
    the other equations: the diffusion or the drift of ``q`` is then read. The definition has at most one derivative along the
    wall coordinate, two on a half line (``w = lap(q)``: the discrete problem is there that of the one equation), and holds ``w`` once, with a factor (a number, a parameter, a given field) and without a derivative; the
    taus and the sources of this equation do not count."""
    variables, sigma = list(problem.variables), getattr(problem, "eigenvalue", None)
    equations = [(eq, eq.lhs, eq.rhs) for eq in problem.equations]

    def definition(lhs: Any, rhs: Any) -> tuple[Any, Any] | None:
        left = frozenset(variables)
        basis = next((b for b in lhs.domain.bases if not isinstance(b, FourierBasis)), None) if lhs.domain else None
        coord = None if basis is None else basis.coord
        if coord is None or lhs.order_in(coord, left) > (2 if isinstance(basis, Laguerre) else 1) or rhs.free_fields() & left:
            return None
        terms = [a for a in _terms(lhs) if a.free_fields() & left and not any(isinstance(n, Lift) for n in a.walk())]
        if any(a.time_order() or not a.is_linear_in(left) or (sigma is not None and sigma in a.free_parameters()) for a in terms):
            return None
        for u in variables:
            of = [list(a.args) if isinstance(a, Mul) else [a] for a in terms if u in a.free_fields()]
            rest = [a for a in terms if u not in a.free_fields()]
            if not of or not rest or u.tensorsig or u.domain is None or not u.domain.has(coord):
                continue
            others = [[a for a in factors if a != u] for factors in of]
            if all(len(a) == len(b) - 1 for a, b in zip(others, of, strict=True)) and not any(
                    a.free_fields() & left for factors in others for a in factors):
                return u, mul(-1, power(add(*(mul(1, *factors) for factors in others)), -1), add(*rest))
        return None
    searching, removed = True, {}
    while searching:
        searching = False
        for k, (written, lhs, rhs) in enumerate(equations):
            found = definition(lhs, rhs)
            if found is not None:
                u, flux = found
                equations = [(e, a.substitute({u: flux}), b.substitute({u: flux})) for j, (e, a, b) in enumerate(equations) if j != k]
                variables.remove(u)
                removed[u] = written
                searching = True
                break
    if len(variables) == len(problem.variables):
        return problem
    return SimpleNamespace(kind=problem.kind, variables=variables, eigenvalue=sigma, removed=removed,
                           equations=[_Reduced(lhs, rhs, str(e), lhs is not e.lhs and lhs != e.lhs, e) for e, lhs, rhs in equations])


@dataclass(frozen=True, eq=False)
class _Reduced:
    """An equation after :func:`_without_fluxes`, shown as the user wrote it."""

    lhs: Any
    rhs: Any
    text: str
    replaced: bool              #: it holds a definition in place of an unknown
    written: Any = None         #: the equation of the user

    def __str__(self) -> str:
        return self.text


def unbounded_piece(plan: Any, basis: Any, low: float, high: float) -> _Piece:
    """The interval ``low`` to ``high`` of a line or a half line, on which the coefficients are the given functions."""
    from ..reference.evaluate import ReferenceEvaluator, on_grid
    from ..reference.transforms import grid
    n, coord = max(basis.size, HALF_LINE_POINTS), basis.coord
    x = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    near, data = low + (high - low) * (1 + x) / 2, {}
    for f, d in plan.params.data.items():
        if not callable(d) or hasattr(d, "layout") or f.domain is None:
            continue
        grids = []
        for c in coord.system.coords:                   # as the plan samples it (DiscretePlan._as_grid)
            b = f.domain.basis(c)
            g = np.zeros(1) if b is None else near if c == coord else np.ravel(grid(b, dealias=False))
            grids.append(g.reshape([-1 if i == c.index else 1 for i in range(len(coord.system.coords))]))
        shape = (*(cs.dim for cs in f.tensorsig), *(g.size for g in grids))
        data[f] = on_grid(call(d, *grids), f.rank, shape, f, d)
    plain = ReferenceEvaluator(plan.domain)
    whole = lambda e, params: plain.evaluate(e, plan._ncc_data, params)  # noqa: E731  (over the whole axis)
    points = _Points(coord, x, high - low, plain, domain=plan.domain, whole=whole)
    return _Piece(points, data, (low, np.inf), (isinstance(basis, Laguerre), False), basis.size)


def _judge_half_line(v: Field, p: _Piece, w: _Wall, eq: Any, mixed: bool, evolves: bool) -> None:
    """Refuse or warn at the wall of a half line, where a value imposed adds no growing mode (module docstring)."""
    ratio = float(np.max(w.ratio.real))
    if np.any(w.lost):
        if not mixed:
            _refuse(v, p, w, False, eq, False, False)
        _doubt(v, p, False, f"where the condition {eq} is imposed", False)
    elif ratio > SAME_FORM:
        error = p.modes ** (ratio - 1)
        warnings.warn(
            f"the diffusion of {_place(v, p, False)} vanishes where a value is imposed: near this wall the solution varies like "
            f"the power {1 - ratio:.2g} of the distance, and the error falls only like N^-{1 - ratio:.2g}. With {p.modes} modes "
            f"expect an error of up to about {error:.1g} times the answer. Two numbers of modes will look converged long before the "
            "answer is. Use a coordinate where the solution is smooth.", CorrectnessWarning, stacklevel=5)
    elif evolves and np.any(w.given):
        _warn_given(v, f"where the condition {eq} is imposed", 5)


def _own_matrices(plan: Any, problem: Any, v: Field, group: Any, coord: Any, condition: Any, key: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(A, M, row) of ``M dv/dt = A v`` with ``row v = 0`` on a half line, the other unknowns zero, in the coefficients of ``v``.
    From the equations as written, as the plan assembles them: an unknown that _without_fluxes replaced is found from the rows of its
    own definition. The product of two coefficients cut at N functions between them has not the rates of the product itself."""
    fam, compiler = plan.layout.zfam, plan._compilers(group)
    sigma, removed = getattr(problem, "eigenvalue", None), getattr(problem, "removed", {})
    written = lambda eq: getattr(eq, "written", None) or eq  # noqa: E731
    place = {id(eq): i for i, eq in enumerate(plan.problem.equations)}
    extra = max(plan._extra_rows)                               # the same for every projected equation of a half line

    def blocks(e: Any, target: str, level: Any, component: tuple) -> tuple[Any, int]:
        """The blocks of one component of ``e``, on the rows the plan keeps, and their level."""
        comp = compiler(0 if level is None else extra)
        if level is not None:
            comp.tau_level = 0
        found = comp.compile(e, target).get(component)
        if found is None:
            return {}, 0
        lam = found.lam or 0
        cut = (lambda b: b) if level is None or found.lam is None else projection(plan.layout, extra, 0, lam).__matmul__
        return {k: cut(b).toarray() for k, b in found.blocks.items()}, lam

    each, n = {(v, key): np.eye(fam.N)}, fam.N
    if removed:                                                 # each[u] v: the coefficients of the unknown u
        names, rows = [(u, ()) for u in removed], []
        for eq in removed.values():
            rows.append(blocks(eq.lhs, "L", plan._projected[place[id(eq)]], ())[0])
        none = np.zeros((n, n))
        left = np.block([[found.get(u, none) for u in names] for found in rows])
        right = np.vstack([found.get((v, key), none) for found in rows])
        each |= dict(zip(names, np.split(-np.linalg.solve(left, right), len(names)), strict=True))

    def total(e: Any, target: str, level: Any, component: tuple = key) -> tuple[np.ndarray, int]:
        found, lam = blocks(e, target, level, component)
        return sum((b @ each[u] for u, b in found.items() if u in each), np.zeros((1, n))), lam

    def is_rate(eq: Any) -> bool:
        return eq.lhs.order_in(coord, [v]) >= 2 and any(v in a.free_fields() and (
            a.time_order() if sigma is None else sigma in a.free_parameters()) for a in _terms(eq.lhs))
    rate = written(next(eq for eq in problem.equations if is_rate(eq)))
    level, known = plan._projected[place[id(rate)]], {u for u, _ in each}
    explicit = [a for a in _terms(rate.rhs) if a.free_fields() & known and not a.free_fields() & (frozenset(plan.variables) - known)
                and a.is_linear_in(known)]                      # explicit terms count too
    A, M = (sla.solve_triangular(fam.conversion_chain(0, lam).toarray(), q) for q, lam in (
        total(rate.lhs, "L", level), total(rate.lhs, "M", level)))
    for a in explicit:
        q, lam = total(a, "L", level)
        A = A - sla.solve_triangular(fam.conversion_chain(0, lam).toarray(), q)
    row = total(written(condition).lhs, "L", None, key if written(condition).lhs.tensorsig else ())[0]
    return -A, M, row


def _false_growth(plan: Any, problem: Any, v: Field, basis: Any, found: tuple, params: Mapping) -> tuple[Any, str, float, float] | str | None:
    """(condition, its kind, rate, limit) when the equation of ``v`` alone, on a half line, has a discrete mode that grows faster than any
    solution can, else None, or why it is not judged. For ``m dt(q) = m0 q'' + m1 q' + c q`` with m0 >= 0, m > 0 and ``q = 0``, ``dy(q) = 0`` or ``q = a dy(q)``,
    a > 0, no solution grows faster than the largest c / m (maximum principle). The rates of the discrete problem are at most
    max <q, A q> / <q, m q>, and with m0' and m1 at the wall

        <q, m0 q'' + m1 q'> = (m0' - m1) q(0)^2 / 2 - m0 q(0) q'(0) + (integrals over the half line) ,

    so a drift that leaves the wall, or a diffusion that grows from it, lets them be positive where the value is free, and so does, with any
    condition, a drift that grows away from the wall: it spreads the solution past the last function. They are computed
    only when that bound is above the limit, for the mean along the walls. No number is chosen: a rate counts when it is above
    the limit by more than its own rounding, N eps |A| / |<left, right>| (N terms in each sum)."""
    terms, mass, rest, *_ = found
    points, coord = unbounded_piece(plan, basis, basis.start, np.nanmax(plan.layout.zfam.grid(False))), basis.coord
    piece, pts, unknowns = points, points.points, frozenset(problem.variables)
    conditions = [(eq, kind) for upper, eq, kind in _imposed(problem, v, piece, params) if not upper]
    if len(conditions) != 1 or conditions[0][1] not in ("value", "slope", "mixed"):
        return None
    eq, kind = conditions[0]
    if any(isinstance(n, (Integrate, Interpolate)) and v in n.free_fields() for e in problem.equations
           if e.lhs.domain is not None and e.lhs.domain.has(coord) for side in (e.lhs, e.rhs) for n in side.walk()) or _local(eq.lhs, [v], coord, traces=False) is not eq.lhs:
        return "an integral or a trace of the unknown: no maximum principle is known"
    every, one, line = _probes(v, piece)
    t = 1 if coord.index == 0 else 0
    pick = lambda a: np.asarray(a)[t] if v.tensorsig else np.asarray(a)  # noqa: E731

    def applied(e: Any, probe: np.ndarray, end: float | None = None) -> np.ndarray:
        at = {} if end is None else {"end": end}
        return pick(pts.evaluate(e, v, {**piece.data, v: probe}, params, unknowns - {v}, **at))
    whole = terms if rest is None else add(terms, rest)
    if kind == "mixed":
        a, b = (applied(eq.lhs, q, -1.0).ravel() for q in (one, line))
        if np.any(a * b > 0):
            return None                                         # q + a dy(q) = 0 makes the solution grow
    s = pts.column((1 + pts.x) / 2)
    ones = np.ones_like(s)
    square = np.stack([ones * 0 if i != t else s ** 2 / 2 for i in range(pts.nd)]) if v.tensorsig else s ** 2 / 2
    c, first, second = (-applied(whole, q) for q in (one, line, square))
    m0, m = second - s * first + s ** 2 / 2 * c, applied(mass, one)
    if any(np.iscomplexobj(q) and np.any(np.imag(q)) for q in (m0, first, c, m)):
        return None                                             # waves
    c, m0, m = (np.real(q) for q in np.broadcast_arrays(c, m0, m))
    sign = np.sign(m.sum())
    c, m0, m = sign * c, sign * m0, sign * m
    if m0.min() < -WALL_ZERO * np.abs(m0).max() or m.min() < 0 or np.any(c[m == 0] > 0):
        return None
    limit = float(np.max(c[m > 0] / m[m > 0])) + 0.0                # not -0
    group = next((g for g in plan.groups if all(q.k == 0 for q in g)), None)
    if group is None:
        return None
    here = copy.copy(plan)
    # with its own caches: a coefficient left in those of the plan would be taken there as already checked
    here.params, here.ncc_reports, here._ncc_floor, here._cache, here._interp = params, {}, {}, {}, {}
    A, M, row = (sign * q for q in _own_matrices(here, problem, v, group, coord, eq, (t,) if v.tensorsig else ()))
    if row.shape != (1, A.shape[0]) or any(np.any(np.imag(q)) for q in (A, M, row)):
        return None
    Z = sla.qr(np.real(row).T)[0][:, 1:]                        # the functions that meet the condition
    A, M = (Z.T @ np.real(q) @ Z for q in (A, M))
    A = A - limit * M
    try:
        sla.cholesky(-(A + A.T))
        return None                                             # the bound itself is below the limit
    except np.linalg.LinAlgError:
        A = np.linalg.solve(M, A)
    w, left, right = sla.eig(A, left=True)
    known = np.abs(np.sum(left.conj() * right, axis=0))
    with np.errstate(divide="ignore"):
        sure = w.real - len(w) * np.finfo(float).eps * np.linalg.norm(A) / known
    k = int(np.argmax(sure))
    return (eq, kind, limit + float(w[k].real), limit) if sure[k] > 0 else None


def judge_growth(plan: Any, problem: Any, params: Mapping | None = None) -> None:
    """Warn where the discrete problem of a half line has a growing mode that is not of the equation (:func:`_false_growth`),
    once the plan has read its taus: their functions are those of the conditions, or a warning was given already. Data that depend on
    time are read at the present value of the time. ``plan._growth_not_judged``: the unknowns left out, and why."""
    plan._growth_not_judged = []
    if problem.kind not in ("IVP", "EVP") or getattr(plan._galerkin, "why", "") is not None or plan._galerkin.cut is not None:
        return
    try:
        problem = _without_fluxes(problem)
    except FAULTS:
        raise
    except Exception:  # noqa: BLE001, S110 -- the equations are then read as written, and judge_wall_values says so
        pass
    values = dict(plan.params if params is None else params)
    sigma = getattr(problem, "eigenvalue", None)
    ones = {} if sigma is None else {sigma.name: 1.0}
    for v in problem.variables:
        basis = next((b for b in v.domain.bases if isinstance(b, Laguerre)), None) if v.domain else None
        found = None if basis is None or len(v.tensorsig) > 1 else _governing(problem, v, basis.coord)
        if not isinstance(found, tuple):
            continue
        names = {q.name for e in (*found[:3], *(eq.lhs for eq in problem.equations if v in eq.lhs.free_fields())) if e is not None
                 for q in e.free_parameters()} - set(ones)
        plan._walls_params = {**(plan._walls_params or {}), **{n: values.get(n) for n in names}}
        if _LATER.get():
            plan._walls_params[""] = "not judged yet"
            continue
        try:
            grows = _false_growth(plan, problem, v, basis, found, {**values, **ones})
        except FAULTS:
            raise
        except Exception as e:  # noqa: BLE001 -- not read (time, a parameter without value): documented
            plan._walls_not_read.append(f"{v.name}, growth: {type(e).__name__}: {e}")
            continue
        if isinstance(grows, str):
            plan._growth_not_judged.append(f"{v.name}: {grows}")
        elif grows is not None:
            _warn_growth(v, *grows, basis.coord, basis.size)


def _warn_growth(v: Field, eq: Any, kind: str, rate: float, limit: float, coord: Any, n: int) -> None:
    far = "the drift or the diffusion grows with the distance and carries the solution past the last functions of the basis"
    cause = far if kind == "value" else f"the condition leaves the value free at a wall that the drift leaves or from which the diffusion grows, or {far}"
    most = f"every solution decays at least at the rate {-limit:.3g}" if limit < 0 else f"no solution grows faster than {limit:.3g}"
    if rate <= 0:
        mode = f"decays only at the rate {-rate:.3g}, where {most}. The run decays too slowly, and the first rate of eigenvalues() is wrong"
    else:                                                       # above a growing solution, only the difference counts
        gain, by = ("Against the solution it", rate - limit) if limit > 0 else ("It", rate)
        mode = (f"grows at the rate {rate:.3g}, where {most}. {gain} becomes ten times larger in a time {np.log(10) / by:.2g}: a much shorter "
                "run is not concerned, a longer one is lost")
    warnings.warn(
        f"with the condition {eq} at the wall of the half line {coord.name}, the discrete problem of {v.name} with {n} modes has a mode "
        f"that {mode}. The cause: {cause}. Use a finite interval, {coord.name}=cn.walls(0, L), with the same condition at the wall, and "
        "compare two lengths L and, for each, two resolutions.",
        CorrectnessWarning, stacklevel=5)


def judge_again(plan: Any, params: Mapping | None = None) -> None:
    """The verdict for the present ``plan.params`` (or ``params``, the point of a pencil), when a parameter that it
    reads changed since the last one. A point with complex values is not a problem to judge, nor are the parameters
    of a plan built under :func:`not_judged`: samples of a pencil, that only its caller judges."""
    if params is None and getattr(plan, "_walls_later", False):
        return
    seen, now = getattr(plan, "_walls_params", None), plan.params if params is None else params
    if seen is None or all(now.get(k) == v for k, v in seen.items()) or any(np.iscomplex(q) for q in now.values()):
        return
    try:
        judge_wall_values(plan, plan.problem, getattr(plan, "_ncc_src", None), now)
        if hasattr(plan, "_galerkin"):
            judge_growth(plan, plan.problem, now)
    except BoundaryConditionError:
        plan._walls_params = {"": "refused"}            # and refused at the next call too
        raise


def judge_wall_values(plan: Any, problem: Any, sources: Mapping | None = None, params: Mapping | None = None) -> None:
    """Refuse or warn (module docstring). ``sources``: the coefficients as given, read on a mapped or a curved
    domain; ``params``: other values than those of the plan."""
    plan._walls_not_read = []               # why an equation was not judged: the check itself says nothing
    plan._walls_params = None               # the parameters read, with their values (judge_again)
    if _LATER.get():
        plan._walls_later = True
    if problem.kind not in ("IVP", "EVP", "LBVP"):
        return
    try:
        problem = _without_fluxes(problem)
    except FAULTS:
        raise
    except Exception as e:  # noqa: BLE001 -- the equations are then read as written
        plan._walls_not_read.append(f"the fluxes: {type(e).__name__}: {e}")
    values = dict(plan.params if params is None else params)
    sigma = getattr(problem, "eigenvalue", None)
    ones = {} if sigma is None else {sigma.name: 1.0}
    from ..reference.evaluate import FieldData
    unknowns, evolves = frozenset(problem.variables), problem.kind != "LBVP"
    given = sources or getattr(plan, "_ncc_src", {})

    def equations() -> Iterator[tuple[Field, Any, tuple, bool]]:
        """The unknowns with a wall, their equation, and whether it is the one of the waves along the walls: these come once
        more when an integral along the walls counts, in this equation or in that of an unknown that may change the verdict."""
        for v in problem.variables:
            basis = next((b for b in v.domain.bases if type(b) is Chebyshev or isinstance(
                b, (CompoundChebyshev, Laguerre, TerrainChebyshev, _Radial, _SphericalRadial))), None) if v.domain else None
            if basis is None or len(v.tensorsig) > 1:
                continue
            found = _governing(problem, v, basis.coord)
            if isinstance(found, tuple) and isinstance(basis, Laguerre) and (found[3] or found[4]):
                found = "a half line whose equation holds another unknown"
            if isinstance(found, str):
                plan._walls_not_read.append(f"{v.name}: {found}")
            if found is None or isinstance(found, str):
                continue
            yield v, basis, found, False
            terms, mass, rest, others, free = found
            waves, moving = _waves(terms, v), _waves(mass, v)
            differ = waves is not terms or moving is not mass or bool(others) and any(
                _waves(e, u) is not e for e in _left(problem, basis.coord, False) for u in problem.variables)
            if differ and not (evolves and moving.is_zero()):
                yield v, basis, (waves, moving, rest if rest is None else _waves(rest, v), others, free), True
    for v, basis, found, wave in equations():
        half = isinstance(basis, Laguerre)
        if not (_varies(found[0], basis.coord, unknowns) or any(
                evolves and not half and a.order_in(basis.coord, [v]) == 1 for a in _terms(found[0]))):
            continue
        if not evolves and any(isinstance(given.get(f), FieldData) for f in found[0].free_fields()):
            continue                            # a step of a nonlinear solve, the coefficient is its last iterate
        terms, mass, rest, others, free = found
        held = [terms, *(eq.lhs for eq in problem.equations if not (
            eq.lhs.domain is not None and eq.lhs.domain.has(basis.coord)))]
        used = [e for e in (*held, mass, rest, *([eq.lhs for eq in problem.equations] if others else [])) if e is not None]
        names = {q.name for e in used for q in e.free_parameters()} - set(ones)
        plan._walls_params = {**(plan._walls_params or {}), **{n: values.get(n) for n in names}}
        if _LATER.get():
            plan._walls_params[""] = "not judged yet"
            continue
        varies = _varies(mass, basis.coord, unknowns)
        at = {**values, **ones}
        try:
            pieces = ([unbounded_piece(plan, basis, basis.start, basis.start + basis.scale)] if half else
                      _flat(plan, basis) if type(basis) is Chebyshev or isinstance(basis, CompoundChebyshev)
                      else _sampled(plan, basis, {f: d for f, d in (sources or {}).items()
                                                 if any(f in e.free_fields() for e in used)}))
            told = ", ".join(f"{n} = {values[n]:.6g}" for n in sorted(names) if n[:1] != "_" and isinstance(values.get(n), (int, float)))
            pieces = [replace(p, at=told) for p in pieces]
            read = [tuple(wall_coefficients(terms, v, p.points, upper, unknowns, p.data, at, mass if varies else None,
                                            rest, varies or not evolves, p.modes ** 2 * p.share)
                          for upper in (False, True)) for p in pieces]
            imposed = [(p, w, upper, eq, kind) for p, w in zip(pieces, read, strict=True)
                       for upper, eq, kind in _imposed(problem, v, p, at)]
            sure = {(id(p), upper): not others or not free and _alone(problem, v, basis.coord, p, upper, at, wave)
                    for p in pieces for upper in (False, True)}
        except FAULTS:
            raise
        except Exception as e:  # noqa: BLE001 -- not read (time, a parameter without value): documented
            plan._walls_not_read.append(f"{v.name}: {type(e).__name__}: {e}")
            continue
        if not all(w.read for pair in read for w in pair):
            continue
        if half:
            for p, w, _, eq, kind in imposed:
                if kind not in ("slope", "second"):
                    _judge_half_line(v, p, w[False], eq, kind != "value", evolves)
            continue
        outer = [w for p, pair in zip(pieces, read, strict=True)
                 for w, is_wall in zip(pair, p.walls, strict=True) if is_wall]
        both = len(outer) == 2 and all(np.any(w.lost) for w in outer)
        for p, pair, upper, eq, kind in imposed:
            w, where = pair[upper], f"where the condition {eq} is imposed"
            if not evolves and len(outer) == 2 and not _closed_elsewhere(problem, v, basis.coord, p.ends[upper]):
                continue
            if kind == "nothing":
                if np.any(w.zero):
                    _nothing(v, p, upper, eq)
                continue
            modes = ENTRY_MODES * (1.0 if sure[id(p), upper] else ENTRY_DOUBT)
            enters = (kind == "value" and evolves and isinstance(basis, (_Radial, _SphericalRadial))
                      and bool(np.any(w.entry(p.modes ** 2 * p.share, modes))))
            if not sure[id(p), upper]:
                if np.any(w.free if kind == "second" else w.carried() | w.idle(FREE_VALUE) if kind == "slope" else w.lost | w.unreached | w.rough):
                    _undecided(v, p, w, upper, where, others)
                elif enters:
                    _entry(v, p, w, upper, modes, others)
                continue
            if kind == "second":
                if np.any(w.free):
                    _free(v, p, upper, eq, evolves and bool(np.any(w.free_grows)))
                continue
            if kind == "slope":
                if not evolves and np.any(w.free):
                    _free(v, p, upper, eq, False)
                if evolves and np.any(w.carried()):
                    _carried(v, p, w, upper, eq)
                if evolves and np.any(w.idle(FREE_VALUE)):
                    _idle(v, p, upper, eq, bool(np.any(w.idle(FREE_GROWTH))))
                continue
            if kind == "value":
                _refuse(v, p, w, upper, eq, both, evolves)
                _slow(v, p, w, upper)
                if enters:
                    _entry(v, p, w, upper, modes)
            elif np.any(w.lost | w.unreached | w.idle(FREE_MIXED)):
                _doubt(v, p, upper, where, evolves)
            if np.any(w.rough):
                _rough(v, p, w, upper, evolves)
                continue
            if evolves:
                _warn(v, p, w, upper, where, True)
        for p, pair in zip(pieces, read, strict=True) if evolves else ():
            for w, is_wall, upper in zip(pair, p.walls, (False, True), strict=True):
                if not is_wall and sure[id(p), upper]:
                    _warn(v, p, w, upper, "at an interface, where the value is continuous", False)


def _place(v: Field, p: _Piece, upper: bool) -> str:
    coord = p.points.coord.name
    if isinstance(p.points.length, np.ndarray):
        place = f"{v.name} at the {'top' if upper else 'bottom'} surface"
    else:
        place = f"{v.name} at {coord} = {p.ends[upper]:g}"
    return place + (f" with {p.at}" if p.at else "")


def _refuse(v: Field, p: _Piece, w: _Wall, upper: bool, eq: Any, both: bool, evolves: bool) -> None:
    """The error of a condition that the equation cannot hold. ``both``: no value holds at either wall."""
    if np.any(w.unreached):
        power = 1 - float(np.max(w.ratio.real))
        raise BoundaryConditionError(
            f"the condition on the value of {_place(v, p, upper)} cannot be represented here: the diffusion of {v.name} "
            "vanishes there",
            where=str(eq),
            why=f"the equation holds this value, but with a solution that varies like the power {power:.2g} of the distance "
                "to the wall. The polynomials of this discretisation do not reach it: they give the solution of another "
                "problem" + (", or modes that grow and that the equation does not have" if evolves else ""),
            fix="write the equation in a coordinate where the solution is smooth (for the power 1/2, x = 2*sqrt(distance) "
                f"turns z*dz(dz({v.name})) + 0.5*dz({v.name}) into dx(dx({v.name}))), or give the coefficient a value above "
                f"zero at the wall. d{p.points.coord.name}({v.name}) = 0 there is another problem: the one of the smooth "
                "solution")
    if not np.any(w.lost):
        return
    z, carried = p.points.coord.name, bool(np.any(w.carried()))
    # on a mapped domain the second derivative along the height was measured with a strong drift only
    second = " ".join(_second(v, p)) if evolves and np.all(np.isfinite(p.ends)) and (
        carried or not isinstance(p.points.length, np.ndarray)) else ""
    raise BoundaryConditionError(
        f"the condition on the value of {_place(v, p, upper)} cannot be imposed: the diffusion of {v.name} "
        "vanishes there",
        where=str(eq),
        why="near this wall the equation has no solution of finite dissipation that takes a given value: the "
            "answer would be wrong at every resolution"
            + (", with modes that grow and that the equation does not have" if evolves else ""),
        fix=(second + ("" if carried else f" (d{z}({v.name}) = 0 gives the same solution, with an error that falls only like "
                                           "1/N^2)") if second else
             f"impose a zero derivative, d{z}({v.name}) = 0, at this wall (right with an error that falls like 1/N^2)")
            + ", or " + ("give the coefficient a value above zero at the wall" if np.any(np.isinf(p.ends[1])) else _above())
            + (f". The diffusion of {v.name} vanishes at both walls: write {'this condition' if second else 'the zero derivative'} at "
               + ("both" if evolves else f"one, and the integral condition integ({v.name}) = 0 in place of the "
                  "other: nothing else fixes the level (the source must then have a zero mean)") if both else ""))


def _second(v: Field, p: _Piece) -> tuple[str, ...]:
    """The advice of a condition that changes nothing: a zero second derivative, or a zero Laplacian on a curved domain, where the
    library has no trace of a second radial derivative (() for a vector there)."""
    z = p.points.coord.name
    if getattr(p.points.coord.system, "curvilinear", False):
        return () if v.tensorsig else (f"impose lap({v.name}) = 0 at this wall: the equation needs no condition there, and this one "
                                       "leaves its solution as it is",)
    return (f"impose a zero second derivative, d{z}(d{z}({v.name})) = 0, at this wall: the equation needs no condition "
            "there, and this one leaves its solution as it is",)


def _above() -> str:
    """The advice of a coefficient above zero, with the modes for its layer (:data:`LAYER_MODES`)."""
    return ("give the coefficient a value d above zero at the wall, large enough for the grid: N^2 d / (b L) at least "
            f"{LAYER_MODES:.2g}, with b the drift that leaves (the coefficient of the first derivative there) and L the distance "
            "between the walls (this moves the solution too: compare two values of d)")


def _carried(v: Field, p: _Piece, w: _Wall, upper: bool, eq: Any) -> None:
    """The error, or the warning, of a condition on the derivative where a strong drift leaves the domain."""
    ways = [*_second(v, p), _above()]
    if np.any(w.carried(away=True)):
        raise BoundaryConditionError(
            f"the condition on the derivative of {_place(v, p, upper)} cannot be imposed: the diffusion of {v.name} vanishes "
            "there and the drift carries it out of the domain",
            where=str(eq),
            why="the equation itself gives the solution at this wall. With this condition the discrete problem has modes that "
                "grow like N^2 and that the equation does not have: more modes make it worse",
            fix=", or ".join(ways))
    what = (f"the diffusion of {_place(v, p, upper)} " + ("vanishes" if np.any(w.carried() & w.zero) else "is small")
            + f" where the condition {eq} is imposed, and the drift carries {v.name} out of the domain there")
    how = ("the answer may be right, or have modes that grow and that the equation does not have. To tell, run a second number "
           "of modes: a right answer stays, the rate of such a mode changes")
    wall = w.carried() & ~w.zero & (w.m0 * np.sign(w.big) > 0)
    if np.any(wall):
        layer = float(np.min(np.where(wall, w.m0 / np.where(wall, w.m1, 1.0), np.inf)))
        enough = int(np.ceil((LAYER_MODES / (p.share * layer)) ** 0.5))
        how = f"{p.modes} modes do not resolve the layer that this makes: " + how
        ways = [f"raise N there to about {enough}", _above()]
    warnings.warn(f"{what}. {how[0].upper() + how[1:]}. To cure it, " + ", or ".join(ways) + ".", CorrectnessWarning, stacklevel=5)


def _nothing(v: Field, p: _Piece, upper: bool, eq: Any) -> None:
    """The warning of ``mu*dz(q) = 0`` with ``mu`` zero at the wall: what is left of it is rounding."""
    z = p.points.coord.name
    warnings.warn(
        f"the diffusion of {_place(v, p, upper)} vanishes there, and so does the coefficient of the condition {eq}: it is met by "
        "every smooth solution, and in the discrete problem only its rounding is left, which can give modes that grow and that the "
        f"equation does not have. Write the condition without this coefficient, d{z}({v.name}) = 0.", CorrectnessWarning, stacklevel=5)


def _curved(p: _Piece) -> str:
    """What the advice to give the value needs beside it at a curved wall (:meth:`_Wall.entry`)."""
    return ("; at a curved wall a strong drift that enters also needs a coefficient above zero there"
            if getattr(p.points.coord.system, "curvilinear", False) else "")


def _idle(v: Field, p: _Piece, upper: bool, eq: Any, grows: bool) -> None:
    """The error, or the warning where nothing ``grows``, of a condition on the derivative that the equation already gives."""
    what = (f"the diffusion of {_place(v, p, upper)} and the coefficient of its time derivative vanish where the condition "
            f"{eq} is imposed: the equation itself gives a zero derivative there")
    if not grows:
        warnings.warn(what + f", so the condition fixes nothing, and the drift that enters leaves the value of {v.name} free. "
                      "The answer is at best one solution among others, the smooth one, and modes that grow are possible. Give "
                      "the value at this wall" + _curved(p) + ".", CorrectnessWarning, stacklevel=5)
        return
    raise BoundaryConditionError(
        f"the condition on the derivative of {_place(v, p, upper)} fixes nothing", where=str(eq),
        why=what + f". The drift that enters needs the value of {v.name}, which stays free, and the discrete problem has modes "
            "that grow for this reason alone",
        fix=f"give the value of {v.name} at this wall" + _curved(p))


def _free(v: Field, p: _Piece, upper: bool, eq: Any, grows: bool) -> None:
    """The error, or the warning where nothing ``grows``, of a second derivative alone where the drift enters."""
    what = (f"the diffusion of {_place(v, p, upper)} vanishes and the drift enters the domain: the equation needs the value of "
            f"{v.name}, which this condition leaves free")
    if not grows:
        warnings.warn(f"{what} ({eq} is not enough). The answer is one solution among others, the smooth one. Give the value at "
                      "this wall" + _curved(p) + ".", CorrectnessWarning, stacklevel=5)
        return
    raise BoundaryConditionError(
        f"the condition on the second derivative of {_place(v, p, upper)} is not enough", where=str(eq),
        why=what + ", and the discrete problem has modes that grow for this reason alone",
        fix=f"give the value of {v.name} at this wall" + _curved(p))


def _entry(v: Field, p: _Piece, w: _Wall, upper: bool, modes: float, others: str = "") -> None:
    """The warning of a value at a curved wall where the drift enters and the diffusion is zero or too small, with ``modes`` the
    limit on N^2 d / (b L). ``others``: the unknowns that may change that drift, which was read without them."""
    n2 = p.modes ** 2 * p.share
    here, m0, m1, none = np.broadcast_arrays(w.entry(n2, modes), w.m0, w.m1, w.zero)
    drift, held = np.abs(np.atleast_1d(m1)[np.atleast_1d(here)]), np.abs(np.atleast_1d(m0)[np.atleast_1d(here)])
    zero = bool(np.any(none & here))
    # a tenth more than the limit: the figure is read, and written, with two digits
    least = 1.1 * modes * float(np.max(drift)) * p.points.length ** 2 / n2
    more = "More modes never cure this, they make it worse. Give" if zero else (
        f"Raise N there to at least {int(np.ceil((modes * float(np.max(drift / held)) / p.share) ** 0.5))}, where this warning stops, "
        "or give")
    warnings.warn(
        f"the diffusion of {_place(v, p, upper)} {'vanishes' if zero else 'is small'} where a value is imposed and the drift enters: at a "
        "curved wall the discrete problem may then have modes that grow and that the equation does not have. "
        f"{more} the coefficient a value of at least {least:.2g} at the wall. This moves the solution too, in proportion to that value, "
        "which falls like 1/N^2: compare two of them. A run may be right with an implicit step; the rates are not."
        + (f" The equation also holds {others}, which may change the drift: this was read without it." if others else ""),
        CorrectnessWarning, stacklevel=5)


def _undecided(v: Field, p: _Piece, w: _Wall, upper: bool, what: str, others: str) -> None:
    """The warning where another unknown may change the verdict."""
    zero = bool(np.any(w.zero | w.rough))
    warnings.warn(
        f"the diffusion of {_place(v, p, upper)} {'vanishes' if zero else 'is small'} {what}, and its equation also holds {others}: whether the "
        "condition can hold there depends on both, and this was not decided. If it cannot, the answer is wrong, and in time "
        "modes grow like N^2 that the equations do not have: more modes make it worse. Compare the largest rate for two "
        f"numbers of modes, or give the coefficient a {'value above zero' if zero else 'larger value'} at the wall.", CorrectnessWarning, stacklevel=4)


def _slow(v: Field, p: _Piece, w: _Wall, upper: bool) -> None:
    """The warning of a value that is held, by a solution that is no polynomial at the wall."""
    error = float(np.max(w.slow_error(p.modes ** 2 * p.share)))
    if not error:
        return
    said = "as large as the answer itself" if error > LARGE_ERROR else f"of about {error:.1g} times the answer"
    warnings.warn(
        f"the diffusion of {_place(v, p, upper)} vanishes where a value is imposed: near this wall the solution is not smooth, "
        f"and polynomials reach it slowly. With {p.modes} modes expect an error {said} (a rough figure, measured on a steady "
        "diffusion; a rate of decay is closer). Two numbers of modes will look converged long before the answer is. Use a "
        "coordinate where the solution is smooth.", CorrectnessWarning, stacklevel=5)


def _rough(v: Field, p: _Piece, w: _Wall, upper: bool, evolves: bool) -> None:
    """The warning of a coefficient that goes to zero like a power of the distance that is no integer."""
    warnings.warn(
        f"the diffusion of {_place(v, p, upper)}, where a condition holds its value, goes to zero like the power "
        f"{float(np.max(w.power)):.3g} of the distance to the wall. This is not smooth, and more modes do not help: "
        + ("modes that grow and that the equation does not have are possible" if evolves else "the answer may be wrong")
        + ". Give the coefficient a value above zero at the wall, or use a coordinate where it is smooth.",
        CorrectnessWarning, stacklevel=5)


def _doubt(v: Field, p: _Piece, upper: bool, what: str, evolves: bool) -> None:
    """The warning of a zero coefficient where no value alone is imposed: an interface, a mixed condition."""
    warnings.warn(
        f"the diffusion of {_place(v, p, upper)} vanishes {what}: "
        + ("the discrete problem may have modes that grow and that the equation does not have"
           if evolves else "the equation may have no solution that meets it")
        + ". Compare two numbers of modes.", CorrectnessWarning, stacklevel=5)


def _warn_given(v: Field, what: str, level: int) -> None:
    """The warning of a wall where the equation gives the value itself."""
    warnings.warn(
        f"the diffusion of {v.name} and its first derivative vanish {what}: the equation itself gives the value "
        "at this wall. The condition holds only if the initial state and the sources agree with it at the wall; "
        "otherwise the solution near the wall is not that of the equation.", CorrectnessWarning, stacklevel=level)


def _warn(v: Field, p: _Piece, w: _Wall, upper: bool, what: str, given: bool) -> None:
    """The warnings of one end of a piece. ``given``: say also where the equation gives the wall value."""
    if given and np.any(w.given):
        _warn_given(v, what, 5)
    if not p.walls[upper] and np.any(w.zero | w.rough):
        _doubt(v, p, upper, what, True)
        return
    # at a wall a power that is not rough did not grow, and no number of modes resolves it
    thin = w.resolved(p.modes)
    least = p.share * float(np.min(np.where(w.power > 0, np.inf, thin) if p.walls[upper] else thin))
    if least < UNRESOLVED_WALL:
        enough = int(np.ceil(p.modes * (UNRESOLVED_WALL / least) ** 0.5))
        warnings.warn(
            f"the diffusion of {_place(v, p, upper)} is small but not zero {what}, and {p.modes} modes do not resolve "
            f"the layer that this makes: N^2 d / L = {least:.2g}, with d the distance over which the coefficient doubles "
            "and L the distance between the walls (the length of the piece). A mode that the equation does not have can "
            f"grow: raise N there to at least {enough}, where this warning stops, or give the coefficient a larger value "
            "at the wall.", CorrectnessWarning, stacklevel=4)
