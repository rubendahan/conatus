"""Interface conditions of a compound interval (``cn.walls(a, c, b)``) where a coefficient of the
equations is discontinuous at an interface.

Without a jump, an unknown ``f`` of order ``q`` along the wall coordinate is continuous at each
interface with its derivatives up to ``q - 1`` (:func:`conatus.model.taus._interface_conditions`).
With a coefficient ``k`` that jumps there, that rule is wrong: ``dx(k*dx(u)) = 0`` with
``k = 1 | K`` has the weak solution with ``u`` and the flux ``k*dx(u)`` continuous
(``u(0) = K/(K+1)`` on [-1, 1] with ``u(-1) = 0``, ``u(1) = 1``), while continuity of ``dx(u)``
gave ``u(0) = 1/2`` with a zero residual.

**What jumps** is measured on values, never read off the spelling (:class:`_Coefficients`). A
coefficient is a largest part of the equation without unknowns, the factors of one product taken
together: a given, ``K(s)`` with a user function, ``11 + 9*sign(s)``, ``1/r``, ``k1*k2``. It is
evaluated on a small window on each side of the interface and the two one-sided limits are
compared with its size in those windows. Under derivatives, the limits of its derivatives count
too (a kink under two derivatives). A derivative of another unknown that a flux condition leaves
discontinuous, and an unknown without conditions that an algebraic equation ties to a jumping
coefficient, jump as well: a system is treated as a whole (:func:`interface_rules`).

The rule used here, for the equation that receives the conditions of ``f``:

* peel the divergence form: ``E = dx(H_1) + R_1``, ``H_1 = dx(H_2) + R_2``, ... as long as a
  derivative along the wall coordinate acts on an expression that jumps
  (``p`` levels; ``dx(...)`` times factors constant along the wall, and ``lap``/``div`` of a
  Cartesian geometry written with ``dx``);
* ``H_p`` has order ``r = q - p`` in ``f``; every remainder ``R_j`` has order ``<= r`` and holds no
  derivative of a jump (it is then a bounded function);
* the conditions are: ``f`` and its derivatives up to ``r - 1`` continuous, and the fluxes
  ``H_1, ..., H_p`` continuous (q conditions, as before). This is the weak form of the equation:
  ``dx(H_1) = rhs - R_1`` is bounded, so ``H_1`` is continuous, and so on inwards. It holds for a
  continuous coefficient too, so a jump seen where there is none costs nothing in this form.

Refused with a :class:`~conatus.errors.BoundaryConditionError` naming the coefficient and the
interface: a derivative of a jump outside that structure (``dx(k)*dx(u)``), and a
discontinuous coefficient on the highest derivative of an equation not in divergence form
(``k*dx(dx(u))``: the intended flux is not known). A refusal needs a jump confirmed in the limit
(:data:`JUMP_RTOL` on two windows of very different width). Coefficients that are continuous at
every interface leave the conditions exactly as before (same expressions, same order)."""
from __future__ import annotations

from math import factorial
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..errors import (BoundaryConditionError, ConatusError, CorrectnessWarning, DefaultChoiceWarning,
                      OptionError, UnsupportedError, require_finite, warn_user)
from ..ir import (Add, Chebyshev, Divergence, Domain, Field, Gradient, Mul, TimeDerivative, add,
                  diff, mul, neg)
from ..ir.expr_algebra import UnaryFunction, is_user_function
from ..ir.expr_calculus import Curl, Differentiate, Laplacian
from ..tolerances import NCC_TAIL_TOL

#: Relative size of the difference of the one-sided values of a given at an interface above which
#: it is discontinuous there (values and, where the equation differentiates it, derivatives).
#: The one-sided values are those of the Chebyshev interpolant of each piece at its resolution (the
#: representation the solver uses); a continuous given represented to NCC_TAIL_TOL = 1e-8 differs
#: by far less, a jump of a coefficient by far more. Declared in tolerances.DECLARED.
JUMP_RTOL = 1e-6

#: Relative difference of the one-sided limits of an evaluated coefficient (measured on a window
#: next to the interface, against its size there) above which the flux form is used. Rounding is
#: about 1e-14; the flux form is also right for a continuous coefficient, so this can be small.
LIMIT_RTOL = 1e-10

#: Points of a window, and its width: the distance from the interface to the nearest grid node
#: (what the solver cannot see inside is a jump for it).
WINDOW_POINTS = 10

#: Windows for the derivatives of a coefficient: this fraction of the shorter piece, then halved
#: down to the nearest grid node. The rounding error of a derivative grows as the window shrinks,
#: the truncation error decreases: the two narrowest windows with a rounding error
#: ``NOISE_MARGIN`` times below the threshold are used, and must show the same jump.
DERIVATIVE_WINDOW = 0.5
NOISE_MARGIN = 10.0

#: Width of the second window relative to the first: a refusal needs the jump on both (a steep but
#: continuous coefficient closes up, a jump does not).
LIMIT_SHRINK = 1e-4

#: Fraction of the difference that must be left on the second window for a refusal.
LIMIT_KEPT = 0.5

#: A change of a coefficient between the interface and the nearest grid node is a jump for the grid
#: when more than LIMIT_KEPT of it happens within this fraction of the distance of that node. (A
#: function that varies there like the root of the distance keeps 0.18 of its change.)
BESIDE_WIDTH = 1 / 32
_BESIDE = "nearer to the interface than the first grid node"

#: A difference of the two sides of data given on the grid is taken for truncation error up to this
#: factor times the sum of the last quarter of the coefficients. The interpolation error is twice the
#: sum of the lost coefficients, and the last quarter bounds that sum when they decrease
#: geometrically; not with noise, rounded data or an algebraic decrease (x*log|x|). The data are
#: judged at every point of the other coordinates and one is enough: with 2, noise of 1e-3 on 128
#: columns was refused in 40 of 40 continuous data sets, with 6 rounded data in 4 of 240, with 10
#: none. What this lets through is warned (InterfaceCheck), not silent.
TRUNCATION_FACTOR = 10.0

#: Smallest width of a window in units of the spacing of floating-point numbers at the interface.
WINDOW_ULPS = 1e4

#: Times at which a coefficient that depends on the time t is evaluated.
TIME_SAMPLES = (0.0, 0.7310585786, 2.3978952728)

#: The flux form is chosen when the coefficient jumps at the values of its parameters or at
#: a*p + b*(1 + c*i), i the rank of the parameter: a compiled problem serves other values (a
#: continuation), 1 + p*K(s) has no jump at p = 0, and the flux form is right for a continuous
#: coefficient too. Refusals are judged at the values used only, and again when they change
#: (:class:`InterfaceCheck`).
OTHER_VALUE = (1.3734, 0.7319, 0.6173)

_DOC = "docs/site/guide/compound_intervals.md"


class _NotExpandable(Exception):
    pass


class _JumpsElsewhere(Exception):
    """A form is refused, and a coefficient jumps at :data:`OTHER_VALUE` only."""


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
    from ..reference.evaluate import stacked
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
    v = stacked(data(*grids))
    shape = np.broadcast_shapes(v.shape, tuple(len(np.ravel(g)) for g in grids))
    require_finite(v, f"the data on {coord.name} = {a:g} to {b:g}",
                   cause="the function is not defined at some point (e.g. a logarithm or a division by zero)")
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
                    txt = f"{what} = {_two_sides(lo[s], hi[s])}"
                else:
                    txt = f"{what} jumps by up to {float(np.max(d)):.3g}"
                out[g] = txt
                break
    return out


def _num(v: Any) -> str:
    v = complex(np.ravel(v)[0])
    return f"{v.real:.6g}" if v.imag == 0 else f"{v:.6g}"


def _two_sides(lo: Any, hi: Any) -> str:
    """The two one-sided values, with their difference when it is below the digits printed."""
    a, b = _num(lo), _num(hi)
    jump = f", a jump of {_num(np.ravel(hi)[0] - np.ravel(lo)[0])}" if a == b else ""
    return f"{a} below, {b} above{jump}"


# ------------------------------------------------------------------------------------------------
# one-sided limits of evaluated coefficients
# ------------------------------------------------------------------------------------------------

def _own_order(e: Any, coord: Any) -> int:
    """Number of derivatives along ``coord`` that the node itself applies to its operand."""
    if isinstance(e, Differentiate):
        return 1 if e.coord == coord else 0
    if isinstance(e, Laplacian):
        return 2 if coord.system == e.coordsys else 0
    if isinstance(e, (Gradient, Divergence, Curl)):
        return 1 if coord.system == e.coordsys else 0
    return 0


class _Coefficients:
    """What jumps at one interface ``cpos``: every part of an expression without unknowns is
    evaluated on both sides (:meth:`verdict`), and ``jumping`` = {unknown: m} names the unknowns
    whose derivatives of order >= m jump there. ``strict``: only a jump confirmed in the limit.
    ``values``: values of parameters by name, before those declared; ``other``: a jump at
    :data:`OTHER_VALUE` counts too (``sampled``: one was found there)."""

    def __init__(self, comp: Any, coord: Any, cpos: float, V: Any, values: Any = None,
                 other: bool = True, windows: dict | None = None) -> None:
        self.values, self.other, self.sampled = dict(values or {}), other, False
        self.comp, self.coord, self.cpos, self.V = comp, coord, cpos, V
        basis = comp.bases[coord.name]
        j = list(basis.interfaces).index(cpos)
        self.wall_axis = list(comp.coordsys.coords).index(coord)
        self.sides = []                            # (sign, length, nearest node) below, above
        for sign, (a, b), n in ((-1, basis.pieces[j], basis.sizes[j]),
                                (+1, basis.pieces[j + 1], basis.sizes[j + 1])):
            self.sides.append((sign, b - a, (b - a) * np.sin(np.pi / (4 * n)) ** 2))
        self.L = min(s[1] for s in self.sides)
        self.rounding = 1.0                        # of the values of a coefficient, in eps
        self.jumping: dict = {}
        self._memo: dict = {}
        self._windows: dict = {} if windows is None else windows

    def not_judged(self, what: str, err: Exception) -> None:
        """Said in ``explain()``: a jump that could not be looked for, and why."""
        text = (f"interface {self.coord.name} = {self.cpos:g}: no jump looked for in {what} "
                f"({type(err).__name__}: {(str(err).splitlines() or [''])[0][:160]})")
        if text not in self.comp.notes:
            self.comp.notes.append(text)

    def parameters(self) -> set:
        """Names of the parameters of every coefficient judged so far."""
        return {p.name for e, *_ in self._memo for p in e.free_parameters()}

    # evaluation -----------------------------------------------------------------------------
    def _sample(self, e: Any, lo: float, hi: float, params: dict) -> tuple | None:
        """The points of the window (lo, hi) along the wall and the values of ``e`` there (first
        axis; second: components and other coordinates); None when ``e`` is constant along it."""
        from ..reference.evaluate import ReferenceEvaluator
        if (lo, hi) not in self._windows:
            window = Chebyshev(self.coord, WINDOW_POINTS, (lo, hi), dealias=1)
            self._windows[lo, hi] = ReferenceEvaluator(Domain(self.comp.coordsys, [
                window if c == self.coord else self.comp.bases[c.name]
                for c in self.comp.coordsys.coords]))
        ev = self._windows[lo, hi]
        grids = [ev.grid(c) for c in self.comp.coordsys.coords]
        data = {}
        for f in e.free_fields():
            v = self.comp.ncc[f](*grids)
            if f.rank:
                shape = np.broadcast_shapes(*(g.shape for g in grids))
                v = np.stack([np.broadcast_to(np.asarray(c), shape) for c in v])
            data[f] = v
        with np.errstate(all="ignore"):
            v = np.asarray(ev.evaluate(e, data, {**self.values, **params}))
        axis = e.rank + self.wall_axis
        if v.ndim <= axis or v.shape[axis] == 1:
            return None
        v = np.moveaxis(v, axis, 0).reshape(v.shape[axis], -1)
        if not np.all(np.isfinite(v)):             # NaN would compare as "no jump"
            raise ValueError("it is not finite there")
        return np.ravel(grids[self.wall_axis]), v

    def _limits(self, e: Any, widths: tuple, nder: int, params: dict):
        """One-sided limits of ``e`` and of its derivatives up to ``nder`` (lists below, above)
        from the interpolant on a window of the given width on each side, its size there and its
        variation (arrays over the points of the other coordinates); None when ``e`` is constant
        along the wall coordinate."""
        out, size, spread = [], None, 0.0
        for (sign, _, _), h in zip(self.sides, widths, strict=True):
            lo, hi = (self.cpos - h, self.cpos) if sign < 0 else (self.cpos, self.cpos + h)
            sample = self._sample(e, lo, hi, params)
            if sample is None:
                return None
            v = sample[1]
            here = np.max(np.abs(v), axis=0)
            size = here if size is None else np.maximum(size, here)
            spread = np.maximum(spread, np.max(np.abs(v - v[:1]), axis=0))
            t = -np.cos(np.pi * (np.arange(WINDOW_POINTS) + 0.5) / WINDOW_POINTS)
            c = np.linalg.solve(np.polynomial.chebyshev.chebvander(t, WINDOW_POINTS - 1), v)
            end = 1.0 if sign < 0 else -1.0
            out.append([np.polynomial.chebyshev.chebval(
                end, np.polynomial.chebyshev.chebder(c, s, scl=2.0 / h, axis=0) if s else c)
                for s in range(nder + 1)])
        return out[0], out[1], size, spread

    def _widths(self, shrink: float = 1.0) -> tuple:
        least = WINDOW_ULPS * np.spacing(abs(self.cpos))
        return tuple(min(max(node * shrink, least), length) for _, length, node in self.sides)

    def _differ(self, e: Any, order: int, strict: bool, near: bool, params: dict) -> str | None:
        """The text of a jump of the derivative ``order`` of ``e`` (None: continuous). ``near``: a
        jump between the interface and the nearest grid node counts, when ``strict``."""
        if order or e.order_in(self.coord):
            return self._derivative_jump(e, order, params)
        r = self._limits(e, self._widths(), 0, params)
        if r is None:
            return None
        (lo,), (hi,), size, _ = r
        d = np.abs(hi - lo)
        # flux form: each point of the other coordinates
        if not np.any(d > (JUMP_RTOL * np.max(size) if strict else LIMIT_RTOL * size)):
            return None
        if strict:
            r = self._limits(e, self._widths(LIMIT_SHRINK), 0, params)
            if r is None or not np.max(np.abs(r[1][0] - r[0][0])) > LIMIT_KEPT * np.max(d):
                return self._beside(e, params) if near else None
        return self._text(e, 0, lo, hi)

    def _beside(self, e: Any, params: dict) -> str | None:
        """The text of a jump of ``e`` between the interface and the nearest grid node of a side.
        The grid sees it at the interface, so its Dirac mass is lost in the same way. The largest
        change is followed down to :data:`BESIDE_WIDTH` of the distance of that node: a jump, or
        a layer as thin, keeps it; what a grid can follow (and a root) spreads it."""
        points = []
        widths = self._widths()
        for sign, width in zip((-1, 1), widths, strict=True):
            h = width
            while h >= LIMIT_SHRINK * width:
                points.append(self._sample(e, min(self.cpos, self.cpos + sign * h),
                                           max(self.cpos, self.cpos + sign * h), params))
                h /= 8
        if any(p is None for p in points):
            return None
        x = np.concatenate([p[0] for p in points])
        v = np.concatenate([p[1] for p in points])
        x, v = x[np.argsort(x)], v[np.argsort(x)]
        size = np.max(np.abs(v))
        spread = np.max(np.abs(v - v[:1]), axis=0)
        col = int(np.argmax(spread))
        v = v[:, col]
        thin, least = BESIDE_WIDTH * min(widths), max(LIMIT_KEPT * spread[col], JUMP_RTOL * size)
        while True:
            for i in range(len(x) - 1):            # the change within each window of width ``thin``
                k = np.flatnonzero((x >= x[i]) & (x <= x[i] + thin))
                j = k[np.argmax(np.abs(v[k] - v[i]))]
                if abs(v[j] - v[i]) > least:
                    at = i + int(np.argmax(np.abs(np.diff(v[i:j + 1]))))
                    return (f"{e} = {_two_sides(v[i], v[j])}, at {self.coord.name} = {x[at]:.6g}, "
                            f"{_BESIDE}")
            i = int(np.argmax(np.abs(np.diff(v))))
            if x[i + 1] - x[i] <= thin:
                return None
            xs, vs = self._sample(e, x[i], x[i + 1], params)
            x = np.concatenate([x[i:i + 1], xs, x[i + 1:i + 2]])
            v = np.concatenate([v[i:i + 1], vs[:, col], v[i + 1:i + 2]])

    def _derivative_jump(self, e: Any, order: int, params: dict) -> str | None:
        """:meth:`_differ` when derivatives along the wall are involved, in ``e`` or by ``order``.
        The scale is that of the variation of what is differentiated, not of the derivative, which
        vanishes where the profile is flat; its rounding error is that of T_n^(k) on the window."""
        k = order + e.order_in(self.coord)
        n = WINDOW_POINTS - 1
        amp = float(np.prod([(n * n - j * j) / (2 * j + 1) for j in range(min(k, n))]))
        node = max(max(node for _, _, node in self.sides), WINDOW_ULPS * np.spacing(abs(self.cpos)))
        widths = [DERIVATIVE_WINDOW * self.L]
        while widths[-1] / 2 > node or len(widths) < 2:
            widths.append(widths[-1] / 2)
        r = self._limits(self._undifferentiated(e), (widths[0],) * 2, 0, params)
        if r is None:
            return None
        scale = np.max(r[3]) / self.L ** order

        def noise(h: float) -> float:
            return (NOISE_MARGIN * self.rounding * np.finfo(float).eps * amp * (2 / h) ** k
                    * np.max(r[2]) * self.L ** (k - order))
        usable = [h for h in widths if noise(h) <= JUMP_RTOL * scale]
        ends = []
        for h in usable[-2:] if len(usable) > 1 else widths[:2]:
            q = self._limits(e, (h, h), order, params)
            if q is None:
                return None
            lo, hi = q[0][order], q[1][order]
            ref = max(scale, np.max(np.abs(lo)), np.max(np.abs(hi)))
            ends.append((lo, hi, max(JUMP_RTOL * ref, noise(h))))
        (lo0, hi0, limit0), (lo, hi, limit) = ends
        d0, d = hi0 - lo0, hi - lo
        same = np.abs(d - d0) <= LIMIT_KEPT * np.maximum(np.abs(d), np.abs(d0))
        if not np.any(same & (np.abs(d0) > limit0) & (np.abs(d) > limit)):
            return None
        return self._text(e, order, lo, hi)

    def _undifferentiated(self, e: Any) -> Any:
        """``e`` with each derivative along the wall replaced by its operand over a length."""
        own = _own_order(e, self.coord)
        if own and e.rank == e.args[0].rank:
            return mul(self.L ** -own, self._undifferentiated(e.args[0]))
        if own or not e.args:
            return e
        return e.rebuild([self._undifferentiated(a) for a in e.args])

    def _text(self, e: Any, order: int, lo: Any, hi: Any) -> str:
        what = str(e)
        for _ in range(order):
            what = f"d{self.coord.name}({what})"
        if np.size(lo) == 1:
            return f"{what} = {_two_sides(lo, hi)}"
        return f"{what} jumps by up to {float(np.max(np.abs(hi - lo))):.3g}"

    def verdict(self, e: Any, m: int, strict: bool, near: bool = False) -> str | None:
        """The text of the jump of ``e`` (no unknown in it) or of one of its derivatives of order
        <= ``m`` along the wall coordinate, or None. ``near``: see :meth:`_differ`."""
        if e.domain is None or not e.domain.has(self.coord):
            return None
        key = (e, m, strict, near)
        if key not in self._memo:
            self._memo[key] = self._verdict(e, m, strict, near)
        return self._memo[key]

    def _verdict(self, e: Any, m: int, strict: bool, near: bool) -> str | None:
        for n in e.walk():                         # a derivative of a jump inside: a Dirac mass
            own = _own_order(n, self.coord)
            if own:
                txt = self.verdict(n.args[0], own - 1, strict, near)
                if txt:
                    return txt
        time = getattr(self.comp, "_time_candidate", None)
        pars = e.free_parameters()
        unset = [p for p in pars if self.values.get(p.name, p.value) is None and p != time]
        if unset or time in pars:                  # a value not known now: its parts count as well
            for a in e.args:
                txt = self.verdict(a, m, strict)
                if txt:
                    return txt
        if unset:
            return None
        samples = [{time.name: t} for t in TIME_SAMPLES] if time in pars else [{}]
        fixed = [p for p in pars if p != time]
        try:
            for params in samples:
                for order in range(m + 1):
                    txt = self._differ(e, order, strict, near, params)
                    if txt:
                        return txt
        except Exception as err:  # noqa: BLE001 -- user data and functions: refused, not guessed
            c = f"{self.coord.name} = {self.cpos:g}"
            msg = str(err).splitlines()[0][:160] if str(err) else ""
            raise OptionError(
                f"{e}: the coefficient cannot be evaluated next to the interface {c} "
                f"({type(err).__name__}: {msg}), so a jump of it there cannot be checked",
                why="a coefficient that jumps at an interface needs the interface conditions of a "
                    "discontinuous coefficient; one that cannot be evaluated off the solver's "
                    "grid cannot be checked for a jump",
                fix="use functions that accept any array of points (not values tabulated on the "
                    "grid nodes)", doc=_DOC) from err
        if not fixed or strict or not self.other:
            return None
        # another shift for each parameter: 1 + a*H - b*H at a = b
        other = {name: OTHER_VALUE[0] * v + OTHER_VALUE[1] * (1 + OTHER_VALUE[2] * i)
                 for i, (name, v) in enumerate(sorted(
                     (p.name, self.values.get(p.name, p.value)) for p in fixed))}
        try:
            for params in samples:
                for order in range(m + 1):
                    txt = self._differ(e, order, strict, near, {**params, **other})
                    if txt:
                        self.sampled = True
                        at = ", ".join(f"{k} = {_num(v)}" for k, v in sorted(other.items()))
                        return f"{txt}, for {at} (continuous for the value used)"
        except Exception as err:  # noqa: BLE001 -- not defined at the other values: its parts are judged
            for a in e.args:
                txt = self.verdict(a, m, strict)
                if txt:
                    self.sampled = True
                    return txt
            self.not_judged(f"{e}, at other values of {', '.join(sorted(other))}", err)
        return None


class _Jumps:
    """The jumps seen by the equation of one unknown ``f``: the givens ``J`` ({field: text}) judged
    by :func:`given_jumps`, the evaluated coefficients and the other unknowns of ``coefs``."""

    def __init__(self, coefs: _Coefficients, f: Any, J: dict, strict: bool) -> None:
        self.coefs, self.f, self.J, self.strict = coefs, f, J, strict
        self.V, self.coord = coefs.V, coefs.coord
        self.near = False                          # see _Coefficients._differ
        self.found: dict = {}                      # name -> text of the jumps met
        self.continuous: list = []                 # coefficients measured continuous

    def _coefficient(self, e: Any, m: int) -> bool:
        if any(n in self.J for n in e.walk()):
            return True
        txt = self.coefs.verdict(e, m, self.strict, self.near)
        if txt:
            self.found.setdefault(str(e), txt)
        elif e.domain is not None and e.domain.has(self.coord) and str(e) not in self.continuous:
            self.continuous.append(str(e))
        return bool(txt)

    def has(self, e: Any, m: int = 0, top: bool = False) -> bool:
        """True when ``e``, or a derivative of it of order <= ``m``, jumps at the interface.
        ``top``: only what multiplies the derivatives of the unknowns counts, not what these
        derivatives make of it (``dx(k*dx(u))`` holds ``dx(k)``)."""
        if e.domain is None or not e.domain.has(self.coord):
            return False                           # an integral or a trace: constant along the wall
        if isinstance(e, Field) and e in self.V:
            least = self.coefs.jumping.get(e)
            if e == self.f or least is None or m < least:
                return False
            self.found.setdefault(e.name, f"{_dtext(e.name, self.coord.name, least)} is not "
                                          "continuous there (its own interface conditions)")
            return True
        if not e.depends_on(self.V):
            return self._coefficient(e, m)
        if isinstance(e, Mul):
            free = [a for a in e.args if not a.depends_on(self.V)]
            # every part is visited (no short circuit): the messages name all the jumps
            hits = [self._coefficient(mul(*free), m)] if free else []
            hits += [self.has(a, m, top) for a in e.args if a.depends_on(self.V)]
            return any(hits)
        own = 0 if top else _own_order(e, self.coord)
        hit = any([self.has(a, m + own, top) for a in e.args])
        if not hit and isinstance(e, UnaryFunction):
            hit = self._function_of_unknowns(e, m)
        return hit

    def _function_of_unknowns(self, e: Any, m: int) -> bool:
        """``K(s + u)``: the jump at a zero of the unknowns, when it can be evaluated there."""
        try:
            at0 = e.substitute({v: 0 for v in e.free_fields() & self.V if v.rank == 0})
            return (not at0.depends_on(self.V) and at0.domain is not None
                    and self.coefs.verdict(at0, m, self.strict) is not None
                    and self._coefficient(at0, m))
        except (ConatusError, ArithmeticError) as err:      # log(u), 1/u: no value at zero
            self.coefs.not_judged(f"{e} (evaluated at zero unknowns)", err)
            return False

    def relevant(self, sides: tuple, q: int) -> bool:
        """A jump under a derivative along the wall, or on a term of order ``q`` in ``f``."""
        hits = []
        for side in sides:
            for n in side.walk():
                own = _own_order(n, self.coord)
                if own:                            # here a jump beside the interface has a mass
                    self.near = True
                    hits.append(self.has(n.args[0], own - 1))
                    self.near = False
            if q >= 2:
                hits += [self.has(t, top=True) for s in _terms(side) for t in _opened(s, self.coord)
                         if t.order_in(self.coord, [self.f]) >= q]
        return any(hits)


def _dtext(name: str, wall: str, m: int) -> str:
    return name if m == 0 else f"d{wall}{'^' + str(m) if m > 1 else ''}({name})"


# ------------------------------------------------------------------------------------------------
# divergence form
# ------------------------------------------------------------------------------------------------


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
    """``e`` with every lap/div/grad that acts on a jump written with partial
    derivatives (Cartesian), so that the derivative along the wall coordinate is explicit."""
    if not e.args or not J.has(e):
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


def _opened(t: Any, coord: Any, J: Any = None) -> list:
    """The terms of ``c*(a + b)``, ``c`` constant along the wall; ``J``: only when a derivative of
    a jump is inside, else ``[t]``."""
    if isinstance(t, Mul) and (J is None or _bad_derivative(t, coord, J) is not None):
        sums = [a for a in t.args if isinstance(a, Add)]
        rest = [a for a in t.args if not isinstance(a, Add)]
        if len(sums) == 1 and all(a.domain is None or not a.domain.has(coord) for a in rest):
            return [x for a in sums[0].args for x in _opened(mul(*rest, a), coord, J)]
    return [t]


def _not_at_one_time(e: Any, eigenvalue: Any) -> bool:
    """True when ``e`` contains the eigenvalue or a time derivative."""
    return any(isinstance(n, TimeDerivative) or (eigenvalue is not None and n == eigenvalue)
               for n in e.walk())


def _advice(bad: Any, on_the_right: bool, f: Any, V: Any, wall: str) -> str:
    """What to write instead of the derivative ``bad`` of a jump."""
    inside = bad.args[0]
    if not inside.depends_on(V):
        if inside.order_in(bad.coord) == 0 and on_the_right:
            return (f"the source {bad} is a Dirac mass, that is a jump of the flux given by the "
                    "data, which the native layer has no condition for: use a source without it, or "
                    "write the problem in the IR (expert layer) with that jump as a condition")
    elif inside.degrees(V) != frozenset({1}):
        return (f"the flux {inside} is not linear in the unknowns, and the interface conditions of the "
                "native layer are: use a continuous coefficient, or write the problem in the IR "
                "(expert layer) with your own conditions")
    elif on_the_right:
        return (f"the flux {inside} is explicit, and an interface condition is implicit: leave out "
                "explicit(...), or write the term on the left-hand side")
    return (f"write the equation in divergence form, e.g. d{wall}(k*d{wall}({f.name})) instead of "
            f"k*d{wall}(d{wall}({f.name})) + d{wall}(k)*d{wall}({f.name}): the flux "
            f"k*d{wall}({f.name}) is then continuous; a factor 1/c in front of the divergence goes to "
            "the other terms as c")


def _bad_derivative(e: Any, coord: Any, J: Any):
    """A derivative along ``coord`` of an expression that jumps, or None."""
    for n in e.walk():
        if isinstance(n, Differentiate) and n.coord == coord and J.has(n.args[0]):
            return n
    return None


def _display(H: Any) -> Any:
    """The flux with a leading minus sign removed (its continuity is the same condition)."""
    return neg(H) if str(H).startswith("-") else H


def interface_rules(comp: Any, coord: Any, cpos: float, eqs: list, plan: list, V: Any) -> dict:
    """{unknown: None or (items, names)} at the interface ``cpos`` for the ``plan`` = [(unknown f,
    its order q, index i of the equation that receives its conditions)]. None: the plain rule (value
    and derivatives up to q - 1). ``items``: the q conditions as ``(kind, expr)`` pairs, ``("value",
    d)`` for continuity of ``d = d^m f`` and ``("flux", H)`` for continuity of the flux ``H``;
    ``names``: what jumps. The reason is added to ``comp.notes``. Refuses what has no sound rule.

    The rule of one unknown decides which of its derivatives jump, and that can change the rule of
    another (``dx(dx(v)) + dx(dx(u)) = 0`` where ``k*dx(u)`` is the continuous flux of ``u``), so the
    rules are computed again until the set of jumping derivatives is the same twice."""
    windows: dict = {}
    try:
        coefs = _Coefficients(comp, coord, cpos, V, windows=windows)
        rules, notes = _fixed_point(comp, coefs, eqs, plan)
    except _JumpsElsewhere:
        coefs = _Coefficients(comp, coord, cpos, V, other=False, windows=windows)
        rules, notes = _fixed_point(comp, coefs, eqs, plan)
    for note in notes:
        if note not in comp.notes:
            comp.notes.append(note)
    _warn_functions_of_unknowns(comp, coefs, eqs, plan)
    comp.interface_checks[cpos] = InterfaceCheck(comp, coord, cpos, eqs, plan, V, rules, windows)
    return rules


def _fixed_point(comp: Any, coefs: _Coefficients, eqs: list, plan: list,
                 givens: bool = True) -> tuple:
    """(rules, notes) of :func:`interface_rules` for the coefficients ``coefs``. ``givens``: the
    given fields are also judged one by one (:func:`given_jumps`)."""
    coord, cpos, V = coefs.coord, coefs.cpos, coefs.V
    depth: dict = {}
    if comp.ncc and givens:
        for lhs, rhs in eqs:
            for side in (lhs, _as_expr(rhs)):
                _depths(side, coord, 0, depth)
    J = {i: given_jumps(comp, coord, cpos, (eqs[i][0].free_fields()
                                            | _as_expr(eqs[i][1]).free_fields()) - V, depth)
         if depth else {} for i in {i for _, _, i in plan}}
    while True:
        rules, notes, jumping = {}, [], {}
        for f, q, i in plan:
            rule, note = _rule(comp, coefs, f, q, i, eqs, J[i])
            rules[f] = rule
            if note and note not in notes:
                notes.append(note)
            if rule is not None:
                jumping[f] = sum(1 for kind, _ in rule[0] if kind == "value")
        jumping.update(_algebraic_jumps(coefs, eqs, plan))
        # a derivative once found jumping stays so: the loop ends
        jumping = {f: min(m, coefs.jumping.get(f, m)) for f, m in jumping.items()}
        jumping = {**coefs.jumping, **jumping}
        if jumping == coefs.jumping:
            return rules, notes
        coefs.jumping = jumping


def _n_fluxes(rule: Any) -> int:
    return 0 if rule is None else sum(1 for kind, _ in rule[0] if kind == "flux")


class InterfaceCheck:
    """The rule of one interface of a compiled problem, judged again for the parameter values and
    the data of each plan (:func:`conatus.discretize.param_keys.judge_interfaces`).

    The interface conditions are written once, at compilation; a plan may use other values
    (``discretize(params=...)``, Newton, a continuation, a parametric pencil), other data
    (``solve(data)``) or a function whose closure has changed, and ``K(s - p)`` then jumps at an
    interface where it did not. The check is carried by the tau unknowns of the interface: each
    compilation makes its own, so two compiled problems never share one, and the problems derived
    from the compiled one (a Newton step, a pencil) keep these objects, not the problem.

    Conditions with more fluxes than needed are right: the peeled fluxes are continuous whatever
    the coefficients. Fewer are refused. A pickled check keeps the parameter values only (the
    functions may not be picklable), and refuses any other."""

    def __init__(self, comp: Any, coord: Any, cpos: float, eqs: list, plan: list, V: Any,
                 rules: dict, windows: dict) -> None:
        self.frame = dict(ncc=dict(comp.ncc), bases=comp.bases, coordsys=comp.coordsys,
                          labels=comp.labels, eigenvalue=comp.eigenvalue,
                          _time_candidate=getattr(comp, "_time_candidate", None),
                          model=SimpleNamespace(geometry=SimpleNamespace(
                              coord_names=comp.model.geometry.coord_names)))
        self.problem = (coord, cpos, list(eqs), list(plan), V, windows)
        self.fluxes = {f: _n_fluxes(rule) for f, rule in rules.items()}
        self.at = f"{coord.name} = {_g(cpos)}"
        self.values = {p.name: p.value for eq in eqs for side in eq
                       for p in _as_expr(side).free_parameters()
                       if p.value is not None and p != self.frame["_time_candidate"]}

    def attach(self, tau: Any) -> None:
        """Leave the check on ``tau`` (an immutable node: the attribute is not part of it)."""
        object.__setattr__(tau, "_interface_check", self)

    def __getstate__(self) -> dict:
        return {"at": self.at, "values": self.values}

    def __deepcopy__(self, memo: dict) -> InterfaceCheck:
        return self                                # never modified

    def judge(self, params: Any, data: Any = None) -> set:
        """Refuse the compiled conditions if they do not hold for ``params`` and ``data`` ({given:
        callable, or its values on the grid}). Returns the names of the parameters that were read:
        while these and the data stay the same, so does the answer."""
        values = {**self.values, **{k: v for k, v in (params or {}).items() if k in self.values}}
        changed = ", ".join(f"{k} = {_num(v)}" for k, v in sorted(values.items())
                            if v != self.values[k])
        if not hasattr(self, "problem"):
            if changed:
                raise self._stale(changed, "the coefficients of a problem read from a pickle "
                                           "cannot be evaluated")
            return set(self.values)
        coord, cpos, eqs, plan, V, windows = self.problem
        ncc = dict(self.frame["ncc"])
        coords = list(self.frame["coordsys"].coords)
        doubts, tabulated = {}, False
        for f in ncc:
            if data and f in data and callable(data[f]):
                ncc[f] = data[f]
            elif data and f in data:
                tabulated = True
                ncc[f], doubt = _tabulated(
                    data[f], self.frame["bases"][coord.name], coords.index(coord) - len(coords), cpos,
                    max(_as_expr(side).order_in(coord, [f]) for eq in eqs for side in eq))
                if doubt is not None:
                    doubts[f] = doubt

        def judged(ncc: dict) -> tuple:
            comp = SimpleNamespace(**{**self.frame, "ncc": ncc})
            coefs = _Coefficients(comp, coord, cpos, V, values, other=False, windows=windows)
            if tabulated:                          # sums of n coefficients, random signs
                coefs.rounding = 4 * np.sqrt(max(self.frame["bases"][coord.name].sizes))
            # the coefficients next to the interface only: given_jumps evaluates every given, on
            # the whole pieces, where a layer without enough points looks like a jump
            rules, notes = _fixed_point(comp, coefs, eqs, plan, givens=False)
            return coefs, notes, any(_n_fluxes(rule) > self.fluxes[f] for f, rule in rules.items())
        try:
            coefs, notes, stale = judged(ncc)
        except (BoundaryConditionError, UnsupportedError) as err:
            if not changed:
                raise
            raise type(err)(f"for {changed} (the problem was compiled for {self._was()}): "
                            f"{err.message}", where=err.where, why=err.why, fix=err.fix,
                            doc=_DOC) from err
        if stale:
            raise self._stale(changed or "the functions and data given now", "; ".join(notes))
        if doubts:                                 # do the conditions rest on what was removed?
            try:
                stale = judged({**ncc, **{f: plain for f, (_, plain) in doubts.items()}})[2]
            except (BoundaryConditionError, UnsupportedError):
                stale = True
            if stale:
                for f, (removed, _) in doubts.items():
                    self._warn_removed(f, removed)
        return coefs.parameters()

    def _warn_removed(self, f: Any, removed: list) -> None:
        """The differences of the two sides of the data ``f`` that were taken for truncation."""
        wall = self.problem[0].name
        parts = [f"{_dtext(f.name, wall, s)} by up to {jump:.2g} ({relative:.2g} of its largest value; "
                 f"truncation error {error:.2g})" for s, jump, relative, error in removed]
        s, jump = removed[0][:2]
        warn_user(
            f"{f.name}: the data given on the grid are not resolved, and their two sides differ at the "
            f"interface {self.at}: {', '.join(parts)}. The difference cannot be told from the "
            "truncation error, and the interface conditions take it as zero. If it is a real jump, "
            f"the Dirac mass of {_dtext(f.name, wall, s + 1)} is missing from the solution: its highest "
            f"derivative but one is wrong by the order of {jump:.2g} (times what multiplies {f.name}) "
            f"next to the interface, with a small residual. Give {f.name} as a function, or on more points, "
            "or smoothed on each side", CorrectnessWarning)

    def _was(self) -> str:
        return ", ".join(f"{k} = {_num(v)}" for k, v in sorted(self.values.items()))

    def _stale(self, now: str, what: str) -> BoundaryConditionError:
        was = self._was()
        return BoundaryConditionError(
            f"the interface conditions of the compiled problem at {self.at} do not hold for {now}",
            where=what, why="they were chosen when the model was compiled"
            + (f", for {was}" if was else "") + ", where the coefficients had no such jump; "
            "keeping them would give a wrong solution with a small residual",
            fix="compile the model again with these values: set them on the model (m.params[...] "
                "= ...) or give them to the call, e.g. m.solve(N, p=...), m.compile(N, "
                "params={...})", doc=_DOC)


def _tabulated(values: Any, basis: Any, axis: int, cpos: float, order: int) -> tuple:
    """``(function, doubt)``: data given on the grid (``axis``: that of the wall, from the end) as a
    function of the coordinates near the interface ``cpos``, the interpolant along the wall on each
    side at every grid point of the other coordinates.

    A difference of the two sides, in the value or in a derivative up to ``order``, that is within
    the truncation error of the two interpolants (:data:`TRUNCATION_FACTOR`) says nothing about the
    data: it is removed, half on each side. Data without enough points may then hide a jump: the
    resolution check of the plan refuses them as a coefficient, not as a source or an explicit
    term. ``doubt`` is None when all that was removed is at the level of rounding or of
    NCC_TAIL_TOL, else ``(what was removed, the function without that removal)``."""
    v = np.asarray(values)
    if v.ndim < -axis or v.shape[axis] == 1:
        return (lambda *grids: v), None            # constant along the wall
    v = np.moveaxis(v, axis, 0)
    j = list(basis.interfaces).index(cpos)
    start = np.concatenate([[0], np.cumsum(basis.sizes)])
    eps = np.finfo(float).eps
    coeffs, jets, errors, rounding, sizes = [], [], [], [], []
    for k, end in ((j, 1.0), (j + 1, -1.0)):
        (a, b), n = basis.pieces[k], basis.sizes[k]
        t = -np.cos(np.pi * (np.arange(n) + 0.5) / n)
        here = v[start[k]:start[k + 1]]
        # T_m(t_k), the angle reduced in integers: arccos(t_k) loses digits next to the ends
        T = np.cos(np.pi / (2 * n) * (np.arange(n)[:, None] * (2 * n - 1 - 2 * np.arange(n)) % (4 * n)))
        c = (2.0 / n) * np.tensordot(T, here, 1)
        c[0] /= 2
        amp = eps * np.max(np.abs(here), axis=0)
        tail = TRUNCATION_FACTOR * np.sum(np.abs(c[-max(n // 4, 3):]), axis=0)
        ders = [np.polynomial.chebyshev.chebder(c, s, scl=2.0 / (b - a), axis=0) if s else c
                for s in range(order + 1)]
        grow = [(2.0 / (b - a)) ** s * np.prod([(n * n - i * i) / (2 * i + 1) for i in range(s)])
                for s in range(order + 1)]                               # T_n^(s)(1)
        coeffs.append(c)
        jets.append([np.polynomial.chebyshev.chebval(end, d) for d in ders])
        rounding.append([4 * np.sqrt(n) * amp * g for g in grow])        # n coefficients, random signs
        errors.append([tail * g + r for g, r in zip(grow, rounding[-1], strict=True)])
        sizes.append([float(np.max(np.abs(np.polynomial.chebyshev.chebval(t, d)))) for d in ders])
    shifts, plain, removed = [], [], []
    for s in range(order + 1):
        d = jets[1][s] - jets[0][s]
        error, size = errors[0][s] + errors[1][s], max(sizes[0][s], sizes[1][s])
        out = np.abs(d) <= error
        large = out & (np.abs(d) > np.maximum(rounding[0][s] + rounding[1][s], NCC_TAIL_TOL * size))
        shifts.append(np.where(out, d, 0) / (2 * factorial(s)))
        plain.append(np.where(large, 0, shifts[-1]))
        if np.any(large):
            at = np.argmax(np.where(large, np.abs(d), 0))
            jump = float(np.ravel(np.abs(d))[at])
            removed.append((s, jump, jump / size, float(np.ravel(error)[at])))

    def function(shifts: list) -> Any:
        def fn(*grids: Any) -> Any:
            x = np.ravel(grids[axis])              # one window: all below or all above
            k = 0 if x[0] < cpos else 1
            a, b = basis.pieces[j + k]
            out = np.polynomial.chebyshev.chebval(2 * (x - a) / (b - a) - 1, coeffs[k])
            for s, shift in enumerate(shifts):
                out = out + (1 - 2 * k) * shift[..., None] * (x - cpos) ** s
            return np.moveaxis(out, -1, axis)
        return fn
    return function(shifts), ((removed, function(plain)) if removed else None)


def _algebraic_jumps(coefs: _Coefficients, eqs: list, plan: list) -> dict:
    """{w: 0} for each unknown ``w`` without interface conditions that an equation without
    conditions, where ``w`` is not differentiated, ties to something that jumps (``w - k*u = 0``,
    ``dt(w) = -k*w``). The rounds of :func:`_fixed_point` carry it along a chain (``v - w = 0``)."""
    out: dict = {}
    targets = {i for _, _, i in plan}
    for w in coefs.V - {f for f, _, _ in plan}:
        seen = _Jumps(coefs, w, {}, strict=False)
        for i, eq in enumerate(eqs):
            sides = [_as_expr(side) for side in eq]
            if (i not in targets and any(w in side.free_fields() for side in sides)
                    and all(side.order_in(coefs.coord, [w]) == 0 for side in sides)
                    and any([seen.has(t) for side in sides for t in _terms(side)])):
                out[w] = 0
    return out


def _warn_functions_of_unknowns(comp: Any, coefs: _Coefficients, eqs: list, plan: list) -> None:
    """Functions of the unknowns under a derivative along the wall: their value at the interface is
    not known before the solve. ``sign`` jumps by definition: warned. A user function is taken
    continuous: said in the notes."""
    at = f"the interface {coefs.coord.name} = {_g(coefs.cpos)}"
    steps, user = [], []
    for i in sorted({i for _, _, i in plan}):
        for side in eqs[i]:
            for n in _as_expr(side).walk():
                if not _own_order(n, coefs.coord):
                    continue
                for g in n.args[0].walk():
                    if isinstance(g, UnaryFunction) and g.depends_on(coefs.V):
                        kind = (steps if g.func == "sign" else
                                user if is_user_function(g.func) else None)
                        if kind is not None and str(g) not in kind:
                            kind.append(str(g))
    if steps:
        text = (f"{', '.join(steps)} depends on the unknowns and jumps where its argument changes "
                f"sign; at {at} it is taken continuous, which is wrong if the change of sign "
                "falls there")
        if text not in comp.notes:
            comp.notes.append(text)
            warn_user(f"model {comp.model.name!r}: {text}", DefaultChoiceWarning)
    if user:
        text = (f"{', '.join(user)} depends on the unknowns, which are continuous at {at}: taken "
                "continuous there too (not checked: it is wrong if the function jumps at the "
                "value they take there)")
        if text not in comp.notes:
            comp.notes.append(text)


def _rule(comp: Any, coefs: _Coefficients, f: Any, q: int, i: int, eqs: list, given: dict):
    """``(None or (items, names), note)`` for one unknown (:func:`interface_rules`)."""
    refusal: Any = None
    # the givens as judged by given_jumps first; if that refuses, the evaluated coefficients alone:
    # k1*k2 may be continuous when both factors jump, K(dx(q)) is a coefficient where q has a kink
    for judged in ([given, {}] if given else [{}]):
        try:
            return _divergence_rule(comp, coefs, f, q, i, eqs,
                                    _Jumps(coefs, f, judged, strict=False))
        except (BoundaryConditionError, UnsupportedError) as err:
            refusal = refusal or err
    if coefs.sampled:
        raise _JumpsElsewhere
    # a refusal needs a jump confirmed in the limit
    sure = _Jumps(coefs, f, {}, strict=True)
    if sure.relevant(tuple(_as_expr(side) for side in eqs[i]), q):
        beside = [txt for txt in sure.found.values() if txt.endswith(_BESIDE)]
        if beside:
            raise type(refusal)(refusal.message, where="; ".join(beside), why=refusal.why,
                                fix="put the breakpoint of the interval where the jump is; and then "
                                    f"{refusal.fix}", doc=_DOC)
        raise refusal
    return None, _plain_note(coefs, f, q, i, comp, sure)


def _plain_note(coefs: _Coefficients, f: Any, q: int, i: int, comp: Any, seen: _Jumps) -> str | None:
    """Why the plain rule holds, when the equation has coefficients varying along the wall."""
    wall = coefs.coord.name
    why = []
    if seen.continuous:
        why.append(f"{', '.join(seen.continuous)} continuous there")
    if seen.J:
        why.append("; ".join(seen.J[g] for g in sorted(seen.J, key=lambda g: g.name))
                   + ", but not on the highest derivative nor under a derivative")
    if not why:
        return None
    what = ", ".join(_dtext(f.name, wall, m) for m in range(q))
    return (f"At the interface {wall} = {_g(coefs.cpos)}, [{i}] {comp.labels[i]}: "
            f"{'; '.join(why)}, so {what} {'is' if q == 1 else 'are'} continuous")


def _divergence_rule(comp: Any, coefs: _Coefficients, f: Any, q: int, i: int, eqs: list,
                     J: _Jumps):
    """The rule read from the divergence form (module docstring), or its refusal."""
    coord, cpos, V = coefs.coord, coefs.cpos, coefs.V
    wall = coord.name
    label = comp.labels[i]
    lhs, rhs = eqs[i]
    sides = (lhs, _as_expr(rhs))
    relevant = J.relevant(sides, q)
    if not relevant and not any(n in J.J for side in sides for n in side.walk()):
        return None, _plain_note(coefs, f, q, i, comp, J)
    names = ", ".join(sorted([g.name for g in J.J] + list(J.found)))
    detail = "; ".join([J.J[g] for g in sorted(J.J, key=lambda g: g.name)]
                       + [J.found[n] for n in sorted(J.found)])
    where = f"interface {wall} = {_g(cpos)}: {detail}"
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
            for part in _opened(t, coord, J):
                fp = _flux_part(part, coord)
                (D if fp is not None else R).append(fp if fp is not None else part)
        if not any([J.has(Y) for _, Y in D]):
            break
        # s*dx(dx(u)) beside dx(dx(k*dx(dx(u)))): a remainder, not a part of the flux
        late = [d for d in D for c, Y in [d] if not J.has(Y) and any(
            e is not None and _not_at_one_time(e, comp.eigenvalue) for e in (c, Y))]
        D = [d for d in D if not any(d is x for x in late)]
        R += [diff(Y, coord) if c is None else mul(c, diff(Y, coord)) for c, Y in late]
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
                fix=_advice(bad, part is rests[0], f, V, wall), doc=_DOC)
    if p == 0:
        top = [t for part in (E, R0) for s in _terms(part) for t in _opened(s, coord)
               if t.order_in(coord, [f]) >= q and J.has(t, top=True)]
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
        return None, _plain_note(coefs, f, q, i, comp, J)
    r = H.order_in(coord, [f])
    low = [(j, part) for j, part in enumerate(rests) if part.order_in(coord, [f]) > r]
    if any(_not_at_one_time(part, comp.eigenvalue) for _, part in low):
        raise UnsupportedError(
            f"[{i}] {label}: the flux of {f.name} at the interface {wall} = {_g(cpos)} contains the "
            "eigenvalue or a time derivative", where=where,
            why=f"d{wall}{'^' + str(r) if r > 1 else ''}({f.name}) jumps there, so the term with the "
                "eigenvalue or dt() enters the interface condition, which is a condition on the "
                "unknowns at one time", fix="write the problem in the IR (expert layer) with your "
                "own conditions", doc=_DOC)
    if r != q - p or low:
        raise BoundaryConditionError(
            f"[{i}] {label}: with {names} discontinuous at the interface {wall} = {_g(cpos)} the "
            f"equation is not of the form d{wall}^{p}(flux) + lower-order terms in {f.name}",
            where=where, why="the interface conditions are the continuity of the fluxes and of "
                             f"{f.name} up to the order below the flux; terms of higher order "
                             "outside the divergence would carry a Dirac mass",
            fix=f"write every term of order above {r} in {f.name} inside the derivative", doc=_DOC)
    for flux in fluxes:
        if _not_at_one_time(flux, comp.eigenvalue):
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
    return (out, names), note


def _as_expr(x: Any) -> Any:
    from ..ir import as_expr
    return as_expr(x)


def _g(v: float) -> str:
    return f"{v:g}"


__all__ = ["JUMP_RTOL", "LIMIT_RTOL", "InterfaceCheck", "given_jumps", "interface_rules"]
