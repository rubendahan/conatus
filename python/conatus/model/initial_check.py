"""Check of callable initial data.

``sim.initial(T=lambda x: ...)`` samples the callable on the grid and transforms it; nothing used
to measure what the sampling lost. Three mistakes went through without a word:

* **aliasing**: ``cos(15 x)`` on N = 16 (largest kept wavenumber 7) is, on the 16 grid points,
  exactly ``cos(x)``: the run starts from another state;
* **a non-periodic function on a periodic axis**: ``sin(2 pi x)`` on ``periodic(2 pi)`` (the
  "L = 1 or L = 2 pi?" mix-up) jumps at the end of the period; its Fourier coefficients decay
  like 1/k, 9 % of the largest at N = 16;
* **non-finite values**: ``log(x - 1)`` is NaN on part of the grid (an array with a NaN was
  already refused; a callable was not).

The check samples the callable a second time, on a grid **twice as fine along one axis** (the
other axes on their own grids), and transforms along that axis: Fourier axes on 2N equispaced
points (wavenumbers up to N), bounded polynomial axes on 2N Chebyshev--Gauss points (degrees up
to 2N - 1). The **relative tail** is the largest coefficient the resolution N does not keep
(``|k| >= N/2`` on a Fourier axis, degree ``>= N`` on a bounded axis) over the largest
coefficient above mode 0 (the mean is left out: a constant offset changes nothing). It is the part of the data the run never sees. Two levels (earlier versions: a
single refusal at 1e-6 refused the coarse N of every resolution study):

* above ``INITIAL_TAIL_REFUSE`` (1e-2) the data are **clearly wrong** and refused, naming the
  axis: an aliased mode (order 1), or a function that is not periodic on a periodic axis; the
  latter is also refused when the function's values at the two ends of a periodic axis differ by
  more than ``INITIAL_TAIL_REFUSE`` of its largest value (a jump at the end of the period, whose
  tail decays like 1/N and would fall below the refusal level at large N);
* between ``INITIAL_TAIL_TOL`` (1e-6) and ``INITIAL_TAIL_REFUSE`` the data are **not fully
  resolved** (smooth data at a coarse N): an ``InitialDataWarning`` (once per ``initial(...)``
  call) names the axis and the tail, and ``explain()`` repeats it.

``initial(..., check=False)`` silences both (declared by ``explain()``). Nothing is changed: the
data are refused or accepted as given. A callable that does not return the same values twice
(random noise) is not judged on its resolution (it has none; said by ``explain()``); its
finiteness is checked.

A feature narrower than the spacing of the doubled grid is still invisible to that tail, so each
checked axis is also sampled along two lines at ``SOLVE_DATA_PROBE_POINTS`` points
(``conatus.resolution``, the probe of the given data): a misfit above ``SOLVE_DATA_PROBE_TOL`` is
warned.

**Curved geometries** (disk, annulus, pipe, sphere, ball, shell): the data are projected on the
basis exactly as the run does, and the projection is evaluated between the points it was made from
(one axis at a time on twice the data grid) and compared with the callable there. The largest
difference over the variation of the data is the **misfit**; above ``INITIAL_TAIL_TOL`` it is
warned, never refused. It sees what the basis cannot hold in any direction, regularity at the
centre included (a blob of width 0.2 on a disk of radius 2 at N = (32, 16) started 3 % off
without a word).

**The check does not change the start of the run.** Every callable is first evaluated on the grid of the
run, in the order of ``set_state`` (:func:`first_values`), and the run starts from those values, whatever
state the callable hides. The random generators it holds (its closure, its globals, its attributes, the
functions it calls) and the global NumPy and Python random states are put back after the check, so what
is drawn next is what ``check=False`` draws. Other hidden state (a counter, a file being read) has seen
the calls of the check: ``explain()`` says so. A callable that raises between the grid points is "not
checked", never an error.

**Mapped, compound, Hermite and Laguerre axes** have no doubled grid here: only the two lines are compared
(warned above ``SOLVE_DATA_PROBE_TOL``, never refused). Up to 0.5.2 nothing was: a Gaussian of width 0.1 on the
line at N = 96 started 30 % off without a word.

Not checked (declared by ``explain()``): sine/cosine axes, mapped boxes; numbers and arrays (an array of grid values carries no
information beyond the grid; its finiteness is checked).
Cost: two extra evaluations of the callable on its grid (determinism, ends of the periodic axes),
one per checked axis on twice the grid, and the line samples; on a curved geometry one projection
and one evaluation per axis on twice the grid.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import InputTypeError, ResolutionError, require_finite
from ..ir.bases import Jacobi, FourierBasis
from ..tolerances import DATA_ROUNDING, OFFSET_ROUNDING

__all__ = ["INITIAL_TAIL_TOL", "INITIAL_TAIL_REFUSE", "check_callable", "first_values"]

#: Relative tail of callable initial data (module docstring) above which they are not fully
#: resolved: warned (InitialDataWarning) and recorded by explain(). The part of the data the
#: resolution cannot hold, relative to the largest coefficient above mode 0; smooth data resolved to a few
#: parts per million pass silently.
INITIAL_TAIL_TOL = 1e-6
#: Relative tail (and relative jump between the two ends of a periodic axis) above which callable
#: initial data are clearly wrong and refused: an aliased mode (tail of order 1) or a function
#: that is not periodic on a periodic axis. Smooth data at the coarse N of a resolution study
#: stay below it (exp(cos x) at N = 8: 2e-3) and are only warned.
INITIAL_TAIL_REFUSE = 1e-2
# OFFSET_ROUNDING (conatus.tolerances, imported above): rounding of the data's mean in units of
# eps x the mean coefficient; below it a coefficient is the rounding of an offset, not a tail. One
# constant with the spectral tails and the step-error control.
_DOC = "docs/site/guide/timesteppers.md"
#: Rounding of a projection on a curved basis and back, in eps x the largest value of the data: a
#: misfit below it is not one (the level of the data probe's ``SOLVE_DATA_PROBE_ROUNDING``).
INITIAL_MISFIT_ROUNDING = 1e3
#: Points of one refined grid of the curved check above which it is not made (memory).
INITIAL_MISFIT_MAX_POINTS = 1 << 24
#: Levels of functions and containers searched for a random generator (:func:`_generators`).
_GENERATOR_DEPTH = 8
#: Objects visited by that search at most.
_GENERATOR_OBJECTS = 2000


class _NotEvaluated(Exception):
    """The callable raised, or returned another shape, off the grid of the run."""


def _generators(fn: Any) -> list:
    """The random generators ``fn`` can reach: its closure, the globals it names, its defaults, bound
    object, attributes and ``partial`` arguments, and those of the functions found there."""
    from functools import partial
    from random import Random
    kinds = (np.random.Generator, np.random.RandomState, np.random.BitGenerator, Random)
    found, seen, todo = [], {}, [(fn, 0)]
    while todo and len(seen) < _GENERATOR_OBJECTS:
        x, depth = todo.pop(0)                         # nearest first
        if x is None or id(x) in seen or depth > _GENERATOR_DEPTH:
            continue
        seen[id(x)] = x                                # kept alive: an id is not used twice
        kind = type(x)
        code = getattr(x, "__code__", None)
        if isinstance(x, kinds):
            found.append(x)
            continue
        inside: list = []
        if isinstance(x, dict):
            inside += list(x.values())
        elif isinstance(x, (list, tuple, set)):
            inside += list(x)
        elif isinstance(x, partial):
            inside += [x.func, x.args, x.keywords]
        elif code is not None:                         # a function or a bound method
            for cell in getattr(x, "__closure__", None) or ():
                try:
                    inside.append(cell.cell_contents)
                except ValueError:                     # an empty cell
                    pass
            names = getattr(x, "__globals__", {})
            inside += [names[n] for n in _names(code) if n in names]
            inside += [getattr(x, k, None) for k in ("__defaults__", "__kwdefaults__", "__self__", "__dict__")]
        elif isinstance(x, type) or kind.__module__.split(".")[0] in ("builtins", "numpy", "conatus"):
            continue                                   # modules, numbers, arrays, models: no user state
        else:                                          # an object of the user: its attributes, its call
            call = getattr(kind, "__call__", None)     # noqa: B004 -- the method itself, not a test
            inside += [getattr(x, "__dict__", None), call]
        todo += [(y, depth + 1) for y in inside]
    return found


def _names(code: Any) -> set:
    """Global names a code object and the functions written inside it read."""
    out = set(code.co_names)
    for c in code.co_consts:
        if hasattr(c, "co_names"):
            out |= _names(c)
    return out


def _saved_state(g: Any) -> Any:
    """The state of a random generator, for :func:`_put_back`."""
    from random import Random
    if isinstance(g, Random):
        return g.getstate()
    if isinstance(g, np.random.RandomState):
        return g.get_state()
    return (g.bit_generator if isinstance(g, np.random.Generator) else g).state


def _put_back(g: Any, state: Any) -> None:
    from random import Random
    if isinstance(g, Random):
        g.setstate(state)
    elif isinstance(g, np.random.RandomState):
        g.set_state(state)
    else:
        (g.bit_generator if isinstance(g, np.random.Generator) else g).state = state


def _axis_kind(b: Any) -> str | None:
    """'fourier', 'poly' or None (not checked) for a basis."""
    if getattr(b, "map", None) is not None:
        return None
    if isinstance(b, FourierBasis):
        return "fourier"
    if isinstance(b, Jacobi) and all(np.isfinite(b.bounds)):
        return "poly"
    return None


def _native_grid(b: Any) -> np.ndarray:
    from ..reference import transforms as T
    return np.asarray(T.grid(b, dealias=False))


def _fine_points(b: Any, kind: str) -> np.ndarray:
    n2 = 2 * int(b.size)
    a, c = (float(x) for x in b.bounds)
    if kind == "fourier":
        return a + (c - a) * np.arange(n2) / n2
    t = np.cos(np.pi * (np.arange(n2) + 0.5) / n2)[::-1]       # Chebyshev--Gauss, increasing
    return a + (c - a) * (t + 1) / 2


def _lost_fraction(vals: np.ndarray, axis: int, b: Any, kind: str) -> float:
    """Relative amplitude of the coefficients along ``axis`` that N does not keep."""
    N = int(b.size)
    if kind == "fourier":
        c = np.fft.fft(vals, axis=axis)
        k = np.abs(np.fft.fftfreq(2 * N) * 2 * N)
        lost = k >= N // 2
        unit = N                                   # |coefficient| of a sine of amplitude 1
    else:
        import scipy.fft as sfft
        c = sfft.dct(vals[(slice(None),) * axis + (slice(None, None, -1),)], type=2, axis=axis)
        lost = np.arange(2 * N) >= N
        unit = 2 * N
    a = np.moveaxis(np.abs(c), axis, -1).reshape(-1, 2 * N)
    # relative to the variation (every coefficient but mode 0): a constant offset leaves the
    # fraction unchanged (T0 + an unresolved front was silent at T0 = 1e7)
    mean, top = (float(a[:, 0].max()), float(a[:, 1:].max())) if a.size else (0.0, 0.0)
    # the rounding of the mean spreads over every coefficient: OFFSET_ROUNDING eps x the mean
    # is not a tail (T0 = 1e10 + sin(pi x) was warned as not resolved, from 1e14 refused).
    # It is the only floor of the variation: 1e-12 of the mean as well made an
    # unresolved front under T0 = 1e12 a "constant", accepted without a word (0.5.1 too)
    # The rounding of the values themselves (DATA_ROUNDING eps x the largest sampled value, as a
    # coefficient): a ripple of a few tens of ulps is a constant to rounding, as for the variation
    # and the end jump (re-check 9 to 54 eps were refused as aliased). Measured on
    # the fine points, so data constant on the grid but not between its points are still judged.
    rnd = max(OFFSET_ROUNDING * float(np.finfo(float).eps) * mean, unit * _data_rounding(vals))
    if not top > rnd:
        return 0.0
    return max(float(a[:, lost].max()) - rnd, 0.0) / top


class _Sampler:
    """The callable sampled on the field's grids (one axis optionally replaced by other points),
    broadcast to the field's shape (components first), as ``Plan._as_grid`` does."""

    def __init__(self, name: str, ir_fn: Any, coords: list, grids: list, comps: tuple) -> None:
        self.name, self.ir_fn, self.coords, self.grids, self.comps = name, ir_fn, coords, grids, comps

    def __call__(self, i: int | None = None, pts: np.ndarray | None = None) -> np.ndarray:
        """Values of the callable on the grids (axis ``i`` replaced by ``pts``: whatever it raises
        there is ``_NotEvaluated``, since the run never evaluates it off its grid)."""
        if i is None:
            return self._values(None, None)
        try:
            return self._values(i, pts)
        except Exception as err:  # noqa: BLE001 -- user code off its grid: stated as not checked
            raise _NotEvaluated(type(err).__name__) from err

    def _values(self, i: int | None, pts: np.ndarray | None) -> np.ndarray:
        coords, comps = self.coords, self.comps
        use = [pts if j == i else g for j, g in enumerate(self.grids)]
        gs = []
        for j, g in enumerate(use):
            sh = [1] * len(coords)
            sh[j] = g.size
            gs.append(np.asarray(g).reshape(sh))
        shape = tuple(g.size for g in use)
        with np.errstate(all="ignore"):
            raw = self.ir_fn(*gs)
        if len(comps) == 1 and isinstance(raw, (tuple, list)):
            # components of different broadcast shapes, e.g. (y, 0*x): each one broadcast to
            # the grid first (np.asarray of the tuple raised a bare ValueError)
            raw = [np.broadcast_to(np.asarray(r), shape) for r in raw]
        v = np.asarray(raw)
        try:
            return np.broadcast_to(v, comps + shape).copy()
        except ValueError:
            # a shape that is not the grid's (it raised a bare ValueError)
            raise InputTypeError(
                f"initial({self.name}=<callable>): it returned shape {v.shape}, not that of the grid "
                f"{comps + shape}", why="the callable is evaluated on the coordinate grids "
                "(arrays shaped for broadcasting) and must return their broadcast shape",
                fix=f"write it with the coordinates: lambda {', '.join(c.name for c in coords)}: ... (e.g. "
                    "np.sin(x) + 0*z)") from None


def _refuse_non_finite(name: str, v0: np.ndarray) -> None:
    """Refuse NaN or inf on the grid of the field."""
    require_finite(v0, f"initial({name}=<callable>) on the grid of {name}",
                   cause="the function is not defined at some point of the grid (e.g. a logarithm or a "
                         "division by zero), and the run would start from a state with NaN or inf",
                   fix="check the function on the whole box", doc=_DOC)


def _data_rounding(v0: np.ndarray) -> float:
    """DATA_ROUNDING eps x the largest value of the data: below it, a constant to rounding."""
    return DATA_ROUNDING * float(np.finfo(float).eps) * float(np.max(np.abs(v0))) if v0.size else 0.0


def _variation(v0: np.ndarray) -> float:
    """The variation of the data (max - min), 0 for a constant to rounding.

    A jump at the end of a period is judged against what varies, not against the largest value
    (a constant offset hid it)."""
    top = float(np.max(v0) - np.min(v0)) if v0.size and np.isrealobj(v0) else (
        float(np.max(np.abs(v0 - v0.ravel()[0]))) if v0.size else 0.0)
    # a constant to rounding: nothing to judge. DATA_ROUNDING eps x the largest value (before:
    # 1e-12 of it, so a front of variation 2 under an offset of 1e12 was a "constant")
    if v0.size and not top > _data_rounding(v0):
        top = 0.0
    return top


def _check_period_ends(name: str, sample: _Sampler, i: int, c: Any, b: Any, axis: int,
                       top: float, floor: float = 0.0) -> None:
    """Refuse data whose values at the two ends of a periodic axis differ (not periodic) by more
    than INITIAL_TAIL_REFUSE of the variation and more than ``floor`` (their rounding)."""
    ends = sample(i, np.asarray([float(x) for x in b.bounds]))
    if np.all(np.isfinite(ends)):
        jump = float(np.max(np.abs(np.take(ends, 1, axis) - np.take(ends, 0, axis))))
        if jump > max(INITIAL_TAIL_REFUSE * top, floor):
            L = b.bounds[1] - b.bounds[0]
            raise ResolutionError(
                f"initial({name}=<callable>): the data are not periodic on axis "
                f"{c.name}: the values at its two ends differ by {jump / top:.1e} of the "
                f"variation of the data, max - min (tolerance INITIAL_TAIL_REFUSE = "
                f"{INITIAL_TAIL_REFUSE:g})",
                why="a periodic axis holds periodic data only: the jump at the end of "
                    "the period is spread over every Fourier mode (Gibbs), the run "
                    "starts from another function",
                fix=f"check that the function has the period {L:g} of the box "
                    f"(sin(2*pi*x) on periodic(2*pi) is not periodic); "
                    "initial(..., check=False) accepts the data as sampled (declared "
                    "by explain())", doc=_DOC)


def _tail_texts(c: Any, b: Any, kind: str, N: int, lost: float) -> tuple[str, str]:
    """(what is wrong, how to fix it) for a tail ``lost`` along axis ``c``."""
    if kind == "fourier":
        L = b.bounds[1] - b.bounds[0]
        what = (f"aliased or not periodic on axis {c.name}: N = {N} keeps the "
                f"wavenumbers |k| < {N // 2} (in units of 2 pi / {L:g}), but the "
                f"function holds {lost:.1e} of its largest non-mean coefficient at |k| >= "
                f"{N // 2}")
        hint = (f"raise N along {c.name} (aliasing: the content above the resolution "
                f"folds onto resolved wavenumbers), or check that the function has the "
                f"period {L:g} of the box (sin(2*pi*x) on periodic(2*pi) is not periodic)")
    else:
        what = (f"not resolved on axis {c.name}: N = {N} keeps the polynomial degrees "
                f"< {N}, but the function holds {lost:.1e} of its largest non-mean coefficient at "
                f"degree >= {N}")
        hint = f"raise N along {c.name}, or smooth the data"
    return what, hint


def _check_axis(name: str, sample: _Sampler, i: int, c: Any, b: Any, kind: str, axis: int,
                top: float, floor: float = 0.0) -> str | None:
    """Judge the tail along one checked axis: refuse it above INITIAL_TAIL_REFUSE, return the
    warning text between INITIAL_TAIL_TOL and INITIAL_TAIL_REFUSE, else None."""
    N = int(b.size)
    if kind == "fourier" and top > 0:          # the two ends of the period
        _check_period_ends(name, sample, i, c, b, axis, top, floor)
    pts = _fine_points(b, kind)
    vals = sample(i, pts)
    if not np.all(np.isfinite(vals)):
        raise InputTypeError(
            f"initial({name}=<callable>): non-finite values (NaN or inf) between the grid "
            f"points along {c.name}",
            why="the function is singular inside the box; on the grid it happened to be "
                "finite, the run would start from a sample of a singular function",
            fix="check the function on the whole box; initial(..., check=False) accepts it "
                "as sampled (declared by explain())", doc=_DOC)
    lost = _lost_fraction(vals, axis, b, kind)
    if lost <= INITIAL_TAIL_TOL:
        return None
    what, hint = _tail_texts(c, b, kind, N, lost)
    if lost > INITIAL_TAIL_REFUSE:
        raise ResolutionError(
            f"initial({name}=<callable>): the data are {what} (refusal level "
            f"INITIAL_TAIL_REFUSE = {INITIAL_TAIL_REFUSE:g})",
            why="the run would start from the projection of the data on N modes, not from "
                "the data: the part above the resolution is lost or aliased, without a word",
            fix=hint + "; initial(..., check=False) accepts the data as sampled (declared by "
                       "explain())", doc=_DOC)
    return (f"{name} along {c.name}: tail {lost:.1e} beyond N = {N} (above "
            f"INITIAL_TAIL_TOL = {INITIAL_TAIL_TOL:g}, below the refusal level "
            f"INITIAL_TAIL_REFUSE = {INITIAL_TAIL_REFUSE:g})")


def _narrow_feature(sample: _Sampler, i: int, b: Any, axis: int) -> Any:
    """Misfit (with the reason when there is none) along axis ``i`` of the data against the interpolant of its grid values, on the dense
    points of the given-data probe (``conatus.resolution``), along two lines through the grid."""
    from ..resolution import _probe_direction
    grids = sample.grids

    def ev(x: np.ndarray, line: float) -> np.ndarray:
        on = [x if j == i else g[int(line * g.size)][None] for j, g in enumerate(grids)]
        v = _Sampler(sample.name, sample.ir_fn, sample.coords, on, sample.comps)()
        return np.moveaxis(v, axis, 0).reshape(x.size, -1)
    return _probe_direction(ev, b, grids[i], {"repeatable": True})


def _not_repeatable(name: str) -> str:
    return (f"initial data of {name}: the callable does not return the same values twice (random?): "
            "finiteness checked, resolution not judged")


def _finer(space: Any, i: int) -> Any:
    """``space`` with twice the points of its data grid along axis ``i`` (its own caches: the
    matrices of the refined grid are not kept)."""
    import copy
    out = copy.copy(space)
    out._cache = {}
    for part in ("ops", "H"):
        p = getattr(space, part, None)
        if hasattr(p, "_cache"):
            p = copy.copy(p)
            p._cache = dict(p._cache)
            setattr(out, part, p)
    sizes = space.sizes

    def finer(dealias: Any) -> tuple:
        return tuple(2 * n if j == i and dealias == "data" else n
                     for j, n in enumerate(sizes(dealias)))
    out.sizes = finer
    return out


def _check_curved(sim: Any, name: str, field: Any, ir_fn: Any) -> tuple[list[str], list[str]]:
    """The check on a polar, cylindrical or spherical geometry (module docstring): the projection
    the run starts from against the data, off the points it was made from."""
    plan = sim.plan
    S, dom = plan.space, field.domain
    coords = list(plan.domain.coordsys.coords)
    theta = getattr(S, "theta", None)

    def points(space: Any) -> list:
        out = []
        for c, g in zip(coords, space.grids("data"), strict=True):
            if dom is not None and dom.has(c):
                out.append(np.asarray(g, dtype=float).ravel())
            else:                       # the value coeffs_from_data gives an absent coordinate
                out.append(np.array([0.0 if c == S.phi else np.pi / 2 if theta is not None and c == theta
                                     else float(S.br.bounds[1]) if c == S.r else float(S.bz.bounds[0])]))
        return out
    comps = (S.nc,) * int(field.rank)
    base = points(S)
    sample = _Sampler(name, ir_fn, coords, base, comps)
    v0 = sample()
    _refuse_non_finite(name, v0)
    if not np.array_equal(v0, sample()):
        return [_not_repeatable(name)], []
    top = max((_variation(v0[c]) for c in np.ndindex(*comps)), default=0.0)
    coeffs = plan.coeffs_from_data(field, ir_fn)
    worst, skipped, largest = 0.0, [], float(np.abs(v0).max(initial=0.0))
    for i, c in enumerate(coords):
        if base[i].size < 2:
            continue
        if 2 * v0.size > INITIAL_MISFIT_MAX_POINTS:
            skipped.append(c.name)
            continue
        fine = _finer(S, i)
        try:
            v = sample(i, points(fine)[i])
        except _NotEvaluated as err:
            skipped.append(f"{c.name} ({err})")
            continue
        if not np.all(np.isfinite(v)):
            skipped.append(c.name)
            continue
        q = fine.backward(coeffs, dom, int(field.rank), "data", real_tol=S.state_real_tol)
        worst = max(worst, float(np.abs(np.asarray(q) - v).max()))
        largest = max(largest, float(np.abs(v).max()))
        top = max(top, max(_variation(v[c]) for c in np.ndindex(*comps)))
    notes = ([f"initial data of {name}: not compared with their projection along {', '.join(skipped)} "
              "(an error or non-finite values between the grid points, or a grid too large)"] if skipped else [])
    rnd = INITIAL_MISFIT_ROUNDING * float(np.finfo(float).eps) * largest
    if not worst > INITIAL_TAIL_TOL * top or (not top > 0 and not worst > rnd):
        return notes, []                  # resolved, or a constant to rounding
    if not worst - rnd > INITIAL_TAIL_TOL * top:
        return notes + [f"initial data of {name}: not judged, the misfit {worst:.1e} against their "
                        f"projection ({worst / top:.1e} of their variation) cannot be told from the "
                        f"rounding of their largest value ({largest:.1e}, rounding up to {rnd:.1e}); "
                        "write the unknown about its mean to have it judged"], []
    size = f"misfit {worst / top:.1e} of their variation" if top > 0 else f"misfit {worst:.1e}"
    N = ", ".join(str(n) for n in S.sizes(False))
    return notes, [f"{name}: {size} between the data and their projection on the basis, off the "
                   f"grid, at N = ({N}) (above INITIAL_TAIL_TOL = {INITIAL_TAIL_TOL:g})"]


class _Taken(Exception):
    """Raised once a callable has been evaluated on the grid of the run: its projection is not needed."""


def first_values(sim: Any, data: Any, start: Any) -> None:
    """Evaluate the callables of ``data`` on the grid of the run, in the order of ``set_state``, and keep
    the values in the session ``start`` (``conatus._calls.Session``): ``set_state`` in that session uses
    them, so the start of the run does not depend on the calls the check makes in between."""
    evaluate = getattr(sim.plan, "coeffs_from_data", None) or sim.plan._as_grid
    for v in sim.solver.system.variables:
        fn = data.get(v)
        if not callable(fn):
            continue

        def take(*grids: Any, fn: Any = fn) -> Any:
            start.value(fn, grids)
            raise _Taken
        try:
            evaluate(v, take)
        except _Taken:
            pass


def check_callable(sim: Any, name: str, fn: Any, field: Any,
                   ir_fn: Any) -> tuple[list[str], list[str]]:
    """Check callable data for unknown ``name`` (module docstring). Refuses non-finite values and
    data whose relative tail on some axis exceeds INITIAL_TAIL_REFUSE (or that jump at the ends
    of a periodic axis); returns ``(notes, warned)``: the explain() notes of what could not be
    checked, and the text of each axis whose tail lies between INITIAL_TAIL_TOL and
    INITIAL_TAIL_REFUSE (the caller warns once). ``ir_fn`` is the callable in the IR convention
    (every coordinate grid, in coordinate order). The random generators ``fn`` holds and the global
    random states are left as they were."""
    from ..resolution import _random_states, _restore_random_states
    held = [(g, _saved_state(g)) for g in _generators([fn, ir_fn])]
    states = _random_states()
    try:
        notes, warned = _check(sim, name, field, ir_fn)
    finally:
        _restore_random_states(states)
        for g, state in held:
            _put_back(g, state)
    if _not_repeatable(name) in notes and not held and not _draws_globally(fn, ir_fn):
        notes.append(f"initial data of {name}: no random generator found in the callable: the run starts "
                     "from its first values, but if they depend on how often it was called, the calls of "
                     "the check have changed the next ones (initial(..., check=False) makes none)")
    return notes, warned


def _draws_globally(*fns: Any) -> bool:
    """A callable whose code names the global NumPy or Python random module."""
    codes = [getattr(f, "__code__", None) for f in fns]
    return any("random" in _names(c) for c in codes if c is not None)


def _check(sim: Any, name: str, field: Any, ir_fn: Any) -> tuple[list[str], list[str]]:
    """The body of :func:`check_callable`, inside its restored random states."""
    from ..resolution import probed_basis
    comp = sim.compiled
    space = getattr(getattr(sim, "plan", None), "space", None)
    if comp.symmetry is None and comp.coordsys.curvilinear and hasattr(space, "backward") \
            and hasattr(space, "sizes") and hasattr(sim.plan, "coeffs_from_data"):
        return _check_curved(sim, name, field, ir_fn)
    if comp.coordsys.curvilinear or comp.symmetry is not None:
        return ([f"initial data of {name}: not checked on this geometry (mapped box or sine/cosine "
                 "axis: finiteness and resolution; module conatus.model.initial_check)"], [])
    coords = list(comp.coordsys.coords)
    bases = [field.domain.basis(c) if field.domain is not None else None for c in coords]
    grids = [(_native_grid(b) if b is not None else np.zeros(1)) for b in bases]
    comps = tuple(int(getattr(cs, "dim", len(coords))) for cs in field.tensorsig)
    sample = _Sampler(name, ir_fn, coords, grids, comps)

    v0 = sample()
    _refuse_non_finite(name, v0)
    if not np.array_equal(v0, sample()):           # random noise: no resolution to measure
        return [_not_repeatable(name)], []
    top = _variation(v0)
    unchecked, failed, warned = [], [], []
    for i, (c, b) in enumerate(zip(coords, bases, strict=True)):
        if b is None or b.size <= 1:
            continue
        kind = _axis_kind(b)
        axis = v0.ndim - len(coords) + i
        if kind is None and not (probed_basis(b) and b.size >= 4):
            unchecked.append(c.name)
            continue
        try:                          # without a finer grid of the same family: the dense lines only
            text = None if kind is None else _check_axis(name, sample, i, c, b, kind, axis, top,
                                                         _data_rounding(v0))
        except _NotEvaluated as err:
            failed.append(f"{c.name} ({err})")
            continue
        if text is None and b.size >= 4:
            from ..resolution import SOLVE_DATA_PROBE_TOL
            probe = _narrow_feature(sample, i, b, axis)
            lost = probe.misfit
            if probe.reason:
                failed.append(f"{c.name} on a dense line ({probe.reason})")
            if lost > SOLVE_DATA_PROBE_TOL:
                text = (f"{name} along {c.name}: misfit {lost:.1e} of the variation between the grid "
                        f"points (N = {int(b.size)}, above SOLVE_DATA_PROBE_TOL = "
                        f"{SOLVE_DATA_PROBE_TOL:g}): a feature narrower than the grid spacing"
                        + ("" if kind else ", or a function these modes do not hold"))
        if text is not None:
            warned.append(text)
    notes = []
    if unchecked:
        notes.append(f"initial data of {name}: resolution not checked along "
                     f"{', '.join(unchecked)} (no line to compare on this axis)")
    if failed:
        notes.append(f"initial data of {name}: resolution not checked along {', '.join(failed)}: the "
                     "callable could not be evaluated off the grid of the run")
    return notes, warned
