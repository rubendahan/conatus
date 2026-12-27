"""Normal modes of a native model about a base state (:class:`Linearization`), split out of
:mod:`conatus.model.run` (which re-exports it): a declared wrapper over linearize and eigenvalues;
the expert objects stay reachable (``lin.discretize(N)``)."""
from __future__ import annotations

import math
import numbers
from collections import defaultdict
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..errors import DiscretizationError, InputTypeError, OptionError, ResolutionError, require_finite
from ..ir import Domain, Field, Parameter, VectorField, Zero
from ..resolution import (BASE_PROBE_PHASES,
                          SOLVE_DATA_PROBE_FLOOR,
                          SOLVE_DATA_PROBE_ROUNDING,
                          SOLVE_DATA_PROBE_TOL,
                          SOLVE_GOLDEN_STEP,
                          nodes_and_between,
                          varies_between_nodes)
from ..tolerances import NCC_TAIL_TOL, REQUIRED
from .compiler import Compiled, _coord_args, _on_all_grids
from .._calls import one_session
from .._deprecation import renames


_GROWTH_DOC = "docs/site/guide/dynamics/nonmodal.md"
# normal modes, wavenumbers, groups (they pointed to the time steppers page)
_LIN_DOC = "docs/site/guide/dynamics/eigenvalues.md"
#: An overflowing gain is called spurious when the growth rate on a grid of 3/2 of the size exceeds
#: this times the rate on the grid used. Measured ratios: 5.4 to 8.2 for the modes of the
#: discretization of dt(lap(s)), at most 1.25 for true instabilities, marginal and under-resolved.
SPURIOUS_RATE_RATIO = 2.0

#: base residuals (and the values they came from) kept by one linearization
_BASE_REPORTS = 16


#: A component of a time-periodic base vector below this fraction of its largest one is taken as 0 by the
#: residual: the harmonics hold rounding of the others there.
_QUIET_COMPONENT = 1e-10
#: Rounding of a base value, relative to the largest one, carried through the linear operator row by row.
_BASE_ROUNDING = 10 * float(np.finfo(float).eps)
#: Rounding of a least-squares fit or of a transform, relative to the largest term it combines.
_FIT_ROUNDING = 1e3 * float(np.finfo(float).eps)
#: A component of a steady base velocity that brings less than this to every row of the linear operator,
#: relative to the other coefficients of the row, is the error of a computed base (u in a conduction state
#: reached by a time run), not a flow: it is left out of the residual, and explain() says so.
_IDLE_COMPONENT = 1e-6


def _busy_groups(plan: Any, parts: list) -> list:
    """The groups in which some equation has content in ``parts`` (coefficients of each equation), beyond
    the rounding of its content in the others: a base that is constant along x and z fills one group."""
    level0 = SimpleNamespace(lam=defaultdict(int))        # the size does not need the matrices
    tops = {}
    for g in plan.groups:
        els = plan.eq_layouts(g)
        if not sum(el.size for el in els):
            continue
        T = [np.abs(plan._group_rhs(g, p, level0)) for p in parts]
        tops[g] = np.array([max((float(t[el.offset:el.offset + el.size].max(initial=0.0)) for t in T), default=0.0)
                            for el in els])
    if not tops:
        return []
    most = np.max(list(tops.values()), axis=0)
    # "not <=": a group whose data are not finite stays
    return [g for g, top in tops.items() if not np.all(top <= _FIT_ROUNDING * most)]


def _fit_by_blocks(A: Any, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A d, rounding) of the least-squares fit of b by the columns of the sparse A, one independent block
    at a time: in a channel the wall-normal momentum, where a large force balances the pressure, shares no
    unknown with the streamwise one and must not leave its rounding there."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    A = sp.csr_matrix(A)
    A.eliminate_zeros()
    n = A.shape[0]
    P = abs(A)                                       # the pattern: the graph casts a complex matrix to real
    _, label = connected_components(sp.bmat([[None, P], [P.T, None]]), directed=False)
    out, fuzz = np.zeros(n, dtype=np.result_type(A.dtype, b.dtype)), np.zeros(n)
    for k in np.unique(label[n:]):
        rows, cols = np.nonzero(label[:n] == k)[0], np.nonzero(label[n:] == k)[0]
        if not rows.size or not np.any(b[rows]):
            continue
        block = A[rows][:, cols].toarray()
        if not (np.isfinite(b[rows]).all() and np.isfinite(block).all()):
            out[rows] = np.nan
            continue
        d = np.linalg.lstsq(block, b[rows], rcond=None)[0]
        out[rows] = block @ d
        fuzz[rows] = _FIT_ROUNDING * float((np.abs(block) @ np.abs(d)).max())
    return out, fuzz


def _rounded(data: Mapping, bases: Any) -> dict:
    """The grid ``data`` with the ``bases`` moved by rounding: _BASE_ROUNDING of each component's size, with a
    fixed pattern. The change of a term is what rounding of the base makes of it (derivatives included)."""
    rng = np.random.default_rng(0)
    out = dict(data)
    for f in bases:
        if f in data:
            d = data[f]
            size = np.abs(d).reshape(d.shape[0], -1).max(axis=1) if f.rank == 1 else np.abs(d).max(initial=0.0)
            size = np.reshape(size, (-1, *[1] * (d.ndim - 1))) if f.rank == 1 else size
            out[f] = d + _BASE_ROUNDING * size * rng.uniform(-1, 1, d.shape)
    return out


def _worst_component(equations: Any, residual: np.ndarray, top: np.ndarray, noise: np.ndarray,
                     worst: tuple[float, str]) -> tuple[float, str]:
    """(largest relative residual, its equation) over the components of the ``equations``: (text, layout).
    ``top``: the scale of each row, its largest term; a residual below ``noise`` is rounding. One scale per
    component: in a heated channel the buoyancy, held by the pressure, hid a wrong streamwise velocity."""
    for text, el in equations:
        if not el.size:
            continue
        rows = [slice(el.offset + c * el.block, el.offset + (c + 1) * el.block) for c in range(el.ncomp)]
        for r in rows:
            size = float(top[r].max())
            res = float(np.abs(residual[r]).max())
            if not np.isfinite(res):
                return np.nan, text[:80]
            if res > float(noise[r].max()) and res / size > worst[0]:
                worst = res / size, text[:80]
    return worst


def _smooth(data: Mapping, bases: Any, domain: Any) -> dict:
    """The grid ``data`` with the ``bases`` replaced by a smooth profile of the same size across the gap,
    cos(xi - pi/4) with xi in [-1, 1] between the walls. The operator of the model applied to it gives the
    size its terms can have for this base, also where they all vanish (lap(u) in plane Couette flow). The
    size is the variation between the walls: a constant added to a base changes nothing here. A periodic
    direction is averaged; on a very long axis the profile has no derivative and adds nothing."""
    from ..reference.transforms import grid
    coords, out = domain.coordsys.coords, dict(data)
    for f in bases:
        if f not in data:
            continue
        d = data[f]
        phase, along, walls = np.full((1,) * len(coords), -np.pi / 4), [], []
        for i, c in enumerate(coords):
            b, axis = f.domain.basis(c) if f.domain is not None else None, f.rank + i
            if b is None or d.shape[axis] == 1:
                continue
            if b.periodic:
                along.append(axis)
                continue
            walls.append(axis)
            y = np.asarray(grid(b, dealias=False), dtype=float)
            half = 0.5 * float(np.ptp(y))
            phase = phase + ((y - y.min()) / half - 1.0).reshape([-1 if j == i else 1 for j in range(len(coords))])
        mean = d.mean(axis=tuple(along), keepdims=True) if along else d
        size = np.abs(mean - mean.mean(axis=tuple(walls), keepdims=True)) if walls else np.zeros_like(mean, dtype=float)
        size = size.max(axis=tuple(range(f.rank, d.ndim)), keepdims=True)
        out[f] = np.broadcast_to(size * np.cos(phase), d.shape).copy()
    return out


def _without(d: Callable, out: Any) -> Callable:
    """The base vector ``d`` with its components ``out`` put to 0."""
    from .._calls import call

    def rest(*grids):
        return tuple(0.0 * np.asarray(r) if c in out else r for c, r in enumerate(call(d, *grids)))
    return rest


def _weight_in_operator(plan: Any, bare: Any, names: set) -> float:
    """Largest ratio, row by row, between what the operator of ``plan`` has and that of ``bare`` has not
    (components of a base velocity: their products and their shear) and the other coefficients of the row,
    for one unknown at a time, so the ratio has no unit. The other coefficients: the smallest of the
    largest one per component of that unknown (a Coriolis term on one hides nothing on another). ``names``:
    the user's unknowns; a row that holds an automatic boundary term is left out, that term fixes it."""
    ratio = 0.0
    for g in plan.groups:
        A, B = plan._assemble(g).L.tocsc(), bare._assemble(g).L.tocsc()
        if not A.shape[0]:
            continue
        D, auto, users = abs(A - B), np.zeros(A.shape[0], dtype=bool), []
        for vl in plan.var_layouts(g):
            cols = slice(vl.offset, vl.offset + vl.size)
            if vl.name in names:
                users.append(vl)
            elif vl.size:
                auto |= np.asarray(abs(A[:, cols]).max(axis=1).todense()).ravel() > 0
        for vl in users:
            if not vl.size:
                continue
            more = np.asarray(D[:, vl.offset:vl.offset + vl.size].max(axis=1).todense()).ravel()
            other = np.stack([np.asarray(abs(B[:, vl.offset + c * vl.block:vl.offset + (c + 1) * vl.block])
                                         .max(axis=1).todense()).ravel() for c in range(vl.ncomp)])
            least = np.where(other > 0, other, np.inf).min(axis=0)
            hit = (more > 0) & ~auto
            if np.any(hit):
                ratio = max(ratio, float(np.max(np.where(np.isinf(least), np.inf, more / least)[hit])))
    return ratio


class _ById:
    """A callable as part of a key: the object itself, kept alive (its ``id`` is then no other's),
    and a user's ``__eq__`` is not asked."""

    __slots__ = ("f",)

    def __init__(self, f: Callable) -> None:
        self.f = f

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ById) and self.f is other.f

    def __hash__(self) -> int:
        return id(self.f)


class Linearization:
    """Normal modes of a model about a base state (``Model.linearize(about=...)``).

    Base values: 0 (the zero field), a number, or a callable of coordinate names; a callable is a
    non-constant coefficient on the coordinates it depends on (a Fourier coordinate along which
    it is constant to rounding, on the grid and between its nodes, is dropped, declared; one it
    varies along couples wavenumbers and is refused).

    Time-periodic base (``period=P``): a callable may also take ``t``; the base is then
    U = Σ_m U_m e^{2πimt/P}, its harmonics computed by a discrete Fourier transform over
    ``_TIME_SAMPLES`` instants per period (the harmonics kept and the size of the dropped ones
    are reported by ``explain()``; a base with faster harmonics is refused by name, one that differs
    from its harmonics between the instants, as a table interpolated in t does, is warned when they
    change by more than ``_TIME_FOLD_TOL`` in a finer sampling, refused above ``SOLVE_DATA_PROBE_TOL``). Such a base has no normal
    modes: use :meth:`floquet` (Floquet exponents) and :meth:`optimal_gain` (transient growth)."""

    _TIME_SAMPLES = 64          # instants per period for the harmonics of a periodic base
    _TIME_TOL = 1e-13           # harmonics below this (relative) are dropped, declared
    _TIME_CHECKS = 256          # instants, at irrational steps, where the kept harmonics are checked
    _TIME_NAMING = (1021, 1031)  # instants that name a faster harmonic (the two must agree)
    # largest change of a harmonic, relative to the largest one, between _TIME_SAMPLES and
    # _TIME_NAMING[0] instants that is not worth a warning. Measured against an ODE: the exponent moves by
    # 0.02 to 0.3 times this change for a table, up to 3 times for a harmonic folded onto the mean, more near
    # a stability boundary
    # (relative to max(|mu|, omega)). Periodic cubic splines of 64, 128, 256 phases stay below it up to
    # harmonics 2, 4, 8.
    _TIME_FOLD_TOL = 3e-6

    def __init__(self, model, about: Mapping[Any, Any], eigenvalue: str = "s",
                 period: float | None = None, base_residual: str = "check") -> None:
        if base_residual not in ("check", "accept"):
            from ..errors import did_you_mean
            raise OptionError(f"linearize(base_residual={base_residual!r})",
                              why="'check' (default) computes the residual of the equations at the base "
                                  "state: a steady base that is not a solution is refused, a time-periodic "
                                  "one is warned; 'accept' declares a base that is knowingly not a "
                                  "solution (frozen or forced profile)",
                              fix="base_residual='check' or base_residual='accept'"
                                  + did_you_mean(str(base_residual), ("check", "accept")),
                              doc=_LIN_DOC)
        self.base_residual_mode = base_residual
        self._base_reports: dict = {}
        self._base_warned = False
        self.model = model
        names = {u.name for u in model.unknowns}
        if not isinstance(about, Mapping):
            # 6D D5: about=0 and about=[('T', 0)] were a bare AttributeError ('int' object has
            # no attribute 'items')
            raise InputTypeError(
                f"linearize(about={about!r:.80}): about is a mapping {{unknown: value}}, got "
                f"{type(about).__name__}",
                why="the base state gives a value to each unknown by name",
                fix="about={" + ", ".join(f"{u.name!r}: 0" for u in model.unknowns
                                          if u.role != "pressure") + "} (each value a number or "
                    "a function of the coordinates)",
                doc=_LIN_DOC)
        self.about = {}
        for k, v in about.items():
            n = getattr(k, "name", k)
            if n not in names:
                # list the unknowns and a dict to write (the message named
                # neither)
                from ..errors import did_you_mean
                order = [u.name for u in model.unknowns]
                raise InputTypeError(
                    f"about: {n!r} is not an unknown of the model '{model.name}'"
                    + did_you_mean(str(n), order),
                    why=f"the base state gives a value to unknowns; this model's are "
                        f"{', '.join(order)}",
                    fix="about={" + ", ".join(f"{u.name!r}: ..." for u in model.unknowns
                                              if u.role != "pressure") + "} (each value a "
                        "number or a function of the coordinates)",
                    doc=_LIN_DOC)
            if isinstance(v, (str, bytes)):
                # SECURITY.md: an expression given as text would be evaluated (it was
                # a bare TypeError from deep inside the compilation)
                raise InputTypeError(
                    f"about: {n}={v!r} is a string",
                    why="a base state is a number, a function of the coordinates or a SymPy "
                        "expression; a string would have to be evaluated as code, which Conatus "
                        "never does (SECURITY.md)",
                    fix=f"about={{{n!r}: lambda ...: ...}} or a SymPy expression", doc=_LIN_DOC)
            self.about[n] = v
        if period is not None and (isinstance(period, bool) or not (    # True: period 1
                isinstance(period, numbers.Real) and period > 0 and math.isfinite(period))):
            raise InputTypeError(f"period = {period!r}", why="the period of the base flow is a "
                                 "positive time", fix="period=1.0", doc=_LIN_DOC)
        self.period = None if period is None else float(period)
        self.eigenvalue = eigenvalue
        self.notes: list[str] = []
        self._size_note: str | None = None
        self._harmonics: dict = {}
        self._instants: dict = {}       # {base field: [the base at a few instants]}

    @staticmethod
    def _at_instant(v: Callable, args: tuple[str, ...], names: tuple[str, ...], t: float) -> Callable:
        """The time-periodic base ``v`` at the instant ``t``, a callable of every coordinate grid."""
        from ..reference.evaluate import stacked
        return lambda *g: stacked(v(**{a: g[names.index(a)] for a in args}, t=t))

    def _refuse_coupled(self, comp: Compiled, evp: Any, around: Mapping) -> None:
        """Refuse a base state that varies along a Fourier coordinate and multiplies the
        perturbation, in the user's names, where the discretization has one group per wavenumber
        (Cartesian boxes; a mapped domain couples them, a curved one has its own refusal)."""
        geo = self.model.geometry
        if comp.coordsys.kind != "Cartesian" or getattr(geo, "terrain", None) is not None:
            return
        used = {f for eq in evp.equations for side in (eq.lhs, eq.rhs) for f in side.free_fields()}
        for f, b in around.items():
            if b not in used or b.domain is None:
                continue
            along = [c for c in geo.coord_names if comp.bases[c].periodic
                     and any(k.name == c and b.domain.basis(k) is not None
                             for k in comp.coordsys.coords)]
            if along:
                rest = ", ".join([c for c in geo.coord_names if c not in along]
                                 + (["t"] if self.period is not None else []))
                c = ", ".join(along)
                raise DiscretizationError(
                    f"base state {f.name} varies along {c}, a Fourier direction: it couples "
                    "wavenumbers (not separable); not supported",
                    why=f"the normal modes are computed one wavenumber along {c} at a time, which "
                        "needs a base state that is constant along it (it is evaluated between the "
                        "grid points too)",
                    fix=(f"give a base state that does not depend on {c}"
                         + (f": about={{{f.name!r}: lambda {rest}: ...}}" if rest else "")
                         + ", or simulate the model from this base state plus a small perturbation "
                           "and read the growth rate from the run"),
                    doc=_LIN_DOC)

    def _base_args(self, n: str, v: Callable, names: tuple[str, ...]) -> tuple[tuple[str, ...], bool]:
        """(coordinate arguments, depends on t) of a base callable; ``t`` needs ``period=``."""
        import inspect
        try:
            params = [p.name for p in inspect.signature(v).parameters.values()]
        except (TypeError, ValueError):
            params = []
        if "t" in params and "t" not in names:
            if self.period is None:
                raise InputTypeError(f"base state {n} depends on t but no period is given",
                                     why="a time-dependent base flow is analysed as a periodic "
                                         "one (Floquet, transient growth)",
                                     fix=f"m.linearize(about={{{n}: ...}}, period=1.0)", doc=_LIN_DOC)
            args = tuple(p for p in params if p != "t")
            bad = [a for a in args if a not in names]
            if bad:
                raise InputTypeError(f"base state {n}: argument(s) {bad} are neither coordinates "
                                     f"{names} nor t", fix=f"lambda {', '.join(names)}, t: ...",
                                     doc=_LIN_DOC)
            return args, True
        return _coord_args(v, names, f"base state {n}"), False

    def _time_harmonics(self, comp, n: str, v: Callable, args: tuple[str, ...],
                        names: tuple[str, ...]) -> tuple[dict[int, Callable], str, float, set[str]]:
        """Harmonics {m: U_m(coords)} of a t-dependent base, U = Σ_m U_m e^{2πimt/P}, from
        ``_TIME_SAMPLES`` instants, a note, the largest amplitude, and the periodic coordinates along
        which a harmonic varies on the grid; the kept set is decided on
        the reference grid. Harmonics |m| above a quarter of the instants are refused, and so is a
        base far from its harmonics between the instants (cos(2π 64 t/P) is 1 at all of them)."""
        from ..reference.evaluate import stacked
        from ..reference.transforms import grid as _grid
        Q, P = self._TIME_SAMPLES, self.period
        ts = P * np.arange(Q) / Q

        def at(grids, t):
            return stacked(v(**{a: grids[names.index(a)] for a in args}, t=t))

        def coeffs(grids):
            vals = np.stack([np.asarray(at(grids, t), dtype=complex) for t in ts])
            return np.fft.fft(vals, axis=0) / Q            # index m mod Q
        grids = []
        for i, c in enumerate(names):
            g = np.asarray(_grid(comp.bases[c], dealias=False))
            sh = [1] * len(names)
            sh[i] = g.size
            grids.append(g.reshape(sh))
        C = coeffs(grids)
        # every harmonic of the Q samples, the Nyquist one (m = -Q/2) included: it used to be
        # left out of both the kept and the dropped sets, so a base with content there was
        # truncated without a word; now it is refused as aliased
        ms = np.arange(-Q // 2, Q // 2)
        amp = np.array([np.abs(C[m % Q]).max() for m in ms])
        big = amp.max() if amp.size else 0.0
        require_finite(amp, f"base state {n}, its harmonics in time",
                       cause="the function is not defined at some point or instant of the period", doc=_LIN_DOC)
        if not big > 0:
            raise InputTypeError(f"base state {n} is zero at every sampled time",
                                 fix=f"about={{{n}: 0}}", doc=_LIN_DOC)
        keep = ms[amp > self._TIME_TOL * big]
        if np.abs(keep).max() > Q // 4:
            m = max((m for m in keep if abs(m) > Q // 4), key=lambda m: amp[m + Q // 2])
            raise self._too_fast(n, at, grids, np.abs(C[m % Q]))
        checked = self._between_instants(n, at, grids, {int(m): C[m % Q] for m in keep}, big)
        drop = float(amp[amp <= self._TIME_TOL * big].max(initial=0.0) / big)
        out = {}
        for m in keep:
            def data(*g, m=int(m)):
                return coeffs(g)[m % Q]
            data.spectrum = coeffs             # every harmonic at once, for a sum of them
            out[int(m)] = data
        note = (f"{n} = sum_m {n}_m e^(2 pi i m t/P), P = {P:g}: harmonics m = "
                f"{', '.join(str(int(m)) for m in keep)} from {Q} instants per period (largest "
                f"dropped harmonic {drop:.1e} relative; {checked})")
        moves = set()
        for i, c in enumerate(names):
            ax = C.ndim - len(names) + i
            if comp.bases[c].periodic and C.shape[ax] > 1 and np.abs(
                    C - np.take(C, [0], axis=ax)).max() > SOLVE_DATA_PROBE_ROUNDING * big:
                moves.add(c)
        return out, note, float(big), moves

    def _between_instants(self, n: str, at: Callable, grids: list, kept: Mapping[int, np.ndarray],
                          big: float) -> str:
        """Compare the base with its kept harmonics at ``_TIME_CHECKS`` instants between the
        samples. The difference itself says little: a table of 64 phases passes through every instant
        read, so its harmonics are good although it differs between them. The harmonics are then read
        again at ``_TIME_NAMING[0]`` instants: a change above ``_TIME_FOLD_TOL`` of the largest amplitude
        is an UnderResolvedWarning, above SOLVE_DATA_PROBE_TOL a refusal. A difference above
        SOLVE_DATA_PROBE_TOL is an UnderResolvedWarning too, whatever the change.
        Returns what was checked, for the notes."""
        ms = np.array(list(kept))
        U = np.stack(list(kept.values()))
        worst, where = 0.0, None
        for frac in np.mod((np.arange(self._TIME_CHECKS) + 1) * SOLVE_GOLDEN_STEP, 1.0):
            try:
                val = at(grids, self.period * frac)
            except Exception as err:  # noqa: BLE001 -- user code between its samples: stated
                return f"not checked between them: {type(err).__name__} there"
            gap = np.abs(np.tensordot(np.exp(2j * np.pi * ms * frac), U, axes=1) - val)
            top = float(gap.max(initial=0.0))
            if not math.isfinite(top):
                return "not checked between them: non-finite values there"
            if top > worst:
                worst, where = top, gap
        said = f"the base agrees with them to {worst / big:.1e} at {self._TIME_CHECKS} other instants"
        if where is None or worst <= SOLVE_DATA_PROBE_FLOOR * big:
            return said
        try:
            change = self._harmonics_change(at, grids, kept) / big
            said += f"; read at {self._TIME_NAMING[0]} instants, they change by {change:.1e}"
        except Exception as err:  # noqa: BLE001 -- as above; the difference bounds the change
            change = worst / big
            said += (f"; the base raises {type(err).__name__} at one of {self._TIME_NAMING[0]} instants, so the "
                     "change of its harmonics is not known")
        if not change <= SOLVE_DATA_PROBE_TOL:                  # NaN too
            raise self._too_fast(n, at, grids, where)
        self._base_change = max(self._base_change, change)
        # a gap this large is said whatever the change: a harmonic in step with both samplings changes nothing
        if change > self._TIME_FOLD_TOL or worst > SOLVE_DATA_PROBE_TOL * big:
            from ..errors import UnderResolvedWarning, warn_user
            warn_user(f"base state {n} is not resolved in t by the {self._TIME_SAMPLES} instants per period at "
                      f"which its harmonics are read: {said} (relative to the largest one; said above a "
                      f"change of {self._TIME_FOLD_TOL:g}, or when the base differs by more than "
                      f"{SOLVE_DATA_PROBE_TOL:g}). The exponents and gains carry an error: explain() gives an "
                      "estimate of it, too small near a stability boundary. A table "
                      "interpolated linearly in t does this (use a periodic cubic spline), and so does weak "
                      f"content above harmonic {self._TIME_SAMPLES // 4}. Nothing was changed.",
                      UnderResolvedWarning)
        return said

    def _harmonics_change(self, at: Callable, grids: list, kept: Mapping[int, np.ndarray]) -> float:
        """Largest change of a harmonic |m| <= a quarter of ``_TIME_SAMPLES`` when the base is read at
        ``_TIME_NAMING[0]`` instants (a prime: no table or fast harmonic is in step with both)."""
        M, top = self._TIME_NAMING[0], self._TIME_SAMPLES // 4
        ms = np.arange(-top, top + 1)
        fine: Any = 0.0
        for j in range(M):
            val = np.asarray(at(grids, self.period * j / M))
            fine = fine + np.multiply.outer(np.exp(-2j * np.pi * ms * j / M) / M, val)
        return max(float(np.abs(fine[i] - kept.get(int(m), 0.0)).max()) for i, m in enumerate(ms))

    def _too_fast(self, n: str, at: Callable, grids: list, size: np.ndarray) -> InputTypeError:
        """The refusal of a base with harmonics above a quarter of the ``_TIME_SAMPLES`` instants.
        The harmonic is read at the grid point where ``size`` is largest, from two finer
        samplings that must agree."""
        Q, P = self._TIME_SAMPLES, self.period
        nd = len(grids)
        idx = np.unravel_index(int(np.argmax(size)), size.shape)
        part = int(idx[0]) if size.ndim == nd + 1 else 0
        idx = (0,) * (nd - size.ndim) + tuple(idx)[-nd:]
        point = [np.ravel(g)[j].reshape([1] * nd) for g, j in zip(grids, idx, strict=True)]
        seen = []
        for M in self._TIME_NAMING:
            vals = [complex(np.ravel(at(point, P * j / M))[part]) for j in range(M)]
            c = np.abs(np.fft.fft(vals)) / M
            m = np.abs(np.rint(np.fft.fftfreq(M) * M).astype(int))
            fast = np.where(m > Q // 4, c, 0.0)
            # the slowest of those about as large as the largest: equal ones differ by rounding only
            seen.append((int(m[fast >= 0.9 * fast.max()].min()), np.unique(m[(c > SOLVE_DATA_PROBE_FLOOR * c.max()) & (m > 0)])))
        name = seen[0][0] if 0 < seen[0][0] == seen[1][0] else None
        fix = (f"give a base flow whose harmonics stop at |m| = {Q // 4} (a table in t: join {Q}, {2 * Q}, "
               f"... equally spaced phases by a periodic cubic spline)")
        step = int(np.gcd.reduce(seen[0][1])) if name is not None and seen[0][1].size else 1
        if step > 1 and seen[0][1].max() // step <= Q // 4:
            fix = (f"the base repeats {step} times per period: pass period = {P:g}/{step} (its harmonics "
                   f"are then m = {', '.join(str(int(m) // step) for m in seen[0][1])})")
        return InputTypeError(
            f"base state {n} is not resolved in t: "
            + (f"harmonic m = {name} of e^(2 pi i m t/P), P = {P:g}, found" if name is not None else
               f"content above harmonic m = {min(self._TIME_NAMING) // 2} of e^(2 pi i m t/P), "
               f"P = {P:g}, or a jump, found"),
            why=f"Conatus reads the harmonics of a periodic base at {Q} instants per period (a fixed "
                f"number) and holds those with |m| <= {Q // 4}; a faster one is aliased onto a slow "
                "one or onto the mean", fix=fix, doc=_LIN_DOC)

    def compile(self, N: Any, dealias: Any = None):
        """(EVP, ncc, compiled IVP) at resolution ``N``; the harmonics of a time-periodic base are
        in ``self.harmonics`` ({base field: {m: data}}, empty for a steady base)."""
        from ..linearize import linearize
        comp = self.model.compile(N, dealias)
        if comp.kind != "IVP":
            raise OptionError("linearize(): the model has no dt(): it is already steady/linear",
                              doc=_LIN_DOC)
        geo = self.model.geometry
        names = geo.coord_names
        around, ncc = {}, dict(comp.ncc)
        self.notes = []
        self._harmonics = {}
        self._instants = {}
        self._base_change = 0.0
        for n, v in self.about.items():
            f = comp.fields[n]
            if isinstance(v, numbers.Number) and v == 0:
                around[f] = Zero(f.tensorsig)
                self.notes.append(f"{n} = 0 about the zero field")
                continue
            periodic = False
            what = f"base state {n}"
            if isinstance(v, numbers.Number):
                v = (lambda c0: (lambda *g: np.asarray(c0)))(v)
                args = ()
            else:
                args, periodic = self._base_args(n, v, names)
            if periodic:
                harm, note, scale, moves = self._time_harmonics(comp, n, v, args, names)
                # the coordinate dependence is that of the base at a few instants: the sum of the
                # amplitudes |U_m| hid that of a travelling wave cos(x - 2 pi t)
                looks = [self._at_instant(v, args, names, phase * self.period)
                         for phase in BASE_PROBE_PHASES]
            else:
                data = _on_all_grids(v, args, names)
                looks, scale, moves = [data], 0.0, set()
            count = f.tensorsig[0].dim if f.rank == 1 else 1
            found = {c for look in looks
                     for c in self._dependence(comp, look, args, what, f.rank, count, scale, self.notes)}
            found |= moves                # a base may vanish at every one of the few instants
            keep = tuple(c for c in args if c in found)
            dom = Domain(comp.coordsys, [comp.bases[c] for c in names if c in keep])
            bsym = None
            if comp.symmetry is not None:      # sine/cosine axis: the base state's checked parity
                if periodic:
                    raise OptionError("a time-periodic base on a sine/cosine axis",
                                      why="the parity of each time harmonic is not checked",
                                      fix="use a periodic or walls axis", doc=_LIN_DOC)
                from .sincos import data_parity, reflection
                R = reflection(geo, comp.coordsys)
                p, _, left = data_parity(comp, data, f.rank, f"base state {n}", R=R)
                if left is not None:
                    raise left[1]
                bsym = {R: p}
            b = (VectorField(f"{n}0", dom, symmetry=bsym) if f.rank == 1
                 else Field(f"{n}0", dom, symmetry=bsym))
            around[f] = b
            dropped = [c for c in args if c not in keep]
            if periodic:
                self._harmonics[b] = harm
                self._instants[b] = looks
                self.notes.append(note + (f"; constant along {', '.join(dropped)} to rounding"
                                          if dropped else ""))
                continue
            ncc[b] = data
            self.notes.append(f"{n} = {n}0({', '.join(keep)}), a non-constant coefficient"
                              + (f"; constant along {', '.join(dropped)} to rounding, so it "
                                 "is taken independent of it" if dropped else ""))
        s = Parameter(self.eigenvalue, dtype=complex)
        sym = None
        if comp.symmetry is not None:
            # sine/cosine axis: the perturbations live in the same parity subspace (it is the
            # discretization, not a restriction); names follow linearize's prefix "d"
            from ..ir import SymmetrySubspace
            sym = SymmetrySubspace(*comp.symmetry.generators,
                                   **{"d" + k: v for k, v in comp.symmetry.parities.items()})
            self.notes.append("perturbations in the sine/cosine parity subspace of the model "
                              "(same parities as the unknowns)")
        evp = linearize(comp.problem, around, s, symmetry=sym)
        self._refuse_coupled(comp, evp, around)
        self._check_base(comp, N, dealias, around, ncc)
        # res.mode(i) shows the perturbation variables ("du") under the unknowns' names ("u")
        evp.mode_names = {"d" + u.name: u.name for u in self.model.unknowns}
        # growth convention (normal modes exp(s t): growth = Re s, whatever the name of s): set
        # by conatus.linearize itself, one sentence for both layers
        if comp.time is not None:
            # (native2): a coefficient written with t in the equations (a base
            # flow in the right-hand side, cos(t)*Uc*dx(u)) used to be frozen silently at the
            # Parameter's value t = 0 here: the "normal modes" were those of the frozen profile.
            hit = [i for i, eq in enumerate(evp.equations)
                   if comp.time in eq.lhs.free_parameters() | eq.rhs.free_parameters()]
            if hit:
                raise OptionError(
                    f"linearize(): the linearized equations {hit} depend on the time t",
                    why="the model writes a time-dependent coefficient of the unknowns in its "
                        "equations (e.g. a base flow cos(t)*U(y) in the right-hand side); "
                        "linearizing would freeze it at t = 0",
                    fix="write the model for the full field without the base flow and pass the "
                        "base as about={u: lambda y, t: ...}, period=P (Floquet, transient "
                        "growth), e.g. cn.problems.native.this case_floquet", doc=_GROWTH_DOC)
        # a given field that only enters a source term (the
        # forcing of Kolmogorov flow) leaves with the linearization; passing its data on made
        # discretize refuse "ncc given for field(s) not used by the problem"
        used = set()
        for eq in evp.equations:
            used |= eq.lhs.free_fields() | eq.rhs.free_fields()
        gone = [f for f in ncc if f not in used]
        for f in gone:
            del ncc[f]
        if gone:
            self.notes.append("given field(s) " + ", ".join(sorted(f.name for f in gone))
                              + " only in source terms: absent from the linearized equations")
        return evp, ncc, comp

    def _check_base(self, comp: Compiled, N: Any, dealias: Any, around: Mapping,
                    ncc: Mapping) -> None:
        """Y11: the steady residual of the base state, in the
        notes (explain()); above BASE_RESIDUAL_TOL and not declared (``base_residual='accept'``),
        a refusal since 0.3 (an OptionError). Python hides
        those outside ``__main__``."""
        from ..tolerances import BASE_RESIDUAL_TOL
        # the residual depends on everything the problem is compiled from, not only (N, dealias):
        # keyed on all of it (earlier versions: after m.params["F"] = 0 the cached residual of
        # the forced flow still said "a steady solution")
        # What a user callable returns is in no key: the residual is kept with the calls that entered
        # it, and used again when each of them still gives the same bits (one evaluation).
        from .._calls import Record, Session
        key = self._base_key(comp, N, dealias, ncc)
        report, calls = self._base_reports.pop(key, (None, None))    # put back last: most recent
        # a time-periodic base is held by the key, and the conditions do not enter its residual
        if report is None or (self.period is None and not calls.same(Session())):
            calls = Record()
            with calls.recording():
                report = self._base_residual(comp, around, ncc)
        if key is not None:
            self._base_reports[key] = report, calls
            for old in list(self._base_reports)[:-_BASE_REPORTS]:        # a scan keeps the last ones
                self._base_reports.pop(old, None)
        worst, where, how = report
        if worst is None:
            line = ("base state: residual not computed (" if self.period is not None else
                    "base state: steady residual not computed (") + how + ")"
            self.notes.append(line)
            if "not judged" in how and self.base_residual_mode != "accept":
                from ..errors import BaseStateWarning, warn_user
                warn_user(line + ". Whether this base solves the equations is not known (base_residual='accept' "
                          "declares it). Nothing was changed.", BaseStateWarning)
            return
        if not np.isfinite(worst):
            raise InputTypeError(
                f"linearize: the residual of the base state cannot be evaluated: the {where} has NaN or "
                "infinite values at the base" + (f"; not finite on the grid: {how}" if how else ""),
                why="nothing can be said of a base state whose equations, sources or wall values are not finite: "
                    "a function is not defined at some point (a logarithm, a root of a negative number, a "
                    "division by zero)",
                fix="give a source, a wall value and a base state that are finite over the whole domain",
                doc=_LIN_DOC)
        if self.period is not None:
            self._say_moving_residual(worst, where, how, BASE_RESIDUAL_TOL)
            return
        line = (f"base state: steady residual {worst:.1e} (largest relative residual of the "
                f"equations and boundary conditions at the base, {how}; worst: {where})")
        if worst <= BASE_RESIDUAL_TOL:
            self.notes.append(line + f": a steady solution to BASE_RESIDUAL_TOL = "
                              f"{BASE_RESIDUAL_TOL:g}")
            return
        if self.base_residual_mode == "accept":
            self.notes.append(line + ": not a steady solution, declared (base_residual='accept')")
            return
        msg = (line + f": NOT a steady solution (above BASE_RESIDUAL_TOL = {BASE_RESIDUAL_TOL:g}),"
               " so these are not the normal modes of a flow that exists")
        raise OptionError(msg, why="an eigenvalue about a state that does not solve the equations "
                                   "says nothing about that flow",
                          fix="check the base (sign, boundary values, forcing); give 0 for a component "
                              "that is zero up to the error of a computed base; or declare a frozen "
                              "or forced base with linearize(..., base_residual='accept')")

    def _say_moving_residual(self, worst: float, where: str, how: str, tol: float) -> None:
        """The note, and above ``tol`` the BaseStateWarning, on the residual of a base with a period.
        A warning and not a refusal: a flow held by a force the model does not write is a common base."""
        line = (f"base state: residual {worst:.1e} of the time-dependent equations (dU/dt included, "
                f"largest relative residual at {len(BASE_PROBE_PHASES)} instants of the period, boundary "
                f"conditions left out, {how}; worst: {where})")
        if worst <= tol:
            self.notes.append(line + f": a solution to BASE_RESIDUAL_TOL = {tol:g}")
        elif self.base_residual_mode == "accept":
            self.notes.append(line + ": not a solution, declared (base_residual='accept')")
        else:
            from ..errors import BaseStateWarning, warn_user
            line += f": NOT a solution of this model's equations (above BASE_RESIDUAL_TOL = {tol:g})"
            self.notes.append(line)
            warn_user(line + ". This base is held by a force that the model does not contain. A force that does "
                      "not depend on the unknowns changes "
                      "neither the exponents nor the gains: write it in the equations, or pass "
                      "linearize(..., base_residual='accept'). Otherwise check the base: sign, units, period, "
                      "precision, the grid it was computed on, and N (a base that the grid does not resolve has "
                      "a residual too). Nothing was changed.", BaseStateWarning)

    def _base_key(self, comp: Compiled, N: Any, dealias: Any, ncc: Mapping) -> tuple | None:
        """Cache key of the base residual: the resolution, the parameter values, the equation
        and condition texts and values, and the grid values of every non-constant coefficient
        (base state and given fields, evaluated now: a callable whose data changed in place
        gives a new key), with the compiled equations themselves (named operators replaced). A
        callable value of a condition is held by the key, by identity: what it returns is compared
        by the caller, as for a user function. None: the residual is computed again at every call,
        since a coefficient has no reference grid."""
        import hashlib

        from ..reference.evaluate import stacked
        from ..reference.transforms import grid as _grid

        def digest(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                return (v.shape, str(v.dtype), hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest())
            if isinstance(v, (list, tuple)):
                return tuple(digest(x) for x in v)
            if callable(v):
                return ("callable", _ById(v))
            return repr(v)

        names = comp.model.geometry.coord_names
        try:
            grids = []
            for i, c in enumerate(names):
                g = np.asarray(_grid(comp.bases[c], dealias=False))
                sh = [1] * len(names)
                sh[i] = g.size
                grids.append(g.reshape(sh))
        except (NotImplementedError, KeyError):
            grids = None
        coeffs = []
        for f, v in ncc.items():
            if callable(v):
                try:
                    d = digest(stacked(v(*grids)))
                except Exception:  # noqa: BLE001 -- no reference grid, or another grid convention
                    return None
            else:
                d = digest(v.data if hasattr(v, "layout") else v)
            coeffs.append((getattr(f, "name", repr(f)), d))
        for f, h in self._harmonics.items():               # a time-periodic base is not in ``ncc``
            if grids is None:
                return None
            C = next(iter(h.values())).spectrum(grids)
            coeffs.append((f.name, (self.period, tuple(h), digest(C))))
        m = self.model
        conditions = tuple((c.boundary, c.text, c.unknown, digest(c.value), c.into)
                           for c in m.conditions)
        return (tuple((eq.lhs._key, eq.rhs._key) for eq in comp.problem.equations),
                repr(N), repr(dealias), repr(sorted(dict(m.params or {}).items())),
                repr(sorted(dict(comp.overrides or {}).items())),
                tuple(m.eqs), conditions, tuple(sorted(coeffs, key=lambda t: t[0])))

    def _base_residual(self, comp: Compiled, around: Mapping, ncc: Mapping
                       ) -> tuple[float | None, str, str]:
        """(largest relative residual, where, how) of the steady equations at the base state:
        dt() terms dropped, every equation and boundary condition evaluated at the base on the
        discretization of ``comp``; the unknowns without a base value (pressure, taus, unknowns
        that enter linearly) are fitted by least squares. Per component of each equation, the residual
        is relative to the largest of its terms at the base. (None, '', why) when it does not apply."""
        if comp.symmetry is not None:
            return None, "", "sine/cosine axis"
        if self.period is None and comp.time is not None and any(
                comp.time in eq.lhs.free_parameters() | eq.rhs.free_parameters()
                for eq in comp.problem.equations):
            return None, "", "the equations depend on t"
        # the residual is assembled from the Cartesian plan's grid data and group layouts; on the
        # polar, spherical and mapped plans it printed an internal AttributeError
        from ..discretize.terrain_plan import has_terrain
        kind = comp.problem.variables[0].domain.coordsys.kind if comp.problem.variables else ""
        if kind in ("Polar", "Cylindrical", "S2", "Spherical") or has_terrain(comp.problem):
            return None, "", ("not implemented on curved and mapped geometries; check the base "
                              "state by evaluating its equations, or by a time run started from it")
        from ..tolerances import BASE_RESIDUAL_TOL as tol
        try:
            if self.period is not None:
                return self._moving_residual(comp, around, ncc)
            plans: list = []
            report = self._steady_residual(comp, around, ncc, plans)
            return report if report[0] <= tol or not np.isfinite(report[0]) else self._without_idle(comp, around, ncc, report, plans[0], tol)
        except Exception as exc:  # noqa: BLE001 -- a detection: say why it did not run, never fail the solve
            return None, "", f"{type(exc).__name__}: {(str(exc).splitlines() or ['no message'])[0][:160]}"

    def _without_idle(self, comp: Compiled, around: Mapping, ncc: Mapping, report: tuple, plan: Any,
                      tol: float) -> tuple[float, str, str]:
        """The ``report`` of a base that fails, or that of the base without the velocity components that do
        not matter to the linear operator (_IDLE_COMPONENT), when that one passes."""
        names = {"d" + u.name for u in self.model.unknowns}
        data, said = dict(ncc), []
        for v, b in around.items():
            if b.is_zero() or v.rank != 1 or not callable(ncc.get(b)):
                continue
            values = plan._as_grid(b, ncc[b])
            size = np.abs(values).reshape(values.shape[0], -1).max(axis=1)
            order = [int(c) for c in np.argsort(size) if size[c] > 0]
            # the smallest components together, as many as can be: with one at a time the error of v was
            # compared with the coefficients that the error of w brings
            for n in range(len(order), 0, -1):
                small, one = order[:n], []
                self._steady_residual(comp, around, {**ncc, b: _without(ncc[b], small)}, one)
                weight = _weight_in_operator(plan, one[0], names)
                # weight 0: too small to enter the matrices, or a field the operator does not hold
                if weight <= _IDLE_COMPONENT and (weight > 0 or size[small[-1]] <= _QUIET_COMPONENT * size.max()):
                    data[b] = _without(ncc[b], small)
                    said += [f"{v.name}_{self.model.geometry.coord_names[c]} (at most {weight:.0e} of the other "
                             "coefficients of a row)" for c in sorted(small)]
                    break
        if not said:
            return report
        worst, where, how = self._steady_residual(comp, around, data)
        if not worst <= tol:
            return report
        # the operator the user gets is built from the base as given (``ncc`` is not touched)
        return worst, where, (how + "; taken as 0 in this residual only, for they do not matter to the linear "
                              "operator: " + ", ".join(said) + f"; residual of the base as given {report[0]:.1e}, "
                              f"with 0 there {worst:.1e}")

    def _steady_residual(self, comp: Compiled, around: Mapping, ncc: Mapping, plans: list | None = None
                         ) -> tuple[float, str, str]:
        """Residual F(U) of the steady equations at the base U, from the problem that the
        linearization already discretizes: J d = -F(U) with J = F'(U) (same base fields, same
        non-constant coefficients as the eigenproblem) and F(U) evaluated with every unknown
        without a base value set to 0; those unknowns (pressure, taus) then enter F linearly, so
        min over them of |F(U) + J_free d_free| is a least-squares problem per group."""
        import scipy.sparse as sp

        from ..discretize import discretize
        from ..ir import expr as E
        from ..ir.problem import LBVP, _terms
        pb = comp.problem
        V = frozenset(pb.variables)
        pert = {v: E.Field("d" + v.name, v.domain, v.tensorsig, v.dtype) for v in pb.variables}
        # unknowns at 0 (no base value, or a zero base): every term holding one vanishes at the
        # base (the terms are polynomial in the unknowns) and is left out; the others are
        # evaluated with the base fields (integ(0) has no domain to integrate over)
        zero = frozenset(v for v in pb.variables if v not in around or around[v].is_zero())
        at_base = {v: b for v, b in around.items() if v not in zero}

        def value_at_base(terms):
            kept = [t for t in terms if not (t.free_fields() & zero)]
            return E.add(*kept).substitute(at_base) if kept else None

        def nodt(e):
            m = {n: Zero(n.tensorsig) for n in e.walk() if isinstance(n, E.TimeDerivative)}
            return e.substitute(m) if m else e
        total = LBVP(list(pert.values()), name=f"steady residual of {pb.name}")
        texts, terms, linear = [], [], []
        for eq in pb.equations:
            F = nodt(E.add(eq.lhs, E.neg(eq.rhs)))
            J = F.linearize(dict(around), pert)
            ft = value_at_base(_terms(F))
            total.add_equation((J, 0 if ft is None else E.neg(ft)))
            kept = [t for t in _terms(F) if not t.is_zero() and not t.free_fields() & zero]
            terms.append([t.substitute(at_base) for t in kept])
            linear.append([t.substitute(at_base) for t in kept if t.degrees(V) == frozenset({1})])
            texts.append(_without_taus(str(eq)))

        used = {f for eq in total.equations for f in eq.lhs.free_fields() | eq.rhs.free_fields()}
        plan = discretize(total, ncc={f: d for f, d in ncc.items() if f in used} or None)
        if plans is not None:
            plans.append(plan)
        used |= {f for ts in terms for t in ts for f in t.free_fields()}
        gdata = {f: plan._as_grid(f, d) for f, d in ncc.items() if f in used}
        lost = {f for f, d in gdata.items() if not np.all(np.isfinite(d))}     # the data to blame
        amplitude = max([0.0] + [float(np.abs(d).max()) for d in gdata.values()])
        # evaluated on the full domain: the right-hand side of a boundary condition holds the
        # trace of a base field here (T0(z=-0.5)), which the evaluator of the boundary
        # domain alone cannot sample
        from ..reference.evaluate import ReferenceEvaluator
        ev = ReferenceEvaluator(plan.domain)

        def coefficients(exprs, at):
            """One expression per equation (None: nothing), as the coefficients of its rows."""
            out = []
            for e, eq in zip(exprs, total.equations, strict=True):
                v = 0.0 if e is None else ev.evaluate(e, at, plan.params)
                g_ = np.broadcast_to(v, plan._grid_shape(eq.domain, eq.lhs.tensorsig)).copy()
                out.append(plan._to_coeffs(g_, eq.domain, eq.lhs.rank))
            return out

        def one_by_one(lists, at):
            """The k-th term of every equation, for each k."""
            return [coefficients([ts[k] if k < len(ts) else None for ts in lists], at)
                    for k in range(max(map(len, lists), default=0))]
        rhs = [eq.rhs for eq in total.equations]
        rt, rt_moved = coefficients(rhs, gdata), coefficients(rhs, _rounded(gdata, at_base.values()))
        # each term by itself: the sum of linear terms that balance each other (an inclined layer, Ekman) is
        # the residual, not its scale
        parts = one_by_one(terms, gdata)
        for i, eq in enumerate(total.equations):
            if not all(np.all(np.isfinite(r[i])) for r in [rt, *parts]):
                # every comparison below is false for NaN: no residual, and the data that are to blame
                held = {f for t in [eq.lhs, eq.rhs, *terms[i]] for f in t.free_fields()}
                kind = "equation" if eq.domain == plan.domain else "boundary condition"
                return np.nan, f"{kind} {texts[i][:80]}", ", ".join(sorted(f.name for f in held & lost))
        # and the size these terms have for a smooth base of the same size: in plane Couette flow they are
        # all 0, and the rounding of a computed base would be compared with itself
        reach = one_by_one(linear, _smooth(gdata, at_base.values(), plan.domain))
        given = {"d" + n for n in self.about}
        free_names = [v.name for v in plan.variables if v.name not in given]
        worst, where = 0.0, "-"
        solved, largest = [], 0.0
        for g in _busy_groups(plan, [rt, *parts]):
            gm = plan._assemble(g)
            b = plan._group_rhs(g, rt, gm)                       # -F(U), free unknowns at 0
            size = np.max([np.abs(plan._group_rhs(g, r, gm)) for r in parts], axis=0, initial=0.0)
            A = sp.csr_matrix(gm.L)
            free = [np.arange(vl.offset, vl.offset + vl.size)
                    for vl in plan.var_layouts(g) if vl.name in free_names]
            Jd = np.zeros_like(b)
            noise = np.abs(plan._group_rhs(g, rt_moved, gm) - b)
            if free:
                Jd, fuzz = _fit_by_blocks(A[:, np.concatenate(free)], b)
                noise = np.maximum(noise, fuzz)
            size = np.maximum(size, np.abs(Jd))
            largest = max(largest, float(size.max(initial=0.0)))
            size = np.max([size, *(np.abs(plan._group_rhs(g, r, gm)) for r in reach)], axis=0)
            solved.append((g, b, size, Jd, noise))
        # rounding floor: an equation whose terms all vanish at the base (div u with u = 0, the
        # pressure gauge) holds the rounding of the least-squares fit, and so does a whole group
        # the base has no content in (k != 0 about a profile). A residual below 1e3 eps x the
        # largest term of ANY group is that rounding, not a defect. A boundary condition is also
        # measured against the base's own size: u = 0 at a wall sums coefficients of size U to
        # rounding of U, whatever the size of the terms of the equations (2/Re for a channel).
        # Measured against the terms alone, an exact base was refused at about half of the
        # resolutions. A component of a vector equation has its own rounding (that of its terms at a base
        # moved by rounding, and of its block of the fit): the largest term of any group hid a wrong
        # velocity of a thin fluid under a large load (Re = 1e4, load 1e6).
        floor = 1e3 * np.finfo(float).eps * largest
        floor_bc = max(floor, 1e3 * np.finfo(float).eps * amplitude)
        is_bc = [eq.domain != plan.domain for eq in total.equations]
        for g, b, size, Jd, noise in solved:
            r = Jd - b                                          # F(U) + J_free d_free
            els = plan.eq_layouts(g)
            low = np.full(r.size, floor)
            for i, el in enumerate(els):
                rows = slice(el.offset, el.offset + el.size)
                if is_bc[i]:
                    low[rows] = floor_bc
                elif el.ncomp > 1:
                    low[rows] = noise[rows]
            worst, where = _worst_component(((texts[i], el) for i, el in enumerate(els)), r, size, low,
                                            (worst, where))
        # the user's unknowns by name; the automatic boundary (tau) variables are not shown
        names_u = {u.name for u in self.model.unknowns}
        free_shown = [n[1:] for n in free_names if n[1:] in names_u]
        taus = len(free_shown) < len(free_names)
        how = ("fitted by least squares: " + ", ".join(free_shown + (
            ["the automatic boundary terms"] if taus else []))) if free_names else \
            "every unknown given"
        return worst, where, how

    def _moving_residual(self, comp: Compiled, around: Mapping, ncc: Mapping
                         ) -> tuple[float | None, str, str]:
        """Largest relative residual of the time-dependent equations at a time-periodic base, over
        ``BASE_PROBE_PHASES``: dU/dt is exact from the harmonics, the unknowns without a base value
        (pressure, taus) are fitted by least squares at each instant, except the constant of a gauge
        (it would absorb a uniform divergence). The boundary conditions are left out: those of the
        model are the perturbation's. Per component of each
        equation, relative to the largest of its terms. An equation that holds an unknown that evolves
        and has no base value is not judged."""
        import scipy.sparse as sp

        from ..discretize import discretize
        from ..ir import expr as E
        from ..ir.problem import LBVP, _terms
        from ..reference.evaluate import ReferenceEvaluator
        pb = comp.problem
        pert = {v: E.Field("d" + v.name, v.domain, v.tensorsig, v.dtype) for v in pb.variables}
        zero = frozenset(v for v in pb.variables if v not in around or around[v].is_zero())
        at_base = {v: b for v, b in around.items() if v not in zero}
        rate = {v: E.Field(b.name + "t", b.domain, b.tensorsig, b.dtype)
                for v, b in at_base.items() if b in self._harmonics}
        slope = {v: rate.get(v, Zero(v.tensorsig)) for v in pb.variables}
        sums = [E.add(eq.lhs, E.neg(eq.rhs)) for eq in pb.equations]
        dts = [[n for n in F.walk() if isinstance(n, E.TimeDerivative)] for F in sums]
        evolved = [{v for n in ns for v in n.free_fields() if v in pert} for ns in dts]
        lost = {v for vs in evolved for v in vs if v not in around}
        users = {v for v in pb.variables if v.name in {u.name for u in self.model.unknowns}}
        if self._only_coefficients(sums, evolved, set(at_base), users):
            names = ", ".join(sorted(v.name for v in at_base))
            return None, "", (f"{names}: coefficient of a problem that is linear about zero, its own "
                              "equation does not enter the others")
        free = {pert[v] for v in zero if v not in around and v not in lost}
        total = LBVP(list(pert.values()), name=f"residual of {pb.name}")
        terms, texts = [], []
        for F, ns, eq in zip(sums, dts, pb.equations, strict=True):
            still = F.substitute({n: Zero(n.tensorsig) for n in ns}) if ns else F
            now = F.substitute({n: n.args[0].substitute(slope) for n in ns}) if ns else F
            terms.append([t.substitute(at_base) for t in _terms(now)
                          if not t.is_zero() and not t.free_fields() & zero])
            # the unknowns that are fitted enter with their coefficients; of the others only the
            # constant-coefficient terms are kept: they give the size of the rounding of the base, and
            # the products with the base would cost its expansion on the grid
            fitted = [t for t in _terms(still.linearize(dict(around), pert)) if t.free_fields() & free]
            others = [t.substitute(pert) for t in _terms(still) if t.is_linear_in(pert)]
            others = [t for t in others if not t.is_zero() and not t.free_fields() & free]
            lhs = [*fitted, *others] or [n.args[0].substitute(pert) for n in ns[:1]]
            total.add_equation((E.add(*lhs) if lhs else still.linearize(dict(around), pert), 0))
            texts.append(_without_taus(str(eq)))
        in_matrix = {f for eq in total.equations for f in eq.lhs.free_fields()}
        judged = [i for i, F in enumerate(sums) if not F.free_fields() & lost]
        gauges = {f"tau_{v.name}" for v in users if v.rank == 0}
        names = {f.name for f in free if not (f.name[1:] in gauges and not f.domain.bases)}
        worst, where, plan = 0.0, "-", None
        moves = bool(self._harmonics) or comp.time is not None
        for phase in BASE_PROBE_PHASES if moves else BASE_PROBE_PHASES[:1]:
            data = dict(ncc)
            data.update({b: self._from_harmonics(b, phase) for b in self._harmonics})
            data.update({rate[v]: self._from_harmonics(at_base[v], phase, 1) for v in rate})
            if plan is None or in_matrix & set(self._harmonics):
                plan = discretize(total, ncc={f: d for f, d in data.items() if f in in_matrix} or None)
                bulk = [i for i in judged if total.equations[i].domain == plan.domain]
                # a constraint alone (div(u) = 0) says nothing about the motion
                if not bulk or (lost and not any(evolved[i] for i in bulk)):
                    return None, "", (self._not_judged(lost) if lost else "no equation on the whole domain")
            used = {f for i in bulk for t in terms[i] for f in t.free_fields()}
            gdata = {f: plan._as_grid(f, d) for f, d in data.items() if f in used or f in at_base.values()}
            bad = sorted(f.name for f, d in gdata.items() if not np.all(np.isfinite(d)))
            for f in [*at_base.values(), *rate.values()]:
                if f in gdata and f.rank == 1:          # a component that is the rounding of the others
                    top = np.abs(gdata[f]).reshape(gdata[f].shape[0], -1).max(axis=1)
                    small = top <= _QUIET_COMPONENT * top.max()        # False for NaN: it stays
                    gdata[f] = np.where(small.reshape(-1, *[1] * (gdata[f].ndim - 1)), 0.0, gdata[f])
            size = {"d" + v.name: np.abs(gdata[b]).reshape(gdata[b].shape[0] if b.rank == 1 else 1, -1).max(axis=1)
                    for v, b in at_base.items()}
            params = dict(plan.params)
            if comp.time is not None:
                params[comp.time.name] = phase * self.period
            ev = ReferenceEvaluator(plan.domain)
            shapes = [plan._grid_shape(eq.domain, eq.lhs.tensorsig) for eq in total.equations]
            parts = []                                 # the k-th term of every equation, coefficients
            for k in range(max(len(terms[i]) for i in bulk)):
                parts.append([plan._to_coeffs(np.broadcast_to(
                    ev.evaluate(terms[i][k], gdata, params) if i in bulk and k < len(terms[i]) else 0.0,
                    shapes[i]).copy(), eq.domain, eq.lhs.rank) for i, eq in enumerate(total.equations)])
            for g in _busy_groups(plan, parts):
                gm = plan._assemble(g)
                els = plan.eq_layouts(g)
                inside = np.concatenate([np.arange(els[i].offset, els[i].offset + els[i].size) for i in bulk])
                T = np.stack([plan._group_rhs(g, p, gm) for p in parts])
                A = sp.csr_matrix(gm.L)
                given = np.zeros(A.shape[1])
                cols = []
                for vl in plan.var_layouts(g):
                    here = np.arange(vl.offset, vl.offset + vl.size)
                    if vl.name in size:
                        given[here] = np.repeat(size[vl.name], vl.block)
                    if vl.name in names:
                        cols.append(here)
                noise = _BASE_ROUNDING * (abs(A) @ given)
                fit = np.zeros(T.shape[1], dtype=complex)
                if cols:
                    fit[inside], fuzz = _fit_by_blocks(A[inside][:, np.concatenate(cols)], -T.sum(axis=0)[inside])
                    noise[inside] += fuzz
                top = np.maximum(np.abs(T).max(axis=0), np.abs(fit))
                worst, where = _worst_component(((texts[i], els[i]) for i in bulk), T.sum(axis=0) + fit,
                                                top, noise, (worst, where))
            if not np.isfinite(worst):                 # and the data that are to blame
                return np.nan, "equation " + where, ", ".join(bad)
        shown = [v.name for v in pb.variables if v not in around and v not in lost and v in users]
        how = "fitted by least squares: " + ", ".join([*shown, "the automatic boundary terms"])
        return worst, where, how + (f"; {self._not_judged(lost)}" if lost else "")

    @staticmethod
    def _not_judged(lost: set) -> str:
        """The sentence on the equations left out for an evolving unknown without a base value."""
        names = ", ".join(sorted(v.name for v in lost))
        return (f"the equations that hold {names} are not judged: {names} evolves and has no base value, "
                "give it in about= (0 for the zero field)")

    @staticmethod
    def _only_coefficients(sums: list, evolved: list, base: set, users: set) -> bool:
        """Whether every unknown with a nonzero base is a coefficient written as a field: its equation
        is linear and holds no other unknown, while another unknown evolves about zero (Mathieu and
        Hill, dt(b) = lap(b) - c*a with c(t) in about=). Its own equation then changes no exponent."""
        from ..ir.problem import _terms
        if not base or not any(vs & (users - base) for vs in evolved):
            return False
        for F, vs in zip(sums, evolved, strict=True):
            mine = vs & base
            if mine and (F.free_fields() & users != mine
                         or any(max(t.degrees(frozenset(mine)), default=0) > 1 for t in _terms(F))):
                return False
        return all(any(v in vs for vs in evolved) for v in base)

    def _from_harmonics(self, b: Any, phase: float, order: int = 0) -> Callable:
        """The base field ``b`` (its time derivative with ``order=1``) at a fraction of the period, from
        the harmonics that enter the operator: a table in t is judged on them, not between its phases."""
        ms = np.array(list(self._harmonics[b]))
        weight = (2j * np.pi * ms / self.period) ** order * np.exp(2j * np.pi * ms * phase)
        spectrum = next(iter(self._harmonics[b].values())).spectrum
        look = self._instants[b][0]

        def value(*g):
            C = spectrum(g)
            total = np.tensordot(weight, C[ms % C.shape[0]], axes=1)
            return total if np.iscomplexobj(look(*g)) else np.real(total)
        return value

    @property
    def harmonics(self) -> dict:
        """{base field: {m: data}} of the last compiled time-periodic base (empty if steady)."""
        return self._harmonics

    @staticmethod
    def _dependence(comp: Compiled, data: Callable, args: tuple[str, ...], what: str = "base state",
                    rank: int | None = None, components: int = 1, scale: float = 0.0,
                    notes: list | None = None) -> tuple[str, ...]:
        """Coordinates the base state depends on: its arguments, minus Fourier coordinates along
        which it is constant to rounding (of its largest value, or of ``scale``), on its grid and
        between the nodes (``varies_between_nodes``; 5 (1 + cos 4x) is constant on 4 points).
        ``rank`` (0 or 1) and ``components``: a base with another number of components than the unknown is refused here with the counts
        ((U, 0, 0) on a 2-D box was a bare NumPy broadcast error at the
        discretization). A leading component axis is read off the array: one more axis than the
        coordinates."""
        from ..reference.evaluate import stacked
        from ..reference.transforms import grid as _grid
        names = comp.model.geometry.coord_names
        grids = []
        try:
            for i, c in enumerate(names):
                g = np.asarray(_grid(comp.bases[c], dealias=False))
                sh = [1] * len(names)
                sh[i] = g.size
                grids.append(g.reshape(sh))
        except NotImplementedError:        # no reference grid for this basis: keep every argument
            return tuple(args)
        # The user's base state itself is evaluated outside the try: an error in it is the
        # user's error and is raised here (a blind except used to turn it into "depends on all").
        val = stacked(data(*grids))
        nd = len(names)
        lead = val.ndim == nd + 1                    # a leading component axis
        given = val.shape[0] if lead else 1
        # one array for all the components of a vector is refused too (it was copied into each), unless it is zero
        alone = rank == 1 and components > 1 and not lead and val.shape != (components,) and bool(np.any(val))
        if rank in (0, 1) and ((lead and given != components) or val.ndim > nd + 1 or alone):
            shape = "x".join(str(d) for d in val.shape)
            want = (f"{components} components (one per coordinate of {', '.join(names)})"
                    if rank == 1 else "one value per point (a scalar unknown)")
            a = args[0] if args else names[-1]
            raise InputTypeError(
                f"{what}: {given} components given, the unknown has {want}",
                why=f"the base state evaluated on the grids of {', '.join(names)} is an array "
                    f"of shape {shape}",
                fix=(f"lambda {', '.join(args) or a}: (U, "
                     + ", ".join([f"0*{a}"] * (components - 1)) + ")") if rank == 1 and
                components > 1 else "return one array, not a tuple",
                doc=_LIN_DOC)
        keep = []
        between = [nodes_and_between(g, comp.bases[c].bounds if comp.bases[c].periodic else None, i)
                   for i, (c, g) in enumerate(zip(names, grids, strict=True))]
        for c in args:
            i = names.index(c)
            ax = val.ndim - len(names) + i
            if not comp.bases[c].periodic:
                keep.append(c)
                continue
            if val.shape[ax] == 1:            # an array without this axis: c does not enter
                continue
            largest = max(float(np.abs(val).max(initial=0.0)), scale)
            change = float(np.abs(val - np.take(val, [0], axis=ax)).max(initial=0.0))
            if not change <= SOLVE_DATA_PROBE_ROUNDING * largest:
                keep.append(c)
                continue
            unjudged = varies_between_nodes(data, between, i, comp.bases[c].bounds, scale)
            if unjudged is None:
                keep.append(c)
            elif unjudged and notes is not None:
                line = f"{what}: constant along {c} on the grid; between the nodes it {unjudged}"
                if line not in notes:
                    notes.append(line)
        return tuple(keep)

    def _N(self, N: Any, k: Any) -> Any:
        """Int N with Fourier coordinates: N applies to the wall coordinate, and each Fourier
        coordinate gets the smallest size holding wavenumber k (declared: a group's matrices do
        not depend on the other wavenumbers)."""
        geo = self.model.geometry
        names = geo.coord_names
        if getattr(geo, "terrain", None) is not None and k is not None:
            raise OptionError(f"k={k!r} on a mapped domain",
                              why="the metric couples all horizontal wavenumbers: the spectrum is "
                                  "computed for all of them at once, there is no group per k",
                              fix="drop k= and give one size per coordinate, N=(N_x, N_z)",
                              doc="docs/site/guide/mapped.md")
        if not isinstance(N, numbers.Integral) or len(names) == 1:
            return N
        wall = geo.bounded_coord               # walls, half line or whole line
        fourier = [c for c in names if c != wall]
        if k is None or wall is None:
            raise ResolutionError(f"N={N} for coordinates {names}: give one size per coordinate, "
                                  "or k= to fix the Fourier sizes", doc=_LIN_DOC)
        ks = self._k_map(k, fourier)
        out = {wall: int(N)}
        for c in fourier:
            L = geo._axes[c].bounds[1] - geo._axes[c].bounds[0]
            n = ks[c] * L / (2 * math.pi)
            if abs(n - round(n)) > 1e-9:
                raise ResolutionError(f"k_{c} = {ks[c]:g} is not a wavenumber of the periodic "
                                      f"length {L:g} (2 pi n / L)", doc=_LIN_DOC)
            out[c] = 2 * int(round(abs(n))) + 2
        self._size_note = ("Fourier sizes chosen to hold k: " + ", ".join(
            f"N_{c} = {out[c]}" for c in fourier) + " (the matrices of one wavenumber do not "
            "depend on the others)")
        return out

    @staticmethod
    def _k_map(k: Any, fourier: list[str]) -> dict:
        # the one wavenumber check of the native layer (audit inputs: here a dict
        # key that named no periodic coordinate was ignored, a complex value was a bare TypeError
        # and True was read as 1)
        from .model import _k_map
        return _k_map(k, fourier)

    def discretize(self, N: Any, dealias: Any = None, k: Any = None, **kw: Any):
        """The Plan of the EVP (expert: its groups and matrices)."""
        from ..discretize import discretize
        self._size_note = None
        evp, ncc, _ = self.compile(self._N(N, k), dealias)
        if self._size_note:
            self.notes.append(self._size_note)
        if self._harmonics:
            raise OptionError("a time-periodic base flow has no normal modes exp(s t)",
                              why="the operator depends on t; its stability is a Floquet problem",
                              fix="lin.floquet(N, k=..., method='hill', Nh=..., targets=[...], tol=1e-12) or "
                                  "lin.optimal_gain(N, k=..., t0=..., T=..., steps=..., "
                                  "scheme='RK443')", doc=_GROWTH_DOC)
        return discretize(evp, ncc=ncc or None, **kw)

    def group(self, plan, k: Any = None, **which: Any):
        """The group of wavenumber ``k`` (Cartesian) or ``m=``/``kz=``/``ell=`` (curvilinear)."""
        if which:
            return plan.group(**which)
        if k is None:
            if len(plan.groups) > 1:
                # Y3: with one size per coordinate and no k, the first group was
                # solved without a word
                from .model import _select_group
                return _select_group(plan, self._wavenumber_coords(), None, {})
            return plan.groups[0]
        geo = self.model.geometry
        fourier = [c for c in geo.coord_names if c != geo.bounded_coord]
        ks = self._k_map(k, fourier)
        want = {c: ks[c] for c in fourier}
        from ..solvers.plan_evp import groups_of_k
        from .model import _negative_k_refusal
        for g in groups_of_k(plan.groups, fourier, want):
            return g
        _negative_k_refusal(want, plan.groups, fourier)
        raise ResolutionError(f"no group with k = {k!r} at this resolution", doc=_LIN_DOC)

    @one_session
    def eigenvalues(self, N: Any, *, k: Any = None, dealias: Any = None, drift: Any = None,
                    n: int | None = None, **kw: Any):
        """Eigenvalues s of the normal modes exp(s t) of wavenumber k (conatus.eigenvalues).
        On a sine/cosine axis every vertical wavenumber n pi / L (n < N) is its own group: the
        result gathers all of them (or only ``n=``). ``res.values`` is in the order of the solver,
        tau modes included without ``drift=``: the least stable mode is
        ``res.values[res.order()[0]]``, not the largest of ``res.values``."""
        from ..solvers.plan_evp import group_eigenvalues
        which = {n_: kw.pop(n_) for n_ in ("m", "kz", "ell") if n_ in kw}
        from .model import _EIG_OPTIONS, _check_drift, check_call_options, coarser_size, ncc_options, quietly
        given = [n_ for n_ in kw if n_ in (self.model.params or {})
                 and n_ not in _EIG_OPTIONS + ("n_modes",)]
        if given:
            # a declared parameter was reported as "unknown keyword ... declared
            # parameters: none"; a linearization takes its values from the model
            raise OptionError(f"lin.eigenvalues(..., {given[0]}=...): a parameter value is not a "
                              "keyword of a linearization",
                              why="the base state and the operator are compiled with the model's "
                                  "parameter values",
                              fix=f"m.params[{given[0]!r}] = ... before the call, or "
                                  f"lin.parametric(N, over=({given[0]!r},)) to sweep it",
                              doc=_LIN_DOC)
        check_call_options(None, kw, _EIG_OPTIONS + ("n_modes",), "lin.eigenvalues",
                           Linearization.eigenvalues)
        from ..solvers.plan_evp import check_eig_method   # before the base state
        check_eig_method(kw.get("method"), kw.get("target"), kw.get("region"), "lin.eigenvalues")
        if which and k is not None:
            # a curvilinear group is chosen by m=/kz=/ell=: k used to be ignored without a
            # word (the shell docstring passed k=4 meaning four shift-invert modes)
            if isinstance(k, numbers.Integral) and not isinstance(k, bool) and \
                    "n_modes" not in kw and kw.get("method") == "shift-invert":
                raise OptionError(f"lin.eigenvalues(..., k={k}): the group is chosen by "
                                  f"{', '.join(which)}, and k as a count was removed in 0.3",
                                  fix=f"write n_modes={k}")
            else:
                raise OptionError(f"lin.eigenvalues(..., k={k!r}) with "
                                  + ", ".join(f"{a}={b!r}" for a, b in which.items()),
                                  why="on a curvilinear geometry the group is chosen by m= (and "
                                      "kz= or ell=); k would be ignored",
                                  fix="drop k= (kz= is the axial wavenumber of a pipe or a "
                                      "cylinder); n_modes= is the number of shift-invert modes",
                                  doc=_LIN_DOC)
        dkw = ncc_options(kw)
        geo = self.model.geometry
        if geo.sincos_coord is not None:
            if drift is not None:
                raise OptionError("drift= on a sine/cosine axis",
                                  why="drift= filters spurious tau modes; a sine/cosine axis has "
                                      "no tau (each group is exact)", fix="drop drift=", doc=_LIN_DOC)
            plan = self.discretize(N, dealias, k=k, **dkw)
            fourier = [c for c in geo.coord_names if c != geo.sincos_coord]
            want = self._k_map(k, fourier) if fourier else {}
            return sincos_eigenvalues(plan, geo, want, n, **kw)
        if n is not None:
            raise OptionError("n= selects a sine/cosine wavenumber: no sine/cosine axis here",
                              doc=_LIN_DOC)
        plan = self.discretize(N, dealias, k=k, **dkw)
        g = self.group(plan, k, **which)
        _check_drift(drift, kw, N)
        if drift is not None:
            kw["drift_plan"] = self.discretize(drift, dealias, k=k, **dkw)
        small = coarser_size(self._N(N, k), geo)
        if small is not None:
            kw["coarser"] = lambda: quietly(self, lambda: self.discretize(small, dealias, k=k, **dkw))
        return group_eigenvalues(plan, g, **kw)

    def _wavenumber_coords(self) -> list[str]:
        """The periodic coordinates whose wavenumber ``k=`` selects a group."""
        geo = self.model.geometry
        return [c for c in geo.coord_names if c != geo.bounded_coord]

    def wavenumber_names(self) -> dict[str, str]:
        """{name usable in ``parametric(over=...)``: Fourier coordinate}: ``"k"`` with one
        periodic axis, ``"k<coord>"`` (``"kx"``, ``"ky"``) with several."""
        geo = self.model.geometry
        fourier = [c for c in geo.coord_names if c != geo.bounded_coord]
        if len(fourier) == 1:
            return {"k": fourier[0]}
        return {f"k{c}": c for c in fourier}

    def parametric(self, N: Any, over: Any, *, k: Any = None, dealias: Any = None,
                   drift: Any = None, drift_tol: Any = None, **kw: Any):
        """``ParametricEVP`` of the normal modes in ``over`` (same contract as
        ``Model.parametric``): declared parameters of the model (``"Ra"``) and the
        wavenumber (``"k"``; ``"kx"``, ``"ky"`` with several periodic axes, see
        :meth:`wavenumber_names`), which becomes a continuous pencil parameter, so that
        ``X.critical(lin.parametric(N, over=("Ra", "k"), drift=N2, drift_tol=1e-6), "Ra",
        bracket=(a, b), over={"k": (k1, k2)}, xtol=1e-9)`` gives the critical point of a ready
        linearization. Values left out of a call take the declared ones (logged): the model's
        parameters, and for a wavenumber ``k=`` or, if not given, the fundamental 2 pi / L of the
        box. A periodic axis not in ``over`` is fixed at ``k=`` (the group of that wavenumber, as
        ``eigenvalues(N, k=)``). ``drift=N2`` with its required ``drift_tol`` keeps only the
        modes found again at N2 (the others are not converged by this test), as ``Model.parametric``."""
        from ..solvers.parametric import ParametricEVP
        from .model import _check_drift, coarser_size, quietly
        from ..errors import did_you_mean
        if isinstance(over, str):
            over = (over,)
        over = tuple(over)
        if self.period is not None:
            raise OptionError("parametric(): a time-periodic base flow has no normal modes "
                              "exp(s t)", fix="lin.floquet(N, k=..., method='hill', ...)",
                              doc=_GROWTH_DOC)
        geo = self.model.geometry
        if getattr(geo, "terrain", None) is not None or geo.sincos_coord is not None:
            raise OptionError("parametric() on a mapped domain or a sine/cosine axis",
                              why="the pencil is built for one group of Fourier wavenumbers on "
                                  "Chebyshev walls", fix="lin.eigenvalues(N, ...) per value",
                              doc=_LIN_DOC)
        if any(a is None for a in getattr(geo, "_axes", {}).values()):
            # a curvilinear geometry (disk, annulus, pipe, ball, shell) reached
            # group_of with a PolarGroup (bare TypeError) or geo._axes[c].bounds of None
            # (bare AttributeError)
            from ..errors import UnsupportedError
            raise UnsupportedError(
                f"parametric() on the curvilinear geometry {type(geo).__name__}",
                why="the parametric pencil is built for groups of Fourier wavenumbers on Chebyshev "
                    "walls; the groups of a curvilinear plan (azimuthal m, axial kz) are not "
                    "supported by it yet",
                fix="lin.eigenvalues(N, m=..., kz=...) at each parameter value (a scan, with a "
                    "root finder on the growth for a critical value)", doc=_LIN_DOC)
        wn = self.wavenumber_names() if geo.bounded_coord is not None else {}
        params = self.model.params
        clash = [n for n in wn if n in params and n in over]
        if clash:
            raise OptionError(f"parametric(over={over!r}): {clash[0]!r} is both a parameter of the "
                              "model and the name of the wavenumber", fix="rename the model "
                              "parameter", doc=_LIN_DOC)
        unknown = [n for n in over if n not in params and n not in wn]
        if unknown:
            raise OptionError(f"parametric(over={over!r}): {unknown[0]!r} is neither a declared "
                              "parameter nor a wavenumber." + did_you_mean(
                                  unknown[0], list(params) + list(wn)),
                              fix="declared parameters: " + (", ".join(params) or "none")
                                  + "; wavenumbers: " + (", ".join(wn) or "none (no periodic axis)"),
                              doc=_LIN_DOC)
        if drift is not None:
            _check_drift(drift, {"drift_tol": REQUIRED if drift_tol is None else drift_tol}, N)
        elif drift_tol is not None:
            raise OptionError("parametric(drift_tol=...) without drift=N2", fix="add drift=N2 "
                              "(a finer resolution) or drop drift_tol", doc=_LIN_DOC)
        fourier = list(wn.values())
        free = {wn_name: c for wn_name, c in wn.items() if wn_name in over}
        fixed = [c for c in fourier if c not in free.values()]
        given = {}
        if k is not None:
            given = self._k_map(k, fourier) if fixed or isinstance(k, Mapping) or len(fourier) > 1 \
                else {fourier[0]: float(k)}
        elif fixed:
            raise ResolutionError(f"parametric(): the wavenumber along {fixed} is not in over: "
                                  "give it with k=", fix="k=<wavenumber>, or add it to over",
                                  doc=_LIN_DOC)
        # sizes: a fixed axis holds its wavenumber; a free one is synthetic (domain length unused)
        box_k = {c: 2 * math.pi / (geo._axes[c].bounds[1] - geo._axes[c].bounds[0]) for c in fourier}
        size_k = {c: given[c] if c in fixed else box_k[c] for c in fourier}
        nominal = {n_: given.get(c, size_k[c]) for n_, c in free.items()}
        for n_, v in nominal.items():
            if not v:
                raise OptionError(f"parametric(): k = 0 for {n_}", why="the wavenumber is a "
                                  "pencil coordinate and sets its scale (nonzero)",
                                  fix="k=<nonzero wavenumber>", doc=_LIN_DOC)

        from ..tolerances import WAVENUMBER_MATCH

        def group_of(g) -> bool:
            for c, item in zip(fourier, g, strict=True):
                if c in fixed and abs(item.k - size_k[c]) > WAVENUMBER_MATCH * max(box_k[c], abs(size_k[c])):
                    return False
                if c not in fixed and not item.k > 0:
                    return False
            return True

        def pencil(n: Any):
            self._size_note = None
            evp, ncc, comp = self.compile(self._N(n, size_k or None), dealias)
            if self._harmonics:
                raise OptionError("parametric(): a time-periodic base flow", doc=_GROWTH_DOC)
            P = ParametricEVP(evp, [comp.params[n_] for n_ in over if n_ in params],
                              ncc=ncc or None, group=group_of if fourier else None,
                              wavenumbers={c: Parameter(n_, nominal[n_]) for n_, c in free.items()},
                              **kw)
            P.declared = {**{n_: params[n_] for n_ in over if n_ in params}, **nominal}
            return P
        P = pencil(N)
        if drift is not None:
            P.set_drift(pencil(drift), drift_tol=drift_tol)
        small = coarser_size(self._N(N, size_k or None), geo)
        if small is not None:
            P._coarser = lambda: quietly(self, lambda: pencil(small))
        return P

    def periodic_operator(self, N: Any, *, k: Any = None, dealias: Any = None,
                          fields: Any = None, rank_tol: float = 1e-10,
                          ncc_cutoff: float | None = None, ncc_tail_tol: float = NCC_TAIL_TOL,
                          **which: Any):
        """The :class:`conatus.growth.PeriodicOperator` of wavenumber ``k``: the linearized
        equations M X' + L0 X = -Σ_m e^{2πimt/P} B_m X with the base flow's harmonics (a steady
        base is in L0, implicit, and B = 0), the exact energy of ``fields`` (default: the velocity unknowns)
        and the admissible states (continuity and boundary conditions)."""
        from ..discretize import discretize
        from ..growth.periodic import periodic_operator_from_plan
        self._size_note = None
        evp, ncc, comp = self.compile(self._N(N, k), dealias)
        if self._size_note:
            self.notes.append(self._size_note)
        if fields is None:
            fields = tuple(u.name for u in self.model.unknowns if u.role == "velocity")
            others = [u.name for u in self.model.unknowns
                      if u.role not in ("velocity", "pressure")]
            if not fields:
                raise OptionError("no velocity unknown: the energy is not defined by default",
                                  fix="fields=('T',) (unknowns whose energy 1/2 int |f|^2 is "
                                      "measured)", doc=_GROWTH_DOC)
            if others:
                raise OptionError(f"the model also evolves {others}: which energy?",
                                  why="the kinetic energy ignores them, which can make the gain "
                                      "unbounded or meaningless",
                                  fix=f"fields={fields + tuple(others)!r} or fields={{...: weight}}",
                                  doc=_GROWTH_DOC)
        if isinstance(fields, str):
            fields = (fields,)
        wts = (dict(fields) if isinstance(fields, Mapping) else {f: 1.0 for f in fields})
        bad = [f for f in wts if f not in {u.name for u in self.model.unknowns}]
        if bad:
            raise OptionError(f"fields {bad} are not unknowns of the model", doc=_GROWTH_DOC)
        wts = {"d" + f: w for f, w in wts.items()}          # perturbation names (prefix d)
        static = dict(ncc)

        def make_plan(h):
            return discretize(evp, ncc={**static, **h} or None, ncc_cutoff=ncc_cutoff,
                              ncc_tail_tol=ncc_tail_tol)
        plan0 = make_plan({b: (lambda *g: 0.0 * g[0]) for b in self._harmonics})
        g = self.group(plan0, k, **which)
        op = periodic_operator_from_plan(make_plan, self._harmonics, fields=wts,
                                         period=self.period or 1.0, group=g, instants=self._instants,
                                         label=f"{self.model.name} linearized, k = {k!r}",
                                         rank_tol=rank_tol, steady=not self._harmonics)
        from .geometry import Box
        op._free_tau = isinstance(self.model.geometry, Box)
        geo = self.model.geometry
        real_axes = [c for c in geo.coord_names if c != geo.bounded_coord
                     and not getattr(geo._axes.get(c), "complex", True)]
        if real_axes and k is not None:
            op.notes.append(f"Real Fourier axes {real_axes}: the group holds the cos/sin pairs, i.e. "
                            "the complex waves (kx, +-kz) together; the gain is the larger of "
                            "the two (cn.periodic(L, complex=True) separates them).")
        op.notes += list(self.notes)
        op._base_change = self._base_change       # explain() states no better accuracy than it allows
        return op

    @renames("conatus.model.run:Linearization.optimal_gain")
    def optimal_gain(self, N: Any, *, k: Any = None, t0: float, T: float, steps: int,
                     scheme: str, backend: str = "cpu", dealias: Any = None, fields: Any = None,
                     **which: Any):
        """Optimal energy gain max E(t0 + T)/E(t0) over admissible perturbations of wavenumber
        ``k`` (conatus.growth.OptimalGain: ``.G``, ``.seed``, ``.explain()``).

        About a time-periodic base the propagator is time-stepped with your scheme (IMEX
        Runge-Kutta: RK111, RK222, RK443) and dt = T/steps, as in simulate(); G is computed again
        with 2 x steps and a relative change above ``GAIN_STEP_TOL`` is warned
        (ResolutionWarning), the change is in ``.step_change`` and ``explain()``. About a steady
        base ``steps`` and ``scheme`` are not used: the propagator of the linearized operator on
        the admissible states is computed directly, with a step chosen from the operator, and
        checked against a second computation. The measured relative change of G is in
        ``.rounding`` and ``explain()`` (an estimate, not a bound); above ``GAIN_STEP_TOL`` it is
        warned (CorrectnessWarning), and a gain of which no digit is known is refused
        (ResolutionError)."""
        from ..growth.periodic import check_gain_args, operator_gain
        check_gain_args(t0, T, steps, backend)          # before the base (review, inputs)
        op = self.periodic_operator(N, k=k, dealias=dealias, fields=fields, **which)
        try:
            return operator_gain(op, t0, T, steps, scheme, backend)
        except ResolutionError as e:
            rate = getattr(e, "growth_rate", 0.0)
            if not rate > 0 or not isinstance(N, numbers.Integral):
                raise
            # the gain overflows: a mode of the flow, or one of the discretization? The rate on a
            # finer grid tells (not on a coarser one, where a true instability may be lost)
            Nf = 2 * ((3 * int(N) + 3) // 4)
            fine = self._growth_rate_or_nan(Nf, T, k=k, dealias=dealias, fields=fields, **which)
            if not fine > SPURIOUS_RATE_RATIO * rate:              # NaN: nothing is claimed
                raise
            pressure = any(u.role == "pressure" for u in self.model.unknowns)
            raise ResolutionError(
                e.message, why="the discrete operator has spurious growing modes in this formulation: "
                f"the leading growth rate is {rate:.3g} for N = {int(N)} and {fine:.3g} for N = {Nf}, "
                "so it belongs to the discretization, not to the flow",
                fix="raise N, or use a shorter T" if pressure else
                    "write the problem in velocity and pressure, or in velocity and vorticity",
                doc=_GROWTH_DOC) from None

    def _growth_rate_or_nan(self, N: int, T: float, **which: Any) -> float:
        """Leading growth rate of the steady operator on grid ``N``, NaN when it cannot be had: it only
        completes the message of a refusal, which no failure or warning of this grid may replace."""
        import warnings
        from ..growth.periodic import _steady_growth_rate
        notes = list(self.notes)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return _steady_growth_rate(self.periodic_operator(N, **which), T)
        except Exception:  # noqa: BLE001 -- whatever fails here, the caller raises its own refusal
            return math.nan
        finally:
            self.notes[:] = notes

    @renames("conatus.model.run:Linearization.floquet")
    def floquet(self, N: Any, *, k: Any = None, method: str, dealias: Any = None,
                fields: Any = None, steps: int | None = None, **kw: Any):
        """Floquet exponents of the perturbations of wavenumber ``k`` about the time-periodic base
        (conatus.growth.FloquetExponents): ``method="hill"`` with ``Nh`` and ``targets``, or
        ``method="monodromy"`` with ``steps`` (time steps per period) and ``scheme``."""
        import inspect

        from .._deprecation import aliases_of
        from ..growth.periodic import operator_floquet
        from .model import check_call_options
        # every keyword is checked here, with the close names (earlier versions: nmodes=2
        # reached operator_floquet as a bare TypeError naming neither lin.floquet nor n_modes)
        accepted = tuple(n for n in inspect.signature(operator_floquet).parameters
                         if n not in ("op", "method", "steps")) + tuple(aliases_of(operator_floquet)) \
            + ("m", "kz", "ell", "ncc_cutoff", "ncc_tail_tol")
        check_call_options(None, kw, accepted, "lin.floquet")
        if method == "monodromy" and (steps is None or kw.get("scheme") is None):
            raise OptionError("lin.floquet(method='monodromy') needs steps= (time steps per period) "
                              "and scheme= (the time stepper of the monodromy matrix)",
                              fix="lin.floquet(N, k=..., method='monodromy', steps=400, "
                                  "scheme='RK443')", doc=_GROWTH_DOC)
        if steps is not None:
            from ..timestep.integrator import check_steps
            kw["steps"] = check_steps(steps, "lin.floquet(method='monodromy')", "steps")
        if self.period is None:
            raise OptionError("floquet(): the base flow is steady",
                              fix="eigenvalues(...) for a steady base; linearize(about=..., "
                                  "period=P) for a periodic one", doc=_GROWTH_DOC)
        which = {n_: kw.pop(n_) for n_ in ("m", "kz", "ell", "ncc_cutoff", "ncc_tail_tol")
                 if n_ in kw}
        op = self.periodic_operator(N, k=k, dealias=dealias, fields=fields, **which)
        return operator_floquet(op, method=method, **kw)




    def explain(self, N: Any = None, *, k: Any = None, full: bool = False) -> str:
        """Base state and eigenvalue convention (a few lines); with ``N``, how the base enters.
        ``full=True`` with ``N``: also every decision of the compiled eigenproblem (operator
        terms, taus and their modes, gauge, bases). ``N`` as in
        :meth:`eigenvalues`: one int is the wall-normal size, the Fourier sizes then hold ``k``
        (default: the fundamental wavenumber 2 pi / L of each periodic axis; the decisions do not
        depend on it; ``lin.explain(24)`` takes the same N as
        ``lin.eigenvalues(24, k=...)``)."""
        lines = [f"Linearization of '{self.model.name}' about a base state, eigenvalue "
                 f"{self.eigenvalue} (normal modes exp({self.eigenvalue} t)):"]
        compiled = None
        if N is not None:
            geo = self.model.geometry
            if (k is None and isinstance(N, numbers.Integral) and len(geo.coord_names) > 1
                    and geo.bounded_coord is not None and getattr(geo, "terrain", None) is None):
                k = {c: 2 * math.pi / (geo._axes[c].bounds[1] - geo._axes[c].bounds[0])
                     for c in geo.coord_names if c != geo.bounded_coord}
            compiled = self.compile(self._N(N, k))
        lines += ["  " + n for n in self.notes] or ["  base: " + ", ".join(self.about)]
        if compiled is not None and full:
            evp, _ncc, comp = compiled
            wall = [d for d in comp.decisions() if d.startswith("  ") and " lifted into " in d]
            lines += ["  boundary conditions -> tau terms (as in the model):"] + ["  " + d for d in wall]
            lines += ["  " + g for g in comp.gauge]
            lines.append("  eigenproblem (expert layer):")
            lines += ["    " + ln for ln in evp.explain().splitlines()]
        elif compiled is not None:
            lines.append("  (tau placement and the eigenproblem: explain(N, full=True))")
        return "\n".join(lines)


def _without_taus(text: str) -> str:
    """An equation as the user wrote it: the automatic tau terms left out (for messages)."""
    import re
    t = re.sub(r"\s*\+\s*dot\(\w+, lift\(tau_\w+, \w+, -?\d+\)\)", "", text)
    t = re.sub(r"\s*\+\s*lift\(tau_\w+, \w+, -?\d+\)", "", t)
    t = re.sub(r"lift\(tau_\w+, \w+, -?\d+\)\s*\+\s*", "", t)
    t = re.sub(r"\s*\+\s*tau_\w+\b", "", t)
    return t


def sincos_eigenvalues(plan, geo, want: Mapping, n: int | None = None, **kw: Any):
    """Eigenvalues of every group of ``plan`` whose Fourier wavenumbers are ``want`` (name -> k),
    across the sine/cosine wavenumbers n pi / L (or only ``n``), gathered in one EVPResult
    (eigenvectors dropped: their sizes differ per group; use the IR plan for them)."""
    from ..solvers.evp import EVPResult
    from ..solvers.plan_evp import eigenvalues
    if kw.get("region") is not None:
        # the gathered result has no single count; refused, not approximated
        raise OptionError("eigenvalues(region=...) on a sine/cosine axis",
                          why="the result gathers one group per vertical wavenumber; a certified "
                              "region count is defined per group",
                          fix="n=<one vertical wavenumber> with the expert call "
                              "conatus.eigenvalues(plan, group, region=...), or no region=",
                          doc="docs/site/guide/dynamics/contour.md")
    names = [d.coord.name for d in plan.layout.fdirs]
    w = geo.sincos_coord
    a, b = geo._axes[w].bounds
    kz0 = math.pi / (b - a)
    groups, empty = [], []
    from ..solvers.plan_evp import groups_of_k
    for g in groups_of_k(plan.groups, names, want):
        ks = dict(zip(names, (item.k for item in g), strict=True))
        nz = int(round(ks[w] / kz0))
        if n is None or nz == n:
            # n = 0 holds nothing when every unknown is a sine
            (groups if plan.matrices(g, kw.get("reduced")).L.shape[1] else empty).append((nz, g))
    if empty and not groups:
        raise OptionError(f"eigenvalues(n={n}) on the sine/cosine axis {w}: no unknown has a component there",
                          why="every unknown is a sine along this axis, and sines start at n = 1",
                          fix="n=1 or more, or no n= for every wavenumber", doc=_LIN_DOC)
    if not groups:
        raise ResolutionError(f"no group with k = {dict(want)!r}" + (f", n = {n}" if n is not None
                                                                     else "") + " at this resolution",
                              doc=_LIN_DOC)
    if kw.get("left"):
        # left=True was overwritten silently (eigenvectors are dropped here)
        raise OptionError("left=True on a sine/cosine axis: the gathered result has no "
                          "eigenvectors (their sizes differ per group)",
                          why="every argument given must be used",
                          fix="pick one group with n=... and use the IR plan "
                              "(conatus.eigenvalues(plan, group, left=True))", doc=_LIN_DOC)
    kw = dict(kw, left=False)
    res = [(nz, eigenvalues(plan, g, **kw)) for nz, g in groups]
    if len(res) == 1:
        return res[0][1]
    vals = np.concatenate([r.values for _, r in res])
    resid = np.concatenate([r.residuals for _, r in res])
    log = [f"sine/cosine axis {w}: groups n = {res[0][0]}..{res[-1][0]} (n pi/L) gathered"]
    log += [f"n = {nz}: {r.values.size} finite, {r.n_infinite} infinite" for nz, r in res]
    label = ", ".join(f"k_{c} = {kk:g}" for c, kk in want.items()) or "all groups"
    return EVPResult(vals, None, resid, res[0][1].method, f"{label}, n < N_{w}",
                     sum(r.n_infinite for _, r in res), log=log)
