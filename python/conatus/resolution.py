"""Resolution diagnostic: spectral tails, fitted decay, "how many modes?" (a-posteriori, v0.1).

``resolution_report(plan, state)`` (also ``plan.resolution_report(state)``) looks at the spectral
coefficients of every variable of a Cartesian plan, direction by direction, and says whether the
declared resolution resolves them. ``estimate_modes(coeffs, basis)`` answers "how many modes?" for
one coefficient array. Nothing here changes the plan, the solver or the state: the recommended
sizes are printed, never applied (no silent substitution).

Definitions (all declared; the thresholds are module constants printed in every report):

* **mode number** ``m`` along a direction: the polynomial degree for Chebyshev/Legendre/Jacobi
  (``m = 0..N-1``); ``|n|`` for Fourier (RealFourier: pair index ``n = 0..N/2-1``; ComplexFourier:
  ``|fftfreq|``, the always-zero Nyquist entry excluded, ``+n`` and ``-n`` merged).
* **envelope** ``e[m]``: max of ``|c|`` over every coefficient with mode number ``m`` along the
  direction (all other axes and all tensor components included, so one line per variable and
  direction), then made monotone from the right, ``E[m] = max_{m' >= m} e[m']`` (spectra with
  zero odd/even modes, e.g. by symmetry, do not fool the fit).
* **tail**: ``E[M - n_tail] / E[1]``, i.e. the largest coefficient among the last
  ``n_tail = max(TAIL_MIN_MODES, ceil(TAIL_FRACTION * M))`` mode numbers relative to the largest
  coefficient above mode 0 (``M`` = number of mode numbers). The mean is left out, so a constant
  offset does not change the tail (0.5.1; before, ``max(E)`` held the mean and an offset of 1e7
  made an unresolved front "resolved").
* **decay rate** ``sigma`` (per mode, natural log): least-squares slope of ``-log E[m]`` over the
  last ``FIT_FRACTION`` of the mode numbers above 0 whose ``E`` is above ``FIT_FLOOR * E[1]`` (the
  round-off plateau is excluded); needs ``MIN_FIT_POINTS`` points.
* **verdict**: ``resolved`` if tail <= target (``TAIL_TARGET``), ``marginal`` if tail <=
  ``TAIL_MARGINAL``, ``under-resolved`` above; ``zero`` for an identically zero field;
  ``too few modes`` (tail NaN, not judged, not resolved) when the tail window would cover every
  mode number, the mean included.
  Under a large mean the tail is reported as measured and the rounding of that mean,
  ``conatus.tolerances.OFFSET_ROUNDING`` eps x the mode-0 coefficient over the variation, is
  stated beside it (``rounding``): ``under-resolved`` or ``marginal`` only when the tail minus that
  rounding is above the level, ``resolved`` only when the tail itself is at the target, and
  ``mean rounding`` (not judged, not resolved) otherwise or when the variation is not above the
  rounding (``conatus.ir.tails.judge_tails``). Before 0.5.2 an offset 1e12 times the variation
  gave tail 0, "resolved", whatever the field.
* **modes for a target** (the "how many modes?" assistant): smallest ``M'`` whose predicted tail,
  ``exp(a - sigma (M' - n_tail(M'))) / E[1]`` from the fitted line ``log E = a - sigma m``, is
  <= target; converted to a basis size (``N = M'`` for polynomials, ``N = 2 M'`` for Fourier).
  **Assumption**: the exponential (geometric) decay seen in the resolved modes continues beyond
  them. It holds for analytic fields in the asymptotic regime; it is wrong for pre-asymptotic
  spectra, fronts or shocks, and for a nonlinear state the dynamics at the new N may differ.
* **advective CFL** (optional): ``dt * max_x sum_i |u_i| / dx_i`` through ``conatus.timestep
  .control.CFL`` (safety 1). A *stability indicator*, not an error control.

Curvilinear plans (polar, sphere) are refused with an ``UnsupportedError``: their radial/spherical
bases have mode numbers per azimuthal group that this module does not interpret yet.
"""
from __future__ import annotations

import html
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from .errors import InputTypeError, OptionError, UnsupportedError
from .ir.tails import (ROUNDING_SHOWN, TAIL_FRACTION, TAIL_MIN_MODES, envelope_tail,  # noqa: F401
                       judge_envelope, mode_envelope)
from .ir.tails import basis_family as _family
from .ir.tails import mode_numbers as _mode_numbers
from .ir.tails import tail_window as _n_tail
from ._repr import compact_repr

# Documented names only (M5, 0.2); the others stay importable from this module.
__all__ = ["resolution_report", "estimate_modes", "ResolutionReport", "TAIL_TARGET",
           "TAIL_MARGINAL"]

#: Statement on a direct solve (``LBVPSolution``, ``NLBVPSolution``, ``TerrainSolution``): the
#: relative envelope tail of each unknown along each direction, above which the solution is
#: stated under-resolved. It is ``TAIL_MARGINAL``, the "under-resolved" verdict of
#: ``resolution_report``. The small residual of a direct solve says nothing here: it measures the
#: discrete system, which is solved to round-off whether or not the grid resolves the solution.
#: Level, measured on every direct solve of the fast suite, guide pages and acceptance scripts: no
#: resolved case above 2.6e-5; the deliberately coarse N = 10 rows of a convergence study at 1.6e-3
#: and above; an annulus Poisson solve with a 3 % error at 1.8e-4. The time steppers' 1e-3 is looser
#: because a turbulent state sits at higher tails. A solution with real content in the last 10 % of its modes is warned even when it
#: is exact there (a polynomial of degree N - 1, a Fourier mode just below Nyquist): the coefficients
#: cannot tell the two apart.
SOLVE_TAIL_TOL = 1e-4
#: The same tail of the data of a Cartesian linear solve (its right-hand sides on the grid). The level
#: is higher because integration damps the top modes of the data. Measured: a step of width 1e-3 at
#: N = 64 has data tail 2.5e-2, solution tail 8.8e-5 and values 3 % off; a Gaussian of width 0.02 at
#: N = 128 has data tail 4.2e-3 and solution tail 9.5e-7.
SOLVE_DATA_TAIL_TOL = 1e-2
#: Every unknown and every datum is judged on its own size. An unresolved tail on one below this
#: fraction of the largest may be rounding: it is excused only when it is measured to be (the
#: response to a rounding-size perturbation of the data, or of the points the data are evaluated
#: at), or, for an unknown, when it is also below this fraction of an unknown its equations couple it
#: to, in the units of the equations (``curvilinear_tails.unit_factors``). A decoupled unknown never
#: excuses another: before, one of 1e13 removed the warning of a solution 45 % off.
SOLVE_TAIL_FLOOR = 1e-10
#: Fewer mode numbers than this along a direction: not judged and stated. On so few coefficients
#: an exact low-degree polynomial fills the tail window.
SOLVE_TAIL_MIN_MODES = 8
#: On an axis mapped to an infinite interval the coefficients of a function that decays slowly (a
#: power of y, or an exponential the map does not follow) fall as a power m^-p of the mode number.
#: The tail then says little of the error, which is the sum of all the coefficients left out, of
#: order m times larger: (1 + y)^-1/2 at N = 48 has tail 8.3e-6 and error 7.7e-3. Where the measured p
#: (between a quarter and half of the modes, before the boundary conditions act on the last ones)
#: is below this value, that sum is estimated. It only says where to look: a resolved Gaussian passes
#: through every exponent once, and the sum then exceeds its error up to 2e4 times. The warning needs a
#: second estimate, from truncations of the solved system (``_truncation_error``).
SOLVE_SLOW_DECAY = 4.0
#: The number of a slow-decay warning is given only when its three estimates (one from the coefficients,
#: two from the truncations) agree within this factor.
SOLVE_SLOW_AGREEMENT = 5.0
#: Orders s between which the error of the truncations is read as N^-s; a sequence of differences that
#: decreases more slowly than the first counts as it, a faster one leaves nothing to estimate.
SOLVE_TRUNCATION_ORDERS = (0.5, 60.0)

#: A callable given field is sampled at points off the grid and compared with the interpolant of its
#: grid values. A misfit above this fraction of its variation (largest distance of its values on the
#: line from their mean, not its largest value) means the grid does not see it (T64 at
#: N = 32 is constant on the grid). Same level as ``SOLVE_DATA_TAIL_TOL``.
SOLVE_DATA_PROBE_TOL = 1e-2
#: The variation in the misfit's denominator is at least this fraction of the data's largest value
#: on the line: a variation below it is the rounding of a constant (a mean of 1e12 carries errors
#: of ~1e-4 in its samples), not data to judge. A floor tied to the data's own size, never an
#: absolute 1. Same level as ``SOLVE_TAIL_FLOOR``.
SOLVE_DATA_PROBE_FLOOR = 1e-10
#: A component of a given field whose largest value on the line is below this fraction of the
#: field's largest component is the rounding of the computation that produced it (a cancellation
#: such as x cos t + y sin t), not data to judge: its misfit against its own variation would be
#: noise. 1e3 eps, the rounding level of NCC_ROUNDING; every larger component is judged on its own.
SOLVE_DATA_PROBE_ROUNDING = 1e3 * float(np.finfo(float).eps)
#: Directions larger than this are not probed (the interpolation costs N^2 per line).
SOLVE_DATA_PROBE_MAX = 4096
#: Points off the grid per line (Chebyshev-Gauss points of the map's or the interval's coordinate on a
#: polynomial basis, equispaced on a Fourier one; at least twice the grid). The interpolant of the
#: grid values is evaluated on them by one zero-padded transform. On walls(-1, 1) they are at most
#: pi / 8192 = 3.8e-4 apart, so every feature at least that wide holds one of them; a narrower one is
#: found when its flanks reach a point (``SOLVE_DATA_PROBE_ZOOM``), and explain() names the width
#: below which one can be missed. With 1031 points a Gaussian of width 1e-4 to 5e-4 was missed.
SOLVE_DATA_PROBE_POINTS = 8192
#: The line is sampled again between the neighbours of the point of largest misfit, this many times,
#: on ``SOLVE_DATA_PROBE_ZOOM_POINTS`` points: the flank of a feature narrower than the spacing
#: (a Gaussian of width w is above rounding over about 6 w) leads to its centre.
SOLVE_DATA_PROBE_ZOOM = 2
SOLVE_DATA_PROBE_ZOOM_POINTS = 33
#: Irrational step of the points a periodic direction (or a period of time) is sampled at beside its own
#: grid: no frequency is constant on them, whereas equispaced points of any number fold some onto the mean.
SOLVE_GOLDEN_STEP = 0.6180339887498949
#: Such points, each with the whole grid of the other directions, in the check that a base state that is
#: constant along a direction on its grid is constant between the nodes too.
SOLVE_CONSTANT_PROBE_SLABS = 33
#: A callable that takes longer than this for one evaluation on a line is not probed (seconds).
SOLVE_DATA_PROBE_BUDGET = 1.0

# ---------------------------------------------------------------- declared thresholds
# TAIL_FRACTION (0.10), TAIL_MIN_MODES (2): the tail window, defined in conatus.ir.tails
TAIL_TARGET = 1e-8         # tail <= this: "resolved" (default target of the recommendation)
TAIL_MARGINAL = 1e-4       # tail <= this: "marginal"; above: "under-resolved"
FIT_FLOOR = 1e-13          # envelope below FIT_FLOOR * max: round-off plateau, not fitted
FIT_FRACTION = 0.5         # the decay is fitted on the last half of the modes above the floor
MIN_FIT_POINTS = 3         # fewer points: no decay rate, no estimate
CFL_REFERENCE = 1.0        # CFL number printed against 1 (indicator only)
MAX_MODES_ESTIMATE = 1 << 16   # the estimate gives up above this many mode numbers

_NOT_IN_STATE = "not in the state"
_ASSUMPTION = ("assumes the exponential decay fitted on the resolved modes continues beyond them "
               "(analytic field, asymptotic regime); unreliable for fronts/shocks or "
               "pre-asymptotic spectra, and a nonlinear state may change at the new N")


# ---------------------------------------------------------------- basis helpers
def _size_for(modes: int, basis) -> int:
    """Basis size N that holds ``modes`` mode numbers."""
    return modes if _family(basis) == "poly" else 2 * modes


def _envelope(c: np.ndarray, axis: int, basis) -> np.ndarray:
    """Monotone envelope E[m] of |c| along ``axis`` (max over every other axis)."""
    a = np.moveaxis(np.abs(np.asarray(c)), axis, 0).reshape(c.shape[axis], -1).max(axis=1)
    mnum, M = _mode_numbers(basis)
    if not np.all(np.isfinite(a)):
        # a NaN/inf coefficient makes the whole envelope non-finite (audit "assurances",
        # Python's max(0.0, nan) is 0.0, so an all-NaN field was "zero" and the report
        # said "all resolved"; a NaN in the tail was dropped from the tail)
        return np.full(M, np.nan)
    return mode_envelope(a, mnum, M)


# ---------------------------------------------------------------- one direction
@dataclass
class DirectionResolution:
    """Resolution of one variable along one direction (see the module docstring)."""
    __repr__ = compact_repr   # one line, arrays by shape

    variable: str
    coord: str
    basis: str
    N: int
    n_modes: int
    dealias: float
    grid_size: int
    envelope: np.ndarray = field(repr=False)
    tail: float
    n_tail: int
    decay_rate: float | None          # sigma per mode number (natural log); None: no fit
    fit_points: int
    verdict: str
    target: float
    marginal: float
    _fit: tuple[float, float] | None = field(default=None, repr=False)   # (a, sigma)
    _family: str = field(default="poly", repr=False)
    #: rounding of a large mean over the variation (``conatus.ir.tails.envelope_floor``; inf when
    #: the variation is not above it), stated beside the tail
    rounding: float = 0.0

    @property
    def scale(self) -> float:
        """max |c| of the variable (absolute size: a tail of round-off-sized data means nothing)."""
        return float(self.envelope.max()) if self.envelope.size else 0.0

    def modes_for(self, target: float | None = None) -> int | None:
        """Basis size N predicted to reach ``target`` (default: the report's target), from the
        fitted exponential decay; None when no decay could be fitted. Never applied."""
        target = self.target if target is None else float(target)
        if self._fit is None or self.decay_rate is None or self.decay_rate <= 0:
            return None
        a, sigma = self._fit
        E = self.envelope
        emax = float(E[1]) if E.size >= 2 and E[1] > 0 else float(E.max())  # above mode 0
        for M in range(max(TAIL_MIN_MODES, 1), MAX_MODES_ESTIMATE):
            if M - _n_tail(M) < 1:            # a window holding the mean judges nothing
                continue
            if math.exp(a - sigma * (M - _n_tail(M))) / emax <= target:
                return M if self._family == "poly" else 2 * M
        return None

    def recommendation(self, target: float | None = None) -> str:
        """One declared line: keep, or increase N to ~value (never applied)."""
        target = self.target if target is None else float(target)
        name = f"N{self.coord}"
        if self.verdict == "zero":
            return f"{self.variable}/{self.coord}: identically zero, nothing to judge"
        if self.verdict == "non-finite":
            return (f"{self.variable}/{self.coord}: non-finite coefficients (NaN or inf): the state "
                    "is not a number, its resolution cannot be judged")
        if self.verdict == "mean rounding":
            r = ("its variation is not above the rounding of its mean" if math.isinf(self.rounding)
                 else f"the rounding of its mean, {self.rounding:.1e} of its variation, spans the "
                 f"{target:.0e} target")
            return (f"{self.variable}/{self.coord}: not judged (tail {self.tail:.1e} as measured): "
                    f"{r}; write the field about its mean (a perturbation) to judge it")
        if self.verdict == "too few modes":
            return (f"{self.variable}/{self.coord}: {self.n_modes} mode number(s), no tail window "
                    f"apart from the mean: not judged; increase {name} to judge the resolution")
        if self.tail <= target:
            return (f"{self.variable}/{self.coord}: keep {name}={self.N} "
                    f"(tail {self.tail:.1e} <= {target:.0e} target)")
        n = self.modes_for(target)
        if n is None:
            return (f"{self.variable}/{self.coord}: tail {self.tail:.1e} > {target:.0e} target; no "
                    "exponential decay could be fitted, so no size is estimated: increase "
                    f"{name} (e.g. x1.5) and run the report again")
        return (f"{self.variable}/{self.coord}: increase {name} from {self.N} to ~{max(n, self.N + 1)}"
                f": tail {self.tail:.1e} > {target:.0e} target; estimated from the fitted decay "
                f"rate {self.decay_rate:.3g}/mode, assuming it continues beyond the resolved modes; "
                "not applied")

    def to_dict(self) -> dict:
        return {"variable": self.variable, "coord": self.coord, "basis": self.basis, "N": self.N,
                "n_modes": self.n_modes, "dealias": self.dealias, "grid_size": self.grid_size,
                "scale": self.scale, "tail": self.tail, "n_tail": self.n_tail, "decay_rate": self.decay_rate,
                "fit_points": self.fit_points, "verdict": self.verdict, "rounding": self.rounding,
                "N_for_target": self.modes_for(), "target": self.target,
                "envelope": [float(x) for x in self.envelope]}


def _rounding_beside(e: DirectionResolution) -> str:
    """The rounding of a large mean beside a verdict, when it matters (``ROUNDING_SHOWN``)."""
    r = getattr(e, "rounding", 0.0)
    if not r > 0 or not (math.isinf(r) or not r < ROUNDING_SHOWN * e.tail):
        return ""
    return (" (variation not above the rounding of its mean)" if math.isinf(r)
            else f" (rounding of its mean {r:.1e})")


def _analyse(variable: str, c: np.ndarray, axis: int, basis, target: float,
             marginal: float) -> DirectionResolution:
    """Tail, fitted decay and verdict of ``c`` along ``axis`` (basis ``basis``)."""
    E = _envelope(c, axis, basis)
    M, emax = E.size, float(E.max()) if E.size else 0.0
    nt = _n_tail(M)
    fit, sigma, npts = None, None, 0
    if emax > 0 and np.isfinite(emax):
        # a tail window that covers every mode number holds the mean (mode 0) too: its "tail"
        # would be 1 whatever the data (earlier versions: a constant on N = 4 Fourier
        # modes was "under-resolved, tail 1.0"; same rule as the run-time check of lot B)
        tail = envelope_tail(E, emax) if M - nt >= 1 else float("nan")
        j = judge_envelope(E, target) if M - nt >= 1 else None
        rounding = j.rounding if j is not None else 0.0
        # the fit and its floor follow the variation (modes above 0), not the mean (SW4)
        ref = float(E[1]) if M >= 2 and E[1] > 0 else emax
        idx = np.nonzero(E > FIT_FLOOR * ref)[0]
        idx = idx[idx >= 1] if M >= 2 and idx.size and (idx >= 1).sum() >= MIN_FIT_POINTS else idx
        idx = idx[int(len(idx) * (1 - FIT_FRACTION)):] if len(idx) >= 2 * MIN_FIT_POINTS else idx
        npts = int(idx.size)
        if npts >= MIN_FIT_POINTS:
            slope, a = np.polyfit(idx.astype(float), np.log(E[idx]), 1)
            sigma, fit = float(-slope), (float(a), float(-slope))
        # the measured tail is kept; the rounding of a large mean decides only whether it can be
        # judged and is stated beside it: "under-resolved" or "marginal" only above it, "resolved"
        # only when the measured tail itself is at the target, else "mean rounding" (not judged)
        net = tail - rounding
        verdict = ("too few modes" if M - nt < 1 else "mean rounding" if not j.judged
                   else "resolved" if tail <= target
                   else "under-resolved" if net > marginal else "marginal")
    elif emax == 0:
        tail, verdict, rounding = 0.0, "zero", 0.0
    else:
        tail, verdict, rounding = float("nan"), "non-finite", 0.0
    return DirectionResolution(variable, basis.coord.name, type(basis).__name__, basis.size, M,
                               float(basis.dealias), int(basis.grid_size), E, tail, nt, sigma,
                               npts, verdict, target, marginal, fit, _family(basis), rounding)


# ---------------------------------------------------------------- "how many modes?"
@dataclass
class ModeEstimate:
    """``estimate_modes`` result: current tail, fitted decay, N predicted for the target."""

    direction: DirectionResolution
    target: float

    @property
    def N(self) -> int | None:
        return self.direction.modes_for(self.target)

    def explain(self) -> str:
        d = self.direction
        rate = "none (no decay fitted)" if d.decay_rate is None else f"{d.decay_rate:.3g}/mode"
        n = self.N
        return (f"How many modes? {d.basis} N={d.N}: tail {d.tail:.2e} ({d.verdict}), decay rate "
                f"{rate}; N for tail <= {self.target:.0e}: "
                + (f"~{n}" if n is not None else "not estimable")
                + f". Assumption: {_ASSUMPTION}.")

    def __str__(self) -> str:
        return self.explain()


def estimate_modes(coeffs: Any, basis, *, axis: int = -1,
                   target: float = TAIL_TARGET) -> ModeEstimate:
    """"How many modes?" for one coefficient array along ``axis`` in ``basis`` (layout of
    ``conatus.reference.transforms``): the N predicted to bring the tail under ``target`` from the
    fitted exponential decay. Declared estimate, never applied."""
    c = np.asarray(coeffs)
    ax = axis % c.ndim
    if c.shape[ax] != basis.size:
        raise OptionError(f"estimate_modes: {c.shape[ax]} coefficients along axis {axis}, "
                          f"basis has N={basis.size}",
                          fix="pass the coefficient array of this basis (not grid values)")
    return ModeEstimate(_analyse("f", c, ax, basis, float(target), TAIL_MARGINAL), float(target))


# ---------------------------------------------------------------- the report
@dataclass
class ResolutionReport:
    """Per (variable, direction) resolution, declared thresholds, optional CFL, recommendations."""

    problem: str
    entries: list[DirectionResolution]
    skipped: list[tuple[str, str]]              # (variable, reason)
    target: float
    marginal: float
    cfl: dict | None = None

    @property
    def unmeasured(self) -> list[str]:
        """Variables of the plan the report did not measure because the state lacks them (tau
        variables and constants are not counted). An empty state never gives zero
        entries, ``ok=True`` and "all resolved"."""
        return [v for v, why in self.skipped if why == _NOT_IN_STATE]

    @property
    def complete(self) -> bool:
        """True when every variable of the plan with a spectral direction was measured."""
        return not self.unmeasured and bool(self.entries)

    @property
    def ok(self) -> bool:
        """True when the report is complete and every (variable, direction) is resolved (or
        identically zero)."""
        return self.complete and all(e.verdict in ("resolved", "zero") for e in self.entries)

    def _headline(self) -> str:
        if not self.entries:
            return "NOT MEASURED (no variable of the plan measured)"
        if self.unmeasured:
            return ("INCOMPLETE: not measured " + ", ".join(self.unmeasured)
                    + ("; the measured ones all resolved" if all(
                        e.verdict in ("resolved", "zero") for e in self.entries)
                       else "; NOT all measured ones resolved"))
        return "all resolved" if self.ok else "NOT all resolved"

    def entry(self, variable: str, coord: str) -> DirectionResolution:
        for e in self.entries:
            if e.variable == variable and e.coord == coord:
                return e
        raise KeyError(f"no entry for ({variable!r}, {coord!r})")

    def recommend(self, target: float | None = None) -> list[str]:
        """Declared recommendation lines (one per entry needing more modes); nothing is changed."""
        t = self.target if target is None else float(target)
        return [e.recommendation(t) for e in self.entries
                if e.verdict not in ("zero",) and not e.tail <= t]   # a NaN tail is no pass

    def thresholds(self) -> str:
        return (f"tail = max |c| over the last max({TAIL_MIN_MODES}, ceil({TAIL_FRACTION:g} M)) "
                f"mode numbers / max |c| (M mode numbers per direction); resolved <= "
                f"{self.target:.0e}, marginal <= {self.marginal:.0e}, under-resolved above; decay "
                f"fitted on the last {FIT_FRACTION:g} of the modes above {FIT_FLOOR:.0e} x max")

    def explain(self) -> str:
        lines = [f"Resolution report for '{self.problem}': " + self._headline(),
                 "  " + self.thresholds(),
                 f"  {'variable':10s} {'dir':4s} {'basis':14s} {'N':>5s} {'dealias':>7s} "
                 f"{'max|c|':>9s} {'tail':>9s} {'decay/mode':>10s}  verdict"]
        for e in self.entries:
            rate = "-" if e.decay_rate is None else f"{e.decay_rate:.3g}"
            lines.append(f"  {e.variable:10s} {e.coord:4s} {e.basis:14s} {e.N:5d} "
                         f"{e.dealias:7.3g} {e.scale:9.1e} {e.tail:9.1e} {rate:>10s}  {e.verdict}"
                         + _rounding_beside(e))
        for v, why in self.skipped:
            lines.append(f"  skipped {v}: {why}")
        lines.append("  dealias: the tail is measured on the N kept coefficients; aliasing of the "
                     "nonlinear terms on the dealiased grid is not measured here")
        if self.cfl is not None:
            c = self.cfl
            lines.append(f"  advective CFL ({c['velocity']}, dt={c['dt']:g}{c['dt_source']}): "
                         f"{c['cfl']:.3g} (reference {CFL_REFERENCE:g}); it limits the step for "
                         "stability and does not estimate the time error")
        recs = self.recommend()
        lines.append("  suggested resolutions (the plan is unchanged):")
        lines.append(f"    estimated N: {_ASSUMPTION}")
        if recs:
            lines += ["    " + r for r in recs]
        elif not self.entries:
            lines.append("    none: nothing was measured (pass the state of every variable)")
        else:
            lines.append("    none: every measured tail is under the target"
                         + (f" (not measured: {', '.join(self.unmeasured)})"
                            if self.unmeasured else ""))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()

    def to_dict(self) -> dict:
        return {"problem": self.problem, "ok": self.ok, "complete": self.complete,
                "unmeasured": self.unmeasured, "target": self.target,
                "marginal": self.marginal, "definition": self.thresholds(),
                "entries": [e.to_dict() for e in self.entries],
                "skipped": [list(s) for s in self.skipped], "cfl": self.cfl,
                "recommendations": self.recommend()}

    def _repr_html_(self) -> str:
        esc = html.escape
        rows = "".join(
            f"<tr><td>{esc(e.variable)}</td><td>{esc(e.coord)}</td><td>{esc(e.basis)}</td>"
            f"<td>{e.N}</td><td>{e.dealias:g}</td><td>{e.scale:.1e}</td><td>{e.tail:.1e}</td>"
            f"<td>{'-' if e.decay_rate is None else f'{e.decay_rate:.3g}'}</td>"
            f"<td>{esc(e.verdict + _rounding_beside(e))}</td></tr>" for e in self.entries)
        recs = "".join(f"<li>{esc(r)}</li>" for r in self.recommend()) or "<li>none</li>"
        cfl = ("" if self.cfl is None else
               f"<p>Advective CFL: {self.cfl['cfl']:.3g} (a stability limit; it does not estimate the time "
               "error)</p>")
        return (f"<div><b>Resolution report: {esc(self.problem)}</b> "
                f"({esc(self._headline())})"
                f"<p><small>{esc(self.thresholds())}</small></p>"
                "<table><tr><th>variable</th><th>dir</th><th>basis</th><th>N</th><th>dealias</th>"
                f"<th>max|c|</th><th>tail</th><th>decay/mode</th><th>verdict</th></tr>{rows}</table>{cfl}"
                f"<p>Suggested resolutions (the plan is unchanged):</p><ul>{recs}</ul></div>")


# ---------------------------------------------------------------- state -> coefficients
def _coefficients(plan, state: Any, layout: str | None) -> dict[str, np.ndarray]:
    """Variable name -> coefficient array, from an IVPSolver, an LBVPSolution or a mapping."""
    from .reference.evaluate import FieldData
    names = {v.name: v for v in plan.variables}
    if hasattr(state, "coeffs") and hasattr(state, "system") and hasattr(state, "plan"):
        if state.plan is not plan:
            raise OptionError("resolution report: the solver was built on another plan",
                              fix="call solver.plan.resolution_report(solver)")
        return {v.name: np.asarray(state.coeffs(v.name)) for v in state.system.variables}
    if hasattr(state, "coeffs") and isinstance(state.coeffs, Mapping):  # LBVPSolution
        return {k: np.asarray(v) for k, v in state.coeffs.items()}
    if not isinstance(state, Mapping):
        raise InputTypeError(
            f"resolution report: unsupported state {type(state).__name__}",
            fix="pass an IVPSolver, an LBVPSolution, or a mapping {variable or name: FieldData "
                "(or array with layout='coeff'/'grid' declared)}")
    out = {}
    for k, d in state.items():
        name = k if isinstance(k, str) else getattr(k, "name", None)
        if name not in names:
            raise OptionError(f"resolution report: {name!r} is not a variable of the plan",
                              fix="valid names: " + ", ".join(names))
        v = names[name]
        if callable(d) and not isinstance(d, (np.ndarray, FieldData)):
            out[name] = plan._to_coeffs(plan._as_grid(v, d), v.domain, v.rank)   # f(X, ...)
        elif isinstance(d, FieldData):
            if d.layout == "coeff":
                out[name] = _check_shape(plan, v, d.data, "coeff")
            else:
                out[name] = plan._to_coeffs(plan._as_grid(v, d), v.domain, v.rank)
        elif layout == "coeff":
            out[name] = _check_shape(plan, v, d, "coeff")
        elif layout == "grid":
            out[name] = plan._to_coeffs(_check_shape(plan, v, d, "grid"), v.domain, v.rank)
        else:
            raise InputTypeError(
                f"resolution report: bare array for {name!r} with no declared layout",
                why="grid values and coefficients have the same shape; guessing would give a "
                    "meaningless tail",
                fix="wrap it in FieldData(field, data, layout=...) or pass layout='coeff'/'grid'")
    return out


def _check_shape(plan, v, data: Any, layout: str) -> np.ndarray:
    """``data`` as an array of the shape of variable ``v`` on ``plan`` (components first, then
    one axis per coordinate; coefficient and grid layouts have the same shape on a Cartesian
    plan). A wrongly shaped array is refused with its shape (a 2-entry array for an N = 16
    variable would otherwise raise a bare IndexError inside the tail measurement)."""
    a = np.asarray(data)
    want = plan._grid_shape(v.domain, v.tensorsig)
    if a.shape != want:
        raise InputTypeError(
            f"resolution report: {v.name!r} has shape {a.shape}, the plan's {layout} layout of "
            f"{v.name} has shape {want}",
            why=f"the tail is read along each axis of the {layout} array; another shape has no "
                "mode numbers to read",
            fix=f"pass the {layout} array of {v.name} on this plan (shape {want}), e.g. "
                f"solver.coeffs({v.name!r}), or the solver itself")
    return a


class _GridView:
    """Minimal solver face (``plan``, ``grid(name)``) for ``conatus.timestep.control.CFL``."""

    def __init__(self, plan, coeffs: Mapping[str, np.ndarray]) -> None:
        self.plan, self._c = plan, coeffs

    def grid(self, name: str) -> np.ndarray:
        return self.plan.to_grid(name, self._c[name])


def resolution_report(plan, state: Any, *, target: float = TAIL_TARGET,
                      marginal: float = TAIL_MARGINAL, velocity: str | None = None,
                      dt: float | None = None, layout: str | None = None,
                      include_taus: bool = False) -> ResolutionReport:
    """Spectral-tail resolution report of ``state`` on ``plan`` (module docstring: definitions).

    ``state``: an ``IVPSolver`` (its current coefficients), an ``LBVPSolution``, or a mapping
    {variable or name: FieldData | callable of the grids | array} (bare arrays need
    ``layout='coeff'`` or ``'grid'``).
    ``velocity`` (+ ``dt``, default ``solver.dt``): adds the advective CFL number. Tau variables
    are skipped unless ``include_taus``. Read-only: the plan and the state are never modified."""
    from .discretize.plan import Plan
    if not isinstance(plan, Plan):
        raise UnsupportedError(
            f"resolution report: {type(plan).__name__} is not supported (Cartesian Plan only)",
            where="conatus.resolution.resolution_report",
            why="polar/spherical bases have per-group radial degrees and (l, m) spectra that the "
                "tail definition here does not interpret; a guessed tail would be wrong",
            fix="inspect the radial/spherical coefficients yourself; curvilinear support is not "
                "implemented yet")
    if not (0 < target <= marginal):
        raise OptionError(f"resolution report: need 0 < target <= marginal "
                          f"(got {target!r}, {marginal!r})")
    coeffs = _coefficients(plan, state, layout)
    coords = plan.domain.coordsys.coords
    entries, skipped = [], []
    for v in plan.variables:
        if v in plan.taus and not include_taus:
            skipped.append((v.name, "tau variable (include_taus=True to report it)"))
            continue
        dirs = [(i, v.domain.basis(crd)) for i, crd in enumerate(coords)
                if v.domain is not None and v.domain.basis(crd) is not None
                and v.domain.basis(crd).size > 1]
        if not dirs:
            skipped.append((v.name, "no spectral direction (constant)"))
            continue
        if v.name not in coeffs:
            skipped.append((v.name, _NOT_IN_STATE))
            continue
        for i, b in dirs:
            _family(b)                     # refuses an unknown basis by name
            entries.append(_analyse(v.name, coeffs[v.name], v.rank + i, b, float(target),
                                    float(marginal)))
    cfl = None
    if velocity is not None:
        from .timestep.control import CFL
        src = ""
        if dt is None:
            if not hasattr(state, "dt"):
                raise OptionError("resolution report: velocity given without dt",
                                  fix="pass dt=... (or an IVPSolver, whose dt is used)")
            dt, src = state.dt, " from solver.dt"
        dt_max = CFL(_GridView(plan, coeffs), velocity, 1.0).compute()
        # a fluid at rest (dt_max = inf) has CFL 0; a NaN velocity gives a NaN CFL, never 0
        # (audit "assurances": every non-finite dt_max used to print CFL 0)
        # an infinite velocity has dt_max = 0: CFL inf (review: ZeroDivisionError)
        cfl = {"velocity": velocity, "dt": float(dt), "dt_source": src,
               "cfl": (0.0 if dt_max == np.inf else np.inf if dt_max == 0
                       else float(dt) / float(dt_max))}
    return ResolutionReport(plan.problem.name, entries, skipped, float(target), float(marginal), cfl)


@dataclass
class SolutionTails:
    """Spectral tails of a solved boundary-value problem (``solution_tails``)."""
    bad: list[str] = field(default_factory=list)        # "u along z: tail 2e-01 (N = 32)"
    short: list[str] = field(default_factory=list)      # too few modes to judge
    worst: tuple[str, float] | None = None              # largest judged tail and where
    skipped: str = ""                                   # why nothing was judged
    nonfinite: list[str] = field(default_factory=list)  # unknowns holding NaN or inf
    unread: list[str] = field(default_factory=list)     # directions without readable mode numbers
    small: list[str] = field(default_factory=list)      # unknowns at the rounding of a coupled one
    data_worst: float | None = None                     # largest tail of the data
    aliased: list[str] = field(default_factory=list)    # given fields the grid cannot see
    unprobed: list[str] = field(default_factory=list)   # callables the probe left alone, and why
    small_data: list[str] = field(default_factory=list)  # data at the rounding of their evaluation
    rounding: list[str] = field(default_factory=list)   # tails at the rounding of a cancelling right-hand side
    offset: list[str] = field(default_factory=list)     # directions whose mean rounds above the level
    constant: list[str] = field(default_factory=list)   # variation not above the mean's rounding
    slow: list[str] = field(default_factory=list)       # slow decay on a mapped axis
    unconfirmed: list[str] = field(default_factory=list)  # the same, without a second estimate
    noise_rows: set = field(default_factory=set, repr=False)   # equations whose data are rounding
    evaluated: bool = field(default=False, repr=False)  # noise_rows measured (_evaluation_noise)
    doubtful: list[str] = field(default_factory=list)   # too short to judge, with a large last coefficient
    how: str = field(default="raise N along these directions", repr=False)

    def statement(self) -> str:
        """The explain() line(s) of the check."""
        lines = []
        if self.nonfinite:
            lines.append("resolution check: non-finite coefficients in "
                         + ", ".join(self.nonfinite))
        if self.bad:
            lines.append(f"resolution check: UNDER-RESOLVED, {'; '.join(self.bad)} (relative "
                         f"spectral tail above SOLVE_TAIL_TOL = {SOLVE_TAIL_TOL:g}): the last "
                         "coefficients are that fraction of the largest and the error may be of that order, "
                         "although the residual may be small; " + self.how)
        if self.slow:
            lines.append("resolution check: SLOW DECAY, " + "; ".join(self.slow) + f" (above "
                         f"SOLVE_TAIL_TOL = {SOLVE_TAIL_TOL:g}): the coefficients fall slowly, so the "
                         "tail alone understates the error, estimated from truncations of the "
                         "solved system; raise N, change the map, or factor the decay out of the unknown")
        if self.unconfirmed:
            lines.append("resolution check: coefficients that fall slowly on an infinite axis, without "
                         "two estimates of the error above SOLVE_TAIL_TOL: "
                         + "; ".join(self.unconfirmed) + "; compare two values of N")
        if self.offset:
            lines.append("resolution check: NOT JUDGED, the rounding of a large mean spans "
                         f"SOLVE_TAIL_TOL = {SOLVE_TAIL_TOL:g} of the variation, or the variation "
                         "is not above it: " + "; ".join(self.offset) + " (the tail as measured, "
                         "which that rounding can raise or lower; write the unknown or the data "
                         "about its mean to have it judged)")
        if self.constant:
            lines.append("resolution check: not judged, a variation not above the rounding of its "
                         "mean (a constant to rounding): "
                         + "; ".join(self.constant))
        if not self.bad and self.worst is not None:
            lines.append(f"resolution check: largest {'judged ' if self.offset else ''}spectral tail "
                         f"{self.worst[1]:.1e} "
                         f"({self.worst[0]}), below SOLVE_TAIL_TOL = {SOLVE_TAIL_TOL:g}; a tail "
                         "is a necessary sign of convergence, not a proof")
        elif not self.bad and not self.offset and self.skipped:
            lines.append(f"resolution check: not run ({self.skipped})")
        if self.unprobed:
            lines.append("resolution check: not sampled off the grid, or only down to a width: "
                         + "; ".join(self.unprobed))
        if self.aliased:
            lines.append("resolution check: INPUT DATA NOT RESOLVED, " + "; ".join(self.aliased)
                         + f" (largest misfit off the grid relative to the data's variation, above SOLVE_DATA_PROBE_TOL = "
                         f"{SOLVE_DATA_PROBE_TOL:g}): the grid values of this data do not represent "
                         "it, whatever the tails say; raise N")
        if self.short:
            lines.append(f"resolution check: not judged, fewer than {SOLVE_TAIL_MIN_MODES} mode "
                         "numbers: " + "; ".join(self.short))
        if self.unread:
            lines.append("resolution check: not judged, no mode numbers read here: " + "; ".join(self.unread)
                         + "; compare two values of N")
        if self.small:
            lines.append(f"resolution check: not judged, below {SOLVE_TAIL_FLOOR:g} of an unknown the "
                         "equations couple it to, in the units of the equations: "
                         + ", ".join(self.small))
        if self.rounding:
            lines.append("resolution check: tail not judged, at the rounding of a right-hand side whose "
                         "terms cancel or of the data (the field is no larger than its measured response to a "
                         "rounding-size perturbation of the data, e.g. the last correction of a Newton "
                         "iteration): " + "; ".join(self.rounding))
        if self.small_data:
            lines.append("resolution check: tail not judged, at the rounding of the data's own "
                         "evaluation, or random: " + ", ".join(self.small_data) + " (its callables are still "
                         "sampled off the grid on their own)")
        return "\n  ".join(lines)

    def warn(self) -> None:
        """UnderResolvedWarning when a direction is under-resolved; nothing else changes."""
        if self.bad:
            from .errors import UnderResolvedWarning, warn_user
            warn_user("the boundary-value solution is under-resolved: " + "; ".join(self.bad)
                       + f" (relative spectral tail above SOLVE_TAIL_TOL = {SOLVE_TAIL_TOL:g}; the "
                       "solve's small residual measures the discrete system only). The last coefficients are "
                       "that fraction of the largest: the error may be of that order. To reduce it, "
                       + self.how + ". Nothing was changed.", UnderResolvedWarning)
        if self.doubtful and not self.bad:
            from .errors import UnderResolvedWarning, warn_user
            warn_user("the resolution of the boundary-value solution cannot be judged: "
                      + "; ".join(self.doubtful) + f" of the largest (above SOLVE_SHORT_LAST = "
                      f"{SOLVE_SHORT_LAST:g}), on fewer than {SOLVE_TAIL_MIN_MODES} modes. The error may be "
                      "large: compare with a solution at a larger N along these directions. Nothing was "
                      "changed.", UnderResolvedWarning)
        if self.slow:
            from .errors import UnderResolvedWarning, warn_user
            warn_user("the boundary-value solution converges slowly on an infinite axis: "
                      + "; ".join(self.slow) + f" (above SOLVE_TAIL_TOL = {SOLVE_TAIL_TOL:g}). Its "
                      "coefficients fall slowly, as those of a function that decays slowly at "
                      "infinity do, so a small tail does not mean a small error (estimated here from "
                      "truncations of the solved system): "
                      "compare two values of N, change the map or its length, or factor the decay "
                      "out of the unknown. Nothing was changed.", UnderResolvedWarning)
        if self.offset:
            from .errors import UnderResolvedWarning, warn_user
            warn_user("the resolution of the boundary-value solution cannot be judged: "
                      + "; ".join(self.offset) + f": the rounding of the mean spans SOLVE_TAIL_TOL "
                      f"= {SOLVE_TAIL_TOL:g}, or the variation is not above it, so the tail cannot "
                      "be told from that rounding. Write the unknown about its mean to have it "
                      "judged. Nothing was changed.", UnderResolvedWarning)
        warn_aliased(self.aliased)


def _solution_axes(plan, v, c: np.ndarray, unread: list[str]
                   ) -> list[tuple[str, int, np.ndarray, int, int]]:
    """(coordinate, axis, mode number per index, number of mode numbers, size) of each direction
    of the coefficient array ``c`` of variable ``v``, in the layout of its plan. A direction whose
    mode numbers cannot be read goes to ``unread``."""
    rank = int(getattr(v, "rank", 0) or 0)
    axes = []
    if getattr(plan, "is_polar", False) or getattr(plan, "is_sphere", False):
        from .discretize.curvilinear_tails import array_axes
        return array_axes(plan, rank, c.shape)
    coords = plan.domain.coordsys.coords
    dom = v.domain
    for i, co in enumerate(coords):
        b = dom.basis(co) if dom is not None else None
        if b is None:
            continue
        if rank + i >= c.ndim or c.shape[rank + i] != b.size:
            unread.append(f"{v.name} along {co.name}")
            continue
        try:
            mnum, M = _mode_numbers(b)
        except UnsupportedError:      # no interpretable mode numbers: not judged
            unread.append(f"{v.name} along {co.name}")
            continue
        axes.append((co.name, rank + i, mnum, M, b.size))
    return axes


def _tail_axes(plan, v, c: np.ndarray, unread: list[str]) -> list[tuple[str, int, Any]]:
    """(coordinate, axis, basis or stand-in) of each direction of the coefficient array ``c`` of ``v`` that
    ``conatus.ir.tails.axis_envelopes`` reads, on every kind of plan; the others go to ``unread``."""
    from .ir.tails import axis_readable
    if hasattr(plan, "tail_axes"):            # mapped domains
        return plan.tail_axes(v)
    if getattr(plan, "is_polar", False) or getattr(plan, "is_sphere", False):
        return [(cname, axis, SimpleNamespace(mnum=mnum, M=M, size=size))
                for cname, axis, mnum, M, size in _solution_axes(plan, v, c, unread)]
    rank, axes = int(getattr(v, "rank", 0) or 0), []
    for i, co in enumerate(plan.domain.coordsys.coords):
        b = v.domain.basis(co) if v.domain is not None else None
        if b is None:
            continue
        if rank + i >= c.ndim or c.shape[rank + i] != b.size or not axis_readable(b):
            unread.append(f"{v.name} along {co.name}")
            continue
        axes.append((co.name, rank + i, b))
    return axes


#: On a direction with fewer than ``SOLVE_TAIL_MIN_MODES`` modes nothing can be called resolved. When its very
#: last coefficient is above this fraction of the variation, that is warned and not only said by
#: ``explain()`` (wall layers of a pipe on 6 radial functions were 45 % off with no warning).
SOLVE_SHORT_LAST = 1e-2


def _last_coefficient(top: float, ref: float, last: float) -> float:
    """``last`` over the variation ``ref`` when it is above ``SOLVE_SHORT_LAST`` and above the rounding
    of the mean ``top``, else 0."""
    from .ir.tails import judge_tails, offset_rounding
    j = judge_tails(last, ref, offset_rounding(top), 1.0)
    x = last / ref if ref > 0 and not j.constant else 0.0
    return x if x > SOLVE_SHORT_LAST else 0.0


def _axis_tails(plan, v, a: np.ndarray, unread: list[str], short: list[str], label: str,
                offset: list[str] | None = None, constant: list[str] | None = None,
                doubtful: list[str] | None = None) -> list[tuple[str, int, float, str]]:
    """(coordinate, size, tail, note) of the coefficient array ``a`` of ``v`` along each direction
    that has enough modes to judge; a direction with too few goes to ``short``. The tail is the
    measured one; ``note`` states the rounding of a large mean beside it when it matters
    (``conatus.ir.tails.judge_tails``). A direction whose tail cannot be told from that rounding
    goes to ``offset`` (not judged). A direction too short to judge whose last coefficient is large
    also goes to ``doubtful``."""
    from .ir.tails import axis_envelopes, judge_envelope, tail_window
    constant = offset if constant is None else constant

    def note(j) -> str:
        t = j.text()
        return t[t.index(","):] if "," in t else ""
    abs_a = np.abs(a)
    out = []
    rows = None
    if getattr(plan, "is_polar", False) or getattr(plan, "is_sphere", False):
        from .discretize.curvilinear_tails import radial_rows
        rows = radial_rows(plan, int(getattr(v, "rank", 0) or 0), a.shape)
    for cname, axis, basis in _tail_axes(plan, v, a, unread):
        size = basis.size
        if size <= 2 or getattr(basis, "M", 1) < 1:
            continue
        if rows is not None and cname == "r":
            # disk / ball: the radial rows hold N - |m|//2 / N - l//2 coefficients, the rest is
            # padding; each row is measured over its own length (one window over the
            # full array never saw the last coefficients of the high-m / high-l rows, and a disk
            # state 57 % off its converged value had the worst tail 2e-15, 0.5.0 and 0.5.1)
            from .discretize.curvilinear_tails import ragged_tail, short_rows_text
            H = np.moveaxis(abs_a, (rows.axis, axis), (0, 1)).reshape(
                abs_a.shape[rows.axis], size, -1).max(axis=2)
            j, few = ragged_tail(
                H, rows, lambda n: n >= SOLVE_TAIL_MIN_MODES and n - tail_window(n) >= 1,
                SOLVE_TAIL_TOL)
            if few:
                short.append(f"{label} along {cname} for {short_rows_text(rows, few)}")
                ends = [float(H[i, min(int(rows.lengths[i]), H.shape[1]) - 1]) for i in few
                        if rows.lengths[i] > 1]
                x = _last_coefficient(float(H[:, 0].max()), float(H[:, 1:].max()), max(ends, default=0.0))
                if x and doubtful is not None:
                    doubtful.append(f"{label} along {cname} (N = {size}): last coefficient {x:.1e}")
            if j is None:
                continue
            if not j.judged:
                if offset is not None:
                    (constant if j.constant else offset).append(
                        f"{label} along {cname} (N = {size}): {j.text()}")
                continue
            out.append((cname, size, j.tail, note(j)))
            continue
        host = np.moveaxis(abs_a, axis, 0).reshape(abs_a.shape[axis], -1).max(axis=1)
        for e in axis_envelopes(basis, host):
            at = f"{cname}{e.where}"
            if not e.largest > 0:
                continue
            if e.modes < SOLVE_TAIL_MIN_MODES or not e.judgeable:
                short.append(f"{label} along {at} (N = {e.size})")
                # a solution even about the middle has a zero last coefficient on an even N: the larger of
                # the last two (E is monotone). Not on 4 modes, where 1 - z^2, exact, looks the same
                last = float(e.E[-2 if e.adds_up and e.modes >= 5 else -1])
                x = _last_coefficient(e.largest, float(e.E[1]), last) if e.modes > 2 else 0.0
                if x and doubtful is not None:
                    doubtful.append(f"{label} along {at} (N = {e.size}): last coefficient {x:.1e}")
                continue
            j = judge_envelope(e.E, SOLVE_TAIL_TOL)
            if not j.judged:
                # the threshold lies within the rounding of the mean, or the variation is not above
                # it: neither "resolved" nor "under-resolved" can be said
                if offset is not None:
                    (constant if j.constant else offset).append(
                        f"{label} along {at} (N = {e.size}): {j.text()}")
                continue
            out.append((at, e.size, j.tail, note(j)))
    return out


def _slow_decay(plan: Any, v: Any, a: np.ndarray) -> list[tuple[str, int, float, float]]:
    """(coordinate, size, exponent p, first estimate of the error) of each mapped direction along
    which the coefficients of ``v`` fall as m^-p, p < ``SOLVE_SLOW_DECAY``, between M / 4 and M / 2.

    The estimate is the sum of E(M/2) (2 m / M)^-p over m >= M, relative to the variation of the
    unknown (at most M E(M/2): the sum diverges at p = 1). It takes the decay for a power law, which
    one exponent cannot show: it selects the solutions ``_truncation_error`` is computed for."""
    from .ir.maps import is_mapped
    from .ir.tails import mode_envelope, offset_rounding
    if getattr(plan, "is_polar", False) or getattr(plan, "is_sphere", False) or v.domain is None:
        return []
    out = []
    names = {c.name: v.domain.basis(c) for c in plan.domain.coordsys.coords}
    for cname, axis, mnum, M, size in _solution_axes(plan, v, a, []):
        if M < SOLVE_TAIL_MIN_MODES or not is_mapped(names[cname]):
            continue
        E = mode_envelope(np.moveaxis(np.abs(a), axis, 0).reshape(size, -1).max(axis=1), mnum, M)
        low, mid = M // 4, M // 2
        if not E[mid] > offset_rounding(E[0]) or not E[1] > 0:
            continue                      # nothing left at half of the modes but rounding
        p = float(np.log(E[low] / E[mid]) / np.log(mid / low))
        if not p < SOLVE_SLOW_DECAY:
            continue
        left = float(E[mid] / E[1]) * M
        if p > 1:
            left = min(left, left * (mid / M) ** p / (p - 1))
        out.append((cname, size, p, left))
    return out


def _data_of_solution(plan: Any, group: Any, x: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, list]:
    """The right-hand side of the full group system that ``x`` solves, without its tau terms, and per
    bulk block (first row, conversion matrix, Chebyshev coefficients of the data)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    gm = plan._assemble(group)
    b = gm.L @ np.where(tau, 0.0, x)
    blocks = []
    for i, (eq, ol) in enumerate(zip(plan.problem.equations, plan.eq_layouts(group), strict=True)):
        if not ol.zdep:
            continue
        for ci, c in enumerate(np.ndindex(*(cs.dim for cs in eq.lhs.tensorsig))):
            conv = sp.csc_matrix(plan.layout.zconv(gm.lam[(i, c)]))
            for fj in range(ol.nf):
                at = ol.offset + ci * ol.block + fj * ol.nz
                blocks.append((at, conv, spla.spsolve(conv, b[at:at + ol.nz])))
    return b, blocks


def _data_on_fewer_points(b: np.ndarray, blocks: list, n: int, nc: int) -> np.ndarray:
    """``b`` with the data of every bulk block sampled on ``nc`` Chebyshev-Gauss points, nc > n / 2,
    as a solve with ``nc`` modes would: T_(2 nc - m) is -T_m there and T_nc is 0. Cutting the series
    instead is wrong where the data are small, and a mapped operator divides by that size."""
    out = b.copy()
    for at, conv, f in blocks:
        g = f[:nc].copy()
        m = np.arange(nc + 1, n)
        g[2 * nc - m] -= f[m]
        out[at:at + nc] = conv[:nc, :nc] @ g
    return out


def _truncated(A: Any, b: np.ndarray, rows: np.ndarray, cols: np.ndarray, tau: np.ndarray,
               n: int, nc: int) -> np.ndarray:
    """Solution, one entry per column, of the group system A y = b cut to ``nc`` of its ``n`` modes. ``rows`` / ``cols``: mode number of each equation row / unknown column, -1 for one without
    (boundary conditions, constants); ``tau``: mask of the tau columns. The entries of a tau column in
    the upper half of the modes (its lift, which sits on the last ones) move down with the cut."""
    import scipy.sparse as sp

    from .discretize.equation_scale import solve_scaled
    C = sp.coo_matrix(A)
    row = C.row.copy()
    lift = tau[C.col] & (rows[row] >= n // 2)
    keep_col = cols < nc
    keep_row = rows < nc
    use = keep_col[C.col] & np.where(lift, True, keep_row[row])
    # consecutive rows of a block are one mode apart, two in the subspace of a parity across the axis
    row[lift] -= (n - nc) // (rows[row[lift]] - rows[row[lift] - 1])
    use &= keep_row[row]
    to_row, to_col = np.cumsum(keep_row) - 1, np.cumsum(keep_col) - 1
    Ac = sp.csr_matrix((C.data[use], (to_row[row[use]], to_col[C.col[use]])),
                       shape=(int(keep_row.sum()), int(keep_col.sum())))
    y = np.zeros(cols.size, dtype=np.result_type(b, A.dtype))
    y[keep_col] = solve_scaled(Ac.tocsc(), b[keep_row])
    return y


def _power_remainder(n: int, large: int, small: int, d_large: float, d_between: float) -> float:
    """Error at ``n`` modes of a sequence u_N = u + A N^-s, from |u_large - u_n| = ``d_large`` and
    |u_small - u_large| = ``d_between`` (small < large < n): s by bisection, within
    ``SOLVE_TRUNCATION_ORDERS``. An upper bound for an error that falls faster and faster."""
    if not d_large > 0:
        return 0.0
    lo, hi = SOLVE_TRUNCATION_ORDERS

    def ratio(s: float) -> float:          # d_large / d_between, decreasing in s
        return (1.0 - (large / n) ** s) / ((large / small) ** s - 1.0)
    want = d_large / d_between if d_between > 0 else np.inf
    if want >= ratio(lo):
        s = lo
    else:
        for _ in range(60):
            s = 0.5 * (lo + hi)
            lo, hi = (s, hi) if ratio(s) > want else (lo, s)
    return d_large / ((n / large) ** s - 1.0)


def _truncation_error(plan: Any, coeffs: Mapping[str, np.ndarray]) -> dict[str, tuple[float, float]] | None:
    """Two estimates of the error of each unknown relative to its variation, from the solved system
    itself: it is cut to about 7/8, 3/4 and 9/16 of the modes of the bounded direction and solved with
    the same data on as many points, and the differences are continued as a power of N
    (``_power_remainder``), once from the two larger cuts and once from the two smaller ones. Both are
    exact for an error ~ N^-s; for one that falls faster both are too large. The coarser data are read off
    the interpolant of the given ones, so the error of sampling the data on n points is not in either
    estimate: data with a kink inside the interval make both too small (the data probe judges those).
    None when the plan is not of the kind that can be cut, or a cut system is singular."""
    from .discretize.plan import Plan
    variables = list(getattr(plan, "variables", ()))
    if not isinstance(plan, Plan) or any(v.name not in coeffs for v in variables):
        return None
    n = plan.layout.nz
    cuts = [n]
    for part in (7 / 8, 3 / 4, 9 / 16):                    # even steps: an even or odd solution keeps its last mode
        cuts.append(min(cuts[-1] - 2, n - 2 * round(n * (1 - part) / 2)))
    if cuts[-1] < 4:
        return None
    coords = plan.domain.coordsys.coords
    zax = coords.index(plan.layout.zcoord)
    fax = [coords.index(d.coord) for d in plan.layout.fdirs]
    full = {v.name: np.asarray(coeffs[v.name]) for v in variables}
    starts = dict(zip(full, np.cumsum([0] + [a.size for a in full.values()]), strict=False))
    flat = np.concatenate([a.ravel() for a in full.values()])
    number = {k: starts[k] + np.arange(a.size).reshape(a.shape) for k, a in full.items()}
    sols = [np.zeros(flat.size, dtype=complex) for _ in cuts[1:]]

    def modes(ol) -> np.ndarray:
        return (np.tile(np.arange(ol.nz), ol.ncomp * ol.nf) if ol.zdep
                else np.full(ol.size, -1))
    for g in plan.groups:
        vls = plan.var_layouts(g)
        places = []                                   # position in ``flat`` of each column
        for v, ol in zip(variables, vls, strict=True):
            fidx = plan.layout.fourier_indices(ol.fdep, g)
            for c in np.ndindex(*(cs.dim for cs in v.tensorsig)):
                for fi in fidx:
                    idx: list = list(c) + [0] * len(coords)
                    for ax, j in zip(fax, fi, strict=True):
                        idx[len(c) + ax] = j
                    if ol.zdep:
                        idx[len(c) + zax] = slice(None)
                    places.append(np.atleast_1d(number[v.name][tuple(idx)]))
        gm = plan.matrices(g)
        if gm.L.shape[0] == 0:
            continue
        everywhere = np.concatenate(places)
        if not np.any(flat[everywhere]):              # a wavenumber the solution does not hold
            continue
        place = everywhere[gm.col_index]
        cols = np.concatenate([modes(ol) for ol in vls])[gm.col_index]
        rows = np.concatenate([modes(ol) for ol in plan.eq_layouts(g)])[gm.row_index]
        tau = np.concatenate([np.full(ol.size, v in plan.taus)
                              for v, ol in zip(variables, vls, strict=True)])
        b, blocks = _data_of_solution(plan, g, flat[everywhere], tau)
        for nc, sol in zip(cuts[1:], sols, strict=True):
            try:
                y = _truncated(gm.L, _data_on_fewer_points(b, blocks, n, nc)[gm.row_index], rows, cols,
                               tau[gm.col_index], n, nc)
            except RuntimeError:                      # SuperLU: the cut system is singular
                return None
            if not np.all(np.isfinite(y)):
                return None
            sol[place] = y
    out = {}
    for v in variables:
        if v in plan.taus:
            continue
        a = full[v.name]
        part = slice(starts[v.name], starts[v.name] + a.size)
        u, u1, u2, u3 = (plan.to_grid(v.name, z.reshape(a.shape) if np.iscomplexobj(a)
                                      else z.reshape(a.shape).real)
                         for z in (flat[part], *(sol[part] for sol in sols)))
        axes = tuple(range(v.rank, u.ndim))
        size = float(np.abs(u - u.mean(axis=axes, keepdims=True)).max())

        def gap(p, q) -> float:
            return float(np.abs(p - q).max())
        near = _power_remainder(n, cuts[1], cuts[2], gap(u, u1), gap(u1, u2))
        far = _power_remainder(n, cuts[2], cuts[3], gap(u, u2), gap(u2, u3))
        out[v.name] = (near / size, far / size) if size > 0 else (0.0, 0.0)
    return out


#: a right-hand side is examined for rounding only when its terms exceed its value by at least
#: 1e-9 / eps: below that, its rounding response is more than ~1e3 times smaller than
#: the solution even through a spectral derivative (N^2 ~ 1e6 at N = 1024), so it excuses nothing
#: and the extra solve is not made
_RHS_CANCEL_GATE = 1e-9
#: a solution (or a right-hand side) is noise when it is at most this factor above its measured
#: response to a rounding-size perturbation of the data (``plan.rounding_response``).
#: excused any tail below 1e3 eps x eta (eta = terms / value): 1e3 times the rounding, so
#: with eta ~ 1e12 a real under-resolved source 50 times above it was listed as rounding (review
#: r052i_adv 3). Measured (run in records): the noise of the case and of the Lane-Emden
#: correction is 0.3 to 3 times its response; a real solution behind the same cancellation is
#: 1e2 to 1e3 times above it.
_RHS_NOISE_FACTOR = 10.0


def _rounding_excuse(etas: Any, noise: Any, memo: dict, small: bool = False
                     ) -> tuple[list | None, dict | None, list | None]:
    """(etas, rounding response of each unknown, of each right-hand side) for the tail check:
    the response is measured, once, only when some right-hand side cancels (eps eta at or above the
    cancellation threshold) or for an unknown or a datum below ``SOLVE_TAIL_FLOOR`` of the
    largest (``small``)."""
    given = [e for e in (etas or []) if e is not None and np.isfinite(e)]
    gate = bool(given) and max(given) * float(np.finfo(float).eps) >= _RHS_CANCEL_GATE
    if not (small or gate):
        return etas, None, None
    if "noise" not in memo:
        memo["noise"] = (None, None)
        if noise is not None:
            try:
                memo["noise"] = tuple(noise())
            except Exception:  # noqa: BLE001 -- a refinement only: without it, judged as before
                memo["noise"] = (None, None)
    dvar, drhs = memo["noise"]
    return etas, dvar, drhs


#: Relative shift, in eps, of the points at which a small datum is evaluated again
#: (:func:`_evaluation_noise`).
_NUDGE_EPS = 4.0


def _evaluation_noise(plan: Any, rhs: list) -> list[float] | None:
    """Per equation, the change of its right-hand side when the callables given to the plan are
    evaluated at points moved by a few eps, alternately up and down: the rounding of their own
    evaluation. sin(x)**2 + cos(x)**2 - 1 changes by its own size, a small smooth or steep function
    by eps x its slope, a random one (it holds a generator) by its own size. None when the plan holds
    no callable or cannot be evaluated again."""
    callables = getattr(plan, "_ncc_callables", None)
    if not callables or not hasattr(plan, "_rhs_coeffs"):
        return None
    eps = float(np.finfo(float).eps)

    def nudged(fn: Any) -> Any:
        def at(*grids: Any) -> Any:
            moved = []
            for g in grids:
                g = np.asarray(g)
                sign = (-1.0) ** np.arange(g.size).reshape(g.shape)
                moved.append(g * (1.0 + _NUDGE_EPS * eps * sign))
            return fn(*moved)
        return at
    state = _random_states()
    try:
        data = dict(plan._ncc_data)
        for f, fn in callables.items():
            # a random datum is noise at any size: left out, so that its whole contribution counts
            # as the change, and the user's generator is not advanced
            data[f] = data[f] * 0.0 if _reads_generator(fn) else plan._as_grid(f, nudged(fn))
        again = plan._rhs_coeffs(data)
        return [float(np.abs(np.asarray(b) - np.asarray(a)).max(initial=0.0))
                for a, b in zip(rhs, again, strict=True)]
    except Exception:  # noqa: BLE001 -- a refinement only: without it the datum is judged
        return None
    finally:
        _restore_random_states(state)


def _below_coupled(plan: Any, sizes: Mapping[str, float]) -> set | None:
    """The unknowns below ``SOLVE_TAIL_FLOOR`` of an unknown their equations couple them to, each
    size in the unit the equations give it (``unit_factors``); an unknown the left-hand sides couple
    to no other is never in it. None when the plan has no group matrices to read (a mapped box)."""
    from .discretize.curvilinear_tails import unit_factors
    if not hasattr(plan, "groups") or not hasattr(plan, "matrices"):
        return None
    units = unit_factors(plan)
    tops: dict = {}
    for n, x in sizes.items():
        if n in units:
            tops[units.cls[n]] = max(tops.get(units.cls[n], 0.0), x * units[n])
    return {n for n, x in sizes.items()
            if n in units and not x * units[n] > SOLVE_TAIL_FLOOR * tops[units.cls[n]]}


def _rhs_tails(out: SolutionTails, plan, rhs: Any, excuse: Any) -> None:
    """The right-hand sides as the grid sees them (``SOLVE_DATA_TAIL_TOL``). Integrating data smooths
    it, so a step in the data can leave a tail below ``SOLVE_TAIL_TOL`` on the solution and values 3 %
    off. The data of each equation are judged on their own size; an unresolved tail is excused, and
    named by explain(), only when the data are measured to be rounding: that of terms that cancel
    (``rounding``), or, below ``SOLVE_TAIL_FLOOR`` of the largest, that of their own evaluation
    (``small_data``, :func:`_evaluation_noise`)."""
    arrays = [(i, eq, np.asarray(r)) for i, (eq, r) in enumerate(zip(plan.problem.equations, rhs,
                                                                     strict=True)) if np.size(r)]
    if not arrays or not all(np.all(np.isfinite(a)) for _, _, a in arrays):
        return
    top = max(float(np.abs(a).max()) for _, _, a in arrays)
    for i, eq, a in arrays:
        whole = float(np.abs(a).max())
        if not whole > 0:
            continue
        label = f"data of equation {i}"
        small = not whole > SOLVE_TAIL_FLOOR * top
        v = SimpleNamespace(name=label, rank=int(eq.rhs.rank), domain=eq.domain)
        for cname, size, tail, _note in _axis_tails(plan, v, a, [], [], label, out.offset,
                                                      out.constant):
            if tail > SOLVE_DATA_TAIL_TOL:
                etas, _, drhs = excuse(small)
                eta = etas[i] if etas and i < len(etas) else None
                dr = drhs[i] if drhs and i < len(drhs) else None
                if (eta is not None or small) and dr and np.isfinite(dr) and whole <= _RHS_NOISE_FACTOR * dr:
                    terms = "" if eta is None else f"its terms {eta:.1e} x its value, "
                    out.rounding.append(f"{label} along {cname}: tail {tail:.1e}, {terms}"
                                        f"its size {whole:.1e} within {_RHS_NOISE_FACTOR:g} x its "
                                        f"rounding response {dr:.1e}")
                    out.noise_rows.add(i)
                    continue
                if small and i in _noise_equations(out, plan, rhs):
                    if label not in out.small_data:
                        out.small_data.append(label)
                    continue
            if out.data_worst is None or tail > out.data_worst:
                out.data_worst = tail
            if tail > SOLVE_DATA_TAIL_TOL:
                out.bad.append(f"{label} along {cname}: tail {tail:.1e} (N = {size}), level "
                               f"SOLVE_DATA_TAIL_TOL = {SOLVE_DATA_TAIL_TOL:g}")


def _noise_equations(out: SolutionTails, plan: Any, rhs: Any) -> set:
    """Equations whose right-hand side is no larger than ``_RHS_NOISE_FACTOR`` times the rounding of
    its evaluation (measured once per solution)."""
    if not out.evaluated:
        out.evaluated = True
        moved = _evaluation_noise(plan, rhs) if rhs is not None else None
        for i, d in enumerate(moved or ()):
            if d > 0 and float(np.abs(np.asarray(rhs[i])).max(initial=0.0)) <= _RHS_NOISE_FACTOR * d:
                out.noise_rows.add(i)
    return out.noise_rows


def _driven_by_noise(out: SolutionTails, plan: Any, rhs: Any, name: str) -> bool:
    """Every nonzero right-hand side of the equations that hold unknown ``name`` is rounding."""
    if rhs is None:
        return False
    rows = _noise_equations(out, plan, rhs)
    held = [i for i, eq in enumerate(plan.problem.equations)
            if any(getattr(f, "name", None) == name for f in eq.lhs.free_fields())
            and np.size(rhs[i]) and np.any(np.asarray(rhs[i]))]
    return bool(held) and all(i in rows for i in held)


def _interval_map(basis: Any) -> tuple[Any, Any, bool]:
    """(t -> x, x -> t, mapped) of a polynomial basis, t in [-1, 1] the variable of its
    polynomials: affine on an interval, the declared map on a mapped (semi-)infinite one."""
    m = getattr(basis, "map", None)
    if m is not None:
        return m.y, None, True
    lo, hi = (float(x) for x in basis.bounds)
    return (lambda t: 0.5 * (lo + hi) + 0.5 * (hi - lo) * t,
            lambda x: (2.0 * x - lo - hi) / (hi - lo), False)


def _gauss_points(count: int) -> np.ndarray:
    """Chebyshev-Gauss points of [-1, 1], ascending."""
    return -np.cos(np.pi * (np.arange(count) + 0.5) / count)


def _chebyshev_series(values: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Chebyshev coefficients (axis 0) of the polynomial that takes the columns of ``values`` at the
    ``n`` distinct nodes ``t`` of [-1, 1] (degree n - 1, exact for any nodes)."""
    import scipy.fft as sfft
    n = values.shape[0]
    g = _gauss_points(n)
    if np.abs(t - g).max() > SOLVE_DATA_PROBE_ROUNDING:      # Legendre, Jacobi: other nodes
        values = _interpolate_polynomial(values, t, g)
    c = sfft.dct(values, type=2, axis=0) / n
    c[0] /= 2
    c[1::2] *= -1
    return c


def _chebyshev_on_gauss(c: np.ndarray, count: int) -> np.ndarray:
    """The Chebyshev series ``c`` (axis 0) at the ``count`` >= len(c) points ``_gauss_points``."""
    import scipy.fft as sfft
    pad = np.zeros((count,) + c.shape[1:], dtype=c.dtype)
    pad[:c.shape[0]] = c
    pad[1::2] *= -1
    pad[1:] /= 2
    return sfft.dct(pad, type=3, axis=0)


class _PieceLine:
    """:class:`_LineBasis` of a compound Chebyshev axis: one Chebyshev line per piece, positions in the
    physical coordinate, so that the misfit is relative to the variation over all pieces."""

    periodic, unit = False, ""

    def __init__(self, basis: Any, nodes: np.ndarray) -> None:
        self.x = lambda s: s
        self.pieces = [(o, n, lo, hi, _LineBasis(SimpleNamespace(bounds=(lo, hi)), nodes[o:o + n]))
                       for o, n, (lo, hi) in zip(basis.offsets, basis.sizes, basis.pieces, strict=True)]

    def _each(self, count: int) -> int:
        """Points per piece for ``count`` in all, at least twice the largest piece."""
        return max(-(-count // len(self.pieces)), 2 * max(n for _o, n, *_ in self.pieces))

    def series(self, v: np.ndarray) -> list:
        return [lb.series(v[o:o + n]) for o, n, _lo, _hi, lb in self.pieces]

    def positions(self, count: int) -> np.ndarray:
        return np.concatenate([lb.x(lb.positions(self._each(count))) for *_, lb in self.pieces])

    def dense(self, c: list, count: int, real: bool) -> np.ndarray:
        return np.concatenate([lb.dense(ck, self._each(count), real)
                               for ck, (*_, lb) in zip(c, self.pieces, strict=True)])

    def at(self, c: list, s: np.ndarray, real: bool) -> np.ndarray:
        parts, last = [], len(self.pieces) - 1
        for k, (ck, (_o, _n, lo, hi, lb)) in enumerate(zip(c, self.pieces, strict=True)):
            on = ((s >= lo) | (k == 0)) & ((s < hi) | (k == last))       # s ascending: parts in order
            parts.append(lb.at(ck, (2.0 * s[on] - lo - hi) / (hi - lo), real))
        return np.concatenate(parts)

    def width(self, count: int) -> float:
        return max(lb.width(self._each(count)) for *_, lb in self.pieces)


class _FunctionLine:
    """:class:`_LineBasis` of a Hermite or Laguerre axis: positions in the physical coordinate, evenly
    between the nodes (from the wall of a half line on); beyond the last node nothing is sampled."""

    periodic, unit = False, " (and nothing is sampled beyond the last node)"
    ENTRIES = 1 << 21        # of the matrix of the functions at the positions: memory

    def __init__(self, basis: Any, nodes: np.ndarray) -> None:
        from .discretize.families import hermite_functions, laguerre_functions
        from .ir.bases import Laguerre
        half = isinstance(basis, Laguerre)
        origin = basis.start if half else basis.center
        fn, self.n = (laguerre_functions if half else hermite_functions), nodes.size
        self.functions = lambda x: fn(self.n, (np.asarray(x) - origin) / basis.scale).T
        self.x = lambda s: s
        self.V = self.functions(nodes)
        self.ends = np.concatenate([[origin], nodes]) if half else nodes
        self.far = np.array([np.argmax(nodes)] if half else [np.argmin(nodes), np.argmax(nodes)])

    def decays(self, v: np.ndarray) -> bool:
        """Whether every column of the grid values v is small at the far end(s) of the grid."""
        return bool(np.all(np.abs(v[self.far]) <= SOLVE_DATA_PROBE_TOL * np.abs(v).max(axis=0)))

    def series(self, v: np.ndarray) -> np.ndarray:
        # Gauss quadrature on the N nodes: V^T diag(1 / sum_n V^2) is the inverse of V
        return self.V.T @ (v / np.sum(self.V ** 2, axis=1)[:, None])

    def positions(self, count: int) -> np.ndarray:
        count = max(2 * self.n + 7, min(count, self.ENTRIES // self.n))
        return np.interp(np.linspace(0, self.ends.size - 1, count), np.arange(self.ends.size), self.ends)

    def dense(self, c: np.ndarray, count: int, real: bool) -> np.ndarray:
        return self.functions(self.positions(count)) @ c

    def at(self, c: np.ndarray, s: np.ndarray, real: bool) -> np.ndarray:
        return self.functions(s) @ c

    def width(self, count: int) -> float:
        return float(np.diff(self.positions(count)).max())


def probed_basis(basis: Any) -> bool:
    """Whether :func:`_probe_direction` can compare a callable with what this basis holds of it."""
    from .ir.bases import CompoundChebyshev, FourierBasis, Hermite, Jacobi, Laguerre
    return isinstance(basis, (Jacobi, FourierBasis, CompoundChebyshev, Hermite, Laguerre))


def _line_basis(basis: Any, nodes: np.ndarray, size: int | None) -> Any:
    """The line of :func:`_probe_direction` for the family of ``basis``."""
    from .ir.bases import CompoundChebyshev, Hermite, Laguerre
    if isinstance(basis, CompoundChebyshev):
        return _PieceLine(basis, nodes)
    if isinstance(basis, (Hermite, Laguerre)):
        return _FunctionLine(basis, nodes)
    return _LineBasis(basis, nodes, size)


class _LineBasis:
    """What a basis holds of a function sampled at the ``nodes`` of one direction, off those nodes:
    ``dense(v, count)`` the points off the grid and the interpolant there, ``at(v, s)`` the
    interpolant at given positions, ``width(count)`` the largest distance between dense points.
    Positions ``s``: the physical coordinate on a Fourier basis, t in [-1, 1] on a polynomial one
    (``x(s)``: the physical points). ``size``: the modes kept when the nodes are a finer grid."""

    def __init__(self, basis: Any, nodes: np.ndarray, size: int | None = None) -> None:
        self.periodic = bool(getattr(basis, "periodic", False))
        self.n, self.size, self.unit = nodes.size, size, ""
        if self.periodic:
            self.lo, self.length = float(nodes[0]), float(basis.bounds[1] - basis.bounds[0])
            self.x = lambda s: s
        else:
            self.x, back, mapped = _interval_map(basis)
            self.t = _gauss_points(self.n) if mapped else np.asarray(back(nodes), dtype=float)
            self.half = 1.0 if mapped else 0.5 * float(basis.bounds[1] - basis.bounds[0])
            self.unit = " of the map's coordinate in [-1, 1]" if mapped else ""

    def series(self, v: np.ndarray) -> np.ndarray:
        """Coefficients of the columns of the grid values ``v``."""
        if not self.periodic:
            return _chebyshev_series(v, self.t)
        c = np.fft.fft(v, axis=0) / self.n
        k = np.abs(np.fft.fftfreq(self.n, 1.0 / self.n))
        # the Nyquist mode is not held by the basis, nor are the modes above size / 2
        # when the samples are on a finer grid
        c[k >= (self.n if self.size is None else min(self.size, self.n)) / 2] = 0.0
        return c

    def positions(self, count: int) -> np.ndarray:
        if self.periodic:          # shifted off the grid by an irrational fraction of a cell
            return self.lo + self.length * (np.arange(count) + 0.6180339887498949) / count
        return _gauss_points(count)

    def dense(self, c: np.ndarray, count: int, real: bool) -> np.ndarray:
        """The series ``c`` at ``positions(count)``, count >= n, by one transform."""
        if not self.periodic:
            return _chebyshev_on_gauss(c, count)
        k = np.fft.fftfreq(self.n, 1.0 / self.n).astype(int)
        pad = np.zeros((count,) + c.shape[1:], dtype=complex)
        shift = np.exp(2j * np.pi * k * 0.6180339887498949 / count)
        pad[k % count] = c * shift.reshape((-1,) + (1,) * (c.ndim - 1))
        q = np.fft.ifft(pad, axis=0) * count
        return q.real if real else q

    def at(self, c: np.ndarray, s: np.ndarray, real: bool) -> np.ndarray:
        """The series ``c`` at the few positions ``s``."""
        if not self.periodic:
            return np.cos(np.outer(np.arccos(np.clip(s, -1.0, 1.0)), np.arange(c.shape[0]))) @ c
        k = np.fft.fftfreq(self.n, 1.0 / self.n)
        q = np.exp(2j * np.pi * np.outer(s - self.lo, k) / self.length) @ c
        return q.real if real else q

    def width(self, count: int) -> float:
        """Largest distance between two neighbours of ``positions(count)``."""
        return self.length / count if self.periodic else self.half * np.pi / count


@dataclass
class _LineProbe:
    """Result of :func:`_probe_direction`."""
    misfit: float = 0.0
    width: str = ""          # the width below which a feature can be missed ("" when not sampled)
    reason: str = ""         # why the direction was not judged
    whole: bool = False      # the reason holds for the callable, whatever the direction
    noise: float = 0.0       # largest value of flagged data that are the rounding of their evaluation; else inf


def _probe_direction(ev: Any, basis: Any, nodes: np.ndarray, memo: dict,
                     size: int | None = None, decaying: bool = False, lines: bool = False) -> _LineProbe:
    """Misfit off the grid (:func:`_misfit`) of a callable along one direction, the largest over two
    lines through the grid. ``ev(x, line)``: the callable at the points x of the direction, the other
    coordinates at the grid point at fraction ``line`` (one row per point, one column per
    component). ``memo`` keeps, over the directions of one callable, whether two evaluations at the
    same points agree. ``decaying``: on a Hermite or Laguerre axis, a callable still above
    ``SOLVE_DATA_PROBE_TOL`` of its largest value at the end of the grid is not judged: the decaying
    functions of the basis do not expand it at any N (the potential x**2 of an oscillator, whose
    eigenvalues are right). ``lines``: there are other directions, so that two lines are not all of the data."""
    import time
    lb = _line_basis(basis, nodes, size)
    out = _LineProbe()
    for line in (0.37, 0.71):
        try:
            started = time.perf_counter()
            v = ev(nodes, line)
            took = time.perf_counter() - started
            if took > SOLVE_DATA_PROBE_BUDGET:
                return _LineProbe(reason=f"takes {took:.1f} s for one evaluation on a line", whole=True)
            if "repeatable" not in memo:
                memo["repeatable"] = bool(np.array_equal(v, ev(nodes, line), equal_nan=True))
            if not memo["repeatable"]:
                return _LineProbe(reason="gives different values at the same points", whole=True)
            if decaying and isinstance(lb, _FunctionLine) and not lb.decays(v):
                return _LineProbe(reason="does not decay at the end of the grid")
            # as many points as the budget of one evaluation allows, at least twice the grid
            least = 2 * nodes.size + 7
            count = max(least, SOLVE_DATA_PROBE_POINTS)
            if took * count > SOLVE_DATA_PROBE_BUDGET * nodes.size:
                count = max(least, int(SOLVE_DATA_PROBE_BUDGET * nodes.size / took))
            s = lb.positions(count)
            p = ev(lb.x(s), line)
            if v.shape[1] != p.shape[1] or not (np.all(np.isfinite(v)) and np.all(np.isfinite(p))):
                return _LineProbe(reason="gives non-finite values, or another number of components, "
                                         "off the grid")
            real = bool(np.isrealobj(v))
            c = lb.series(v)
            q = lb.dense(c, count, real)
            worst = _misfit(v, p, q)
            dense, first = lb.x(s), p
            largest = max(np.abs(v).max(initial=0.0), np.abs(p).max(initial=0.0))
            for _ in range(SOLVE_DATA_PROBE_ZOOM):
                gap = np.abs(q - p)
                top = gap.max(axis=0)
                if worst > SOLVE_DATA_PROBE_TOL or not top.max() > 0:
                    break
                j = int(np.argmax((gap / np.where(top > 0, np.abs(p).max(axis=0) + top, 1.0)).max(axis=1)))
                s = np.linspace(s[max(j - 1, 0)], s[min(j + 1, s.size - 1)], SOLVE_DATA_PROBE_ZOOM_POINTS)
                p, q = ev(lb.x(s), line), lb.at(c, s, real)
                if p.shape != q.shape or not np.all(np.isfinite(p)):
                    break
                worst = max(worst, _misfit(v, p, q))
                largest = max(largest, np.abs(p).max(initial=0.0))
            if worst > SOLVE_DATA_PROBE_TOL:
                out.noise = max(out.noise, float(largest) if _is_rounding(ev, dense, first, line) else np.inf)
        except Exception as err:  # noqa: BLE001 -- user code off its grid: stated as not judged
            return _LineProbe(reason=f"could not be evaluated off the grid ({type(err).__name__})")
        out.misfit = max(out.misfit, worst)
        w = lb.width(count)
        out.width = (f"a feature narrower than {w:.1e}{lb.unit}"
                     + (", or off the two lines sampled," if lines else "") + " can be missed")
    return out


def _is_rounding(ev: Any, x: np.ndarray, p: np.ndarray, line: float) -> bool:
    """Whether the values ``p = ev(x, line)`` are the rounding of their own evaluation: moved by a few eps,
    alternately up and down (as :func:`_evaluation_noise`), the points give values that differ by their own
    size, in every component and on the sum over the line. A step changes at a few points only."""
    sign = (-1.0) ** np.arange(x.size)
    at = x * (1.0 + _NUDGE_EPS * float(np.finfo(float).eps) * sign)
    moved = ev(np.clip(at, x.min(), x.max()), line)
    if moved.shape != p.shape or not np.all(np.isfinite(moved)):
        return False
    size, change = np.abs(p).sum(axis=0), np.abs(moved - p).sum(axis=0)
    return bool(np.any(size > 0) and np.all(size <= _RHS_NOISE_FACTOR * change))


def _interpolate_polynomial(values: np.ndarray, nodes: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Barycentric interpolant of the columns of ``values`` at x (distinct nodes)."""
    d = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(d, 1.0)
    logw = -np.sum(np.log(np.abs(d)), axis=1)
    w = np.exp(logw - logw.max()) * np.where(np.sum(d < 0, axis=1) % 2 == 0, 1.0, -1.0)
    gap = x[:, None] - nodes[None, :]
    row, col = np.nonzero(gap == 0)           # x on a node: the value there
    gap[row, col] = 1.0
    r = w[None, :] / gap
    out = (r @ values) / np.sum(r, axis=1, keepdims=True)
    out[row] = values[col]
    return out


def _on_line(fn: Any, native: list, i: int, x: np.ndarray, frac: float) -> np.ndarray:
    """Values of the callable ``fn`` at x along direction i, the other coordinates at the grid
    point at fraction ``frac``: one row per point, one column per component."""
    grids = []
    for j, (_, g) in enumerate(native):
        g = np.asarray(g).ravel()
        v = x if j == i else g[int(frac * g.size)][None]
        sh = [1] * len(native)
        sh[j] = v.size
        grids.append(v.reshape(sh))
    raw = fn(*grids)
    if isinstance(raw, (tuple, list)):
        comps = [np.broadcast_to(np.asarray(r), np.broadcast_shapes(np.shape(r), grids[i].shape))
                 for r in raw]
        return np.stack([q.ravel() for q in comps], axis=1)
    arr = np.broadcast_to(np.asarray(raw), np.broadcast_shapes(np.shape(raw), grids[i].shape))
    return np.moveaxis(arr, arr.ndim - len(native) + i, 0).reshape(x.size, -1)


def _reads_generator(fn: Any) -> bool:
    """True when ``fn`` holds or names a random generator (its closure, its globals, its ``self``):
    evaluating it again would advance a stream the user's next draws come from."""
    from random import Random
    kinds = (np.random.Generator, np.random.RandomState, np.random.BitGenerator, Random)
    fn = getattr(fn, "__wrapped__", fn)
    seen = [getattr(fn, "__self__", None)]
    held = [c.cell_contents for c in (getattr(fn, "__closure__", None) or ()) if _cell_full(c)]
    if getattr(fn, "__qualname__", "").startswith("_on_all_grids."):      # lambda z: ... of a box in (x, z)
        return any(_reads_generator(h) for h in held if callable(h))
    seen += held
    code, names = getattr(fn, "__code__", None), getattr(fn, "__globals__", {})
    seen += [names[n] for n in (code.co_names if code else ()) if n in names]
    return any(isinstance(v, kinds) for v in seen)


def _cell_full(cell: Any) -> bool:
    try:
        cell.cell_contents  # noqa: B018 -- an empty closure cell raises on reading
    except ValueError:
        return False
    return True


def nodes_and_between(g: np.ndarray, bounds: tuple | None, i: int) -> np.ndarray:
    """The nodes of the grid ``g`` of direction ``i`` and one point after each, in order. The point is at a
    fraction of the spacing that differs from one direction to the next: sin 2x sin 2z is zero for
    every x at the nodes of z, and sin 2x sin 2(z - y) when z and y move together. The nodes stay: a
    narrow bump can sit on one. ``bounds`` of a periodic direction, None on walls."""
    frac = ((i + 1) * SOLVE_GOLDEN_STEP) % 1.0
    v = np.ravel(g)
    if bounds is not None:
        more = v + frac * float(bounds[1] - bounds[0]) / v.size
    else:
        more = v[:-1] + frac * np.diff(v)
    out = np.sort(np.concatenate([v, more]))
    sh = [1] * g.ndim
    sh[i] = out.size
    return out.reshape(sh)


def varies_between_nodes(fn: Any, grids: list, axis: int, bounds: tuple, scale: float) -> str | None:
    """Whether ``fn``, constant along the periodic direction ``axis`` on its grid, varies between the
    nodes: "" when it does not, None when it does, else why it was not judged. 5 (1 + cos 4x) on
    4 points is the constant 10: only the callable itself can tell. It is evaluated at
    ``SOLVE_CONSTANT_PROBE_SLABS`` points of the direction with the whole grid of the others, and at
    ``SOLVE_DATA_PROBE_POINTS`` points on three lines (through the largest grid value, and two fixed
    ones), all at irrational steps (``SOLVE_GOLDEN_STEP``). A change above
    ``SOLVE_DATA_PROBE_ROUNDING`` of the largest value (``scale`` or found here) is a variation;
    a smaller one is rounding. ``grids``: one broadcastable array per coordinate, its nodes
    and points between them (``nodes_and_between``)."""
    import time
    if _reads_generator(fn):
        return "holds a random generator"
    from .reference.evaluate import stacked
    lo, length = float(bounds[0]), float(bounds[1] - bounds[0])
    nd = len(grids)

    def points(count):
        return lo + length * np.mod((np.arange(count) + 1) * SOLVE_GOLDEN_STEP, 1.0)

    def along(x, others):
        sh = [1] * nd
        sh[axis] = x.size
        g = list(others)
        g[axis] = x.reshape(sh)
        return stacked(fn(*g))
    state = _random_states()
    try:
        started = time.perf_counter()
        first = along(np.array([lo]), grids)
        size = max(float(np.abs(first).max(initial=0.0)), scale)

        def differs(p, ref):
            nonlocal size
            if not np.all(np.isfinite(p)):
                raise ValueError("non-finite values")
            size = max(size, float(np.abs(p).max(initial=0.0)))
            return float(np.abs(p - ref).max(initial=0.0)) > SOLVE_DATA_PROBE_ROUNDING * size
        for x in points(SOLVE_CONSTANT_PROBE_SLABS):
            if differs(along(np.array([x]), grids), first):
                return None
        if time.perf_counter() - started > SOLVE_DATA_PROBE_BUDGET:
            return ""
        # a feature narrower than the slabs' spacing, on three lines
        full = np.abs(np.broadcast_to(first, np.broadcast_shapes(
            first.shape, [1 if i == axis else np.size(g) for i, g in enumerate(grids)])))
        top = np.unravel_index(int(np.argmax(full)), full.shape)[-nd:]
        for at in (top, *([int(f * np.size(g)) for g in grids] for f in (0.37, 0.71))):
            line = [np.ravel(g)[j].reshape([1] * nd) for g, j in zip(grids, at, strict=True)]
            if differs(along(points(SOLVE_DATA_PROBE_POINTS), line), along(np.array([lo]), line)):
                return None
    except Exception as err:  # noqa: BLE001 -- user code off its grid: stated as not judged
        return f"could not be evaluated between the nodes ({type(err).__name__})"
    finally:
        _restore_random_states(state)
    return ""


def base_state_probe(plan: Any, instants: Mapping[Any, list]) -> str:
    """The data probe for an operator about a base flow: every callable coefficient of ``plan``, and
    each time-periodic base field at a few instants (``instants[field]``: callables of the
    coordinates). Same thresholds and same UnderResolvedWarning as for ``eigenvalues``; returns
    the line of the result's notes ("" without a callable)."""
    steady = {f: d for f, d in (getattr(plan, "_ncc_callables", None) or {}).items() if f not in instants}
    sets = [steady] if steady else []
    sets += [{f: h[j] for f, h in instants.items() if j < len(h)}
             for j in range(max((len(h) for h in instants.values()), default=0))]
    found: dict = {}
    unprobed: list[str] = []
    for callables in sets:
        for name, c, size, misfit in data_alias_probe(plan, unprobed, callables):
            found[name, c, size] = max(misfit, found.get((name, c, size), 0.0))
    if not sets:
        return ""
    aliased = _aliased_text([(*key, misfit) for key, misfit in found.items()])
    warn_aliased(aliased)
    return data_probe_line(aliased, list(dict.fromkeys(unprobed)))


#: Phases of the period (fractions) at which a base flow given by its harmonics is probed.
BASE_PROBE_PHASES = tuple((j * SOLVE_GOLDEN_STEP) % 1.0 for j in (1, 2, 3))


def base_at_phases(base: Mapping[Any, Mapping[int, Any]]) -> dict:
    """{field: [the base flow at each of ``BASE_PROBE_PHASES``]} from its harmonics {m: U_m}."""
    def at(harmonics, phase):
        return lambda *g: sum(np.exp(2j * np.pi * m * phase) * np.asarray(h(*g))
                              for m, h in harmonics.items())
    return {f: [at(h, phase) for phase in BASE_PROBE_PHASES] for f, h in base.items() if h}


def data_probe_line(aliased: list[str], unprobed: list[str]) -> str:
    """The line of explain() on the given callables sampled off the grid."""
    return ("given callables sampled off the grid (" + str(SOLVE_DATA_PROBE_POINTS)
            + " points per line): " + ("; ".join(aliased) if aliased else "represented")
            + ("; not probed: " + "; ".join(unprobed) if unprobed else ""))


def data_alias_probe(plan: Any, unprobed: list[str] | None = None,
                     callables: Mapping | None = None, noise: dict | None = None) -> list[tuple[str, str, int, float]]:
    """(given field, coordinate, N, misfit) of each callable given field and each direction whose
    grid does not represent it: the callable at points off the grid against the interpolant of its
    values on the grid, along lines through the grid, relative to its variation (:func:`_misfit`;
    relative to its largest value, a constant mean hid the misfit). A sampled
    tail cannot see this: T64 is constant on the N = 32 Chebyshev grid. On Fourier, Jacobi, compound,
    Hermite and Laguerre directions, along two lines per direction; a callable that fails or gives non-finite values off
    the grid is not judged, and named in ``unprobed``.

    The probe calls the user's function again, up to 11 times per direction. A feature narrower
    than the distance between the points of the probe, or off the two lines, can be missed:
    ``unprobed`` says so for every direction judged represented. The values of the solve
    were computed before it and do not change. The global NumPy and Python random states are
    restored afterwards. A callable that holds a random generator, gives two different answers at
    the same points, or takes longer than ``SOLVE_DATA_PROBE_BUDGET`` for one evaluation is left
    alone and named in ``unprobed``. A callable that counts its calls in its own state does see
    the extra calls. ``callables`` ({field: callable}) are judged instead of the plan's own.

    ``noise`` receives {(given field, coordinate): largest value} of the data returned here whose values are
    the rounding of their own evaluation (:func:`_is_rounding`): wall values that are zero in exact
    arithmetic, evaluated on a curved surface. The caller drops them when they are also negligible
    beside the solution (:func:`_drop_rounding`)."""
    state = _random_states()
    try:
        return _probe_callables(plan, [] if unprobed is None else unprobed, callables,
                                {} if noise is None else noise)
    finally:
        _restore_random_states(state)


def _random_states() -> tuple:
    """The global NumPy and Python random states, to restore after calling a user function again."""
    import random
    return np.random.get_state(), random.getstate()


def _restore_random_states(state: tuple) -> None:
    import random
    np.random.set_state(state[0])
    random.setstate(state[1])


def _probe_callables(plan: Any, unprobed: list[str], callables: Any, noise: dict
                     ) -> list[tuple[str, str, int, float]]:
    """The body of :func:`data_alias_probe`, inside its restored random states."""
    from .reference import transforms as T
    from .discretize.plan import Plan
    bad = []
    if callables is None:
        callables = getattr(plan, "_ncc_callables", None) or {}
    if callables and not isinstance(plan, Plan):
        space = getattr(plan, "space", None)
        if not hasattr(plan, "terrain"):
            return _probe_curved(plan, space, callables, unprobed)
        callables = {f: _on_the_map(plan, f, fn) for f, fn in callables.items()}
    coords = plan.domain.coordsys.coords
    # every callable is judged on its own values, whatever its grid values are beside the other
    # data: sin(64 x) is zero on the 64-point grid, and with every grid value zero the former skip
    # "grid values below SOLVE_TAIL_FLOOR of the largest" never sampled it
    for f, fn in callables.items():
        if f.domain is None:
            continue
        if _reads_generator(fn):
            unprobed.append(f"given {f.name} holds a random generator")
            continue
        native = []
        for c in coords:
            b = f.domain.basis(c)
            native.append((b, T.grid(b, dealias=False) if b is not None else np.zeros(1)))
        memo: dict = {}
        for i, c in enumerate(coords):
            b = native[i][0]
            if b is None or b.size < 2:
                continue
            if not probed_basis(b) or not 4 <= b.size <= SOLVE_DATA_PROBE_MAX:
                unprobed.append(f"given {f.name} along {c.name} ({type(b).__name__}, N = {b.size})")
                continue
            nodes = np.asarray(native[i][1]).ravel()

            def ev(x, line, i=i, fn=fn, native=native):
                return _on_line(fn, native, i, x, line)
            r = _probe_direction(ev, b, nodes, memo, decaying=True,
                                 lines=sum(q is not None for q, _ in native) > 1)
            if r.whole:
                unprobed.append(f"given {f.name} {r.reason}")
                break
            if r.reason:
                unprobed.append(f"given {f.name} along {c.name}: {r.reason}")
            elif r.misfit > SOLVE_DATA_PROBE_TOL:
                bad.append((f.name, c.name, int(b.size), r.misfit))
                if np.isfinite(r.noise):
                    noise[f.name, c.name] = r.noise
            else:
                unprobed.append(f"given {f.name} along {c.name}: {r.width}")
    return bad


def _on_the_map(plan: Any, f: Any, fn: Any) -> Any:
    """The callable ``fn`` of the physical coordinates of a mapped box as a function of the computational
    ones (xi in [-1, 1] in the place of the vertical): what the Fourier and Chebyshev series of the
    plan hold, probed as on a flat box. Data without the vertical are left as they are."""
    if f.domain is None or not f.domain.has(plan.zc):
        return fn
    i = plan.coords.index(plan.zc)

    def at(*grids: Any) -> Any:
        flat = [g for j, g in enumerate(grids) if j != i]
        low, high = plan.terrain.bottom(*flat), plan.terrain.top(*flat)
        z = low + (high - low) * (1.0 + np.asarray(grids[i])) / 2.0
        return fn(*np.broadcast_arrays(*(z if j == i else g for j, g in enumerate(grids))))
    at.__wrapped__ = fn                      # _reads_generator looks at the user's function
    return at


def _probe_curved(plan: Any, S: Any, callables: dict, unprobed: list[str]) -> list[tuple[str, str, int, float]]:
    """The data probe on a polar, cylindrical or spherical plan (it found nothing to
    sample there and said nothing). Along each Fourier direction of the data (phi, and z on a
    cylinder) the callable is sampled on the data grid the plan projects from (``space.grids("data")``,
    the other coordinates fixed as in ``coeffs_from_data``) and off it; the function the basis
    holds (modes |k| < N/2 of those samples) is compared with the callable off the grid. The
    radial and polar (theta) directions are not sampled: named in ``unprobed``."""
    from .ir.bases import FourierBasis
    from .reference.evaluate import stacked
    coords = plan.domain.coordsys.coords
    nd = len(coords)
    grids = [np.asarray(g, dtype=float).ravel() for g in S.grids("data")]
    theta = getattr(S, "theta", None)

    def fill(c):                      # value of a coordinate absent from the data's domain
        if c == S.phi:
            return 0.0
        if theta is not None and c == theta:
            return np.pi / 2
        if c == S.r:
            return float(S.br.bounds[1])
        return float(S.bz.bounds[0])
    bad = []
    # every callable is judged on its own values: its coefficients can all be zero when the data
    # grid folds it onto a dropped mode (cos(12 phi) on 24 points, N_phi = 16)
    for f, fn in callables.items():
        if f.domain is None:
            continue
        if _reads_generator(fn):
            unprobed.append(f"given {f.name} holds a random generator")
            continue
        present = [f.domain.has(c) for c in coords]
        skipped = [c.name for c, h in zip(coords, present, strict=True)
                   if h and not isinstance(f.domain.basis(c), FourierBasis)]
        memo, whole = {}, False
        for i, c in enumerate(coords):
            b = f.domain.basis(c) if present[i] else None
            if not isinstance(b, FourierBasis) or b.size < 2:
                continue
            if not 4 <= b.size <= SOLVE_DATA_PROBE_MAX:
                unprobed.append(f"given {f.name} along {c.name} ({type(b).__name__}, N = {b.size})")
                continue

            def ev(xs, line, i=i, fn=fn, present=present):
                args = []
                for j, cj in enumerate(coords):
                    if j == i:
                        a = np.asarray(xs, dtype=float)
                    elif present[j]:
                        a = np.array([grids[j][int(line * grids[j].size)]])
                    else:
                        a = np.array([fill(cj)])
                    args.append(a.reshape([-1 if k == j else 1 for k in range(nd)]))
                raw = stacked(fn(*args))
                want = raw.shape[:max(raw.ndim - nd, 0)] + tuple(len(xs) if k == i else 1 for k in range(nd))
                arr = np.broadcast_to(raw, np.broadcast_shapes(raw.shape, want))
                return np.moveaxis(arr, arr.ndim - nd + i, 0).reshape(len(xs), -1)
            r = _probe_direction(ev, b, grids[i], memo, size=int(b.size), lines=sum(present) > 1)
            if r.whole:
                whole = True
                unprobed.append(f"given {f.name} {r.reason}")
                break
            if r.reason:
                unprobed.append(f"given {f.name} along {c.name}: {r.reason}")
            elif r.misfit > SOLVE_DATA_PROBE_TOL:
                bad.append((f.name, c.name, int(b.size), r.misfit))
            else:
                unprobed.append(f"given {f.name} along {c.name}: {r.width}")
        if skipped and not whole:
            unprobed.append(f"given {f.name} along {', '.join(skipped)} (curved geometry: only the "
                            "Fourier directions are probed)")
    return bad


def _misfit(v: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    """Misfit off the grid ``max |q - p|`` (q: the interpolant of the grid values v at the points
    off the grid, p: the callable there; one column per component) relative to the variation of
    the data on the line, each component on its own: the largest distance of the component's
    values (on and off the grid) from their mean, floored at ``SOLVE_DATA_PROBE_FLOOR`` times its
    largest value; the largest over the components. Adding a constant to the data changes
    neither (relative to max(|v|, |p|), f = 1e3 + sin(65 x) at N = 64 hid a misfit of
    2 behind its mean and the solution was 0.5 off, without a word), and a large component does
    not hide an aliased one beside it (review r051 R10: W = (1e3 sin x, sin 65 x) at N = 64 was
    judged on one denominator, 2e3, and the misfit 2 of its second component read 2e-3). A
    component below ``SOLVE_DATA_PROBE_ROUNDING`` of the largest is rounding and not judged. 0.0
    when the data is zero on the line, on and off the grid."""
    both = np.concatenate([v, p], axis=0)
    if not both.size:
        return 0.0
    tops = np.abs(both).max(axis=0)
    top = float(tops.max())
    if not top > 0:
        return 0.0
    spread = np.abs(both - both.mean(axis=0, keepdims=True)).max(axis=0)
    gap = np.abs(q - p).max(axis=0)
    worst = 0.0
    for t, sp, g in zip(tops, spread, gap, strict=True):
        if not t > SOLVE_DATA_PROBE_ROUNDING * top:
            continue
        worst = max(worst, float(g) / max(float(sp), SOLVE_DATA_PROBE_FLOOR * float(t)))
    return worst


def _aliased_text(found: list[tuple[str, str, int, float]]) -> list[str]:
    return [f"given {n} along {c}: misfit {m:.1e} off the grid (N = {size})" for n, c, size, m in found]


def warn_aliased(aliased: list[str]) -> None:
    """UnderResolvedWarning naming the given fields the grid does not represent."""
    if aliased:
        from .errors import UnderResolvedWarning, warn_user
        warn_user("input data is not resolved by this grid: " + "; ".join(aliased)
                  + f" (misfit between the callable off the grid and the interpolant of "
                  f"its grid values, relative to the data's variation about its mean, above SOLVE_DATA_PROBE_TOL = {SOLVE_DATA_PROBE_TOL:g}). The "
                  "computed fields see the aliased data; raise N. Nothing was changed.",
                  UnderResolvedWarning)


def _drop_rounding(found: list, noise: Mapping, largest: float) -> tuple[list, list[str]]:
    """The data ``found`` by the probe without those that are the rounding of their own evaluation
    (``noise``) and no larger than ``SOLVE_DATA_PROBE_ROUNDING`` of ``largest``, the largest value of the
    solution (or of the initial data); and one line for each dropped. Both are needed: the rounding of
    terms that cancel can be as large as the solution, and the solution then follows it."""
    def small(d: tuple) -> bool:
        return noise.get(d[:2], np.inf) <= SOLVE_DATA_PROBE_ROUNDING * largest
    return ([d for d in found if not small(d)],
            [f"given {d[0]} along {d[1]}: zero to rounding (at most {noise[d[:2]]:.1e}, the rounding of its "
             "evaluation), not judged" for d in found if small(d)])


def check_given_data(plan: Any, later: dict | None = None) -> list:
    """The data probe alone, for a time stepper or an eigenvalue problem built from callables. With
    ``later``, data that are the rounding of their own evaluation are not warned but returned, their sizes in
    ``later``: whether they are negligible is known once there is a state (:func:`_drop_rounding`)."""
    found = data_alias_probe(plan, noise=later)
    held = [d for d in found if d[:2] in (later or {})]
    warn_aliased(_aliased_text([d for d in found if d not in held]))
    return held


def solution_tails(plan, coeffs: Mapping[str, np.ndarray], rhs: Any = None,
                   cancel: Any = None, noise: Any = None) -> SolutionTails:
    """Relative spectral tail of each unknown of a solved boundary-value problem along each
    direction, and of the data ``rhs`` when given (coefficients per equation, ``SOLVE_TAIL_TOL``).
    Read-only, and cheap beside the solve.

    ``cancel`` (d01b-1): a callable giving, per equation, the ratio of the largest
    additive term of its right-hand side to the right-hand side itself (None for a zero one). A
    right-hand side whose terms cancel to 1/eta of their size carries rounding noise of relative
    size eps eta, and so does the solution it drives: the last correction of a Newton iteration
    written as an LBVP (lap(d) + ... = -(lap(F) + F^n), Lane-Emden) has a flat noise spectrum
    whose tail, read against its own maximum (1.8e-15), was warned as UNDER-RESOLVED although the
    solution F was converged to 1e-13. Called only when a tail would be flagged.

    ``noise`` (review r052i_adv 3): a callable giving the measured rounding response
    (``plan.rounding_response``: the change of each unknown and of each right-hand side when the
    data are perturbed at rounding). excused any tail below 1e3 eps eta: 1e3 times the
    rounding, which listed a real unresolved source behind eta ~ 1e12 as rounding (0.5.1 warned).
    Now a flagged tail is listed as rounding only when the unknown itself (the data of equation
    i itself) is no larger than ``_RHS_NOISE_FACTOR`` times its response: the whole solution is
    noise, not only its tail. A solution with content above its noise is judged as before,
    even where part of its tail is noise. Without ``noise`` nothing is excused."""
    out = SolutionTails()
    noise_sizes: dict = {}
    data = data_alias_probe(plan, out.unprobed, noise=noise_sizes)
    out.aliased = _aliased_text(data)
    taus = set(getattr(plan, "taus", ()) or ())
    variables = [v for v in getattr(plan, "variables", ()) if v not in taus]
    arrays = {}
    for v in variables:
        a = coeffs.get(v.name)
        if isinstance(a, Mapping):        # mapped domains: {component: array}
            parts = [np.asarray(x) for x in a.values()]
            if not parts or any(x.shape != parts[0].shape for x in parts):
                continue
            a = (plan.tail_array(v, a) if hasattr(plan, "tail_array") else
                 np.stack(parts) if v.rank else parts[0])
        if a is not None:
            arrays[v.name] = np.asarray(a)
    if not arrays:
        out.skipped = "no coefficients of an unknown in this solution"
        return out
    for name, a in arrays.items():
        if a.size and not np.all(np.isfinite(a)):
            out.nonfinite.append(name)
    tops = [float(np.abs(a).max()) for n, a in arrays.items()
            if a.size and n not in out.nonfinite]
    top = max(tops, default=0.0)
    if not top > 0:
        out.skipped = "the solution is identically zero" if not out.nonfinite else ""
        return out
    data, dropped = _drop_rounding(data, noise_sizes, top)
    out.aliased = _aliased_text(data)
    out.unprobed += dropped
    judged = []
    doubtful: dict[str, list[str]] = {}       # per unknown: kept only if the unknown is not rounding
    named = {v.name: v for v in variables}
    for v in variables:
        a = arrays.get(v.name)
        if a is None or not a.size or v.name in out.nonfinite:
            continue
        if not np.any(a):                 # exactly zero: nothing to judge
            continue
        judged.append((v.name, _axis_tails(plan, v, a, out.unread, out.short, v.name, out.offset,
                                              out.constant, doubtful.setdefault(v.name, []))))
    memo: dict = {}

    def get_etas():
        """Per-equation cancellation ratios, computed once and only when a tail is flagged."""
        if "etas" not in memo:
            memo["etas"] = None
            if cancel is not None:
                try:
                    memo["etas"] = list(cancel())
                except Exception:  # noqa: BLE001 -- a refinement only: without it, judged as before
                    memo["etas"] = None
        return memo["etas"]

    def excuse(small: bool = False):
        return _rounding_excuse(get_etas(), noise, memo, small)

    sizes = {name: float(np.abs(arrays[name]).max()) for name, _ in judged}
    flagged = {name for name, tails in judged
               if doubtful[name] or any(t > SOLVE_TAIL_TOL for _, _, t, _n in tails)}
    small = {n for n in flagged if not sizes[n] > SOLVE_TAIL_FLOOR * top}
    below = _below_coupled(plan, sizes) if small else set()
    if below is None:                     # no equations to read the units from: named, not judged
        below = set(small)
    small_noise = small - below
    etas, dvar, _ = excuse(bool(small_noise)) if flagged else (None, None, None)
    eta_max = max((e for e in (etas or []) if e is not None and np.isfinite(e)), default=None)
    for name, tails in judged:
        vmax = sizes[name]
        if name in small & below:
            out.small.append(name)
            continue
        dv = dvar.get(name) if dvar else None
        if name in small_noise and not (dv and vmax <= _RHS_NOISE_FACTOR * dv) \
                and _driven_by_noise(out, plan, rhs, name):
            out.rounding.append(f"{name}: of size {vmax:.1e}, driven only by data at the rounding of "
                                "their own evaluation, or random")
            continue
        noisy = bool((eta_max is not None or name in small_noise) and dv
                     and np.isfinite(dv) and vmax <= _RHS_NOISE_FACTOR * dv)
        if not noisy:
            out.doubtful += doubtful[name]
        for cname, size, tail, nt in tails:
            if tail > SOLVE_TAIL_TOL and noisy:
                terms = "" if eta_max is None else f"right-hand side terms {eta_max:.1e} x its value, "
                out.rounding.append(f"{name} along {cname}: tail {tail:.1e} (N = {size}), {terms}"
                                    f"{name} itself {vmax:.1e} within "
                                    f"{_RHS_NOISE_FACTOR:g} x its rounding response {dv:.1e}")
                continue
            if out.worst is None or tail > out.worst[1]:
                out.worst = (f"{name} along {cname}, N = {size}", tail)
            if tail > SOLVE_TAIL_TOL:
                out.bad.append(f"{name} along {cname}: tail {tail:.1e}{nt} (N = {size})")
        if any(t > SOLVE_TAIL_TOL for _, _, t, _n in tails):
            continue
        for cname, size, p, left in _slow_decay(plan, named[name], arrays[name]):
            if not left > SOLVE_TAIL_TOL:
                continue
            where = f"{name} along {cname} (N = {size})"
            unseen = list(dict.fromkeys(f for f, c, _n, _m in data if c == cname))
            if unseen:
                # both estimates read the data at the grid points: with data the grid does not
                # represent they can be far below the error, so neither is given
                out.unconfirmed.append(f"{where}, no estimate of the error holds: given "
                                       f"{', '.join(unseen)} not resolved along {cname}, and the "
                                       "estimates see only the grid values")
                continue
            if "truncated" not in memo:
                memo["truncated"] = _truncation_error(plan, coeffs)
            if memo["truncated"] is None:
                out.unconfirmed.append(f"{where}, estimate {left:.1e} from the coefficients alone")
                continue
            cut = min(memo["truncated"][name])
            low, high = min(left, cut), max(left, *memo["truncated"][name])
            if not low > SOLVE_TAIL_TOL:
                out.unconfirmed.append(f"{where}, estimates {left:.1e} from the coefficients and "
                                       f"{cut:.1e} from truncations")
                continue
            out.slow.append(f"{where}: coefficients falling as m^-{p:.1f} at half of the modes, "
                            + (f"about {low:.1e} of the unknown left out"
                               if high <= SOLVE_SLOW_AGREEMENT * low else
                               "error not estimated reliably"))
    if rhs is not None:
        _rhs_tails(out, plan, rhs, excuse)
    from .discretize.plan import more_modes
    out.how = more_modes(plan, "resolution_report(sol.plan, sol)", out.bad)
    return out
