"""Step-size information, kept separate by design (CFL ≠ error control).

- ``CFL``: advective *stability* indicator from a velocity field. It never estimates an error.
- ``EmbeddedError``: *temporal error* estimate from a companion scheme of lower order
  (RK443/RK222, RK222/RK111, RKSMR/RK111, RKGFY/RK111, SBDFq/SBDF(q-1) on the same history;
  the CN multistep family has no companion here and is refused explicitly).
- ``TauWatch``: records the size of the tau variables along a run and warns when they grow by
  more than a declared factor (in a 4th-order equation the taus amplify round-off by ~1e7
  in a few steps while the physical fields are unaffected; long runs must report it).

Neither changes dt unless the user asks (``EmbeddedError(adapt=True, tol=..., safety=...)``, Runge–Kutta
only; SBDF coefficients are constant-step).
"""
from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..reference import transforms as T
from ..errors import ConvergenceError, CorrectnessWarning, DiscretizationError, NumericalError, OptionError
# offset_rounding: OFFSET_ROUNDING (conatus.tolerances) eps x |mean|, the rounding of an offset, the
# floor of both parts of an unknown's step error and its "constant to rounding" band (the helper of
# the spectral tails, so that both say the same)
from ..ir.expr_calculus import TimeDerivative
from ..ir.tails import offset_rounding
from .integrator import IVPSolver, require_family, rk_tableau, sbdf_coefficients

_DOC = "docs/site/guide/timesteppers.md"
# adaptive step limiter (declared defaults: conatus.tolerances.DECLARED, shown by explain()):
# the step changes by a factor in [DT_FACTOR_MIN, DT_FACTOR_MAX] per step, whatever the estimate
DT_FACTOR_MIN = 0.2
DT_FACTOR_MAX = 2.0
# adaptive mode: a step whose estimate exceeds tol is rejected (state restored) and retried with
# a smaller dt, at most MAX_REJECTIONS times in a row (then ConvergenceError: never accepted)
MAX_REJECTIONS = 20
# EmbeddedError: an unknown that is exactly zero in the state of its first estimate and has
# stayed below this fraction of the largest unknown since is round-off noise fed by the others,
# left out of the per-unknown estimate and named. An unknown given nonzero is always
# measured, at any scale ratio with the others (with a spectator of size 3e12 the
# Burgers velocity, 0.27, was dropped and its error reached 116 x tol)
ROUNDING_LEVEL = 1e-13
# An unknown given at most this fraction of the largest one may be a seed (noise beside an O(1)
# temperature) or a genuine small unknown: the size ratio cannot tell, so it is still
# measured on its own scale, and a ConvergenceError set by such an unknown names it and asks for
# its scale, EmbeddedError(..., scales={name: U}) (item 7)
SEED_LEVEL = 1e-8
# The non-uniform part of a step/companion difference below SPLIT_ROUNDING eps x its own largest
# grid value is the rounding of its transform, not a variation (a difference uniform on the grid)
SPLIT_ROUNDING = 64.0
# The uniform part of an unknown's error is judged against max(|midrange|, its max - min):
# a field of zero midrange (a convection velocity) has a mean error of the order of its
# variation. False judges it on |midrange| alone (measured kept for the report)
_MEAN_WITH_VARIATION = True
# A rejected step whose estimate did not fall with dt, while the difference of the unknown that sets it
# is within its measured rounding (below) or within STALL_BAND * eps * b of its own size (an
# offset's rounding amplified by a boundary solve: 1e4 eps measured for a Chebyshev start-up under 300,
#), is at the floor of that unknown: held to it, warned
STALL_BAND = 1e6
# ... detected when dt fell by STALL_RATIO or more and the estimate did not fall by STALL_RATIO (a
# temporal error falls by STALL_RATIO^2 or more: companion of order >= 1). Lot r052j3 measured a
# looser test (order below 1.5, the band on the largest unknown's size): an oscillator seeded at
# 1e-12 then took 96 RK222 steps with an error 4e-4, and RB2D under 300 K blew up; not kept
STALL_RATIO = 2.0
# The rounding of a step, measured: the companion is taken again from the same state with every
# coefficient moved by NOISE_ULPS eps of the largest one of its unknown, random signs (what a transform
# does: under an offset of 300 every mode carries the rounding of 300), and an unknown's change on its
# grid (the largest of up to NOISE_SAMPLES samples) is what rounding alone makes of it, in its own unit.
# An unknown whose whole value and step/companion difference are both within NOISE_FACTOR of it is
# rounding and does not set dt (a velocity at rest: at most 3.5 times it measured; said by a warning).
# 1000 was too much: a flow growing from a perturbation 100 to 800 times the rounding was left out in
# silence, 1e-2 off. For a larger one, a difference within NOISE_SHARE of the rounding is accepted, above tol
# too, for that unknown alone, and said: the rounding of the same step does as much to it as its error. With
# a share of 0.1 or 0.3 some runs crawled, half of their steps rejected; with 1 fewer did, and the errors
# were larger than those of 0.5.2 mostly under an offset, always warned (up to 63 times
# for two scalars, 56 in an annulus; 2.9 times without an offset, at a seed of 1e-12). Up to SHARE_FROM x tol the step is first taken again once: that
# is often enough, and nothing has to be said
NOISE_ULPS = 2.0
NOISE_FACTOR = 10.0
NOISE_SHARE = 1.0
SHARE_FROM = 10.0
# Once held (and said), the unknown keeps this wider share until it meets tol again: the difference and the
# measure are two draws of the same rounding, so with NOISE_SHARE one step in three was rejected by chance
SHARE_HELD = 3.0
NOISE_SAMPLES = 3
# ... the same for the constant of a gauge (no coordinate, no time derivative): nothing grows from it, and
# it reaches 462 times the measure. Its rounding is made by the solve, not carried by the state, and the
# companion can give exactly 0: the step itself is then taken again too. One that moves is far above
GAUGE_FACTOR = 1000.0
# A larger difference, within GAUGE_FACTOR times the rounding, is a floor only when dt fell by
# STALL_WIDE without lowering it: from rest, the relative error of a velocity is 3e-3 to 7e-3 for first
# steps of 1e-3 to 1e-5, then falls to 3e-6 at 1e-7 (100 was too little)
STALL_WIDE = 1e4
# An unknown held to its rounding is held to tol alone again once it is this fraction of tol (at tol itself
# it went in and out at every step, one rejection each time)
FLOOR_OVER = 0.1
# A step whose own rounding reaches this fraction of the largest variation of an unknown that has met
# tol, and half the digits of its largest value (an offset counted), has lost the unknown: dt is so small that the solve
# amplifies rounding like 1 / dt. Refused (ConvergenceError), never accepted. The rounding that a coupled
# unknown feeds into it falls with dt, or stays, and is no such case: dt is not the cause. So the measure
# is made again at dt / 2, and must be NOISE_GROWS times larger there (2 for 1 / dt)
NOISE_LOST = 0.1
NOISE_GROWS = 1.4
# Sampled only when the estimate is above tol (adapt=True), or above this (the estimate alone is asked:
# a step whose difference is not small next to the unknown)
NOISE_ESTIMATE = 1e-3
# The uniform part of an error is accepted against tol x the offset, so a signal uniform in space
# under a large offset (300 + 1e-6 sin t) is not held to tol. The step is not changed for it (the
# signal's size is only known once it has moved, and from a turning point a first-order companion
# differs from the step by as much as the motion itself at any dt: a run judged on the motion
# stalls there); it is detected (EmbeddedError._watch_means): looked at when the companion's estimate
# exceeds MEAN_HELD_FACTOR x tol x the motion of the mean since the start (and the offset that
# factor x the motion), said when the error of a step, measured (redone in two halves), exceeds
# tol x the motion, ...
MEAN_HELD_FACTOR = 10.0
# ... once the mean has turned twice: a whole swing, crest to trough, has been seen. (The first turn
# may come at once: a run started just before a crest.) A turn: the mean came back by this fraction
# of its range from its last extreme, ...
MEAN_TURN = 0.1
# ... and the turns count again from zero when the range grows by this factor after one of them (a
# swing that was the beginning of a larger one, or rounding): the verdict is then withdrawn
MEAN_OUTGROWN = 3.0
# Steps measured: the first ones after a turn, then each time their number has grown by MEAN_SPACING
# (the estimate and the error of the scheme are derivatives of different order, out of phase: the
# step of the largest estimate can be the one of the smallest error), or the estimate by MEAN_AGAIN
MEAN_SPACING = 1.5
MEAN_AGAIN = 2.0
# An error of the uniform part below this many eps of the unknown's size may be the rounding of its
# offset (1e4 eps measured after a boundary solve, see STALL_BAND), and so may a motion and an error
# both below STALL_BAND eps of it: not judged
MEAN_NOISE = 1e4
# A measured error below that level counts only if it falls with dt as an error of the scheme does (by 8
# or more when dt halves, rounding by about 1): over MEAN_SAMPLES steps or more, the sum of the
# errors is at least MEAN_FALL times the sum of those of half a step
MEAN_SAMPLES = 3
MEAN_FALL = 4.0

__all__ = ["CFL", "EmbeddedError", "TauWatch"]

# main scheme -> (companion of lower order, its order): the companion recomputes the step from
# the same X^n (not an embedded pair sharing stages); RKSMR / RKGFY are second order (IMEX).
_COMPANION = {"RK443": ("RK222", 2), "RK222": ("RK111", 1), "RKSMR": ("RK111", 1),
              "RKGFY": ("RK111", 1)}


class CFL:
    """dt_cfl = safety / max_x sum_i |u_i(x)| / dx_i(x) on the collocation grid.

    Geometric contract: Cartesian coordinates only. ``u_i`` are the
    components of the velocity along the coordinate axes (lengths per time) and ``dx_i`` the
    distance between neighbouring collocation nodes of axis i (L/N on a periodic axis, the node
    spacing on the others), both in the same length unit. On a curvilinear geometry (disk,
    annulus, pipe, sphere, ball, shell) a coordinate is an angle and the physical spacing is
    r dphi or r sin(theta) dphi: not implemented, refused rather than returned in mixed units."""

    def __init__(self, solver: IVPSolver, velocity: str, safety: float) -> None:
        # safety a finite real number (audit inputs: float("0.5") parsed text)
        from ..errors import scalar_of
        safety = scalar_of(safety)              # np.array(0.5): one number
        if isinstance(safety, (bool, np.bool_)) or not isinstance(safety, numbers.Real):
            raise OptionError(f"CFL: safety={safety!r} must be a finite positive number",
                              fix="safety=0.5", doc=_DOC)
        self.solver, self.velocity, self.safety = solver, velocity, float(safety)
        plan = solver.plan
        cs = plan.domain.coordsys
        # the velocity is a vector unknown of the problem, or the scalar unknown of a 1D problem
        # (Burgers) (audit inputs: an unknown name was a bare ValueError, and a scalar
        # was indexed as a vector: u[0], its FIRST GRID VALUE, was taken for the velocity of the
        # whole 1D domain, and a scalar on a 2D grid gave its first rows as components)
        names = getattr(plan, "variables", None)
        var = None if names is None else next((v for v in names if v.name == velocity), None)
        rank = None if var is None else len(getattr(var, "tensorsig", ()))
        dim = len(cs.coords)
        if names is not None and not (rank == 1 or (rank == 0 and dim == 1)):
            from ..errors import InputTypeError, did_you_mean
            vectors = [v.name for v in names if len(getattr(v, "tensorsig", ())) == 1]
            raise InputTypeError(
                f"CFL: {velocity!r} is not a vector unknown of the problem"
                + did_you_mean(str(velocity), vectors),
                why="the CFL step reads the velocity components u_i along each axis",
                fix="the name of the velocity: " + (", ".join(vectors) or "no vector unknown "
                                                    "here (the CFL step needs a velocity)"),
                doc=_DOC)
        if getattr(cs, "curvilinear", False):
            from ..errors import UnsupportedError
            raise UnsupportedError(
                f"CFL on the curvilinear coordinates {tuple(c.name for c in cs.coords)}",
                why="the CFL step needs the physical node spacing (r dphi, r sin(theta) dphi); the "
                    "spacing of an angle in radians would mix units with the velocity",
                fix="estimate the advective step from the grid yourself (e.g. min over the grid "
                    "of r dphi / |u_phi| and dr / |u_r|), or check the step with EmbeddedError",
                doc=_DOC)
        self._scalar = rank == 0
        if not np.isfinite(self.safety) or self.safety <= 0:
            raise OptionError(f"CFL: safety must be a finite positive number, got {safety!r}",
                              fix="safety=0.5", doc=_DOC)
        self.coords = cs.coords
        self.spacing = []
        for i, c in enumerate(self.coords):
            b = plan.domain.basis(c)
            g = T.grid(b, dealias=False)
            if b.periodic:
                d = np.full(g.size, b.length / b.size)
            else:
                # node spacing of every non-periodic basis (only
                # Chebyshev used it; Legendre/Jacobi nodes got the uniform L/N, a step ~3x too
                # large at N = 16, and Hermite/Laguerre L = inf, their direction ignored)
                d = np.gradient(g)
            shape = [1] * len(self.coords)
            shape[i] = g.size
            self.spacing.append(d.reshape(shape))

    def compute(self) -> float:
        """The CFL step of the current state (inf for a fluid at rest)."""
        u = self.solver.grid(self.velocity)
        if self._scalar:                         # 1D: the scalar is the velocity component
            u = np.asarray(u)[None]
        rate = 0
        for i in range(len(self.coords)):
            rate = rate + np.abs(u[i]) / self.spacing[i]
        m = float(np.max(rate))
        return np.inf if m == 0 else self.safety / m

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import explain_html
        return explain_html(self)

    def explain(self) -> str:
        """What the indicator is (and is not)."""
        return (f"CFL(velocity={self.velocity}, safety={self.safety}): advective stability "
                "indicator on the collocation grid; not an error estimate (EmbeddedError is one)")


class EmbeddedError:
    """Temporal error of one step, from a lower-order companion on the same data.

    ``tol`` is relative to each unknown's current variation (the uniform part of its error to its
    current mean, see :meth:`_relative`), a background that varies in space included: a conduction profile of 1 K
    under a 1 mK fluctuation is measured on 1 K. ``scales={name: U}`` floors an unknown's scale at
    U (a unit larger than its variation); it never lowers it, so a fluctuation under a background
    is held to ``tol`` by solving for the perturbation. A constant offset is never a scale."""

    def __init__(self, solver: IVPSolver, adapt: bool = False, tol: float | None = None,
                 safety: float | None = None, dt_min: float = 0.0, dt_max: float = np.inf,
                 scales: Mapping[str, float] | None = None) -> None:
        # flags and numbers checked first (adapt="no" adapted, tol=True was 1.0,
        # tol="1e-6" raised a bare TypeError, tol and safety without adapt were ignored)
        from ..errors import check_flag, check_real
        adapt = check_flag(adapt, "adapt", "EmbeddedError")
        if tol is not None:
            tol = check_real(tol, "tol", "EmbeddedError", positive=True)
        if safety is not None:
            safety = check_real(safety, "safety", "EmbeddedError", positive=True)
        dt_min = check_real(dt_min, "dt_min", "EmbeddedError", nonnegative=True)
        if not (isinstance(dt_max, numbers.Real) and not isinstance(dt_max, bool)
                and float(dt_max) == np.inf):
            dt_max = check_real(dt_max, "dt_max", "EmbeddedError", positive=True)
        if not adapt and (tol is not None or safety is not None):
            raise OptionError("EmbeddedError: tol= and safety= apply only with adapt=True",
                              why="without adapt the estimate is reported and dt never changes; "
                                  "the values given would be ignored",
                              fix="EmbeddedError(solver, adapt=True, tol=..., safety=...), or drop "
                                  "tol and safety", doc=_DOC)
        self.solver = solver
        s = solver.scheme
        require_family(solver, ("sbdf", "rk"), "EmbeddedError",
                       fix="no lower-order companion is defined for the CN multistep family; use "
                           "an SBDF2-4 or IMEX Runge–Kutta scheme (" + ", ".join(_COMPANION)
                           + "), or compare two runs at dt and dt/2")
        if solver.order:
            if solver.order < 2:
                raise OptionError("EmbeddedError: SBDF1 has no lower-order companion",
                                  fix="SBDF2-4 (companion SBDF(q-1)) or an IMEX Runge–Kutta "
                                      "scheme (" + ", ".join(_COMPANION) + ")", doc=_DOC)
            self.companion, self.p_low = f"SBDF{solver.order - 1}", solver.order - 1
            if adapt:
                raise OptionError("EmbeddedError(adapt=True) with a constant-step SBDF scheme",
                                  why="the SBDF coefficients are constant-step: dt cannot change",
                                  fix="adapt=False (estimate only), or an IMEX Runge–Kutta scheme",
                                  doc=_DOC)
        else:
            if s not in _COMPANION:
                raise OptionError(f"EmbeddedError: no embedded companion for {s}",
                                  fix="one of " + ", ".join(_COMPANION) + " or SBDF2-4", doc=_DOC)
            self.companion, self.p_low = _COMPANION[s]
        if adapt and tol is None:
            raise OptionError("EmbeddedError(adapt=True): tol must be given explicitly (no default)",
                              why="tol is the per-step error the time step is adapted to: it sets "
                                  "the accuracy of the whole run",
                              fix="write tol=1e-6 (or the per-step relative error you accept)",
                              doc=_DOC)
        if adapt and safety is None:
            # the safety factor pilots the time step; it was 0.9 by default
            raise OptionError("EmbeddedError(adapt=True): safety must be given explicitly (no "
                              "default since v0.1)",
                              why="the new step is safety x dt x (tol/err)^(1/(p+1)): the safety "
                                  "factor decides how many steps are rejected or taken, a "
                                  "numerical choice that changes the run",
                              fix="write safety=0.9 (the value used before v0.1; 0.8 rejects fewer "
                                  "steps)", doc=_DOC)
        if safety is not None and not 0 < safety <= 1:
            raise OptionError(f"EmbeddedError: safety must be in (0, 1], got {safety!r}", doc=_DOC)
        # validated before any step
        if tol is not None and not (np.isfinite(tol) and tol > 0):
            raise OptionError(f"EmbeddedError: tol must be a finite positive number, got {tol!r}",
                              fix="tol=1e-6 (the per-step relative error you accept)", doc=_DOC)
        if not (np.isfinite(dt_min) and dt_min >= 0) or not dt_max > dt_min:
            raise OptionError(f"EmbeddedError: need 0 <= dt_min < dt_max, got dt_min={dt_min!r}, "
                              f"dt_max={dt_max!r}", fix="dt_min=0.0, dt_max=np.inf (no bound)",
                              doc=_DOC)
        self.adapt, self.tol, self.safety = adapt, tol, safety
        # declared scales (item 7, decision): an unknown whose initial value is a
        # seed (noise of 1e-14 beside an O(1) temperature) is measured against max(variation,
        # declared scale), not against its own noise; checked against the names at first use
        self.scales: dict[str, float] = {}
        for name, v in dict(scales or {}).items():
            self.scales[str(name)] = check_real(v, f"scales[{name!r}]", "EmbeddedError",
                                                positive=True)
        self._limit: tuple[str, float] | None = None   # unknown of the largest ratio, its ratio
        self.dt_min, self.dt_max = float(dt_min), float(dt_max)
        self.last = np.nan
        self.rejected = 0             # adaptive mode: steps rejected (and retried) so far
        # own scale of each measured unknown: its largest coefficient in the state of the first
        # estimate (None until then); unknowns zero there are skipped while at round-off level
        # (``skipped``: names, warned once each) and measured once they leave it (``woke``)
        self._own: dict | None = None
        self.skipped: set[str] = set()
        self._woke: set[int] = set()
        # unknowns not judged at the last estimate (no scale yet: zero data and no history, no
        # declared scale: D7, never their size), unknowns whose rounding is above tol x their
        # scale (accuracy reached), and the scales the step being estimated would commit
        self.unjudged: set[str] = set()
        self.floored: dict[str, float] = {}
        # largest variation of each unknown since the start or the last set_state: the size on
        # which a tol out of reach is decided and said (never the judging scale, which is current)
        self._peak: dict[str, float] = {}
        # uniform part under an offset: per unknown, the range of its mean since the start and the
        # largest error accepted on it (_watch_means); ``mean_held``: unknowns warned, error / motion
        # (over the motion's size), ``_mean_said``: warned; the watch goes with the checkpoints
        self._means: dict[str, dict] = {}
        # the plain record {iteration, t, means} of it that the solver carries: never this object, a
        # cycle solver -> controller -> solver would keep a deleted simulation in memory
        self._record: dict | None = None
        self._mean_said: set[str] = set()
        self._mean_now: dict[str, tuple] = {}
        self.mean_held: dict[str, float] = {}
        self._start: dict | None = None    # sizes of the unknowns at the start of the step
        # unknowns that were zero to the rounding of the step at the last estimate (_rounding): the
        # larger of their value and their difference over that rounding
        self.rounding: dict[str, float] = {}
        self._redo: Any = None             # the companion step again, from a given state
        self._seen = None                  # (t, iteration) of the last step: a new start resets
        # last estimate, per unknown: (ratio, difference over its measured rounding, the fall of dt over which
        # it is a rounding floor if it does not fall, 0 for never); its own size over the largest unknown's; which unknown each entry of the
        # state belongs to (_scale_of)
        self._ratios: dict[str, tuple] = {}
        self._share: dict[str, float] = {}
        self._owner: Any = None
        # how many estimates of each unknown met tol (three: not a rounding that did by chance), and the
        # unknowns that the rounding of the last attempt has lost (NOISE_LOST)
        self._met: dict[str, int] = {}
        self._gone: dict[str, float] = {}
        # unknowns left out as rounding at the last estimate that the state can grow from (every one but
        # the constant of a gauge), (size, rounding); unknowns that ride on an offset
        self._faint: dict[str, tuple] = {}
        self._faint_said: set[str] = set()
        self._retried = False
        self._offsets: set[str] = set()
        # unknown -> the multiple of its measured rounding to which it is held once a stall has proved
        # that no dt does better, until it meets tol again. An absolute level: a perturbation that grows
        # out of the rounding is held to tol again. Never that of the others: raised for the whole step
        # (0.5.2), a gauge constant at rounding, ratio about 1, left the velocity unjudged and
        # dt grew until NaN
        self._tol_floor: dict[str, float] = {}

    def step(self) -> float:
        """Advance one step with the main scheme; return ||X - X_low|| / ||X|| (max norm).

        ``adapt=True``: a step whose estimate exceeds ``tol`` is rejected, the state (X, t,
        iteration) restored and the step retried with a smaller dt; the accepted estimate is
        returned and the next dt proposed from it. ``ConvergenceError`` if ``tol`` cannot be met
        at ``dt_min`` or after ``MAX_REJECTIONS`` retries."""
        if self._restarted():
            self._tol_floor = {}                      # a new initial state: tol as given
            self._peak = {}
            self._met = {}
            self._means, self.mean_held = {}, {}
        if self.adapt:
            self._adopt_watch()
        self._seen = self.solver.iteration
        if not self.adapt:
            return self._attempt()
        sv = self.solver
        bounded = min(max(sv.dt, self.dt_min), self.dt_max)   # the first attempt obeys them too
        if bounded != sv.dt:
            sv.set_dt(bounded)
        X0, t0, it0 = sv.X.copy(), sv.t, sv.iteration
        mult0 = sv.__dict__.get("_mult_prev")         # multipliers' previous step mean (rule 3)
        # a first step after set_state: the start (timestep/algebraic.py, rule 2) runs again on a
        # retried step, at its own dt (before r051c2 a retried first step skipped it)
        pend0 = bool(sv.__dict__.get("_start_pending", False))
        damp0 = int(sv.__dict__.get("_start_damp", 0))
        first, tried, reached, tol = None, [], set(), self.tol
        self._retried = False                         # this step has been rejected once
        for _ in range(MAX_REJECTIONS + 2):
            err = self._attempt()
            if first is None:
                first = (err, sv.dt)
            held, best = self._held(self._ratios, err), None
            if np.isfinite(err) and held > tol:
                name = self._limit[0] if self._limit else ""
                flat = self._stalled(name, held, tried)
                if flat:
                    # no dt lowers the difference of this unknown: it alone is held to its rounding,
                    # and the step is taken again at the largest dt that did as well, where the others
                    # are held to tol. A second stall in the same step: judged at this dt
                    best = None if name in reached else max(flat, key=lambda q: q[0])
                    self._reach(name, self._ratios[name] if best is None else best[1][name])
                    reached.add(name)
                    if best is None:
                        held = self._held(self._ratios, err)
            # a non-finite estimate (the step blew up) is a rejection with the smallest factor
            fac = (self.safety * (tol / max(held, 1e-300)) ** (1.0 / (self.p_low + 1))
                   if np.isfinite(err) else 0.0)
            if held <= tol and self._gone:
                name, part = max(self._gone.items(), key=lambda q: q[1])
                dt = sv.dt
                sv.X, sv.t, sv.iteration = X0, t0, it0
                sv.set_dt(dt)                      # clock origin back at t0
                raise ConvergenceError(
                    f"EmbeddedError: at dt = {dt:.3g} the rounding of one step is {part:.1e} of the "
                    f"variation of unknown '{name}'", where=f"t = {t0:g}",
                    why="dt has become so small that the solve of a step amplifies rounding (like 1 / "
                        "dt): the fields would be lost", fix="raise tol, set dt_min=, start from a "
                    "smoother state, or subtract a large offset from the unknowns", doc=_DOC)
            if held <= tol:
                for name, (size, noise) in self._faint.items():
                    self._say_faint(name, size, noise, t0)
                for name, (r, _q, _span) in self._ratios.items():
                    if r > tol and name:
                        self._tol_floor[name] = max(self._tol_floor.get(name, 0.0), SHARE_HELD)
                        self._floor(name, r)
                for name in [n for n in self._tol_floor
                             if self._ratios.get(n, (0.0,))[0] <= FLOOR_OVER * tol]:
                    del self._tol_floor[name]         # tol met again: its floor is over
                self._watch_means(X0, t0, sv.dt)
                new = min(max(sv.dt * min(DT_FACTOR_MAX, max(DT_FACTOR_MIN, fac)), self.dt_min),
                          self.dt_max)
                if new != sv.dt:
                    sv.set_dt(new)
                return err
            # rejected: back to the start of the step, retry with a smaller dt
            self.rejected += 1
            self._retried = True
            sv.X, sv.t, sv.iteration = X0.copy(), t0, it0
            sv._last_X = sv.X                         # restored, not a rebound state
            if not np.isfinite(err) and getattr(sv, "_finite_every", 0):
                # a state already lost before this step: no dt cures it, said as what it is
                from .integrator import solver_finite_check
                solver_finite_check(sv, "EmbeddedError.step")
            if mult0 is not None:                     # the retried step extrapolates as before
                sv._mult_prev = dict(mult0, X=sv.X)
            if pend0:
                sv._start_pending, sv._start_damp = True, 0
            else:                                     # a damped start step is retried damped
                sv._start_damp = damp0
            if best is not None:
                sv.set_dt(best[0])
                continue
            if np.isfinite(err):
                tried.append((sv.dt, self._ratios))
            if sv.dt <= self.dt_min:
                sv.set_dt(sv.dt)                   # clock origin back at t0
                raise (ConvergenceError if np.isfinite(err) else NumericalError)(
                    f"EmbeddedError: estimate {err:.3e} > tol = {self.tol:g} at dt = dt_min = "
                    f"{self.dt_min:g}", where=f"t = {t0:g}",
                    why="the step cannot be made accurate enough within the declared bounds; it "
                        "is never accepted above tol" + self._seed_hint(),
                    fix="lower dt_min, raise tol, declare scales= for a seeded unknown, or check "
                        "the state (a blow-up?)", doc=_DOC)
            new = max(sv.dt * max(DT_FACTOR_MIN, min(fac, 1.0)), self.dt_min)
            sv.set_dt(new)
        e0, dt0 = first
        raise (ConvergenceError if np.isfinite(err) else NumericalError)(
            f"EmbeddedError: {MAX_REJECTIONS} rejections in a row at t = {t0:g} (estimate "
            f"{e0:.3e} at dt = {dt0:g}, {err:.3e} at dt = {sv.dt:g}; tol = {self.tol:g})",
            why=("the estimate of the unknowns did not decrease when dt did: it is at the "
                 "round-off of the state, so this tol cannot be met at any dt, or the right-hand "
                 "side is not smooth in time" if not err < e0 / 10 else
                 "the estimate decreased with dt but not below tol within the retries")
                + self._seed_hint(),
            fix="raise tol, declare scales= for a seeded unknown, or check the state and the "
                "forcing", doc=_DOC)

    def _attempt(self) -> float:
        """One step with the main scheme and its estimate (no adaptation)."""
        sv = self.solver
        if self._own is None:
            self._own = self._own_scales(sv.X)
        self._start = self._sizes(sv.X) if self._physical() is not None else None
        if sv.order:
            sv.step()
            if len(sv._MXh) < sv.order:          # still in startup: no estimate yet
                self.last = np.nan
                return self.last
            q = sv.order - 1
            a, c = sbdf_coefficients(q)
            rhs = sv.xp.zeros(sv.system.n, dtype=sv.system.dtype)
            for j in range(1, q + 1):
                rhs += c[j] * sv._Fh[j - 1] - (a[j] / sv.dt) * sv._MXh[j - 1]
            # the boundary data of the step at t_{n+1}, as in the step itself (
            # the companion kept the extrapolated rows, so with time-dependent
            # boundary data the estimate measured that extrapolation, not the scheme)
            rhs = sv.impose_bc(rhs, sv.t, 1.0)
            X_low = sv._solve_state(a[0] / sv.dt, 1.0, rhs)   # same projection as the step
            self._redo = rhs, lambda b: sv._solve_state(a[0] / sv.dt, 1.0, b), None
        else:
            X0, t0, dt = sv.X.copy(), sv.t, sv.dt
            sv.step()
            tab = rk_tableau(self.companion)
            X_low = sv._rk_step(X0, t0, dt, tab)
            self._redo = (X0, lambda X, h=dt: sv._rk_step(X, t0, h, tab),
                          lambda X: sv._rk_step(X, t0, dt, rk_tableau(sv.scheme)))
        try:
            self.last = self._relative(sv.X, X_low)
        finally:
            self._redo = None                         # it holds a state: not kept between steps
        fe = getattr(sv, "_finite_every", 0)
        # a NaN estimate is local to a rank: it may trigger the check only of a solver whose
        # check is not collective (one rank alone would wait in the allreduce)
        blew_up = not np.isfinite(self.last)
        local = blew_up and not getattr(sv, "_finite_collective", False)
        # adapt=True: step() takes a step that blew up again with a smaller dt, from a state it checks
        if fe and (sv.iteration % fe == 0 or local) and not (self.adapt and blew_up):
            # the finite-state check of the solver: this loop steps the solver itself, so
            # IVPSolver.run's check never ran here (a NaN estimate only skipped the
            # adaptation and the steps went on); a NaN estimate triggers it at once, for free
            from .integrator import solver_finite_check
            solver_finite_check(sv, "EmbeddedError.step")
        return self.last

    def _physical(self) -> list[int] | None:
        """Indices (in ``system.variables``) of the unknowns the estimate measures: every
        variable that is neither a tau variable nor a multiplier (pressure: its value at the new
        time is extrapolated from step means, timestep/algebraic.py, rule 3; the companion's is
        the raw solve). None when the solver has no per-variable view (the whole state is
        measured then)."""
        if not hasattr(self, "_phys"):
            sv = self.solver
            taus = getattr(getattr(sv, "plan", None), "taus", None)
            vars_ = getattr(getattr(sv, "system", None), "variables", None)
            if taus is None or vars_ is None or not hasattr(sv.system, "scatter"):
                self._phys = None
            else:
                from .algebraic import info            # empty for a solver without the classification
                mult = set(info(sv)["mult_vars"])
                idx = [k for k, v in enumerate(vars_) if v not in taus and v.name not in mult]
                self._phys = idx if idx else None
        return self._phys

    def _gauge(self) -> set[str]:
        """Names of the unknowns that are constants of the equations: no coordinate, no time derivative
        (the constant of the pressure gauge). Empty without the equations of the problem."""
        if not hasattr(self, "_gauges"):
            sv = self.solver
            eqs = getattr(getattr(getattr(sv, "plan", None), "problem", None), "equations", None) or ()
            moving = {f.name for eq in eqs for side in (eq.lhs, eq.rhs) if hasattr(side, "walk")
                      for n in side.walk() if isinstance(n, TimeDerivative) for f in n.free_fields()}
            self._gauges = {v.name for v in sv.system.variables
                            if eqs and not v.domain.bases and v.name not in moving}
        return self._gauges

    def _relative(self, X: Any, X_low: Any) -> float:
        """The largest, over the physical unknowns, of the step/companion difference of an
        unknown over its current size, the difference split on the grid into its uniform part
        (the midrange, per component) and the rest (half its max - min, per component).

        Each part is judged against the current size of that part of the unknown, the larger at
        the start and at the end of the step (the end from the candidate step, as up to 0.5.1),
        never against a past maximum: the rest against the unknown's variation (max - min), the
        uniform part against its midrange or, when larger, its variation (a field of zero mean, a
        velocity in a convection cell, has a mean error of the order of its variation). Both
        scales are floored at the rounding of the offset, ``OFFSET_ROUNDING`` eps x |midrange|;
        a variation at or below that rounding is a constant (the rest is not judged: a field
        relaxed to a uniform nonzero state, no step collapse, no warning). Where tol is out of
        reach, the rounding above tol x the variation, the rest is judged against rounding / tol
        (the rounding counts as tol, never more); when the rounding is above tol x the largest
        variation since the start (or the last set_state), the accuracy reached, rounding / that
        variation, is said once (``CorrectnessWarning``, ``floored``, explain()). So 300 K
        with a 1e-6 K fluctuation that varies in space is measured on 1e-6 K (a signal uniform
        in space riding on the offset, 300 + 1e-6 sin t, belongs to the uniform part and is
        judged on 300: when that hides an error above tol of the signal's motion, it is said once,
        :meth:`_watch_means`), a decaying fluctuation on its current amplitude, a seed on
        itself, an unknown zero at the start on its size at the end; a mean that drifts never
        sets the scale of the fluctuation. Unchanged by a constant added to an unknown, by a
        rescaling of any one unknown or of time. ``tol`` is relative to the variation, a
        background that varies in space (a conduction profile) included; ``scales={name: U}``
        floors the scales of an unknown at U, never lowers them. A part zero at both ends of
        the step is not judged (``unjudged``). A difference that does not fall when dt does, at
        the rounding of the unknown's size, is accepted at that floor by
        :meth:`step` and reported. An unknown exactly zero in the first estimated state is left
        out while below ``ROUNDING_LEVEL`` of the largest unknown (named). Tau variables and
        multipliers are left out (see :meth:`_physical`). An unknown above tol that is zero to the
        rounding of the step, measured (:meth:`_rounding`), is left out too, and named by a warning
        unless it is the constant of a gauge."""
        idx = self._physical()
        sv = self.solver
        self._mean_now = {}
        start, self._start = self._start, None     # sizes at the start of the step (once)
        if self._own is None:              # _relative called directly: the step's own state
            self._own = self._own_scales(X)
        if self.scales:
            known = {v.name for v in sv.system.variables}
            bad = sorted(set(self.scales) - known)
            if bad:
                raise OptionError(f"EmbeddedError: scales= names unknowns that the problem does "
                                  f"not have: {', '.join(bad)}",
                                  fix="scales={name: scale} with names among "
                                      + ", ".join(sorted(known)), doc=_DOC)
        if idx is None:
            num, den = float(np.max(np.abs(X - X_low))), float(np.max(np.abs(X)))
            return self._collective({"": (num / max(den, 1e-300), 0.0, 0.0)})
        sc = sv.system.scatter
        d, x = sc(X - X_low), sc(X)
        eps = float(np.finfo(sv.system.dtype).eps)
        host = (lambda a: a) if sv.xp is np else sv.xp.asnumpy
        big = [float(np.max(np.abs(x[k]))) if x[k].size else 0.0 for k in idx]
        # one unknown that is not finite, in the step or in its companion: the step blew up. Said here,
        # once: every comparison below is false for NaN, and the estimate would be 0, a perfect step
        sizes = big + [float(np.max(np.abs(d[k]))) for k in idx if d[k].size]
        self._gone, self._faint, self._offsets = {}, {}, set()
        if self._any(not np.all(np.isfinite(sizes))):
            return self._collective({"": (float("nan"), 0.0, 0.0)})
        top = max(big) if big else 0.0
        names = [v.name for v in sv.system.variables]
        # (ratio, unknown, difference, its size, the largest size of that part so far) of each part
        judged: list[tuple] = []
        asleep: dict[int, float] = {}
        self.unjudged = set()
        for k, bc in zip(idx, big, strict=True):
            if not d[k].size:
                continue
            name = names[k]
            if self._own.get(k, 1.0) == 0.0 and k not in self._woke:
                if bc == 0.0:
                    self._skip(name, bc, top)
                    continue
                if bc <= ROUNDING_LEVEL * top:         # zero at the start, perhaps round-off since:
                    asleep[k] = bc                     # the measured rounding decides, not the unit
                else:
                    self._woke.add(k)                  # it grew: measured from now on
            gx = self._stats(name, host(x[k]))
            gd = self._stats(name, host(d[k]))
            if gx is None or gd is None:               # no grid view: coefficient sizes
                num = float(np.max(np.abs(host(d[k]))))
                judged.append((num / max(bc, self.scales.get(name, 0.0), 1e-300), k, None, bc, bc))
                continue
            var, mid, b = gx
            var0, mean0, mid0 = (start or {}).get(name, (0.0, 0.0, None))
            fl_size = max(var, var0)                   # current variation, start and end
            mean_size = max(float(np.max(np.abs(mid))) if mid.size else 0.0, mean0)
            if mean_size > MEAN_HELD_FACTOR * fl_size and name not in self._gauge():
                self._offsets.add(name)
            dvar, dmid, dtop = gd
            e_mean = float(np.max(np.abs(dmid))) if dmid.size else 0.0
            # a non-uniform part at the rounding of the difference itself is none
            e_fl = 0.5 * dvar if dvar > SPLIT_ROUNDING * eps * dtop else 0.0
            declared = self.scales.get(name, 0.0)
            # rounding of the offset (the tails' helper, in the state's precision)
            rnd = offset_rounding(mean_size) * (eps / float(np.finfo(float).eps))
            if fl_size <= rnd and not declared:
                # a variation at the mean's rounding at both ends cannot be told from a constant
                # (a field relaxed to a uniform nonzero state): the rest is not judged, no step
                # collapse, no warning (the start check and the tails use the same band)
                e_fl = 0.0
            own_fl = max(fl_size, declared)
            peak = max(self._peak.get(name, 0.0), fl_size)
            self._peak[name] = peak
            self._mean_now[name] = (mid if mid0 is None else mid0, mid, e_mean, b, eps)
            fl_floor = rnd
            if self.tol is not None and own_fl > 0.0 and rnd > self.tol * own_fl:
                # the rest's rounding is above tol x its current variation: it counts as tol,
                # never more (scale floored at rnd / tol: no step collapse, no ConvergenceError;
                # main's rule). Out of reach for the run, a = rnd / the largest
                # variation since the start, above tol: said once with that a, when the floor
                # lets an error above tol x the variation through while the variation is not
                # growing. A dip (a zero crossing, a relaxation to a uniform state) is no such
                # case: silent (re-review r052j3 B1; the band at the rounding itself is a
                # constant, as for the tails)
                fl_floor = rnd / self.tol
                a_run = rnd / max(peak, declared)
                if a_run > self.tol and self.tol * own_fl < e_fl <= rnd and var0 >= var > 0.0:
                    self._floor(name, a_run)
            for e, size, floor, most in ((e_fl, fl_size, fl_floor, peak),
                                         (e_mean, max(mean_size, fl_size) if _MEAN_WITH_VARIATION
                                          else mean_size, rnd, max(mean_size, peak))):
                if e == 0.0:
                    continue
                s_ = max(size, floor, declared)
                if s_ == 0.0:                          # zero at both ends: no size (D7)
                    self.unjudged.add(name)
                    continue
                judged.append((e / s_, k, e, b, max(most, declared)))
        left_out, noise = self._rounding(judged, X, X_low, names)
        limit = self.tol if self.adapt else NOISE_ESTIMATE
        for r, k, e, b, _most in judged:
            peak, v = self._peak.get(names[k], 0.0), noise.get(k, 0.0)
            if self._met.get(names[k], 0) >= 3 and v > NOISE_LOST * peak > 0.0 and v > np.sqrt(eps) * b:
                if self._grows(k, names, v):
                    self._gone[names[k]] = v / peak
            elif r <= limit and e is not None:
                self._met[names[k]] = self._met.get(names[k], 0) + 1
        for k, bc in asleep.items():
            if k not in left_out and any(r > limit for r, j, *_ in judged if j == k):
                self._woke.add(k)
            else:
                self._skip(names[k], bc, top)          # said there
                self._faint.pop(names[k], None)
                left_out.add(k)
        ratios: dict[str, tuple] = {}
        for r, k, e, b, _most in judged:
            if k not in left_out and r > ratios.get(names[k], (0.0,))[0]:
                v = noise.get(k, 0.0)
                level = max(v, eps * b)
                # the fall of dt over which an estimate that does not fall is at its rounding: 0, never
                span = 0.0
                if e is not None and level:
                    span = (STALL_RATIO if e <= STALL_BAND * eps * b or (names[k] in self._gauge() and e <= GAUGE_FACTOR * v)
                            else STALL_WIDE if e <= GAUGE_FACTOR * v else 0.0)
                ratios[names[k]] = (r, e / level if e is not None and level else 0.0, span)
                self._share[names[k]] = self._own.get(k, 1.0) / max(top, 1e-300)
        return self._collective(ratios)

    def _factor(self, name: str) -> float:
        """Multiple of its measured rounding up to which the unknown ``name`` is rounding."""
        return GAUGE_FACTOR if name in self._gauge() else NOISE_FACTOR

    def _rounding(self, judged: list, X: Any, X_low: Any, names: list) -> tuple[set, dict]:
        """Indices of the unknowns above tol (NOISE_ESTIMATE without adapt) that are zero to the rounding
        of the step: their value and their difference are both at most :meth:`_factor` times what a change
        of the state by its own rounding does to them over the same step. No dt lowers that, so it must
        not set dt (a gauge constant at 1e-13, met by a controller made during a run, divided dt by 100).

        Measured, so no size is compared between unknowns and no unit enters. An unknown larger than its
        rounding, or that moves by more, is judged, however small. ``rounding`` keeps, for explain(), the
        larger of the two over the measured rounding; ``_faint`` those that are not the constant of a
        gauge, which :meth:`step` says. Also returned: that rounding, of each unknown above tol."""
        self.rounding = {}
        limit = self.tol if self.adapt else NOISE_ESTIMATE
        if self._redo is None or not self._any(any(r > limit for r, *_ in judged)):
            return set(), {}
        base, low, full = self._redo
        # unknown above the limit -> the larger of its value and its difference
        size: dict[int, float] = {}
        for r, k, e, b, _most in judged:
            if r > limit:
                size[k] = max(size.get(k, 0.0), b, np.inf if e is None else e)
        above = lambda ks: self._any(any(size[k] > self._factor(names[k]) * noise[k] for k in ks))  # noqa: E731
        noise = dict.fromkeys(size, 0.0)
        self._sample(low, base, X_low, list(size), names, above, noise)
        # the constant of a gauge: its rounding is that of the solve of the step (GAUGE_FACTOR)
        gauge = [k for k in size if names[k] in self._gauge()]
        if full is not None and above(gauge):
            self._sample(full, base, X, gauge, names, above, noise)
        out = {k for k, v in size.items() if v <= self._factor(names[k]) * noise[k]}
        for k in out:
            self.rounding[names[k]] = size[k] / noise[k] if noise[k] else 0.0
            self._mean_now.pop(names[k], None)
            if names[k] not in self._gauge():
                self._faint[names[k]] = (size[k], noise[k])
        return out, noise

    def _sample(self, step: Any, base: Any, ref: Any, ks: list, names: list, more: Any, noise: dict) -> dict:
        """Largest change of the unknowns ``ks`` when ``step``, whose result from ``base`` is ``ref``, is
        taken again from ``base`` moved by its rounding: up to NOISE_SAMPLES samples while ``more(ks)``
        (the same on every rank), kept in ``noise``."""
        sv = self.solver
        rng = np.random.default_rng(0)
        scale = self._scale_of(base)
        host = (lambda a: a) if sv.xp is np else sv.xp.asnumpy
        for _ in range(NOISE_SAMPLES):
            sign = rng.integers(0, 2, base.shape) * 2.0 - 1.0
            z = sv.system.scatter(step(base + scale * (sign if sv.xp is np else sv.xp.asarray(sign))) - ref)
            for k in sorted(ks):
                g = self._stats(names[k], host(z[k]))
                if g is not None:
                    noise[k] = max(noise[k], 0.5 * g[0] + (float(np.max(np.abs(g[1]))) if g[1].size else 0.0))
            if not more(ks):
                break
        return noise

    def _grows(self, k: int, names: list, v: float) -> bool:
        """The rounding ``v`` of unknown ``k`` over this step is larger over half of it (NOISE_GROWS): it
        comes from dt being too small, not from what the other unknowns feed into it."""
        if self._redo is None or self.solver.order:
            return True
        base, low, _ = self._redo
        h = 0.5 * self.solver.dt
        got = self._sample(lambda X: low(X, h), base, low(base, h), [k], names, lambda ks: True, {k: 0.0})
        return got[k] > NOISE_GROWS * v

    def _scale_of(self, base: Any) -> Any:
        """The rounding of each entry of ``base``: NOISE_ULPS eps of the largest coefficient of its
        unknown for a state; of the entry itself for a right-hand side (SBDF) or a system that cannot
        say to which unknown an entry belongs."""
        sv = self.solver
        xp, ulps = sv.xp, NOISE_ULPS * float(np.finfo(sv.system.dtype).eps)
        if self._owner is None:
            self._owner = False
            if not sv.order and hasattr(sv.system, "gather_state"):
                # a fault here is raised: entry by entry is the weaker measure (an offset hides from it)
                lab = [np.full(np.shape(a), k + 1.0) for k, a in enumerate(sv.system.scatter(base))]
                lab = lab if xp is np else [xp.asarray(a) for a in lab]
                lab = sv.system.gather_state(lab, check_subspace=False)
                if lab.shape == base.shape:
                    self._owner = xp.rint(xp.abs(lab)).astype(int)
        if self._owner is False:
            return ulps * base
        big = np.zeros(len(sv.system.variables) + 1)
        for k, a in enumerate(sv.system.scatter(base)):
            big[k + 1] = float(xp.max(xp.abs(a))) if a.size else 0.0
        comm = getattr(getattr(sv, "decomp", None), "comm", None)
        if comm is not None and getattr(comm, "size", 1) > 1:
            from mpi4py import MPI
            big = comm.allreduce(big, op=MPI.MAX)
        return ulps * (big if xp is np else xp.asarray(big))[self._owner]

    def _any(self, flag: bool) -> bool:
        """``flag`` on any rank of a distributed solver (one allreduce), else ``flag``."""
        comm = getattr(getattr(self.solver, "decomp", None), "comm", None)
        if comm is None or getattr(comm, "size", 1) <= 1:
            return bool(flag)
        from mpi4py import MPI
        return bool(comm.allreduce(int(bool(flag)), op=MPI.MAX))

    def _collective(self, ratios: dict) -> float:
        """Keep the estimate of each unknown, the same on every rank of a distributed solver (one
        gather, the largest ratio of each); return the largest."""
        comm = getattr(getattr(self.solver, "decomp", None), "comm", None)
        if comm is not None and getattr(comm, "size", 1) > 1:
            parts, ratios = comm.allgather((ratios, self._share)), {}
            for rr, share in parts:
                for n, v in rr.items():
                    v = v if np.isfinite(v[0]) else (np.inf, *v[1:])
                    if n not in ratios or v[0] > ratios[n][0]:
                        ratios[n] = v
                for n, v in share.items():
                    self._share[n] = max(self._share.get(n, 0.0), v)
        self._ratios = ratios
        self._held(ratios)
        return float(max((v[0] for v in ratios.values()), default=0.0))

    def _held(self, ratios: dict, err: float = 0.0) -> float:
        """The largest ratio, that of an unknown whose difference is within NOISE_SHARE of its rounding, or
        within the level to which it is held (``_tol_floor``), counted as at most tol: the step is accepted when it is at most tol.
        ``err`` when that is not finite. The unknown is kept for the messages (``_limit``)."""
        out = 0.0
        for n, (r, q, _span) in ratios.items():
            c, tol = self._tol_floor.get(n, 0.0), self.tol if self.adapt else np.inf
            if self._retried or r > SHARE_FROM * tol:
                c = max(c, NOISE_SHARE)
            h = min(r, tol * q / c) if 0.0 < q <= c and r > tol else r
            if h > out:
                out = h
                if ratios is self._ratios and n:
                    self._limit = (n, self._share.get(n, 1.0))
        return out if np.isfinite(err) else err

    def _stalled(self, name: str, held: float, tried: list) -> list:
        """The attempts (dt, ratios) of this step at a larger dt whose estimate was no more than
        STALL_RATIO times this one, when the difference of the unknown that sets it is at its rounding
        here and there (it can grow like 1 / dt: the rounding of a solve): no dt meets tol. Empty
        otherwise. dt must have fallen by STALL_RATIO, or by STALL_WIDE when the difference is well above
        the measured rounding. A temporal error falls at least 4x when dt halves (companion of order >=
        1); one that falls less (the layer of an impulsive start) is above the rounding."""
        here, dt = self._ratios.get(name, (0.0, 0.0, 0.0))[2], self.solver.dt
        out = []
        for dj, rj in tried:
            there = rj.get(name, (0.0, 0.0, 0.0))[2]
            if here and there and dj >= max(here, there) * dt and self._held(rj) <= STALL_RATIO * held:
                out.append((dj, rj))
        return out

    def _sizes(self, X: Any) -> dict:
        """{name: (max - min, largest |midrange|, midranges)} of the measured unknowns in state
        ``X`` (the sizes at the start of a step)."""
        sv = self.solver
        idx = self._physical() or []
        x = sv.system.scatter(X)
        host = (lambda a: a) if sv.xp is np else sv.xp.asnumpy
        names = [v.name for v in sv.system.variables]
        out = {}
        for k in idx:
            g = self._stats(names[k], host(x[k])) if x[k].size else None
            if g is not None:
                out[names[k]] = (g[0], float(np.max(np.abs(g[1]))) if g[1].size else 0.0, g[1])
        return out

    def _stats(self, name: str, c: Any):
        """(largest max - min over the components, midrange per component, largest |value|) of
        unknown ``name`` on its grid from its coefficients ``c`` (host); None without a grid
        view. A distributed solver reduces the extremes over its ranks (one allreduce)."""
        sv = self.solver
        to_grid = getattr(getattr(sv, "plan", None), "to_grid", None)
        if to_grid is None:
            return None
        # the only refusal expected: a real field of a curvilinear geometry whose imaginary part is above
        # the bound of its transform (a difference that is rounding); on several ranks also the shape of a
        # rank's share. Anything else is a fault and is raised
        part = getattr(getattr(getattr(sv, "decomp", None), "comm", None), "size", 1) > 1
        refusal = (DiscretizationError, ValueError, IndexError) if part else DiscretizationError
        try:
            g = np.asarray(to_grid(name, c))
        except refusal:
            return None
        dim = getattr(getattr(getattr(sv, "plan", None), "domain", None), "dim", g.ndim)
        comps = g.reshape(-1, *g.shape[g.ndim - dim:]) if g.ndim > dim else g[None]
        comps = comps.reshape(comps.shape[0], -1)          # one row per component
        if not comps.size:
            return 0.0, np.zeros(0), 0.0
        re, im = comps.real, np.imag(comps)
        ext = np.concatenate([re.max(axis=1), -re.min(axis=1), im.max(axis=1), -im.min(axis=1)])
        comm = getattr(getattr(sv, "decomp", None), "comm", None)
        if comm is not None and getattr(comm, "size", 1) > 1:
            from mpi4py import MPI
            buf = np.empty_like(ext)
            comm.Allreduce(np.ascontiguousarray(ext, dtype=float), buf, op=MPI.MAX)
            ext = buf
        rmax, rmin, imax, imin = np.split(ext, 4)
        rmin, imin = -rmin, -imin
        var = float(np.max((rmax - rmin) + (imax - imin)))
        mid = 0.5 * (rmax + rmin) + 0.5j * (imax + imin)
        size = float(np.max(np.maximum(np.abs(rmax), np.abs(rmin))
                            + np.maximum(np.abs(imax), np.abs(imin))))
        return var, mid, size

    def _restarted(self) -> bool:
        """A new initial state since the last step: set_state (the start rule is pending) or an
        iteration count that went back (a distributed set_state, a restart)."""
        sv = self.solver
        return bool(sv.__dict__.get("_start_pending", False)) or (
            self._seen is not None and sv.iteration < self._seen)

    def _adopt_watch(self) -> None:
        """Take over the watch of the means that the solver carries: the record of a checkpoint just
        loaded, or of another EmbeddedError at this same state (copied). None there (a checkpoint
        of an older version): a new watch, silent until a whole swing has been seen."""
        sv = self.solver
        r = sv.__dict__.get("_mean_watch")
        if r is not None and r is self._record:        # written by this object
            return
        self._record, self._means, self.mean_held = None, {}, {}
        if r and (r["iteration"], r["t"]) == (sv.iteration, sv.t) \
                and not sv.__dict__.get("_start_pending", False):
            self._means = {n: {k: [list(p) for p in v] if k == "small"
                               else np.array(v, dtype=float) if isinstance(v, (list, np.ndarray))
                               else v for k, v in m.items()} for n, m in r["means"].items()}

    def _measure(self, name: str, X0: Any, t0: float, dt: float, noise: float) -> tuple:
        """(error of the scheme itself on the uniform part of ``name`` over the step ``dt`` from
        ``X0``, the same over half that step): the step against the same one in two halves. The
        second is measured only when the first is not above ``noise``, else None. (The estimate is
        the difference from a companion of lower order, up to thousands of times larger.) The
        run's state is not touched."""
        sv = self.solver
        tab = rk_tableau(sv.scheme)
        k = [v.name for v in sv.system.variables].index(name)

        def gap(a: Any, b: Any) -> float:
            c = sv.system.scatter(a - b)[k]
            g = self._stats(name, c if sv.xp is np else sv.xp.asnumpy(c))
            return float(np.max(np.abs(g[1]))) if g is not None and g[1].size else 0.0

        def twice(h: float) -> tuple:
            half = sv._rk_step(X0, t0, h, tab)
            return half, sv._rk_step(half, t0 + h, h, tab)
        half, two = twice(dt / 2)
        err = gap(sv._rk_step(X0, t0, dt, tab), two)
        return err, None if not err <= noise else gap(half, twice(dt / 4)[1])

    def _watch_means(self, X0: Any, t0: float, dt: float) -> None:
        """After an accepted step of size ``dt`` from the state ``X0`` at ``t0``: warn once for an
        unknown whose uniform part was judged on a constant offset that hides its motion.

        Size of the motion: the largest of the range of its midrange since the start (per component)
        and of its largest variation since then (or its declared scale); it only grows. Judged once
        the mean has turned twice (MEAN_TURN, MEAN_OUTGROWN): a whole swing has been seen. A
        motion that never turns (a relaxation, a growth) is not judged, explain() lists it as
        provisional. Looked at when the largest estimate accepted so far exceeds MEAN_HELD_FACTOR
        tol x motion and the offset hides the motion (its size above MEAN_HELD_FACTOR x motion);
        the warning rests on the error of the scheme, measured on some of the steps after a turn
        (:meth:`_measure`, MEAN_SPACING, MEAN_AGAIN), above tol x motion. ``mean_held`` follows
        the motion: withdrawn when it grows.
        The rounding of the offset (MEAN_NOISE, STALL_BAND) is not judged, only listed by
        explain(): a step error below about 2e-12 of the offset, or a motion and an error both below
        about 2e-10 of it. dt is not changed. Unchanged by a constant added to the unknown, by
        its unit and by the unit of time. The same on every rank (reduced extremes)."""
        self._record = self.solver._mean_watch = {
            "iteration": int(self.solver.iteration), "t": float(self.solver.t),
            "means": self._means}
        for name, (mid0, mid, e, b, eps) in self._mean_now.items():
            if not mid.size:
                continue
            w = self._means.get(name)
            if w is None:
                lo = np.concatenate([mid0.real, mid0.imag])
                w = self._means[name] = {
                    "lo": lo, "hi": lo.copy(), "ext": lo.copy(), "dir": np.zeros(lo.size),
                    "turns": np.zeros(lo.size), "seen": np.zeros(lo.size), "peak": 0.0,
                    "e": 0.0, "size": 0.0, "true": 0.0, "at": 0.0, "n": 0, "next": 1.0,
                    "small": [], "rounding": False, "open": False}
            now = np.concatenate([mid.real, mid.imag])
            w["lo"], w["hi"] = np.minimum(w["lo"], now), np.maximum(w["hi"], now)
            span = w["hi"] - w["lo"]
            # turns of each component, forgotten when its range outgrew the last one counted
            w["turns"] = np.where(span > MEAN_OUTGROWN * w["seen"], 0.0, w["turns"])
            back = (now - w["ext"]) * w["dir"]
            turned = back < -MEAN_TURN * span
            w["dir"] = np.where(turned, -w["dir"], np.where(w["dir"] == 0, np.sign(now - w["ext"]),
                                                            w["dir"]))
            w["ext"] = np.where(turned | (back >= 0), now, w["ext"])
            w["turns"], w["seen"] = w["turns"] + turned, np.where(turned, span, w["seen"])
            w["peak"] = max(w["peak"], self._peak.get(name, 0.0))
            w["size"] = size = max(float(np.max(span)), w["peak"], self.scales.get(name, 0.0))
            level = MEAN_HELD_FACTOR * self.tol * size
            w["e"] = max(w["e"], e)
            over = 0.0 < MEAN_HELD_FACTOR * size < b and w["e"] > level
            judged = w["e"] > MEAN_NOISE * eps * b and max(w["e"], size) > STALL_BAND * eps * b
            w["rounding"] = bool(over and not judged)
            turns = w["turns"][int(np.argmax(span))]
            w["open"] = bool(over and judged and turns < 2)
            if not (over and judged):
                self.mean_held.pop(name, None)
                continue
            if turns:
                w["n"] += 1
                if w["n"] >= w["next"] or w["e"] >= MEAN_AGAIN * w["at"]:
                    w["at"], w["next"] = w["e"], MEAN_SPACING * w["n"]
                    self._add(w, *self._measure(name, X0, t0, dt, MEAN_NOISE * eps * b))
            if turns < 2 or not w["true"] > self.tol * size:
                self.mean_held.pop(name, None)         # not a whole swing yet, or no loss
                w["rounding"] = bool(turns >= 2 and w["small"]
                                     and max(a for a, _ in w["small"]) > self.tol * size)
                continue
            self.mean_held[name] = w["true"] / size
            if name not in self._mean_said:
                self._mean_said.add(name)
                self._say_mean(name, w["true"], size, b)

    @staticmethod
    def _add(w: dict, err: float, half: float | None) -> None:
        """One measured step: the largest error is kept; one that may be rounding (``half`` given)
        counts once those steps show, together, an error that falls with dt (MEAN_FALL)."""
        if half is not None:
            w["small"].append([err, half])
            if len(w["small"]) < MEAN_SAMPLES or not (
                    sum(a for a, _ in w["small"]) >= MEAN_FALL * sum(c for _, c in w["small"])):
                return
            err = max(a for a, _ in w["small"])
        w["true"] = max(w["true"], err if np.isfinite(err) else w["e"])

    def _means_open(self) -> list[str]:
        """Unknowns over the level of :meth:`_watch_means` by the companion's estimate, whose mean
        has not made a whole swing (explain(), provisional)."""
        return [f"{n} ({w['e'] / w['size']:.1e} of it)" for n, w in sorted(self._means.items())
                if w["open"]]

    def _means_at_rounding(self) -> list[str]:
        """Unknowns over the level of :meth:`_watch_means`, but within the rounding of their offset:
        a loss and noise cannot be told apart, so no warning (explain())."""
        return [f"{n} ({w['e'] / w['size']:.1e} of it)" for n, w in sorted(self._means.items())
                if w["rounding"]]

    def _say_mean(self, name: str, e: float, size: float, b: float) -> None:
        """Warn once (a CorrectnessWarning): the uniform part of ``name`` is held to tol of its offset,
        not of its motion; ``e`` is the measured error of one step."""
        import warnings
        warnings.warn(f"EmbeddedError: the spatial mean of unknown '{name}' is not held to tol = "
                      f"{self.tol:g}: it moved by {size:.1e} on an offset of {b:.1e}, and one step, "
                      f"judged on that offset, was wrong by {e:.1e}, {e / size:.1e} of the motion "
                      "(measured: that step redone in two halves; the errors of several steps add "
                      "up). Solve for the unknown without its constant part "
                      "(u = offset + v, v the unknown), lower tol, bound the step (dt_max=), or "
                      "declare the size that matters, scales={name: U} (explain() lists it)",
                      CorrectnessWarning, stacklevel=4)

    def _reach(self, name: str, ratio: tuple) -> None:
        """The unknown ``name`` stalls at its rounding: it is held to 1.5 times the difference it reaches,
        counted in that rounding, until it meets tol again, which the warning and explain() report. The
        other unknowns keep tol."""
        self._tol_floor[name] = max(self._tol_floor.get(name, 0.0), 1.5 * ratio[1])
        self._floor(name, ratio[0])

    def _floor(self, name: str, level: float) -> None:
        """Record (and warn once, a CorrectnessWarning: the answer is not to tol) an unknown held
        only to the rounding of an offset, ``level`` of its variation."""
        first = name not in self.floored
        self.floored[name] = max(level, self.floored.get(name, 0.0))
        if not first:
            return
        import warnings
        warnings.warn(f"EmbeddedError: tol = {self.tol:g} cannot be met for unknown '{name}': one step "
                      f"is wrong by about {level:.1e} of its variation, no more than what rounding does to it "
                      "(measured; explain() lists it). The other unknowns are held to tol. "
                      + self._remedy(), CorrectnessWarning, stacklevel=4)

    def _remedy(self) -> str:
        """What lowers the error, each remedy run: no constant in the unknowns, or a larger start. A smaller
        dt_max= lowers it only to the rounding of the steps, which grows with their number: with two
        unknowns on an offset it made the error up to 260 times larger, so it is not advised there."""
        off = [repr(n) for n in sorted(self._offsets)]
        if len(off) > 1:
            return (f"Subtract the offsets: solve for the differences from the constant parts of {', '.join(off)}. "
                    "A smaller dt_max= can make the error larger here: the rounding of each offset adds up over the steps")
        return ((f"Subtract the offset: solve for the difference from the constant part of {off[0]}" if off else
                 "Start from a larger perturbation") + ". From the same start, dt_max= at a tenth of the largest dt "
                "of this run lowers the error at most to the rounding of the steps, which grows with their number")

    def _say_faint(self, name: str, size: float, noise: float, t: float) -> None:
        """Warn once (a CorrectnessWarning): the step was accepted with ``name`` left out as rounding."""
        if name in self._faint_said:
            return
        self._faint_said.add(name)
        import warnings
        warnings.warn(f"EmbeddedError: unknown '{name}' is not held to tol = {self.tol:g} at t = {t:g}: its "
                      f"size there, {size:.1e}, is within {NOISE_FACTOR:g} times the rounding of one step "
                      f"({noise:.1e}), so no dt makes it accurate and it does not set dt until it is larger; "
                      "a flow that grows from it has grown from rounding (explain() lists it). "
                      + self._remedy(), CorrectnessWarning, stacklevel=3)

    def _seed_hint(self) -> str:
        """The why/fix sentence of a ConvergenceError whose limiting unknown was given at a seed
        level (own scale <= SEED_LEVEL times the largest unknown) without a declared scale."""
        lim = self._limit
        if lim is None or lim[0] in self.scales or not lim[1] <= SEED_LEVEL:
            return ""
        return (f"; the estimate is set by {lim[0]!r}, given at {lim[1]:.1e} of the largest "
                f"unknown and measured on its own scale: if that value is a seed (noise), "
                f"declare the scale it will reach, EmbeddedError(..., scales={{{lim[0]!r}: ...}})")

    def _own_scales(self, X: Any) -> dict:
        """{index: largest |coefficient|} of the measured unknowns in state X."""
        idx = self._physical()
        if idx is None:
            return {}
        x = self.solver.system.scatter(X)
        return {k: float(np.max(np.abs(x[k]))) if x[k].size else 0.0 for k in idx}

    def _skip(self, name: str, b: float, top: float) -> None:
        """Record (and warn once) an unknown left out of the estimate as round-off."""
        if name in self.skipped:
            return
        self.skipped.add(name)
        import warnings
        warnings.warn(f"EmbeddedError: unknown '{name}' is left out of the error estimate: it was "
                      f"exactly zero in the first estimated state and is at round-off level "
                      f"({b:.1e}, below {ROUNDING_LEVEL:g} of the largest unknown, {top:.1e}); "
                      "it is measured again as soon as it grows above that level (explain() "
                      "lists it)", RuntimeWarning, stacklevel=4)

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import explain_html
        return explain_html(self)

    def explain(self) -> str:
        """Main scheme, companion and whether dt is adapted."""
        mode = (f"adaptive (tol={self.tol:g}, safety={self.safety:g}, dt in [{self.dt_min:g}, "
                f"{self.dt_max:g}], change per step in [DT_FACTOR_MIN, DT_FACTOR_MAX] = "
                f"[{DT_FACTOR_MIN:g}, {DT_FACTOR_MAX:g}]; a step above tol is rejected and "
                f"retried with a smaller dt, {self.rejected} rejected so far)"
                if self.adapt else "report only, dt unchanged")
        over = ("each unknown against its current size, the larger at the start and the end of "
                "the step: the non-uniform part of the difference against the unknown's max - min, "
                "the uniform part against its midrange (or its max - min when larger), both "
                "floored at the rounding of the offset; tol is relative to the "
                "variation, a non-constant background included; declare scales= to raise a "
                "scale (largest ratio; tau "
                "variables and multipliers excluded; an unknown given nonzero is always "
                "measured, whatever its size next to the others; an unknown exactly zero in the "
                "first estimated state is left out while it is round-off (below "
                f"{ROUNDING_LEVEL:g} of the largest one and zero to the measured rounding), named here"
                + (": left out so far: " + ", ".join(sorted(self.skipped)) if self.skipped
                   else ": none so far")
                + ("; not held to tol when the step was accepted, within the rounding of the step: "
                   + ", ".join(sorted(self._faint_said)) if self._faint_said else "")
                + ("; zero to the rounding of the step at the last estimate (measured), so it "
                   "does not set the estimate: " + ", ".join(sorted(self.rounding))
                   if self.rounding else "")
                + ("; not judged at the last estimate (zero at both ends of the step, no "
                   "declared scale): " + ", ".join(sorted(self.unjudged))
                   if self.unjudged else "")
                + ("; accuracy reached, at the rounding of the size (offset): "
                   + ", ".join(f"{n} ({v:.1e} of its scale)"
                               for n, v in sorted(self.floored.items())) if self.floored else "")
                + ("; spatial mean judged on its offset, not held to tol of its motion: "
                   + ", ".join(f"{n} (one step wrong by {v:.1e} of the motion, measured in halves)"
                               for n, v in sorted(self.mean_held.items())) if self.mean_held else "")
                + ("; spatial mean on an offset, not judged: it has not turned twice, so its motion may "
                   "only be beginning; provisional, difference from the companion (an upper bound "
                   "of the step's error in practice) over the motion so far: "
                   + ", ".join(self._means_open())
                   + "; bound the step (dt_max=) if it may skip whole periods of a signal, or solve "
                   "for the unknown without its constant part"
                   if self._means_open() else "")
                + ("; motion of the spatial mean not judged, within the rounding of its offset (the "
                   "step error accepted may be a loss of accuracy; solve for the unknown without its "
                   "constant part to know): " + ", ".join(self._means_at_rounding())
                   if self._means_at_rounding() else "")
                + ("; declared scales (floor of the denominator): "
                   + ", ".join(f"{n}={v:g}" for n, v in sorted(self.scales.items()))
                   if self.scales else "") + ")"
                if self._physical() is not None else "the whole state (relative to its largest value)")
        return (f"EmbeddedError({self.solver.scheme} vs {self.companion}): max-norm difference "
                f"of one step, {over}, {mode}; a temporal error estimate, unrelated to CFL")


class TauWatch:
    """Max |coefficient| of each tau variable, recorded at every call. Use it as the ``callback``
    of :meth:`IVPSolver.run` **with an explicit** ``every`` (``run(n, callback=tw, every=10)``;
    a callback without ``every`` is refused), or call it yourself between
    :meth:`IVPSolver.run_graph` blocks.

    ``growth_limit`` is explicit (no default): when a tau grows by more than that factor over its
    first recorded value, a ``RuntimeWarning`` names it. The history stays in ``self.history``
    ({tau name: [values]}) so a run can report it; nothing is changed in the solver."""

    def __init__(self, solver: IVPSolver, growth_limit: float) -> None:
        import warnings
        self._warn = warnings.warn
        self.solver, self.growth_limit = solver, float(growth_limit)
        taus = solver.plan.taus
        self.names = [v.name for v in solver.system.variables if v in taus]
        self.history: dict[str, list[float]] = {n: [] for n in self.names}
        self.flagged: set[str] = set()

    def __call__(self, solver: IVPSolver | None = None) -> None:
        s = solver or self.solver
        for n in self.names:
            v = float(np.abs(s.coeffs(n)).max())
            h = self.history[n]
            h.append(v)
            ref = next((x for x in h if x > 0), 0.0)
            if ref and v > self.growth_limit * ref and n not in self.flagged:
                self.flagged.add(n)
                self._warn(f"TauWatch: tau '{n}' grew by {v / ref:.2e} (> {self.growth_limit:g}) "
                           f"at iteration {s.iteration}; physical fields are not necessarily "
                           "affected, check them", RuntimeWarning, stacklevel=2)

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import explain_html
        return explain_html(self)

    def explain(self) -> str:
        """Taus watched, the limit, last values and the flagged ones."""
        last = ", ".join(f"{n}={h[-1]:.2e}" for n, h in self.history.items() if h)
        return (f"TauWatch over {len(self.names)} tau variables, growth limit {self.growth_limit:g}"
                + (f"; last: {last}" if last else "") + (f"; flagged: {sorted(self.flagged)}"
                                                         if self.flagged else ""))
