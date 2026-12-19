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
from ..errors import ConvergenceError, CorrectnessWarning, OptionError
# offset_rounding: OFFSET_ROUNDING (conatus.tolerances) eps x |mean|, the rounding of an offset, the
# floor of both parts of an unknown's step error and its "constant to rounding" band (the helper of
# the spectral tails, so that both say the same)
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
# A rejected step whose estimate did not fall with dt, while the limiting difference is within
# STALL_BAND * eps * b of the unknown's size (an offset's rounding amplified by a boundary solve:
# 1e4 eps measured for a Chebyshev start-up under 300), is at the floor too: taken at
# the dt of its smallest estimate, warned
STALL_BAND = 1e6
# ... detected when dt fell by STALL_RATIO or more and the estimate did not fall by STALL_RATIO (a
# temporal error falls by STALL_RATIO^2 or more: companion of order >= 1). Lot r052j3 measured a
# looser test (order below 1.5, the band on the largest unknown's size): an oscillator seeded at
# 1e-12 then took 96 RK222 steps with an error 4e-4, and RB2D under 300 K blew up; not kept
STALL_RATIO = 2.0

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
        self._start: dict | None = None    # sizes of the unknowns at the start of the step
        self._seen = None                  # (t, iteration) of the last step: a new start resets
        self._raw_small = False
        self._raw_small_top = False
        self._tol_floor = 0.0          # the accuracy reached when tol is below the floor

    def step(self) -> float:
        """Advance one step with the main scheme; return ||X - X_low|| / ||X|| (max norm).

        ``adapt=True``: a step whose estimate exceeds ``tol`` is rejected, the state (X, t,
        iteration) restored and the step retried with a smaller dt; the accepted estimate is
        returned and the next dt proposed from it. ``ConvergenceError`` if ``tol`` cannot be met
        at ``dt_min`` or after ``MAX_REJECTIONS`` retries."""
        if self._restarted():
            self._tol_floor = 0.0                     # a new initial state: tol as given
            self._peak = {}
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
        first, tried, forced = None, [], None
        tol = max(self.tol, self._tol_floor)          # tol, or the accuracy reached (floor)
        for _ in range(MAX_REJECTIONS + 2):
            if forced is not None:
                sv.set_dt(forced)
            err = self._attempt()
            if first is None:
                first = (err, sv.dt)
            # a non-finite estimate (the step blew up) is a rejection with the smallest factor
            fac = (self.safety * (tol / max(err, 1e-300)) ** (1.0 / (self.p_low + 1))
                   if np.isfinite(err) else 0.0)
            if err <= tol or (forced is not None and np.isfinite(err)):
                if err > tol:                         # at the rounding floor: dt kept
                    fac = 1.0
                    self._reach(err)
                elif err <= self.tol:                 # tol met again: the floor is over
                    self._tol_floor = 0.0
                new = min(max(sv.dt * min(DT_FACTOR_MAX, max(DT_FACTOR_MIN, fac)), self.dt_min),
                          self.dt_max)
                if new != sv.dt:
                    sv.set_dt(new)
                return err
            # rejected: back to the start of the step, retry with a smaller dt
            self.rejected += 1
            sv.X, sv.t, sv.iteration = X0.copy(), t0, it0
            sv._last_X = sv.X                         # restored, not a rebound state
            if mult0 is not None:                     # the retried step extrapolates as before
                sv._mult_prev = dict(mult0, X=sv.X)
            if pend0:
                sv._start_pending, sv._start_damp = True, 0
            else:                                     # a damped start step is retried damped
                sv._start_damp = damp0
            # the estimate did not fall with dt while the difference is at the rounding of the
            # unknown's size (it can grow like 1/dt: a solve's rounding): no dt meets tol, so the
            # step is taken at the dt of the smallest estimate, accepted at that floor and
            # reported (review r052j_adv R3: ConvergenceError at t = 0 where 0.5.1 met tol)
            # (a temporal error falls at least 4x when dt halves: order >= 1 companion)
            # (a coupled unknown's rounding, rho = 1000 + 1e-6 driving wv from 0: only on the
            # stronger proof, dt fell by STALL_RATIO^2 and the estimate not by STALL_RATIO; a looser
            # test made RB2D under 300 K blow up)
            if np.isfinite(err) and (
                    (self._raw_small and any(dj >= STALL_RATIO * sv.dt and ej <= STALL_RATIO * err
                                             for ej, dj in tried))
                    or (self._raw_small_top and any(dj >= STALL_RATIO ** 2 * sv.dt
                                                    and ej <= STALL_RATIO * err
                                                    for ej, dj in tried))):
                forced = min(tried + [(err, sv.dt)])[1]
                continue
            if np.isfinite(err):
                tried.append((err, sv.dt))
            if sv.dt <= self.dt_min:
                sv.set_dt(sv.dt)                   # clock origin back at t0
                raise ConvergenceError(
                    f"EmbeddedError: estimate {err:.3e} > tol = {self.tol:g} at dt = dt_min = "
                    f"{self.dt_min:g}", where=f"t = {t0:g}",
                    why="the step cannot be made accurate enough within the declared bounds; it "
                        "is never accepted above tol" + self._seed_hint(),
                    fix="lower dt_min, raise tol, declare scales= for a seeded unknown, or check "
                        "the state (a blow-up?)", doc=_DOC)
            new = max(sv.dt * max(DT_FACTOR_MIN, min(fac, 1.0)), self.dt_min)
            sv.set_dt(new)
        e0, dt0 = first
        raise ConvergenceError(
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
        else:
            X0, t0, dt = sv.X.copy(), sv.t, sv.dt
            sv.step()
            X_low = sv._rk_step(X0, t0, dt, rk_tableau(self.companion))
        self.last = self._relative(sv.X, X_low)
        fe = getattr(sv, "_finite_every", 0)
        # a NaN estimate is local to a rank: it may trigger the check only of a solver whose
        # check is not collective (one rank alone would wait in the allreduce)
        local = not np.isfinite(self.last) and not getattr(sv, "_finite_collective", False)
        if fe and (sv.iteration % fe == 0 or local):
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
                try:
                    from .algebraic import info
                    mult = set(info(sv)["mult_vars"])
                except Exception:  # noqa: BLE001 -- solvers without the classification
                    mult = set()
                idx = [k for k, v in enumerate(vars_) if v not in taus and v.name not in mult]
                self._phys = idx if idx else None
        return self._phys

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
        judged on 300), a decaying fluctuation on its current amplitude, a seed on
        itself, an unknown zero at the start on its size at the end; a mean that drifts never
        sets the scale of the fluctuation. Unchanged by a constant added to an unknown, by a
        rescaling of any one unknown or of time. ``tol`` is relative to the variation, a
        background that varies in space (a conduction profile) included; ``scales={name: U}``
        floors the scales of an unknown at U, never lowers them. A part zero at both ends of
        the step is not judged (``unjudged``). A difference that does not fall when dt does, at
        the rounding of the unknown's size, is accepted at that floor by
        :meth:`step` and reported. An unknown exactly zero in the first estimated state is left
        out while below ``ROUNDING_LEVEL`` of the largest unknown (named). Tau variables and
        multipliers are left out (see :meth:`_physical`)."""
        idx = self._physical()
        sv = self.solver
        self._raw_small = self._raw_small_top = False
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
            return self._collective(num / max(den, 1e-300))
        sc = sv.system.scatter
        d, x = sc(X - X_low), sc(X)
        eps = float(np.finfo(sv.system.dtype).eps)
        host = (lambda a: a) if sv.xp is np else sv.xp.asnumpy
        big = [float(np.max(np.abs(x[k]))) if x[k].size else 0.0 for k in idx]
        top = max(big) if big else 0.0
        out = 0.0
        names = [v.name for v in sv.system.variables]
        limit_raw, limit_b = 0.0, 0.0
        self.unjudged = set()
        for k, bc in zip(idx, big, strict=True):
            if not d[k].size:
                continue
            name = names[k]
            if self._own.get(k, 1.0) == 0.0 and k not in self._woke:
                if bc <= ROUNDING_LEVEL * top:         # zero at the start, round-off since
                    self._skip(name, bc, top)
                    continue
                self._woke.add(k)                      # it grew: measured from now on
            gx = self._stats(name, host(x[k]))
            gd = self._stats(name, host(d[k]))
            if gx is None or gd is None:               # no grid view: coefficient sizes
                num = float(np.max(np.abs(host(d[k]))))
                r = num / max(bc, self.scales.get(name, 0.0), 1e-300)
                if r > out:
                    out, self._limit = r, (name, self._own.get(k, 1.0) / max(top, 1e-300))
                continue
            var, mid, b = gx
            var0, mean0 = (start or {}).get(name, (0.0, 0.0))
            fl_size = max(var, var0)                   # current variation, start and end
            mean_size = max(float(np.max(np.abs(mid))) if mid.size else 0.0, mean0)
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
            for e, size, floor in ((e_fl, fl_size, fl_floor),
                                   (e_mean, max(mean_size, fl_size) if _MEAN_WITH_VARIATION
                                    else mean_size, rnd)):
                if e == 0.0:
                    continue
                s_ = max(size, floor, declared)
                if s_ == 0.0:                          # zero at both ends: no size (D7)
                    self.unjudged.add(name)
                    continue
                r = e / s_
                if r > out:
                    out, limit_raw, limit_b = r, e, b
                    self._limit = (name, self._own.get(k, 1.0) / max(top, 1e-300))
        # the limiting difference is within STALL_BAND eps of its unknown's size: a step retried
        # smaller that does not lower it is at the rounding floor (see step); within STALL_BAND
        # eps of the largest unknown, it may be that unknown's rounding carried by a coupling,
        # which step accepts only on a stronger proof (dt / 4, the estimate not halved)
        self._raw_small = limit_raw <= STALL_BAND * eps * limit_b
        self._raw_small_top = limit_raw <= STALL_BAND * eps * max(limit_b, top)
        return self._collective(out)

    def _collective(self, out: float) -> float:
        """The estimate and the stall flag of a distributed solver, the same on every rank (one
        allreduce of two numbers): the largest ratio, and a stall only if every rank sees one."""
        comm = getattr(getattr(self.solver, "decomp", None), "comm", None)
        if comm is None or getattr(comm, "size", 1) <= 1:
            return out
        from mpi4py import MPI
        r = comm.allreduce(float(out) if np.isfinite(out) else np.inf, op=MPI.MAX)
        self._raw_small = bool(comm.allreduce(1 if self._raw_small else 0, op=MPI.MIN))
        self._raw_small_top = bool(comm.allreduce(1 if self._raw_small_top else 0, op=MPI.MIN))
        return float(r)

    def _sizes(self, X: Any) -> dict:
        """{name: (max - min, largest |midrange|)} of the measured unknowns in state ``X`` (the
        sizes at the start of a step)."""
        sv = self.solver
        idx = self._physical() or []
        x = sv.system.scatter(X)
        host = (lambda a: a) if sv.xp is np else sv.xp.asnumpy
        names = [v.name for v in sv.system.variables]
        out = {}
        for k in idx:
            g = self._stats(names[k], host(x[k])) if x[k].size else None
            if g is not None:
                out[names[k]] = (g[0], float(np.max(np.abs(g[1]))) if g[1].size else 0.0)
        return out

    def _stats(self, name: str, c: Any):
        """(largest max - min over the components, midrange per component, largest |value|) of
        unknown ``name`` on its grid from its coefficients ``c`` (host); None without a grid
        view. A distributed solver reduces the extremes over its ranks (one allreduce)."""
        sv = self.solver
        try:
            g = np.asarray(sv.plan.to_grid(name, c))
        except Exception:  # noqa: BLE001 -- solvers without a grid view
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

    def _reach(self, err: float) -> None:
        """A step accepted above tol at the rounding floor: later steps are judged against the
        accuracy reached (never 0) until tol is met again, which the warning and explain()
        report."""
        self._tol_floor = max(self._tol_floor, 1.5 * err)
        if self._limit is not None:            # relative to the unknown's own scale
            self._floor(self._limit[0], err)

    def _floor(self, name: str, level: float) -> None:
        """Record (and warn once, a CorrectnessWarning: the answer is not to tol) an unknown held
        only to the rounding of an offset, ``level`` of its variation."""
        first = name not in self.floored
        self.floored[name] = max(level, self.floored.get(name, 0.0))
        if not first:
            return
        import warnings
        warnings.warn(f"EmbeddedError: tol = {self.tol:g} cannot be met for unknown '{name}': its "
                      "variation is held only to the rounding of its offset (a few eps of it, "
                      "more after a boundary solve, or fed by a coupled unknown's offset), about "
                      f"{level:.1e} of its largest variation, the accuracy reached (explain() "
                      "lists it); "
                      "subtract the offset from the unknown, raise tol, declare the unknown's scale "
                      "(scales=), or accept that accuracy",
                      CorrectnessWarning, stacklevel=4)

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
                "first estimated state is left out while below "
                f"{ROUNDING_LEVEL:g} of the largest one (round-off), named here"
                + (": left out so far: " + ", ".join(sorted(self.skipped)) if self.skipped
                   else ": none so far")
                + ("; not judged at the last estimate (zero at both ends of the step, no "
                   "declared scale): " + ", ".join(sorted(self.unjudged))
                   if self.unjudged else "")
                + ("; accuracy reached, at the rounding of the size (offset): "
                   + ", ".join(f"{n} ({v:.1e} of its scale)"
                               for n, v in sorted(self.floored.items())) if self.floored else "")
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
