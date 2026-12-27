"""IVP solver: M dX/dt + L X = F(X, t), IMEX multistep and Runge–Kutta schemes.

Schemes (``SCHEMES``; catalogue, coefficients and observed orders),
constant step k = dt:

* SBDF1–4: semi-implicit backward differentiation (Wang & Ruuth 2008); same coefficients as the
  C++ ``ImexIntegrator``.
* CNAB1, CNAB2, MCNAB2, CNLF2: Crank–Nicolson-type multistep IMEX (Wang & Ruuth 2008,
  J. Comput. Math. 26, eqs. 2.5 with γ = 1/2, 2.9, 2.10, 2.11), written
  ``sum_j a_j M X^{n+1-j} + sum_j b_j L X^{n+1-j} = sum_{j>=1} c_j F^{n+1-j}``; they keep a
  history of M X, L X and F (``_MXh``, ``_LXh``, ``_Fh``).
* RK111, RK222, RK443 (Ascher, Ruuth & Spiteri 1997), RKSMR (Spalart, Moser & Rogers 1991,
  Appendix), RKGFY (Heun / Crank–Nicolson pair): IMEX Runge–Kutta tableaux (A, H, c), one implementation
  (:meth:`IVPSolver.rk_stages`).

The stacked global system of all Fourier groups is solved with batched C++ bordered banded
solvers, one factorization per LHS (a, b) cached. F: pseudospectral evaluator (NumPy,
dealiased products). The step loop is Python *over steps only*: every step is a fixed number of
vectorized calls (no loop over groups or modes).

Nothing is chosen for the user: scheme, dt and the startup of multistep schemes are
explicit. ``startup="lower_order"`` is the Dedalus convention (SBDF: orders 1..q during the first
q-1 steps, which caps the observed global order of SBDF3/4 at 2; CN family: CNAB1 for the first
step); ``startup="rk443"`` computes the first steps with RK443 substeps so the multistep scheme
keeps its nominal order.

Time-dependent boundary data (``bc_time``): an equation without time derivative (all its rows
have no mass: boundary conditions, constraints) whose right-hand side depends on the time parameter
and not on the unknowns is imposed at the time of each stage. With ``bc_time="stage"`` (the default
``"auto"`` takes it when g'(t) is not available, see below), the rows of these equations in the
right-hand side of a stage (or of a multistep step) are replaced by beta g(t_stage), beta the
coefficient of L in that solve, so L_row X_stage = g(t_stage) exactly and every scheme but RK443
keeps its order (RK443: 2, the stage order of its implicit part).
``bc_time="rk"`` imposes instead the stage values that the scheme's implicit tableau gives
when applied to g'(t), g_i = g(t_n) + dt sum_j H_ij g'(t_n + c_j dt): RK443 reaches about 2.8,
RK222/RKSMR 2 exactly; it needs g'(t) exactly (the boundary right-hand side differentiated by the
IR, :func:`conatus.ir.param_diff.diff_parameter`). The default ``bc_time="auto"`` takes "rk" when
that derivative exists and "stage" otherwise, with the reason in ``explain()`` (multistep steps
impose g(t_{n+1}) in both). ``bc_time="step"`` keeps the Dedalus convention (g carried by F with the
explicit weights; RK111/222/443, RKSMR, CNAB1/2 then drop to about first order), bit for bit. Never
switched silently: the choice and the equations it concerns are printed by ``explain()``; constant
boundary data are identical in both modes (no row is touched).

Modules that handle only some families (adjoint, ensembles, distributed solver, embedded error)
read ``solver.family`` ("sbdf", "cn", "rk") and refuse the others explicitly
(:func:`require_family`): ``solver.order`` is the SBDF order only (0 for every other scheme), so
no CN scheme is ever treated as SBDF.

The scheme catalogue and coefficients are in :mod:`conatus.timestep.schemes`, the checks shared
by every ``run`` in :mod:`conatus.timestep.run_checks`; this module re-exports their names.
"""
from __future__ import annotations

import json
import os
import warnings
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..discretize.conditioning import JUDGED_STEPS, judge_coefficients
from ..discretize.explicit_factors import GridFactors, judge_explicit_factors, unbounded_axes
from ..discretize.plan import Plan, up_to_date
from ..errors import OptionError, did_you_mean, require_cupy
from ..ir import expr as E
from .lincomb import CsrApply, rk_rhs, sbdf_rhs
from .spectral import SpectralError, SpectralEvaluator
from .system import GlobalSystem
from .._deprecation import renames
from .schemes import (  # noqa: F401 (re-export: moved to schemes.py)
    BC_TIMES, CN_SCHEMES, RK_SCHEMES, SBDF_SCHEMES, SCHEMES, STARTUPS, _SCHEME_INFO,
    cn_coefficients, require_family, rk_tableau, sbdf_coefficients, scheme_description,
    scheme_family, setup_scheme,
)
from .run_checks import (  # noqa: F401 (re-export: moved to run_checks.py)
    FINITE_CHECK_EVERY, WHOLE_STEPS_TOL, _OTHER_FORMATS, backend_hint, check_callback,
    check_checkpoint_suffix, check_dt_backend, check_params_unchanged, check_state_finite,
    check_steps, check_substeps, check_time_parameter, finite_cadence, is_whole,
    solver_finite_check,
)

__all__ = ["IVPSolver", "SCHEMES", "SBDF_SCHEMES", "CN_SCHEMES", "RK_SCHEMES", "rk_tableau",
           "sbdf_coefficients", "cn_coefficients", "scheme_family", "scheme_description",
           "setup_scheme", "require_family", "STARTUPS", "BC_TIMES"]

#: Run-time resolution check: at every finite-state check the relative
#: spectral tail of each unknown along each direction (``conatus.resolution``: largest coefficient
#: among the last 10 % of the mode numbers over the largest one) is measured on the coefficients
#: in memory; above RUN_TAIL_TOL (the "under-resolved" verdict of ``resolution_report``,
#: TAIL_MARGINAL) an UnderResolvedWarning is issued once per solver and explain() says it. An
#: unknown whose largest coefficient is below RUN_TAIL_FLOOR times that of an unknown its own equations hold, in the units of
#: the equations, is round-off (a component that stays zero) and is not judged; nor is one near what an implicit solve leaves in it
#: (RUN_SOLVE_ROUNDING), or below the rounding of its own right-hand side. The size of an unknown its equations do not hold is
#: no proof. explain() names every unknown left out.
#: Level of RUN_TAIL_FLOOR (26/12): among coupled unknowns with a tail above RUN_TAIL_TOL, the largest that is only rounding is at
#: 4.7e-16 and the smallest that carries a signal at 1.6e-11; 1e-12 lies between. Limits of that figure: 359 random models
#: (layers at rest, decaying flows, coupled scalars, N at most 96), each run twice to tell rounding from signal, the long flows and
#: all the tests of tests/ivp, where the kind was read from the test. A signal below 1e-12 of an unknown it is tied to is not judged either.
#: The tail is an indicator, not an error bound: near a wall layer the
#: error has been 10 to 120 times the tail (shell; the same measure on Chebyshev),
#: so a Chebyshev or Legendre axis is also judged on its wall tail (conatus.ir.tails.wall_tail: what
#: its last coefficients add up to at a wall), above RUN_WALL_TAIL_TOL.
#: Level: 1e-3 in amplitude (1e-6 in energy, per mode), the
#: SPURIOUS_TAIL_TOL scale; the former 1e-4 warned on the resolved flagship KS run (L = 22,
#: N = 32: tail 1.0e-4 at the top of its 10 % window). A direction whose tail window holds fewer
#: than RUN_TAIL_MIN_MODES coefficients is judged on its last two when it has RUN_TAIL_SHORT_MODES
#: mode numbers or more (as conatus.resolution.SOLVE_TAIL_MIN_MODES; before a polynomial
#: axis with N <= 20 was not judged: a cap on 20 degrees of the sphere was 8 % off, silent);
#: explain() lists the shorter ones, left out.
RUN_TAIL_TOL = 1e-3
RUN_WALL_TAIL_TOL = 1e-3
RUN_TAIL_SHORT_MODES = 8
RUN_TAIL_FLOOR = 1e-12
#: An unknown is round-off when it is at most this factor x the number of steps x what one implicit solve leaves in it by
#: rounding (measured in the run, from the unknowns whose equations hold it while its own do not hold them). Measured 26/12 on an
#: unknown that is exactly zero, coefficients 1e4 to 1e12, 10 to 10000 steps, six geometries, three schemes: what is left grows
#: as the number of steps when nothing damps it, at most 1.75 times one solve per step.
RUN_SOLVE_ROUNDING = 10.0
RUN_TAIL_MIN_MODES = 3
def _equation_rows(host, k: int) -> np.ndarray:
    """Global rows of equation k: ``rows_obj`` of the Cartesian system, else the rows that the
    right-hand-side map of the equation reaches (polar and spherical systems)."""
    if getattr(host, "rows_obj", None) is not None:
        return np.nonzero(np.asarray(host.rows_obj) == k)[0]
    return np.unique(host._rhs_maps[k].tocoo().row)


def check_state_keys(solver, data: Any, where: str) -> None:
    """Refuse initial data that is not a mapping from unknowns of the plan: a dict
    keyed by names, a key of another problem or a plain state vector were ignored and the state
    started from zero."""
    from ..errors import InputTypeError
    names = ", ".join(v.name for v in solver.system.variables)
    if not isinstance(data, Mapping):
        raise InputTypeError(f"{where}({type(data).__name__}): the data are a mapping "
                             "{unknown: data}", why="a state vector or a sequence has no names: "
                             "it would be ignored and the state would start from zero",
                             fix=f"{where}({{u: lambda x: ...}}) with the Field objects of the "
                                 f"problem ({names}); a global state vector is assigned with "
                                 "solver.X = vector")
    V = set(solver.system.variables)
    bad = [k for k in data if not (isinstance(k, E.Expr) and k in V)]
    if bad:
        shown = ", ".join(repr(k) if isinstance(k, str) else getattr(k, "name", repr(k)) for k in bad)
        raise InputTypeError(f"{where}: {shown} is not an unknown of this solver's problem",
                             why="data for a key that is not one of its Field objects would be "
                                 "ignored (the unknown would start from zero)",
                             fix=f"key the data by the Field objects of the problem: {names}"
                                 + (" (names are accepted by the high-level sim.initial(u=...))"
                                    if any(isinstance(k, str) for k in bad) else ""))


def _check_version(meta: dict, path: Any) -> None:
    """Warn when a checkpoint was written by another Conatus version, or by one that did not
    record it (before 0.3.1). The identity and the numerics are compared anyway; the warning says
    that a bit-for-bit continuation across versions is not promised."""
    from .. import __version__
    from ..io._identity import CheckpointWarning
    was = meta.get("conatus_version")
    if was == str(__version__):
        return
    import warnings
    warnings.warn(
        f"load_checkpoint: {path} was written by "
        + (f"Conatus {was}" if was else "a Conatus version that did not record itself (before 0.3.1)")
        + f"; this is Conatus {__version__}. The model, parameters and numerics were compared; "
          "the continuation is exact only if the two versions compute the step identically "
          "(see the CHANGELOG between them).", CheckpointWarning, stacklevel=4)


def _discretization_options(plan: Any) -> dict:
    """The options of ``plan`` that change its matrices without changing the equations: the
    declared NCC truncation and the assembly method. ``ncc_tail_tol`` is a refusal threshold
    (an accepted plan has the same matrices) and is not recorded."""
    cutoff = getattr(plan, "ncc_cutoff", None)
    return {"ncc_cutoff": None if cutoff is None else float(cutoff),
            "assembly": str(getattr(plan, "assembly", "direct"))}


#: given data that move are judged at this many times of a run, or every so many steps when the end is not known (step())
SOURCE_TIMES, SOURCE_EVERY = 33, 100


class IVPSolver:
    """Constant-step IMEX solver of a discretized IVP (see module docstring)."""

    # run_graph of a time-dependent F: rows of time factors built per block of this many steps
    _GRAPH_TABLE_ROWS = 1024

    _history_origin = 0            # iteration at which the multistep history started

    def __init__(self, plan: Plan, scheme: str, dt: float, *, reduced: bool | None = None,
                 ordering: str = "interleaved", startup: str = "lower_order",
                 startup_substeps: int = 2, time_parameter: str | None = None,
                 backend: str = "cpu", f_backend: str = "evaluator",
                 complexify: bool = False, decouple: bool = False, bc_time: str = "auto",
                 check_finite: bool | int = True, start: str = "auto") -> None:
        setup_scheme(self, scheme, startup, where=f"IVPSolver(plan, {scheme!r}, ...)",
                     bc_time=bc_time, start=start)
        self._finite_every = finite_cadence(check_finite, f"IVPSolver(plan, {scheme!r}, ...)")
        check_dt_backend(dt, backend, f"IVPSolver(plan, {scheme!r}, ...)")
        # a user function changed since the discretization: a new plan (another solver keeps its own)
        self.plan = plan = up_to_date(plan)
        self._params0 = dict(plan.params)   # matrices built with these (check_params_unchanged)
        self.scheme, self.dt = scheme, float(dt)
        # implicit cross(W, u) with a constant W (Coriolis in a box): stable at any dt, but
        # its waves (frequency <= |W|) are damped by the implicit stages when |W| dt > 1
        from ..discretize.compiler import implicit_rotation_rate
        pb = getattr(plan, "problem", None)
        self._rotation = None if pb is None else implicit_rotation_rate(pb, getattr(plan, "params", {}))
        self._rotation_warned = False
        self._check_rotation_step()
        self.startup = startup
        self.startup_substeps = check_substeps(startup_substeps, f"IVPSolver(plan, {scheme!r}, ...)")
        check_time_parameter(plan, time_parameter, f"IVPSolver(plan, {scheme!r}, ...)")
        self.time_parameter = time_parameter
        self.backend = backend
        # complexify=True: RealFourier (cos, -sin) pairs solved as complex half-size systems (
        # with >= 2 RealFourier directions, one complex system per mode exp(i(kx x +- kz z)));
        # decouple=True: block-diagonal groups split into their components (both exact, opt-in)
        host = GlobalSystem(plan, reduced=reduced, ordering=ordering, complexify=complexify,
                            decouple=decouple)
        judge_coefficients(plan, host.reduced, 1 / (JUDGED_STEPS * self.dt))
        if backend == "cuda":
            cupy = require_cupy("IVPSolver(..., backend='cuda')")
            from .device import DeviceSystem
            self.xp = cupy
            self.system = DeviceSystem(host)
        else:
            self.xp = np
            self.system = host
        self.evaluator = SpectralEvaluator(plan.domain, xp=None if backend == "cpu" else self.xp)
        if f_backend not in ("evaluator", "fused"):
            raise OptionError(f"IVPSolver: f_backend={f_backend!r}",
                              why="the evaluator of F is an explicit choice",
                              fix="f_backend='evaluator' (the reference) or 'fused' (compiled "
                                  "kernels, same numbers)" + did_you_mean(str(f_backend),
                                                                          ("evaluator", "fused")))
        self.f_backend = f_backend
        self.X = self.xp.zeros(self.system.n, dtype=self.system.dtype)
        self.t = 0.0
        self.iteration = 0
        self._MXh: deque = deque()
        self._Fh: deque = deque()
        self.n_F = 0
        self._ncc = {f: self._grid_to_coeffs(f, g) for f, g in plan._ncc_data.items()}
        pb = plan.problem
        self._rhs_exprs = [None if eq.rhs.is_zero() else eq.rhs for eq in pb.equations]
        if unbounded_axes(plan.domain):
            self.evaluator.factors = GridFactors(plan, self.evaluator, self._rhs_exprs)
            self._sources_move = judge_explicit_factors(plan, self._rhs_exprs, every=f_backend == "fused", time=time_parameter, dt=self.dt)
        self._rhs_vars = frozenset(f.name for e in self._rhs_exprs if e is not None
                                   for f in e.free_fields())
        self._fused, self._fused_note = None, ""
        if f_backend == "fused":
            if time_parameter:
                raise OptionError("f_backend='fused' freezes the parameters: a time-dependent "
                                  "right-hand side (time_parameter) is refused",
                                  fix="f_backend='evaluator' (the reference evaluator of F, which "
                                      "sets the time at every stage)", doc="docs/site/guide/timesteppers.md")
            from .fused import FusedRHS
            # In a reflection subspace, F is evaluated parity-reduced along the first reflected
            # RealFourier axis (half the transforms' columns, half-grid products). Same numbers;
            # if the RHS does not allow it, the reason is kept and shown by explain().
            refl, self._fused_note = self._fused_reflection(plan, pb), ""
            kw = dict(xp=None if backend == "cpu" else self.xp, dtype=self.system.dtype)
            try:
                self._fused = FusedRHS(plan.domain, pb.equations, self._rhs_exprs, dict(plan.params),
                                       reflection=refl, symmetry=pb.symmetry if refl else None, **kw)
            except SpectralError as err:
                if refl is None:
                    raise
                self._fused_note = f"parity reduction not used ({err}); full-space fused F"
                self._fused = FusedRHS(plan.domain, pb.equations, self._rhs_exprs, dict(plan.params), **kw)
        # GPU, 2D RealFourier x Chebyshev: the whole stacked F in ~10 kernels (same algorithms)
        self._fc2d, self._fc2d_note, self._fc2d_fused = None, "", None
        if self._fused is not None and backend == "cuda":
            self._build_fc2d()

    def _build_fc2d(self) -> None:
        from .fc2d import FourierChebyshev2DRHS
        from .fused import FusedRHS
        fused, self._fc2d_note = self._fused, ""
        if getattr(fused, "reflection", None) is not None:
            # In a reflection subspace the parity-reduced evaluator (half-grid products, ~80
            # kernels) was slower on the GPU than the 2D pipeline on the full grid (512:
            # A100 256x64 RK443 1.71 against 1.06 ms/step in the full space, run
            #). The pipeline reads only the subspace's coefficients
            # (the others are zero) and writes only its rows: the same products on the same
            # dealiased grid, so the same F to rounding; the reduced evaluator stays the fallback.
            pb = self.plan.problem
            try:
                fused = FusedRHS(self.plan.domain, pb.equations, self._rhs_exprs, dict(self.plan.params),
                                 xp=self.xp, dtype=self.system.dtype)
            except SpectralError as err:
                self._fc2d, self._fc2d_fused = None, None
                self._fc2d_note = f"2D pipeline not used: full-grid RHS not available ({err})"
                return
        why = FourierChebyshev2DRHS.reason(fused, self.system)
        if why is not None:
            self._fc2d, self._fc2d_fused = None, None
            self._fc2d_note = f"2D pipeline not used: {why}"
            return
        ev, pb = self.evaluator, self.plan.problem
        const = [ev._embed(ev.evaluate(e, {}, dict(self.plan.params)), eq.lhs.rank, shape)
                 if e is not None and not e.free_fields() else None
                 for e, shape, eq in zip(self._rhs_exprs, self.system.eq_shapes, pb.equations, strict=True)]
        const = [None if c is None else self.xp.asnumpy(c) if hasattr(c, "device") else c
                 for c in const]
        self._fc2d = FourierChebyshev2DRHS(fused, self.system, self.system.host.gather_rhs(const))
        self._fc2d_fused = fused
        if fused is not self._fused:
            self._fc2d_note = ("2D pipeline on the full grid, restricted to the symmetry subspace "
                               "(faster on the GPU than the parity-reduced evaluator)")

    def _fused_reflection(self, plan: Plan, pb):
        """First declared reflection along a RealFourier axis, if the system is reduced."""
        if not getattr(self.system, "reduced", False) or pb.symmetry is None:
            return None
        from ..ir.bases import RealFourier
        for R in pb.symmetry.generators:
            bx = plan.domain.basis(R.coord)
            if isinstance(bx, RealFourier):
                return R
        return None

    # ------------------------------------------------------------------ state
    def _grid_to_coeffs(self, f: E.Field, g: np.ndarray) -> np.ndarray:
        c = self.plan._to_coeffs(np.asarray(g), f.domain, f.rank)
        return c if self.backend == "cpu" else self.xp.asarray(c)

    def set_state(self, data: Mapping[E.Field, Any], t: float = 0.0) -> None:
        """Initial condition: FieldData (explicit layout) or callables of the coordinate grids.
        Variables not given start at zero. Resets the multistep history."""
        check_state_keys(self, data, "IVPSolver.set_state")
        coeffs = []
        for v, shape in zip(self.system.variables, self.system.var_shapes, strict=True):
            if v in data:
                g = self.plan._as_grid(v, data[v])
                coeffs.append(self._grid_to_coeffs(v, g))
            else:
                coeffs.append(np.zeros(shape))
        self.X = self.system.gather_state(coeffs)
        self._restart_path = None                   # a new initial state: not a continuation
        self._restart_changes = []
        self.t, self.iteration = float(t), 0
        self._t_origin, self._it_origin = float(t), 0
        self._history_origin = 0                    # see _steps_since_history
        self._t_initial = float(t)                  # start time of the chain (checkpoints)
        self._reset_history()
        self._new_start()
        self._last_X = None

    def _note_rebound(self) -> None:
        """A state array bound by the caller (``solver.X = ...``) since the last step is a new
        initial state for the rules of timestep/algebraic.py, as ``set_state`` makes it: the start
        rule runs again and the multipliers' previous step mean is dropped (first order on the
        next step, as after ``initial()``). Before, the extrapolation was silently
        skipped while the CN history kept the old multipliers: lagged taus and pressure (2e-4 at
        step 100). Changes made in place (``solver.X += ...``) are a continuation. The
        multistep history of M X, L X and F is kept, as in 0.5.0 (``set_state`` resets it)."""
        last = self.__dict__.get("_last_X")
        if last is None or last is self.X:
            return
        self._new_start()
        self._last_X = None

    def _new_start(self) -> None:
        """A new initial state: the algebraic unknowns are computed at the first step and the
        multipliers' previous step mean is forgotten (timestep/algebraic.py, rules 2 and 3)."""
        self._start_pending = True
        self._start_damp = 0
        self._start_note = ""
        self._mult_prev = None
        self._tail_t_start = self.t     # the run-time check reads the time since the state was set,
        self._tail_it_start = self.iteration    # and counts the steps made since then (the step may change)

    def _reset_history(self) -> None:
        """Forget the multistep history (M X, L X, F of the previous steps)."""
        self._MXh.clear()
        self._Fh.clear()
        self._LXh.clear()

    def coeffs(self, name: str) -> np.ndarray:
        """Coefficient array of variable ``name`` (host array, the plan's layout)."""
        k = [v.name for v in self.system.variables].index(name)
        c = self.system.scatter(self.X)[k]
        return c if self.backend == "cpu" else self.xp.asnumpy(c)

    def grid(self, name: str) -> np.ndarray:
        """Values of variable ``name`` on its (non-dealiased) grid."""
        return self.plan.to_grid(name, self.coeffs(name))

    # ------------------------------------------------------------------ F
    def F(self, X: np.ndarray, t: float) -> np.ndarray:
        """Stacked explicit right-hand side F(X, t) (pseudospectral, dealiased products)."""
        self.n_F += 1
        if self._fc2d is not None:
            # 2D pipeline: reads the stacked X directly. Checked before the per-variable scatter
            # below, which it does not use (it cost three kernels per variable and per F, also
            # inside the captured graph). In a reflection subspace the pipeline has its own
            # full-grid FusedRHS (_fc2d_fused); both are kept in step with the parameters.
            params = dict(self.plan.params)              # fused F refuses time_parameter
            fz = self._fc2d_fused
            src = fz._src
            fz.check_params(params)
            if fz._src is not src:                       # parameters changed: recompiled
                if self._fused is not fz:
                    self._fused.check_params(params)
                self._build_fc2d()
            if self._fc2d is not None:
                return self._fc2d.evaluate(X)
        data = dict(self._ncc)
        # only the unknowns that appear in a right-hand side are expanded to coefficient arrays
        data.update((v, c) for v, c in zip(self.system.variables,
                                           self.system.scatter(X, only=self._rhs_vars), strict=True) if c is not None)
        params = dict(self.plan.params)
        if self.time_parameter:
            params[self.time_parameter] = t
        out = []
        ev = self.evaluator
        if self._fused is not None:
            self._fused.check_params(params)
            for c, e, shape, eq in zip(self._fused.evaluate(data), self._rhs_exprs,
                                       self.system.eq_shapes, self.plan.problem.equations, strict=True):
                if c is None and e is not None:       # constant RHS (BCs, gauges): evaluator
                    c = ev.evaluate(e, data, params)
                out.append(None if c is None else ev._embed(c, eq.lhs.rank, shape))
            return self.system.gather_rhs(out)
        # one shared cache of sub-expressions and grids for all the equations (bit for bit the
        # per-equation results)
        for c, shape, eq in zip(ev.evaluate_many(self._rhs_exprs, data, params), self.system.eq_shapes,
                                self.plan.problem.equations, strict=True):
            out.append(None if c is None else ev._embed(c, eq.lhs.rank, shape))
        return self.system.gather_rhs(out)

    # ------------------------------------------------------------------ steps
    def _solve_state(self, a: float, b: float, rhs):
        """(a M + b L) X = rhs for a new state of the step, then the declared projection of the
        m = 0 coefficients onto real fields on curvilinear plans (timestep/real_projection.py;
        ``_m0proj`` is None elsewhere: the plain solve, same bits). The single place where a
        step's solve output is projected: RK stages, SBDF/CN steps, their CUDA graphs, the
        FlowMap replay and the tangent/adjoint (adjoint/flowmap.py) go through it."""
        x = self.system.solve(a, b, rhs)
        proj = getattr(self, "_m0proj", None)
        return x if proj is None else proj.apply(x)

    def _sbdf_step(self, q_max: int) -> None:
        sysm, dt = self.system, self.dt
        self._MXh.appendleft(sysm.M @ self.X)
        self._Fh.appendleft(self.F(self.X, self.t))
        while len(self._MXh) > self.order:
            self._MXh.pop()
            self._Fh.pop()
        q = min(q_max, len(self._MXh))
        a, c = sbdf_coefficients(q)
        rhs = sbdf_rhs(self.xp, sysm.n, sysm.dtype,
                       [(c[j], self._Fh[j - 1], a[j] / dt, self._MXh[j - 1]) for j in range(1, q + 1)])
        rhs = self.impose_bc(rhs, self.t + dt, 1.0)
        self.X = self._solve_state(a[0] / dt, 1.0, rhs)

    # ------------------------------------------------------------------ boundary data
    def _bc_data(self):
        """(equations, host rows, device rows) of the time-dependent boundary data, or None
        (cached).

        An equation qualifies when all its rows have no mass (no time derivative: a boundary
        condition or a constraint) and its right-hand side depends on the time parameter and on
        no unknown. A time-dependent algebraic right-hand side that also depends on the unknowns
        cannot be imposed at a stage time before the stage is known: refused with
        bc_time='auto', 'rk' or 'stage' by :meth:`_bc_resolve` (fix: bc_time='step')."""
        if "_bcd_cache" in self.__dict__:
            return self._bcd_cache
        self._bcd_cache = None
        tp = self.time_parameter
        if not tp:
            return None
        host = getattr(self.system, "host", self.system)
        M = abs(host.M).tocsr()
        has_mass = np.asarray(M.sum(axis=1)).ravel() > 0
        V = set(self.system.variables)
        eqs, mixed, rows = [], [], []
        exprs = [None if eq.rhs.is_zero() else eq.rhs for eq in self.plan.problem.equations]
        for k, e in enumerate(exprs):
            if e is None or tp not in {p.name for p in e.free_parameters()}:
                continue
            r = _equation_rows(host, k)
            if r.size == 0 or has_mass[r].any():
                continue                     # evolution equation: F at the stage times as usual
            if set(e.free_fields()) & V:
                mixed.append(k)
                continue
            eqs.append(k)
            rows.append(r)
        self._bc_mixed = mixed               # refused in the stage modes (_bc_resolve)
        if eqs:
            r = np.sort(np.concatenate(rows))
            self._bcd_cache = (tuple(eqs), r, self.xp.asarray(r))
        return self._bcd_cache

    def _data_rhs_eq(self, k: int, params: dict, e=None):
        """Coefficients of the (state-independent) right-hand side of equation k (or of the
        expression ``e`` in its place: its time derivative), laid out for gather_rhs (the
        evaluator path of :meth:`F`)."""
        ev, eq = self.evaluator, self.plan.problem.equations[k]
        e = self._rhs_exprs[k] if e is None else e
        return ev._embed(ev.evaluate(e, dict(self._ncc), params), eq.lhs.rank,
                         self.system.eq_shapes[k])

    def _data_rhs(self, t: float, deriv: bool = False):
        """Global right-hand-side vector holding only the time-dependent boundary data at t
        (``deriv``: their exact time derivative g'(t), bc_time='rk')."""
        eqs = self._bc_data()[0]
        params = dict(self.plan.params)
        params[self.time_parameter] = t
        dex = self._bc_resolve()[2] if deriv else {}
        out = [None if k not in eqs or (deriv and dex[k] is None)
               else self._data_rhs_eq(k, params, dex.get(k))
               for k in range(len(self.plan.problem.equations))]
        return self.system.gather_rhs(out)

    # The derivative path of _data_rhs exists for every solver that evaluates the boundary data
    # equation by equation; a subclass that cannot sets the reason here (bc_time='rk' refused,
    # 'auto' falls back to 'stage' and says why).
    _bc_rk_unsupported: str | None = None

    def _bc_resolve(self):
        """(mode, reason, {equation: d g/dt or None}) of the time-dependent boundary data,
        cached. mode: 'rk', 'stage' or 'step' (what is done); reason: why 'auto' gave this mode
        ('' when it is what was asked)."""
        if "_bc_resolved" in self.__dict__:
            return self._bc_resolved
        req = getattr(self, "_bc_request", "auto")
        bcd = self._bc_data() if (self.time_parameter and req != "step") else None
        mixed = getattr(self, "_bc_mixed", []) if req != "step" else []
        if mixed:
            raise OptionError(
                f"equation(s) {mixed} without time derivative have a right-hand side that depends "
                f"on both {self.time_parameter} and the unknowns: it cannot be imposed at the stage times",
                where=f"IVPSolver(..., bc_time={self._bc_request!r})",
                why="time-dependent boundary data are imposed at every stage time by default; a "
                    "value that depends on the unknowns of the stage is not known before it",
                fix="bc_time='step' (the Dedalus convention: carried by F with the explicit weights; "
                    "about first order with RK111/222/443, RKSMR, CNAB1/2)")
        if req in ("stage", "step"):
            res = (req, "", {})
        elif bcd is None:                   # nothing to impose: the request stands, no-op
            res = ("rk", "", {})
        else:
            from ..ir.param_diff import ParameterDerivativeError, diff_parameter
            why, dex = self._bc_rk_unsupported, {}
            if why is None:
                for k in bcd[0]:
                    try:
                        d = diff_parameter(self._rhs_exprs[k], self.time_parameter)
                    except ParameterDerivativeError as err:
                        why = f"no exact time derivative of the right-hand side of equation {k} ({err})"
                        break
                    dex[k] = None if d.is_zero() else d
            if why is None:
                res = ("rk", "", dex)
            elif req == "rk":
                raise OptionError(
                    f"bc_time='rk': {why}", where="IVPSolver(..., bc_time='rk')",
                    why="the stage values of the boundary data are the scheme applied to g'(t), "
                        "which must be exact (it is never approximated by differences)",
                    fix="bc_time='stage' (g at every stage time; RK443 then order 2) or write the "
                        "boundary value as an expression of the time parameter (sin(t), t**2, ...)")
            else:
                res = ("stage", why, {})
        self._bc_resolved = res
        return res

    @property
    def bc_time(self) -> str:
        """Convention actually used for time-dependent boundary data: 'rk', 'stage' or 'step'
        (``bc_time='auto'`` resolved; the reason of a fallback is in ``explain()``)."""
        return self._bc_resolve()[0]

    def _td_rows(self):
        """Device rows of the time-dependent boundary data imposed at stage times, or None (no
        such data, or bc_time='step')."""
        if getattr(self, "_bc_request", "auto") == "step" or self.bc_time == "step":
            return None
        bcd = self._bc_data()
        return None if bcd is None else bcd[2]

    def bc_rows(self):
        """Device rows whose right-hand side :meth:`impose_bc` sets from data that do not depend
        on the state, or None: the constant algebraic rows (timestep/algebraic.py, rule 1) and
        the rows of time-dependent boundary data imposed at stage times. FlowMap zeroes the same
        rows in the tangent and the adjoint."""
        if "_bc_rows_cache" in self.__dict__:
            return self._bc_rows_cache
        from . import algebraic
        parts = [r for r in (algebraic.info(self)["rows"],) if r is not None]
        td = self._td_rows()
        if td is not None:
            parts.append(self._bc_data()[1])
        rows = None if not parts else self.xp.asarray(np.unique(np.concatenate(parts)))
        self._bc_rows_cache = rows
        return rows

    def impose_bc(self, rhs, t: float, beta: float, G=None):
        """The rows of the time-dependent boundary data of a solve (a M + beta L) X = rhs
        replaced by beta g(t), so that L_row X = g(t) at the time t of the state computed
        (``G``: the boundary values to impose instead, a global vector -- bc_time='rk'). No-op
        (same array, same bits) without such data or with bc_time='step'.

        The constant algebraic rows (boundary conditions, constraints, gauges whose right-hand
        side depends neither on the state nor on time) are set to ``beta g`` first, in every
        mode (timestep/algebraic.py, rule 1)."""
        from . import algebraic
        rhs = algebraic.impose(self, rhs, beta)
        rows = self._td_rows()
        if rows is None:
            return rhs
        if G is None:
            G = self._data_rhs(t)
        rhs[rows] = beta * G[rows]
        return rhs

    def _bc_stage_values(self, t: float, dt: float, H, c):
        """bc_time='rk': function i -> global vector G_i = g(t) + dt sum_{j<=i} H_ij
        g'(t + c_j dt), the boundary values of stage i of one RK step from t (the scheme's
        implicit tableau applied to g'); None in the other modes. g' is evaluated once per
        abscissa c_j that is used."""
        if self.bc_time != "rk" or self._td_rows() is None:
            return None
        g0 = self._data_rhs(t)
        dg: dict = {}

        def G(i: int):
            out = g0.copy()
            for j in range(i + 1):
                if H[i][j] != 0:
                    if j not in dg:
                        dg[j] = self._data_rhs(t + c[j] * dt, deriv=True)
                    out += (dt * H[i][j]) * dg[j]
            return out
        return G

    def _bc_text(self) -> str:
        """explain() lines on time-dependent boundary data, algebraic rows and multipliers ('' when
        there are none)."""
        from . import algebraic
        return self._f_time_text() + self._bc_text_td() + algebraic.text(self)

    def _f_time_text(self) -> str:
        """explain() line on coefficients and sources of F that depend on the time parameter
        (inspiration survey 09/12: a base flow U(y, t) frozen over the stages of a Runge-Kutta
        step costs the scheme its order; here F is evaluated at each stage's own time)."""
        tp = self.time_parameter
        if not tp or not hasattr(self, "_rhs_exprs"):
            return ""
        bcd = self._bc_data()
        bc_eqs = set(bcd[0]) if bcd is not None else set()
        eqs = [str(k) for k, e in enumerate(self._rhs_exprs)
               if e is not None and k not in bc_eqs
               and tp in {p.name for p in e.free_parameters()}]
        if not eqs:
            return ""
        when = ("at each stage time t_n + c_i dt (RK stages; the RK443 start-up substeps too)"
                if getattr(self, "family", "rk") == "rk" and not self.order else
                "at the time of each level, F(X_j, t_j) for every history level t_j (the RK443 "
                "start-up substeps at their stage times)")
        return (f"\n  time-dependent coefficients and sources in F (equation(s) {', '.join(eqs)}, "
                f"{tp}): evaluated {when}, never frozen at the step's start; the scheme keeps its "
                "order on smooth data (stiff forcing may reduce RK orders, see the guide)")

    #: schemes whose wall flux dz(u), with time-dependent Dirichlet data at that wall, was measured
    #: below their order, down to about 1.5 (tests/tier0/test_d04_scheme_orders.py): the order
    #: reduction of the stage values. It depends on the problem (2.5 with RK443 on another one)
    _WALL_FLUX_REDUCED = ("RK222", "RK443", "RKSMR")

    def _bc_text_td(self) -> str:
        """explain() line on time-dependent boundary data ('' when there are none)."""
        req = getattr(self, "_bc_request", "auto")
        bcd = self._bc_data() if self.time_parameter else None
        if bcd is None:
            return ("" if req != "step" else
                    "\n  boundary data: bc_time='step' (no time-dependent boundary data here)")
        eqs = ", ".join(str(k) for k in bcd[0])
        head = (f"\n  boundary data: right-hand sides of equation(s) {eqs} depend on "
                f"{self.time_parameter} (no time derivative): ")
        mode, why, _ = self._bc_resolve()
        multistep = self.family != "rk"
        if mode == "rk":
            return (head + "stage values from the scheme's implicit tableau applied to the exact "
                    f"d/d{self.time_parameter} of the data (bc_time='rk'"
                    + (", default 'auto'" if req == "auto" else "") + "; RK443 about order 2.8, "
                    "the others their nominal order"
                    + (f"; with {self.scheme} a derivative at such a wall (a flux dz(u)) can be of "
                       "lower order, about 1.5 on some problems"
                       if self.scheme in self._WALL_FLUX_REDUCED else "")
                    + ("; multistep steps impose g(t_n+1), the RK startup substeps the RK values"
                       if multistep else "")
                    + "); bc_time='stage' imposes g at every stage time, bc_time='step' gives "
                      "the Dedalus convention")
        if mode == "stage":
            return (head + "imposed at every stage time (bc_time='stage'"
                    + (f", 'auto' fallback: {why}" if why else "")
                    + "; nominal order except RK443: 2); bc_time='step' gives the Dedalus "
                      "convention (carried by F with the explicit weights)")
        return (head + "carried by F with the explicit weights, the Dedalus "
                "convention (bc_time='step'); RK111/222/443, RKSMR, CNAB1/2 are then about first "
                "order in time; bc_time='auto' imposes them at the stage times")

    def _push_cn_history(self) -> None:
        """Record M X^n, L X^n, F(X^n, t^n) at the front of the CN history (s levels kept)."""
        sysm = self.system
        self._MXh.appendleft(sysm.M @ self.X)
        self._LXh.appendleft(sysm.L @ self.X)
        self._Fh.appendleft(self.F(self.X, self.t))
        from . import algebraic
        mc = algebraic.info(self)["mult_cols"]
        ph = self.__dict__.setdefault("_Pmh", deque())
        if mc is not None:
            ph.appendleft(self.X[mc].copy())          # the multipliers as stored (rule 3)
        while len(self._MXh) > self._nhist:
            self._MXh.pop()
            self._LXh.pop()
            self._Fh.pop()
        while len(ph) > len(self._MXh):
            ph.pop()

    def _cn_coefficients_now(self, nhist: int):
        """Coefficients of this step: the scheme's once the history is full, CNAB1 before
        (startup='lower_order', the Dedalus convention; declared in explain())."""
        return self._cn if nhist >= self._nhist else cn_coefficients("CNAB1")

    def _cn_rhs(self, coefs, MXh, LXh, Fh):
        """sum_{j>=1} (c_j F_j - (a_j/dt) M X_j - b_j L X_j), accumulated from zero in that order
        (zero coefficients skipped); one kernel for real float64 states on the GPU."""
        a, b, c = coefs
        dt, sysm = self.dt, self.system
        terms = []
        for j in range(1, len(a)):
            if c[j] != 0:
                terms.append(("+", c[j], Fh[j - 1]))
            if a[j] != 0:
                terms.append(("-", a[j] / dt, MXh[j - 1]))
            if b[j] != 0:
                terms.append(("-", b[j], LXh[j - 1]))
        return rk_rhs(self.xp, self.xp.zeros(sysm.n, dtype=sysm.dtype), terms)

    def _cn_step(self) -> None:
        """One CN-family multistep step (Wang & Ruuth 2008):
        (a_0/dt M + b_0 L) X^{n+1} = sum_{j>=1} c_j F^{n+1-j} - (a_j/dt) M X^{n+1-j} - b_j L X^{n+1-j}."""
        self._push_cn_history()
        coefs = self._cn_coefficients_now(len(self._MXh))
        rhs = self._cn_rhs(coefs, self._MXh, self._LXh, self._Fh)
        rhs = self.impose_bc(rhs, self.t + self.dt, coefs[1][0])
        Xn = self._solve_state(coefs[0][0] / self.dt, coefs[1][0], rhs)
        from . import algebraic
        if algebraic.active(self):
            # rule 3: the multiplier mean sum_j b_j p_j (b_0 on the new solve, b_j on the states
            # of the history, as stored) extrapolated to t_n+1
            b, ph = coefs[1], self._Pmh
            need = [j for j in range(1, len(b)) if b[j] != 0]
            if all(j - 1 < len(ph) and ph[j - 1] is not None for j in need):
                P = b[0] * Xn[algebraic.info(self)["mult_cols"]]
                for j in need:
                    P = P + b[j] * ph[j - 1]
                algebraic.finish(self, Xn, P, algebraic.theta_cn(b), self.t + self.dt, self.dt)
            else:          # multipliers of a history level not known (restart): as solved
                self._mult_order = 0
        self.X = Xn

    def _rk_step(self, X0: np.ndarray, t: float, dt: float, tableau) -> np.ndarray:
        return self.rk_stages(X0, t, dt, tableau)[-1]

    def _rk_substeps(self, h: float, n: int, tableau=None) -> np.ndarray:
        """``n`` Runge--Kutta substeps of size ``h`` from the state (RK443 when no tableau: the
        start-up of the CN family), the multipliers of the last one at its end time
        (timestep/algebraic.py, rule 3)."""
        from . import algebraic
        tab = rk_tableau("RK443") if tableau is None else tableau
        X, t = self.X, self.t
        act = algebraic.active(self)
        for i in range(n):
            st = self.rk_stages(X, t, h, tab)
            X = st[-1]
            if act and i == n - 1:
                A, H, c = tab
                th = algebraic.theta_rk(H, c)
                if th != 0:
                    algebraic.finish(self, X, algebraic.rk_mean(self, st, H), th, t + h, h,
                                     span=h * n)
            t += h
        return X

    @renames("conatus.timestep.integrator:IVPSolver.rk_stages")
    def rk_stages(self, x0: np.ndarray, t: float, dt: float, tableau=None, F=None) -> list:
        """Stage states [X_0, X_1, ..., X_s] of one IMEX Runge–Kutta step (X_s = next state).
        The single implementation of the RK arithmetic: :meth:`step` and the adjoint
        (``conatus.adjoint.FlowMap``) both use it, so tangent/adjoint replay exactly the forward
        stages. ``F``: optional replacement of :meth:`F` with the same signature (X, t)."""
        if tableau is None and self._rk is None:
            raise OptionError(f"rk_stages: scheme {self.scheme} is multistep, it has no Runge–Kutta "
                              "stages (no one-step map)",
                              fix=f"use an IMEX Runge–Kutta scheme ({', '.join(RK_SCHEMES)}), or "
                                  "pass a tableau explicitly")
        A, H, c = tableau if tableau is not None else self._rk
        Fn = self.F if F is None else F
        s = len(c) - 1
        sysm = self.system
        X = [x0]
        Fs: list = [None] * (s + 1)
        LX: list = [None] * (s + 1)
        # GPU: M x0 and L X_k are applied inside the right-hand-side kernel (lincomb.CsrApply)
        dev = self.backend == "cuda"
        MX0 = CsrApply(sysm.M, x0) if dev else sysm.M @ x0
        bcv = self._bc_stage_values(t, dt, H, c)   # (None unless bc_time='rk' with data)
        for i in range(1, s + 1):
            j = i - 1
            if any(A[m][j] != 0 for m in range(j + 1, s + 1)):
                Fs[j] = Fn(X[j], t + c[j] * dt)
            if any(H[m][j] != 0 for m in range(j + 1, s + 1)):
                LX[j] = CsrApply(sysm.L, X[j]) if dev else sysm.L @ X[j]
            terms = []
            for k in range(i):
                if A[i][k] != 0:
                    terms.append(("+", dt * A[i][k], Fs[k]))
                if H[i][k] != 0:
                    terms.append(("-", dt * H[i][k], LX[k]))
            rhs = rk_rhs(self.xp, MX0, terms)      # same roundings, one kernel on the GPU
            rhs = self.impose_bc(rhs, t + c[i] * dt, dt * H[i][i],   # (no-op if none)
                                 None if bcv is None else bcv(i))     # bc_time='rk'
            X.append(self._solve_state(1.0, dt * H[i][i], rhs))
        return X

    def step(self) -> None:
        """One step of the declared scheme (start-up steps of a multistep scheme included)."""
        check_params_unchanged(self, "IVPSolver.step")
        from . import algebraic
        if self._sources_move and self.iteration % SOURCE_EVERY == 0:
            self._judge_sources(1, refuse=False)
        self._note_rebound()
        algebraic.start(self)                         # rule 2 (first step after set_state)
        if self.__dict__.get("_start_damp", 0):
            self._start_damp -= 1
            self._damped_first_step()
        elif self.order:
            need_startup = self.startup == "rk443" and self._steps_since_history() < self.order - 1
            if need_startup:
                # record history at the current state, then advance with RK443 substeps
                self._MXh.appendleft(self.system.M @ self.X)
                self._Fh.appendleft(self.F(self.X, self.t))
                self.X = self._rk_substeps(self.dt / self.startup_substeps, self.startup_substeps)
            else:
                self._sbdf_step(self.order)
        elif self.family == "cn":
            if self.startup == "rk443" and self._steps_since_history() < self._nhist - 1:
                # record the history at the current state, then advance with RK443 substeps
                self._push_cn_history()
                self.X = self._rk_substeps(self.dt / self.startup_substeps, self.startup_substeps)
            else:
                self._cn_step()
        else:
            self.X = self._rk_substeps(self.dt, 1, self._rk)
        self.iteration += 1
        algebraic.commit(self)
        self._last_X = self.X                         # the array this step left (_note_rebound)
        self.t = self._t0 + (self.iteration - self._it0) * self.dt   # no accumulated round-off
        if self._fused is not None and self.backend == "cuda":
            self._fused.check_real_projection()       # device-accumulated check (CPU: immediate)

    @property
    def _t0(self) -> float:
        return getattr(self, "_t_origin", 0.0)

    @property
    def _it0(self) -> int:
        return getattr(self, "_it_origin", 0)

    def _restart_clock(self, t: float) -> None:
        """A run from a given state at time ``t`` (FlowMap, travelling-wave maps): iteration 0,
        time and iteration origins at this start, and the multistep history started here, so the
        start-up (RK443 substeps or lower order) is the one of a fresh solver even after a restart
        that discarded a history (GL2: an origin left at the restart's iteration ran the start-up
        on every step of the map while its tangent and adjoint did not). The history itself is
        cleared by the caller."""
        self.t, self.iteration = float(t), 0
        self._t_origin, self._it_origin = float(t), 0
        self._history_origin = 0

    def _damped_first_step(self) -> None:
        """One of the first ``DAMP_STEPS`` steps from a given state that violates the algebraic
        rows, for a scheme whose implicit part does not annihilate stiff modes
        (timestep/algebraic.py, rule 2, ``UNDAMPED``): ``startup_substeps`` L-stable RK443
        substeps, then the multistep history starts at the new state, so the given state is
        never read again (CNLF2 and MCNAB2 would carry its L X_0 into their second step). The
        start-up of the scheme (``startup``) runs from there."""
        n = self.startup_substeps
        self.X = self._rk_substeps(self.dt / n, n)
        self._reset_history()
        self._history_origin = self.iteration + 1

    def _steps_since_history(self) -> int:
        """Steps since the multistep history started: the iteration, except after a restart that
        discarded the history (``_stale_history``)."""
        return self.iteration - self._history_origin

    def set_dt(self, dt: float) -> None:
        """Change the step (Runge–Kutta only: multistep coefficients are constant-step here)."""
        if self.order:
            raise OptionError(f"{self.scheme} is constant-step (variable-step SBDF coefficients "
                              "not implemented): dt cannot change",
                              where=f"IVPSolver.set_dt({dt!r})",
                              why="the multistep history was built with the old dt",
                              fix="build a new solver with the new dt from the current state "
                                  "(solver.X), or use an IMEX Runge–Kutta scheme (RK222, RK443, "
                                  "RKSMR, RKGFY), whose step can change", doc="docs/site/guide/timesteppers.md")
        if self.family == "cn":
            raise OptionError(f"{self.scheme} is constant-step (variable-step CN coefficients not "
                              "implemented): dt cannot change",
                              where=f"IVPSolver.set_dt({dt!r})",
                              why="the multistep history was built with the old dt",
                              fix="use an IMEX Runge–Kutta scheme (" + ", ".join(RK_SCHEMES)
                                  + "), or restart from the current state with a new solver")
        check_dt_backend(dt, self.backend, f"IVPSolver.set_dt({dt!r})")
        self._t_origin, self._it_origin = self.t, self.iteration
        self.dt = float(dt)
        self._check_rotation_step()

    def _rotation_text(self) -> str:
        """explain() line of an implicit constant-vector cross term, or ''."""
        rot = getattr(self, "_rotation", None)
        if rot is None:
            return ""
        rate, term = rot
        x = rate * self.dt
        return (f"implicit rotation {term}: |W| = {rate:g}, |W| dt = {x:.3g} (stable at any dt; "
                # audit "assurances": "its waves are resolved in time" for any
                # scheme at |W| dt <= 1, while SBDF1 there damps them by 29 % per step
                + ("dt is below the rotation time 1/|W|; the scheme still damps and slows its "
                   "waves by its own error, of order (|W| dt)^p: halve dt to measure it)" if x <= 1 else
                   "the implicit stages damp and slow its waves of frequency omega with omega dt > 1"
                   ": stability, not accuracy; dt < 1/|W| follows them)"))

    def _check_rotation_step(self) -> None:
        """One UnderResolvedWarning per solver when |W| dt > 1 for an implicit rotation term."""
        rot = getattr(self, "_rotation", None)
        if rot is None or self._rotation_warned or rot[0] * self.dt <= 1:
            return
        from ..errors import UnderResolvedWarning, _warn_user
        self._rotation_warned = True
        _warn_user(self._rotation_text() + "; warned once, recorded by explain()",
                   UnderResolvedWarning)

    @renames("conatus.timestep.integrator:IVPSolver.run")
    def run(self, steps: int, callback: Callable[[IVPSolver], None] | None = None,
            every: int | None = None, *, record=None, cache: bool = False):
        """Advance ``steps`` steps; ``callback(self)`` after every step whose iteration is a
        multiple of ``every``.

        ``record`` (run registry, ``conatus.runs``): True, a run name, a dict of options or an open
        run (``with cn.runs.track(...) as run``) records this call (numerics, problem hash, code,
        start/end state) and returns the run; None (default) records nothing and returns None.
        ``cache=True`` (off by default, needs ``record``) reuses the end state of an identical
        recorded computation instead of stepping, with a warning saying what was reused.

        Supply ``callback`` and ``every`` together; otherwise the call is refused before any step
        is taken. The call frequency costs time and changes what a monitor sees, so it is not
        chosen for the user."""
        steps = self._run_arguments(steps, callback, every)
        if record is not None or cache:              # run registry (explicit opt-in only)
            from ..runs.integrations import ivp_run
            return ivp_run(self, steps, callback, every, record=record, cache=cache)
        self._judge_sources(steps)
        fe = self._finite_every
        for _ in range(steps):
            self.step()
            if fe and self.iteration % fe == 0:
                self._check_finite("IVPSolver.run")
            if callback is not None and self.iteration % every == 0:
                callback(self)
        if fe and steps:
            self._check_finite("IVPSolver.run (end of the call)")

    #: given data of the right-hand side that move with the time on an unbounded axis; the times where they were judged
    _sources_move, _sources_judged = False, (np.inf, -np.inf)

    def _judge_sources(self, steps: int, refuse: bool = True) -> None:
        """Before ``steps`` steps: the moving given data, at up to SOURCE_TIMES times spread over them
        (discretize/explicit_factors.py). Nothing for times inside those of a run already judged: a run in short pieces."""
        if not self._sources_move:
            return
        first, last = self.t, self.t + steps * self.dt
        if self._sources_judged[0] <= first + self.dt / 2 and last <= self._sources_judged[1] + self.dt / 2:
            return
        n = np.unique(np.round(np.linspace(0, steps, min(steps + 1, SOURCE_TIMES))).astype(int))
        if abs(first - self._sources_judged[1]) < self.dt / 2:
            n = n[1:]                              # the run goes on: its first time was the last one judged
        self._sources_said = getattr(self, "_sources_said", set())
        judge_explicit_factors(self.plan, self._rhs_exprs, time=self.time_parameter, dt=self.dt, refuse=refuse, said=self._sources_said,
                               times=[self.t + int(k) * self.dt for k in n])
        if refuse:
            self._sources_judged = (first, last)

    def _run_arguments(self, steps: int, callback: Callable[[IVPSolver], None] | None = None,
                       every: int | None = None, *, record=None, cache: bool = False) -> int:
        """The checks of :meth:`run` on its arguments, without side effects; returns the number
        of steps. Shared by ``run`` and by ``python -m conatus agent check``."""
        check_callback(callback, every, "IVPSolver.run")
        return check_steps(steps, "IVPSolver.run", "steps")

    @renames("conatus.timestep.integrator:IVPSolver.run_graph")
    def run_graph(self, steps: int) -> None:
        """See :meth:`_run_graph_replay`. A new initial state starts as in :meth:`step`
        (timestep/algebraic.py, rule 2; damped first steps taken with :meth:`step`). With
        multipliers (pressure, taus) and a scheme that does not collocate them at the new time,
        the captured step writes them as :meth:`step` does (rule 3: step mean extrapolated to the
        new time, one weight at constant dt), so the replay equals :meth:`run` bit for bit
        (r051c4; from to r051c3 the replayed steps kept the raw last-stage multipliers and
        a tail of eager steps restored them, while the fields read the raw ones through L X)."""
        from . import algebraic
        # per-step hooks of a Simulation and a CPU backend: refused before anything advances,
        # also when every step of the call is an eager one (damped start, multiplier tail; the
        # eager steps skip the hooks too): run_graph(1) of RK443 with a pressure ran one eager
        # step without the refusal (merge of r051c2)
        self._refuse_graph_with_hooks()
        if self.backend != "cuda":
            raise OptionError("run_graph needs backend='cuda' (it replays a captured CUDA graph)",
                              fix="IVPSolver(..., backend='cuda'), or run(steps) on the CPU",
                              doc="docs/site/guide/timesteppers.md")
        self._note_rebound()
        algebraic.start(self)
        steps = check_steps(steps, "IVPSolver.run_graph", "steps")
        while steps and self.__dict__.get("_start_damp", 0):
            self.step()                    # the damped first steps (rule 2) are not captured
            steps -= 1
        if steps:
            self._run_graph_replay(steps)
            self._last_X = self.X                     # a continuation, not a rebound state

    def _run_graph_replay(self, steps: int) -> None:
        """Advance ``steps`` steps by replaying one captured CUDA graph per step (backend='cuda'
        only). Same arithmetic as :meth:`run`: one step is captured once, then replayed; this
        removes the per-kernel launch/Python latency. Explicit opt-in. A time-dependent F is
        refused (a captured step would freeze t) unless the solver refreshes its time factors in
        device slots before each replay (spherical f_backend='fused' with a Runge--Kutta scheme:
        ``sphere_fused.GraphScalars``; same factors as :meth:`step`, rows built per block of
        ``_GRAPH_TABLE_ROWS`` steps).

        SBDF: the multistep history lives in fixed device buffers during the replay (rotated by
        copies inside the graph, same values as the Python deque) and is written back to the
        deque afterwards, so :meth:`run`, checkpoints and restarts continue identically. Steps
        before the history is full (start-up) are taken with :meth:`step` first.

        A solver owned by a ``Simulation`` that carries per-step hooks (``sim.output``,
        ``sim.particles``, ``sim.dye``, ``sim.checkpoints``, ``sim.properties``, ``sim.watch``)
        is refused before anything advances: the replayed graph never calls them, so t and the
        iteration moved while no row was written, no tracer moved and no checkpoint was kept
        (0.5.1). Use ``sim.run(steps=n)`` there."""
        self._refuse_graph_with_hooks()              # first: nothing has moved yet
        if self.backend != "cuda":
            raise OptionError("run_graph needs backend='cuda' (it replays a captured CUDA graph)",
                              fix="IVPSolver(..., backend='cuda'), or run(steps) on the CPU",
                              doc="docs/site/guide/timesteppers.md")
        gts = None
        if self.time_parameter:
            # a time-dependent F can be replayed only when the solver feeds its time factors
            # through device slots refreshed before each replay (spherical planned F, B2)
            gts = self._graph_time_support()
            if gts is None or self._rk is None:
                raise OptionError("run_graph: F depends on t (time_parameter); a captured step would "
                                  "freeze t", fix="run(steps) (one Python call per step, t set at "
                                                   "every stage); spherical IVPs with f_backend='fused', "
                                                   "a Runge--Kutta scheme, the generated product kernels, the direct "
                                                   "cuBLAS library and no time-dependent boundary "
                                                   "data replay a graph", doc="docs/site/guide/timesteppers.md")
        steps = check_steps(steps, "IVPSolver.run_graph", "steps")
        check_params_unchanged(self, "IVPSolver.run_graph")
        # The graph runs on its own non-blocking stream, which does not wait for work queued on
        # the caller's stream: without this barrier the replay (and the capture's warm-up) could
        # read X, or the history, before the previous plain steps have finished writing them
        # (seen as non-reproducible replays once the steps got fast).
        self.xp.cuda.get_current_stream().synchronize()
        multistep = self.family in ("sbdf", "cn")
        if multistep:
            while steps > 0 and not self._sbdf_steady():
                self.step()                  # start-up (lower order or RK443 substeps)
                steps -= 1
            if steps <= 0:
                return
        mult = self._graph_mult()
        while steps > 0 and mult is not None and not self._graph_mult_ready(mult):
            self.step()                      # rule 3's previous step mean, at the steady weight
            steps -= 1
        if steps <= 0:
            return
        self.xp.cuda.get_current_stream().synchronize()       # eager steps done (see above)
        key = (self.dt, self.scheme)
        g = getattr(self, "_graph", None)
        if g is None or g["key"] != key:
            # its kernels point into the factors of one step: they live as long as the graph, whatever the system drops
            store = self.system._factors
            store.used = {}
            try:
                g = self._capture_graph()
                g["factors"] = store.used
            finally:
                store.used = None
            self._graph = g
            g["key"] = key
        with g["stream"]:
            g["X"][...] = self.X
            if multistep:
                self._history_to_buffers(g)
            if mult is not None:
                g["Pprev"][...] = self._mult_prev["P"]
            for i0 in range(0, steps, self._GRAPH_TABLE_ROWS):
                i1 = min(steps, i0 + self._GRAPH_TABLE_ROWS)
                nsl = 0
                if gts is not None:          # time factors of these steps, stage times of rk_stages
                    # step start times as step() uses them: self.t for the first, then the
                    # origin formula (no accumulated round-off); rows built per block of steps
                    # (bounded device memory however long the run)
                    ts = [self.t if i == 0 else self._t0 + (self.iteration + i - self._it0) * self.dt
                          for i in range(i0, i1)]
                    tab = gts.table(ts, self.plan.params)
                    nsl = tab.shape[1]
                for i in range(i1 - i0):
                    if nsl:
                        gts.dev[:nsl] = tab[i]   # ordered on the graph's stream, before the replay
                    g["graph"].launch(g["stream"])
            g["stream"].synchronize()
        # Copies out on the caller's stream (the replay is finished): enqueued on the graph's
        # non-blocking stream, after its last synchronize, they raced with whatever the caller
        # ran next on its own stream (the reverse).
        self.X = g["X"].copy()
        if multistep:
            self._buffers_to_history(g)
        self.iteration += steps
        self.t = self._t0 + (self.iteration - self._it0) * self.dt
        if mult is not None:          # the last replayed step's mean, as step() commits it
            self._mult_prev = {"tau": self.t - mult["lag"], "lag": mult["lag"],
                               "P": g["Pprev"].copy(), "X": self.X, "it": self.iteration,
                               "w": mult["w"]}
            self._mult_order = 2
            self.__dict__.pop("_mult_pend", None)
        if self._fused is not None:
            self._fused.check_real_projection()
        if self._finite_every:
            # one device reduction per run_graph call (no per-step host sync inside the graph:
            # a blow-up is reported at the end of the call, with the last iteration checked)
            self._check_finite("IVPSolver.run_graph (end of the call)")

    def _refuse_graph_with_hooks(self) -> None:
        """Refuse ``run_graph`` when the Simulation owning this solver carries per-step hooks.

        ``Simulation`` keeps a weak reference to itself on its solver (``_simulation``); its
        ``_per_step_hooks()`` names what ``sim.run`` calls between steps. A captured CUDA graph
        replays the step arithmetic only: before 0.5.1 these hooks were skipped in silence while
        ``t`` and ``iteration`` advanced. A bare solver (no Simulation) has no attached hooks
        (callbacks of :meth:`run` are given per call), so nothing changes for it."""
        ref = getattr(self, "_simulation", None)
        sim = ref() if ref is not None else None
        hooks = sim._per_step_hooks() if sim is not None else []
        if hooks:
            from ..errors import UnsupportedError
            raise UnsupportedError(
                "run_graph: this solver belongs to a Simulation with per-step hooks attached: "
                + ", ".join(hooks),
                why="a replayed CUDA graph repeats the step arithmetic only; the hooks are calls "
                    "made between steps by sim.run, which the graph never makes (t and the "
                    "iteration would advance with no row written, no tracer moved and no "
                    "checkpoint kept)",
                fix="sim.run(steps=n) (same arithmetic, every hook on its cadence), or run_graph "
                    "on a Simulation without outputs, particles, dye, checkpoints, properties "
                    "or watch",
                doc="docs/site/guide/gpu.md")

    def _graph_mult(self) -> dict | None:
        """Rule 3 in the captured step (timestep/algebraic.py): None without multipliers or with
        a scheme that collocates them at the new time (SBDF, theta = 0); else its lag theta dt,
        its weight at constant dt (the one :meth:`step` uses, ``algebraic.ext_weight``) and the
        step's mean coefficients."""
        from . import algebraic
        if self.order or not algebraic.active(self):
            return None
        if self.family == "cn":
            b = self._cn[1]
            th = algebraic.theta_cn(b)
        else:
            th = algebraic.theta_rk(*self._rk[1:])
            b = None
        if th == 0:
            return None
        lag = th * self.dt
        w = algebraic.ext_weight(lag, self.dt, lag)
        return {"lag": lag, "w": w, "b": b} if w is not None else None

    def _graph_mult_ready(self, mult: dict) -> bool:
        """The state carries the previous step mean at the steady weight (the first replayed step
        extrapolates as every other), and for the CN family the multipliers of every history
        level used by the mean."""
        from . import algebraic
        prev = self.__dict__.get("_mult_prev")
        if (prev is None or prev.get("X") is not self.X or prev.get("it") != self.iteration
                or algebraic.ext_weight(mult["lag"], self.dt, algebraic.prev_lag(self, prev))
                != mult["w"]):
            return False
        if mult["b"] is None:
            return True
        ph = self.__dict__.get("_Pmh", ())
        return len(ph) == self._nhist and all(p is not None for p in ph)

    def _sbdf_steady(self) -> bool:
        """History long enough for a full-order multistep step (SBDF or CN; no start-up left)."""
        q = self._nhist
        startup_left = self.startup == "rk443" and self._steps_since_history() < q - 1
        return not startup_left and len(self._MXh) >= q - 1

    def _capture_graph(self) -> dict:
        cp = self.xp
        pool = cp.cuda.MemoryPool()          # private pool: graph temporaries never alias user arrays
        stream = cp.cuda.Stream(non_blocking=True)
        g: dict = dict(stream=stream, pool=pool)
        with cp.cuda.using_allocator(pool.malloc), stream:
            g["X"] = Xbuf = self.X.copy()
            g["mult"] = mult = self._graph_mult()
            if mult is not None:                  # rule 3 state (see _graph_mult)
                g["Pprev"] = self._mult_prev["P"].copy()
                if mult["b"] is not None:
                    g["PMh"] = cp.stack([p for p in self._Pmh])
            if self.order:
                n, q = self.system.n, self.order
                g["MXh"] = cp.zeros((q, n), dtype=self.system.dtype)
                g["Fh"] = cp.zeros((q, n), dtype=self.system.dtype)
                self._history_to_buffers(g)
                self._sbdf_graph_step(g)                              # warm-up: plans, factors, pool
                self._history_to_buffers(g)
                Xbuf[...] = self.X
                stream.synchronize()
                stream.begin_capture()
                self._sbdf_graph_step(g)
            elif self.family == "cn":
                n, q = self.system.n, self._nhist
                for k in ("MXh", "LXh", "Fh"):
                    g[k] = cp.zeros((q, n), dtype=self.system.dtype)
                self._history_to_buffers(g)
                self._cn_graph_step(g)                                # warm-up: plans, factors, pool
                self._history_to_buffers(g)
                Xbuf[...] = self.X
                if mult is not None:
                    g["Pprev"][...] = self._mult_prev["P"]
                stream.synchronize()
                stream.begin_capture()
                self._cn_graph_step(g)
            elif self.time_parameter:        # time factors in device slots (_graph_time_support)
                gts = self._graph_time_support()
                Fst = gts.stage_F(self.t, self.dt, self._rk[2])
                gts.begin(capturing=False)
                try:
                    self._rk_graph_step(g, Xbuf, F=Fst)               # warm-up (kernels)
                    if mult is not None:
                        g["Pprev"][...] = self._mult_prev["P"]
                    stream.synchronize()
                    gts.begin(capturing=True)
                    stream.begin_capture()
                    g["keep"] = Xn = self._rk_graph_step(g, Xbuf, F=Fst)
                    Xbuf[...] = Xn
                finally:
                    gts.end()
            else:
                self._rk_graph_step(g, Xbuf)                         # warm-up: plans, factors, pool
                if mult is not None:
                    g["Pprev"][...] = self._mult_prev["P"]
                stream.synchronize()
                stream.begin_capture()
                g["keep"] = Xn = self._rk_graph_step(g, Xbuf)
                Xbuf[...] = Xn
            g["graph"] = stream.end_capture()
        return g

    def _graph_time_support(self):
        """Device slots of the time factors of F for a captured step (run_graph of a
        time-dependent F), or None: not supported by this solver (refused)."""
        return None

    def _rk_graph_step(self, g: dict, Xbuf, F=None):
        """One Runge--Kutta step on the graph's buffers (mirror of :meth:`_rk_substeps` with one
        substep): the stages, then rule 3 on the multipliers with the weight of _graph_mult and
        the previous mean in ``g["Pprev"]`` (same arithmetic as algebraic.finish)."""
        st = self.rk_stages(Xbuf, self.t, self.dt, self._rk, F=F)
        Xn = st[-1]
        mult = g.get("mult")
        if mult is not None:
            from . import algebraic
            P = algebraic.rk_mean(self, st, self._rk[1])
            mc = algebraic.info(self)["mult_cols"]
            C = algebraic.info(self)["mult_fixed"]
            P = algebraic.projected_mean(C, algebraic.step_projection(self), Xn, mc, P)
            Xn[mc] = algebraic.extrapolate(C, P, g["Pprev"], mult["w"])
            g["Pprev"][...] = P
        return Xn

    def _sbdf_graph_step(self, g: dict) -> None:
        """One full-order SBDF step on the fixed buffers (mirror of :meth:`_sbdf_step`): rotate
        the history by copies, push M X^n and F(X^n), accumulate the RHS in the same order."""
        sysm, dt, q = self.system, self.dt, self.order
        X, MXh, Fh = g["X"], g["MXh"], g["Fh"]
        for j in range(q - 1, 0, -1):
            MXh[j] = MXh[j - 1]
            Fh[j] = Fh[j - 1]
        MXh[0] = sysm.M @ X
        Fh[0] = self.F(X, self.t)
        a, c = sbdf_coefficients(q)
        rhs = sbdf_rhs(self.xp, sysm.n, sysm.dtype,
                       [(c[j], Fh[j - 1], a[j] / dt, MXh[j - 1]) for j in range(1, q + 1)])
        from . import algebraic
        X[...] = self._solve_state(a[0] / dt, 1.0, algebraic.impose(self, rhs, 1.0))

    def _cn_graph_step(self, g: dict) -> None:
        """One full-history CN step on the fixed buffers (mirror of :meth:`_cn_step`)."""
        sysm, q = self.system, self._nhist
        X, MXh, LXh, Fh = g["X"], g["MXh"], g["LXh"], g["Fh"]
        for j in range(q - 1, 0, -1):
            MXh[j] = MXh[j - 1]
            LXh[j] = LXh[j - 1]
            Fh[j] = Fh[j - 1]
        MXh[0] = sysm.M @ X
        LXh[0] = sysm.L @ X
        Fh[0] = self.F(X, self.t)
        a, b, _c = self._cn
        from . import algebraic
        mult = g.get("mult")
        if mult is not None:          # the multipliers of the levels, as stored (_push_cn_history)
            mc, PMh = algebraic.info(self)["mult_cols"], g["PMh"]
            for j in range(q - 1, 0, -1):
                PMh[j] = PMh[j - 1]
            PMh[0] = X[mc]
        rhs = algebraic.impose(self, self._cn_rhs(self._cn, MXh, LXh, Fh), b[0])
        Xn = self._solve_state(a[0] / self.dt, b[0], rhs)
        if mult is not None:          # rule 3, the arithmetic of _cn_step and algebraic.finish
            P = b[0] * Xn[mc]
            for j in range(1, len(b)):
                if b[j] != 0:
                    P = P + b[j] * PMh[j - 1]
            C = algebraic.info(self)["mult_fixed"]
            P = algebraic.projected_mean(C, algebraic.step_projection(self), Xn, mc, P)
            Xn[mc] = algebraic.extrapolate(C, P, g["Pprev"], mult["w"])
            g["Pprev"][...] = P
        X[...] = Xn

    def _history_to_buffers(self, g: dict) -> None:
        for j, (mx, f) in enumerate(zip(self._MXh, self._Fh, strict=True)):
            g["MXh"][j] = mx
            g["Fh"][j] = f
        if "LXh" in g:
            for j, lx in enumerate(self._LXh):
                g["LXh"][j] = lx
        if "PMh" in g:
            for j, p in enumerate(self._Pmh):
                g["PMh"][j] = p

    def _buffers_to_history(self, g: dict) -> None:
        # After a full-order step the deque holds exactly ``_nhist`` entries (see _sbdf_step,
        # _cn_step; _nhist = order for SBDF).
        q = self._nhist
        self._Pmh = (deque(g["PMh"][j].copy() for j in range(q)) if "PMh" in g
                     else deque([None] * q))     # multipliers of the levels (rule 3)
        self._MXh = deque(g["MXh"][j].copy() for j in range(q))
        self._Fh = deque(g["Fh"][j].copy() for j in range(q))
        if "LXh" in g:
            self._LXh = deque(g["LXh"][j].copy() for j in range(q))

    # ------------------------------------------------------------------ checkpoint / restart
    def _checkpoint_payload(self) -> tuple[dict, dict]:
        """(meta, host arrays) of a checkpoint: state, multistep history and clock. Shared by the
        two file formats (``.npz`` and HDF5 ``.h5``), so both restart bit-for-bit."""
        meta = dict(scheme=self.scheme, dt=self.dt, startup=self.startup,
                    startup_substeps=self.startup_substeps, n=self.system.n,
                    iteration=self.iteration, t=self.t, t_origin=self._t0, it_origin=self._it0,
                    reduced=self.system.reduced, ordering=self.system.ordering,
                    problem=self.plan.problem.name, nhist=len(self._MXh),
                    nhist_LX=len(self._LXh), bc_time=self.bc_time,
                    time_parameter=self.time_parameter,
                    history_origin=self._history_origin)
        # the library that wrote the state (none was recorded); compared on load
        from .. import __version__
        meta["conatus_version"] = str(__version__)
        from ..io._identity import history_operators
        meta["history_operators"] = history_operators(self)
        # the discretisation options that change M or L without changing the equations (hunt
        # 6C, C10: a checkpoint written with ncc_cutoff=1e-2 restarted silently without it)
        meta["discretization"] = _discretization_options(self.plan)
        # what the state is a state of (model, equations, parameters, resolution, geometry):
        # compared at restart, with the differences allowed so far
        from ..io._identity import checkpoint_identity
        meta["identity"] = checkpoint_identity(self)
        if getattr(self, "_restart_changes", None):
            meta["restart_changes"] = list(self._restart_changes)
        # the time the chain of this state started from (set_state(t=...), sim.initial(t=...)):
        # compared by resume_or_start(..., t=...); None when the state was set otherwise
        t_init = getattr(self, "_t_initial", None)
        meta["t_initial"] = None if t_init is None else float(t_init)
        h = (lambda a: a) if self.backend == "cpu" else self.xp.asnumpy
        arrays = {"X": h(self.X)}
        for i, (mx, f) in enumerate(zip(self._MXh, self._Fh, strict=True)):
            arrays[f"MX{i}"] = h(mx)
            arrays[f"F{i}"] = h(f)
        for i, lx in enumerate(self._LXh):              # CN family: L X history
            arrays[f"LX{i}"] = h(lx)
        # multipliers at the state's time (timestep/algebraic.py, rule 3): the multipliers of the
        # history levels (CN family) and the previous step mean, so that a restart extrapolates
        # them exactly as the uninterrupted run (bit for bit)
        pm = [i for i, p in enumerate(self.__dict__.get("_Pmh", ())) if p is not None]
        for i in pm:
            arrays[f"PM{i}"] = h(self._Pmh[i])
        meta["mult_history"] = pm
        prev = self.__dict__.get("_mult_prev")
        if prev is not None and prev.get("X") is self.X and prev.get("it") == self.iteration:
            arrays["MULTP"] = h(prev["P"])
            meta["mult_prev_tau"] = float(prev["tau"])
            if prev.get("lag") is not None:
                meta["mult_prev_lag"] = float(prev["lag"])
            meta["mult_order"] = int(self.__dict__.get("_mult_order", 1))
        if self.__dict__.get("_tail_it_start", 0):     # state set by hand after some steps: where the
            meta["tail_it_start"] = int(self._tail_it_start)    # run-time check counts the steps from
        if self.__dict__.get("_start_damp", 0):        # cut between the damped first steps
            meta["start_damp"] = int(self._start_damp)  # (timestep/algebraic.py, rule 2)
        meta["start"] = str(getattr(self, "start", "auto"))   # the start convention (r051c2)
        # EmbeddedError's watch of the means (what it has seen of their motion): only detections
        # depend on it, never a step; a loaded watch is passed on while no step was taken
        watch = self.__dict__.get("_mean_watch")
        if watch and (watch["iteration"], watch["t"]) == (self.iteration, self.t) \
                and not self.__dict__.get("_start_pending", False):
            meta["mean_watch"] = dict(watch, means={
                n: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in m.items()}
                for n, m in watch["means"].items()})
        return meta, arrays

    def save_checkpoint(self, path: str | Path, *, grids: bool = False) -> Path:
        """State + multistep history + clock: a restart continues bit-for-bit.

        Format chosen by the suffix: ``.h5`` / ``.hdf5`` writes an HDF5 file readable without
        Conatus (``conatus.io``: state, history, per-unknown coefficients, provenance; with
        ``grids=True`` also the grid values of each unknown); any other path is a NumPy ``.npz``
        (suffix added if missing, the historical format). Both are written to a temporary file
        then renamed, so a job killed while writing never leaves a truncated checkpoint."""
        path = Path(path)
        check_checkpoint_suffix(path, "save_checkpoint")
        from ..errors import check_flag
        grids = check_flag(grids, "grids", "save_checkpoint()")
        if self._finite_every:                 # never write a NaN checkpoint
            self._check_finite(f"save_checkpoint({path.name})")
        meta, arrays = self._checkpoint_payload()
        if path.suffix in (".h5", ".hdf5"):
            from ..io.checkpoint import write_checkpoint
            return write_checkpoint(path, meta, arrays, solver=self, grids=grids)
        if grids:
            raise OptionError("save_checkpoint(grids=True) needs an HDF5 path (.h5)",
                              fix="save_checkpoint('state.h5', grids=True)",
                              doc="docs/site/guide/io.md")
        if not str(path).endswith(".npz"):
            path = Path(str(path) + ".npz")
        part = path.with_name(path.name[:-4] + ".part.npz")
        np.savez(part, meta=json.dumps(meta), **arrays)
        os.replace(part, path)
        return path

    def load_checkpoint(self, path: str | Path, *, allow: Any = ()) -> None:
        """Restart from :meth:`save_checkpoint` (``.npz`` or ``.h5``): every numerical option
        must match the solver's (a restart never changes the numerics silently), and so must what
        the state is a state of: model, equations, parameters, resolution and geometry, and the data of every given field and the user functions (0.1.1;
        ``conatus.io._identity``). ``allow`` names what may differ deliberately: parameter,
        given-field or function names (``allow=("kappa",)``) or ``"parameters"``, ``"data"``,
        ``"functions"``, ``"model"``, ``"equations"``, ``"geometry"``; an allowed difference is
        printed by :meth:`explain` and carried by every later checkpoint."""
        from ..io._identity import allowable_names, check_allow, compare_identity
        from ..io.checkpoint import check_payload
        # parameter, given-field and function names (0.1.1, lot A: given data are compared)
        allow = check_allow(allow, allowable_names(self), "load_checkpoint")
        path = Path(path)
        if not path.exists() and path.with_suffix(".npz").exists():
            path = path.with_suffix(".npz")
        from ..io._h5 import require_file
        require_file(path, "load_checkpoint")
        if path.suffix in (".h5", ".hdf5"):
            from ..io.checkpoint import read_checkpoint
            meta, arrays = read_checkpoint(path)
        else:
            from ..io._h5 import npz_arrays
            arrays = npz_arrays(path, "a checkpoint")       # pickled objects refused (R3)
            meta = json.loads(str(arrays.pop("meta")))
        changed = compare_identity(meta, self, allow, "load_checkpoint", path)
        _check_version(meta, path)
        self._check_options(meta)
        old_start, my_start = meta.get("start", "auto"), getattr(self, "start", "auto")
        if old_start != my_start:
            # item 1: a from_dedalus checkpoint ('as_given') restarted silently
            # under 'auto' and the reverse (older checkpoints: 'auto', the only convention then)
            if "start" not in allow:
                raise OptionError(
                    f"checkpoint mismatch on start: {old_start!r} vs {my_start!r}",
                    why="the start convention decides how the rows without a time derivative and "
                        "the multipliers are carried (timestep/algebraic.py): a restart never "
                        "changes the numerics silently",
                    fix=f"build the solver with start={old_start!r}, or allow=('start',) to "
                        "continue under the new convention deliberately",
                    doc="docs/site/guide/timesteppers.md")
        self._check_operators(meta, changed, path)
        check_payload(meta, arrays, self.X.shape, path)
        stale = self._stale_history(meta, changed, allow, path)
        self._apply_checkpoint(meta, arrays, keep_history=not stale)
        start_changed = ([f"start {old_start!r} -> {my_start!r}"] if old_start != my_start
                         else [])
        self._restart_changes = list(meta.get("restart_changes", [])) + [
            f"restart from {path.name} (t = {float(meta['t']):g}) with {change} (allowed by "
            f"allow={allow!r})" for change in [*changed, *start_changed]]
        if stale:
            self._restart_changes.append(
                f"restart from {path.name}: multistep history discarded ({stale}); the next steps "
                f"use the start-up {self.startup!r} from the state")
        # read by cn.io.CheckpointSeries: is a checkpoint directory this run's own?
        self._restart_path, self._restart_iteration = path, self.iteration

    def _check_options(self, meta: dict) -> None:
        """Refuse a checkpoint of other numerics; nothing of the solver changes here."""
        for key in ("scheme", "dt", "startup", "startup_substeps", "n", "reduced", "ordering"):
            mine = dict(scheme=self.scheme, dt=self.dt, startup=self.startup,
                        startup_substeps=self.startup_substeps, n=self.system.n,
                        reduced=self.system.reduced, ordering=self.system.ordering)[key]
            if mine != meta[key]:
                raise OptionError(f"checkpoint mismatch on {key}: {meta[key]!r} vs {mine!r} "
                                  "(a restart never changes the numerics silently)",
                                  fix=f"build the solver with {key}={meta[key]!r} to restart "
                                      "from this checkpoint", doc="docs/site/guide/timesteppers.md")
        old_d = meta.get("discretization")
        if old_d is not None:
            mine_d = _discretization_options(self.plan)
            for key in sorted(set(old_d) | set(mine_d)):
                if old_d.get(key) != mine_d.get(key):
                    raise OptionError(
                        f"checkpoint mismatch on {key}: {old_d.get(key)!r} vs {mine_d.get(key)!r} "
                        "(a discretisation option that changes the operators; a restart never "
                        "changes the numerics silently)",
                        fix=f"build the solver with {key}={old_d.get(key)!r} to restart from this "
                            "checkpoint", doc="docs/site/guide/timesteppers.md")
        if self.time_parameter and self._bc_data() is not None:
            old = meta.get("bc_time", "step")         # older checkpoints: the step convention
            if old != self.bc_time:
                raise OptionError(f"checkpoint mismatch on bc_time: {old!r} vs {self.bc_time!r} "
                                  "(time-dependent boundary data; a restart never changes the "
                                  "numerics silently)",
                                  fix=f"build the solver with bc_time={old!r} to restart from "
                                      "this checkpoint", doc="docs/site/guide/timesteppers.md")
        if "time_parameter" not in meta:
            from ..io._identity import CheckpointWarning
            warnings.warn("load_checkpoint: the checkpoint was written before checkpoints "
                          "recorded time_parameter: the role of the time parameter was not "
                          "compared. Re-save it after the restart to record it.",
                          CheckpointWarning, stacklevel=3)
        elif meta["time_parameter"] != self.time_parameter:
            raise OptionError(f"checkpoint mismatch on time_parameter: "
                              f"{meta['time_parameter']!r} vs {self.time_parameter!r}",
                              why="the parameter that follows the clock is part of the equation: "
                                  "u_t = q is u_t = t with time_parameter='q' and a constant "
                                  "forcing without it",
                              fix=f"build the solver with time_parameter="
                                  f"{meta['time_parameter']!r} to restart from this checkpoint",
                              doc="docs/site/guide/timesteppers.md")

    def _check_operators(self, meta: dict, changed: list[str], path: Path) -> None:
        """Refuse a checkpoint whose mass matrix or linear operator differ from this solver's
        while nothing that defines them differs (same identity, same rows, same options): another
        discretisation option made them (RK222 and SBDF2 restarted a checkpoint
        written with ``ncc_cutoff=1e-2`` without it, the continued run 3.2e-4 away from the
        uninterrupted one, no warning). Every scheme, with or without a multistep history. A
        checkpoint of another Conatus version is continued with a warning (the assembly may have
        changed between versions; :func:`_check_version` warns too)."""
        old = meta.get("history_operators")
        if changed or not old:
            return
        from ..io._identity import CheckpointWarning, history_operators
        mine = history_operators(self)
        if old.get("rows") != mine.get("rows"):
            return                     # equations declared in another order: _stale_history
        names = {"M": "the mass matrix", "L": "the linear operator"}
        diff = [names[k] for k in ("M", "L") if old.get(k) != mine.get(k)]
        if not diff:
            return
        from .. import __version__
        what = " and ".join(diff)
        if "identity" not in meta:
            # no recorded identity: the parameters were not compared, so a parameter changed on
            # purpose and a discretisation option cannot be told apart (warned, not refused)
            warnings.warn(f"load_checkpoint: {path.name}: {what} of this solver differ from those "
                          "of the writer; the checkpoint records no identity, so a changed "
                          "parameter and a changed discretisation option cannot be told apart",
                          CheckpointWarning, stacklevel=3)
            return
        if meta.get("conatus_version") != str(__version__):
            warnings.warn(f"load_checkpoint: {path.name}: {what} of this solver differ from those "
                          f"of the writer (Conatus {meta.get('conatus_version')}); the model, "
                          "parameters and options agree, so the assembly changed between the "
                          "versions: the continuation is not the run the checkpoint belongs to",
                          CheckpointWarning, stacklevel=3)
            return
        raise OptionError(
            f"load_checkpoint: {path} was written with other operators: {what} differ while the "
            "model, equations, parameters, data and numerics agree",
            why="a discretisation option that changes the matrices (ncc_cutoff, assembly, or one "
                "not recorded by this checkpoint) differs between the writer and this solver; the "
                "continued run would not be the run the checkpoint belongs to",
            fix="build the solver with the discretisation options of the run that wrote the "
                "checkpoint" + (f" ({meta['discretization']})" if meta.get("discretization")
                                else ""),
            doc="docs/site/guide/timesteppers.md")

    def _stale_history(self, meta: dict, changed: list[str], allow: tuple, path: Path) -> str:
        """What makes the stored multistep history invalid for this solver ('' if nothing). The
        history holds M X, F and (CN family) L X in the row order of the writer, so it belongs to
        those operators. With an allowed change the state is continued without it; without one
        (the same equations declared in another order) the restart is refused."""
        if not meta["nhist"] and not meta.get("nhist_LX", 0):
            return ""
        old = meta.get("history_operators")
        from ..io._identity import CheckpointWarning, history_operators
        if old is None:
            if not changed:
                return ""
            why = "the checkpoint does not record its operators"
        else:
            mine = history_operators(self)
            names = {"M": "the mass matrix", "F": "the explicit right-hand side",
                     "L": "the linear operator"}
            held = ["M", "F"] + (["L"] if meta.get("nhist_LX", 0) else [])
            diff = [names[k] for k in held if old.get(k) != mine.get(k)]
            why = " and ".join(diff) + " changed" if diff else ""
        if not why:
            return ""
        if not changed and "equations" not in allow:
            raise OptionError(
                f"load_checkpoint: {path} holds a multistep history of other rows: {why}",
                why="the equations are the same set, declared in another order; the stored "
                    "M X, F and L X histories follow the order of the writer",
                fix="declare the equations in the order of the first run, or "
                    "allow=('equations',) to continue from the state alone (the history is "
                    "discarded and recorded by explain())", doc="docs/site/guide/io.md")
        warnings.warn(f"load_checkpoint: multistep history of {path.name} discarded: {why}. The "
                      f"next steps use the start-up {self.startup!r} from the state.",
                      CheckpointWarning, stacklevel=3)
        return why

    def _apply_checkpoint(self, meta: dict, arrays: Mapping[str, np.ndarray],
                          keep_history: bool = True) -> None:
        dev = (lambda a: np.array(a, copy=True)) if self.backend == "cpu" else self.xp.asarray
        self.X = dev(arrays["X"])
        nh, nl = (meta["nhist"], meta.get("nhist_LX", 0)) if keep_history else (0, 0)
        self._MXh = deque(dev(arrays[f"MX{i}"]) for i in range(nh))
        self._Fh = deque(dev(arrays[f"F{i}"]) for i in range(nh))
        self._LXh = deque(dev(arrays[f"LX{i}"]) for i in range(nl))
        # multipliers of the history levels and the previous step mean, when the checkpoint
        # recorded them (from 0.5.1; before: not recorded, first order on the next step)
        pm = set(meta.get("mult_history", ())) if keep_history else set()
        self._Pmh = deque(dev(arrays[f"PM{i}"]) if i in pm and f"PM{i}" in arrays else None
                          for i in range(nl))
        self._mult_prev, self._start_pending = None, False   # a continuation, not a new start
        # meta["embedded_scales"] (EmbeddedError's running scales, written by 0.5.2 development
        # builds only) is ignored: the estimate depends on the state alone again
        self._start_damp = int(meta.get("start_damp", 0)) if keep_history else 0
        self._mean_watch = meta.get("mean_watch")     # None: EmbeddedError starts a new watch
        self._last_X = self.X                         # a continuation (see _note_rebound)
        if keep_history and "MULTP" in arrays and "mult_prev_tau" in meta:
            self._mult_prev = {"tau": float(meta["mult_prev_tau"]), "P": dev(arrays["MULTP"]),
                               "X": self.X, "it": int(meta["iteration"]),
                               "lag": (float(meta["mult_prev_lag"]) if "mult_prev_lag" in meta
                                       else None)}
            self._mult_order = int(meta.get("mult_order", 1))
        self.iteration, self.t = int(meta["iteration"]), float(meta["t"])
        self._tail_it_start = int(meta.get("tail_it_start", 0))      # steps counted as in the uninterrupted run
        self._history_origin = (int(meta.get("history_origin", 0)) if keep_history
                                else self.iteration)
        self._t_origin, self._it_origin = float(meta["t_origin"]), int(meta["it_origin"])
        t_init = meta.get("t_initial")             # None: written before the record
        self._t_initial = None if t_init is None else float(t_init)

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import explain_html
        return explain_html(self)

    def __repr__(self) -> str:
        """One line: scheme, step, backend, size, where the run is. Safe on a solver
        whose construction stopped half-way (it is printed in tracebacks)."""
        def g(name: str):
            return getattr(self, name, None)
        n = getattr(g("system"), "n", "?")
        t, dt = g("t"), g("dt")
        return (f"{type(self).__name__}(scheme={g('scheme')!r}, "
                f"dt={dt if dt is None else format(dt, 'g')}, backend={g('backend')!r}, unknowns={n}, "
                f"t={t if t is None else format(t, 'g')}, iteration={g('iteration')}; .explain())")

    # ------------------------------------------------------------------ explain
    @property
    def effective_order(self) -> int:
        """Global order of the run with its startup: the nominal order of
        the scheme, except that ``startup='lower_order'`` starts a multistep scheme with a
        first-order step (SBDF1, CNAB1), whose O(dt^2) local error caps the global order at 2
        (SBDF3/SBDF4 converge at order 2, not 3/4); ``startup='rk443'`` keeps the nominal order."""
        p = _SCHEME_INFO[self.scheme][3]
        if getattr(self, "family", "rk") != "rk" and getattr(self, "startup", None) == "lower_order":
            p = min(p, 2)
        return min(p, self._bc_order_cap())

    #: Global order of a scheme with time-dependent boundary data, per bc_time mode, where it is
    #: below the scheme's (audit invariance; measured on u_t = u_yy / 2 with both walls
    #: moving, dt = 1/40 .. 1/640, tests/invariance/test_inv_time_order.py): 'step' (Dedalus) carries g
    #: with the explicit weights, first order for RK222/RK443/RKSMR (1.02 .. 1.24), and CNAB2 /
    #: CNLF2 lose their second order without a clean rate (1.4 .. 2.3: stated 1, as the guide's
    #: "about first order"); 'stage' gives RK443 its stage order 2. 'rk' keeps the nominal orders
    #: (RK443: 2.73 .. 2.91, converging to 3).
    _BC_ORDER = {"step": {"RK222": 1, "RK443": 1, "RKSMR": 1, "CNAB1": 1, "RK111": 1,
                          "CNAB2": 1, "CNLF2": 1},
                 "stage": {"RK443": 2}}

    def _bc_order_cap(self) -> int:
        """The order cap of the boundary-data convention (99 without time-dependent data)."""
        if not getattr(self, "time_parameter", None) or self._bc_data() is None:
            return 99
        try:
            mode = self._bc_resolve()[0]
        except OptionError:                   # refused data: the refusal is the message
            return 99
        return self._BC_ORDER.get(mode, {}).get(self.scheme, 99)

    def _startup_text(self) -> str:
        """", startup=..." for a multistep scheme (what the first steps do), "" for RK."""
        if self.family == "rk":
            return ""
        if self.startup == "rk443":
            return f", startup=rk443 ({self.startup_substeps} RK443 substeps)"
        if self.family == "cn" and self._nhist > 1:
            return ", startup=lower_order (first step CNAB1)"
        if self.effective_order < _SCHEME_INFO[self.scheme][3]:
            return (f", startup=lower_order (first steps SBDF1..SBDF{self.order - 1}: effective "
                    f"global order {self.effective_order}, not {self.order}; startup='rk443' "
                    "keeps it)")
        return f", startup={self.startup}"

    def _scheme_text(self) -> str:
        eff = getattr(self, "effective_order", None) if self.scheme in _SCHEME_INFO else None
        note = ("" if eff is None or eff >= _SCHEME_INFO[self.scheme][3] else
                "\n  " + self._effective_order_text(eff))
        return "\n  scheme: " + scheme_description(self.scheme, eff) + note

    def _effective_order_text(self, eff: int) -> str:
        """Why the global order is ``eff``, below the scheme's: the start-up or the boundary data."""
        if self._bc_order_cap() <= eff:
            mode = self._bc_resolve()[0]
            return (f"effective global order {eff} with time-dependent boundary data under "
                    f"bc_time='{mode}'" + (" (the Dedalus convention); bc_time='auto' imposes them "
                                           "at the stage times" if mode == "step" else
                                           "; bc_time='rk' keeps the nominal order"))
        return (f"effective global order {eff} with startup='lower_order' (first step first "
                "order); startup='rk443' gives the nominal order")

    def explain(self, *, full: bool = False) -> str:
        """Scheme, step, backend and the finite-state check, in a few lines;
        ``full=True``: also the system layout (groups, buckets, bands), the evaluator of F,
        boundary data and what runs where. Subclasses write their full text in
        ``_explain_full``."""
        text = self._explain_full()
        if full:
            return text
        head = text.splitlines()[0]
        eff = getattr(self, "effective_order", None) if self.scheme in _SCHEME_INFO else None
        lines = [head, "  scheme: " + scheme_description(self.scheme, eff)]
        if eff is not None and eff < _SCHEME_INFO[self.scheme][3]:
            # the start-up or the boundary data cap the observed order (audit
            # invariance): said where the order is
            lines.append("  " + self._effective_order_text(eff))
        if getattr(self, "_fused", None) is not None or getattr(self, "_sfused", None) is not None:
            lines.append("  F: fused kernels (f_backend='fused')")
        # fallbacks and accuracy notes of F are warnings: kept in the short text (
        # coefficient_time='step_start' is first order in time, "parity reduction not used")
        for note in (getattr(self, "_fused_note", ""), getattr(self, "_fc2d_note", "")):
            if note:
                lines.append("  " + note)
        # the boundary-data line carries the order of the scheme with time-dependent boundary
        # values (bc_time='step': about first order; 'stage': RK443 order 2): kept whole
        bc = self._bc_text().strip()
        if bc:
            lines.append("  " + bc.replace("\n  ", "\n  "))
        lines += ["  " + n for n in self._short_notes() if n]
        lines += self._restart_lines()
        lines.append(self._finite_text())
        return "\n".join(lines)

    def _restart_lines(self) -> list[str]:
        """explain() lines of the differences a restart was allowed to make (``allow=``)."""
        return ["  restarted with a declared change: " + c
                for c in getattr(self, "_restart_changes", None) or []]

    def _short_notes(self) -> list[str]:
        """Decisions and warnings that the short explain() keeps (projections applied to the
        solution, spurious-mode checks); subclasses add theirs."""
        rot = [self._rotation_text()] if getattr(self, "_rotation", None) is not None else []
        sym = getattr(getattr(getattr(self, "plan", None), "problem", None), "symmetry", None)
        if sym is None:
            return rot
        return rot + ["symmetry subspace: the state is restricted to it (it hides symmetry-breaking "
                "instabilities: check in the full space; explain(full=True) for the reduction)"]

    def _explain_full(self) -> str:
        """The full explain() text of this solver."""
        st = self._startup_text()
        return (f"IVPSolver(scheme={self.scheme}, dt={self.dt:g}, constant step{st}, "
                f"backend={self.backend})" + self._scheme_text() + "\n"
                + self.system.explain()
                + f"\n  F: pseudospectral {'NumPy' if self.backend == 'cpu' else 'CuPy (GPU)'} evaluator, products on each basis' declared "
                  "dealiased grid; linear solves: C++ bordered banded, batched per bucket"
                + ("" if getattr(self.evaluator, "factors", None) is None else
                   "\n  given functions in explicit terms: their values on that grid, read when this solver was built, as the "
                   "coefficients of the implicit terms; build a new one after a change")
                + ("" if self._fused is None else "\n" + self._fused_text())
                + (f"\n  {self._fused_note}" if getattr(self, "_fused_note", "") else "")
                + ("\n" + self._fc2d.explain() if getattr(self, "_fc2d", None) is not None else "")
                + (f"\n  {self._fc2d_note}" if getattr(self, "_fc2d_note", "") else "")
                + self._bc_text()
                + ("\n  " + self._rotation_text() if getattr(self, "_rotation", None) else "")
                + "\n" + self._explain_step_loop()
                + "".join("\n" + r for r in self._restart_lines())
                + "\n" + self._finite_text())

    #: class default for solvers whose __init__ does not set it (subclasses built elsewhere)
    _finite_every = FINITE_CHECK_EVERY

    def _check_finite(self, where: str) -> None:
        """The finite-state check of this solver (one reduction over the state), then the
        run-time resolution check (:meth:`_check_tails`); the distributed solver overrides it
        with a collective decision."""
        check_state_finite(self, where)
        if not getattr(self, "_tail_warned", False):
            self._check_tails()

    def _tail_plan(self) -> list | None:
        """(variable index, name, [(coord, axis, basis)]) of the unknowns the run-time
        resolution check measures; None when the plan has no direction to measure (declared by
        explain()). Polar and spherical plans (the disk libration example at Nr = 32 was 11 % off
        with no warning before this check): the directions of their full coefficient arrays, |m|, the
        radial index, l and |k_z| (``discretize.curvilinear_tails.state_axes``)."""
        if "_tail_dirs" in self.__dict__:
            return self._tail_dirs
        from ..discretize.curvilinear_tails import is_curvilinear
        from ..discretize.plan import Plan
        from ..ir.tails import axis_readable
        out = None
        plan = getattr(self, "plan", None)
        self._tail_units = None
        if is_curvilinear(plan) and hasattr(self.system, "var_shapes"):
            from ..discretize.curvilinear_tails import state_axes
            out = []
            taus = set(getattr(plan, "taus", ()) or ())
            for k, v in enumerate(self.system.variables):
                if v in taus or v.domain is None:
                    continue
                dirs = [(name, axis, ax) for name, axis, ax in
                        state_axes(plan, v, tuple(self.system.var_shapes[k])) if ax.size > 2]
                if dirs:
                    out.append((k, v.name, dirs))
        elif isinstance(plan, Plan) and not getattr(plan, "is_polar", False) \
                and not getattr(plan, "is_sphere", False):
            out = []
            taus = set(getattr(plan, "taus", ()) or ())
            coords = plan.domain.coordsys.coords
            for k, v in enumerate(self.system.variables):
                if v in taus or v.domain is None:
                    continue
                dirs = []
                for i, c in enumerate(coords):
                    b = v.domain.basis(c)
                    if b is None or b.size <= 2 or not axis_readable(b):
                        continue
                    dirs.append((c.name, v.rank + i, b))
                if dirs:
                    out.append((k, v.name, dirs))
        self._tail_dirs = out
        return out

    def _tail_arrays(self, names: frozenset) -> Any:
        """The coefficient arrays the check reads, by variable index (those of ``names``)."""
        return self.system.scatter(self.X, only=names)

    def _forcing_terms(self) -> Any:
        """The right-hand sides at this state, read term by term (``ForcingTerms``), or None when this solver has none to read."""
        from ..discretize.curvilinear_tails import ForcingTerms
        plan = getattr(self, "plan", None)
        ev, ncc, rv = (getattr(self, a, None) for a in ("evaluator", "_ncc", "_rhs_vars"))
        if plan is None or ev is None or ncc is None or rv is None:
            return None
        try:
            # the data of the solver's own right-hand side (F): its evaluator, its NCC and state
            # arrays on its device (CuPy on the GPU), never a host copy (a user function must see
            # the array type the solve gives it); only the maxima come back
            data = dict(ncc)
            data.update((v, c) for v, c in zip(self.system.variables,
                                               self.system.scatter(self.X, only=rv), strict=True)
                        if c is not None)
            params = dict(plan.params)
            if getattr(self, "time_parameter", None):
                params[self.time_parameter] = self.t
            return ForcingTerms(plan, data, ev, params)
        except Exception:  # noqa: BLE001 -- a refinement only: without it, judged on its size
            return None

    def _tail_elapsed(self) -> float:
        """Time since the state was set, at least one step: the rounding of the run adds up over it."""
        return max(float(self.t) - float(getattr(self, "_tail_t_start", 0.0)), float(self.dt or 0.0))

    def _forcing_noise(self, terms: Any, name: str, size: float, noise: frozenset, sizes: dict) -> str:
        """A note when the size of an unknown is at most the rounding of the terms that force it, accumulated over the run
        (OFFSET_ROUNDING eps x the largest term x the time elapsed, at least one step), or what the unknowns ``noise``,
        round-off themselves, feed it; "" when not, or when that forcing cannot be read. Such an unknown is round-off (a field
        fed only by a cancelling right-hand side: b of size 1e-18 beside its terms of size 1), and the tail of round-off says
        nothing. It is never compared with another unknown's size. ``terms``: :meth:`_forcing_terms`."""
        from ..tolerances import OFFSET_ROUNDING
        read = None if terms is None else terms.read(name, noise)
        if read is None:
            return ""
        units = getattr(self, "_tail_units", None)
        mass = getattr(units, "mass", {}).get(name) or 1.0
        push = getattr(units, "push", {})          # what round-off unknowns feed it through the left-hand side
        fed = read[1] + sum(push.get((name, m), 0.0) * sizes.get(m, 0.0) for m in noise)
        largest, fed = read[0] / mass, fed / mass  # in units of dt(name), whatever factor the equation is written with
        tau = IVPSolver._tail_elapsed(self)
        level = OFFSET_ROUNDING * (float(np.finfo(float).eps) * largest + fed) * tau
        if not (level > 0 and size <= level):
            return ""
        return (f"{name} (size {size:.1e}, its forcing terms {largest:.1e} over t = {tau:.3g}, "
                f"rounding {level:.1e}: round-off, not a field)")

    def _tail_solves(self) -> tuple:
        """What :meth:`_solve_pushes` needs of this solver: the (a, b) of the factors it holds, the columns of each unknown, and
        (a, b, e) -> solution of (a M + b L) x = (a M + b L) e, e and x as host arrays."""
        system, xp = self.system, getattr(self, "xp", np)
        of = np.asarray(getattr(system, "host", system).cols_obj)

        def back(a: float, b: float, e: np.ndarray) -> np.ndarray:
            e = xp.asarray(e)
            x = self._solve_state(a, b, a * (system.M @ e) + b * (system.L @ e))
            return x.get() if hasattr(x, "get") else np.asarray(x)

        return list(system._factors), {v.name: np.nonzero(of == j)[0] for j, v in enumerate(system.variables)}, back

    def _solve_pushes(self, m: str) -> dict:
        """{n: what one implicit solve leaves in the unknown n by rounding, per unit size of m}, for n whose equations do not
        hold m: the solve of (a M + b L) x = (a M + b L) e, e = +-1 in every coefficient of m and 0 elsewhere, should give 0 in
        n. The direct solve treats all the unknowns of a mode together, and a row exchange carries the rounding of one into the
        other although no equation does. Measured with the factors the run has used, once each: the first four, then only when
        the step has moved by a factor 2 (the start-up steps count, their rounding may stay)."""
        kept = self.__dict__.setdefault("_tail_pushes", {}).setdefault(m, {"at": [], "to": {}})
        try:
            keys, columns, back = self._tail_solves()
            for a, b in keys:
                if (a, b) in kept["at"] or (len(kept["at"]) >= 4 and any(max(a, q) < 2 * min(a, q) for q, _b in kept["at"])):
                    continue
                kept["at"].append((a, b))
                e = np.zeros(self.X.size, dtype=self.X.dtype)
                e[columns[m]] = np.random.default_rng(1).choice([-1.0, 1.0], columns[m].size)
                x = abs(back(a, b, e))
                for n, own in columns.items():
                    size = float(x[own].max(initial=0.0))
                    if n != m and np.isfinite(size):
                        kept["to"][n] = max(kept["to"].get(n, 0.0), size)
        except Exception:  # noqa: BLE001 -- a refinement only: without it, judged on its size
            pass
        return kept["to"]

    def _solve_noise(self, name: str, sizes: dict) -> str:
        """A note when the size of an unknown is at most what the implicit solves of the run leave in it by rounding
        (RUN_SOLVE_ROUNDING x the number of steps made x one solve), from the unknowns whose equations hold it while its own do not hold them (:meth:`_solve_pushes`); "" when not."""
        units = self._tail_units
        givers = [m for m in units.keys() & sizes.keys()
                  if m != name and units.cls[m] == units.cls[name] and m not in units.feeds[name]]
        left = sum(IVPSolver._solve_pushes(self, m).get(name, 0.0) * sizes[m] for m in givers)
        steps = max(int(self.iteration) - int(getattr(self, "_tail_it_start", 0)), 1)      # made, not time / dt: dt may have changed
        if not (left > 0 and sizes[name] <= RUN_SOLVE_ROUNDING * steps * left):
            return ""
        return (f"{name} (size {sizes[name]:.1e}, one implicit solve leaves {left:.1e} in it by rounding, {steps} steps: "
                "round-off, not a field)")

    def _round_off(self, sizes: dict, wanted: str, search: dict) -> str:
        """Why the tail of ``wanted`` cannot be told from rounding, by its own equations; "" when it can. Asked only when a tail
        is about to be warned. The size of another unknown is no proof, and neither is a ratio of two sizes in the units of the
        user (a concentration of 1e-10 beside a temperature of 300, neither in the equation of the other). Round-off is:
        - below RUN_TAIL_FLOOR of the largest unknown that its own equations depend on through the left-hand sides, in the
          units of the equations (``run_units``: the pressure and the velocity of a layer at rest);
        - what the implicit solve leaves in it from an unknown whose equation holds it, when its own do not hold that one: this
          rounding is measured (``_solve_noise``), since the sizes alone say nothing;
        - at most the rounding of its own right-hand side, or what such unknowns feed it (``_forcing_noise``).
        ``search``: kept by the caller during one check, so that the right-hand sides are read once for all the unknowns.
        A plan without groups gives no units of the equations: there an unknown below RUN_TAIL_FLOOR of the largest of the
        state is not judged; it is named, never passed as resolved. On a mapped box the right-hand side is not read."""
        plan = getattr(self, "plan", None)
        if not (hasattr(plan, "groups") and hasattr(plan, "matrices")):
            top = max(sizes.values(), default=0.0)
            x = sizes[wanted]
            return f"{wanted} (size {x:.1e} beside {top:.1e})" if x <= RUN_TAIL_FLOOR * top else ""
        if not search:
            search.update(out={}, terms=None, read=False, tried=set(), ended=False)
            if getattr(self, "_tail_units", None) is None:
                from ..discretize.curvilinear_tails import run_units
                self._tail_units = run_units(plan)
            units = self._tail_units
            for n in units.keys() & sizes.keys():
                top = max(sizes[m] * units[m] for m in units.keys() & sizes.keys()
                          if units.cls[m] == units.cls[n] and (m == n or m in units.feeds[n]))
                level = sizes[n] * units[n] / top if top > 0 else 1.0
                if level <= RUN_TAIL_FLOOR:
                    search["out"][n] = f"{n} ({level:.1e} of an unknown its equations couple it to, in their units)"
        out = search["out"]

        def explained(n: str) -> bool:
            if n not in search["tried"]:              # the solve does not depend on what the search has found
                search["tried"].add(n)
                note = IVPSolver._solve_noise(self, n, sizes) if n in self._tail_units else ""
                if note:
                    out[n] = note
                    return True
            if not search["read"]:
                search["terms"], search["read"] = IVPSolver._forcing_terms(self), True
            note = IVPSolver._forcing_noise(self, search["terms"], n, sizes[n], frozenset(out), sizes)
            if note:
                out[n] = note
            return bool(note)

        found = wanted not in out and not search["ended"]
        while found:                         # what round-off feeds is round-off: until nothing is added
            found = False
            for n in sorted(sizes.keys() - out.keys(), key=lambda q: (q != wanted, q)):
                if explained(n):
                    found = n != wanted
                    if n == wanted:
                        break
            else:
                search["ended"] = not found
        return out.get(wanted, "")

    def _check_tails(self) -> None:
        """Run-time resolution check (RUN_TAIL_TOL): the relative
        spectral tail of each unknown along each direction, from the coefficients in memory (one
        reduction per unknown and direction; on the GPU the small envelopes come back in one
        transfer, at the cadence of the finite check, which already synchronizes). Warns once
        per solver; a detection, never a change."""
        dirs = self._tail_plan()
        if not dirs:
            return
        import math

        from ..discretize.curvilinear_tails import ragged_tail, short_rows_text
        from ..ir.tails import axis_envelopes, envelope_floor, judge_envelope, tail_window, wall_tail
        xp = getattr(self, "xp", np)
        cs = self._tail_arrays(frozenset(n for _k, n, _d in dirs))
        envs, meta = [], []
        for k, name, dd in dirs:
            a = xp.abs(cs[k])
            for cname, axis, b in dd:
                rr = getattr(b, "rows", None)
                if rr is not None:     # ragged radial rows (disk, ball): one envelope per row
                    e = xp.moveaxis(a, (rr.axis, axis), (0, 1)).reshape(
                        a.shape[rr.axis], a.shape[axis], -1).max(axis=2).reshape(-1)
                else:
                    e = xp.moveaxis(a, axis, 0).reshape(a.shape[axis], -1).max(axis=1)
                envs.append(e)
                meta.append((name, cname, b))
        host = xp.concatenate(envs)
        host = host.get() if hasattr(host, "get") else np.asarray(host)
        rows, pos = [], 0
        for (name, cname, b), e in zip(meta, envs, strict=True):
            n = int(e.shape[0])
            rr = getattr(b, "rows", None)
            if rr is not None:
                H = host[pos:pos + n].reshape(rr.lengths.size, -1)
                pos += n
                rows.append((name, cname, b, H, float(H.max()) if H.size else 0.0))
                continue
            for env in axis_envelopes(b, host[pos:pos + n]):     # one per piece of a compound axis
                rows.append((name, cname + env.where, b, env, env.largest))
            pos += n
        top = max((emax for *_r, emax in rows), default=0.0)
        if not math.isfinite(top) or not top > 0:
            return

        def judged(n: int) -> bool:
            """A window of the last 10 % of n coefficients to judge (the rule below)."""
            return n - tail_window(n) >= 1 and (tail_window(n) >= RUN_TAIL_MIN_MODES
                                                or n >= RUN_TAIL_SHORT_MODES)

        bad, short, offset, constant = [], [], [], []
        noise: dict = {}                   # tails that rounding explains: not judged, and named
        few_modes = []                     # nothing seen, on too few coefficients to conclude
        wall = []                          # resolved by the envelope tail, not by the wall tail
        sizes: dict = {}
        for name, _c, _b, _e, emax in rows:
            sizes[name] = max(sizes.get(name, 0.0), emax)
        known: dict = {}
        search: dict = {}                  # one search for the whole check (cost: a few right-hand sides, not one per unknown)

        def round_off(nm: str) -> bool:
            """Whether the unknown about to be warned is too small to be told from rounding (then named)."""
            if nm not in known:
                known[nm] = IVPSolver._round_off(self, sizes, nm, search)      # self: also a mapped box
            if known[nm]:
                noise[nm] = known[nm]
            return nm in noise

        for name, cname, b, env, emax in rows:
            if not emax > 0 or name in noise:
                continue
            rr = getattr(b, "rows", None)
            if rr is not None:         # each row over its own length
                j, few = ragged_tail(env, rr, judged, RUN_TAIL_TOL)
                if few:
                    short.append(f"{name} along {cname} for {short_rows_text(rr, few)}")
                if j is None:          # no row to judge, or a constant
                    continue
                row = f"row {rr.label} = {int(rr.keys[j.at])} of {int(rr.lengths[j.at])} coefficients"
                if (j.bad or not (j.judged or j.constant)) and round_off(name):
                    continue
                if not j.judged:
                    (constant if j.constant else offset).append(
                        f"{name} along {cname} (N = {b.size}; {row}): {j.text()}")
                elif j.bad:
                    bad.append(f"{name} along {cname}: {j.text()} (N = {b.size}; {row})")
                elif tail_window(int(rr.lengths.max())) < RUN_TAIL_MIN_MODES:
                    few_modes.append(f"{name} along {cname} (N = {b.size})")
                continue
            # a tail window that covers every mode number holds the mean too: its "tail" is 1
            # whatever the data (earlier versions: a constant on N = 4 Fourier modes,
            # M = 2, was "under-resolved, tail 1.0"): not judged, like a too-short window
            E, size = env.E, env.size
            if not env.judgeable or (env.modes < RUN_TAIL_SHORT_MODES
                                     and env.window < RUN_TAIL_MIN_MODES):
                self._tail_none = False        # a whole direction left out: no "none so far"
                short.append(f"{name} along {cname} (N = {size})")
                continue
            # the measured tail is reported; the rounding of a large mean decides whether it can
            # be judged (conatus.ir.tails.judge_tails): under-resolved only above it, not judged
            # where it spans the threshold or the variation is not above it
            j = judge_envelope(E, RUN_TAIL_TOL)
            if (j.bad or not (j.judged or j.constant)) and round_off(name):
                continue
            if not j.judged:
                (constant if j.constant else offset).append(
                    f"{name} along {cname} (N = {size}): {j.text()}")
                continue
            if j.bad:
                bad.append(f"{name} along {cname}: {j.text()} (N = {size})")
                continue
            if env.modes >= RUN_TAIL_SHORT_MODES and env.adds_up:
                # the rounding of a mean may sit on each coefficient of the last quarter
                wt = wall_tail(E)
                if wt - (E.size // 4) * envelope_floor(E) > RUN_WALL_TAIL_TOL and not round_off(name):
                    wall.append(f"{name} along {cname}: wall tail {wt:.1e}, {j.text()} (N = {size})")
                    continue
            if env.window < RUN_TAIL_MIN_MODES:
                few_modes.append(f"{name} along {cname} (N = {size})")
        self._tail_few = "; ".join(dict.fromkeys(few_modes))
        if offset and not getattr(self, "_tail_offset", None):
            # (hunt d05h D05H-4): under an offset 1e12 times its variation an
            # unresolved run had tail 0.0 and no warning; the rounding of the offset is above the
            # threshold, so no verdict can be given: said once, warned once
            self._tail_offset = ("not judged (the rounding of a large mean spans RUN_TAIL_TOL "
                                 f"= {RUN_TAIL_TOL:g} of the variation, or the variation is not "
                                 "above it): " + "; ".join(offset))
            from ..errors import UnderResolvedWarning, _warn_user
            _warn_user(f"the resolution of the run cannot be judged at t = {self.t:.6g}: "
                       + "; ".join(offset) + f": the rounding of the mean spans RUN_TAIL_TOL = "
                       f"{RUN_TAIL_TOL:g}, or the variation is not above it, so the tail cannot "
                       "be told from that rounding. Write the unknown without its constant part "
                       "(a perturbation about the mean) to have it judged. Warned once; recorded "
                       "by explain().", UnderResolvedWarning)
        if constant and not getattr(self, "_tail_constant", None):
            self._tail_constant = ("not judged, a variation not above the rounding of its mean "
                                   "(a constant to rounding): "
                                   + "; ".join(constant))
        self._tail_noise = ("not judged, too small for a large tail to be told from rounding (compare two values of N): "
                            + "; ".join(noise.values()) if noise else "")
        if short and not getattr(self, "_tail_short", None):
            self._tail_short = (f"not judged (fewer than {RUN_TAIL_SHORT_MODES} modes): "
                                + "; ".join(short))
        if wall and not bad and not getattr(self, "_tail_wall", None):
            self._tail_wall = (f"thin layer or fine structure under-resolved at t = {self.t:.6g} (iteration "
                               f"{self.iteration}): " + "; ".join(wall) + " (warned once)")
            from ..errors import UnderResolvedWarning, _warn_user
            _warn_user(
                f"a thin layer or a fine structure of the run may be under-resolved at t = {self.t:.6g}: "
                + "; ".join(wall) + f" (wall tail above RUN_WALL_TAIL_TOL = {RUN_WALL_TAIL_TOL:g}: "
                "what the last coefficients can add up to at a wall, over the variation; an estimate "
                "of the error there, not a bound). Compare with a run at a larger N along this "
                "direction. Warned once; recorded by explain().", UnderResolvedWarning)
        if bad:
            self._tail_warned = True
            self._tail_note = (f"under-resolved at t = {self.t:.6g} (iteration {self.iteration}): "
                               + "; ".join(bad))
            from ..errors import UnderResolvedWarning, _warn_user
            from ..discretize.plan import more_modes
            # the tail is an indicator, not an error bound (on a
            # shell wall layer the error was 10 to 120 times the tail; the same measure on a
            # Chebyshev axis): the sentence says so instead of "not resolved to better than about
            # the tail itself". resolution_report refuses polar and spherical plans: not named there
            how = more_modes(getattr(self, "plan", None), "resolution_report(sim.plan, sim.solver)", bad)
            _warn_user(
                f"the run is under-resolved at t = {self.t:.6g}: " + "; ".join(bad)
                + f" (relative spectral tail above RUN_TAIL_TOL = {RUN_TAIL_TOL:g}; an amplitude: "
                "the largest of the last 10 % of the coefficients over the largest variation). The error "
                "may be of that order; the tail is an indicator, not an error bound (near a wall layer the "
                f"error can be 10 to 100 times larger). To reduce it, {how}. Warned once; recorded by "
                "explain().",
                UnderResolvedWarning)

    def _finite_text(self) -> str:
        """explain() line of the finite-state check."""
        if not self._finite_every:
            return ("  finite-state check: off (check_finite=False): a blown-up run steps on "
                    "with NaN values")
        dflt = " (default)" if self._finite_every == FINITE_CHECK_EVERY else ""
        text = (f"  finite-state check: every {self._finite_every} steps{dflt}, at the end of "
                "each run call and before each checkpoint/output write (NaN/inf -> "
                "NumericalError naming step, time and unknown; check_finite=False turns it off)")
        return text + self._tail_text()

    def _tail_text(self) -> str:
        """explain() lines of the run-time resolution check: what it found, or why it did not judge."""
        text, few = "", getattr(self, "_tail_few", "")
        if getattr(self, "_tail_note", None):
            text += f"\n  resolution check: {self._tail_note} (warned once; no unknown is checked after this time)"
        elif self._tail_plan():
            text += (f"\n  resolution check: with the finite-state check, the relative spectral "
                     f"tail of each unknown and direction above {RUN_TAIL_TOL:g} warns once"
                     + ("" if getattr(self, "_tail_wall", None) or few or not getattr(self, "_tail_none", True)
                     or getattr(self, "_tail_noise", "")
                        else " (none so far)")
                     + "; the tail is an indicator, not an error bound (near a wall "
                     "layer the error can be 10 to 100 times the tail: a Chebyshev, Legendre, Hermite "
                     f"or Laguerre direction also warns when its wall tail exceeds {RUN_WALL_TAIL_TOL:g}; the "
                     "radius of a disk or a ball has no such check)")
            if few:
                text += ("\n  resolution check: not judged, too few modes for a small tail to mean that "
                         f"the run is resolved (a large one would have warned): {few}; compare two "
                         "values of N")
        else:
            text += ("\n  resolution check: not judged, no spectral direction to measure in this plan; "
                     "compare two values of N")
        if getattr(self, "_tail_wall", None):
            text += f"\n  resolution check: {self._tail_wall}"
        if getattr(self, "_tail_offset", None):
            text += f"\n  resolution check: {self._tail_offset}"
        if getattr(self, "_tail_noise", None):
            text += f"\n  resolution check: {self._tail_noise}"
        if getattr(self, "_tail_constant", None):
            text += f"\n  resolution check: {self._tail_constant}"
        if getattr(self, "_tail_short", None):       # directions left out (earlier versions: this
            text += f"\n  resolution check: {self._tail_short}"   # line used to break the chain)
        return text

    def _fused_text(self) -> str:
        """explain() of the fused evaluator; in a reflection subspace with the 2D pipeline, the
        parity-reduced evaluator is only the fallback (F runs on the full grid, restricted): it
        used to be printed as if it computed F ("products on the half grid")."""
        txt = self._fused.explain()
        fz = getattr(self, "_fc2d_fused", None)
        if getattr(self, "_fc2d", None) is not None and fz is not None and fz is not self._fused:
            txt = ("fallback evaluator of F (not used while the 2D pipeline below runs): "
                   + txt)
        return txt

    def _explain_step_loop(self) -> str:
        """How one step is executed (what runs where), for explain()."""
        if self.backend != "cuda":
            return ("  step loop: Python loop over steps, NumPy array operations for the IMEX "
                    "right-hand sides, C++ banded solves per bucket")
        rhs = {"rk": "RK stage right-hand side MX0 + sum dt a F - dt h L X",
               "sbdf": "SBDF right-hand side sum c F - (a/dt) M X",
               "cn": "CN multistep right-hand side sum c F - (a/dt) M X - b L X"}[self.family]
        return ("  step loop: Python loop over steps; step() launches every kernel from the host, "
                "run_graph(n) captures one step as a CUDA graph and replays it once per step "
                "(same kernels, same arithmetic; constant dt, F independent of t)\n"
                f"  per stage: {rhs} in one kernel for real float64 states (M X and L X applied "
                "inside it, roundings "
                "identical to the array operations; timestep/lincomb.py), then the batched solve")
