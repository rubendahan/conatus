"""Time integration of a native IVP on a mapped domain (:class:`TerrainSimulation`, built by
``Model.simulate`` on a :class:`~conatus.model.terrain.MappedBox`). It steps the coupled sparse
operators of :class:`~conatus.discretize.terrain_plan.TerrainPlan`; split out of that module, which
keeps the name importable (a lazy alias: the model layer imports the discretization, not the
reverse)."""
from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse.linalg as spla

from ..discretize.conditioning import JUDGED_STEPS, judge_coefficients
from ..discretize.compiler import _comps
from ..errors import DtypeError, InputTypeError, OptionError, RankError, ResolutionError, UnsupportedError
from ..ir import expr as E
from ..discretize.terrain_plan import TerrainPlan
from ..reference.evaluate import on_grid
from .model import ncc_options
from .compiler import _coord_args, _on_all_grids

_DOC = "docs/site/guide/mapped.md"

__all__ = ["TerrainSimulation"]


class TerrainSimulation:
    """Time integration of a native IVP on a mapped domain (``Model.simulate``).

    M dX/dt + L X = F(X, t) with L, M the coupled sparse operators (metric implicit) and F the
    right-hand sides evaluated on the dealiased physical grid. Schemes: SBDF1-4 (startup
    ``lower_order``: orders 1..q-1 for the first steps, declared) and RK111/RK222/RK443 (IMEX
    Runge–Kutta, same tableaux as the flat solver). Rows of equations without time derivative
    (boundary conditions, constraints) are imposed at the stage time with their data
    (``bc_time="stage"`` convention). One sparse LU per distinct implicit coefficient."""

    SCHEMES = ("SBDF1", "SBDF2", "SBDF3", "SBDF4", "RK111", "RK222", "RK443")


    # checkpoints (critic review of the invariance audit: these were AttributeErrors)
    def _no_checkpoint(self, what: str):
        raise UnsupportedError(f"{what} on a mapped domain: the mapped-box stepper has no "
                               "checkpoint format yet",
                               why="its state and multistep history are not written by "
                                   "cn.io (an exact restart needs both)",
                               fix="run the mapped case in one job, or record the fields you "
                                   "need with sim.grid(...) / cn.runs.track(...).save_field",
                               doc="docs/site/guide/mapped.md")

    def save(self, *args, **kw):
        """Refused: no checkpoint format for the mapped-box stepper (UnsupportedError)."""
        self._no_checkpoint("save()")

    def restart(self, *args, **kw):
        """Refused: no checkpoint format for the mapped-box stepper (UnsupportedError)."""
        self._no_checkpoint("restart()")

    def checkpoints(self, *args, **kw):
        """Refused: no checkpoint format for the mapped-box stepper (UnsupportedError)."""
        self._no_checkpoint("checkpoints()")

    def resume_or_start(self, *args, **kw):
        """Refused: no checkpoint format for the mapped-box stepper (UnsupportedError)."""
        self._no_checkpoint("resume_or_start()")

    # the rest of the Simulation API (sim.evaluate was a bare AttributeError)
    def _not_here(self, what: str, fix: str):
        raise UnsupportedError(f"{what} on a mapped domain: not implemented by the mapped-box "
                               "stepper", why="TerrainSimulation steps the coupled sparse "
                               "operators of the mapped plan; the output, diagnostics and "
                               "dynamical-systems layers of Simulation are written for the "
                               "unmapped plans", fix=fix, doc="docs/site/guide/mapped.md")

    def evaluate(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("evaluate()", "sim.grid(name) and sim.coordinate(name), then NumPy on the "
                       "physical grid")

    def output(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("output()", "record sim.grid(...) yourself between sim.run(steps=...) calls")

    def properties(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("properties()", "compute the quantity from sim.grid(...) between runs")

    def watch(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("watch()", "cn.runs.track(...) around the run, saving sim.grid(...)")

    def unwatch(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("unwatch()", "nothing to undo: watch() is refused here")

    def particles(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("particles()", "a flat Box, or integrate tracers from sim.grid(...)")

    def dye(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("dye()", "declare the dye as a scalar unknown of the model")

    def cfl(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("cfl()", "estimate dt from max |u| on sim.grid(...) and the grid spacing")

    def flowmap(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("flowmap()", "a flat Box")

    def nlop(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("nlop()", "a flat Box")

    def lyapunov(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("lyapunov()", "a flat Box")

    def methods(self, *args, **kw):
        """Refused on a mapped domain (UnsupportedError)."""
        self._not_here("methods()", "sim.explain() states the scheme and the operators")

    def __init__(self, comp: Any, *, scheme: str, dt: float, backend: str = "cpu",
                 **kw: Any) -> None:
        if backend != "cpu":
            raise UnsupportedError(f"backend={backend!r} on a mapped domain",
                                   why="the coupled sparse solve of the mapped discretization runs "
                                       "on the CPU only", fix='backend="cpu"', doc=_DOC)
        if scheme not in self.SCHEMES:
            raise OptionError(f"scheme={scheme!r} on a mapped domain",
                              fix="one of " + ", ".join(self.SCHEMES), doc=_DOC)
        bc_time = kw.pop("bc_time", "auto")
        if bc_time in ("rk", "step"):
            raise UnsupportedError(
                f"bc_time={bc_time!r} on a mapped domain",
                why="the mapped stepper imposes time-dependent boundary data at the stage times "
                    "only (the 'rk' variant of the flat solvers and the Dedalus 'step' convention "
                    "are not implemented here)",
                fix='bc_time="stage" (or leave the default "auto", which resolves to "stage")',
                doc=_DOC)
        if bc_time not in ("auto", "stage"):
            raise OptionError(f"bc_time={bc_time!r}", fix='"auto" or "stage"', doc=_DOC)
        # resolved mode (as solver.bc_time of the flat solvers) and the reason of an "auto" fallback
        self.bc_time = "stage"
        self._bc_note = ("" if bc_time == "stage" else
                         ' (bc_time="auto": the "rk" variant is not implemented on a mapped domain)')
        nkw = ncc_options(kw)
        from ..timestep.integrator import finite_cadence
        # finite-state check: same option and cadence as IVPSolver
        self._finite_every = finite_cadence(kw.pop("check_finite", True), "simulate()")
        extra = set(kw) - {"ncc_cutoff", "ncc_tail_tol"}
        if extra:
            raise OptionError(f"simulate(): option(s) {sorted(extra)} not supported on a mapped "
                              "domain", doc=_DOC)
        # finite: dt=inf passed "dt > 0"
        if isinstance(dt, bool) or not (isinstance(dt, numbers.Real) and math.isfinite(dt) and dt > 0):
            raise OptionError(f"dt={dt!r}: a finite positive number is required", doc=_DOC)
        self.compiled = comp
        self.problem = comp.problem
        reg = getattr(comp.model, "_register", None)
        if reg is not None:                        # sim.id; named by later parameter changes
            reg(self)
        self.plan: TerrainPlan = comp.discretize(**nkw)
        self.scheme, self._dt = scheme, float(dt)
        P = self.plan
        P.check()
        gm = P.matrices()
        judge_coefficients(P, False, 1 / (JUDGED_STEPS * self._dt))
        from ..resolution import check_given_data
        self._late_sizes: dict = {}
        self._late_data = check_given_data(P, self._late_sizes)    # judged with the first state
        self.L, self.M = gm.L.tocsr(), gm.M.tocsr()
        self.X = np.zeros(P.ncol, dtype=complex)
        # the clock is t0 + it dt (as IVPSolver), never summed: t += dt drifted to
        # 99.9999999999986 after 1000 steps of 0.1 (0.5.2); dt is fixed here
        self._t0, self._t, self._it = 0.0, 0.0, 0
        self._tname = comp.time.name if getattr(comp, "time", None) is not None else None
        if self._tname is not None and any(
                self._tname in {p.name for p in eq.lhs.free_parameters()}
                for eq in self.problem.equations):
            raise UnsupportedError(
                f"a left-hand side depends on the time {self._tname} on a mapped domain",
                why="the coupled operator is factorized once per implicit coefficient; an "
                    "operator that changes in time would need a factorization per stage",
                fix=f"move the {self._tname}-dependent terms to the right-hand side (explicit)",
                doc=_DOC)
        # equations without time derivative: their rows are imposed at the stage time
        self.static = []
        for i, eq in enumerate(self.problem.equations):
            if not any(isinstance(n, E.TimeDerivative) for n in eq.lhs.walk()):
                if E.as_expr(eq.rhs).free_fields() & P.V:
                    raise UnsupportedError(f"equation [{i}] has no time derivative but its right "
                                           "side depends on the unknowns", doc=_DOC)
                self.static.append(i)
        mask = np.zeros(P.nrow, dtype=bool)
        for (i, c), r0 in P.eq_off.items():
            if i in self.static:
                mask[r0:r0 + P.rows(*P.eq_space[(i, c)])] = True
        self._static_rows = mask
        self._lu: dict = {}
        self._hist: list = []         # SBDF history of (X, F)
        self._initial_notes: list[str] = []

    # -- state ------------------------------------------------------------------------------
    @property
    def effective_order(self) -> int:
        """Global order of this run (audit invariance on the flat
        solvers): the scheme's order, capped at 2 for SBDF3/SBDF4 (the start-up is always
        lower-order here) and for RK443 with time-dependent boundary data (imposed at the stage
        times: its stage order 2). Measured on the manufactured mapped diffusion problem of
        tests/model/test_mapped_box.py: SBDF3 2.01, SBDF4 2.03, RK443 1.97."""
        from ..timestep.integrator import _SCHEME_INFO
        p = _SCHEME_INFO[self.scheme][3]
        if self.scheme.startswith("SBDF"):
            p = min(p, 2)
        if self.scheme == "RK443" and self._tname is not None and any(
                self._tname in {q.name for q in E.as_expr(self.problem.equations[i].rhs)
                                .free_parameters()} for i in self.static):
            p = min(p, 2)
        return p

    @property
    def t(self) -> float:
        """Current simulation time."""
        return self._t

    @property
    def dt(self) -> float:
        """Time step (fixed at ``simulate``)."""
        return self._dt

    @property
    def iteration(self) -> int:
        """Number of steps taken."""
        return self._it

    def initial(self, *, check: bool = True, **values: Any) -> TerrainSimulation:
        """Initial state by unknown name: callables of the coordinate names (physical z) or
        numbers; unknowns not given start at zero. A callable is compared between the grid points with
        what the modes hold of it (one ``InitialDataWarning`` above ``SOLVE_DATA_PROBE_TOL``, never a
        refusal; ``check=False`` skips it); ``explain()`` says what was compared."""
        from ..resolution import SOLVE_DATA_PROBE_TOL, _drop_rounding, data_alias_probe
        notes, found, noise, largest = [], [], {}, 0.0
        P = self.plan
        names = tuple(c.name for c in P.coords)
        grids = P.physical_grid(False)
        for k, v in values.items():
            f = self.compiled.fields.get(k)
            if f is None or f not in P.V:
                raise OptionError(f"initial({k}=...): not an unknown", doc=_DOC)
            fn = _on_all_grids(v, _coord_args(v, names, f"initial {k}"), names) if callable(v) else None
            val = on_grid(fn(*grids) if fn else v, f.rank, tuple(cs.dim for cs in f.tensorsig) + grids[0].shape, f, fn)
            # refused rather than cast or hidden (a deliberate small imaginary
            # part of real data was dropped by grid(); non-finite data as everywhere else)
            if not np.all(np.isfinite(val)):
                raise InputTypeError(f"initial({k}=...): non-finite values on the grid", doc=_DOC)
            if f.dtype.kind != "c" and np.iscomplexobj(val) and np.any(val.imag != 0):
                raise DtypeError(f"initial({k}=...): complex values (max |imag| = "
                                 f"{float(np.abs(val.imag).max()):.3e}) for the real unknown {k}",
                                 fix="pass real data (the unknowns of a native model are real)",
                                 doc=_DOC)
            largest = max(largest, float(np.abs(val).max(initial=0.0)))
            for c in _comps(f.tensorsig):
                g = val[c] if c else val
                o = P.var_off[(f, c)]
                vec = P.forward(g, False, True)
                self.X[o:o + vec.size] = vec
            if check and fn:         # after the values of the run are taken
                found += data_alias_probe(P, notes, {f: fn}, noise)
        found, dropped = _drop_rounding(found, noise, largest)
        lost = [f"{name} along {c}: misfit {x:.1e} of the variation between the grid points (N = {n})"
                for name, c, n, x in found]
        notes += dropped
        self._hist = []
        self._initial_notes = [s.replace("given ", "initial data of ", 1) for s in notes] + lost
        self._judge_late_data(largest)
        if lost:
            from ..errors import InitialDataWarning, _warn_user
            _warn_user("initial data not resolved by the grid: " + "; ".join(lost) + " (above "
                       f"SOLVE_DATA_PROBE_TOL = {SOLVE_DATA_PROBE_TOL:g}). The run starts from the values at the "
                       "grid points; raise N if this is not a deliberate coarse resolution "
                       "(initial(..., check=False) silences it)", InitialDataWarning)
        return self

    def _judge_late_data(self, largest: float) -> None:
        """Given data that are the rounding of their own evaluation (wall values that are zero in exact
        arithmetic): named by explain() when negligible beside the largest value of the initial state, warned
        otherwise."""
        from ..resolution import _aliased_text, _drop_rounding, warn_aliased
        held, self._late_data = self._late_data, []
        held, dropped = _drop_rounding(held, self._late_sizes, largest)
        self._initial_notes += dropped
        warn_aliased(_aliased_text(held))

    def coeffs(self, name: str) -> dict:
        """Coefficients of unknown ``name``: {component: vector of the coupled layout}, copies
        (``plan.split`` gives views of the state: an in-place change of the returned arrays
        used to change the simulation's state)."""
        return {c: v.copy() for c, v in self.plan.split(self.X)[name].items()}

    def grid(self, name: str) -> np.ndarray:
        """Values of unknown ``name`` on the N-point grid (x_j, xi_l)."""
        return self.plan.to_grid(name, self.coeffs(name))

    def coordinate(self, name: str) -> np.ndarray:
        """Physical coordinate ``name`` on the grid of :meth:`grid` (z depends on x)."""
        names = [c.name for c in self.plan.coords]
        if name not in names:
            raise OptionError(f"coordinate({name!r}): not a coordinate of the mapped domain",
                              fix="coordinates: " + ", ".join(names), doc=_DOC)
        return self.plan.physical_grid(False)[names.index(name)]

    # -- run-time resolution check: the one of IVPSolver, on the coefficients of the mapped plan ----
    _tail_warned, _tail_units, _tail_none = False, None, True

    def _tail_plan(self) -> list:
        """(variable index, name, directions) of the unknowns to measure (``IVPSolver._tail_plan``)."""
        if "_tail_dirs" not in self.__dict__:
            P, out = self.plan, []
            for k, v in enumerate(P.variables):
                dirs = [] if v in P.taus else [d for d in P.tail_axes(v) if d[2].size > 2]
                if dirs:
                    out.append((k, v.name, dirs))
            self._tail_dirs = out
        return self._tail_dirs

    def _tail_arrays(self, names: frozenset) -> dict:
        """Coefficient arrays by variable index (``TerrainPlan.tail_array``)."""
        parts = self.plan.split(self.X)
        return {k: self.plan.tail_array(v, parts[v.name])
                for k, v in enumerate(self.plan.variables) if v.name in names}

    def _tail_solves(self) -> tuple:
        """The factors held, the columns of each unknown and a solve on given data (``IVPSolver._tail_solves``)."""
        columns = {n: np.concatenate(list(at.values())) for n, at in self.plan.split(np.arange(self.X.size)).items() if at}
        return list(self._lu), columns, lambda a, b, e: self._solve(a, b, a * (self.M @ e) + b * (self.L @ e))

    def _check(self, where: str) -> None:
        """The finite-state check, then the resolution check until it has warned."""
        from ..timestep.integrator import IVPSolver, check_state_finite
        check_state_finite(self, where)
        if not self._tail_warned:
            IVPSolver._check_tails(self)

    # -- stepping ---------------------------------------------------------------------------
    def _F(self, X: np.ndarray, t: float) -> np.ndarray:
        P = self.plan
        if self._tname is not None:
            P.params[self._tname] = t
        P.set_state({k: X[o:o + P.rows(*P.var_space[k])] for k, o in P.var_off.items()})
        return P.rhs_vector()

    def _g(self, t: float) -> np.ndarray:
        P = self.plan
        if self._tname is not None:
            P.params[self._tname] = t
        P.set_state({k: np.zeros(P.rows(*P.var_space[k]), dtype=complex) for k in P.var_off})
        return P.rhs_vector(lambda i: i in self.static)

    def _solve(self, a: float, b: float, rhs: np.ndarray) -> np.ndarray:
        key = (a, b)
        if key not in self._lu:
            A = (a * self.M + b * self.L).tocsc()
            try:
                self._lu[key] = spla.splu(A)
            except RuntimeError as err:
                raise RankError(f"mapped domain: the implicit system is singular ({err})") from None
        return self._lu[key].solve(rhs)

    def step(self) -> None:
        """One step of the declared scheme (boundary and constraint rows at the stage time)."""
        if self._late_data:                  # no initial(): the run starts from zero
            self._judge_late_data(0.0)
        dt, t = self._dt, self._t
        X = self.X
        if self.scheme.startswith("SBDF"):
            q = min(int(self.scheme[-1]), len(self._hist) + 1)
            from ..timestep.integrator import sbdf_coefficients
            a, c = sbdf_coefficients(q)
            Fn = self._F(X, t)
            hist = [(X, Fn)] + self._hist
            rhs = np.zeros_like(X)
            for j in range(1, q + 1):
                Xj, Fj = hist[j - 1]
                rhs += dt * c[j] * Fj - a[j] * (self.M @ Xj)
            rhs[self._static_rows] = dt * self._g(t + dt)[self._static_rows]
            Xn = self._solve(a[0], dt, rhs)
            self._hist = hist[:3]
        else:
            from ..timestep.integrator import rk_tableau
            A, H, cc = rk_tableau(self.scheme)
            s = len(cc)
            Xs, Fs, LXs = [X], [], []
            MX0 = self.M @ X
            for i in range(1, s):
                Fs.append(self._F(Xs[i - 1], t + cc[i - 1] * dt))
                LXs.append(self.L @ Xs[i - 1])
                rhs = MX0.copy()
                for j in range(i):
                    if A[i][j]:
                        rhs += dt * A[i][j] * Fs[j]
                    if H[i][j] and j < i:
                        rhs -= dt * H[i][j] * LXs[j]
                hii = H[i][i]
                rhs[self._static_rows] = dt * hii * self._g(t + cc[i] * dt)[self._static_rows]
                Xs.append(self._solve(1.0, dt * hii, rhs))
            Xn = Xs[-1]
        self.X = Xn
        self._it += 1
        self._t = self._t0 + self._it * dt

    def run(self, until: float | None = None, *, steps: int | None = None,
            callback: Callable | None = None, every: int | None = None) -> TerrainSimulation:
        """Advance to ``until`` (a whole number of steps) or by ``steps``; ``callback(sim)`` every
        ``every`` steps."""
        from ..timestep.integrator import check_callback, check_steps
        if (until is None) == (steps is None):     # with a fix line
            raise OptionError("run(): give until= or steps=" + ("" if until is None else ", not both"),
                              fix="run(until=<end time, a whole number of steps of dt>) or "
                                  "run(steps=100)", doc=_DOC)
        # the checks shared by every run (steps=2.7 took 2 steps
        # without a word here, and every=0.5 failed only at the first modulo)
        check_callback(callback, every, "run()")
        if steps is not None:
            steps = check_steps(steps, "run()", "steps")
        if steps is None:
            # a finite real number, not a bool: nan, inf and "300" raised bare ValueError,
            # OverflowError and TypeError, True ran to t = 1 (0.5.2)
            from ..errors import check_real
            until = check_real(until, "until", "TerrainSimulation.run()")
            n = (until - self._t) / self._dt
            steps = int(round(n))
            if steps < 0:                      # (the fix said run(steps=-2))
                # ResolutionError, as Simulation.run (was OptionError here)
                raise ResolutionError(f"run(until={until}): the simulation is already at t = "
                                      f"{self._t:g}, after until",
                                      why="a run goes forward in time; until is an absolute time, "
                                          "not a duration",
                                      fix=f"run(until=t_end) with t_end > {self._t:g}", doc=_DOC)
            from ..timestep.integrator import is_whole    # the one whole-steps rule
            if not is_whole(n):
                raise ResolutionError(f"run(until={until}): not a whole number of steps of dt = "
                                      f"{self._dt:g}", why="the stop time must be a whole number of time steps",
                                      fix=f"run(steps={math.floor(n)})", doc=_DOC)
        t_start = self._t
        fe = self._finite_every
        for _ in range(steps):
            self.step()
            if fe and self._it % fe == 0:
                self._check("TerrainSimulation.run")
            # on iteration multiples, as IVPSolver.run: the same steps whatever the run chunks
            if callback is not None and self._it % every == 0:
                callback(self)
        if fe and steps:
            self._check("TerrainSimulation.run (end of the call)")
        if until is not None:   # every run(until=) ends at until (dt has no setter here)
            from ..timestep.run_checks import check_landed
            check_landed(until, self._t, t_start, self._dt, f"TerrainSimulation.run(until={until})")
        return self

    def _order_text(self) -> str:
        """The global order said where it is below the scheme's (audit invariance)."""
        from ..timestep.integrator import _SCHEME_INFO
        p, eff = _SCHEME_INFO[self.scheme][3], self.effective_order
        if eff >= p:
            return f"; global order {p}"
        why = ("the lower-order start-up" if self.scheme.startswith("SBDF") else
               "time-dependent boundary data imposed at the stage times")
        return f"; formal order {p}, effective global order {eff} ({why})"

    def explain(self) -> str:
        """Scheme, dt, time, the implicit and explicit parts, the finite-state check and the
        plan."""
        from ..timestep.integrator import IVPSolver
        return (f"TerrainSimulation: {self.scheme}, dt = {self._dt:g}, t = {self._t:g} "
                f"({self._it} steps); implicit: the coupled operator (metric terms implicit), "
                "explicit: right-hand sides on the dealiased physical grid; equations without "
                "time derivative imposed with their data at the stage time (bc_time = 'stage'"
                + self._bc_note + ")"
                + ("; SBDF startup lower_order (orders 1..q-1 for the first q-1 steps)"
                   if self.scheme.startswith("SBDF") else "")
                + self._order_text()
                + (f"; finite-state check every {self._finite_every} steps and at the end of "
                   "each run call (check_finite=False turns it off)" if self._finite_every
                   else "; finite-state check off (check_finite=False)")
                + (IVPSolver._tail_text(self) if self._finite_every else
                   "\n  resolution check: not judged (check_finite=False turns it off)")
                + "".join(f"\n  resolution check: {s}" for s in self._initial_notes)
                + "".join(f"\n  resolution check: given {d[0]} along {d[1]}: at the rounding of its evaluation, "
                          "judged with the first state" for d in self._late_data)
                + "\n" + self.plan.explain())
