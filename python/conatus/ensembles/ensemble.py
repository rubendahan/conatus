"""Ensembles: a batch of initial conditions and/or parameter values advanced together.

``Ensemble(solver, B)`` advances B copies of the discretized problem of ``solver`` from B initial
states; ``Ensemble.from_solvers([...])`` builds a parameter ensemble from one solver per parameter
set (same discretization, scheme and step; only parameter values differ). The step is the one of
:class:`IVPSolver` — same IMEX scheme, same coefficients, same start-up of multistep schemes, same
order of operations — applied to arrays (B, n): one F evaluation, one sparse product and one
stacked solve per stage for the whole ensemble (``conatus.ensembles.batched``).

Agreement with single runs (measured in tests/ensembles, never assumed):

* ``rhs="loop"`` (oracle, not vectorized): F member by member with ``IVPSolver.F``; the rest of the
  step is batched. Every member is **bit-identical** to its single run on the CPU.
* ``rhs="batched"`` (the vectorized path): F in the fused polynomial/general form; each step agrees
  with the single run **to rounding** (relative 1e-15 to 1e-14 per step); on a chaotic trajectory
  that difference grows like any rounding difference (Lyapunov time), so members of a chaotic
  ensemble agree with single runs statistically, not pointwise, after a few Lyapunov times.
  A member of a batch is bit-identical to the same member run alone through the same batched path
  (B = 1) on the CPU (tested).

Everything is explicit: scheme, dt, start-up and backend come from the solver(s), the RHS path is
an argument, and ``explain()`` prints the choices (replicated factors, per-member coefficients).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..errors import OptionError
from ..timestep.integrator import (check_callback, check_params_unchanged, check_steps,
                                   require_family, rk_tableau, sbdf_coefficients)
from .batched import BatchedRHS, BatchedSystem
from .._deprecation import renames

__all__ = ["Ensemble"]


class Ensemble:
    """B members of one discretized problem advanced together (see module docstring)."""

    def __init__(self, solver, size: int, *, rhs: str) -> None:
        from ..errors import check_count
        self._setup([solver], np.zeros(check_count(size, "size", "Ensemble"), int), rhs)

    @classmethod
    def from_solvers(cls, solvers: Sequence, *, rhs: str, member_of: Sequence[int] | None = None
                     ) -> Ensemble:
        """Parameter ensemble: member b uses ``solvers[member_of[b]]`` (default: one member per
        solver). The solvers must share the discretization, scheme, dt, start-up and backend."""
        self = cls.__new__(cls)
        if member_of is None:
            mo = np.arange(len(solvers))
        else:
            raw = np.asarray(member_of)
            mo = raw.astype(int)
            # indices are never truncated (1.7 became 1)
            if raw.dtype == bool or not np.array_equal(mo, raw) or raw.ndim != 1 \
                    or (mo.size and (mo.min() < 0 or mo.max() >= len(solvers))):
                raise OptionError(f"Ensemble.from_solvers: member_of={member_of!r} must be a 1-D "
                                  f"sequence of integer indices in [0, {len(solvers)})",
                                  fix="member_of=[0, 0, 1, 1], for example")
        self._setup(list(solvers), mo, rhs)
        return self

    def _setup(self, solvers: list, member_of: np.ndarray, rhs: str) -> None:
        if rhs not in ("batched", "loop"):
            raise OptionError(f"Ensemble: rhs must be 'batched' or 'loop', got {rhs!r}",
                              why="the RHS path decides whether members are bit-identical to "
                                  "single runs (loop) or vectorized (batched)",
                              fix="rhs='batched' (vectorized) or rhs='loop' (oracle)")
        s0 = solvers[0]
        # The ensemble step mirrors the SBDF and RK arithmetic only: a CN multistep solver would
        # otherwise be stepped as RK with no tableau (or as SBDF); refused, never substituted.
        require_family(s0, ("sbdf", "rk"), "Ensemble",
                       fix="build the member solvers with an SBDF1-4 or IMEX Runge–Kutta scheme "
                           "(RK111, RK222, RK443, RKSMR, RKGFY); the CN multistep family "
                           "(CNAB1/2, MCNAB2, CNLF2) runs with IVPSolver only")
        for s in solvers:
            # the ensemble step solves without the projection a curvilinear step applies after
            # every solve (m = 0 real fields, shift-reflect: IVPSolver._solve_state), on a system
            # layout of Cartesian plans: refused, never stepped differently from a single run
            # (a disk solver raised a bare AttributeError from the batched system)
            if getattr(s, "_m0proj", None) is not None or not hasattr(
                    getattr(s.system, "host", s.system), "_cbuckets"):
                from ..errors import UnsupportedError
                raise UnsupportedError(
                    f"Ensemble: {type(s).__name__} on a {type(s.plan).__name__} is not supported",
                    why="the ensemble step mirrors the Cartesian IVPSolver step; curvilinear plans "
                        "project the state after every solve (m = 0 real fields), which the "
                        "batched step does not do",
                    fix="run the members as single IVPSolver runs, or use a Cartesian plan")
        for s in solvers[1:]:
            for a in ("scheme", "dt", "startup", "startup_substeps", "backend"):
                if getattr(s, a) != getattr(s0, a):
                    raise OptionError(f"Ensemble.from_solvers: solvers differ in {a} "
                                      f"({getattr(s, a)!r} vs {getattr(s0, a)!r})",
                                      fix="build every member's solver with the same numerics")
        if len(member_of) < 1:
            raise OptionError("Ensemble: at least one member")
        self.solvers, self.member_of = solvers, member_of
        self.B = len(member_of)
        self.scheme, self.dt = s0.scheme, s0.dt
        self.startup, self.startup_substeps = s0.startup, s0.startup_substeps
        self.order = s0.order
        self._rk = s0._rk
        self.backend = s0.backend
        self.xp = s0.xp
        self.rhs_mode = rhs
        self.sys = BatchedSystem([s.system for s in solvers], member_of)
        self.rhs = BatchedRHS(solvers, member_of, mode=rhs)
        self.n = self.sys.n
        self.dtype = self.sys.dtype
        self.X = self.xp.zeros((self.B, self.n), dtype=self.dtype)
        self.t, self.iteration = 0.0, 0
        self._MXh: list = []
        self._Fh: list = []
        self.n_F = 0

    # ------------------------------------------------------------------ state
    def set_states(self, X, t: float = 0.0) -> None:
        """Initial states (B, n) (global vectors, e.g. ``solver.X`` of set_state calls); resets
        the multistep history."""
        X = self.xp.asarray(X, dtype=self.dtype)
        if X.shape != (self.B, self.n):
            raise OptionError(f"Ensemble.set_states: expected shape {(self.B, self.n)}, got {X.shape}")
        self.X = X.copy()
        self.t, self.iteration, self._t0 = float(t), 0, float(t)
        self._MXh, self._Fh = [], []
        self._mult_prev = None

    def F(self, X):
        self.n_F += 1
        return self.rhs(X)

    # ------------------------------------------------------------------ steps
    @renames("conatus.ensembles.ensemble:Ensemble.rk_stages")
    def rk_stages(self, x0, dt: float, tableau) -> list:
        """Stage states of one IMEX RK step for the batch: same arithmetic, same order as
        ``IVPSolver.rk_stages`` (stage j's F and L X computed only if a later stage uses them)."""
        A, H, c = tableau
        s = len(c) - 1
        sysm = self.sys
        X = [x0]
        Fs: list = [None] * (s + 1)
        LX: list = [None] * (s + 1)
        MX0 = sysm.M(x0)
        for i in range(1, s + 1):
            j = i - 1
            if any(A[m][j] != 0 for m in range(j + 1, s + 1)):
                Fs[j] = self.F(X[j])
            if any(H[m][j] != 0 for m in range(j + 1, s + 1)):
                LX[j] = sysm.L(X[j])
            rhs = MX0.copy()
            for k in range(i):
                if A[i][k] != 0:
                    rhs += (dt * A[i][k]) * Fs[k]
                if H[i][k] != 0:
                    rhs -= (dt * H[i][k]) * LX[k]
            X.append(sysm.solve(1.0, dt * H[i][i], self._impose_alg(rhs, dt * H[i][i])))
        X[-1] = self._mean_mult(X, H)
        return X

    def _extrapolate_mult(self, Y):
        """``IVPSolver``'s rule for the multipliers of a step (timestep/algebraic.py, rule 3, same
        arithmetic): the step mean ``P`` written by :meth:`_mean_mult`, centred at
        ``t_new - theta dt``, extrapolated to ``t_new`` with the previous step's mean when that
        step produced the current state (``P`` itself on the first step after ``set_states``).
        The tangent maps (``chaos``) use ``rk_stages`` and keep the mean itself."""
        groups = self.__dict__.get("_mult_groups")
        if groups is None:
            self._mean_mult([Y], [[1.0]])              # builds the groups (no change for 1 stage)
            groups = self._mult_groups
        if not groups:
            return Y
        from ..timestep import algebraic
        A, H, c = self._rk
        th = algebraic.theta_rk(H, c)
        if th == 0:
            return Y
        h = self.dt
        lag = th * h
        prev = self.__dict__.get("_mult_prev")
        w = (algebraic.ext_weight(lag, h, prev["lag"])
             if prev is not None and prev["it"] == self.iteration else None)
        Ps = []
        for gi, (members, mc, C) in enumerate(groups):
            sub = Y[members]
            P = sub[..., mc].copy()
            Ps.append(P)
            if w is not None:
                sub[..., mc] = algebraic.extrapolate(C, P, prev["P"][gi], w)
                Y[members] = sub
        self._mult_prev = {"lag": lag, "P": Ps, "it": self.iteration + 1}
        return Y

    def _mean_mult(self, stages: list, H):
        """The last stage with the multipliers of every member (pressure, taus: unknowns without
        time derivative that no right-hand side reads, timestep/algebraic.py rule 3) replaced by
        the step mean ``sum_k H_sk S_k / sum_k H_sk``, as ``FlowMap`` writes it. The stage value
        depends on the step's input multipliers through ``H_s0`` (RKGFY, RKSMR: a multiplier
        ``-H_s0 / H_ss`` of modulus about 1, a spurious neutral direction of the tangent map and
        positive Lyapunov exponents of a stable state); the mean does not (it is fixed by the
        unknowns with a time derivative). The same linear map for states and tangent vectors
        (``chaos.tangent.rk_tangent_step``); unchanged for RK111 (``H_s0 = 0``)."""
        from ..timestep import algebraic
        groups = self.__dict__.get("_mult_groups")
        if groups is None:
            groups = []
            for i, sv in enumerate(self.solvers):
                mc = algebraic.info(sv)["mult_cols"]
                members = np.nonzero(np.asarray(self.member_of) == i)[0]
                if mc is not None and members.size:
                    groups.append((self.xp.asarray(members), mc, algebraic.info(sv)["mult_fixed"]))
            self._mult_groups = groups
        s = len(stages) - 1
        if not groups or s == 0:
            return stages[-1]
        Y = stages[-1].copy()
        for members, mc, C in groups:                  # the arithmetic of algebraic.rk_mean
            P = None
            for k in range(s + 1):
                if H[s][k] != 0:
                    term = H[s][k] * stages[k][members][..., mc]
                    P = term if P is None else P + term
            sub = Y[members]
            sub[..., mc] = algebraic.fixed_mean(C, sub[..., mc], P / sum(H[s]))
            Y[members] = sub
        return Y

    def _impose_alg(self, rhs, beta: float):
        """The constant algebraic rows of every member (boundary conditions, constraints,
        gauges) set to ``beta g`` of that member's solver, as ``IVPSolver.impose_bc`` does
        (timestep/algebraic.py, rule 1; ``beta = 0``: the tangent's rows). ``rhs``: (B, n) or
        (B, k, n)."""
        from ..timestep import algebraic
        groups = self.__dict__.get("_alg_groups")
        if groups is None:
            groups = []
            for i, sv in enumerate(self.solvers):
                d = algebraic.info(sv)
                members = np.nonzero(np.asarray(self.member_of) == i)[0]
                if d["rows"] is not None and members.size:
                    groups.append((self.xp.asarray(members), d["rows_dev"], d["G_dev"]))
            self._alg_groups = groups
        for members, rows, G in groups:
            sub = rhs[members]
            sub[..., rows] = beta * G if beta != 0 else 0
            rhs[members] = sub
        return rhs

    def _sbdf_step(self, q_max: int) -> None:
        """Mirror of ``IVPSolver._sbdf_step`` (history of M X and F, newest first)."""
        sysm, dt = self.sys, self.dt
        self._MXh.insert(0, sysm.M(self.X))
        self._Fh.insert(0, self.F(self.X))
        del self._MXh[self.order:], self._Fh[self.order:]
        q = min(q_max, len(self._MXh))
        a, c = sbdf_coefficients(q)
        rhs = self.xp.zeros((self.B, self.n), dtype=self.dtype)
        for j in range(1, q + 1):
            rhs += c[j] * self._Fh[j - 1] - (a[j] / dt) * self._MXh[j - 1]
        self.X = sysm.solve(a[0] / dt, 1.0, self._impose_alg(rhs, 1.0))

    def step(self) -> None:
        """One step for every member (mirror of ``IVPSolver.step``)."""
        for k, s in enumerate(self.solvers):    # the members never pass through IVPSolver.step:
            check_params_unchanged(s, f"Ensemble.step (parameter set {k})")   # same check (A23)
        if self.order:
            if self.startup == "rk443" and self.iteration < self.order - 1:
                self._MXh.insert(0, self.sys.M(self.X))
                self._Fh.insert(0, self.F(self.X))
                h = self.dt / self.startup_substeps
                X = self.X
                for _ in range(self.startup_substeps):
                    X = self.rk_stages(X, h, rk_tableau("RK443"))[-1]
                self.X = X
            else:
                self._sbdf_step(self.order)
        else:
            self.X = self._extrapolate_mult(self.rk_stages(self.X, self.dt, self._rk)[-1])
        self.iteration += 1
        self.t = self._t0 + self.iteration * self.dt

    @renames("conatus.ensembles.ensemble:Ensemble.run")
    def run(self, steps: int, callback: Callable[[Ensemble], None] | None = None,
            every: int | None = None) -> None:
        """Advance ``steps`` steps; ``callback(self)`` after every step whose iteration is a
        multiple of ``every`` (both explicit, as in ``IVPSolver.run``)."""
        check_callback(callback, every, "Ensemble.run")
        for _ in range(check_steps(steps, "Ensemble.run", "steps")):
            self.step()
            if callback is not None and self.iteration % every == 0:
                callback(self)

    # ------------------------------------------------------------------ output
    def states(self) -> np.ndarray:
        """Host copy of the member states (B, n), on every backend: changing it does not change the
        ensemble."""
        return self.X.copy() if self.xp is np else self.xp.asnumpy(self.X)

    def explain(self) -> str:
        st = ("" if not self.order else f", startup={self.startup}"
              + (f" ({self.startup_substeps} RK443 substeps)" if self.startup == "rk443" else ""))
        return (f"Ensemble({self.B} member(s), {len(self.solvers)} parameter set(s), "
                f"scheme={self.scheme}, dt={self.dt:g}{st}, backend={self.backend})\n"
                f"  step: IVPSolver arithmetic on (B, n) arrays (same stages, same order)\n"
                f"  {self.rhs.explain()}\n  {self.sys.explain()}")
