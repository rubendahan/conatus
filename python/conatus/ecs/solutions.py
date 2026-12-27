"""Invariant solutions of an autonomous IVP: equilibria, travelling waves, (relative / pre-)
periodic orbits, with Floquet analysis. Theory and conventions:

Unknown vector z = (active state dofs, extra unknowns). The conserved mean (cos_0) is frozen, and
the antisymmetric subspace R u = u is available as an explicit mask. The flow map is the exact
discrete map of :class:`conatus.adjoint.FlowMap` (RK scheme, dt = T / nsteps), so the Newton
residual is the residual of the discrete problem; ∂Φ/∂T is taken as the vector field at Φ_T(u)
(continuous-time approximation, exact up to the time-discretization error — enough for Newton,
the reported residual is always the exact discrete one).
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from ..adjoint import FlowMap
from ..errors import InputTypeError, NewtonNotConverged, OptionError, SymmetryError, UnsupportedError
from .fourier_ops import FourierOps
from .newton import NewtonKrylovHookstep, NewtonKrylovResult
from .._deprecation import renames
from .._kernels.arnoldi import largest_first, start_vector
from ..tolerances import REQUIRED, require

__all__ = ["Flow", "VectorField", "Equilibrium", "TravellingWave", "RelativePeriodicOrbit",
           "PreperiodicOrbit", "ECSSolution", "find_equilibrium", "find_travelling_wave",
           "find_relative_periodic_orbit", "floquet_multipliers", "equilibrium_eigenvalues",
           "symmetry_breaking_check", "SCOPE"]

_DOC = "docs/site/guide/dynamics/invariant_solutions.md"

#: Scope of find_equilibrium / find_travelling_wave / find_relative_periodic_orbit,
#: stated in every refusal and in the guide.
SCOPE = ("one periodic direction with a real Fourier basis and no other axis (1D periodic "
         "problems: Kuramoto-Sivashinsky, 1D Swift-Hohenberg, ...); find_equilibrium searches "
         "the odd subspace u(-x) = -u(x) (R u = u with R u(x) = -u(-x))")
_ALTERNATIVES = ("for flows with walls or several directions: conatus.ecs.steady."
                 "AffineSteadyProblem (steady states of large IVPs, symmetry subspaces, Couette), "
                 "conatus.ecs.pipe.PipeTravellingWave (pipe travelling waves), "
                 "conatus.ecs.kolmogorov (2D Kolmogorov flow); these finders are not yet "
                 "general")


class _MissingSpeedError(OptionError, KeyError):
    """A travelling solution without its frame speed ``params['c']``: an OptionError that keeps the
    built-in base of the historical raise (KeyError), so ``except KeyError`` still catches it
    (errors.py, compatibility rule)."""


def _solver_of(obj, where: str, *, N=None, need_scheme: bool = False):
    """The IVPSolver behind ``obj``: an expert solver, a native ``Simulation`` (its ``.solver``)
    or, when the time scheme plays no role (``need_scheme=False``), a ``cn.Model`` with ``N=``
    (compiled with a declared placeholder scheme: v(u) = M⁻¹(F − L u) does not depend on it).
    Refuses, with the scope and the alternatives, a problem outside the 1D periodic scope."""
    from ..model.model import Model
    from ..model.run import Simulation
    note = None
    if isinstance(obj, Model):
        if need_scheme:
            raise InputTypeError(f"{where}: a cn.Model has no time scheme",
                                 why="a periodic orbit is a fixed point of the discrete flow map "
                                     "Phi_T: the scheme and nsteps define it",
                                 fix="sim = m.simulate(N, scheme='RK443', dt=...); then pass sim",
                                 doc=_DOC)
        if N is None:
            raise InputTypeError(f"{where}: a cn.Model needs its resolution",
                                 fix=f"{where}(m, X0, newton, N=64), or pass "
                                     "m.simulate(N, scheme=..., dt=...)", doc=_DOC)
        obj = obj.simulate(N, scheme="RK443", dt=1.0)
        note = ("model compiled at N = " + str(N) + " (time scheme irrelevant for v(u) = "
                "M^-1 (F - L u); RK443 placeholder)")
    elif N is not None:
        raise OptionError(f"{where}(..., N=...): N is only for a cn.Model", doc=_DOC)
    if isinstance(obj, Simulation):
        obj = obj.solver
    if not (hasattr(obj, "plan") and hasattr(obj, "system")):
        raise InputTypeError(f"{where}: expected a Simulation (m.simulate(...)), an expert "
                             f"IVPSolver or a cn.Model, got {type(obj).__name__}", doc=_DOC)
    from ..ir.bases import RealFourier
    bases = [b for b in obj.plan.domain.bases if b is not None]
    if len(bases) != 1 or not isinstance(bases[0], RealFourier):
        raise UnsupportedError(
            f"{where}: this problem has bases {[type(b).__name__ for b in bases]}",
            why=f"the finder works on {SCOPE}",
            fix=_ALTERNATIVES, doc=_DOC)
    return obj, note


def _seed_state(solver, x0, where: str) -> tuple[np.ndarray, str | None]:
    """The state vector of ``solver`` for the initial guess ``x0`` (grid values from
    ``sim.grid("u")`` are accepted, not a bare IndexError inside the finder). Accepted:
    the state vector itself (``sim.solver.X``, ``solver.system.n`` entries), a ``Simulation`` or
    an ``IVPSolver`` (its current state), or the grid values of the single unknown (the shape of
    ``sim.grid(name)``), converted to coefficients with the loss of the round trip declared in the
    returned note. Anything else is refused, naming the accepted objects."""
    from ..model.run import Simulation, _from_grid
    n = solver.system.n
    if isinstance(x0, Simulation):
        x0 = x0.solver
    if hasattr(x0, "system") and hasattr(x0, "X"):
        if x0.system.n != n:
            raise InputTypeError(f"{where}: the simulation given as initial guess has a state of "
                                 f"{x0.system.n} entries, this solver {n}", fix="a simulation "
                                 "of the same model at the same N", doc=_DOC)
        X = x0.X
        X = np.array(X.get() if hasattr(X, "get") else X, dtype=float)
        return X, "initial guess: the current state of the given simulation"
    arr = np.asarray(x0.get() if hasattr(x0, "get") and not isinstance(x0, np.ndarray) else x0)
    names = [v.name for v in solver.system.variables]
    gshape = solver.grid(names[0]).shape if len(names) == 1 else None
    if arr.shape == (n,) and not (gshape == (n,) and _from_grid(x0)):
        return np.array(arr, dtype=float), None
    if gshape is not None and arr.shape == gshape:
        if not np.all(np.isfinite(arr)):
            raise InputTypeError(f"{where}: the initial guess has non-finite values", doc=_DOC)
        v = solver.system.variables[0]
        X = solver.system.gather_state([solver._grid_to_coeffs(v, arr)])
        X = np.array(X.get() if hasattr(X, "get") else X, dtype=float)
        back = np.asarray(solver.plan.to_grid(names[0], solver.system.scatter(X)[0]))
        loss = float(np.linalg.norm(back - arr) / max(np.linalg.norm(arr), 1e-300))
        return X, (f"initial guess: grid values of {names[0]} (shape {arr.shape}) converted to "
                   f"the state vector ({n} entries); relative change of the round trip "
                   f"grid -> coefficients -> grid {loss:.1e} (the modes the state does not hold)")
    want = f"grid values of shape {gshape} (sim.grid({names[0]!r})), " if gshape else ""
    raise InputTypeError(
        f"{where}: initial guess of shape {arr.shape} is neither the state vector ({n} "
        f"entries) nor the grid values of the unknown{'s' if len(names) > 1 else ''} "
        + ", ".join(names),
        fix=f"pass {want}the state vector sim.solver.X ({n} entries), or the simulation itself "
            "(its current state)", doc=_DOC)


class _CachedFlowMap(FlowMap):
    """FlowMap whose trajectory is cached for the last X0 (GMRES calls jvp many times at one X0)."""

    def trajectory(self, X0):
        from .._arrays import value_key
        key = value_key(X0)
        if getattr(self, "_traj_key", None) != key:
            self._traj = super().trajectory(X0)
            self._traj_key = key
        return self._traj


class Flow:
    """v(X) = M⁻¹(F(X) − L X) and its Jacobian, for an RK :class:`IVPSolver` on CPU."""

    def __init__(self, solver) -> None:
        if solver.order or getattr(solver, "family", "rk") != "rk":       # SBDF and CN multistep
            raise OptionError("ECS: the solver uses a multistep scheme; the ECS solvers need a "
                              "Runge–Kutta one (dt = T/nsteps changes with T)",
                              fix="simulate with scheme='RK443' (or another RK scheme)", doc=_DOC)
        self.solver = solver
        self.system = solver.system
        self._lu_M = spla.splu(self.system.M.tocsc())       # refuses singular M (tau rows)
        self._lin = FlowMap(solver, 1)                        # IR linearization of F (exact)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self._lu_M.solve(self.solver.F(X, 0.0) - self.system.L @ X)

    def jvp(self, X: np.ndarray, V: np.ndarray) -> np.ndarray:
        return self._lu_M.solve(self._lin._JF(X, V) - self.system.L @ V)

    def terms(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The two terms of v(X): M⁻¹ F(X) and M⁻¹ L X (their sizes are the residual scale)."""
        return self._lu_M.solve(self.solver.F(X, 0.0)), self._lu_M.solve(self.system.L @ X)

    def explain(self) -> str:
        """What v(X) and its Jacobian are made of."""
        return (f"Flow: v(X) = M⁻¹ (F(X, 0) − L X) of the {self.solver.scheme} solver "
                f"(n = {self.system.n}); M factorized once (SuperLU; a singular M with tau rows "
                f"is refused); Jacobian-vector products from the IR linearization of F (exact)")


class VectorField(Flow):
    """Deprecated alias of :class:`Flow` (name clash with ``conatus.ir.VectorField``)."""

    def __init__(self, solver) -> None:
        import warnings
        warnings.warn("conatus.ecs.VectorField is deprecated: use conatus.ecs.Flow",
                      DeprecationWarning, stacklevel=2)
        super().__init__(solver)


TRIVIAL_TOL = 1e-8      # ‖u‖ < TRIVIAL_TOL · scale ⇒ trivial state (declared in every explain())
#: A travelling wave whose speed term is below the Newton accuracy, |c| ‖∂x U‖ < TW_SPEED_TOL ·
#: tol · scale (tol, scale: those of the Newton solve), is an equilibrium: c = 0 within the
#: accuracy of the solve (earlier versions: from c0 = 0 an equilibrium came back as a
#: "travelling_wave" with c = -3.7e-17). Relabelled kind "equilibrium" (class Equilibrium),
#: ``params['c']`` kept, the measured value in the notes.
TW_SPEED_TOL = 1.0


def _term_scale(sizes, where: str) -> tuple[float, str]:
    """Residual scale of a Newton search: the largest of the sizes of the terms of the equation
    at the seed. It scales with the equation, so a time unit (v -> e v), a state unit
    (u -> k u) or a factor on the equations leaves ‖R‖/scale unchanged. 0.5.0 used
    max(1, ‖x0‖) x min(1, ‖J u‖): the floor at 1 made the test absolute for small states (a seed
    in units 1e-12 was accepted after 0 iterations) and the rate probe was capped at 1. All
    terms zero (a seed at an unforced trivial state) leaves the smallest positive number: R is
    then exactly zero there."""
    sizes = {k: float(v) for k, v in sizes.items()}
    top = max(sizes.values(), default=0.0)
    note = (f"{where}: residual scale = largest term of the equation at the seed, "
            + ", ".join(f"{k} {v:.3e}" for k, v in sizes.items()))
    return (top if top > 0 else float(np.finfo(float).tiny)), note


def _guard_trivial(sol: ECSSolution, scale: float) -> ECSSolution:
    """A Newton run that lands on u ≈ 0 is not a new solution: retract it explicitly."""
    # ``scale``: the seed's norm, unfloored (max(1, ‖x0‖) retracted every solution
    # of norm < 1e-8 in small units, and kept the seed's units out of the test)
    sol.notes.append(f"trivial-state threshold: ‖u‖ < {TRIVIAL_TOL:g} × {scale:.3g} (the seed's "
                     "norm) ⇒ retracted")
    nx = float(np.linalg.norm(sol.X))
    if nx < TRIVIAL_TOL * scale or nx == 0:
        sol.status = "retracted"
        sol.notes.append("converged to the trivial state u = 0 (not a new solution)")
    return sol


#: Steady-state guard of the orbit finders. An orbit search can
#: converge onto an equilibrium or a travelling wave (they solve S τ_ℓ Φ_T(u) = u for a continuum
#: of (T, ℓ)); on the discrete map such a state is a discrete travelling wave, every step a pure
#: shift, so along its period it keeps its shape to the accuracy of the solve. The guard measures
#: the shape change of the converged orbit over its period, A = max_j min_s ‖τ_s u_j − u_0‖ / ‖u_0‖
#: (j over STEADY_SAMPLES time steps of the period, s over the shifts), and retracts the orbit when A < STEADY_TOL x the
#: accuracy of the solve (max of its residual and the Newton relative residual). It is relative to
#: the orbit amplitude, not to ‖u‖: a small orbit near a Hopf point, u = U + ε φ(t), has A ~ ε
#: whatever ‖U‖. The former test, comoving velocity min_c ‖v(u) + c ∂x u‖/‖u‖ < 1e-2, retracted
#: such orbits (velocity ε ω / ‖U‖) and depended on dt (a travelling wave on the discrete map: 9.8e-4
#: at dt = 0.05, RK443); it is still reported in the notes. Measured
#: (tests/ecs/test_orbit_steady_guard.py, tests/ecs/test_ux4c_steady_guard.py): E2 and TW1 reached by
#: orbit searches A <= 1e-10, the PPO 10.25 A = O(1), an orbit of amplitude 1e-5 about a state of
#: norm 1 A ~ 1e-5.
STEADY_TOL = 1e3
#: Relative step of the central difference that gives the period column ∂Φ_T/∂T of the orbit
#: Newton (``_Orbit.dPhi_dT``; the dT_rel default of the 3-D shooting solver).
PERIOD_FD_REL = 1e-5
#: Number of states of the period at which the shape change is measured (all of them up to it).
STEADY_SAMPLES = 64
#: Size up to which the stability problems of invariant solutions are solved densely (a budget
#: has a declared default): QZ on the full Jacobian (every eigenvalue,
#: marginal modes included); above it ARPACK (equilibrium_eigenvalues, floquet_multipliers, with
#: a required arnoldi_tol) or a refusal (symmetry_breaking_check, a dense-only check).
DENSE_MAX = 2000


def _arpack_tol(arnoldi_tol, where: str) -> float:
    """The ARPACK accuracy (required whichever path runs, so that a script does not change meaning
    when its size crosses dense_max)."""
    return require(arnoldi_tol, "arnoldi_tol", where=f"{where}()", suggest="arnoldi_tol=1e-12",
                   why="above dense_max ARPACK stops at this relative accuracy of the Ritz values: "
                       "it decides which digits of the eigenvalues are right")


def _min_shift_distance(ops, U: np.ndarray, W: np.ndarray) -> float:
    """min over shifts s of ‖τ_s U − W‖ (1D periodic): a dense scan of s, then golden-section
    refinement around the best sample (the distance is a smooth trigonometric sum in s)."""
    L = ops.L
    n = 8 * max(4, ops.basis.size)

    def d(sh: float) -> float:
        return float(np.linalg.norm(ops.translate(U, sh) - W))
    grid = np.arange(n) * (L / n)
    vals = [d(sh) for sh in grid]
    i = int(np.argmin(vals))
    a, b = grid[i] - L / n, grid[i] + L / n
    g = (np.sqrt(5.0) - 1) / 2
    c, e = b - g * (b - a), a + g * (b - a)
    fc, fe = d(c), d(e)
    for _ in range(80):
        if fc < fe:
            b, e, fe = e, c, fc
            c = b - g * (b - a)
            fc = d(c)
        else:
            a, c, fc = c, e, fe
            e = a + g * (b - a)
            fe = d(e)
        if b - a < 1e-13 * L:
            break
    return min(fc, fe, vals[i])


def _guard_steady(sol: ECSSolution, orb: _Orbit) -> ECSSolution:
    """An equilibrium or travelling wave solves S τ_ℓ Φ_T(u) = u for a continuum of (T, ℓ): an
    orbit search that lands there has not found an orbit. Judged by the shape change of the orbit
    over its period relative to the accuracy of the solve (STEADY_TOL); retracted explicitly."""
    X = sol.X
    n0 = float(np.linalg.norm(X))
    if not n0 > 0:
        return sol
    v, dx = orb.v(X), orb.ops.ddx(X)
    c = -float(v @ dx) / float(dx @ dx) if float(dx @ dx) > 0 else 0.0
    rel = float(np.linalg.norm(v + c * dx) / n0)
    T = sol.params.get("T")
    if T is None:
        sol.notes.append("steady-state check: no period T in the solution, not judged")
        return sol
    states = orb.flow(float(T)).trajectory(X)[1:]
    if len(states) > STEADY_SAMPLES:          # evenly spaced along the period (cost, declared)
        states = [states[i] for i in np.linspace(0, len(states) - 1, STEADY_SAMPLES).astype(int)]
    amp = max((_min_shift_distance(orb.ops, np.asarray(u), X) for u in states), default=0.0) / n0
    newton_rel = getattr(sol.newton, "relative_residual", 0.0) or 0.0
    floor = max(float(sol.residual), float(newton_rel), 1e-15)
    sol.notes.append(f"steady-state check: shape change over the period max_j min_s "
                     f"‖τ_s u_j − u_0‖/‖u_0‖ = {amp:.3e} vs STEADY_TOL x accuracy of the solve = "
                     f"{STEADY_TOL:g} x {floor:.1e} = {STEADY_TOL * floor:.1e} (below ⇒ retracted); "
                     f"comoving velocity min_c ‖v(u) + c ∂x u‖/‖u‖ = {rel:.3e} (c = {c:.6g}), "
                     "reported only")
    if amp < STEADY_TOL * floor:
        sol.status = "retracted"
        sol.notes.append("converged to a steady state (equilibrium or travelling wave), not an orbit")
    return sol


#: Largest number of repetitions k tested by the primitive-period check of the orbit finders
#:: k = 2..MULTIPLE_MAX dividing the number of steps.
MULTIPLE_MAX = 8


def _guard_multiple(sol: ECSSolution, orb: _Orbit) -> ECSSolution:
    """Primitive period of a converged orbit.

    A seed at 2T or 3T of a known orbit converged to the repeated orbit, reported with the
    multiple as its period and no note (PPO 10.25 of KS L = 22 at 3T: T = 30.76, multipliers the
    cubes of the true ones; at 2T without reflection: a "relative periodic orbit" with ℓ = 0). For
    every k = 2..MULTIPLE_MAX dividing the number of steps, the state X_{n/k} (exactly
    Φ_{T/k}(u) on the same discrete map) is compared with u up to a shift, and also after the
    reflection R when R is a validated symmetry of the equations (``_reflection_validated``):
    d_k = min_s min(‖τ_s X_{n/k} − u‖, ‖R τ_s X_{n/k} − u‖). When d_k is below the accuracy of the
    states (STEADY_TOL x the accuracy of the solve x ‖u‖, the size it is relative to), the orbit is
    the k-fold repetition of an orbit of period T/k: ``params['primitive_period']``,
    ``params['repetitions']`` and ``params['primitive_reflect']`` are set (largest such k),
    ``status`` becomes ``"repeated"`` and a note says so. The rule is
    :func:`conatus._periods.repetitions`: the distances are reported relative to the
    excursion of the orbit about its mean, and an orbit whose excursion is not above that accuracy
    is "not judged" (a large mean state no longer reads as a repetition)."""
    if sol.status == "retracted":
        return sol
    X = np.asarray(sol.X)
    n0 = float(np.linalg.norm(X))
    T, n = sol.params.get("T"), int(sol.params.get("nsteps", orb.nsteps))
    ks = [k for k in range(2, MULTIPLE_MAX + 1) if n % k == 0]
    if not n0 > 0 or T is None or not ks:
        sol.notes.append(f"primitive-period check: not done (no k in 2..{MULTIPLE_MAX} divides the "
                         f"{n} steps)" if not ks else "primitive-period check: not done")
        return sol
    from .._periods import excursion, repetitions
    states = orb.flow(float(T)).trajectory(X)
    newton_rel = getattr(sol.newton, "relative_residual", 0.0) or 0.0
    floor = max(float(sol.residual), float(newton_rel), 1e-15)
    use_refl, refl_note = _reflection_validated(orb, X)
    sol.notes.append(refl_note)

    def distance(k: int) -> tuple[float, bool]:
        U = np.asarray(states[n // k])
        plain = _min_shift_distance(orb.ops, U, X)
        refl = _min_shift_distance(orb.ops, orb.ops.reflect(U), X) if use_refl else np.inf
        return min(plain, refl), refl < plain
    k, r, _, note = repetitions(distance, ks, excursion=excursion(states),
                                band=STEADY_TOL * floor * n0)
    sol.notes.append(note + " (min_s ‖" + ("(R) " if use_refl else "") + "τ_s Φ_{T/k}(u) − u‖)")
    if k > 1:
        sol.params.update(primitive_period=float(T) / k, repetitions=k, primitive_reflect=bool(r))
        sol.status = "repeated"
        # the power relation holds because the map of the primitive period commutes with the
        # validated symmetries (translations always; R only when validated above)
        prim = "R τ_s Φ_{T/k}" if r else "τ_s Φ_{T/k}"
        sol.notes.append(f"REPEATED ORBIT: the state returns at T/{k} = {float(T) / k:.10g}"
                         + (" up to the reflection (a preperiodic orbit)" if r else "")
                         + f"; this solution is {k} laps of it, and its multipliers are the "
                         f"{k}-th powers of those of the primitive map {prim} (validated symmetries: "
                         + ("translation and reflection)" if r else "translation)"))
    return sol


def _reflection_validated(orb: _Orbit, X: np.ndarray) -> tuple[bool, str]:
    """Whether the primitive-period check may use the reflection R u(x) = −u(−x) (GP6, review
    of 0.5.0: a reflected return was published, with a multiplier-power relation, for equations
    without the reflection symmetry). A pre-periodic search (``reflect=True``) validated R
    before the solve; otherwise R is checked on the solution and a low-mode probe, and a defect
    above EQUIVARIANCE_TOL leaves reflected returns out of the check (stated in the note)."""
    if orb.reflect:
        return True, "primitive-period check: reflection R validated before the solve (reflect=True)"
    from .equivariance import EQUIVARIANCE_TOL, equivariance_defect, low_mode_probe
    probes = [X, orb.ops._map(X + low_mode_probe(X), _low_half)]
    d = max(equivariance_defect(orb.solver, orb.ops.reflect, P) for P in probes)
    if d <= EQUIVARIANCE_TOL:
        return True, (f"primitive-period check: reflection R validated on the solution (defect "
                      f"{d:.1e} <= EQUIVARIANCE_TOL = {EQUIVARIANCE_TOL:g}); reflected returns tested")
    return False, (f"primitive-period check: R is not a symmetry of these equations (defect {d:.1e} > "
                   f"EQUIVARIANCE_TOL = {EQUIVARIANCE_TOL:g}); reflected returns not tested")


@dataclass
class ECSSolution:
    """A converged invariant solution with its evidence."""

    kind: str                 # equilibrium / travelling_wave / relative_periodic_orbit / preperiodic_orbit
    X: np.ndarray
    params: dict              # c (TW), T and ell (RPO/PPO), nsteps, dt
    residual: float           # relative residual of the discrete problem at the solution
    newton: NewtonKrylovResult
    energy: float             # E = (1/L) ∫ u²/2 dx (Cvitanović et al. 2010, eq. 3.6)
    status: str = "provisional"
    notes: list[str] = field(default_factory=list)
    stability: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        # one line (earlier versions: the dataclass repr printed both state
        # arrays in full, about 40 lines in a log)
        p = "".join(f", {k}={v:.10g}" for k, v in self.params.items() if isinstance(v, float))
        return (f"{type(self).__name__}({self.kind}{p}, residual {self.residual:.1e}, "
                f"{self.newton.iterations} Newton iterations, energy {self.energy:.6g}, status "
                f"{self.status}; state of {np.asarray(self.X).size} entries in .X; .explain())")

    def explain(self) -> str:
        p = ", ".join(f"{k}={v:.10g}" if isinstance(v, float) else f"{k}={v}" for k, v in self.params.items())
        lines = [f"{self.kind}: {p}", f"  relative residual {self.residual:.3e} "
                 f"({self.newton.iterations} Newton iterations), energy E = {self.energy:.6f}, "
                 f"status {self.status}"]
        lines += [f"  note: {n}" for n in self.notes]
        for k, v in self.stability.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)


class Equilibrium(ECSSolution):
    """v(u) = 0."""


class TravellingWave(ECSSolution):
    """u(x, t) = U(x − c t) (relative equilibrium); ``params['c']``."""


class RelativePeriodicOrbit(ECSSolution):
    """τ_ℓ Φ_T(u) = u; ``params['T']``, ``params['ell']``."""


class PreperiodicOrbit(ECSSolution):
    """R τ_ℓ Φ_T(u) = u (periodic with period 2T); ``params['T']``, ``params['ell']``."""


def _require_relative(solver, ops: FourierOps, x0: np.ndarray, where: str, *, reflect: bool = False) -> None:
    """The preconditions of a relative solution: translation equivariance (and reflection, for
    pre-periodic orbits). A seed and a low-mode random state are the probes. ``Flow`` already
    refuses a right-hand side that depends on the time; an equilibrium needs no spatial symmetry,
    since v(u) = 0 is its definition and the full residual is gated."""
    from .equivariance import grid_cell, low_mode_probe, require_equivariant
    probes = [x0, ops._map(x0 + low_mode_probe(x0), _low_half)]
    cell = grid_cell(solver, ops.basis.coord.name)
    require_equivariant(solver, lambda X: ops.translate(X, cell), probes, where, "translation symmetry",
                        "a relative solution needs equations without an explicit dependence on "
                        f"{ops.basis.coord.name}: use find_equilibrium, or integrate in time")
    if reflect:
        require_equivariant(solver, ops.reflect, probes, where, "reflection symmetry R u(x) = -u(-x)",
                            "use reflect=False, or check the equations under the reflection")


def _low_half(c: np.ndarray, s: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Coefficient kernel of ``FourierOps._map``: keep the lower half of the mode pairs."""
    half = c.size // 2
    c[half:], s[half:] = 0.0, 0.0
    out[0::2], out[1::2] = c, s
    return out


def _energy(ops: FourierOps, X: np.ndarray) -> float:
    c = ops.system.scatter(X)[0]
    # ∫ cos² = ∫ sin² = L/2 for n ≥ 1, mean contributes c0²·L
    return float(0.5 * (c[0] ** 2 + 0.5 * np.sum(c[2:] ** 2)))


class _Space:
    """Active dofs: all but the frozen mean, optionally restricted to R u = u (odd subspace).

    ``base``: the state that supplies the frozen entries (the seed: its mean, and in the odd
    subspace its cos components, zero by the seed check). ``full`` writes the active entries into
    a copy of it, so the mean of the seed is kept (earlier versions: the frozen entries were set to
    zero, so 1 + cos x came back as cos x). ``base=None`` freezes them at zero (perturbations in
    the stability problems)."""

    def __init__(self, ops: FourierOps, n: int, odd: bool, base: np.ndarray | None = None,
                 keep_mean: bool = False, mean_note: str = "") -> None:
        mask = np.ones(n, bool)
        # H4/G3: the stability paths keep the mean as an unknown when it is not conserved
        # (keep_mean, from _mean_space); in the odd subspace it is 0 by symmetry
        mask[ops.mean_index] = bool(keep_mean) and not odd
        self.keep_mean, self.mean_note = bool(keep_mean) and not odd, mean_note
        if odd:
            mask &= ops.odd_mask(np.zeros(n))
        self.mask, self.odd, self.n = mask, odd, n
        # in the odd subspace R u = u forces the mean and the cos components to 0 exactly
        # (R f(x) = -f(-x)): the seed's rounding there is not kept
        self.base = np.zeros(n) if base is None or odd else np.array(base, dtype=float)
        self.base[mask] = 0.0
        self.mean_index = ops.mean_index

    def full(self, x: np.ndarray) -> np.ndarray:
        X = self.base.copy()
        X[self.mask] = x
        return X

    def active(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X)[self.mask]

    def describe(self) -> str:
        if self.odd:
            return "antisymmetric subspace R u = u (cos components frozen at 0), mean frozen"
        if self.keep_mean:
            return f"full space, mean kept as an unknown ({self.mean_note})"
        if self.mean_note:
            return f"full space without the mean ({self.mean_note})"
        return (f"full space, mean frozen at the seed's value {self.base[self.mean_index]:.6g} "
                "(conserved)")


def _mean_space(ops: FourierOps, n: int, apply, *, odd: bool = False,
                shift: float = 0.0) -> _Space:
    """The space of a stability computation, with the mean dropped only if it is conserved.

    H4/G3: equilibrium_eigenvalues, floquet_multipliers, symmetry_breaking_check and
    ecs_system dropped the mean (cos_0) without checking that the equations conserve it: with a
    reaction term (u_t = 0.5 u + u_xx) the mode k = 0, rate 0.5, was missing and the top
    eigenvalue read -0.5. The mean row of the map ``apply`` (minus ``shift`` x identity: 1 for a
    monodromy) is measured on two random full-space probes d: |(apply d - shift d)[mean]| /
    ||apply d - shift d||. Up to 1e-12 (rounding) the mean is conserved, the matrix is block
    triangular with the mean's eigenvalue equal to ``shift`` (-1: a preperiodic orbit, whose
    reflection maps the mean to minus itself), and dropping the mean loses only that
    value; above it the mean is kept as an unknown. The measured ratio is in ``describe()``."""
    rng = np.random.default_rng(0)
    rel = 0.0
    for _ in range(2):
        d = rng.standard_normal(n)
        y = np.asarray(apply(d), dtype=float) - shift * d
        rel = max(rel, abs(float(y[ops.mean_index])) / max(float(np.linalg.norm(y)), 1e-300))
    keep = rel > 1e-12 and not odd
    note = (f"mean row measured {rel:.1e} relative: "
            + ("not conserved, kept" if keep else "conserved to rounding, its eigenvalue "
               f"{f'{shift:g} (multiplier)' if shift else '0'} dropped"))
    return _Space(ops, n, odd=odd, keep_mean=keep, mean_note=note)


#: The full equations must hold at a returned solution: ‖full residual‖/scale <= FULL_RESIDUAL_FACTOR
#: x tol (tol, scale: those of the Newton solve, which sees only the active rows). The rows of the
#: frozen entries (the mean, and the cos components in the odd subspace) hold only if the equations
#: conserve them; otherwise the search returned a non-solution (earlier versions: for u_t = 1 an
#: "equilibrium" with full relative residual 1). The factor absorbs rounding in those rows.
FULL_RESIDUAL_FACTOR = 10.0


def _gate_full_residual(where: str, full: np.ndarray, sp: _Space, newton: NewtonKrylovHookstep,
                        scale: float) -> str:
    """Refuse a Newton result whose full residual (every row, frozen ones included) is above
    FULL_RESIDUAL_FACTOR x tol x scale; return the note that records the check otherwise."""
    full = np.asarray(full)
    tot = float(np.linalg.norm(full)) / scale
    frozen = float(np.linalg.norm(full[~sp.mask])) / scale
    active = float(np.linalg.norm(full[sp.mask])) / scale
    mean = float(abs(full[sp.mean_index])) / scale
    bound = FULL_RESIDUAL_FACTOR * float(newton.tol)
    if not tot <= bound:
        raise NewtonNotConverged(
            f"{where}: Newton converged on the active entries, but the full equations are not "
            f"satisfied: ‖full residual‖/scale = {tot:.3e} > {FULL_RESIDUAL_FACTOR:g} x tol = "
            f"{bound:.1e} (frozen rows {frozen:.3e}, of which the mean row {mean:.3e})",
            why="the solver freezes the mean (and, in the odd subspace, the cos components) at "
                "the seed's values; the equations do not keep them fixed, so no invariant "
                "solution with these frozen values exists"
                if frozen > active else "the active rows did not reach the tolerance",
            fix="check that the equations conserve the mean (no forcing of the k = 0 mode) and "
                "keep the symmetry of the subspace; or seed with the mean the solution must have",
            doc=_DOC)
    return (f"full residual (every row, frozen mean included) ‖·‖/scale = {tot:.3e} <= "
            f"{FULL_RESIDUAL_FACTOR:g} x tol = {bound:.1e}; frozen rows {frozen:.3e}")


# --------------------------------------------------------------------------- equilibria / TW
@renames("conatus.ecs.solutions:find_equilibrium")
def find_equilibrium(solver, x0: np.ndarray, newton: NewtonKrylovHookstep, *, odd: bool = True,
                     log=None, N=None) -> ECSSolution:
    """v(u) = 0. In the antisymmetric subspace (default) translations are broken: no phase
    condition needed. In the full space use :func:`find_travelling_wave` (c ≈ 0).

    ``solver``: a native ``Simulation``, an expert ``IVPSolver`` or a ``cn.Model`` with ``N=``.
    Scope (``SCOPE``): one periodic real-Fourier direction; other problems are refused with the
    alternatives."""
    solver, note = _solver_of(solver, "find_equilibrium", N=N)
    x0, seed = _seed_state(solver, x0, "find_equilibrium")
    if not odd:
        raise OptionError("find_equilibrium(odd=False): full-space equilibria have a translation "
                          "family", fix="find_travelling_wave (phase condition, c unknown, c ≈ 0 "
                          "for an equilibrium) instead", doc=_DOC)
    ops, v = FourierOps(solver), Flow(solver)
    sp = _Space(ops, solver.system.n, odd=True, base=x0)
    if np.abs(ops.reflect(x0) - x0).max() > 1e-12 * np.abs(x0).max():      # relative
        raise OptionError("find_equilibrium: the initial guess is not in the antisymmetric "
                          "subspace R u = u", fix="project it: x0 = (x0 + R x0) / 2 with "
                          "R = FourierOps(solver).reflect", doc=_DOC)
    size = float(np.linalg.norm(x0))         # the seed's size: trivial-state threshold
    jvp = lambda z, d: sp.active(v.jvp(sp.full(z), sp.full(d)))  # noqa: E731
    tF, tL = v.terms(x0)
    scale, rate_note = _term_scale({"‖M⁻¹F(u0)‖": np.linalg.norm(sp.active(tF)),
                                    "‖M⁻¹L u0‖": np.linalg.norm(sp.active(tL))}, "find_equilibrium")
    res = newton.solve(lambda z: sp.active(v(sp.full(z))), jvp, sp.active(x0), scale=scale, log=log)
    X = sp.full(res.z)
    vX = v(X)
    gate = _gate_full_residual("find_equilibrium", vX, sp, newton, scale)
    rel = float(np.linalg.norm(vX) / max(np.linalg.norm(X), 1e-300))  # meaningless if X ≈ 0
    sol = Equilibrium("equilibrium", X, {"space": sp.describe()}, rel, res, _energy(ops, X))
    sol.notes.append("residual = ‖v(u)‖/‖u‖ with v = M⁻¹(F − L u), evaluated in the full space")
    sol.notes.append(gate)
    sol.notes.append(rate_note)
    sol.notes += [t for t in (note, seed) if t]
    return _guard_trivial(sol, size)


@renames("conatus.ecs.solutions:find_travelling_wave")
def find_travelling_wave(solver, x0: np.ndarray, c0: float, newton: NewtonKrylovHookstep, *,
                         log=None, N=None) -> ECSSolution:
    """u(x, t) = U(x − c t): v(U) + c ∂x U = 0, unknowns (U, c), phase ⟨∂x U*, δU⟩ = 0.
    ``solver``: a ``Simulation``, an ``IVPSolver`` or a ``cn.Model`` with ``N=``; scope as
    :func:`find_equilibrium` (``SCOPE``). Equations that depend on x or on t are refused with
    :class:`SymmetryError`: such a state is no travelling wave. A solution whose speed is zero within the Newton
    accuracy (``TW_SPEED_TOL``) is returned as an :class:`Equilibrium` (kind "equilibrium",
    ``params['c']`` kept, the measured value in the notes)."""
    solver, note = _solver_of(solver, "find_travelling_wave", N=N)
    x0, seed = _seed_state(solver, x0, "find_travelling_wave")
    ops, v = FourierOps(solver), Flow(solver)
    _require_relative(solver, ops, x0, "find_travelling_wave")
    sp = _Space(ops, solver.system.n, odd=False, base=x0)
    ref = {"t": ops.ddx(x0)}

    def R(z):
        X, c = sp.full(z[:-1]), z[-1]
        return np.concatenate([sp.active(v(X) + c * ops.ddx(X)), [0.0]])

    def J(z, d):
        X, c = sp.full(z[:-1]), z[-1]
        dX, dc = sp.full(d[:-1]), d[-1]
        body = v.jvp(X, dX) + c * ops.ddx(dX) + dc * ops.ddx(X)
        return np.concatenate([sp.active(body), [ref["t"] @ dX]])

    size = float(np.linalg.norm(x0))         # the seed's size: trivial-state threshold
    tF, tL = v.terms(x0)
    scale, rate_note = _term_scale({"‖M⁻¹F(u0)‖": np.linalg.norm(sp.active(tF)),
                                    "‖M⁻¹L u0‖": np.linalg.norm(sp.active(tL)),
                                    "|c0| ‖∂x u0‖": abs(c0) * np.linalg.norm(sp.active(ops.ddx(x0)))},
                                   "find_travelling_wave")
    na = int(sp.mask.sum())
    # the state rows against the terms; the phase row of R is identically 0 (scale 0: exact)
    blocks = [(slice(0, na), scale), (slice(na, na + 1), 0.0)]
    try:
        res = newton.solve(R, J, np.concatenate([sp.active(x0), [c0]]), scale=blocks, log=log)
    except NewtonNotConverged as err:
        _note_repeated_stagnation(err, solver, c0)
        raise
    X, c = sp.full(res.z[:-1]), float(res.z[-1])
    full = v(X) + c * ops.ddx(X)
    gate = _gate_full_residual("find_travelling_wave", full, sp, newton, scale)
    rel = float(np.linalg.norm(full) / np.linalg.norm(X))
    rel = rel if np.linalg.norm(X) > 0 else float("inf")
    speed = abs(c) * float(np.linalg.norm(ops.ddx(X)))
    # against the terms at the solution too: the seed's terms (the Newton scale) can
    # be smaller than the solution's, and c is determined only to the solution's accuracy
    sF, sL = v.terms(X)
    sscale = max(scale, float(np.linalg.norm(sp.active(sF))), float(np.linalg.norm(sp.active(sL))))
    still = speed < TW_SPEED_TOL * float(newton.tol) * sscale
    cls, kind = (Equilibrium, "equilibrium") if still else (TravellingWave, "travelling_wave")
    sol = cls(kind, X, {"c": c, "space": sp.describe()}, rel, res, _energy(ops, X))
    sol.notes.append(f"speed check: |c| ‖∂x U‖ = {speed:.3e} vs TW_SPEED_TOL·tol·scale = "
                     f"{TW_SPEED_TOL * float(newton.tol) * sscale:.3e} (scale: the larger term "
                     "size, at the seed or at the solution)")
    sol.notes.append(gate)
    if still:
        sol.notes.append(f"c = {c:.3g} is zero within the Newton accuracy: this is an equilibrium "
                         "(relabelled from travelling_wave), not a travelling wave; start from a "
                         "c0 away from 0 or a seed of a wave to find one")
    sol.notes += [t for t in (note, seed) if t]
    sol.notes.append(rate_note)
    return _guard_trivial(sol, size)


#: Stalled travelling-wave searches of each solver in this session: (‖R‖/scale, final c, c0),
#: oldest first (earlier versions: five far seeds stopped on the same ‖R‖ = 4.013e-03, one
#: stagnation point found five times, each refusal saying only "not converged"). Weak keys: a
#: solver that is gone takes its history with it.
_TW_STAGNATIONS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _note_repeated_stagnation(err: NewtonNotConverged, solver: object, c0: float) -> None:
    """Add to the refusal of a failed find_travelling_wave that an earlier search of the same
    solver stalled at the same point: the same final residual and the same final wave speed, each
    to a relative 1e-3 (INTERNAL SAME_STAGNATION). Only a stalled search counts (``err.stalled``:
    no decrease of ‖R‖ at the end); one cut by its budget while ‖R‖ still fell is no stagnation
    point (two 2-iteration searches from the same seed were told they
    had found "a local minimum of ‖R‖"). A note on the error only; nothing is retried or changed."""
    rel = getattr(err, "relative_residual", None)
    last = getattr(err, "last_iterate", None)
    if (not getattr(err, "stalled", False) or rel is None or not np.isfinite(rel)
            or last is None or not np.size(last)):
        return
    c_end = float(np.real(np.ravel(last)[-1]))
    try:
        seen = _TW_STAGNATIONS.setdefault(solver, [])
    except TypeError:                                  # a solver without weak references
        return
    same = [(r, c, s0) for r, c, s0 in seen if abs(rel - r) <= 1e-3 * max(r, rel)
            and abs(c_end - c) <= 1e-3 * max(1.0, abs(c), abs(c_end))]
    seen.append((float(rel), c_end, float(c0)))
    if not same:
        return
    s0 = same[0][2]
    note = (f"stalled at the same point as {len(same)} earlier search(es) of this solver "
            f"(‖R‖/scale = {rel:.4e}, c = {c_end:.6g}; the first from c0 = {s0:g}): these "
            "seeds lead to one point where Newton stalls; unless more iterations converge from "
            "it, it is a stagnation point of the residual (a local minimum of ‖R‖), not a "
            "travelling wave, and another far seed may reach it again")
    err.why = note if not err.why else f"{err.why}; {note}"
    seed_fix = ("seed from a state near the wave (a run that approaches it, a continuation from a "
                "known wave, the wave at a nearby parameter) rather than another far seed")
    err.fix = seed_fix if not err.fix else f"{err.fix}; or {seed_fix}"


# --------------------------------------------------------------------------- periodic orbits
class _Orbit:
    """G(u, T, ℓ) = S τ_ℓ Φ_T(u) − u with S = I (RPO) or R (pre-periodic orbit)."""

    def __init__(self, solver, nsteps: int, reflect: bool) -> None:
        self.solver, self.nsteps, self.reflect = solver, int(nsteps), bool(reflect)
        self.ops, self.v = FourierOps(solver), Flow(solver)
        self._maps: dict[float, _CachedFlowMap] = {}

    def flow(self, T: float) -> _CachedFlowMap:
        """The map of ``nsteps`` steps of size T / nsteps (a few kept, keyed by T). A FlowMap keeps
        the step it was built with (``FlowMap.dt``), so a kept map evaluates at its own T whatever
        the solver's step is (earlier versions: G(X, 1), G(X, 2), G(X, 1) gave two different values
        of G(X, 1), the map of T = 1 running at the step of T = 2). The solver's step is put back
        after the construction."""
        if T not in self._maps:
            if len(self._maps) > 4:
                self._maps.clear()
            old = float(self.solver.dt)
            self.solver.set_dt(T / self.nsteps)
            try:
                self._maps[T] = _CachedFlowMap(self.solver, self.nsteps)
            finally:
                if float(self.solver.dt) != old:
                    self.solver.set_dt(old)
        return self._maps[T]

    def S(self, X):
        return self.ops.reflect(X) if self.reflect else X

    def G(self, X, T, ell):
        return self.S(self.ops.translate(self.flow(T)(X), ell)) - X

    def dPhi_dT(self, X, T):
        """∂Φ_T(X)/∂T of the discrete map Φ_T = (one step of size T/n)^n, by a central
        difference of two discrete maps, step PERIOD_FD_REL x T (error O(h²) plus rounding
        eps/h); cached for the last (X, T): one Newton iterate needs it once, GMRES many times."""
        from .._arrays import value_key
        key = (value_key(X), float(T))
        if getattr(self, "_dT_key", None) != key:
            h = PERIOD_FD_REL * abs(float(T))
            self._dT_col = (self.flow(T + h)(X) - self.flow(T - h)(X)) / (2 * h)
            self._dT_key = key
        return self._dT_col

    def dG(self, X, T, ell, dX, dT, dell):
        """Tangent of G. The X column is the exact discrete tangent (FlowMap.jvp); the T column
        is the derivative of the discrete map with respect to its period, ∂Φ_T/∂T, by a central
        difference (:meth:`dPhi_dT`, as the 3-D shooting solver). The endpoint velocity
        v(Φ_T(u)), used before, is the derivative of the continuous flow: it differs from the
        discrete one by O(dt) (earlier versions: relative 0.1 for RK111, n = 10, T = 1 on
        u_t = -u) and only slowed Newton; the residual G, hence the converged solution, is
        unchanged."""
        fm = self.flow(T)
        PhX = fm.trajectory(X)[-1]
        body = fm.jvp(X, dX)
        if dT != 0:
            body = body + dT * self.dPhi_dT(X, T)
        body = self.ops.translate(body, ell) + dell * self.ops.ddx(self.ops.translate(PhX, ell))
        return self.S(body) - dX


@renames("conatus.ecs.solutions:find_relative_periodic_orbit")
def find_relative_periodic_orbit(solver, x0: np.ndarray, T0: float, ell0: float,
                                 newton: NewtonKrylovHookstep, *, steps: int, reflect: bool = False,
                                 log=None) -> ECSSolution:
    """S τ_ℓ Φ_T(u) = u with unknowns (u, T, ℓ) and phase conditions ⟨v(u*), δu⟩ = 0 (time),
    ⟨∂x u*, δu⟩ = 0 (translation). ``reflect=True`` gives pre-periodic orbits R τ_ℓ Φ_T u = u
    (the ℓ freedom there is the choice of reflection point, pinned by the translation phase).
    ``solver``: a ``Simulation`` or an ``IVPSolver`` (its scheme defines the discrete map); scope
    as :func:`find_equilibrium` (``SCOPE``)."""
    solver, _ = _solver_of(solver, "find_relative_periodic_orbit", need_scheme=True)
    x0, seed = _seed_state(solver, x0, "find_relative_periodic_orbit")
    orb = _Orbit(solver, steps, reflect)
    _require_relative(solver, orb.ops, x0, "find_relative_periodic_orbit", reflect=reflect)
    sp = _Space(orb.ops, solver.system.n, odd=False, base=x0)
    ref = {"v": orb.v(x0), "t": orb.ops.ddx(x0)}

    def R(z):
        X, T, ell = sp.full(z[:-2]), z[-2], z[-1]
        return np.concatenate([sp.active(orb.G(X, T, ell)), [0.0, 0.0]])

    def J(z, d):
        X, T, ell = sp.full(z[:-2]), z[-2], z[-1]
        dX = sp.full(d[:-2])
        body = orb.dG(X, T, ell, dX, d[-2], d[-1])
        return np.concatenate([sp.active(body), [ref["v"] @ dX, ref["t"] @ dX]])

    # G = S τ_ℓ Φ_T(u) − u is in the units of u: the seed's active size, unfloored (
    # 0.5.0: max(1, ‖x0‖), an absolute test for a state in small units)
    scale, scale_note = _term_scale({"‖u0‖ (active)": np.linalg.norm(sp.active(x0))},
                                    "find_relative_periodic_orbit")
    na = int(sp.mask.sum())
    blocks = [(slice(0, na), scale), (slice(na, na + 2), 0.0)]
    res = newton.solve(R, J, np.concatenate([sp.active(x0), [T0, ell0]]), scale=blocks, log=log)
    X, T, ell = sp.full(res.z[:-2]), float(res.z[-2]), float(res.z[-1])
    ell = float((ell + orb.ops.L / 2) % orb.ops.L - orb.ops.L / 2)       # shift in [−L/2, L/2)
    full = orb.G(X, T, ell)
    gate = _gate_full_residual("find_relative_periodic_orbit", full, sp, newton, scale)
    rel = float(np.linalg.norm(full) / np.linalg.norm(X))
    kind = "preperiodic_orbit" if reflect else "relative_periodic_orbit"
    cls = PreperiodicOrbit if reflect else RelativePeriodicOrbit
    sol = cls(kind, X, {"T": T, "ell": ell, "nsteps": steps, "dt": T / steps,
                                "scheme": solver.scheme}, rel, res, _energy(orb.ops, X))
    sol.notes.append("residual = ‖S τ_ℓ Φ_T(u) − u‖/‖u‖ of the discrete map (exact FlowMap)")
    sol.notes.append(gate)
    sol.notes.append(scale_note)
    if seed:
        sol.notes.append(seed)
    return _guard_multiple(_guard_steady(_guard_trivial(sol, scale), orb), orb)


# --------------------------------------------------------------------------- stability
def _note_mean(sol, where: str, sp: _Space) -> None:
    """Record the mean decision of a stability computation in ``sol.stability`` (when present)."""
    st = getattr(sol, "stability", None)
    if isinstance(st, dict):
        st[f"{where}: space"] = sp.describe()


@renames("conatus.ecs.solutions:equilibrium_eigenvalues")
def equilibrium_eigenvalues(solver, sol: ECSSolution, n_modes: int, *, dense_max: int = DENSE_MAX,
                            arnoldi_tol: float = REQUIRED) -> np.ndarray:
    """``n_modes`` leading eigenvalues (largest real part) of the Jacobian of v (+ c ∂x for a TW),
    full space (the mean dropped only if measured conserved, :func:`_mean_space`; the decision
    is in ``sol.stability``): dense QZ if the active size ≤ ``dense_max`` (declared default
    DENSE_MAX), ARPACK otherwise at the accuracy ``arnoldi_tol`` (required: the
    budget is declared, the tolerance required; ``k=`` is the former name of
    ``n_modes``, k being a wavenumber everywhere else).
    Marginal eigenvalues (translation) are part of the output. A travelling wave must carry
    ``params['c']`` (it never falls back to the fixed frame, c = 0); an equilibrium
    without it has c = 0 by definition."""
    if "c" in sol.params:
        c = sol.params["c"]
    elif sol.kind == "equilibrium":
        c = 0.0
    else:
        raise _MissingSpeedError(f"equilibrium_eigenvalues: {sol.kind} without params['c'] (the "
                                 "co-moving frame speed); refusing to analyse it in the fixed frame",
                                 fix="pass the solution returned by find_travelling_wave (it "
                                 "carries params['c'])", doc=_DOC)
    tol = _arpack_tol(arnoldi_tol, "equilibrium_eigenvalues")
    # a Simulation (or a cn.Model refused with its fix) like the finders
    solver, _ = _solver_of(solver, "equilibrium_eigenvalues")
    ops, v = FourierOps(solver), Flow(solver)
    sp = _mean_space(ops, solver.system.n, lambda d: v.jvp(sol.X, d) + c * ops.ddx(d))
    _note_mean(sol, "equilibrium_eigenvalues", sp)
    m = int(sp.mask.sum())

    def matvec(d):
        return sp.active(v.jvp(sol.X, sp.full(d)) + c * ops.ddx(sp.full(d)))
    if m <= dense_max:                     # small systems: dense (ARPACK can miss marginal modes)
        A = np.column_stack([matvec(e) for e in np.eye(m)])
        ev = np.linalg.eigvals(A)
    else:
        ev = spla.eigs(spla.LinearOperator((m, m), dtype=float, matvec=matvec), k=n_modes,
                       which="LR", return_eigenvectors=False, tol=tol, v0=start_vector(m))
    return ev[largest_first(ev, ev.real)][:n_modes]


@renames("conatus.ecs.solutions:floquet_multipliers")
def floquet_multipliers(solver, sol: ECSSolution, n_modes: int, *, dense_max: int = DENSE_MAX,
                        marginal_overlap_min: float = 0.99, arnoldi_tol: float = REQUIRED) -> dict:
    """``n_modes`` leading Floquet multipliers of S τ_ℓ J_T (monodromy of the discrete map, full
    space; the mean dropped only if measured conserved, returned in ``'space'``): dense if the active size ≤ ``dense_max`` (declared default), ARPACK
    otherwise with its required accuracy ``arnoldi_tol`` (``k=``: former name of ``n_modes``). The
    marginal time and translation directions are identified by the overlap of the eigenvectors
    with v(u) and ∂x u (overlap > ``marginal_overlap_min``, declared and returned), and counted."""
    tol = _arpack_tol(arnoldi_tol, "floquet_multipliers")
    solver, _ = _solver_of(solver, "floquet_multipliers", need_scheme=True)   # as the finders
    T, ell = sol.params["T"], sol.params["ell"]
    orb = _Orbit(solver, sol.params["nsteps"], sol.kind == "preperiodic_orbit")
    fm = orb.flow(T)
    sp = _mean_space(orb.ops, solver.system.n,
                     lambda d: orb.S(orb.ops.translate(fm.jvp(sol.X, d), ell)),
                     shift=-1.0 if sol.kind == "preperiodic_orbit" else 1.0)   # R maps the mean to -mean
    _note_mean(sol, "floquet_multipliers", sp)
    m = int(sp.mask.sum())
    def matvec(d):
        return sp.active(orb.S(orb.ops.translate(fm.jvp(sol.X, sp.full(d)), ell)))
    if m <= dense_max:
        lam, vec = np.linalg.eig(np.column_stack([matvec(e) for e in np.eye(m)]))
    else:
        lam, vec = spla.eigs(spla.LinearOperator((m, m), dtype=float, matvec=matvec), k=n_modes,
                             which="LM", tol=tol, v0=start_vector(m))
    order = largest_first(lam, np.abs(lam))
    lam, vec = lam[order][:n_modes], vec[:, order][:, :n_modes]
    vt = sp.active(orb.v(sol.X))
    vx = sp.active(orb.ops.ddx(sol.X))
    marg = []
    # a direction that is exactly zero (v(u) = 0 at an equilibrium, du/dx = 0 for a state
    # independent of x) is not a marginal direction: its overlap was 0/0, NaN with a
    # RuntimeWarning (review H15); it is skipped and named in "marginal_absent"
    nt, nx = float(np.linalg.norm(vt)), float(np.linalg.norm(vx))
    absent = ([] if nt > 0 else ["time (v(u) = 0)"]) + ([] if nx > 0 else ["translation (du/dx = 0)"])
    for i in range(len(lam)):
        w = vec[:, i] / np.linalg.norm(vec[:, i])
        ot = abs(np.vdot(w, vt)) / nt if nt > 0 else 0.0
        ox = abs(np.vdot(w, vx)) / nx if nx > 0 else 0.0
        if max(ot, ox) > marginal_overlap_min:
            marg.append((i, "time" if ot >= ox else "translation", complex(lam[i])))
    return {"multipliers": lam, "exponents": np.log(lam.astype(complex)) / T, "marginal": marg,
            "marginal_absent": absent, "marginal_overlap_min": float(marginal_overlap_min),
            "space": sp.describe()}


def symmetry_breaking_check(solver, sol: ECSSolution, *, dense_max: int = DENSE_MAX,
                            unstable_tol: float,
                            coupling_tol: float, symmetry_tol: float = 1e-10) -> dict:
    """Stability of a reflection-symmetric equilibrium (R u = u) in **each isotypic component**
    of the reflection R: the Jacobian commutes with R, so its spectrum
    splits into the symmetric block (R v = v, what a subspace computation sees) and the
    antisymmetric block (R v = −v, invisible there). Both blocks are computed (dense, size
    ≤ ``dense_max``, explicit). The cross blocks (sym → anti and anti → sym) are **measured**; the
    check is refused if their norm relative to the diagonal blocks exceeds ``coupling_tol``.
    An eigenvalue counts as unstable if Re λ > ``unstable_tol`` (explicit, reported). The
    antisymmetric block holds the marginal translation mode ∂x u (λ ≈ 0): it is **not** identified
    and removed; it stays out of the count only because its Re λ is below ``unstable_tol`` (so
    ``unstable_tol`` must exceed its numerical |Re λ|). The solution must satisfy
    max|R u − u| <= ``symmetry_tol`` · max|u| (declared, returned)."""
    solver, _ = _solver_of(solver, "symmetry_breaking_check")   # a Simulation too
    ops, v = FourierOps(solver), Flow(solver)
    asym = float(np.abs(ops.reflect(sol.X) - sol.X).max() / np.abs(sol.X).max())
    if asym > symmetry_tol:
        raise SymmetryError(f"symmetry_breaking_check: the solution is not reflection-symmetric "
                            f"(max|R u − u| / max|u| = {asym:.1e} > symmetry_tol = {symmetry_tol:g})",
                            fix="pass an equilibrium found in the symmetric subspace "
                            "(find_equilibrium(odd=True), the default), or a looser symmetry_tol if the "
                            "asymmetry is rounding", doc=_DOC)
    n = solver.system.n
    msp = _mean_space(ops, n, lambda d: v.jvp(sol.X, d))
    _note_mean(sol, "symmetry_breaking_check", msp)
    # the mean (a cos component, R maps it to minus itself) joins the antisymmetric block when
    # it is not conserved (G3: u_t = u + u_xx + f, mean rate +1, read "no instability")
    base = msp.mask.copy()
    sym = base & ops.odd_mask(np.zeros(n))          # R v = v : sin components
    anti = base & ~sym                               # R v = −v: cos components
    m = int(base.sum())
    if m > dense_max:
        raise OptionError(f"symmetry_breaking_check: size {m} > dense_max = {dense_max} (the "
                          "isotypic blocks are computed dense)",
                          fix=f"pass dense_max >= {m} if the memory allows (m² doubles), or a "
                          "coarser solver", doc=_DOC)
    idx = np.flatnonzero(base)
    Jfull = np.empty((n, m))
    for j, i in enumerate(idx):
        e = np.zeros(n)
        e[i] = 1.0
        Jfull[:, j] = v.jvp(sol.X, e)
    col = {k: np.isin(idx, np.flatnonzero(msk)) for k, msk in (("symmetric", sym), ("antisymmetric", anti))}
    blk = lambda r, c: Jfull[np.flatnonzero(r)][:, col[c]]          # noqa: E731
    diag = max(np.linalg.norm(blk(sym, "symmetric")), np.linalg.norm(blk(anti, "antisymmetric")))
    coupling = max(np.linalg.norm(blk(anti, "symmetric")), np.linalg.norm(blk(sym, "antisymmetric"))) / diag
    if coupling > coupling_tol:
        raise SymmetryError(f"symmetry_breaking_check: the Jacobian couples the isotypic blocks "
                            f"(relative cross-block norm {coupling:.2e} > coupling_tol = "
                            f"{coupling_tol:g})",
                            why="the reflection is not a symmetry of the equations at this solution",
                            fix="check that the forcing and the solution share the reflection; "
                            "coupling_tol only absorbs rounding", doc=_DOC)
    blocks = {"symmetric": np.linalg.eigvals(blk(sym, "symmetric")),
              "antisymmetric": np.linalg.eigvals(blk(anti, "antisymmetric"))}
    blocks = {k: b[np.argsort(-b.real)] for k, b in blocks.items()}
    lead = {k: b[0] for k, b in blocks.items()}
    anti_unstable = [complex(x) for x in blocks["antisymmetric"] if x.real > unstable_tol]
    verdict = (f"symmetry-breaking instability (Re λ > {unstable_tol:g})" if anti_unstable else
               f"no symmetry-breaking instability (antisymmetric block: Re λ ≤ {unstable_tol:g} "
               "up to the marginal translation mode)")
    out = {"blocks": blocks, "leading": lead, "unstable_antisymmetric": anti_unstable,
           "verdict": verdict, "coupling": float(coupling), "unstable_tol": float(unstable_tol),
           "coupling_tol": float(coupling_tol), "symmetry_tol": float(symmetry_tol),
           "mean": msp.describe()}
    sol.stability["symmetry_breaking_check"] = f"{verdict}; cross-block coupling {coupling:.1e}"
    return out
