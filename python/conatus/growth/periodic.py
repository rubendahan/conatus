"""Transient growth and Floquet exponents of any linear problem about a time-periodic base flow.

The user writes one linear IR problem per wave (kx, kz) in which the base flow appears through
non-constant-coefficient (NCC) fields, and gives the base flow by its time harmonics,

    U(y, t) = Σ_m U_m(y) e^{2πimt/P}       ,

exactly as for :func:`conatus.floquet.hill_from_plan`. The plan is compiled with U := 0, U_m and
2 U_m (linearity and mass independence checked, :func:`conatus.floquet.harmonic_matrices`), which
gives the descriptor system

    M X' + L0 X = -B(t) X,      B(t) = Σ_m e^{2πimt/P} B_m,      B_m = L(U := U_m) - L(U := 0).

Two analyses share this operator (:class:`PeriodicOperator`):

* optimal energy gain G(t0, T) = max ‖u(t0 + T)‖² / ‖u(t0)‖² over admissible u(t0): the
  propagator of the IMEX Runge–Kutta scheme (L0 implicit, every base-flow term explicit at the
  exact stage times, like an IVPSolver with the base flow on the right-hand side), the exact
  energy Gram matrix of the declared fields, the SVD on the admissible inputs;
* Floquet exponents: the Hill operator of the same matrices (continuous in time), or the
  eigenvalues of the discrete monodromy matrix Φ(t0, P) on the admissible states.

"Admissible" = the states for which the algebraic rows of the system (rows without mass:
continuity, boundary conditions) hold for some value of the non-state unknowns (pressure, taus,
gauges): the discrete Leray projection with the boundary conditions of this discretization, as
:class:`conatus.adjoint.nlop.AdmissibleProjector` for the IVP.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..errors import OptionError
from ..floquet.hill_general import HillBlocks, harmonic_matrices, hill_from_blocks
from ..tolerances import NCC_TAIL_TOL, REQUIRED, require
from .propagator import GainResult, gain, propagator
from .steady_propagator import (NO_DIGIT, PencilPropagator, _SingularPencil,
                                steady_propagator)
from .._deprecation import renames
from .._repr import compact_repr

__all__ = ["PeriodicOperator", "periodic_operator", "periodic_operator_from_plan", "OptimalGain",
           "optimal_gain", "operator_gain", "FloquetExponents", "floquet_exponents",
           "operator_floquet"]

_DOC = "docs/site/guide/dynamics/nonmodal.md"

LEAK_MAX = 1e-8
"""Default bound on the admissible leak of the monodromy matrix, ||Phi Z - Z (Z* Phi Z)|| / ||Phi Z||
(method='monodromy'): the same bound as the residual filter of the Hill method (residual_max)."""

#: Folding of Im mu into (-pi/P, pi/P]: an exponent within FOLD_ROUNDING x (2 pi / P) of the lower
#: end is on it to the rounding of the mod (a few eps of w), and moves up by one period; nothing
#: else is moved.
FOLD_ROUNDING = 1e3 * 2.220446049250313e-16
#: method='monodromy': the monodromy matrix is integrated again with twice the steps, and the
#: relative change of each returned multiplier (an estimate of the time-integration error, which
#: the eigen-residual of the computed Phi does not see) above MONODROMY_STEP_TOL warns
#: (ResolutionWarning). Multipliers below MONODROMY_NEGLIGIBLE times the largest are not judged
#: (their relative change is that of a decayed mode). 8 steps of RK443 gave 2.9e7
#: for exp(0.5), printed with residual 0.
MONODROMY_STEP_TOL = 1e-4
MONODROMY_NEGLIGIBLE = 1e-6
#: method='hill': the leading exponent is computed again with Nh + max(2, Nh // 4) harmonics
#: (shift-invert at that exponent). A change above HILL_NH_DRIFT_TOL x max(|mu|, omega) warns
#: (ResolutionWarning) and is listed in ``details``. A resolved exponent moves by about 0.1 x
#: its harmonic tail (HILL_TAIL_TOL = 1e-6 gives <= 1e-7) (09/12/2026): spurious
#: eigenvalues of a nonnormal Hill pencil (x' = (diag(d) + K N) x, K = 1e4 .. 1e5) passed
#: residual_max with residuals 1e-10 and moved by 1e-3 .. 4e-2 between windows and targets.
HILL_NH_DRIFT_TOL = 1e-7
#: optimal gain about a time-dependent base: G is computed again with 2 x steps; a relative change
#: above GAIN_STEP_TOL warns (ResolutionWarning) and is stated in explain(). The same rule as
#: low with no word; the discrete gain converges at the order of the scheme, so the change from
#: steps to 2 x steps estimates the time-step error of the returned G).
GAIN_STEP_TOL = 1e-4
#: The error of an exponent about a base that is not resolved in t (a table), relative to max(|mu|, omega),
#: is ESTIMATED as this times the change of its harmonics: the largest of 200 variants measured against an ODE.
#: Not a bound: near a stability boundary 19 times the change was measured.
BASE_CHANGE_FACTOR = 2.8
#: optimal gain about a steady base (growth.steady_propagator): the same number is the accuracy a
#: gain is allowed silently. The measured difference between two propagators (step h and h/2) plus
#: the frame-offset part below is ``OptimalGain.rounding``; above it a CorrectnessWarning is given.
#:
#: A frame offset c (a uniform translation of base and walls) adds i k c to every rate. It is
#: shifted out of the exponential exactly, but the operator is assembled with entries of size
#: |k c| = |w|, whose rounding stays: about FRAME_OFFSET_ROUNDING x eps |w| T of G (relative).
#: Measured (Couette and Poiseuille, c 1e6 to 1e12): 0.3 to 32 x eps |k c| T. Above GAIN_STEP_TOL
#: the gain is refused, naming the offset.
FRAME_OFFSET_ROUNDING = 50.0
#: Balancing of the Hill pencil: per-equation and per-unknown scales (powers of 2, the same on
#: every harmonic) are bounded by 2**HILL_BALANCE_MAX_EXP; at most HILL_BALANCE_SWEEPS sweeps.
HILL_BALANCE_MAX_EXP = 256
HILL_BALANCE_SWEEPS = 400


# ---------------------------------------------------------------------------- the operator
@dataclass
class PeriodicOperator:
    """Discrete operator M X' + L0 X = -Σ_m e^{2πimt/P} B_m X of one wave, and its state layout.

    ``state_cols``: columns of the prognostic unknowns (those with a time derivative), in plan
    order; ``other_cols``: pressure, taus, gauges. ``W``: exact energy Gram matrix on the state
    columns (weights of the declared fields, zero for the other prognostic fields, which is
    refused when it matters, see :meth:`energy_factor`)."""
    __repr__ = compact_repr   # one line, arrays by shape (as)

    M: np.ndarray
    L0: np.ndarray
    harmonics: dict[int, np.ndarray]
    cols: list
    state_cols: np.ndarray
    other_cols: np.ndarray
    W: np.ndarray
    period: float
    fields: dict[str, float]
    label: str
    rank_tol: float
    notes: list[str] = field(default_factory=list)
    _Z: np.ndarray | None = field(default=None, repr=False)
    _rank: str = field(default="", repr=False)
    # (equation index, component, kind) of each row, for the scaling of the equations
    _rows: list | None = field(default=None, repr=False)
    # True when the coefficient of a velocity tau in the continuity equation is the compiler's own
    # choice (native walls), not part of the user's equations: _free_divergence_tau
    _free_tau: bool = field(default=False, repr=False)
    # the line of the given callables sampled off the grid ("" without one)
    _probed: str = field(default="", repr=False)
    # largest change of a harmonic of the base, relative, between two samplings in t (0: resolved)
    _base_change: float = field(default=0.0, repr=False)

    def _exponent_accuracy(self, stated: float, mu: complex) -> dict:
        """The line of ``details`` for a base not resolved in t: the larger of the ``stated`` accuracy of an
        exponent (relative to max(|mu|, omega)) and what the harmonics of the base allow."""
        if not self._base_change > 0:
            return {}
        rel = max(stated, BASE_CHANGE_FACTOR * self._base_change)
        size = rel * max(abs(mu), 2 * np.pi / self.period)
        return {"estimated error of the leading exponent": f"{size:.1e} ({rel:.1e} of max(|mu|, omega); the "
                f"harmonics of the base are known to {self._base_change:.1e})"}

    @property
    def n(self) -> int:
        return self.M.shape[0]

    @property
    def state_names(self) -> list[str]:
        out: list[str] = []
        for j in self.state_cols:
            nm = self.cols[j][0]
            if nm not in out:
                out.append(nm)
        return out

    def B(self, t: float) -> np.ndarray:
        """B(t) = Σ_m e^{2πimt/P} B_m."""
        out = np.zeros_like(self.L0)
        for m, Bm in self.harmonics.items():
            out = out + np.exp(2j * np.pi * m * t / self.period) * Bm
        return out

    def _row_labels(self, rows: np.ndarray) -> np.ndarray | None:
        """A number per (equation, component, bulk or wall) of the ``rows``; None when they are not recorded."""
        if not self._rows or len(self._rows) != self.M.shape[0]:
            return None
        seen: dict = {}
        return np.array([seen.setdefault(str(self._rows[i]), len(seen)) for i in rows], int)

    def admissible_basis(self) -> np.ndarray:
        """Z (state coordinates, orthonormal columns) spanning the admissible states.

        Algebraic rows C = [C_s, C_o] (state / non-state columns); s is admissible iff
        C_s s ∈ range(C_o), i.e. N^H C_s s = 0 with N an orthonormal basis of the left null space
        of C_o (``conatus._constraints``: rows scaled to unit norm, a full-row-rank C_o imposes
        no constraint). Both ranks are decided with the declared relative tolerance ``rank_tol``,
        the constraint rank relative to ||C_s|| (not to the projected rows, whose rounding
        residue was ranked as a constraint until 0.5.0, GP1); reported by :meth:`explain`."""
        if self._Z is not None:
            return self._Z
        from .._constraints import eliminate_other_columns, rank_against
        alg = np.nonzero(~np.any(self.M != 0, axis=1))[0]
        Cs = self.L0[np.ix_(alg, self.state_cols)]
        Co = self.L0[np.ix_(alg, self.other_cols)]
        A, smax, _ = eliminate_other_columns(
            Cs, Co, self.rank_tol, names=tuple([self.cols[j][0] for j in c] for c in (self.state_cols, self.other_cols)),
            equations=self._row_labels(alg))
        if A.shape[0] == 0:
            A = np.zeros((1, len(self.state_cols)), dtype=self.L0.dtype)
        _, s, Vh = np.linalg.svd(A, full_matrices=True)
        r = rank_against(s, smax, self.rank_tol)
        Z = Vh[r:].conj().T
        kept = s[r - 1] / smax if r else float("nan")
        dropped = s[r] / smax if r < s.size and smax > 0 else 0.0
        self._rank = (f"admissible states: {Z.shape[1]} of {len(self.state_cols)} state "
                      f"coefficients ({len(alg)} algebraic rows, constraint rank {r}; smallest kept "
                      f"singular value {kept:.1e}, largest dropped {dropped:.1e}, relative; "
                      f"rank_tol = {self.rank_tol:g})")
        self._Z = Z
        return Z

    def energy_factor(self) -> np.ndarray:
        """F with ‖F x‖² = xᴴ W x: the Hermitian square root W^½ = V Λ^½ Vᴴ of the exact Gram W.

        Being a function of W, it is block-diagonal whenever W is (row j of F belongs to the
        component of state column j). Until this returned Λ^½ Vᴴ (rows ordered by
        eigenvalue, mixing components when blocks of W are equal): same norms and gains (a
        unitary factor on the left), but rows that could not be read per component."""
        lam, V = np.linalg.eigh(self.W)
        if lam.min() < -1e-12 * max(lam.max(), 1e-300):
            raise RuntimeError("energy Gram matrix is not positive semi-definite")
        return (V * np.sqrt(np.clip(lam, 0.0, None))[None, :]) @ V.conj().T

    def hill(self, Nh: int) -> HillBlocks:
        """Hill operator of the same matrices: (L0 + B_0 + (μ + i n ω) M) x_n + Σ_{m≠0} B_m x_{n-m}."""
        return hill_from_blocks(self.M, self.L0, self.harmonics, Nh=Nh,
                                omega=2 * math.pi / self.period, label=self.label,
                                note="Blocks of the periodic operator (growth.periodic): the same "
                                     "M, L0 and base-flow harmonics B_m as the optimal gain.")

    def explain(self) -> str:
        if not self._rank:
            self.admissible_basis()
        ms = sorted(self.harmonics)
        w = ", ".join(f"{k}: {v:g}" for k, v in self.fields.items())
        return (f"Periodic linear operator ({self.label}): system size {self.n}, state "
                f"{'+'.join(self.state_names)} ({len(self.state_cols)} coefficients), base-flow "
                f"harmonics m in {ms}, period P = {self.period:g}. M X' + L0 X = -B(t) X, "
                f"B(t) = sum_m e^(2 pi i m t/P) B_m, B_m = L(U := U_m) - L(U := 0) (same plan, "
                f"linearity in U and mass independence checked). Energy E = 1/2 sum_f w_f "
                f"int |f|^2 (exact Gram matrix; weights {{{w}}}). {self._rank}. "
                + " ".join(self.notes))


def _zero_like(f) -> Callable:
    return lambda *X: 0.0 * X[0]


def periodic_operator_from_plan(make_plan: Callable[[Mapping[Any, Any]], Any],
                                base: Mapping[Any, Mapping[int, Any]], *,
                                fields: Mapping[str, float] | tuple[str, ...], period: float,
                                group: Any = None, label: str = "periodic base flow",
                                linearity_tol: float = 1e-12,
                                rank_tol: float = 1e-10,
                                steady: bool = False,
                                instants: Mapping[Any, list] | None = None) -> PeriodicOperator:
    """:class:`PeriodicOperator` of the plan ``make_plan(ncc)`` (ncc = base-flow data).

    ``base[field][m]``: harmonic U_m of each base field (callable on the grid, like any NCC).
    ``fields``: energy fields, a tuple of unknown names (weight 1) or a mapping name -> weight
    (E = 1/2 Σ w_f ∫ |f|²); every prognostic unknown that is not listed gets weight 0, which
    :meth:`PeriodicOperator.energy_factor` users see refused if it leaves admissible states
    without energy. ``group``: the group of the plan (Fourier wavenumbers), None for a 1D plan.

    The base flow and the other callable coefficients are sampled off the grid, as for
    ``eigenvalues`` (UnderResolvedWarning when the grid does not represent them). ``instants``:
    the base fields at a few instants ({field: [callable]}); default: summed from ``base``.
    """
    from ..linearize.inner_product import InnerProduct
    if not (isinstance(period, (int, float)) and period > 0 and math.isfinite(period)):
        raise OptionError(f"period = {period!r}", why="the base flow is periodic in time",
                          fix="pass period > 0", doc=_DOC)
    if isinstance(fields, str):
        fields = (fields,)
    weights = dict(fields) if isinstance(fields, Mapping) else {f: 1.0 for f in fields}
    if not weights or any(not (w > 0) for w in weights.values()):
        raise OptionError(f"fields = {fields!r}", why="the energy needs at least one field, "
                          "each with a weight > 0", fix='fields=("u", "v", "w")', doc=_DOC)
    if steady and base:
        raise OptionError("steady=True with base-flow harmonics", doc=_DOC)
    if not base and not steady:
        raise OptionError("no base-flow harmonics", why="the base flow U(y, t) defines the "
                          "problem", fix="base_harmonics={'U': {1: U_p, -1: U_m}}", doc=_DOC)
    rows: list = []

    def keep_rows(ncc):
        """The plan, reduced to what harmonic_matrices reads, with the row labels of its group kept."""
        built = make_plan(ncc)

        def matrices(grp):
            gm = built.matrices(grp)
            rows[:] = gm.rows
            return gm
        return SimpleNamespace(matrices=matrices)
    M, L0, B, cols = harmonic_matrices(keep_rows, base, group=group, linearity_tol=linearity_tol)
    plan = make_plan({f: _zero_like(f) for f in base})
    from ..resolution import base_at_phases, base_state_probe
    probed = base_state_probe(plan, base_at_phases(base) if instants is None else instants)
    names = [c[0] for c in cols]
    var_names = list(dict.fromkeys(names))
    unknown = sorted(set(weights) - set(var_names))
    if unknown:
        raise OptionError(f"energy fields {unknown} are not unknowns of the problem",
                          fix="unknowns: " + ", ".join(var_names), doc=_DOC)
    massive = np.any(M != 0, axis=0)
    prog = [v for v in var_names
            if any(massive[j] for j, c in enumerate(cols) if c[0] == v and c[2] != "tau")]
    not_prog = sorted(set(weights) - set(prog))
    if not_prog:
        raise OptionError(f"energy fields {not_prog} have no time derivative",
                          why="the energy is a norm of the state, which is the set of unknowns "
                              "with dt()", fix="list velocity components (and other evolved "
                              "fields), never the pressure", doc=_DOC)
    state = np.array([j for j, c in enumerate(cols) if c[0] in prog and c[2] != "tau"], dtype=int)
    other = np.setdiff1d(np.arange(len(cols)), state)
    for m, Bm in B.items():
        if np.abs(Bm[:, other]).max(initial=0.0) > 0:
            bad = sorted({cols[j][0] for j in other if np.any(Bm[:, j] != 0)})
            raise OptionError(f"the base flow multiplies {bad} (harmonic m = {m})",
                              why="the propagator acts on the evolved state; pressure, taus and "
                                  "gauges at t0 are not part of it",
                              fix="write the base-flow terms on the evolved fields only", doc=_DOC)
        alg = ~np.any(M != 0, axis=1)
        if np.abs(Bm[alg]).max(initial=0.0) > 0:
            raise OptionError(f"the base flow enters an algebraic row (continuity or a boundary "
                              f"condition, harmonic m = {m})",
                              why="time-dependent constraints change the admissible set in time",
                              fix="put the base flow in the evolution equations only", doc=_DOC)
    taus = {t.name for t in plan.taus}
    allw = {v.name: weights.get(v.name, 0.0) for v in plan.variables if v.name not in taus}
    Wfull = InnerProduct(plan, allw).gram(group).toarray()
    W = Wfull[np.ix_(state, state)]
    notes = []
    zero_w = [v for v in prog if v not in weights]
    if zero_w:
        notes.append(f"Evolved fields outside the energy (weight 0): {', '.join(zero_w)}.")
    if steady:
        notes.append("Steady base: it is part of L0 (B = 0); optimal_gain uses the "
                     "propagator of M X' + L0 X = 0.")
    else:
        notes.append("Base-flow terms (every harmonic, m = 0 included) are explicit in the "
                     "propagator; L0 = L(U := 0) is implicit.")
    if probed:
        notes.append(probed[0].upper() + probed[1:] + ".")
    return PeriodicOperator(M, L0, B, list(cols), state, other, W, float(period), weights, label,
                            float(rank_tol), notes, _rows=rows, _probed=probed)


def _base_by_name(problem, base_harmonics: Mapping[Any, Mapping[int, Any]]) -> dict:
    """{Field: harmonics} from names (or fields) of the base-flow NCC of ``problem``."""
    free = {f.name: f for eq in problem.equations for side in (eq.lhs, eq.rhs)
            for f in side.free_fields()}
    out = {}
    for k, h in base_harmonics.items():
        nm = getattr(k, "name", k)
        if nm not in free:
            raise OptionError(f"base field {nm!r} is not used by the problem",
                              fix="known (NCC) fields of the problem: "
                                  + (", ".join(sorted(free)) or "none"), doc=_DOC)
        if not isinstance(h, Mapping) or not h:
            raise OptionError(f"base_harmonics[{nm!r}] = {h!r}",
                              why="each base field is given by its harmonics {m: U_m}",
                              fix=f"base_harmonics={{{nm!r}: {{1: U_p, -1: U_m}}}}", doc=_DOC)
        bad = [m for m in h if not (isinstance(m, (int, np.integer)) and not isinstance(m, bool))]
        if bad:
            raise OptionError(f"harmonic indices {bad} of {nm!r} are not integers", doc=_DOC)
        out[free[nm]] = {int(m): v for m, v in h.items()}
    return out


def periodic_operator(build: Callable[[Mapping[str, float]], Any],
                      base_harmonics: Mapping[Any, Mapping[int, Any]], kx: float, kz: float, *,
                      fields, period: float = 1.0, linearity_tol: float = 1e-12,
                      rank_tol: float = 1e-10, ncc_cutoff: float | None = None,
                      ncc_tail_tol: float = NCC_TAIL_TOL) -> PeriodicOperator:
    """:class:`PeriodicOperator` of ``build({"kx": kx, "kz": kz})``, a linear IR problem of one wave
    (IVP with dt(), or EVP in the convention (L + σM) x = 0), or a ``(problem, ncc)`` pair whose
    ``ncc`` holds the other (time-independent) coefficient data. ``base_harmonics`` maps each
    base-flow NCC field (name or Field) to its harmonics {m: U_m(y)} of e^{2πimt/period}.
    ``ncc_cutoff`` / ``ncc_tail_tol``: acceptance of the non-constant coefficients, as in
    ``discretize`` (an under-resolved one is refused)."""
    from ..discretize import discretize
    if not callable(build):
        raise OptionError("build must be a callable params -> problem",
                          fix='def build(p): ... uses p["kx"], p["kz"] ...; return problem', doc=_DOC)
    for nm, k in (("kx", kx), ("kz", kz)):
        if not (isinstance(k, (int, float)) and math.isfinite(k)):
            raise OptionError(f"{nm} = {k!r} is not a finite real wavenumber", doc=_DOC)
    out = build({"kx": float(kx), "kz": float(kz)})
    problem, static = (out if isinstance(out, tuple) else (out, {}))
    if not hasattr(problem, "equations"):
        raise OptionError(f"build returned {type(problem).__name__}, not an IR problem",
                          fix="return the IVP/EVP (or (problem, ncc))", doc=_DOC)
    base = _base_by_name(problem, base_harmonics)
    clash = sorted(f.name for f in static if f in base)
    if clash:
        raise OptionError(f"{clash} given both as static NCC data and as base-flow harmonics",
                          doc=_DOC)

    def make_plan(ncc):
        return discretize(problem, ncc={**static, **ncc}, ncc_cutoff=ncc_cutoff,
                          ncc_tail_tol=ncc_tail_tol)
    op = periodic_operator_from_plan(make_plan, base, fields=fields, period=period,
                                     label=f"{problem.name}, kx = {kx:g}, kz = {kz:g}",
                                     linearity_tol=linearity_tol, rank_tol=rank_tol)
    return op


# ---------------------------------------------------------------------------- optimal gain
@dataclass
class OptimalGain:
    """Optimal energy gain over [t0, t0 + T] and its structures (state coordinates)."""
    __repr__ = compact_repr   # one line, arrays by shape (as)

    G: float
    gains: np.ndarray            # σ_i² in decreasing order (the k largest kept)
    seed: np.ndarray             # optimal initial state (state coefficients, unit energy)
    response: np.ndarray         # its image at t0 + T
    t0: float
    T: float
    nsteps: int
    scheme: str
    backend: str
    operator: PeriodicOperator
    seconds: float
    # "exact" (steady base: propagator of the pencil, no time step to choose) or "time stepping"
    # (time-dependent base, or the declared fallback of a steady one)
    method: str = "time stepping"
    # time stepping: relative change of G from nsteps to 2 x nsteps (None: not measured)
    step_change: float | None = None
    # sentences of the method (steady propagator, fallback reason), restated by explain()
    accuracy: str = ""
    # steady base: measured relative difference of G between two propagators (step h and h/2) plus
    # FRAME_OFFSET_ROUNDING eps |w| T. An estimate, not a bound (explain()); above GAIN_STEP_TOL
    # warned; None when time-stepped
    rounding: float | None = None

    def field(self, name: str, which: str = "seed") -> np.ndarray:
        """Coefficients of one unknown in the seed (``which="seed"``) or the response."""
        x = self.seed if which == "seed" else self.response
        sel = [i for i, j in enumerate(self.operator.state_cols)
               if self.operator.cols[j][0] == name]
        if not sel:
            raise OptionError(f"{name!r} is not an evolved unknown",
                              fix="unknowns: " + ", ".join(self.operator.state_names), doc=_DOC)
        return x[sel]

    def explain(self) -> str:
        op = self.operator
        nxt = ", ".join(f"{g:.6g}" for g in self.gains[1:4])
        head = (f"Optimal energy gain G = {self.G:.10g} over t in [{self.t0:g}, "
                f"{self.t0 + self.T:g}] ")
        what = ("G = max E(t0 + T)/E(t0) over admissible initial states (largest squared "
                "singular value of the propagator in the energy norm). ")
        if self.method == "exact":
            return (head + f"({self.seconds:.1f} s); next gains {nxt}. " + what + self.accuracy
                    + "\n" + op.explain())
        if self.step_change is None:
            acc = "time-step error not measured"
        else:
            acc = (f"relative change of G from {self.nsteps} to {2 * self.nsteps} steps "
                   f"{self.step_change:.1e} (an estimate of the time-step error of G; above "
                   f"GAIN_STEP_TOL = {GAIN_STEP_TOL:g} it is warned)")
        return (head + f"({self.scheme}, {self.nsteps} steps, dt = T/steps = "
                f"{self.T / self.nsteps:.6g} exactly, backend {self.backend}, {self.seconds:.1f} s); "
                f"next gains {nxt}. " + what + f"Time-stepped propagator: {acc}. "
                + self.accuracy + "\n" + op.explain())


def check_gain_args(t0: Any, T: Any, steps: Any, backend: Any) -> None:
    """Times, step count and backend of an optimal gain, checked before the operator is built
    (review of the inputs audit: ``isinstance(T, (int, float))`` took ``T=True`` as
    a horizon of 1 and refused ``np.float32`` and ``Fraction`` times)."""
    from ..errors import check_real
    for nm, v in (("t0", t0), ("T", T)):
        if isinstance(v, (bool, np.bool_)):
            raise OptionError(f"{nm} = {v!r} is not a finite time", doc=_DOC)
        try:
            check_real(v, nm, "optimal_gain")
        except OptionError:
            raise OptionError(f"{nm} = {v!r} is not a finite time", doc=_DOC) from None
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise OptionError(f"steps = {steps!r}", why="dt = T / steps exactly: an integer >= 1",
                          fix="a whole number of time steps over the horizon, e.g. steps=400",
                          doc=_DOC)
    if not float(T) > 0:
        raise OptionError(f"T = {T!r}", why="the horizon must be > 0", doc=_DOC)
    if backend not in ("cpu", "cuda"):
        from ..timestep.integrator import backend_hint
        raise OptionError(f"backend = {backend!r}", fix="'cpu' or 'cuda'." + backend_hint(backend),
                          doc=_DOC)


@renames("conatus.growth.periodic:operator_gain")
def operator_gain(op: PeriodicOperator, t0: float, T: float, steps: int, scheme: str,
                  backend: str = "cpu", *, n_modes: int = 4) -> OptimalGain:
    """Optimal gain of a :class:`PeriodicOperator` (see :func:`optimal_gain`); ``n_modes``: the
    number of leading gains kept in ``.gains`` (``k=``: deprecated former name)."""
    check_gain_args(t0, T, steps, backend)
    t = time.perf_counter()
    from .propagator import _tableau
    try:
        _tableau(scheme)                   # the scheme is checked even when the base is steady
    except ValueError as e:
        raise OptionError(str(e), doc=_DOC) from None
    L = _steady_operator(op)
    fallback = ""
    if L is not None:
        # steady base: no time step. Time stepping put i k c dt of a frame offset c on the
        # imaginary axis of the implicit stages: Couette at c = 100 gave G 51 % low, Poiseuille
        # 1e-175 for 20.36, with no warning
        if not np.any(op.M[:, op.other_cols] != 0):
            return _steady_gain(op, L, float(t0), float(T), int(steps), scheme, backend, n_modes, t)
        fallback = ("Steady base: a non-state unknown has a time derivative, which the steady "
                    "propagator does not handle; the gain is time-stepped instead.")
    Z = op.admissible_basis()
    F = op.energy_factor()
    _check_energy(F @ Z)
    Phi = _stepped(op, t0, T, steps, scheme, backend)
    r: GainResult = gain(Phi, F, Z)
    seed = r.v_opt / np.linalg.norm(F @ r.v_opt)
    resp = Phi @ seed
    # gave G 11 % low and explain() only advised a convergence study): G again with 2 x steps
    G2 = gain(_stepped(op, t0, T, 2 * int(steps), scheme, backend), F, Z).G
    change = abs(G2 - r.G) / G2 if G2 > 0 else float("inf")
    if not change <= GAIN_STEP_TOL:                       # NaN warns too
        from ..errors import ResolutionWarning, _warn_user
        _warn_user(f"optimal gain: G = {r.G:.6g} changes by {change:.1e} (relative) from "
                   f"{steps} to {2 * int(steps)} steps of {scheme} (G = {G2:.6g}), above "
                   f"GAIN_STEP_TOL = {GAIN_STEP_TOL:g}: the time integration is not resolved; "
                   "raise steps until the change is small", ResolutionWarning)
    if op._base_change > 0:          # G ~ e^(2 s T): an error of the rate s is 2 T times larger on G
        rate = max(abs(np.log(r.G)) / (2 * float(T)) if r.G > 0 else 0.0, 2 * np.pi / op.period)
        size = max(float(change), 2 * float(T) * rate * BASE_CHANGE_FACTOR * op._base_change)
        fallback = (fallback + f" Estimated relative error of G: {size:.1e} (the harmonics of the base are known "
                               f"to {op._base_change:.1e}).").strip()
    return OptimalGain(r.G, (r.sigmas[:n_modes] ** 2), seed, resp, float(t0), float(T), int(steps),
                       scheme, backend, op, time.perf_counter() - t, "time stepping",
                       float(change), fallback)


def _check_energy(FZ: np.ndarray) -> None:
    """Refuse admissible states without energy (``FZ``: energy factor times the admissible basis)."""
    sv = np.linalg.svd(FZ, compute_uv=False)
    if sv.size == 0 or sv[-1] <= 1e-12 * sv[0]:
        raise OptionError("some admissible states carry no energy",
                          why="an evolved field is outside the energy (weight 0) and not "
                              "constrained by the others, so the gain is unbounded",
                          fix="give every evolved field a weight in fields=, or remove it from "
                              "the problem", doc=_DOC)


def _steady_operator(op: PeriodicOperator) -> np.ndarray | None:
    """L0 + B_0 when the base does not depend on t (no harmonic m != 0, or all of them exactly
    zero), else None. A steady base given as the harmonic m = 0 of the expert API is steady too."""
    if any(m != 0 and np.any(Bm != 0) for m, Bm in op.harmonics.items()):
        return None
    B0 = op.harmonics.get(0)
    return op.L0 if B0 is None else op.L0 + B0


def _stepped(op: PeriodicOperator, t0: float, T: float, steps: int, scheme: str,
             backend: str) -> np.ndarray:
    try:
        return propagator(op, float(t0), float(T), int(steps), scheme, backend)
    except ValueError as e:
        raise OptionError(str(e), doc=_DOC) from None


#: The divergence tau (see _free_divergence_tau) may feed back on the momentum equation at a rate of
#: at most this / T: its effect on the state over T is then below 1e-6 even in the last mode.
DIVERGENCE_TAU_RATE = 2.0 ** -20


def _free_divergence_tau(op: PeriodicOperator, L: np.ndarray, T: float) -> np.ndarray:
    """``L`` with the free coefficient of the divergence tau chosen from the equations.

    The native compiler adds the last velocity tau to the continuity equation, b div(u) + tau = 0
    in its last mode, with coefficient 1 whatever the factor b and the factor a of the momentum
    equation, a dt(u) + ... + tau = 0, where the same tau stands. Eliminating it leaves
    a dt(u) = b div(u) in the last mode: a feedback at the rate (b/a) N^2, which viscosity damps for
    b/a near 1 and which is a growing mode of the discrete problem for b/a >= 300 (G = 4e6 to 1e306
    for 6.79; Poiseuille, N 32 to 48). The coefficient belongs to the discretization, not to the
    problem; here it is set so that the rate is DIVERGENCE_TAU_RATE / T. The admissible states do not
    depend on it. ``L`` itself is returned when no coefficient changes (no divergence tau)."""
    if not op._free_tau or not op._rows:
        return L
    dyn = np.any(op.M != 0, axis=1)
    eq = np.array([r[0] for r in op._rows])
    given = L
    for name in dict.fromkeys(c[0] for c in op.cols if c[2] == "tau"):
        tau = np.array([j for j, c in enumerate(op.cols) if c[0] == name])
        rows = np.any(L[:, tau] != 0, axis=1)
        mom = rows & dyn
        for e in np.unique(eq[rows & ~dyn]) if np.any(mom) else ():
            con = (eq == e) & ~dyn
            if np.any(dyn[eq == e]):
                continue                        # a row of the momentum equation without mass
            size = np.abs(L[np.ix_(con, op.state_cols)]).max(initial=0.0) / np.abs(L[np.ix_(con, tau)]).max()
            back = np.abs(L[np.ix_(mom, tau)]).max() / np.abs(op.M[mom]).max()
            power = round(math.log2(size * back * T / DIVERGENCE_TAU_RATE)) if size > 0 else 0
            if power:
                L = L.copy() if L is given else L
                L[np.ix_(con, tau)] *= 2.0 ** power
    return L


def _scaled_steady(op: PeriodicOperator, L: np.ndarray, T: float
                   ) -> tuple[PeriodicOperator, np.ndarray]:
    """(operator in scaled equations and unknowns, column factors of the state).

    Powers of two. An unknown of the energy is measured by its own energy, so that a unit energy is
    of size 1 in each of them; one common factor for all of them, one per other unknown and one per
    equation are then fitted on |M| + T |L| (:func:`conatus.discretize.equation_scale.block_scale`).
    The ranks decided on the result depend neither on the factor an equation was multiplied by, nor
    on the unit of an unknown, nor on the unit of time. Without it a continuity equation times 1e-12
    was hidden behind its own O(1) tau, and its constraint on the states was lost. A factor per
    energy unknown is not fitted: a one-way coupling (a passive scalar forced by q v) fits any q
    exactly, the scalar was measured in units of q, and its energy was lost in rounding."""
    from ..discretize.equation_scale import block_scale, equation_of_rows, unknown_of_cols
    n = op.n
    labels = SimpleNamespace(rows=op._rows, cols=op.cols)
    var = unknown_of_cols(labels, n)
    de = np.ones(n)
    if var is not None:
        size = np.zeros(n)
        size[op.state_cols] = np.sqrt(np.abs(np.diag(op.W)))
        one = var.copy()
        for v in np.unique(var):
            top = float(size[var == v].max())
            if top > 0:
                de[var == v] = 2.0 ** -round(math.log2(top))
                one[var == v] = var.max() + 1
        var = one
    s = block_scale((np.abs(op.M) + T * np.abs(L)) * de, equation_of_rows(labels, n), var)
    dr, dc = (np.ones(n), de) if s is None else (s[0], s[1] * de)
    ds = dc[op.state_cols]
    sop = replace(op, M=dr[:, None] * op.M * dc, L0=dr[:, None] * L * dc, harmonics={},
                  W=ds[:, None] * op.W * ds, _Z=None, _rank="")
    return sop, ds


def _uncoupled_groups(op: PeriodicOperator, alg: np.ndarray) -> list[tuple[np.ndarray, ...]]:
    """Groups (state indices, algebraic rows, other columns) that neither an algebraic row nor the
    energy couples. The coefficients of one unknown stay together."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from ..discretize.equation_scale import unknown_of_cols
    ns, na, no = op.state_cols.size, alg.size, op.other_cols.size
    Cs, Co = op.L0[np.ix_(alg, op.state_cols)], op.L0[np.ix_(alg, op.other_cols)]
    var = unknown_of_cols(op, op.n)
    same = sp.csr_matrix((ns, ns))
    if var is not None:
        _, first, inv = np.unique(var[op.state_cols], return_index=True, return_inverse=True)
        same = sp.csr_matrix((np.ones(ns), (np.arange(ns), first[inv])), shape=(ns, ns))
    graph = sp.bmat([[sp.csr_matrix(op.W != 0).astype(float) + same, None, None],
                     [sp.csr_matrix((Cs != 0).astype(float)), sp.csr_matrix((na, na)),
                      sp.csr_matrix((Co != 0).astype(float))],
                     [None, None, sp.csr_matrix((no, no))]])
    lab = connected_components(graph, directed=False)[1]
    of, ofr, ofo = lab[:ns], lab[ns:ns + na], lab[ns + na:]
    first = dict.fromkeys(of.tolist())
    return [(np.nonzero(of == g)[0], alg[ofr == g], op.other_cols[ofo == g]) for g in first]


def _energy_basis(op: PeriodicOperator) -> tuple[np.ndarray, np.ndarray, str]:
    """(Zq, proj, text): the admissible states (columns of Zq, state coordinates) orthonormal in the
    energy, the energy-orthogonal projection on them, and the ranks for explain().

    Computed group by group (:func:`_uncoupled_groups`), so that unknowns joined by the evolution
    only have exact zeros between them: with dt(a) = 1e13 b, a rounding error of b in a column of a
    would otherwise come back multiplied by 1e13."""
    alg = np.nonzero(~np.any(op.M != 0, axis=1))[0]
    ns = op.state_cols.size
    cols, rows, texts = [], [], []
    for st, ar, oc in _uncoupled_groups(op, alg):
        jc = np.concatenate([op.state_cols[st], oc])
        sub = replace(op, M=np.zeros((ar.size, jc.size)), L0=op.L0[np.ix_(ar, jc)], cols=[op.cols[j] for j in jc],
                      _rows=[op._rows[i] for i in ar] if op._rows and len(op._rows) == op.n else None,
                      state_cols=np.arange(st.size), other_cols=np.arange(st.size, jc.size),
                      W=op.W[np.ix_(st, st)], _Z=None, _rank="")
        Z, F = np.asarray(sub.admissible_basis()), sub.energy_factor()
        texts.append(sub._rank)
        if Z.shape[1] == 0:
            continue
        FZ = F @ Z
        _check_energy(FZ)
        Q, R = np.linalg.qr(FZ)
        zq = np.zeros((ns, Z.shape[1]), dtype=complex)
        pr = np.zeros((Z.shape[1], ns), dtype=complex)
        zq[st] = np.linalg.solve(R.T, Z.T).T
        pr[:, st] = Q.conj().T @ F
        cols.append(zq)
        rows.append(pr)
    if not cols:
        raise OptionError("no admissible state", why="the algebraic equations (constraints and "
                          "boundary conditions) leave no evolved state free", doc=_DOC)
    Zq = np.hstack(cols)
    text = texts[0] if len(texts) == 1 else (
        f"admissible states: {Zq.shape[1]} of {ns} state coefficients, in {len(texts)} groups that no "
        "algebraic row couples: " + "; ".join(texts[:4]) + ("; ..." if len(texts) > 4 else ""))
    return Zq, np.vstack(rows), text


def _steady_pencil(op: PeriodicOperator, L: np.ndarray, T: float
                   ) -> tuple[PencilPropagator, np.ndarray, str, bool]:
    """(pencil in scaled variables, its basis of admissible states in the variables of ``op``, unit
    energy, text of the ranks, whether the coefficient of a divergence tau was changed)."""
    Lt = _free_divergence_tau(op, L, T)
    sop, ds = _scaled_steady(op, Lt, T)
    Zq, proj, text = _energy_basis(sop)
    return (PencilPropagator(sop.M, sop.L0, op.state_cols, op.other_cols, Zq, proj), ds[:, None] * Zq, text,
            Lt is not L)


def _steady_growth_rate(op: PeriodicOperator, T: float) -> float:
    """Growth rate (real part) of the leading mode of a steady operator, as the gain over T sees it."""
    L = _steady_operator(op)
    return _steady_pencil(op, op.L0 if L is None else L, T)[0].survey(T)[0].real


def _steady_gain(op: PeriodicOperator, L: np.ndarray, t0: float, T: float, steps: int,
                 scheme: str, backend: str, n_modes: int, t_start: float) -> OptimalGain:
    """Optimal gain about a steady base from the propagator of M X' + L X = 0.

    In energy-orthonormal coordinates q of the admissible states, G = sigma_1(e^{A T})^2 with
    e^{A T} = e^{s T} E from :mod:`conatus.growth.steady_propagator` (solves with the pencil, A
    never formed; s: growth rate of the leading mode and mid frequency). |e^{i Im(s) T}| = 1, so G
    does not see a frame offset."""
    from ..errors import CorrectnessWarning, EquationError, ResolutionError, _warn_user
    pencil, to_state, ranks, tau_set = _steady_pencil(op, L, T)
    # the same admissible states for explain() and every later use of the operator
    op._Z, op._rank = np.linalg.qr(to_state)[0], ranks
    eps = np.finfo(float).eps

    def offset_part(w):
        """Rounding of the operator entries of a frame offset, which no check on E can lower."""
        return FRAME_OFFSET_ROUNDING * eps * abs(w) * T
    try:
        s, rho = pencil.survey(T)
        off = offset_part(s.imag)
        if not off <= GAIN_STEP_TOL:
            raise ResolutionError(
                f"optimal gain about a steady base: the mean frequency w = {s.imag:.6g} of the modes "
                f"turns the phase by |w| T = {abs(s.imag) * T:.2g} (a frame offset c adds k c to w), "
                f"and the rounding of the operator entries of that size, FRAME_OFFSET_ROUNDING eps "
                f"|w| T = {off:.1e} of G, exceeds GAIN_STEP_TOL = {GAIN_STEP_TOL:g}",
                why="a uniform translation of the base (a frame offset) does not change G, but the "
                    "digits of the base are lost behind it",
                fix="remove the uniform translation from the base and the boundary values (G does "
                    "not depend on the frame)")
        r = steady_propagator(pencil, T, GAIN_STEP_TOL, s=s, rho=rho)
    except _SingularPencil as e:
        raise EquationError(f"optimal gain: the equations do not determine the evolution of the "
                            f"state ({e})",
                            why="every admissible state must have one time derivative",
                            fix="check that each evolved unknown has its equation and that no "
                                "equation is repeated or contradicts another") from e
    if not r.change <= NO_DIGIT:
        raise ResolutionError(
            f"optimal gain about a steady base: two computations of the propagator over T = {T:g} "
            f"(steps {2 * r.h:.3g} and {r.h:.3g}) differ by {r.change:.1e} (relative, on G): no digit "
            "of G is known",
            why="the propagator is too sensitive to rounding on this grid and over this horizon",
            fix="a shorter T, or a grid no finer than the gain needs")
    _U, sg, Vh = np.linalg.svd(r.E)
    # G = sigma_1^2 e^{2 Re(s) T}: refused when it leaves the floating-point range (never 0 or inf)
    log10G = (2 * math.log(sg[0]) + 2 * s.real * T) / math.log(10)
    if not np.log10(np.finfo(float).tiny) < log10G < np.log10(np.finfo(float).max):
        refusal = ResolutionError(f"optimal gain: G = 10^{log10G:.1f} over T = {T:g} is outside the "
                                  "floating-point range",
                                  fix="a shorter T; the leading growth rate of the energy is "
                                      f"{2 * s.real:.6g}")
        refusal.growth_rate = s.real             # read by Linearization.optimal_gain
        raise refusal
    amp = math.exp(s.real * T)
    gains = (sg[:n_modes] * amp) ** 2
    G = float(gains[0])
    rounding = r.change + off
    if not rounding <= GAIN_STEP_TOL:
        _warn_user(f"optimal gain about a steady base: G = {G:.6g} is known to about {rounding:.1e} "
                   f"(relative), above GAIN_STEP_TOL = {GAIN_STEP_TOL:g}: that is the difference "
                   "between two computations of the propagator (step h with coefficients changed in "
                   "their last digit, and step h/2), plus the rounding of a frame offset; a "
                   "measured difference, not a bound. A shorter T lowers it", CorrectnessWarning)
    v = Vh[0].conj()
    seed = to_state @ v
    resp = np.exp(1j * s.imag * T) * amp * (to_state @ (r.E @ v))
    acc = ("Steady base: G is the largest squared singular value of the propagator e^(A T) of the "
           f"linearized operator on its {pencil.k} admissible states, in energy coordinates. "
           f"steps = {steps} and scheme = {scheme} are not used for a steady base. A is not formed: "
           "e^(A h) is the [7/8] Pade approximant of the exponential, applied by solves with "
           f"M + b h L, then squared {r.m} times (h = {r.h:.4g}, T = 2^{r.m} h). The growth rate "
           f"{s.real:.6g} of the leading mode and the mean frequency w = {s.imag:.6g} (a frame "
           "offset c adds k c to w) are factored out; h is set by the modes that have not decayed "
           f"over T, whose distance to that shift is at most {r.rho:.3g}. "
           + ("" if not tau_set else "The coefficient of the divergence tau, free in the "
              "discretization, is set from the sizes of the equations, so that multiplying one of "
              "them by a number does not change G. ") + f"Measured: G changes by "
           f"{r.change:.1e} (relative) between that propagator and the one of step 2h computed "
           "from coefficients changed at random in their last digit. OptimalGain.rounding = that "
           f"change + FRAME_OFFSET_ROUNDING eps |w| T = {off:.1e} for the rounding of a frame "
           f"offset = {rounding:.1e}"
           + (f", above GAIN_STEP_TOL = {GAIN_STEP_TOL:g}: warned" if not rounding <= GAIN_STEP_TOL
              else "")
           + ". It is a measured difference, not a bound: the true error can be several times "
             "larger, and it says nothing about the resolution (compare two N).")
    return OptimalGain(G, gains, seed, resp, t0, T, steps, scheme, backend, op,
                       time.perf_counter() - t_start, "exact", None, acc, rounding)


@renames("conatus.growth.periodic:optimal_gain")
def optimal_gain(build: Callable[[Mapping[str, float]], Any],
                 base_harmonics: Mapping[Any, Mapping[int, Any]], kx: float, kz: float,
                 t0: float, T: float, steps: int, scheme: str, backend: str = "cpu", *,
                 fields, period: float = 1.0, rank_tol: float = 1e-10,
                 ncc_cutoff: float | None = None, ncc_tail_tol: float = NCC_TAIL_TOL) -> OptimalGain:
    """Optimal energy gain G(t0, T) of one wave (kx, kz) about a time-periodic base flow.

    ``build(params)`` returns the linear IR problem of the wave (``params["kx"]``,
    ``params["kz"]``): the base flow enters through NCC fields, on the left-hand side, linearly;
    ``base_harmonics`` maps each of them (by name) to {m: U_m(y)} with U = Σ_m U_m e^{2πimt/period}.
    ``fields``: the energy, e.g. ``("u", "v", "w")`` for E = ½∫|u|² dy (exact Gram matrix).
    ``scheme``: IMEX Runge–Kutta (RK111, RK222, RK443); dt = T / steps exactly. Every argument
    that changes the number is explicit; ``explain()`` restates them with the admissible-set
    rank decision.
    """
    op = periodic_operator(build, base_harmonics, kx, kz, fields=fields, period=period,
                           rank_tol=rank_tol, ncc_cutoff=ncc_cutoff, ncc_tail_tol=ncc_tail_tol)
    return operator_gain(op, t0, T, steps, scheme, backend)


# ---------------------------------------------------------------------------- Floquet
@dataclass
class FloquetExponents:
    """Floquet exponents μ (solutions ∝ e^{μt}, Im μ folded into (-ω/2, ω/2], ω = 2π/P), sorted by
    decreasing real part, with their relative residuals."""
    __repr__ = compact_repr   # one line, arrays by shape (as)

    mu: np.ndarray
    residuals: np.ndarray
    method: str
    period: float
    details: dict
    # Hill truncation of each returned exponent: relative
    # weight of the outermost harmonics of its eigenvector (None: monodromy), and the warning
    # sentence when the leading one exceeds conatus.tolerances.HILL_TAIL_TOL ("" otherwise)
    harmonic_tails: np.ndarray | None = None
    truncation_note: str = ""

    @property
    def multipliers(self) -> np.ndarray:
        return np.exp(self.mu * self.period)

    @property
    def leading(self) -> complex:
        """mu[0], the largest real part returned. Hill: the leading exponent when the dense check
        ran (``details['exponents returned']`` says so), otherwise only the largest of the
        exponents nearest the targets."""
        return complex(self.mu[0])

    def explain(self) -> str:
        top = ", ".join(f"{m.real:+.10f}{m.imag:+.10f}i (res {r:.1e})"
                        for m, r in zip(self.mu[:4], self.residuals[:4], strict=True))
        d = "; ".join(f"{k} = {v}" for k, v in self.details.items())
        out = (f"Floquet exponents ({self.method}), solutions proportional to e^(mu t), period "
               f"{self.period:g}, Im mu folded into (-pi/P, pi/P]: {top}. {d}")
        if self.harmonic_tails is not None and self.harmonic_tails.size:
            from ..tolerances import HILL_TAIL_TOL
            out += ("\n  harmonic tail (weight of the outermost harmonics) of each exponent above: "
                    + ", ".join(f"{t:.1e}" for t in self.harmonic_tails[:4])
                    + f" (truncated in Nh above HILL_TAIL_TOL = {HILL_TAIL_TOL:g})")
        if self.truncation_note:
            out += "\n  WARNING: " + self.truncation_note
        return out


#: Hill matrices with at most this many rows (K (2 Nh + 1) x state size) are also solved densely
#: by operator_floquet(method='hill') to find exponents larger than those near the targets (H3,
#). 1500 rows: a few seconds of QZ on one core.
HILL_DENSE_CHECK_MAX = 1500


def _fold(mu: np.ndarray, period: float) -> np.ndarray:
    w = 2 * np.pi / period
    im = np.mod(mu.imag + w / 2, w) - w / 2
    # the interval is (-w/2, w/2]: an exponent on its lower end (to the rounding of the mod)
    # moves by one period, keeping its offset (earlier versions: np.isclose's default
    # rtol = 1e-5 replaced every Im mu within 1e-5 w/2 of -w/2 by w/2 exactly)
    im = np.where(np.abs(im + w / 2) <= FOLD_ROUNDING * w, im + w, im)
    return mu.real + 1j * im


def _hill_balance(op: PeriodicOperator) -> tuple[np.ndarray, np.ndarray, int]:
    """Two-sided balancing of the Hill pencil: scales r (equations) and c (unknowns), powers of 2.

    The truncated Hill pencil of (diag(r) M diag(c), diag(r) L0 diag(c), diag(r) B_m diag(c)),
    the same scales on every harmonic, has exactly the exponents of the original one (det is
    multiplied by a constant) and eigenvectors x_n = diag(c) y_n. The scales minimise
    sum over nonzero entries of (log2|a_ij| + log2 r_i + log2 c_j)^2 of
    |L0| + sum_m |B_m| + omega |M| (Ward's balancing of a pencil, by alternating least squares),
    so they do not depend on the order of the variables or of the equations. Without it, a
    nonnormal coupling (x' = (diag(d) + K N) x, K = 1e4: eigenvector entries spanning K^3)
    gave shift-invert eigenvalues 1e-3 .. 4e-2 away from every exponent with residuals 1e-10,
    and the reported leading exponent depended on the variable order (09/12/2026).
    Returns (r, c, sweeps)."""
    n = op.M.shape[0]
    S = np.abs(op.L0) + abs(2 * math.pi / op.period) * np.abs(op.M)
    for Bm in op.harmonics.values():
        S = S + np.abs(Bm)
    i, j = np.nonzero(S)
    if i.size == 0:
        return np.ones(n), np.ones(n), 0
    v = np.log2(S[i, j])
    nr = np.bincount(i, minlength=n)
    nc = np.bincount(j, minlength=n)
    rho, gam = np.zeros(n), np.zeros(n)
    sweeps = 0
    while sweeps < HILL_BALANCE_SWEEPS:
        sweeps += 1
        rho_new = -np.bincount(i, v + gam[j], minlength=n) / np.maximum(nr, 1)
        gam_new = -np.bincount(j, v + rho_new[i], minlength=n) / np.maximum(nc, 1)
        change = max(np.abs(rho_new - rho).max(), np.abs(gam_new - gam).max())
        rho, gam = rho_new, gam_new
        if change < 1e-3:
            break
    shift = 0.5 * (rho.mean() - gam.mean())          # gauge: the same mean on both sides
    rho, gam = rho - shift, gam + shift
    lim = HILL_BALANCE_MAX_EXP
    r = np.exp2(np.clip(np.round(rho), -lim, lim))
    c = np.exp2(np.clip(np.round(gam), -lim, lim))
    return r, c, sweeps


def _hill_residual(H, mu: complex, x: np.ndarray) -> float:
    """Relative residual of a Hill eigenpair of the mu-linear pencil M(mu) = M(0) + mu B (B = the
    mass block on every harmonic): ||M(mu) x|| / (||M(0) x|| + omega ||B x||).

    The former denominator ||M(0) x|| vanishes with mu, since
    M(0) x = -mu B x for an eigenpair, so the ratio grew like 1/|mu| near a neutral point
    and the leading exponent was dropped
    by residual_max = 1e-8 exactly where the neutral curve is decided. The frequency omega of the
    harmonics (the scale of the exponents: the diagonal blocks carry (mu + i n omega) B) keeps the
    denominator away from 0; for |mu| >~ omega it is the former ratio within a factor 2."""
    num = np.linalg.norm(H.matvec(mu, x))
    den = np.linalg.norm(H.matvec(0.0, x)) + abs(H.omega) * np.linalg.norm(x @ H.mass.T)
    return float(num / (den + 1e-300))


def _hill_align(x: np.ndarray, d: int) -> np.ndarray:
    """Eigenvector x of a truncated Hill matrix moved by d harmonics (x_n -> x_{n+d}), cut to the
    window: the eigenvector of the copy mu - i d omega of the same exponent."""
    y = np.zeros_like(x)
    K = x.shape[0]
    if d >= 0:
        y[:K - d] = x[d:]
    else:
        y[-d:] = x[:K + d]
    return y


def _hill_modes(pairs: list, period: float, K: int) -> list[tuple[list[int], list[int]]]:
    """Distinct Floquet modes among Hill eigenpairs ``(mu, res, edge, target, x, centre)``.

    Returns ``(kept, merged)`` index lists per group of folded exponents within 1e-3 of each
    other. In a group, an eigenpair is kept when its eigenvector, moved to the harmonic centre
    of the group's first member, is independent of the vectors already kept (its component
    onto their span is below 0.99, OVERLAP); otherwise it is a copy (the same
    exponent from another target, or mu + i n omega) and is merged.

    G1: groups used to be formed by exponent proximity alone (1e-8 relative), and their
    multiplicity counted from one target, so two independent modes at -1e-9 and +1e-9 were
    returned as one, the unstable one absent in 7 calls of 12 (ARPACK's random start chose
    which). Independent eigendirections are now kept whatever their distance, and the order
    (most centred, then the value) does not depend on the start vector.
    """
    mus = _fold(np.array([p[0] for p in pairs], dtype=complex), period) if pairs else np.array([])
    order = sorted(range(len(pairs)), key=lambda j: (abs(pairs[j][5]), -mus[j].real, mus[j].imag))
    clusters: list[list[int]] = []
    for i in order:
        for cl in clusters:
            if abs(mus[i] - mus[cl[0]]) <= 1e-3 * max(1.0, abs(mus[cl[0]])):
                cl.append(i)
                break
        else:
            clusters.append([i])
    out = []
    for cl in clusters:
        ref = pairs[cl[0]][5]
        kept, merged, vecs = [], [], []
        for j in cl:
            d = pairs[j][5] - ref
            y = _hill_align(pairs[j][4], d)
            # compared on the harmonics both windows hold: a copy found near the edge of the
            # window lost part of its vector to the truncation, not its direction
            rows = np.arange(K)
            rows = rows[(rows + d >= 0) & (rows + d < K)]
            yr = y[rows].ravel()
            ny = np.linalg.norm(yr)
            if ny == 0:
                merged.append(j)
                continue
            if vecs:
                Q = np.linalg.qr(np.column_stack([v[rows].ravel() for v in vecs]))[0]
                ov = float(np.linalg.norm(Q.conj().T @ yr)) / ny
            else:
                ov = 0.0
            if ov < 0.99:                                     # OVERLAP: independent
                kept.append(j)
                vecs.append(y)
            else:
                merged.append(j)
        out.append((kept, merged))
    return out


def _hill_dense_above(H, top: float, residual_max: float, period: float,
                      K: int, col_scale: np.ndarray | None = None) -> tuple[list, int]:
    """Exponents of the assembled Hill pencil with a real part above ``top``, resolved in Nh.

    Generalized eigenproblem of M(0) x = -mu (I (x) M) x. Kept: finite eigenvalues whose
    eigenvector has a mass component (||B x|| > 1e-8 ||B|| ||x||: the tau and boundary rows give
    infinite eigenvalues, computed as huge finite numbers of either sign), a Hill residual
    below ``residual_max`` and a harmonic tail at most HILL_TAIL_TOL (truncation edges give
    spurious eigenpairs concentrated in the outermost harmonics), one per distinct mode
    (:func:`_hill_modes`). Returns those above ``top`` + 1e-8 max(1, |top|) (CHECK_8) and the
    number of eigenpairs above ``top`` refused for their tail only. ``H`` may be the balanced
    pencil (:func:`_hill_balance`): the residual is taken there, the tail and the mode
    comparison on the original unknowns x = diag(col_scale) y.
    """
    import scipy.linalg as sla

    from ..tolerances import HILL_TAIL_TOL
    m = H.size
    A = H.dense(0.0)
    B = np.kron(np.eye(K), H.mass)
    w, V = sla.eig(A, -B)
    nB = max(float(np.linalg.norm(H.mass, 2)), 1e-300)
    harm = np.asarray(H.harmonics, dtype=int)
    cand, n_unres = [], 0
    lim = top + 1e-8 * max(1.0, abs(top)) if np.isfinite(top) else -np.inf
    for j in np.flatnonzero(np.isfinite(w) & (w.real > lim)):
        x = V[:, j].reshape(K, m)
        if np.linalg.norm(x @ H.mass.T) <= 1e-8 * nB * np.linalg.norm(x):
            continue
        res = _hill_residual(H, complex(w[j]), x)
        if not res < residual_max:
            continue
        if col_scale is not None:
            x = x * col_scale[None, :]
        wts = np.linalg.norm(x, axis=1)
        edge = float((wts[:2].sum() + wts[-2:].sum()) / max(wts.sum(), 1e-300))
        if edge > HILL_TAIL_TOL:
            n_unres += 1
            continue
        cand.append((complex(w[j]), res, edge, -1, x, int(harm[int(np.argmax(wts))])))
    groups = _hill_modes(cand, period, K)
    return [cand[j] for g in groups for j in g[0]], n_unres


@renames("conatus.growth.periodic:operator_floquet")
def operator_floquet(op: PeriodicOperator, *, method: str, Nh: int | None = None,
               targets: tuple | list | None = None, n_modes: int = 6, tol: float = REQUIRED,
               steps: int | None = None, scheme: str | None = None, t0: float = 0.0,
               backend: str = "cpu", residual_max: float = 1e-8,
               leak_max: float = LEAK_MAX,
               dense_check: int | None = HILL_DENSE_CHECK_MAX) -> FloquetExponents:
    """Floquet exponents of a :class:`PeriodicOperator` (see :func:`floquet`).

    ``method='hill'``: shift-invert Arnoldi returns the ``n_modes`` distinct modes nearest each
    target (copies mu + i n omega and the same mode from two targets count once; the Arnoldi
    count is doubled until they are found, up to 16 ``n_modes``; fewer are returned when the
    eigenpairs fail ``residual_max``, counted in ``details``). Exponents far from every target are not found by
    shift-invert: when the Hill matrix has at most ``dense_check`` rows (None: always) it is also
    solved densely, every resolved exponent with a larger real part than those found is added
    with a CorrectnessWarning, and ``fl.leading`` is the leading exponent; above that size
    ``details['exponents returned']`` and ``explain()`` state that larger exponents are not
    excluded. ``leak_max``
    (monodromy): largest accepted ||Phi Z - Z (Z* Phi Z)|| / ||Phi Z||, the part of the monodromy
    that leaves the admissible states (refused above, :data:`LEAK_MAX`). ``tol`` (hill): the
    Arnoldi stopping tolerance, no default."""
    if method == "hill":
        if Nh is None or targets is None:
            raise OptionError("method='hill' needs Nh (harmonics -Nh..Nh) and targets (shifts)",
                              fix="floquet_exponents(..., method='hill', Nh=200, targets=[0.0, 2.2j], tol=1e-12)",
                              doc=_DOC)
        require(tol, "tol", where="floquet(method='hill')", suggest="tol=1e-12",
                why="tol is the Arnoldi (ARPACK) stopping tolerance of the shift-invert Hill "
                    "eigenproblem: it sets the accuracy of the returned exponents (each one is "
                    f"then checked against residual_max = {residual_max:g}); 1e-12 converges "
                    "them to near machine precision, 1e-8 is a faster survey")
        from scipy.sparse.linalg import LinearOperator, eigs

        from ..timestep.integrator import check_steps
        # an integer, never truncated (Nh=200.7 ran with 200)
        Nh = check_steps(Nh, "floquet(method='hill')", "Nh")
        # the pencil is balanced (two-sided, per equation and unknown, powers of 2);
        # residuals are those of the balanced pencil, tails and modes use the original unknowns
        r_bal, c_bal, n_sweeps = _hill_balance(op)
        r_scales, c_scales = r_bal, c_bal                # for details
        # r051f2 (17/12/2026): the balancing is used only when the mass block M has full rank
        # (an ODE system's case). With algebraic rows (pressure, taus, boundary rows:
        # 2^30) returned mu = 0.3339 + 0.0589i for -0.09347, balanced residual 4e-13, residual
        # of the user's pencil 0.63 (N = 96, Nh = 20), and every pair 5e-7 off at Nh = 40 (user
        # residual 2e-5); unbalanced, the residuals are 1e-15 and mu = -0.09346962 (0.5.0). Such
        # a pencil is solved and judged on the user's blocks (scales 1: the 0.5.0 computation).
        # The rank test is invariant under row and column scaling and the time unit.
        sv = np.linalg.svd(op.M, compute_uv=False) if op.M.size else np.zeros(0)
        m_full = bool(sv.size) and sv[-1] > op.M.shape[0] * np.finfo(float).eps * sv[0]
        if m_full:
            balancing_used = "yes (mass block of full rank)"
        else:
            r_bal, c_bal = np.ones_like(r_bal), np.ones_like(c_bal)
            balancing_used = ("no: the mass block is singular (algebraic rows); the pencil is "
                              "solved and its residuals measured on the user's blocks")

        def balanced_hill(nh: int):
            return hill_from_blocks(r_bal[:, None] * op.M * c_bal[None, :],
                                    r_bal[:, None] * op.L0 * c_bal[None, :],
                                    {mm: r_bal[:, None] * Bm * c_bal[None, :]
                                     for mm, Bm in op.harmonics.items()},
                                    Nh=nh, omega=2 * math.pi / op.period, label=op.label,
                                    note="Blocks of the periodic operator (growth.periodic): the "
                                         "same M, L0 and base-flow harmonics B_m as the optimal "
                                         "gain, balanced (two-sided diagonal scaling by powers "
                                         "of 2, the same on every harmonic).")
        H = balanced_hill(Nh)
        K, m = len(H.harmonics), H.size
        harm = np.asarray(H.harmonics, dtype=int)
        N = K * m
        # H3/G1: a fixed Arnoldi start vector (the result no longer varies between calls)
        v0 = np.random.default_rng(0).standard_normal(N) + 0j

        def pair(mu: complex, x: np.ndarray, ti: int, H=H, harm=harm) -> tuple:
            y = x.reshape(len(harm), m)
            res = _hill_residual(H, mu, y)
            x = y * c_bal[None, :]                       # the original unknowns
            wts = np.linalg.norm(x, axis=1)
            edge = float((wts[:2].sum() + wts[-2:].sum()) / max(wts.sum(), 1e-300))
            return (mu, res, edge, ti, x, int(harm[int(np.argmax(wts))]))

        from scipy.sparse.linalg import ArpackError, ArpackNoConvergence

        from ..errors import NumericalError
        w_om = abs(2 * math.pi / op.period)
        shifts_moved: list[str] = []

        def shift_invert(Hx, s0: complex, k: int, v: np.ndarray):
            """eigs of (Hx(s) )^-1 B at s = s0, or at s0 moved by 1e-7, 1e-6, 1e-5 x max(1,
            |s0|, omega) when s0 is (to working precision) an exponent: the shifted matrix is
            singular and ARPACK stopped with a raw ArpackError -9999. Returns
            (shift used, eigenvalues of the inverse, vectors)."""
            nh = len(Hx.harmonics)
            last: Exception | None = None
            for a in range(4):
                sh = s0 if a == 0 else s0 + 10.0 ** (a - 8) * max(1.0, abs(s0), w_om) * (1 + 0.5j)
                try:
                    F = Hx.factor(sh)
                    # a singular factor gives Inf/NaN: found here, before ARPACK hands NaN to
                    # LAPACK (OpenBLAS then prints "On entry to ZLASCL ... illegal value" on
                    # stdout; 0.5.1 wheel acceptance, F835)
                    if not np.all(np.isfinite(F.solve(v.reshape(nh, m) @ Hx.mass.T))):
                        raise NumericalError(f"the shifted Hill matrix is singular at {sh:.6g}")
                    A = LinearOperator((nh * m, nh * m), dtype=complex,
                                       matvec=lambda x, F=F: F.solve(x.reshape(nh, m) @ Hx.mass.T).ravel())
                    th, V = eigs(A, k=k, which="LM", tol=tol, v0=v)
                except ArpackNoConvergence:
                    raise
                except (ArpackError, NumericalError, np.linalg.LinAlgError, ValueError) as e:
                    last = e
                    continue
                if np.all(np.isfinite(th)) and np.all(th != 0):
                    if a:
                        shifts_moved.append(f"{s0:.6g} -> {sh:.6g}")
                    return sh, th, V
            raise NumericalError(
                f"Floquet (hill): shift-invert at the target {s0:.6g} failed, also with the shift "
                f"moved by up to 1e-5 x max(1, |target|, omega) ({type(last).__name__}: "
                f"{str(last)[:160]})",
                fix="move the target off the exponent (e.g. 0.01 instead of 0.0), or check the "
                    "blocks for NaN/Inf")

        found: list[tuple] = []
        n_dropped, k_used = 0, []
        # Arnoldi count: doubled at most four times (16 n_modes), never above N - 2
        cap = min(N - 2, 16 * int(n_modes))
        for ti, tgt in enumerate(targets):
            # H3: n_modes counts distinct modes (copies mu + i n omega of one exponent
            # count once): the Arnoldi count is doubled until n_modes distinct modes are found
            k = min(int(n_modes), cap)
            while True:
                sh, th, vecs = shift_invert(H, complex(tgt), k, v0)
                here = [pair(sh - 1 / tj, vecs[:, j], ti) for j, tj in enumerate(th)]
                ok = [p for p in here if p[1] < residual_max]
                groups = _hill_modes(ok, op.period, K)
                if sum(len(g[0]) for g in groups) >= n_modes or k >= cap:
                    break
                k = min(2 * k, cap)
            k_used.append(k)
            n_dropped += len(here) - len(ok)
            # the n_modes modes nearest this target (distance of the nearest copy)
            groups.sort(key=lambda g: min(abs(ok[j][0] - complex(tgt)) for j in g[0] + g[1]))
            n_sel = 0
            for g in groups:
                if n_sel >= n_modes:
                    break
                found += [ok[j] for j in g[0] + g[1]]
                n_sel += len(g[0])
        if not found:
            raise OptionError(f"no Floquet exponent with a residual below {residual_max:g}",
                              why="the eigenpairs near the targets are not converged",
                              fix="raise n_modes or tol, change the targets, or check Nh", doc=_DOC)
        groups = _hill_modes(found, op.period, K)
        mus_all = _fold(np.array([f[0] for f in found]), op.period)
        picked = [j for g in groups for j in g[0]]
        # gap to the copies one harmonic away from the kept mode (all copies if none is): a
        # truncation measure that does not grow with the number of copies Arnoldi happened to hold
        spread, gap_of = 0.0, {}
        for g in groups:
            c0 = found[g[0][0]][5]
            near = [j for j in g[1] if abs(found[j][5] - c0) == 1] or g[1]
            gaps = [float(abs(mus_all[j] - mus_all[g[0][0]])) for j in near]
            spread = max([spread] + gaps)
            for j in g[0]:
                gap_of[id(found[j])] = max(gaps) if gaps else float("nan")
        merged = len(found) - len(picked)
        sel = [found[j] for j in picked]
        # H3: shift-invert finds the exponents nearest the targets only; an exponent
        # with a larger real part far from every target was missed and fl.leading was not the
        # leading exponent (a = 20, targets [0]: 4 for 19). Small Hill matrices are solved
        # densely and every resolved exponent above the largest one found is added.
        # the comparison uses the exponents resolved in Nh: an exponent found only as a copy near
        # the edge of the window (tail above HILL_TAIL_TOL) is replaced by its centred copy
        from ..tolerances import HILL_TAIL_TOL
        res_top = [complex(_fold(np.array([p[0]]), op.period)[0]).real for p in sel
                   if p[2] <= HILL_TAIL_TOL]
        top = max(res_top) if res_top else -np.inf
        if dense_check is None or N <= int(dense_check):
            extra, n_unres = _hill_dense_above(H, top, residual_max, op.period, K, c_bal)
            if extra:
                # centred dense pairs first: an edge copy found by Arnoldi is merged into them
                pool = extra + sel
                sel = [pool[j] for g in _hill_modes(pool, op.period, K) for j in g[0]]
                extra = [p for p in extra if any(p is q for q in sel)]
                from ..errors import CorrectnessWarning, _warn_user
                _warn_user(f"Floquet (hill): {len(extra)} exponent(s) with a larger real part than "
                           f"every exponent near the targets {list(targets)} found by the dense "
                           f"check and added (largest Re mu = "
                           f"{max(complex(p[0]).real for p in extra):.6g}); shift-invert returns "
                           "the exponents nearest the targets only", CorrectnessWarning)
            scope = (f"all exponents: dense check of the size-{N} Hill matrix added {len(extra)} "
                     f"exponent(s) above the targets' largest ({n_unres} truncated in Nh above "
                     "it not counted)")
        else:
            scope = (f"nearest the targets only: Hill size {N} > dense_check = {dense_check}, "
                     "exponents with a larger real part far from every target are not excluded "
                     "(add a target to the right, or use method='monodromy')")
        mus = _fold(np.array([p[0] for p in sel]), op.period)
        res = np.array([p[1] for p in sel])
        edge = np.array([p[2] for p in sel])
        order = np.lexsort((mus.imag, -mus.real))
        # Y10: the harmonic tail of the returned modes is judged, not only
        # reported: at Nh = 2 30 % of the leading mode sat in the outer
        # harmonics and its exponent was right to 6e-6 by luck (Nh = 20: 3e-5; the error is not
        # monotone in Nh until the tail is small)
        from ..tolerances import HILL_TAIL_TOL
        tails = edge[order]
        note = ""
        if tails.size and tails[0] > HILL_TAIL_TOL:
            note = (f"leading exponent mu = {complex(mus[order][0]):.10g} truncated in Nh: "
                    f"{100 * tails[0]:.2g} % of its eigenvector is in the outermost harmonics "
                    f"(Nh = {Nh}; above HILL_TAIL_TOL = {HILL_TAIL_TOL:g}), so its digits are not "
                    "converged; raise Nh until this weight falls below the tolerance (doubling Nh "
                    "and comparing is not enough at small Nh)")
            from ..errors import ResolutionWarning, _warn_user
            _warn_user(note, ResolutionWarning)
        # the leading exponent is computed again in a wider window (Nh2 harmonics,
        # shift-invert at it); a resolved exponent does not move, a spurious eigenvalue of an
        # ill-conditioned pencil does (its residual alone did not show it)
        lead = sel[order[0]]
        Nh2 = Nh + max(2, Nh // 4)
        H2 = balanced_hill(Nh2)
        N2 = len(H2.harmonics) * m
        t2 = complex(lead[0]) + 1e-6 * max(abs(complex(lead[0])), w_om) * (1 + 1j)
        t2, th2, _ = shift_invert(H2, t2, min(4, N2 - 2),
                                  np.random.default_rng(0).standard_normal(N2) + 0j)
        mu2 = _fold(t2 - 1 / th2, op.period)
        mu1 = complex(mus[order][0])
        d2 = np.abs(_fold(mu2 - mu1, op.period))          # copies i n omega apart are one exponent
        drift = float(d2.min()) if d2.size else float("inf")
        drift_rel = drift / max(abs(mu1), w_om)
        if not drift_rel <= HILL_NH_DRIFT_TOL:
            dn = (f"leading exponent mu = {mu1:.10g} moved by {drift:.2e} ({drift_rel:.1e} relative "
                  f"to max(|mu|, omega)) when the window went from Nh = {Nh} to {Nh2} (above "
                  f"HILL_NH_DRIFT_TOL = {HILL_NH_DRIFT_TOL:g}): it is not converged in Nh, or it "
                  "is a spurious eigenvalue of an ill-conditioned (nonnormal) Hill pencil whose "
                  "residual is small; check it with method='monodromy' or a larger Nh")
            note = (note + " " + dn).strip()
            from ..errors import ResolutionWarning, _warn_user
            _warn_user(dn, ResolutionWarning)
        return FloquetExponents(mus[order], res[order], "hill", op.period,
                                {"Nh": Nh, "targets": list(targets),
                                 "n_modes (distinct modes per target)": n_modes,
                                 "Arnoldi count per target": k_used,
                                 "exponents returned": scope,
                                 f"dropped (residual >= {residual_max:.0e})": n_dropped,
                                 "copies merged (same exponent from several targets or harmonic shifts)": merged,
                                 "largest gap between merged copies (truncation in Nh)": spread,
                                 "copy gap of each returned exponent (nan: no copy found)":
                                     [gap_of.get(id(sel[i]), float("nan")) for i in order],
                                 "max weight of the 4 outer harmonics": float(edge.max()),
                                 f"leading exponent change from Nh = {Nh} to {Nh2}": drift,
                                 "shifts moved off an exponent": shifts_moved,
                                 "balancing (powers of 2 per equation and unknown)":
                                     f"{int(np.log2(r_scales).min())}..{int(np.log2(r_scales).max())} "
                                     f"(equations), {int(np.log2(c_scales).min())}.."
                                     f"{int(np.log2(c_scales).max())} (unknowns), {n_sweeps} sweeps",
                                 "balancing used for the eigensolves": balancing_used,
                                 **({"base flow": op._probed} if op._probed else {}),
                                 **op._exponent_accuracy(max(HILL_NH_DRIFT_TOL, drift_rel), mu1),
                                 "Hill": H.explain()}, tails, note)
    if method == "monodromy":
        if steps is None or scheme is None:
            raise OptionError("method='monodromy' needs steps (time steps per period) and scheme "
                              "(the time stepper of the monodromy matrix Phi(t0, P))",
                              fix="operator_floquet(op, method='monodromy', steps=400, "
                                  "scheme='RK443')", doc=_DOC)
        from ..timestep.integrator import check_steps
        steps = check_steps(steps, "floquet(method='monodromy')", "steps")   # never truncated
        Phi = propagator(op, float(t0), op.period, steps, scheme, backend)
        Z = op.admissible_basis()
        PZ = Phi @ Z
        A = Z.conj().T @ PZ
        leak = float(np.linalg.norm(PZ - Z @ A) / max(np.linalg.norm(PZ), 1e-300))
        if not (leak <= leak_max):           # NaN refused too
            raise OptionError(
                f"the monodromy matrix leaves the admissible states: leak {leak:.1e} > "
                f"leak_max = {leak_max:g}",
                why="every step imposes the algebraic rows (continuity, boundary conditions), so "
                    "Phi(t0, P) maps admissible states onto admissible states up to rounding "
                    "(measured ~1e-15); a larger leak means the eigenvalues of Z* Phi Z are not "
                    "those of the propagator (admissible basis wrong for this operator, e.g. "
                    "rank_tol, or constraints that change in time)",
                fix="check op.admissible_basis() (op.explain() gives the constraint rank and the "
                    "smallest kept singular value; adjust rank_tol), or use method='hill'; pass "
                    "leak_max explicitly only after that check", doc=_DOC)
        lam, V = np.linalg.eig(A)
        res = np.linalg.norm(A @ V - V * lam, axis=0) / max(np.linalg.norm(A, 2), 1e-300)
        # the eigen-residual of the computed Phi says nothing about its time integration (hunt
        # 6K SW5): integrate again with twice the steps and measure each multiplier's change
        Phi2 = propagator(op, float(t0), op.period, 2 * steps, scheme, backend)
        lam2 = np.linalg.eigvals(Z.conj().T @ (Phi2 @ Z))
        big = float(np.abs(lam).max()) if lam.size else 0.0
        change = np.array([float(np.min(np.abs(lam2 - v))) / abs(v) if abs(v) > 0 else np.inf
                           for v in lam])
        nz = np.abs(lam) > 0
        mus = _fold(np.log(lam[nz].astype(complex)) / op.period, op.period)
        order = np.argsort(-mus.real)[:n_modes]
        lam_r, change_r = lam[nz][order], change[nz][order]
        judged = np.abs(lam_r) >= MONODROMY_NEGLIGIBLE * big
        worst = float(change_r[judged].max()) if judged.any() else 0.0
        # the other direction: a multiplier that 2 x steps puts among the returned ones and that
        # the run with steps misses (at 32 steps: e^0.5 was not returned at all)
        nz2 = np.abs(lam2) > 0
        mus2 = _fold(np.log(lam2[nz2].astype(complex)) / op.period, op.period)
        for v in lam2[nz2][np.argsort(-mus2.real)[:n_modes]]:
            if abs(v) >= MONODROMY_NEGLIGIBLE * big:
                worst = max(worst, float(np.min(np.abs(lam_r - v))) / abs(v))
        note = ""
        if not worst <= MONODROMY_STEP_TOL:
            note = (f"monodromy multipliers change by up to {worst:.1e} (relative) from {steps} to "
                    f"{2 * steps} steps of {scheme}, above MONODROMY_STEP_TOL = "
                    f"{MONODROMY_STEP_TOL:g}: the time integration of Phi is not resolved; "
                    "raise steps until the change is small")
            from ..errors import ResolutionWarning, _warn_user
            _warn_user(note, ResolutionWarning)
        return FloquetExponents(mus[order], np.maximum(res[nz][order], change_r), "monodromy",
                                op.period,
                                {"steps": steps, "scheme": scheme, "t0": t0,
                                 "admissible leak of Phi": f"{leak:.1e} (refused above {leak_max:g})",
                                 "relative change of each multiplier with 2 x steps":
                                     [f"{c:.1e}" for c in change_r],
                                 "residual": "the larger of the eigen-residual of the computed "
                                             "monodromy on Z (relative to ||A||_2) and the "
                                             "relative change of the multiplier with 2 x steps "
                                             "(an estimate of the time-integration error)",
                                 **({"base flow": op._probed} if op._probed else {}),
                                 # a relative change of a multiplier is |change of mu| P
                                 **(op._exponent_accuracy(worst / op.period / max(abs(mus[order][0]), 2 * np.pi / op.period),
                                                          mus[order][0]) if order.size else {})},
                                truncation_note=note)
    raise OptionError(f"method = {method!r}", fix="method='hill' (continuous in time, Nh "
                      "harmonics) or method='monodromy' (eigenvalues of the discrete Phi(t0, P))",
                      doc=_DOC)


def floquet_exponents(build: Callable[[Mapping[str, float]], Any],
            base_harmonics: Mapping[Any, Mapping[int, Any]], kx: float, kz: float, *,
            method: str, fields, period: float = 1.0, **kw) -> FloquetExponents:
    """Floquet exponents of the wave (kx, kz) with the same ``build`` and ``base_harmonics`` as
    :func:`optimal_gain`. ``method="hill"`` (Nh, targets: shift-invert Arnoldi on the μ-linear Hill
    pencil, exponents nearest each target, residual-filtered at ``residual_max``) or
    ``"monodromy"`` (steps, scheme: eigenvalues of the discrete monodromy matrix on the
    admissible states). ``fields`` only defines the state (energy is not used)."""
    nccd = {k: kw.pop(k) for k in ("ncc_cutoff", "ncc_tail_tol") if k in kw}
    op = periodic_operator(build, base_harmonics, kx, kz, fields=fields, period=period, **nccd)
    return operator_floquet(op, method=method, **kw)
