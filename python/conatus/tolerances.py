"""Tolerances of Conatus: which ones you must give, which ones have a declared default.

Rule:

* a tolerance that **decides when an iterative solver stops** (and so how many digits the
  returned value has: Arnoldi/Lanczos, Brent/Newton on a critical parameter), that **filters the
  returned set** (resolution-drift filter of an eigenvalue spectrum) or that **pilots a numerical
  choice** (safety factor of an adaptive or CFL time step) has **no default**. Its default is
  :data:`REQUIRED`; leaving it out raises :class:`~conatus.errors.OptionError` with a value to
  write and why it matters (:func:`require`);
* a threshold that only **detects or refuses** (a residual check, a rank decision reported with
  its singular values, an iteration cap that raises, a classification note), or a stopping test
  at the attainable floor whose residual is always returned, keeps a **declared default**: a
  named value listed in :data:`DECLARED` (with the reason), printed by :func:`explain` and by the
  ``explain()`` of the object that uses it. The development test suite fails if a public
  signature gains a numeric tolerance default that is not declared here, or if a declared value
  changes without this table.

Refinement: **algorithm controls default and
are declared; accuracy tolerances are required.** A setting that only changes *how fast* or *by
which path* an iteration reaches a target whose residual is tested and returned (trust radii,
step growth factors, inexact-Newton/GMRES tolerances and Krylov budgets, corrector budgets, the
finite-difference step rule of a parameter derivative, how DMD amplitudes are fitted, the
finite-state check of the time steppers) has a declared default, listed in :data:`DECLARED`
(names matching the tolerance pattern) or :data:`ALGORITHM_DEFAULTS` (the others), printed by
:func:`explain` and marked "(default)" by the ``explain()`` of the object. The accuracy targets
(``tol`` of a Newton solve, ``tolerance`` of a corrector, ``xtol`` of a critical value,
``drift_tol``, ...) stay required. Thresholds that decide where a bifurcation event is located
(``fold_tol``, ``crossing_tol``, ``hopf_imag_tol``) keep their declared defaults and are printed in
the result of each located event.

Nothing here changes a value for you: the code suggests, it does not modify.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# IMAG_ROUNDOFF is importable and declared, but not in __all__: the v0.1 API surface is frozen
# Documented names only (M5, 0.2); the others stay importable from this module.
__all__ = ["Declared", "NCC_TAIL_TOL", "NCC_ROUNDING", "ncc_floor_text", "SPURIOUS_TAIL_TOL",
           "SPURIOUS_TAIL_FRACTION", "SPURIOUS_SIGNIFICANT", "UNRESOLVED_TAIL_TOL", "HILL_TAIL_TOL",
           "BASE_RESIDUAL_TOL", "DRIFT_TOL_MAX", "explain"]


class _Required:
    """Sentinel default of an argument that must be given (``help()`` shows ``REQUIRED``)."""

    _instance: _Required | None = None

    def __new__(cls) -> _Required:              # a single instance, also across copies/pickles
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "REQUIRED"

    def __reduce__(self) -> str:
        return "REQUIRED"

    def __bool__(self) -> bool:
        raise TypeError("REQUIRED has no truth value: test `x is REQUIRED`")


REQUIRED: Any = _Required()


def is_required(value: Any) -> bool:
    """True if ``value`` is the :data:`REQUIRED` sentinel (the argument was not given)."""
    return value is REQUIRED


def require(value: Any, name: str, *, where: str, suggest: str, why: str,
            doc: str | None = None) -> Any:
    """``value`` unchanged, or :class:`~conatus.errors.OptionError` if it is :data:`REQUIRED`.

    The message names the argument, says what to write (``suggest``: a complete ``name=value``)
    and why the value is the user's choice (``why``)."""
    if value is REQUIRED:
        from .errors import OptionError
        raise OptionError(f"{where}: {name} must be given explicitly (no default)",
                          why=why, fix=f"write {suggest}",
                          doc=doc or "docs/site/guide/errors.md#optionerror")
    return value


@dataclass(frozen=True)
class Declared:
    """A tolerance with a declared default: where it is, its value, its role and why a default."""

    where: str        # "module:Qualname(param)" for a signature default, "module.NAME" for a constant
    value: Any        # a number, or a named rule ("auto", "first") for an algorithm control
    role: str         # "refusal" | "detection" | "stop at the floor" | "iteration cap" | ...
    why: str
    used_by: tuple[str, ...] = ()    # signature defaults "module:Qualname(param)" set to this value


#: NCC resolution: refusal threshold of the relative Chebyshev tail of a non-constant
#: coefficient sampled on the grid (refused above, with the resolution to use or the cutoff to
#: declare). Same value as ``conatus.resolution.TAIL_TARGET``, the tail Conatus calls "resolved"
#: for a solution field: one meaning of "resolved" for fields and coefficients. Measured:
#: the coefficients of the test suite and tutorials are either resolved to 1e-10..4e-9 or
#: clearly under-resolved (1e-7..1e-1); 1e-12 (the former warning) flagged correct profiles.
NCC_TAIL_TOL = 1e-8
#: A component of a tensor coefficient below NCC_ROUNDING x eps x its largest component is zero to
#: rounding. The rounding of a coefficient that differentiates its data is measured (ROUNDING_DRAWS); the
#: interpolation error of data that N does not resolve is above it, and judged like any tail.
NCC_ROUNDING = 1e3
#: Round-off of an imaginary part: a complex array that stands for a real
#: quantity (a starting state of a real continuation, a grid property of a ComplexFourier problem)
#: is accepted as real only when max|Im| <= IMAG_ROUNDOFF x max(1, max|a|); above it, it is refused,
#: never truncated. Same 1e3 x eps convention as NCC_ROUNDING and ``_kernels.pencil.INF_TOL``; not a
#: solver tolerance: an imaginary part of 1e-7 is not round-off, whatever the requested accuracy.
IMAG_ROUNDOFF = 1e3 * 2.220446049250313e-16

#: A wavenumber given by the user names a group of the box when they differ by at most this part of the smallest
#: non-zero wavenumber of the box (or of the wavenumber itself). The same fraction as in the choice of the sizes that hold k.
WAVENUMBER_MATCH = 1e-9
#: Rounding of a constant offset, in units of eps x the offset: the mean of a field written about a
#: large constant C carries rounding of about this size into every other coefficient (and into a
#: time step). Measured: after a grid round trip of C + a Chebyshev series (N = 30, C = 1e9 to
#: 1e13) the largest change of any coefficient was 0.24 to 0.59 eps C, the last 10 % of them 0.03
#: to 0.10 eps C. 100 (the first value of the start check) made a real tail of 3e-3 "not judged"
#: from an offset 4.5e10 times the variation. Used by the spectral tails (``conatus.ir.tails``)
#: and the start check of initial data; the step-error control uses the same value.
OFFSET_ROUNDING = 4.0
#: Explicit terms on a line or a half line: relative tail above which what is held by its series there (the argument
#: of a derivative of given data, exp(q)) is refused, since a function that does not decay has no such series. Measured:
#: ``y``, ``1 + exp(-y)`` and a constant leave tails above it at N = 32 and 64, and terms 8 % wrong and more; decaying
#: data below it are right to 8e-3. Between ``ncc_tail_tol`` and this level the factor is warned.
EXPLICIT_FACTOR_TAIL_TOL = 1e-2
#: The same rounding in the radial coefficients of curved geometries (T series of the annulus and
#: the shell, normalized series of the disk, the pipe and the ball), in eps x the constant. Measured
#: on resolved profiles with constants 1e6 to 7.7e9, N = 12 to 1024: at most 5 (annulus, N = 768),
#: 12 (disk, rotation component) and 17 (disk scalar, N = 512). Series of unnormalized Legendre
#: polynomials (disk and ball scalars) multiply it by sqrt(2N - 1): 547 measured against 1024 at N = 512.
RADIAL_MEAN_ROUNDING = 32.0
#: Rounding of a known coefficient, measured by evaluating it again with every node perturbed by eps x its
#: largest value (``conatus.discretize.rounding``): number of draws, and factor on the largest change.
ROUNDING_DRAWS = 4
ROUNDING_SAFETY = 8.0
#: A measured change is a rounding, and may excuse a tail, only while it is at most this fraction of the
#: coefficient, or while the coefficient is a polynomial of its data (lap(U), c dz(U)), which nothing but the
#: derivatives amplifies. The logarithm of an interpolant that crosses zero changes by its branch.
ROUNDING_SMALL = 1e-6
#: Data exact to this x eps of their own variation (2e-12) are resolved: the rounding of their derivatives,
#: however amplified, hides nothing and is accepted without a warning.
EXACT_DATA = 1e4
#: Rounding floor of initial data in eps x their largest value: data whose variation, or
#: whose jump between the two ends of a period, is at most this are a constant to rounding for the
#: start check (a ripple of a few ulps is not refused as non-periodic); an unresolved front of
#: variation 2 under an offset 1e13 (about 900 eps) is still judged.
DATA_ROUNDING = 64.0
#: Spurious-mode flag of eigenvalue results (conatus.solvers.spurious):
#: a mode whose relative energy in the last SPURIOUS_TAIL_FRACTION of its wall-normal coefficients
#: exceeds SPURIOUS_TAIL_TOL is flagged spurious (kept, listed, ranked last; never selected as the
#: least stable). Measured on Orr-Sommerfeld N = 64: tau modes 0.96..1.0, the least
#: stable physical mode 3e-17, damped resolved modes 1e-13..1e-9; 1e-3 (a tail amplitude of about
#: 3 % of the mode) lies far from both. A detection, not a filter: drift= removes modes.
SPURIOUS_TAIL_TOL = 1e-3
#: Fraction of the coefficients of the non-periodic axis (per piece, at least two) whose energy
#: is the "tail" of the test above.
SPURIOUS_TAIL_FRACTION = 0.1
#: An unknown of the mode is judged only if its energy is at least this fraction of the energy of
#: the most excited unknown (a field the mode does not excite holds round-off; amplitude 1e-6).
SPURIOUS_SIGNIFICANT = 1e-12
#: Resolution check of the SELECTED mode: the mode that a result
#: without a drift test selects (``order()[0]``, ``least_stable``, the mode of ``critical``) is
#: called under-resolved when its relative tail energy (same measure as SPURIOUS_TAIL_TOL) exceeds
#: this level: a warning in the result, its explain() and one Python ResolutionWarning; nothing is
#: removed or re-ranked. Measured on Orr-Sommerfeld Re = 1e4, alpha = 1 (tail of the
#: least stable mode / error of c): N = 16: 8.3e-4 / 0.31; N = 24: 3.7e-4 / 0.34 (a wrong mode,
#: and a critical Reynolds number 5037.6 instead of 5772.2); N = 32: 1.0e-8 / 4.4e-5; N = 40:
#: 1.7e-10 / 5.4e-6; N = 48: 1.2e-12 / 8.8e-8; N = 64: 2.6e-17 / 1.3e-9. The eigenvalue error
#: follows about 0.1-0.4 x sqrt(tail), so 1e-10 asks for about five correct digits of the selected
#: eigenvalue; the under-resolved modes (4e-4..8e-4) pass SPURIOUS_TAIL_TOL = 1e-3 but sit six
#: orders of magnitude above this level.
UNRESOLVED_TAIL_TOL = 1e-10
#: The same on an interval in pieces, for an equation of order four or more across the walls: the taus of the
#: interface conditions act on derivatives up to the third, and the eigenvalue is off by far more than sqrt(tail)
#: (clamped streamfunction, 10 modes per piece: tail 1.2e-11, error 1.2e-4; plane Poiseuille flow at Re = 3000, 24
#: per piece: 5e-12, 3.3e-4). Measured on 24 systems with cuts at 0, at 0.2 and at -0.3 and 0.4, 8 to 40 modes per
#: piece: of the values off by more than 1e-4 this level names 99 of 103 (1e-10: 76; the 4 left are of order six,
#: which has a warning of its own), of those off by less than 1e-6 4 of 349, none below 1e-8. On one interval
#: 1e-10 names 5 of 130 of the latter.
UNRESOLVED_TAIL_TOL_PIECES = 1e-14
#: Harmonic truncation of a Floquet-Hill mode: relative weight
#: of the outermost harmonics (the two at each end of -Nh..Nh: sum of their norms over the sum of
#: all harmonic norms) of a returned exponent's eigenvector, above which the exponent is reported
# : truncated in Nh (ResolutionWarning, line in explain()).
#: alpha = 0.3, N = 64 (weight / error of the leading exponent against -0.0935006):
#: Nh = 2: 2.0e-1 / 5.9e-6; Nh = 20: 3.1e-3 / 3.1e-5; Nh = 30: 8.5e-4 / 6.5e-6; Nh = 40: 1.4e-4 /
#: 1.5e-5; Nh = 50: 8.6e-6 / 2.6e-7; Nh = 60: 4.6e-8 / 3.1e-8. The error stays below about 0.1 x
#: the weight but is not monotone in Nh while the weight is large (Nh = 2 is right to 6e-6 by
#: cancellation; every residual is 1e-14, the eigenproblem is well conditioned: this is
#: truncation); 1e-6 separates the converged Nh = 60 from every truncated one.
HILL_TAIL_TOL = 1e-6
#: Base state of a linearization: largest relative residual of
#: the equations at the base state (per component of each equation, after a least
#: squares fit of the unknowns without a base value: pressure, taus) above which the base is not a
#: solution. Steady base: the steady equations and boundary conditions; above it, a base not declared
#: as such (``linearize(..., base_residual="accept")``) is refused. Time-periodic base: the equations
#: with dU/dt, without the conditions (they are the perturbation's); above it, a BaseStateWarning.
#: Measured: the RB conduction state and the forced Poiseuille flow at rounding (0);
#: RB about T = +z: 2.0 (in T(z=-0.5) = 0.5); unforced Poiseuille: 1.0 (momentum equation).
BASE_RESIDUAL_TOL = 1e-6
#: Largest accepted drift tolerance: drift_tol is a relative
#: distance to the nearest eigenvalue at the finer resolution; above 1e-2 most modes, spurious
#: ones included, find a neighbour, so the test no longer filters (refused, with why).
DRIFT_TOL_MAX = 1e-2


def _d(where: str, value: float, role: str, why: str,
       used_by: tuple[str, ...] = ()) -> tuple[str, Declared]:
    return where, Declared(where, value, role, why, used_by)


_NCC_USERS = tuple(f"conatus.{s}(ncc_tail_tol)" for s in (
    "discretize.compiler:Compiler.__init__", "discretize.plan:Plan.__init__",
    "discretize.plan:discretize", "discretize.polar_plan:PolarPlan.__init__",
    "discretize.sphere_plan:SpherePlan.__init__", "discretize.terrain_plan:TerrainPlan.__init__",
    "model.linearization:Linearization.periodic_operator",
    "solvers.nlbvp:NewtonSolver.__init__", "solvers.parametric:ParametricEVP.__init__",
    "growth.periodic:periodic_operator", "growth.periodic:optimal_gain",
    "growth.this case:this case_operator")) + (
    "conatus.discretize.ultraspherical:NCCReport.__init__(tail_tol)",)


_FLOOR = "stopping test at the attainable floor; the residual of the result is always returned"
_CHECK = "verification only: above it the input is refused, with the measured value in the message"
_RANK = "rank decision, reported with the singular values it separated"
_CAP = "iteration cap: reaching it raises ConvergenceError, never returns an unconverged result"
_NOTE = "classification note only (the returned object is unchanged, the note cites the value)"
_VERIFY = "pass threshold of a verify() check; the measured value is printed beside it, never hidden"

#: Every declared default (key: :attr:`Declared.where`). Required tolerances are not listed: their
#: default is REQUIRED.
DECLARED: dict[str, Declared] = dict([
    # discretization
    _d("conatus.tolerances.NCC_TAIL_TOL", NCC_TAIL_TOL, "refusal",
       "an under-resolved coefficient is refused; ncc_tail_tol= or ncc_cutoff= declare more",
       _NCC_USERS),
    _d("conatus.tolerances.NCC_ROUNDING", NCC_ROUNDING, "detection",
       "a component of a tensor coefficient below NCC_ROUNDING x eps x its largest component is "
       "zero to rounding, reported as such, not judged; also the smallest tail judged on a mapped domain"),
    _d("conatus.bifurcation._neutral.NEUTRAL_LEVEL", 150.0, "detection",
       "a warning only: an eigenvalue counts as zero at a point when, the point refined, the smallest singular value "
       "of the Jacobian, rows and columns of size 1, is below this many eps"),
    _d("conatus.bifurcation._neutral.NEUTRAL_GATE", 1e-2, "detection",
       "a warning only: no refinement is tried when that singular value is above this at the point as it is"),
    _d("conatus.tolerances.EXPLICIT_FACTOR_TAIL_TOL", EXPLICIT_FACTOR_TAIL_TOL, "refusal",
       "a factor of an explicit term held by its series on an unbounded axis, with a tail above it, is refused; "
       "give the coefficient as a function, or use a finite interval"),
    _d("conatus.tolerances.OFFSET_ROUNDING", OFFSET_ROUNDING, "detection",
       "rounding of a constant offset C, in eps x C: a spectral tail is reported as measured with "
       "this rounding stated beside it, judged under-resolved only above it, and not judged where "
       "it hides the threshold (a variation at or below it cannot be told from a constant)"),
    _d("conatus.tolerances.RADIAL_MEAN_ROUNDING", RADIAL_MEAN_ROUNDING, "detection",
       "rounding of a constant C in the radial coefficients of a non-constant coefficient on "
       "curved geometries, in eps x C: a tail above it is refused, a tail within it is "
       "accepted with a warning (its resolution cannot be judged)"),
    _d("conatus.tolerances.ROUNDING_SMALL", ROUNDING_SMALL, "detection",
       "a measured rounding is trusted up to this fraction of the coefficient; above, only for a polynomial of "
       "the data and their derivatives (its fourth difference is below the same fraction), else the tail is refused"),
    _d("conatus.tolerances.ROUNDING_DRAWS", ROUNDING_DRAWS, "algorithm control",
       "evaluations of a known coefficient with every node perturbed by eps x its largest value: "
       "the largest change is the rounding of the coefficient (derivatives, metric and height included)"),
    _d("conatus.tolerances.ROUNDING_SAFETY", ROUNDING_SAFETY, "detection",
       "factor on that largest change: a tail above it is refused, a tail within it is zero to "
       "rounding or accepted with a warning (its resolution cannot be judged)"),
    _d("conatus.tolerances.EXACT_DATA", EXACT_DATA, "detection",
       "the rounding of a coefficient that differentiates its data is accepted without a warning when it "
       "is at most that of data exact to EXACT_DATA x eps of their variation (U'' of 300 + z^2)"),
    _d("conatus.tolerances.DATA_ROUNDING", DATA_ROUNDING, "detection",
       "start check: a variation of the initial data, or a jump between the two ends of a period, "
       "at most this x eps x the largest value is a constant to rounding (not judged, not refused); "
       "symmetry subspace or sine/cosine axis: a part of the data without the parity is dropped, with "
       "a warning, when it is at most this x eps x the largest datum of the problem (above: refused)"),
    _d("conatus.tolerances.IMAG_ROUNDOFF", IMAG_ROUNDOFF, "refusal",
       "a complex array standing for a real quantity (starting state of a real continuation, grid "
       "property of FlowProperties) is refused when max|Im| exceeds it x max(1, max|a|) (below: "
       "rounding, dropped); the measured value is in the message"),
    _d("conatus.tolerances.WAVENUMBER_MATCH", WAVENUMBER_MATCH, "detection",
       "k= names the group whose wavenumber differs from it by at most this part of the smallest non-zero "
       "wavenumber of the box, or of k; no such group: refused"),
    _d("conatus.tolerances.SPURIOUS_TAIL_TOL", SPURIOUS_TAIL_TOL, "detection",
       "eigenvalue results: a mode whose relative tail energy (last SPURIOUS_TAIL_FRACTION of its "
       "wall-normal coefficients) exceeds it is flagged spurious, kept, listed by explain() and "
       "ranked last (spurious='none' switches it off; drift= is the filter that removes modes)"),
    _d("conatus.tolerances.SPURIOUS_TAIL_FRACTION", SPURIOUS_TAIL_FRACTION, "detection",
       "part of the wall-normal coefficients (per piece, at least two) taken as the tail of the "
       "spurious-mode test"),
    _d("conatus.tolerances.SPURIOUS_SIGNIFICANT", SPURIOUS_SIGNIFICANT, "detection",
       "an unknown is judged by the spurious-mode test only if its energy is at least this "
       "fraction of the most excited unknown's (round-off is never judged)"),
    _d("conatus.tolerances.UNRESOLVED_TAIL_TOL", UNRESOLVED_TAIL_TOL, "detection",
       "the mode a result without a drift test selects (order()[0], least_stable, critical) is "
       "reported under-resolved above it (warning in the result, explain() and one "
       "ResolutionWarning; nothing removed or re-ranked)"),
    _d("conatus.tolerances.UNRESOLVED_TAIL_TOL_PIECES", UNRESOLVED_TAIL_TOL_PIECES, "detection",
       "UNRESOLVED_TAIL_TOL for an equation of order four or more across the walls on an interval in "
       "pieces, whose eigenvalues are off by more at the same tail"),
    _d("conatus.tolerances.HILL_TAIL_TOL", HILL_TAIL_TOL, "detection",
       "a Floquet-Hill exponent whose eigenvector holds more than this relative weight in its "
       "outermost harmonics is reported truncated in Nh (ResolutionWarning, explain())"),
    _d("conatus.tolerances.BASE_RESIDUAL_TOL", BASE_RESIDUAL_TOL, "detection",
       "a linearization base state whose residual (relative, per component of each equation) exceeds "
       "it is not a solution: a steady base (equations and boundary conditions) is refused, a "
       "time-periodic one (equations only) gives a BaseStateWarning, unless "
       "declared with base_residual='accept'; the residual is in explain()"),
    _d("conatus.tolerances.DRIFT_TOL_MAX", DRIFT_TOL_MAX, "refusal",
       "drift_tol above it no longer filters (most modes find a neighbour): refused"),
    # projections of the curvilinear step (m = 0 real part, shift-reflect subspace)
    _d("conatus.timestep.real_projection.PROBE_TOL", 1e-12, "refusal",
       "floor of the bound to which the m = 0 map J read off the transforms is verified on an "
       "independent probe (projection off above it, reason in explain())"),
    _d("conatus.timestep.real_projection.RT_FACTOR", 100.0, "refusal",
       "verification bound of the inferred projection maps = max(PROBE_TOL, RT_FACTOR x the "
       "transforms' round-trip rounding measured on the probe), printed by explain()"),
    _d("conatus.timestep.real_projection.RT_QUANTILE", 0.9, "detection",
       "quantile of the per-entry round-trip change taken as the transforms' rounding (a defect "
       "confined to a few entries is not taken for rounding)"),
    _d("conatus.timestep.real_projection.RT_M0_FACTOR", 10.0, "refusal",
       "verification bound of the m = 0 map J on the m = 0 entries = max(bound elsewhere, "
       "RT_M0_FACTOR x the largest round-trip change of those entries on a real probe), printed by "
       "explain()"),
    _d("conatus.timestep.real_projection.RT_MAX", 1e-10, "refusal",
       "round-trip rounding above which the transforms do not define the projection maps (m = 0: "
       "projection off, declared; shift-reflect: refused)"),
    _d("conatus.timestep.symmetry_projection.PROBE_TOL", 1e-12, "refusal",
       "floor of the verification bound of the shift-reflect map (refused above, with the value)"),
    _d("conatus.timestep.symmetry_projection.LEAK_MAX", 1e-9, "refusal",
       "part of the state removed by the shift-reflect projection in one step (relative), checked "
       "at the end of every run/run_graph: above it the run is refused (operators not equivariant)"),
    _d("conatus.ecs.pipe.NEUTRAL_OVERLAP_MIN", 0.99, "detection",
       "alignment with d_z x of the eigenvector (or degenerate eigenspace) taken as the neutral "
       "translation mode of a pipe travelling wave; reported with the eigenvalues, never counted"),
    _d("conatus.discretize.sphere_plan.POLE_ZERO", 1e-6, "detection",
       "a given vector whose components along phi and theta, averaged over phi at a pole, are above this fraction of its "
       "largest value has no value at that pole (warning; a regular vector leaves 9e-8 in single precision, 2e-7 as the "
       "cubic spline of a table of 64 points)"),
    # a value imposed at a wall where the diffusion vanishes
    _d("conatus.discretize.wall_value.WALL_ZERO", 1e-10, "detection",
       "a diffusion coefficient at a wall below this fraction of its largest value is zero there"),
    _d("conatus.discretize.wall_value.SERIES_ROUNDING", 1e-14, "detection",
       "Chebyshev coefficients below this fraction of the largest are rounding, left out before a "
       "derivative at a wall"),
    _d("conatus.discretize.wall_value.NEAREST", 1e-14, "detection",
       "smallest distance to a wall, relative to the interval, at which a small coefficient is followed"),
    _d("conatus.discretize.wall_value.UNRESOLVED_WALL", 2.0, "detection",
       "N^2 d / L below which the layer of a small diffusion coefficient at a wall (it doubles over d) is unresolved "
       "(warning; largest value with a growing mode 1.63, over 4031 random profiles)"),
    _d("conatus.discretize.wall_value.SAME_LAYER", 4.0, "detection",
       "two measures of the layer at a wall within this factor are one layer (a coefficient and its square differ by 2.4)"),
    _d("conatus.discretize.wall_value.SAME_FORM", 1e-3, "detection",
       "relative difference below which the first-derivative coefficient at a wall is that of the divergence form"),
    _d("conatus.discretize.wall_value.UNREACHED", 0.5, "detection",
       "from this ratio of the first-derivative coefficient to the slope of the diffusion at a wall where it vanishes, a "
       "value there is not reached by polynomials (refused; measured at 0.5 to 0.9 against Bessel functions)"),
    _d("conatus.discretize.wall_value.CARRIED_OUT", 10.0, "detection",
       "m1 / m0' at the wall from which a condition on the derivative is said to have possible growing modes (300 random "
       "models, N = 16 to 96: the 458 pairs that grew are all refused or warned, and 64 of the 839 right ones warned)"),
    _d("conatus.discretize.wall_value.CARRIED_NEAR", 9.5, "detection",
       "the first figure as compared at 8 to 20 times 1/N^2 from the wall"),
    _d("conatus.discretize.wall_value.FLUX_ZERO", 1e-2, "detection",
       "a flux mu*dz(q) kept as an unknown is no condition on dz(q) at the wall below this fraction of its size"),
    _d("conatus.discretize.wall_value.CARRIED_AWAY", 20.0, "detection",
       "the same, from which it is refused where the coefficient is zero at the wall (no right rate was refused in these pairs)"),
    _d("conatus.discretize.wall_value.LIGHT", 1.5, "detection",
       "coefficient of dt(q) at 8/N^2 from the wall over its wall value, up to which the refusal above applies"),
    _d("conatus.discretize.wall_value.LIGHTER", 3.0, "detection",
       "the same for the warning: above, that coefficient acts as a zero one and nothing grew"),
    _d("conatus.discretize.wall_value.FREE_QUIET", 1e-3, "detection",
       "-s m1 / m0 there, below which a drift that enters is too weak for dz(dz(q)) = 0 to leave the value free in effect"),
    _d("conatus.discretize.wall_value.FREE_VALUE", -1.0, "detection",
       "the same ratio, where the coefficient of dt(q) vanishes too, up to which dz(q) = 0 is said to fix nothing"),
    _d("conatus.discretize.wall_value.FREE_GROWTH", -1.65, "detection",
       "the same, up to which it is refused (growing modes for every profile tried from -1.7 down)"),
    _d("conatus.discretize.wall_value.LAYER_MODES", 8.0, "detection",
       "N^2 d / (b L) that the messages advise for a coefficient d above zero at the wall, b the drift that leaves (errors below "
       "0.3 % with a value imposed)"),
    _d("conatus.discretize.wall_value.ENTRY_MODES", 1.25, "detection",
       "N^2 d / (b L) at a curved wall where the drift b enters and the coefficient is d: below it a value there may have growing "
       "modes (warning; 1.18 was the largest value with one, in 2961 pairs)"),
    _d("conatus.discretize.wall_value.ENTRY_DOUBT", 2.0, "detection",
       "factor on that limit where another unknown may change the drift, which is read without it (one growing mode at 1.47 in 87)"),
    _d("conatus.discretize.wall_value.ENTRY_ZERO", 2.0, "detection",
       "the drift against the diffusion next to such a wall, from which this is said where the coefficient has a zero of order two or "
       "more there (3.35 was the smallest value with a growing mode, in two sets of random models)"),
    _d("conatus.discretize.wall_value.RATIO_ERROR", 1e-7, "detection",
       "what the reading of that ratio may be wrong by (at most 3e-9 found)"),
    _d("conatus.discretize.wall_value.SAME_POWER", 0.01, "detection",
       "relative difference below which two neighbouring readings of the power of the distance to a wall agree"),
    _d("conatus.discretize.wall_value.READ_POWER", 1e-5, "detection",
       "smallest value, relative to the largest, of a coefficient near a wall from which its power of the distance is read"),
    _d("conatus.discretize.wall_value.SMOOTH_POWER", 0.05, "detection",
       "a power within this distance of an integer is that integer"),
    _d("conatus.discretize.wall_value.ROUGH_POWER", 0.7, "detection",
       "smallest power of the distance to a wall for which a diffusion coefficient in divergence form gives a warning "
       "(growing modes were found for 0.72 to 1.8)"),
    _d("conatus.discretize.wall_value.LEAST_SLOPE", 0.45, "detection",
       "s m1 / m0 at a wall from which a power that is no integer gives a warning (growing modes from 0.5 on)"),
    _d("conatus.discretize.wall_value.LARGE_ERROR", 0.5, "detection",
       "expected relative error above which the warning of a slow convergence says as large as the answer"),
    # mapped domains (terrain-following map)
    _d("conatus.ir.terrain.METRIC_ROUNDING", 1e-15, "detection",
       "metric Fourier coefficients below this fraction of the largest are FFT rounding (fine grid) "
       "and left out of the coupled operator; the count kept is printed by explain()"),
    _d("conatus.ir.terrain.SURFACE_TAIL", 1e-13, "refusal",
       "a wall surface whose Fourier tail on the fine grid exceeds it (not smooth or not periodic) "
       "is refused: its derivatives would not be spectral"),
    _d("conatus.discretize.terrain_plan.MAX_COUPLED_UNKNOWNS", 100_000, "refusal",
       "size of the coupled sparse system of a mapped domain, refused above (before assembly) "
       "with the size in the message; a resource limit of the direct LU, not of accuracy"),
    _d("conatus.discretize.terrain_plan.MAX_COUPLED_NNZ", 10_000_000, "refusal",
       "nnz(L) + nnz(M) of the coupled system of a mapped domain, refused above (before any "
       "factorization; the LU fills in far beyond it)"),
    _d("conatus.solvers.evp.INF_TOL", 1e3 * 2.220446049250313e-16, "detection",
       "infinite eigenvalues: |beta| <= INF_TOL |alpha| (scaled) with M singular, or beta = 0; "
       "counted and logged. With M of full numerical rank every pair is finite"),
    _d("conatus.solvers.evp.UNIT_FLOOR_MIN_ROWS", 3, "detection",
       "a row group sets the eigenvalue unit by its median (UNIT_FLOOR) only with at least this many "
       "rows whose M is above rounding (n eps of the group's largest M row); fewer: every row "
       "counts, as in a bare pencil (a noise row of M must not set the median of a small group)"),
    _d("conatus.solvers.evp.JORDAN_GAP", 10.0, "detection",
       "second eigenvalues of size-2 Jordan blocks at infinity (constraints without their "
       "multiplier) that QZ did not deflate are removed by count only when the next pair is this "
       "many times further from infinity in |beta|/|alpha|; without that gap the pairs are kept, "
       "named ambiguous, and a headline among them is warned undetermined"),
    _d("conatus._kernels.pencil.JORDAN_CLEAR", 1e-6, "detection",
       "the infinite roots that constraints make (a Jordan block of size 2 per constraint without "
       "its multiplier) are settled, not ambiguous, only when no entry and no singular value of the "
       "block of L that counts them lies between rounding and this fraction"),
    _d("conatus.solvers.evp.DRIFT_FLOOR", 1e-3, "detection",
       "floor of the drift ratio as a fraction of the median nonzero |sigma| of the finer spectrum: the "
       "drift test is relative, and a mode below this fraction of the spectrum's scale is near "
       "zero for it (judged against the floor); no unit of the eigenvalue enters (audit "
       "invariance; was max(|sigma|, 1))"),
    _d("conatus.solvers.evp.DRIFT_SHIFT_FACTOR", 10.0, "detection",
       "a finer spectrum whose median real (imaginary) part is farther from 0 than this many median "
       "absolute deviations carries a common shift (Doppler -i k U0, a constant term); the drift "
       "is then measured from that centre, not from 0, for the modes nearer it than 0 (P1b, "
       "review r051 R5)"),
    _d("conatus.solvers.evp.DRIFT_SHIFT_ROUNDING", 1e-8, "detection",
       "floor of the drift reference as a fraction of the common shift |c| of the spectrum: the "
       "eigenvalues carry rounding errors of eps |c| times the pencil's conditioning"),
    _d("conatus.solvers.spurious.DRIFT_COUNT_REACH", 10.0, "detection",
       "the kept modes of the drift test are paired one to one with the finer eigenvalues within this "
       "many drift tolerances; a group with fewer eigenvalues than modes is marked in "
       "drift_unconfirmed and warned. Nothing is removed"),
    _d("conatus.solvers.spurious.DRIFT_VECTOR_TOL", 0.3, "detection",
       "tie-break inside such a group only: part of an unknown of the mode outside the finer "
       "eigenvectors there above which it is the mode named (otherwise the whole group is)"),
    _d("conatus.solvers.spurious.REPRODUCED", 0.1, "detection",
       "an unresolved variation beside a constant is warned only when one step of inverse iteration "
       "changes its last coefficients by less than this fraction (rounding is not reproduced)"),
    _d("conatus._scales.SPECTRAL_FLOOR", 1e-3, "detection",
       "near zero for a relative test on an eigenvalue: below this fraction of the median modulus "
       "of the nonzero eigenvalues of the spectrum (Hopf / neutral-saddle split of equilibria, "
       "codim-2 and continuation, the continuation crossing test, the mode-switch check of "
       "critical(), the sensitivity gap); replaces the unit-carrying max(|x|, 1)"),
    _d("conatus.solvers.evp.ARNOLDI_TOL", 0.0, "stop at the floor",
       "ARPACK tol = 0 is machine precision (the strictest), each mode's residual is returned",
       ("conatus.solvers.evp:solve_sparse(tol)",)),
    _d("conatus._kernels.arnoldi.TIE_TOL", 1e-12, "detection",
       "Arnoldi results: two eigenvalues whose sorting keys (distance to the target, real part, "
       "modulus) differ by less than this fraction of the largest |eigenvalue| tie, and the larger "
       "imaginary part comes first; the order of a conjugate pair is not decided by rounding"),
    _d("conatus.resolution.SOLVE_DATA_PROBE_TOL", 1e-2, "detection",
       "misfit of a callable given field off the grid against the interpolant of its grid "
       "values, relative to the data's variation about its mean (not to its largest "
       "value, which a constant mean inflates), above which the grid does not represent it "
       "(warned, nothing changed)"),
    _d("conatus.resolution.SOLVE_DATA_PROBE_FLOOR", 1e-10, "detection",
       "floor of the variation in the data probe's misfit, as a fraction of the data's largest value "
       "on the line: a smaller variation is the rounding of a constant, not data to judge"),
    _d("conatus.resolution.SOLVE_DATA_PROBE_ROUNDING", 1e3 * 2.220446049250313e-16, "detection",
       "a component of a given field below this fraction of its largest component on the line is "
       "rounding and not judged by the data probe; every larger component is judged against its "
       "own variation (review r051 R10)"),
    _d("conatus.resolution.SOLVE_TAIL_FLOOR", 1e-10, "detection",
       "an unresolved tail on an unknown or a datum below this fraction of the largest is excused only "
       "when the unknown is also below it beside an unknown its equations couple it to (in the units "
       "of the equations), or when it is measured to be rounding; otherwise it is judged on its own "
       "size (a decoupled unknown of 1e13 removed the warning of a solution 45 % off)"),
    _d("conatus.resolution.SOLVE_SLOW_DECAY", 4.0, "detection",
       "on an axis mapped to an infinite interval, exponent of the power-law decay of the "
       "coefficients below which the sum of those left out is estimated and compared with "
       "SOLVE_TAIL_TOL: the tail alone understates the error there"),
    _d("conatus.resolution.SOLVE_SLOW_AGREEMENT", 5.0, "detection",
       "factor within which the three estimates of the error on an infinite axis must agree for the "
       "warning to give a number"),
    _d("conatus.model.initial_check.INITIAL_MISFIT_ROUNDING", 1e3, "detection",
       "rounding of the projection of initial data on a curved basis, in eps x their largest value: "
       "a misfit below it is not one"),
    _d("conatus.resolution.SOLVE_DATA_PROBE_BUDGET", 1.0, "limiter",
       "seconds for one evaluation of a callable given field on a line, above which the callable is "
       "not sampled off the grid (stated in explain())"),
    _d("conatus.ecs.equivariance.EQUIVARIANCE_TOL", 1e-9, "refusal",
       "relative defect of the right-hand side under one grid-cell translation, a reflection or a "
       "change of time, above which a finder that assumes the symmetry refuses the problem"),
    # parametric pencils
    _d("conatus.solvers.parametric.RECON_TOL", 1e-10, "refusal", _CHECK),
    _d("conatus.solvers.parametric.DERIVATIVE_TOL", 1e-8, "refusal", _CHECK),
    _d("conatus.solvers.parametric.ENTRY_DROP_TOL", 1e-13, "detection",
       "a Laurent coefficient entry at most this x the largest modulus of that matrix entry over "
       "the sample plans is rounding of the DFT and discarded (counted); an evaluation where the "
       "discarded entries could exceed RECON_TOL of the pencil is refused (a global amplitude "
       "threshold would delete a real parameter term)"),
    _d("conatus.solvers.parametric.TRACK_TOL", 1e-13, "stop at the floor", _FLOOR,
       ("conatus.solvers.parametric:ParametricEVP.track(tol)",)),
    _d("conatus.solvers.parametric.TRACK_MAX_ITERATIONS", 30, "iteration cap", _CAP,
       ("conatus.solvers.parametric:ParametricEVP.track(max_iterations)",)),
    _d("conatus.solvers.parametric.MULTIPLICITY_TOL", 1e-8, "detection",
       "multiple eigenvalue detection; the multiplicity and the declared choice are in the note"),
    _d("conatus.solvers.parametric.TRACK_CONTRACTION_MAX", 1.0, "detection",
       "track(): a bordered-Newton correction (eigenvalue, or vector relative to its size) larger "
       "than this times the previous one means the start was outside the convergence region of "
       "its mode: possible branch jump, warned (CorrectnessWarning) and stated in the note"),
    _d("conatus.solvers.parametric.TRACK_OVERLAP_MIN", 0.8, "detection",
       "track(): a converged eigenvector whose overlap |x0_f^H x_f| / (|x0_f| |x_f|) with the start "
       "vector is below this in a field that carries the mode may belong to another branch: "
       "warned (CorrectnessWarning) and stated in the note, alongside TRACK_CONTRACTION_MAX "
       "(each field normalised by its own norm; on-branch steps 0.911 and above)"),
    _d("conatus.solvers.parametric.TRACK_HALVING_TOL", 1e-7, "detection",
       "track(): one step and two half steps must reach the same eigenvalue within this x "
       "(|sigma_start| + |sigma_step - sigma_start|), else the step is subdivided (step halving; "
       "no floor, so the time unit does not move it)"),
    _d("conatus.solvers.parametric.TRACK_HALVING_DEPTH", 6, "cap",
       "track(): most levels of step halving (2**6 steps); no agreement there warns that the "
       "branch was not followed reliably"),
    _d("conatus.solvers.parametric.TRACK_FIELD_SHARE", 1e-6, "detection",
       "track(): a field carries the mode (and is judged by TRACK_OVERLAP_MIN) when its norm in "
       "balanced units is at least this times the largest field's, in both vectors"),
    _d("conatus.solvers.parametric.TRACK_JUMP_FLOOR", 1e3, "detection",
       "track(): corrections below this times the stop (tol, relative) are in the rounding band "
       "and not judged by TRACK_CONTRACTION_MAX"),
    _d("conatus.solvers.parametric.TRACK_RESIDUAL_FLOOR", 100.0, "detection",
       "least_stable(), and the modes critical() computes afresh: the refined eigenpair replaces the computed one "
       "only when its largest relative residual of an equation is not larger, or is below this times eps; a "
       "pair followed to other parameter values is not judged"),
    _d("conatus.solvers.parametric.MODE_SWITCH_TOL", 1e-8, "refusal",
       "mode switch at the critical point: refused, never returned"),
    _d("conatus.solvers.parametric.CRITICAL_MAX_ITERATIONS", 50, "iteration cap", _CAP),
    # Floquet
    _d("conatus.floquet.roots.SECANT_STEP", 1e-4 * (1 + 1j), "start offset",
       "second point seed + SECANT_STEP of the determinant secants (secant_root(step) and the "
       "find_root(step) of the Hill solvers); the stop is the caller's tol, stalls are reported"),
    _d("conatus.growth.periodic:operator_floquet(residual_max)", 1e-8, "refusal",
       "an exponent whose Hill residual exceeds it is not returned (each one carries its residual)"),
    _d("conatus.growth.periodic.HILL_DENSE_CHECK_MAX", 1500, "detection",
       "Floquet-Hill matrices with at most this many rows are also solved densely, so that an "
       "exponent with a larger real part far from every target is found and added (above it, "
       "explain() states that such exponents are not excluded); the default of "
       "operator_floquet(dense_check)"),
    _d("conatus.growth.periodic.MONODROMY_STEP_TOL", 1e-4, "detection",
       "operator_floquet(method='monodromy'): relative change of a returned multiplier between "
       "steps and 2 x steps above it warns (ResolutionWarning); the change is also the residual"),
    _d("conatus.growth.periodic.HILL_NH_DRIFT_TOL", 1e-7, "detection",
       "operator_floquet(method='hill'): change of the leading exponent between Nh and "
       "Nh + max(2, Nh // 4) harmonics, relative to max(|mu|, omega), above which it warns "
       "(ResolutionWarning: not converged in Nh, or a spurious eigenvalue of an ill-conditioned "
       "pencil)"),
    _d("conatus.growth.periodic.HILL_BALANCE_MAX_EXP", 256, "limiter",
       "operator_floquet(method='hill'): bound on the base-2 exponents of the balancing scales "
       "of the Hill pencil"),
    _d("conatus.growth.periodic.HILL_BALANCE_SWEEPS", 400, "iteration cap",
       "operator_floquet(method='hill'): largest number of alternating sweeps of the balancing"),
    _d("conatus.growth.periodic.MONODROMY_NEGLIGIBLE", 1e-6, "detection",
       "operator_floquet(method='monodromy'): multipliers below it times the largest are not "
       "judged by MONODROMY_STEP_TOL (decayed modes)"),
    _d("conatus.growth.periodic.GAIN_STEP_TOL", 1e-4, "detection",
       "optimal gain about a time-dependent base: relative change of G between steps and "
       "2 x steps above it warns (ResolutionWarning); the change is in .step_change and explain(). "
       "About a steady base: .rounding (measured difference between two propagators, plus the "
       "frame-offset part) above it warns (CorrectnessWarning)"),
    _d("conatus.growth.periodic.FRAME_OFFSET_ROUNDING", 50.0, "refusal",
       "optimal gain about a steady base: relative rounding of G left by the mean frequency w of "
       "the modes (a frame offset c adds k c to w and enters the operator entries), as this x eps "
       "|w| T (measured 0.3 to 32); part of .rounding; above GAIN_STEP_TOL the gain is refused"),
    _d("conatus.growth.periodic.DIVERGENCE_TAU_RATE", 2.0 ** -20, "limiter",
       "optimal gain about a steady base (native walls): the coefficient of the divergence tau, a "
       "free choice of the discretization, is set so that the tau acts on the momentum equation at "
       "this / T"),
    _d("conatus.model.linearization.SPURIOUS_RATE_RATIO", 2.0, "detection",
       "optimal gain refused because it overflows: the growth is called spurious when the rate on a "
       "grid of 3/2 of the size exceeds this x the rate (measured 5.4 to 8.2 for modes of the "
       "discretization, at most 1.25 for true instabilities)"),
    _d("conatus.growth.steady_propagator.DECAY_KEPT", 72.0, "detection",
       "optimal gain about a steady base: modes decayed by more than e^-this over T, relative to "
       "the leading one, do not set the step of the propagator (e^-72 = eps^2)"),
    _d("conatus.growth.steady_propagator.STEP_RATE", 2.0, "limiter",
       "optimal gain about a steady base: largest |lambda - s| h of the modes that matter; the "
       "[7/8] Pade approximant is then exact to 5e-13 per step, 7e-18 at the step h/2 returned"),
    _d("conatus.growth.steady_propagator.PROBE_TRUST", 1e-8, "detection",
       "optimal gain about a steady base: eigenvalues of the resolvent below this x the largest "
       "do not resolve their growth rate (rounding eps/|mu|); undamped ones are read again"),
    _d("conatus.growth.steady_propagator.PROBE_RANGE", 1e4, "detection",
       "optimal gain about a steady base: the growth rates are read again when the shift moved by "
       "more than this over T (frame offset)"),
    _d("conatus.growth.steady_propagator.PROBE_PASSES", 5, "iteration cap",
       "optimal gain about a steady base: largest number of readings of the growth rates"),
    _d("conatus.growth.steady_propagator.PROBE_DAMPED", 0.1, "detection",
       "optimal gain about a steady base: an unresolved mode with a decay rate below this x its "
       "modulus is read again at its own time scale"),
    _d("conatus.growth.steady_propagator.PENCIL_BACKWARD_TOL", 1e4 * 2.220446049250313e-16, "refusal",
       "optimal gain about a steady base: backward error (a multiple of eps, unit-free) above "
       "which equations with a redundant unknown are taken as contradictory"),
    _d("conatus.growth.steady_propagator.FLUSH", 1e-100, "floor",
       "optimal gain about a steady base: entries of a power of the propagator below this (x the "
       "largest when that is below 1) are set to 0 (no subnormal arithmetic; no digit of the result changes)"),
    _d("conatus.growth.steady_propagator.STEP_HALVINGS", 8, "iteration cap",
       "optimal gain about a steady base: further halvings of the step while two propagators "
       "disagree"),
    _d("conatus.growth.steady_propagator.NO_DIGIT", 0.1, "refusal",
       "optimal gain about a steady base: relative difference of G between two propagators above "
       "which no digit is known and the gain is refused"),
    _d("conatus.growth.periodic.LEAK_MAX", 1e-8, "refusal", _CHECK,
       ("conatus.growth.periodic:operator_floquet(leak_max)",)),
    _d("conatus.growth.periodic.FOLD_ROUNDING", 1e3 * 2.220446049250313e-16, "detection",
       "an exponent within it x 2 pi / P of the lower end of (-pi/P, pi/P] lies on that end to the "
       "rounding of the fold and moves by one period (nothing else is moved)"),
    _d("conatus.floquet.hill_general:harmonic_matrices(linearity_tol)", 1e-12, "refusal", _CHECK),
    _d("conatus.floquet.hill_general:hill_from_plan(linearity_tol)", 1e-12, "refusal", _CHECK),
    _d("conatus.floquet.hill_gpu:HillGPU.__init__(affine_check_tol)", 1e-12, "refusal", _CHECK),
    _d("conatus.growth.periodic:periodic_operator_from_plan(linearity_tol)", 1e-12, "refusal", _CHECK),
    _d("conatus.growth.periodic:periodic_operator(linearity_tol)", 1e-12, "refusal", _CHECK),
    _d("conatus.growth.periodic:periodic_operator_from_plan(rank_tol)", 1e-10, "rank", _RANK),
    _d("conatus.growth.periodic:periodic_operator(rank_tol)", 1e-10, "rank", _RANK),
    _d("conatus.growth.periodic:optimal_gain(rank_tol)", 1e-10, "rank", _RANK),
    _d("conatus.model.linearization:Linearization.periodic_operator(rank_tol)", 1e-10, "rank", _RANK),
    # adjoint
    _d("conatus.adjoint.nlop:AdmissibleProjector.__init__(rank_tol)", 1e-10, "rank", _RANK),
    _d("conatus.adjoint.sphere_energy:SphereAdmissibleProjector.__init__(rank_tol)", 1e-10, "rank",
       _RANK),
    # continuation (the corrector tolerance and budgets are required fields)
    _d("conatus.continuation.core:ContinuationSettings.__init__(event_max_iterations)", 60,
       "iteration cap", "event secant budget: an event not located is flagged converged=False"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(fold_tol)", 1e-12, "detection",
       "event location only (the branch points are unchanged); flagged converged=False outside it"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(crossing_tol)", 1e-11, "detection",
       "event location only (the branch points are unchanged); flagged converged=False outside it"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(hopf_imag_tol)", 1e-8, "detection",
       "Hopf / real crossing classification of a located event (note in the Event)"),
    # invariant solutions
    _d("conatus.ecs.dae:find_relative_equilibrium_dae(c_zero_tol)", 1e-10, "detection", _NOTE),
    _d("conatus.ecs.dae:stability_dae(translation_kernel_tol)", 1e-8, "detection",
       "marginal translation mode identification, counted in the result"),
    _d("conatus.ecs.dae:stability_dae(translation_overlap_min)", 0.99, "detection",
       "marginal translation mode identification, counted in the result"),
    _d("conatus.ecs.solutions:symmetry_breaking_check(symmetry_tol)", 1e-10, "detection", _NOTE),
    _d("conatus.ecs.solutions:floquet_multipliers(marginal_overlap_min)", 0.99, "detection",
       "marginal time/translation multipliers identified by overlap, declared and returned"),
    _d("conatus.ecs.solutions.TRIVIAL_TOL", 1e-8, "detection", _NOTE),
    _d("conatus.ecs.solutions.STEADY_TOL", 1e3, "detection",
       "an orbit whose shape change over its period (max_j min_s ‖τ_s u_j − u_0‖/‖u_0‖) is below "
       "STEADY_TOL x the accuracy of the solve is a steady state reached by the orbit search: "
       "retracted, value in the notes (relative to the orbit amplitude)"),
    _d("conatus.ecs.solutions.FULL_RESIDUAL_FACTOR", 10.0, "refusal",
       "an invariant solution is returned only if its full residual (frozen mean and symmetry "
       "rows included) is <= FULL_RESIDUAL_FACTOR x the Newton tol x scale; otherwise "
       "NewtonNotConverged"),
    _d("conatus.ecs.solutions.PERIOD_FD_REL", 1e-5, "algorithm control",
       "relative central-difference step of the period column dPhi_T/dT of the orbit Newton "
       "(the dT_rel of the 3-D shooting solver)"),
    _d("conatus.ecs.solutions.STEADY_SAMPLES", 64, "detection",
       "states of the period (evenly spaced) at which the steady-state check measures the shape "
       "change of an orbit"),
    _d("conatus.ecs.solutions.TW_SPEED_TOL", 1.0, "detection",
       "a travelling wave with |c| ||dx U|| below TW_SPEED_TOL x the Newton tol x scale is "
       "relabelled an equilibrium (c = 0 within the accuracy of the solve), value in the notes"),
    # runs and solves: detections and refusals of wrong-looking results
    _d("conatus.model.interfaces.JUMP_RTOL", 1e-6, "detection",
       "compound interval: a given whose one-sided values at an interface (Chebyshev interpolant "
       "of each piece; also its derivatives where the equation differentiates it) differ by more "
       "than this, relative to its size, is discontinuous there: the interface conditions become "
       "the continuity of the fluxes (divergence form) or the model is refused; a continuous "
       "given represented to NCC_TAIL_TOL differs by far less"),
    _d("conatus.model.interfaces.LIMIT_RTOL", 1e-10, "detection",
       "compound interval: a coefficient (any expression without unknowns) whose one-sided limits "
       "at an interface differ by more than this, relative to its size next to the interface, "
       "gives the continuity of the flux; rounding is about 1e-14 and the flux form is also right "
       "for a continuous coefficient. A refusal needs JUMP_RTOL, on two windows"),
    _d("conatus.model.interfaces.WINDOW_POINTS", 10, "algorithm control",
       "points of the window on each side of an interface where a coefficient is evaluated"),
    _d("conatus.model.interfaces.DERIVATIVE_WINDOW", 0.5, "algorithm control",
       "widest window for the derivatives of a coefficient, in lengths of the shorter piece; it is "
       "halved down to the nearest grid node"),
    _d("conatus.model.interfaces.NOISE_MARGIN", 10.0, "detection",
       "a jump of a derivative must exceed this many times the rounding error of a derivative of "
       "the window interpolant"),
    _d("conatus.model.interfaces.LIMIT_SHRINK", 1e-4, "algorithm control",
       "relative width of the second window that confirms a jump before a refusal"),
    _d("conatus.model.interfaces.LIMIT_KEPT", 0.5, "detection",
       "fraction of the difference that is left on the second window when it is a jump: a "
       "coefficient such as 1 + sqrt(max(x, 0)) closes up, and is not refused"),
    _d("conatus.model.interfaces.BESIDE_WIDTH", 1 / 32, "detection",
       "a change of a coefficient between an interface and the nearest grid node is a jump for the "
       "grid when more than LIMIT_KEPT of it happens within this fraction of that distance"),
    _d("conatus.model.interfaces.TRUNCATION_FACTOR", 10.0, "detection",
       "truncation error of grid data next to an interface, in units of the sum of the last quarter "
       "of its coefficients: a smaller difference of the two sides is not a jump (warned above "
       "NCC_TAIL_TOL)"),
    _d("conatus.model.interfaces.WINDOW_ULPS", 1e4, "algorithm control",
       "smallest width of a window, in spacings of floating-point numbers at the interface"),
    _d("conatus.model.initial_check.INITIAL_TAIL_TOL", 1e-6, "detection",
       "callable initial data whose relative spectral tail beyond the resolution (sampled on "
       "twice the grid, per axis) exceeds it are not fully resolved: InitialDataWarning once, "
       "recorded by explain() (initial(..., check=False) silences it, declared)"),
    _d("conatus.model.initial_check.INITIAL_TAIL_REFUSE", 1e-2, "refusal",
       "callable initial data whose relative tail beyond the resolution, or whose jump between "
       "the ends of a periodic axis, exceeds it are clearly wrong and refused: an aliased mode or "
       "a function not periodic on the box (initial(..., check=False) accepts them, declared)"),
    _d("conatus.timestep.integrator.RUN_TAIL_TOL", 1e-3, "detection",
       "relative spectral tail (amplitude) of an unknown along a direction, measured at each "
       "finite-state check: above it the run is under-resolved, warned once and printed by "
       "explain() (1e-4 warned on the resolved KS run L = 22, N = 32)"),
    _d("conatus.resolution.SOLVE_TAIL_TOL", 1e-4, "detection",
       "relative spectral tail (amplitude) of an unknown along a direction of a solved boundary-value "
       "problem: above it the solution is stated under-resolved, warned and printed by explain() "
       "(the small residual of a direct solve cannot show this); nothing is changed"),
    _d("conatus.resolution.SOLVE_DATA_TAIL_TOL", 1e-2, "detection",
       "relative spectral tail of the right-hand side of a Cartesian linear solve: above it the "
       "solution is stated under-resolved (a step in the data can leave a small tail on the solution "
       "and values 3 % off); nothing is changed"),
    _d("conatus.resolution.SOLVE_TAIL_MIN_MODES", 8, "detection",
       "fewer mode numbers along a direction: not judged, and explain() says so"),
    _d("conatus.resolution.SOLVE_SHORT_LAST", 1e-2, "detection",
       "on a direction with fewer than SOLVE_TAIL_MIN_MODES modes, a last coefficient above this fraction of "
       "the variation is warned (the resolution cannot be judged and the error may be large)"),
    _d("conatus.timestep.integrator.RUN_WALL_TAIL_TOL", 1e-3, "detection",
       "wall tail (conatus.ir.tails.wall_tail, amplitude: what the last coefficients can add up to at "
       "a wall) of a Chebyshev or Legendre direction whose relative tail is below RUN_TAIL_TOL: "
       "above it a wall layer is said under-resolved, warned once"),
    _d("conatus.timestep.integrator.RUN_TAIL_MIN_MODES", 3, "detection",
       "a direction whose tail window holds fewer coefficients is judged by the run-time "
       "resolution check only from RUN_TAIL_SHORT_MODES modes on"),
    _d("conatus.timestep.integrator.RUN_TAIL_SHORT_MODES", 8, "detection",
       "... on its last two modes; with fewer modes it is not judged, and explain() lists it"),
    _d("conatus.runtime.banded.OCTAVE_EDGE", 0.5**0.5, "algorithm control",
       "the edge between two octaves of the time step: the steps of an octave share the row and column factors that "
       "the checks of the implicit solves read"),
    _d("conatus.runtime.banded.SPREAD_LIMIT", 3.0, "algorithm control",
       "decades beyond a factor N between the sizes of the equations of a group (least over the time step) from which its "
       "factorisations are probed: unknowns in units far apart, or lengths far apart; explain(full=True) says so"),
    _d("conatus.runtime.banded.PROBE_LIMIT", 1e-8, "algorithm control",
       "error of a probe of such a group from which row pivoting over the whole system is tried; the elimination of smaller "
       "probe error is kept"),
    _d("conatus.runtime.banded.PROBE_WARNED", 1e-7, "detection",
       "error of a probe of such a group, with the elimination kept, from which the user is warned"),
    _d("conatus.timestep.integrator.WHOLE_STEPS_TOL", 1e-9, "refusal",
       "one rule for a horizon that must be a whole number of steps (run(until=), the watch's dt "
       "setter, flowmap(T), shell Floquet, pipe orbits, edge tracking): |T/dt - round| <= it x "
       "max(1, T/dt), refused otherwise with the nearest whole choice"),
    _d("conatus.timestep.integrator.RUN_TAIL_FLOOR", 1e-12, "detection",
       "an unknown whose largest coefficient is below this fraction of an unknown its equation holds, in the "
       "units of the equations, is round-off and not judged by the run-time resolution check (explain() names it)"),
    _d("conatus.timestep.integrator.RUN_SOLVE_ROUNDING", 10.0, "detection",
       "an unknown at most this x the number of steps x what one implicit solve leaves in it by rounding (measured in the run, from the "
       "unknowns whose equations hold it) is round-off and not judged by the run-time resolution check (explain() names it)"),
    _d("conatus.solvers.nlbvp.NEWTON_DRIFT_SLACK", 0.1, "detection",
       "a Newton step at least 1 - this times the one ceil(1 / damping) iterations before does "
       "not shrink; two such steps past tol with a residual that stopped decreasing are a drift "
       "along a near-free mode (NewtonSolver, PeriodicNewtonSolver)"),
    _d("conatus.solvers.nlbvp.NEWTON_TRUNCATION_MOVE", 3e-3, "detection",
       "a converged NewtonSolver state whose tau terms (what the truncated equations leave out) "
       "could move it by more than this many times the size of the unknowns, along the direction the "
       "equations determine least, warns that its position may come from the guess"),
    _d("conatus.solvers.nlbvp.NEWTON_TRIVIAL_FRACTION", 1e-8, "detection",
       "a converged NewtonSolver solution whose nonlinear unknowns end below this fraction of "
       "the guess is flagged trivial=True (the trivial state u = 0), noted in explain()"),
    # data-driven
    _d("conatus.datadriven.spod.RANK_RTOL", 10.0, "refusal",
       "numerical rank of the SPOD cross-spectral density at a frequency (eigenvalues above it x "
       "max(n, N_b) x eps x λ_1(f)); nmodes above the smallest rank is refused"),
    _d("conatus.datadriven.norms.HERMITIAN_TOL", 1e-13, "refusal", _CHECK),
    _d("conatus.datadriven.dmd.RANK_NOTE_RTOL", 1e-12, "detection", _NOTE),
    _d("conatus.datadriven.dmd.ZERO_EIGENVALUE_TOL", 1e-14, "refusal",
       "DMD eigenvalue |μ| below it: the exact modes Y G / μ are undefined, refused with the count"),
    _d("conatus.datadriven.dmd.TIMES_UNIFORM_RTOL", 1e-9, "refusal",
       "exact DMD with times=: every step within it (relative) of dt, else refused (exact DMD "
       "fits one map over a fixed step; non-uniform times need method='optimized')"),
    _d("conatus.datadriven.dmd.STATIONARITY_TOL", 1e-6, "refusal",
       "optimized DMD: |J^T r| / |Z|^2 at the end of the variable projection (rates in units of "
       "the time span, data of order 1); above it the stop is not a stationary point and is "
       "refused"),
    # verification report (pass thresholds, printed beside each measured value)
    _d("conatus.verify.report.RECONSTRUCTION_TOL", 1e-10, "check", _VERIFY),
    _d("conatus.verify.report.RESIDUAL_TOL", 1e-12, "check", _VERIFY),
    _d("conatus.verify.report.TAIL_TOL", 1e-8, "check", _VERIFY),
    _d("conatus.verify.report.TAYLOR_TOL", 1e-5, "check", _VERIFY),
    _d("conatus.verify.report.CRITICAL_GROWTH_TOL", 1e-10, "check", _VERIFY),
    # time stepping
    _d("conatus.timestep.control.DT_FACTOR_MIN", 0.2, "limiter",
       "adaptive step: smallest change factor per step (EmbeddedError.explain() prints it)"),
    _d("conatus.timestep.control.DT_FACTOR_MAX", 2.0, "limiter",
       "adaptive step: largest change factor per step (EmbeddedError.explain() prints it)"),
    _d("conatus.timestep.control.NOISE_FACTOR", 10.0, "detection",
       "adaptive step: an unknown whose value and step/companion difference are both within this x the "
       "rounding of the step is rounding and does not set dt (said by a CorrectnessWarning); that rounding "
       "is measured, by taking the companion again from the state moved by its own rounding, ..."),
    _d("conatus.timestep.control.NOISE_SHARE", 1.0, "detection",
       "... a difference within this x that rounding is accepted above tol, for that unknown alone, and "
       "said by a CorrectnessWarning, ..."),
    _d("conatus.timestep.control.SHARE_FROM", 10.0, "detection",
       "... at once above this x tol, else after one more attempt at a smaller dt, ..."),
    _d("conatus.timestep.control.SHARE_HELD", 3.0, "detection",
       "... and within this x that rounding once it is held and said, until it meets tol again, ..."),
    _d("conatus.timestep.control.GAUGE_FACTOR", 1000.0, "detection",
       "... the same for the constant of a gauge, silent (its rounding is made by the solve of the step, "
       "which is taken again too), ..."),
    _d("conatus.timestep.control.NOISE_ULPS", 2.0, "detection",
       "... each coefficient by this x eps of the largest one of its unknown, with a random sign, ..."),
    _d("conatus.timestep.control.NOISE_SAMPLES", 3, "detection",
       "... at most this number of times"),
    _d("conatus.timestep.control.STALL_WIDE", 1e4, "detection",
       "... a larger difference, within GAUGE_FACTOR x that rounding, is taken for a floor "
       "only when a dt smaller by this factor did not lower it"),
    _d("conatus.timestep.control.FLOOR_OVER", 0.1, "detection",
       "... an unknown held to its rounding is held to tol alone again below this x tol"),
    _d("conatus.timestep.control.NOISE_LOST", 0.1, "detection",
       "... a step whose measured rounding is above this x the largest variation of an unknown that has "
       "met tol, and above sqrt(eps) of its size, is refused (ConvergenceError: dt too small), ..."),
    _d("conatus.timestep.control.NOISE_GROWS", 1.4, "detection",
       "... when that rounding is at least this x larger with dt halved (else another unknown feeds it)"),
    _d("conatus.timestep.control.NOISE_ESTIMATE", 1e-3, "detection",
       "... the same for an estimate without adapt, looked at above this value"),
    _d("conatus.timestep.control.MEAN_HELD_FACTOR", 10.0, "detection",
       "adaptive step: the uniform part of an unknown's step error is judged on its offset; when the "
       "estimate exceeds this x tol x the motion of the spatial mean since the start, steps are "
       "measured (redone in two halves), and an error above tol x the motion is said by a "
       "CorrectnessWarning (dt is not changed)"),
    _d("conatus.timestep.control.MEAN_TURN", 0.1, "detection",
       "... once the mean has turned twice; a turn: back by this fraction of its range"),
    _d("conatus.timestep.control.MEAN_OUTGROWN", 3.0, "detection",
       "... the turns count from zero again when the range grows by this factor after one"),
    _d("conatus.timestep.control.MEAN_AGAIN", 2.0, "detection",
       "... a step is measured when the companion's estimate has grown by this factor"),
    _d("conatus.timestep.control.MEAN_SPACING", 1.5, "detection",
       "... or when the number of steps since the turn has grown by this factor"),
    _d("conatus.timestep.control.MEAN_NOISE", 1e4, "detection",
       "... an error below this x eps x the offset may be the offset's rounding: not judged, or"),
    _d("conatus.timestep.control.MEAN_SAMPLES", 3, "detection",
       "... counted, for a measured one, when that many steps or more, together, ..."),
    _d("conatus.timestep.control.MEAN_FALL", 4.0, "detection",
       "... have an error this many times the one of half a step (rounding: about 1)"),
    # bifurcation and manifolds
    _d("conatus.bifurcation.system.MASS_PROBE", 1e15, "refusal",
       "ir_system samples the mass matrix at p0 x and p0 / this value; a change beyond rounding is a "
       "parameter-dependent mass (refused), and evaluation outside this range is refused"),
    _d("conatus.bifurcation.normal_form:normal_form(kernel_tol)", 1e-8, "detection",
       "kernel of the Jacobian at the bifurcation point; its singular values are in the result"),
    _d("conatus.bifurcation.orbits.MARGINAL_MULTIPLIER_TOL", 1e-6, "detection",
       "orbit stability count: nontrivial |μ| > 1 + tol is unstable, ||μ| - 1| <= tol near-marginal "
       "(stored per point and listed by explain(), never counted); the multipliers are returned"),
    _d("conatus.bifurcation.codim2.L1_KERNEL_TOL", 1e-6, "detection",
       "kernel tolerance of the first Lyapunov coefficient along a Hopf curve (diagnostic column)"),
    _d("conatus.bifurcation.codim2.HOPF_PAIR_TOL", 1e-6, "refusal",
       "a point of a Hopf curve is kept only when the eigenvalues of J (QZ, independent of the "
       "augmented system) hold ±iω, ω = √κ, within it x max(1, |λ|max); κ <= 0 ends the curve"),
    _d("conatus.bifurcation.codim2.BT_KAPPA_TOL", 1e-6, "detection",
       "a zero-Hopf test zero with |ω²| below it x ω0² (ω0: the Hopf frequency at the start of "
       "the curve) is reported as the Bogdanov–Takens point, not a fold–Hopf point (the event "
       "keeps κ = ω²)"),
    _d("conatus.bifurcation.driver.LOCATION_REL", 1e-6, "acceptance",
       "a factor event is converged only when its zero is located within this fraction of the "
       "step from the accuracy of the critical factor (Factors.floor / its rate of change over the "
       "step); beyond it the event is reported unresolved with that uncertainty (GP3, 0.5.1)"),
    _d("conatus.bifurcation.orbits.TRIVIAL_SEPARATION", 10.0, "detection",
       "the trivial Floquet multiplier is identified at a point only when the multiplier closest "
       "to 1 is closer by this factor than every other one above rounding; otherwise a branch "
       "point of cycles not explained by a multiplier outside that radius is unresolved "
       "(status 'trivial multiplier not identified')"),
    _d("conatus.bifurcation.driver.POLISH_DROP", 10.0, "acceptance",
       "corrector polish (periodic orbits, up to 2 steps): after the scaled criterion a further "
       "Newton step is kept only when it lowers the scaled residual by this factor and is shorter "
       "than the previous Newton step; no absolute floor"),
    _d("conatus.bifurcation.orbits.ORBIT_COLLAPSE_REL", 1e-6, "acceptance",
       "a corrected orbit whose amplitude (max over the period of |u_i - mean u_i| in each "
       "variable's own units) is below this fraction of the largest amplitude on its curve is "
       "refused as 'collapsed onto an equilibrium' (step halved; the curve stops with that status "
       "at ds_min), never converged"),
    _d("conatus.bifurcation.orbits.TRIVIAL_LOST", 0.5, "acceptance",
       "a corrected orbit whose Floquet multiplier closest to 1 is farther than this from 1 (and "
       "than the rounding of the multipliers) is refused as 'trivial multiplier lost'"),
    _d("conatus.bifurcation.orbits.RESOLVED_REL", 1e-8, "detection",
       "orbit multipliers below it x max(1, |μ|max) are unresolved by the collocation product: "
       "counted and left out of the stability tests (explain() prints the count)"),
    _d("conatus.bifurcation.branching.KERNEL_SWITCH_TOL", 1e-3, "detection",
       "choice of the kernel basis vector giving φ ⟂ t0 at a branch point (the second when the "
       "first projects below it); fixes the sign of φ, hence the sense of direction=+1 (a "
       "convention of the SVD's kernel orientation: any value far from round-off and from 1 "
       "gives the same φ up to that sign; the other branch is direction=-1)"),
    _d("conatus.bifurcation.branching.ABE_ZERO_TOL", 1e-12, "detection",
       "c22 of the algebraic branching equation treated as zero (root α = 0); c is in Curve.switch"),
    _d("conatus.bifurcation.branching.TRANSCRITICAL_TOL", 1e-8, "detection", _NOTE),
    _d("conatus.bifurcation.branching.INVARIANT_TOL", 1e-9, "detection",
       "branch point on an S-invariant branch (symmetry-breaking pitchfork note)"),
    _d("conatus.bifurcation.branching.PARITY_TOL", 1e-7, "refusal",
       "kernel neither S-symmetric nor S-antisymmetric at a branch point: SymmetryError"),
    _d("conatus.bifurcation.normal_form.PARITY_TOL", 1e-8, "refusal",
       "kernel neither S-symmetric nor S-antisymmetric in normal_form: SymmetryError"),
    _d("conatus.manifolds.ecs_system:ecs_system(degree_tol)", 1e-8, "refusal", _CHECK),
    _d("conatus.manifolds.parametrization:unstable_manifold(degree_tol)", 1e-8, "refusal", _CHECK),
    _d("conatus.manifolds.parametrization:unstable_manifold(resonance_tol)", 1e-10, "refusal", _CHECK),
    _d("conatus.manifolds.parametrization:unstable_manifold(independence_tol)", 1e-6, "refusal",
       "eigenvectors of the kept unstable eigenvalues with smallest over largest singular value of "
       "their real basis (unit columns) at or below it are dependent (a Jordan block or near it): "
       "UnsupportedError with the measured value; 100 times the sqrt(eps) at which an exact Jordan "
       "block perturbed by rounding splits"),
    _d("conatus.manifolds._spectral.PAIR_TOL", 1e-8, "detection",
       "a complex unstable eigenvalue's conjugate partner is matched within this fraction of its "
       "modulus (real QZ returns exact pairs); no match is a ConvergenceError"),
    _d("conatus.manifolds.snaking:restrict_system(invariance_tol)", 1e-12, "refusal", _CHECK),
    _d("conatus.manifolds.connections:find_connection(max_iterations)", 50, "iteration cap", _CAP),
    # algorithm controls: how fast, never how accurate (the residual is tested
    # against the required tol and returned)
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(max_iterations)", 40, "iteration cap",
       _CAP + " (NewtonNotConverged, with the stagnation diagnosis)"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(gmres_rtol)", 1e-3, "algorithm control",
       "inexact-Newton forcing term: relative GMRES tolerance of each Newton step (the Newton "
       "residual is tested against the required tol)"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(gmres_max_iterations)", 60,
       "algorithm control",
       "Krylov budget of each Newton step (a short step is hooked or retried, never accepted "
       "unless the residual decreases)"),
    _d("conatus.bifurcation.equilibria:newton_equilibrium(max_iterations)", 50, "iteration cap",
       _CAP),
    # budgets with declared defaults (rule the accuracy stays required)
    _d("conatus.io.checkpoint.CHECKPOINT_KEEP", 2, "storage count",
       "periodic checkpoints kept by sim.checkpoints / cn.io.CheckpointSeries (keep=): the latest "
       "and the one before it; changes no result"),
    _d("conatus.chaos.poincare.SECTION_MAX_ITERATIONS", 50, "iteration cap",
       "regula-falsi location of one section crossing (g_tol required); a crossing not located "
       "within it is refused (ConvergenceError)",
       ("conatus.chaos.poincare:poincare_section(max_iterations)",)),
    _d("conatus.floquet.roots.SECANT_MAX_ITERATIONS", 50, "iteration cap",
       "determinant secant of the Floquet root searches (tol required); a search ending on the "
       "cap raises ConvergenceError with the last iterate (allow_unconverged=True returns it "
       "flagged converged=False), never a converged status",
       ("conatus.floquet.hill_general:secant_root(max_iterations)")),
    _d("conatus.floquet.roots.SECANT_STALL_STEPS", 6, "iteration cap",
       "find_root (Hill, cascade): the secant stops when its step has not halved for this many "
       "consecutive iterations, reported as a stall (not converged), never as convergence"),
    _d("conatus.floquet.roots.WINDING_POINTS_PER_DEGREE", 4, "refusal",
       "HillBlocks.winding: initial points of the circle walk per unit of the degree of det M "
       "(Hill operators linear in the exponent), so that a cluster of zeros near the centre "
       "cannot alias; a second walk from other points must agree, else ConvergenceError"),
    _d("conatus.floquet.roots.WINDING_DEGREE_POINTS_MAX", 4096, "iteration cap",
       "cap on the initial points set from the degree in HillBlocks.winding (evaluations of "
       "det M); above it the requested points, the cross-check walk and the degree bound remain"),
    _d("conatus._constraints.CONSTRAINT_RANK_TOL", 1e-10, "rank", _RANK),
    _d("conatus._constraints.CONSTRAINT_ROUNDING", 1e-13, "refusal",
       "a singular value between it and the rank tolerance is refused (RankError), with its value"),
    _d("conatus.solvers.nlbvp.NEWTON_MAX_ITERATIONS", 50, "iteration cap",
       "Newton iterations of a boundary-value solve (tol required); reaching it raises "
       "NewtonNotConverged with the residual of every iterate",
       ("conatus.solvers.nlbvp:NewtonSolver.__init__(max_iterations)",
        "conatus.solvers.periodic:PeriodicNewtonSolver.__init__(max_iterations)")),
    # contour methods (conatus.contour)
    _d("conatus.contour.beyn.RESIDUAL_TOL", 1e-13, "refusal",
       "acceptance of every root of beyn() and of m.eigenvalues(region=): residual "
       "||T(z) v|| / (s(z) ||v||) at most this (s(z) per operator: BeynResult.residual_definition), "
       "else the root is not returned (and the call is refused if the accepted roots do not add "
       "up to the count)",
       ("conatus.contour.beyn:beyn(residual_tol)",
        "conatus.contour.evp:region_eigenvalues(residual_tol)")),
    _d("conatus.contour.beyn.POLISH_MAX_ITERATIONS", 20, "iteration cap",
       "nonlinear inverse iterations of one Ritz value; the residual of every root is checked "
       "against residual_tol whatever the number of iterations",
       ("conatus.contour.beyn:beyn(polish_max_iterations)",)),
])

_ALG = "algorithm control: changes the path or the speed, not the accuracy target"

#: Declared defaults of algorithm controls whose names are not tolerance-like:
#: trust radii, step growth, budgets, FD step rule, DMD amplitudes, finite-state cadence.
ALGORITHM_DEFAULTS: dict[str, Declared] = dict([
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(delta0)", 1.0, "algorithm control",
       "initial trust radius of the hookstep, in the norm of the unknowns (radii='absolute') or "
       "as a fraction of ‖z0‖ (radii='relative'); the radii used are in the result's explain()"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(delta_min)", 1e-10, "algorithm control",
       "smallest trust radius (read as delta0); no decrease there raises NewtonNotConverged"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(delta_max)", 10.0, "algorithm control",
       "largest trust radius (read as delta0)"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(radii)", "absolute", "algorithm control",
       "how the trust radii are read: 'absolute' (v0.1 meaning, unchanged results) or 'relative' "
       "to the norm of the starting unknowns (the absolute defaults "
       "suit states of norm O(1) only)"),
    _d("conatus.ecs.newton.HOOKSTEP_NORM_MIN", 1e-2, "detection",
       "default absolute radii on a start of norm ‖z0‖ below it: TrustRadiusWarning (pass "
       "radii='relative' or explicit radii; nothing is changed)"),
    _d("conatus.ecs.newton.HOOKSTEP_NORM_MAX", 1e2, "detection",
       "default absolute radii on a start of norm ‖z0‖ above it: TrustRadiusWarning"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(rho_bad)", 0.1, "algorithm control",
       "actual/predicted decrease below it: the trust radius is halved and the step retried"),
    _d("conatus.ecs.newton:NewtonKrylovHookstep.__init__(rho_good)", 0.75, "algorithm control",
       "actual/predicted decrease above it after a hook: the trust radius doubles"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(adapt)", 1.3, "algorithm control",
       "arclength step growth factor after a fast corrector (halved on failure)"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(fast_iterations)", 3,
       "algorithm control", "corrector iterations counted as fast (the step then grows)"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(max_newton)", 12,
       "iteration cap", "corrector budget: a failure halves the step, never accepts the point"),
    _d("conatus.continuation.core:ContinuationSettings.__init__(dp_fd)", "auto",
       "algorithm control", "central finite-difference step of G_p: eps^(1/3) max(1, |p|) "
       "(FD_STEP_REL), the balance of truncation and rounding; an analytic G_p is used when given"),
    _d("conatus.continuation.krylov:KrylovContinuationSettings.__init__(adapt)", 1.3,
       "algorithm control", "arclength step growth factor"),
    _d("conatus.continuation.krylov:KrylovContinuationSettings.__init__(fast_iterations)", 3,
       "algorithm control", "corrector iterations counted as fast"),
    _d("conatus.continuation.krylov:KrylovContinuationSettings.__init__(p_weight)", 1.0,
       "algorithm control", "weight of the parameter in the arclength norm"),
    _d("conatus.continuation.krylov:KrylovContinuationSettings.__init__(fold_refinements)", 3,
       "algorithm control", "step refinements around a detected fold"),
    _d("conatus.continuation.krylov:KrylovContinuationSettings.__init__(fold_refine_factor)", 4.0,
       "algorithm control", "step division per fold refinement"),
    _d("conatus.datadriven.dmd:dmd(amplitudes)", "first", "algorithm control",
       "least-squares fit of the amplitudes to the first snapshot (Schmid 2010); the modes and "
       "eigenvalues do not depend on it; 'optimal' fits every snapshot"),
    _d("conatus.solvers.evp_modes.NORMALIZATION_ZERO_REL", 1e-10, "detection",
       "res.mode(i): an unknown whose largest |coefficient| is below this fraction of the "
       "eigenvector's is zero for the normalisation (round-off is never scaled to 1)"),
    _d("conatus.solvers.nlbvp:NewtonSolver.__init__(damping)", 1.0, "algorithm control",
       "Newton step factor of a boundary-value solve: the full step; a smaller "
       "one only changes the path to the required tol"),
    _d("conatus.solvers.periodic:PeriodicNewtonSolver.__init__(damping)", 1.0,
       "algorithm control", "as NewtonSolver"),
    _d("conatus.nonmodal.energy:max_growth(n_scan)", 64, "algorithm control",
       "points of the uniform scan bracketing the maximum of G(t) before bounded Brent to the "
       "required xtol (MAX_GROWTH_N_SCAN); a narrow peak needs more, stated with n_scan="),
    _d("conatus.nonmodal.pseudospectra.ENERGY_BOUND_TOL", 1e-6, "detection",
       "G(t) of a tau generator above exp(2 omega t) (omega: Galerkin numerical abscissa) by more "
       "than this relative excess is warned (CorrectnessWarning): the energy method forbids it "
       ""),
    _d("conatus.nonmodal.galerkin.MULTIPLIER_LEAK", 1e-8, "refusal",
       "Galerkin generator: relative work of the multipliers (pressure) on the admissible states "
       "above which the generator is refused (UnsupportedError): the multiplier would act on the "
       "projected dynamics"),
    _d("conatus.nonmodal.galerkin.QUADRATURE_TOL", 1e-13, "convergence",
       "Galerkin generator with non-polynomial coefficients: the Gauss-Legendre node count is "
       "doubled until the weak form changes by less than this (relative)"),
    _d("conatus.nonmodal.galerkin.QUADRATURE_MAX", 8192, "iteration cap",
       "Galerkin generator: most Gauss-Legendre nodes tried for non-polynomial coefficients; "
       "beyond, ConvergenceError"),
    _d("conatus.nonmodal.galerkin.RANK_GAP", 1e3, "refusal",
       "Galerkin generator: smallest ratio between the singular values kept and dropped of the "
       "constraint rows (each row scaled to its largest entry, energy coordinates); below it the "
       "rank of the constraints is not clear and the generator is refused"),
    _d("conatus.ecs.solutions:equilibrium_eigenvalues(dense_max)", 2000, "algorithm control",
       "dense QZ up to this active size (every eigenvalue, marginal ones included), ARPACK at "
       "the required arnoldi_tol above it"),
    _d("conatus.ecs.solutions:floquet_multipliers(dense_max)", 2000, "algorithm control",
       "as equilibrium_eigenvalues"),
    _d("conatus.ecs.solutions:symmetry_breaking_check(dense_max)", 2000, "algorithm control",
       "largest size of this dense-only check; above it the check is refused"),
    _d("conatus.timestep.integrator.FINITE_CHECK_EVERY", 100, "detection",
       "finite-state check of the time steppers every 100 steps, at the end of each run call and "
       "before each write (check_finite=False turns it off); NaN/inf raises NumericalError"),
    _d("conatus.solvers.parametric.OVER_EDGE_FRACTION", 1e-6, "detection",
       "critical(over=): a minimum of the neutral value within this fraction of the width of the "
       "over interval from one of its ends, or within the bounded minimizer's own tolerance "
       "3 (xtol max|end| + sqrt(eps) |end|) if larger, is at the edge (a constrained minimum): "
       "CorrectnessWarning, and the CriticalPoint's repr and explain() say it"),
    _d("conatus.solvers.parametric.OVER_SCAN_POINTS", 9, "detection",
       "critical(over=): the neutral value is computed at this many equally spaced points of the "
       "over interval (ends included, the least stable mode selected afresh at each); every "
       "local minimum of the scan is refined by bounded Brent and the smallest refined value is "
       "returned; a minimum narrower than the scan spacing is not seen (said in the log)"),
    _d("conatus.solvers.parametric.BRACKET_SCAN_POINTS", 8, "detection",
       "critical(): when the growth of the least stable admissible mode has the same sign at both "
       "ends of the bracket (refused), this many interior points are scanned (geometric for a "
       "positive bracket wider than a factor 4) to name the sub-brackets holding neutral points"),
    # contour methods (conatus.contour)
    _d("conatus.contour.count.PHASE_STEP_MAX", math.pi / 4, "detection",
       "principal-increment bound of the argument-principle walk: a step (and each of its halves) "
       "is accepted only when det T turns by at most pi/4 over it and log det T is resolved by it; "
       "else it is bisected (count(phase_step=))"),
    _d("conatus.contour.count.INITIAL_POINTS", 16, "algorithm control",
       "points per edge of the box before any refinement of the walk (count(initial_points=))"),
    _d("conatus.contour.count.MAX_EVALUATIONS", 20000, "iteration cap",
       "determinant evaluations of one walk; reaching it refuses the count with the place where "
       "the walk stalled (an eigenvalue on the boundary, a discontinuous determinant)"),
    _d("conatus.contour.beyn.CLUSTER_RADII", (1e-6, 1e-4, 1e-2, 1e-1), "detection",
       "linkage radii (fractions of the box half-diagonal) tried in turn to group Beyn's polished "
       "roots: 1e-6 merges duplicates and a double root split by rounding (~ sqrt(eps)), the "
       "larger radii a defective eigenvalue of order m split on a circle of radius ~ eps^(1/m). "
       "Every group, a single root included, is counted by the argument principle on its own "
       "square; a grouping is accepted only when every count is >= 1 and they add up to Z, "
       "else the round fails (never a root reported without its own count)"),
    _d("conatus.contour.beyn.SAME_OPERATOR_TOL", 1e-8, "refusal",
       "beyn(counted=...): det T at the boundary points the count recorded must agree with the "
       "counted operator's (unit phase absolute, log modulus relative) to it, else the count is "
       "of another operator and refused"),
    _d("conatus.contour.beyn.SEPARATION_ROUNDING", 1e3, "detection",
       "Beyn's close roots are separated on squares of their own; a square below this x eps x "
       "max(box radius, largest |root|) is not tried (det T is rounding noise there), the "
       "group stays a cluster"),
    _d("conatus.contour.beyn.QUADRATURE_POINTS", 32, "algorithm control",
       "Gauss-Legendre nodes per edge for Beyn's moments, doubled at each new round"),
    _d("conatus.contour.beyn.BEYN_MARGIN", 2, "algorithm control",
       "probe columns x moments of Beyn's method above the count Z (doubled at each new round)"),
    _d("conatus.contour.beyn.BEYN_MAX_ROUNDS", 3, "iteration cap",
       "rounds of moments on one box (more nodes, columns and moments each) before it is cut"),
    _d("conatus.contour.beyn.BEYN_MAX_SPLITS", 3, "iteration cap",
       "levels of cuts of a box whose rounds did not account for its count (each half counted, the "
       "counts adding up, and solved) before beyn() is refused"),
    _d("conatus.contour.operators.DERIVATIVE_STEP", 6e-6, "algorithm control",
       "relative step of the central difference for T'(z) of a callable given without its "
       "derivative: used by the polish only (convergence rate), not by the acceptance test"),
])


#: Internal deciding literals (float literals inside the library's comparisons, G4): a second
#: table, by meaning, with the functions that use each value (``conatus._tolerances_internal``;
#: the development test suite). Not part of ``__all__``.


def ncc_floor_text(plan: Any, residual: float | None = None) -> str | None:
    """The accuracy floor that the coefficients of ``plan`` set on a result (P4.4), or None when every coefficient is exact or at rounding level.

    Why NCC_TAIL_TOL = 1e-8 coexists with residuals of 1e-12: a residual measures how well the
    *discrete* problem is solved, with the coefficients as represented (the truncated Chebyshev
    series of each NCC); the NCC tail bounds how well that representation matches the given
    coefficient. The answer of the continuous problem is therefore known to about the larger of the
    two (times the conditioning of the problem, not estimated here), never to the residual alone.
    1e-8 is the level at which the coefficients of the suite are either clearly resolved
    (1e-10..4e-9) or clearly not (1e-7..1e-1); a result that needs more digits declares
    ``ncc_tail_tol=`` smaller and a resolution that reaches it."""
    reps = getattr(plan, "ncc_reports", None) or {}
    # one protocol for every NCC report class: floor_tails() -> [(tail, name)]; the
    # compound, mapped-metric and polynomial reports had no .tail and explain() raised
    # AttributeError
    at_rounding = getattr(plan, "_ncc_at_rounding", lambda key, report: False)
    tails = [t for key, r in reps.items() for t in [r.floor_tails()] if t and not at_rounding(key, r)]
    tails = [x for t in tails for x in t]
    if not tails:
        return None
    t, name = max(tails)
    res = f"the residual {residual:.1e} measures the discrete problem; " if residual is not None else ""
    return (f"accuracy floor: {res}the coefficients are represented to a relative {t:.1e} "
            f"(largest NCC tail, {name}; refused above NCC_TAIL_TOL = {NCC_TAIL_TOL:g} unless "
            "declared): digits of the continuous problem beyond about that level are not claimed")


def explain() -> str:
    """The rule and the table of declared defaults (required tolerances have no default)."""
    lines = ["Tolerances (v0.1 rule): stopping, filtering and time-step tolerances are REQUIRED (an "
             "OptionError says what to write); the declared defaults below only detect, refuse, "
             "cap iterations, or stop at the attainable floor with the residual returned:"]
    for d in DECLARED.values():
        lines.append(f"  {d.where} = {_fmt(d.value)}  [{d.role}] {d.why}")
    lines.append("Algorithm controls (they default and are declared; accuracy "
                 "tolerances are required):")
    for d in ALGORITHM_DEFAULTS.values():
        lines.append(f"  {d.where} = {_fmt(d.value)}  [{d.role}] {d.why}")
    return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, tuple):
        return "(" + ", ".join(_fmt(x) for x in v) + ")"
    return repr(v) if isinstance(v, str) else f"{v:g}"
