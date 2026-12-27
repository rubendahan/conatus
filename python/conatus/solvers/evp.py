"""Generalized eigenvalue problems on a discretization plan.

Convention (``conatus.ir.problem.EVP``): the eigenvalue sigma appears in the LHS,

    (L + sigma M) x = 0        i.e.   -L x = sigma M x,

group by group. Every mode carries its relative backward residual
``||(L + sigma M) x|| / ((||L|| + |sigma| ||M||) ||x||)``. Nothing is dropped
silently: infinite eigenvalues (M singular on tau and boundary rows) are
counted, and spurious finite modes of the tau method (Gardner et al. 1989 for
Orr–Sommerfeld) are only removed by an explicit resolution-drift test
(Boyd 2001), whose outcome is part of the result.
"""
from __future__ import annotations

import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .._deprecation import renames
from .._kernels.arnoldi import nearest_first, start_vector
from .._kernels.pencil import (INF_TOL, backward_residual, balance_base, balance_factors, balance_pencil,
                               decoupled_parts, eigen_scale, finite_split, norm1, pencil_groups,
                               qz_pairs, qz_parts, refine_pairs, row_residual, undecided,
                               unit_column_factors, unsettled_mass_rows)
from ..tolerances import REQUIRED, require

__all__ = ["EVPResult", "solve_dense", "solve_sparse", "drift_filter", "sensitivity",
           "matrix_derivative", "biorthogonality", "check_drift_tol", "cluster_sensitivity",
           "eigen_scale", "balance_pencil", "pencil_groups", "drift_floors",
           "unit_column_factors"]

# The balanced pencil, QZ, the finite/infinite split and the residuals live in
# conatus._kernels.pencil (one implementation for every dense solve). The names below were defined
# in this module before; they stay importable from here for one release.
from .._kernels.pencil import BALANCE_FREE, COLUMN_FREE, SPLIT_SPAN  # noqa: E402,F401
from .._kernels.pencil import JORDAN_GAP, UNIT_FLOOR, UNIT_FLOOR_MIN_ROWS  # noqa: E402,F401
from .._kernels.pencil import PENCIL_SHIFTS, REFINE_BASIN, REFINE_MAX  # noqa: E402,F401
from .._kernels.pencil import REFINE_RESIDUAL, REFINE_STEPS, _jordan_pairs  # noqa: E402,F401
from .._kernels.pencil import numerically_singular_pencil, pencil_sigma_ratio  # noqa: E402,F401
from .._kernels.pencil import refuse_singular_pencil  # noqa: E402,F401

_norm1, _residuals, _row_residuals = norm1, backward_residual, row_residual
_finite_eigenvalues, _refine_pairs = finite_split, refine_pairs
_qz, _qz_parts, _decoupled_parts = qz_pairs, qz_parts, decoupled_parts

# ARPACK stopping tolerance of shift-invert (declared default): 0 = machine precision, the
# strictest; every returned mode carries its residual (conatus.tolerances.DECLARED).
ARNOLDI_TOL = 0.0
#: Shift-invert with a target on an eigenvalue (to SHIFT_GUARD of max(|target|, eigen_scale)): the
#: Arnoldi shift is moved by that distance in the direction SHIFT_GUARD_DIRECTION (off the real
#: axis, so a real spectrum is not hit again). sqrt(eps): far enough for max|nu| to stay below
#: 1/(sqrt(eps) unit), near enough that the requested modes are still the nearest.
SHIFT_GUARD = 1e-5
SHIFT_GUARD_DIRECTION = complex(0.6, 0.8)
DRIFT_WHY = ("the drift tolerance decides which modes are kept: a mode is returned only if it "
             "reappears at the finer resolution within it (relative to |sigma|, or to its "
             "distance from the common shift of a shift-dominated spectrum when that is smaller, "
             "floored at DRIFT_FLOOR times the scale of its nearest finer eigenvalues); 1e-6 "
             "keeps resolved modes and removes spurious tau modes in the usual cases, a tighter "
             "value also removes marginally resolved physical modes")


#: Floor of the drift ratio, as a fraction of the median |sigma| of the finer spectrum (audit
#: invariance). The ratio was |dsigma| / max(|sigma|, 1): the 1 is in the unit of the
#: eigenvalue, so the same modes written in another time unit (sigma / 1e4) were judged on an
#: absolute drift and 9 under-resolved Orr-Sommerfeld modes passed instead of 1. The median of
#: the finer spectrum is in the unit of sigma (a handful of spurious modes do not move it); a mode
#: below DRIFT_FLOOR of it is "near zero" for this spectrum and its drift is measured against
#: that floor (a neutral mode computed as rounding noise at both resolutions stays kept).
DRIFT_FLOOR = 1e-3
#: A spectrum is shift-dominated along its real (or imaginary) axis when the median of the real
#: (imaginary) parts of the finer spectrum is farther from 0 than DRIFT_SHIFT_FACTOR times their
#: median absolute deviation: every eigenvalue then carries a common shift (a Doppler shift
#: -i k U0 from a mean flow U0, a constant term a u giving -a), and the drift is measured from that
#: centre, not from 0 (P1b: with U = U0 + tanh(z / 0.05), |sigma| ~ k U0 diluted the drift
#: of the damping rates and at U0 = 1e8 modes 0.7 % off were kept). A spectrum spread over its
#: axis (Rayleigh-Benard, Orr-Sommerfeld at U0 = 0) is not shifted: centre 0, the former ratio.
DRIFT_SHIFT_FACTOR = 10.0
#: With a centre c, the reference of the drift is at least DRIFT_SHIFT_ROUNDING |c|: the eigenvalues
#: are computed with a shift of |c| in the pencil and carry rounding errors of eps |c| times the
#: conditioning of the pencil; a distance below this fraction of the shift is that rounding, not a
#: drift. A floor tied to the size of the shift, never an absolute 1.
DRIFT_SHIFT_ROUNDING = 1e-8


def drift_centre(hi: np.ndarray) -> complex:
    """The common shift of the finer spectrum ``hi`` (0 when it has none): along each axis (real,
    imaginary) the median of the finite parts when it is farther from 0 than
    ``DRIFT_SHIFT_FACTOR`` times their median absolute deviation, else 0. Adding a constant to
    every eigenvalue moves the centre by that constant once it dominates the spread."""
    v = np.asarray(hi, dtype=complex).ravel()
    v = v[np.isfinite(v)]
    if v.size < 3:
        return 0j
    out = []
    for part in (v.real, v.imag):
        med = float(np.median(part))
        mad = float(np.median(np.abs(part - med)))
        out.append(med if abs(med) > DRIFT_SHIFT_FACTOR * mad else 0.0)
    return complex(out[0], out[1])


#: Number of eigenvalues of the finer spectrum, nearest the mode, whose scale sets the floor of
#: its drift ratio (GPT numerical review GL3: the median of the whole finer spectrum let an
#: unrelated stable field at -1e8 raise the floor of a mode near 0 to 5e4 and accept a coarse
#: +0.0018 for the exact -0.001).
DRIFT_FLOOR_NEIGHBOURS = 8


def drift_references(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(size, floor) of each eigenvalue of ``lo`` for its drift against the finer spectrum ``hi``.

    The size of a mode is the smaller of |sigma| and |sigma - c|, ``c`` the common shift of the
    finer spectrum (:func:`drift_centre`): a mode of the shifted family (a Doppler shift -i k U0,
    a constant term -a) is judged on its distance from the shift (P1b), and a mode that
    does not carry the shift on its own size (review r051 R5: two decoupled unknowns shifted by
    -1e6 made the majority of the spectrum, the centre moved to -1e6, and the modes of a third
    unknown near 0 were judged against |sigma - c| ~ 1e6: modes 4 % off were kept). Of the two,
    the smaller: the other modes of the spectrum can make the test of a mode stricter, never
    looser.

    The floor is DRIFT_FLOOR times the scale (:func:`~conatus._scales.spectral_scale`) of the
    DRIFT_FLOOR_NEIGHBOURS eigenvalues of ``hi`` nearest the mode, measured from the same origin
    as its size (0, or ``c`` with at least DRIFT_SHIFT_ROUNDING |c|, the rounding of the shift):
    a local scale in the unit of sigma, which an unrelated block of eigenvalues far away does not
    move (GL3). The neighbours are taken among the eigenvalues above the rounding level of QZ
    (n eps max|sigma| of ``hi`` from that origin), all of them if none is: a cluster of neutral
    modes computed as rounding zeros set a floor of 1e-18 on itself, and every one was removed on
    its own noise (review 17/12, item 9: 6 zero modes beside 40 damped ones). Without a common
    shift, size |sigma| and's floor, bit for bit."""
    from .._scales import spectral_scale
    lo, hi = np.asarray(lo), np.asarray(hi)
    size = np.abs(lo).astype(float)
    if not hi.size:
        return size, np.zeros(lo.size)
    c = drift_centre(hi)
    shifted = (np.abs(lo - c) < size) if c != 0 else np.zeros(lo.size, dtype=bool)
    size = np.where(shifted, np.abs(lo - c), size)

    def pool_from(origin):
        h = hi - origin
        rounding = h.size * np.finfo(float).eps * float(np.abs(h).max())
        p = h[np.abs(h) > rounding]
        return p if p.size else h
    pools = {False: pool_from(0j), True: pool_from(c) if shifted.any() else None}
    floor = np.empty(lo.size)
    for i, s in enumerate(lo):
        sh = bool(shifted[i])
        pool, x = pools[sh], (s - c if sh else s)
        k = min(DRIFT_FLOOR_NEIGHBOURS, pool.size)
        near = pool[np.argpartition(np.abs(pool - x), k - 1)[:k]]
        floor[i] = DRIFT_FLOOR * spectral_scale(near)
        if sh:
            floor[i] = max(floor[i], DRIFT_SHIFT_ROUNDING * abs(c))
    return size, floor


def drift_floors(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The floor of the drift ratio of each eigenvalue of ``lo`` (:func:`drift_references`)."""
    return drift_references(lo, hi)[1]


def drift_ratios(lo: np.ndarray, hi: np.ndarray, floors: np.ndarray | None = None) -> np.ndarray:
    """|sigma_lo - nearest sigma_hi| / max(size, floor) for each eigenvalue of ``lo``, size and
    floor from :func:`drift_references` (the size min(|sigma|, |sigma - c|), c the common shift
    of the finer spectrum; the floor from the finer eigenvalues nearest the mode). Invariant
    under a change of unit of sigma, under any scaling of the equations (audit invariance), under
    adding a constant to every eigenvalue once it dominates the spread (P1b); an
    unrelated block of eigenvalues, far away (GL3) or shifted and in the majority (review r051
    R5), does not loosen the test of the others. A mode within the floor of zero (a neutral mode
    computed as rounding noise at both resolutions) is judged on that floor."""
    lo, hi = np.asarray(lo), np.asarray(hi)
    size, own = drift_references(lo, hi)
    floors = own if floors is None else floors
    return np.array([np.min(np.abs(hi - s)) / max(z, f, np.finfo(float).tiny)
                     for s, z, f in zip(lo, size, floors, strict=True)])


def _bounded_sizes(problem) -> dict:
    """{coordinate name: largest size} of the non-periodic bases of a problem's unknowns."""
    out: dict = {}
    for v in getattr(problem, "variables", ()):
        for b in getattr(getattr(v, "domain", None), "bases", ()) or ():
            if not getattr(b, "periodic", False) and hasattr(b, "size"):
                name = b.coord.name
                out[name] = max(out.get(name, 0), int(b.size))
    return out


def check_drift_parity(problem_lo, problem_hi, where: str) -> None:
    """Refuse a drift resolution one mode finer on a bounded axis: going from N
    to N + 1 Chebyshev coefficients adds one coefficient of one parity, so for an operator that
    commutes with z -> -z the modes of the other parity solve the same discrete problem at both
    resolutions and pass the drift test at rounding level, however wrong (heat equation, N = 64
    and drift 65: 15 of 47 kept modes wrong by up to 92 %; a well problem returned s_1 as the
    least stable mode with s_0 removed)."""
    lo, hi = _bounded_sizes(problem_lo), _bounded_sizes(problem_hi)
    one = sorted(c for c in lo if c in hi and hi[c] - lo[c] == 1)
    if one:
        from ..errors import ResolutionError
        raise ResolutionError(
            f"{where}: the drift resolution adds a single mode along the bounded axis "
            f"{', '.join(one)} ({', '.join(f'{lo[c]} -> {hi[c]}' for c in one)})",
            why="one more Chebyshev coefficient changes one parity class only: for a problem "
                "symmetric under reflection the modes of the other class are the same discrete "
                "problem at both resolutions, and pass the drift test whatever their error",
            fix="a drift resolution at least two modes finer along each bounded axis, e.g. "
                "N2 = 3N/2", doc="docs/site/guide/dynamics/eigenvalues.md")


def check_drift_tol(tol: Any, where: str, name: str = "drift_tol") -> float:
    """``drift_tol`` given and meaningful: a finite real
    number in (0, DRIFT_TOL_MAX]. Zero or less keeps nothing; above DRIFT_TOL_MAX (1e-2) most
    modes, spurious ones included, find a neighbour at the finer resolution, so the test no
    longer filters (``drift_tol=1.0`` was accepted and looked filtered)."""
    import numbers

    from ..tolerances import DRIFT_TOL_MAX
    tol = require(tol, name, where=where, suggest=f"{name}=1e-6", why=DRIFT_WHY)
    if (isinstance(tol, bool) or not isinstance(tol, numbers.Real) or not np.isfinite(tol)
            or not 0 < tol <= DRIFT_TOL_MAX):
        from ..errors import OptionError
        raise OptionError(f"{where}: {name}={tol!r} must be a number in (0, {DRIFT_TOL_MAX:g}]",
                          why="drift_tol is the relative distance within which a mode must be found "
                              "again at the finer resolution: 0 keeps nothing, and above "
                              f"{DRIFT_TOL_MAX:g} (conatus.tolerances.DRIFT_TOL_MAX) most modes, "
                              "spurious tau modes included, find a neighbour, so nothing is "
                              "filtered while the result reads as filtered",
                          fix=f"{name}=1e-6 (resolved modes kept, tau modes removed in the "
                              "usual cases)")
    return float(tol)


@dataclass
class EVPResult:
    """Eigenvalues sigma of (L + sigma M) x = 0 for one group, with residuals and a filter log.
    ``values`` is in the order of the solver, flagged modes included: ``values[order()]`` is ranked,
    least stable first, flagged ones last. The largest entry of ``values`` may be a tau mode."""

    values: np.ndarray
    vectors: np.ndarray | None               # right eigenvectors (columns), or None
    residuals: np.ndarray                     # relative backward residual per mode
    method: str
    label: str = ""
    n_infinite: int = 0
    left: np.ndarray | None = None            # left eigenvectors y: y^H (L + sigma M) = 0
    drift: np.ndarray | None = None           # drift ratio per mode (if a drift test ran)
    log: list[str] = dc_field(default_factory=list)
    # (plan, group, reduced, {variable name: unknown name}) of the group that produced the
    # vectors, set by conatus.eigenvalues(plan, ...): what mode(i) needs to unpack them
    context: Any = dc_field(default=None, repr=False, compare=False)
    # growth convention of the eigenvalue: its name, the rule
    # ('real', 'imag' or a callable of sigma; None = not declared) and the sentence saying why;
    # set by conatus.eigenvalues(plan, ...) from the problem, used by order() and explain()
    eigenvalue: str = "sigma"
    growth: Any = dc_field(default=None, repr=False, compare=False)
    growth_note: str = ""
    # spurious-mode filter: None when the problem has no tau (nothing
    # to filter), else a sentence: the drift test that ran, or that none ran
    filter_note: str | None = None
    # spectral-tail spurious-mode flag (conatus.solvers.spurious):
    # relative tail energy per mode and the flag (None: the test did not run), and its sentence
    tails: np.ndarray | None = dc_field(default=None, repr=False, compare=False)
    spurious: np.ndarray | None = dc_field(default=None, repr=False, compare=False)
    spurious_note: str = ""
    # resolution of the selected mode (
    # conatus.solvers.spurious.check_selected): "" or the sentence saying that order()[0] of a
    # result without a drift test has a tail above UNRESOLVED_TAIL_TOL
    unresolved_note: str = ""
    # moduli |alpha/beta| of the pairs removed as infinite only because M is numerically singular
    # (singular values of the row-equilibrated M below n eps sigma_max, no exactly zero row or column
    # behind them): in floating point they cannot be told from finite eigenvalues of that size;
    # empty when every removed pair is proven infinite: a zero row or column of M, or the second
    # eigenvalue of a constraint without its multiplier (div u = 0 and the pressure)
    infinite_ambiguous: np.ndarray = dc_field(default_factory=lambda: np.zeros(0), repr=False,
                                              compare=False)
    # eigenvalue unit of the balanced pencil the dense solve used (eigen_scale after the column
    # groups were balanced; 1.0 when not computed)
    unit: float = dc_field(default=1.0, repr=False, compare=False)
    # eigenvalues removed by the drift test, and the sentence saying that a mode set
    # aside (removed by the drift test, or flagged by the tail test) is less stable than the mode
    # reported first: "" when none is
    set_aside: np.ndarray = dc_field(default_factory=lambda: np.zeros(0, complex), repr=False,
                                     compare=False)
    set_aside_note: str = ""
    # per kept mode: True when its drift passed only because of the floor of drift_ratios (its
    # displacement between resolutions exceeds the tolerance relative to |sigma|; GPT review GL3)
    drift_floored: np.ndarray | None = dc_field(default=None, repr=False, compare=False)
    # the sentence saying that the eigenvalue reported first is ill-conditioned: its backward
    # residual times its condition number exceeds ACCURACY_WARN_TOL; "" otherwise
    accuracy_note: str = ""
    # per kept mode: True when the finite/infinite split could not tell it from the second
    # eigenvalue of a Jordan block at infinity (no gap in |beta|/|alpha|), or from the infinite
    # root of a row of M at rounding level; None when none is
    values_ambiguous: np.ndarray | None = dc_field(default=None, repr=False, compare=False)
    # per kept mode of a drift test: True when more kept modes than finer eigenvalues stand at its
    # place, so that it may be on the eigenvalue of another mode
    # (conatus.solvers.spurious.check_drift_modes); None when they were not counted (method other
    # than dense, said in the log). drift_note: the sentence when one is marked
    drift_unconfirmed: np.ndarray | None = dc_field(default=None, repr=False, compare=False)
    drift_note: str = ""
    # per kept mode of a drift test: spectral tail of the finer mode it was matched with (None: no
    # tail test)
    drift_tails: np.ndarray | None = dc_field(default=None, repr=False, compare=False)

    @property
    def flagged(self) -> np.ndarray:
        """Indices of the modes flagged spurious by the spectral-tail test (empty if none, or if
        the test did not run: see ``spurious_note``)."""
        if self.spurious is None:
            return np.zeros(0, dtype=int)
        return np.nonzero(self.spurious)[0]

    @property
    def unresolved(self) -> np.ndarray:
        """Indices of the modes that pass the spectral-tail flag but whose tail exceeds the
        stricter ``conatus.tolerances.UNRESOLVED_TAIL_TOL`` (under-resolved physical modes;
        ``UNRESOLVED_TAIL_TOL_PIECES`` for an equation of order four or more on an interval in pieces). Empty if the tail test did not run. Kept and ranked as any mode: the result
        says it (``unresolved_note``) when the selected mode ``order()[0]`` is one of them."""
        if self.tails is None:
            return np.zeros(0, dtype=int)
        from .spurious import tail_level
        ok = np.ones(self.values.size, bool) if self.spurious is None else ~self.spurious
        return np.nonzero(ok & (self.tails > (getattr(self, "_tail_level", None) or tail_level(None))[1]))[0]

    def mode(self, i: int):
        """Eigenfunction ``i`` on the grid (:class:`conatus.solvers.evp_modes.EVPMode`): named
        unknowns (tau variables left out) on the physical grid, ``.grid("v")``, ``.coordinate("y")``,
        normalised by the declared rule ``evp_modes.NORMALIZATION``."""
        from .evp_modes import mode_of
        return mode_of(self, i)

    def __len__(self) -> int:
        return self.values.size

    def _growth_fn(self) -> Callable[[np.ndarray], np.ndarray]:
        g = self.growth
        if g == "imag":
            return lambda v: v.imag
        if callable(g):
            return lambda v: np.array([float(g(s)) for s in v])
        return lambda v: v.real

    def growth_rule(self) -> str:
        """How :meth:`order` (``key='growth'``) ranks the modes, in words."""
        e = self.eigenvalue
        if self.growth is None:
            return (f"sorted by Re {e}, least stable first (growth convention of {e!r} not "
                    f"declared: m.eigenvalue({e!r}, growth='imag') if it is a phase speed)")
        what = {"real": f"Re {e}", "imag": f"Im {e}"}.get(self.growth, f"growth({e})") \
            if isinstance(self.growth, str) else f"growth({e}) (a callable)"
        return f"sorted by growth = {what}, least stable first"

    def order(self, key: str = "growth") -> np.ndarray:
        """Indices from the least to the most stable mode by the declared growth convention of
        the eigenvalue (``key='growth'``: Re s for exp(s t), Im c for a phase speed c;
        an undeclared convention ranks by Re, said by :meth:`growth_rule`), or by
        decreasing real part (``'real'``) or imaginary part (``'imag'``).

        Modes flagged spurious by the spectral-tail test (:attr:`flagged`) come
        after every mode that passes it (each part ranked by ``key``): ``order()[0]`` is the
        least stable mode that passes; the result keeps one index per mode."""
        if key == "growth":
            k = -self._growth_fn()(self.values)
        elif key == "real":
            k = -self.values.real
        elif key == "imag":
            k = -self.values.imag
        else:
            from ..errors import OptionError, did_you_mean
            raise OptionError(f"order(key={key!r})", fix="key='growth' (declared growth "
                              "convention), 'real' (decreasing real part) or 'imag' (decreasing "
                              "imaginary part)" + did_you_mean(str(key), ("growth", "real", "imag")))
        if self.spurious is None or not self.spurious.any():
            return np.argsort(k, kind="stable")
        return np.lexsort((k, self.spurious.astype(int)))

    def select(self, idx: Sequence[int] | np.ndarray, why: str) -> EVPResult:
        """The modes ``idx``, with ``why`` appended to the log (nothing is dropped silently)."""
        idx = np.asarray(idx, dtype=int)
        take = lambda a: None if a is None else (a[:, idx] if a.ndim == 2 else a[idx])  # noqa: E731
        out = EVPResult(self.values[idx], take(self.vectors), self.residuals[idx], self.method,
                        self.label, self.n_infinite, take(self.left), take(self.drift),
                        self.log + [f"kept {idx.size} of {self.values.size} modes: {why}"],
                        self.context, self.eigenvalue, self.growth, self.growth_note,
                        self.filter_note, take(self.tails), take(self.spurious),
                        self.spurious_note, self.unresolved_note)
        # the modes left out here are not set aside by a filter (a selection asked for); the
        # record of the filters' removals, the unit and the floor flags follow the kept modes
        out.infinite_ambiguous, out.unit = self.infinite_ambiguous, self.unit
        out.set_aside, out.set_aside_note = self.set_aside, self.set_aside_note
        out.drift_floored = take(self.drift_floored)
        out.accuracy_note = self.accuracy_note
        out.values_ambiguous = take(self.values_ambiguous)
        out.drift_unconfirmed, out.drift_note = take(self.drift_unconfirmed), self.drift_note
        out.drift_tails = take(self.drift_tails)
        return out

    def __repr__(self) -> str:
        # one line: the dataclass repr printed every eigenvector
        head = f"EVPResult([{self.label}] {self.values.size} finite modes"
        if self.values.size:
            i = int(self.order()[0])
            head += f", least stable {self.eigenvalue} = {self.values[i]:.10g}"
        if self.filter_note is not None and self.drift is None:
            head += ", no spurious-mode filter"
        if self.spurious is not None and self.spurious.any():
            head += f", {int(self.spurious.sum())} flagged spurious (ranked last)"
        if self.unresolved_note:
            head += ", SELECTED MODE UNDER-RESOLVED"
        if self.set_aside_note:
            head += ", A MODE SET ASIDE IS LESS STABLE"
        if self.accuracy_note:
            head += ", SELECTED EIGENVALUE ILL-CONDITIONED"
        if self.drift_unconfirmed is not None and self.drift_unconfirmed.any():
            head += f", {int(self.drift_unconfirmed.sum())} ON AN EIGENVALUE OF ANOTHER MODE"
        return head + "; .explain() for the log)"

    def _repr_html_(self) -> str:       # Jupyter display (conatus.notebook)
        from ..notebook import evp_html
        return evp_html(self)

    def explain(self, n: int = 6, key: str = "growth", *, full: bool = False) -> str:
        """Counts (finite, infinite, filtered), the filters that removed modes, the growth
        convention and the ``n`` first modes with residuals. ``full=True``: the whole log
        (pencil regularity, infinite-eigenvalue test, solver tolerances)."""
        from ..errors import check_count
        n = check_count(n, "n", "EVPResult.explain()", minimum=0)  # audit inputs: n=-3 sliced
        kept =" kept by the filters below" if any(s.startswith("kept ") for s in self.log) else ""
        lines = [f"EVP result [{self.label}] ({self.method}): {self.values.size} finite modes{kept}, "
                 f"{self.n_infinite} infinite (M singular on tau/boundary rows)"]
        if self.filter_note is not None and self.drift is None:
            lines.append("  " + self.filter_note)
        if self.spurious_note:
            lines.append("  " + self.spurious_note)
        if self.unresolved_note:
            lines.append("  WARNING: " + self.unresolved_note)
        if self.set_aside_note:
            lines.append("  WARNING: " + self.set_aside_note)
        if self.accuracy_note:
            lines.append("  WARNING: " + self.accuracy_note)
        if self.drift_note:
            lines.append("  WARNING: " + self.drift_note)
        # short text: the filters, and every check that was skipped (a warning)
        log = self.log if full else [s for s in self.log if s.startswith("kept ") or "skipped" in s
                                       or "far mode(s) of larger growth" in s]
        lines += ["  " + s for s in log]
        if self.growth_note:
            lines.append("  growth: " + self.growth_note)
        rule = self.growth_rule() if key == "growth" else f"sorted by decreasing {key} part"
        if key == "growth" and self.values.size > 1:
            gv = self._growth_fn()(self.values)
            other = self.values.imag if self.growth != "imag" else self.values.real
            if np.ptp(gv) <= 1e-12 * max(1.0, float(np.abs(self.values).max())) and np.ptp(other) > 0:
                lines.append(f"  growth {'Im' if self.growth == 'imag' else 'Re'} {self.eigenvalue}"
                             " is the same for every mode: this ranking says nothing (a temporal "
                             f"eigenvalue? m.eigenvalue({self.eigenvalue!r}, growth='real'))")
        lines.append(f"  modes {rule}:")
        e = self.eigenvalue
        flagged = set(self.flagged.tolist())
        listed = [j for j in self.order(key) if j not in flagged][:n]
        # with a drift test the drift is the evidence, not the tail
        bad = set(self.unresolved.tolist()) if self.drift is None else set()
        for i in listed:
            d = f", drift {self.drift[i]:.1e}" if self.drift is not None else (
                "" if self.tails is None else f", tail {self.tails[i]:.1e}" + (" UNDER-RESOLVED" if i in bad else ""))
            if self.drift_unconfirmed is not None and self.drift_unconfirmed[i]:
                d += " (more modes here than finer eigenvalues)"
            lines.append(f"  {e} = {self.values[i]: .12e}  residual {self.residuals[i]:.1e}{d}")
        if bad:
            from .spurious import tail_level
            name, level = getattr(self, "_tail_level", None) or tail_level(None)
            lines.append(f"  {len(bad.intersection(listed))} of the {len(listed)} modes listed under-resolved, {len(bad)} in all "
                         f"(res.unresolved: tail > {name} = {level:g}): their values can be "
                         "wrong; raise N")
        if self.drift is None and self.tails is not None and listed:
            lines.append("  a small tail does not prove a value right: it measures the resolution only. The sensitivity to "
                         "rounding is checked for the first mode at most, and only by a dense solve; drift=3N/2 tests the others")
        if flagged:
            lines.append(f"  flagged spurious or unresolved (energy in the last coefficients; kept, ranked last; "
                         f"spurious='none' turns the flag off), {len(flagged)} mode(s):")
            for i in [j for j in self.order(key) if j in flagged][:n]:
                lines.append(f"  {e} = {self.values[i]: .12e}  residual {self.residuals[i]:.1e}, "
                             f"tail {self.tails[i]:.1e}  [index {i}]")
            if len(flagged) > n:
                lines.append(f"  ... {len(flagged) - n} more (res.flagged)")
        if not full and len(log) < len(self.log):
            lines.append(f"  ({len(self.log) - len(log)} more log line(s): pencil and "
                         "infinite-eigenvalue checks, solver settings: explain(full=True))")
        return "\n".join(lines)


def _require_mass(M, L=None) -> None:
    """M = 0 means the eigenvalue never enters the problem: refuse rather than return []. With
    ``L``: both square, of one shape, and finite (audit inputs: a shape mismatch or a
    NaN entry was a bare ValueError of SciPy)."""
    from ..errors import EquationError, InputTypeError
    if L is not None:
        if L.ndim != 2 or L.shape != M.shape or L.shape[0] != L.shape[1]:
            raise InputTypeError(f"pencil (L, M): shapes {L.shape} and {M.shape}, two square "
                                 "matrices of one shape are needed",
                                 fix="L and M of the same group (plan.matrices(group))")
        data = [A.data if sp.issparse(A) else np.asarray(A) for A in (L, M)]
        if not all(np.all(np.isfinite(d)) for d in data):
            raise InputTypeError("pencil (L, M): non-finite entries (NaN or inf)",
                                 why="eigenvalues of a NaN matrix mean nothing",
                                 fix="check the parameters and coefficients the matrices were "
                                     "built with")
    if norm1(M) == 0.0:
        raise EquationError("M is identically zero: the eigenvalue appears in no equation "
                            "(see EVP.check())")


def solve_dense(L, M, *, left: bool = False, label: str = "", groups=None,
                _split: bool = True) -> EVPResult:
    """All eigenvalues by the QZ algorithm (scipy.linalg.eig) on the balanced pencil
    (:func:`balance_pencil`), infinite ones counted and removed. ``groups``: (row groups, column
    groups) of the pencil (:func:`pencil_groups`), for the balance of the units of the unknowns.
    Decoupled parts whose units are more than SPLIT_SPAN apart go through QZ one by one; the
    finite/infinite split is always decided on the whole pencil
    (:func:`conatus._kernels.pencil.finite_split`).
    ``_split`` (internal): False runs one QZ on the whole pencil."""
    Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
    Md = M.toarray() if sp.issparse(M) else np.asarray(M)
    _require_mass(Md, Ld)
    parts = decoupled_parts(Ld, Md) if _split else None
    split = None if parts is None else qz_parts(Ld, Md, parts, left, label, groups)
    base = balance_base(Ld, Md, groups)              # shared by the two balances below
    if split is None:
        a, b, VR, VL, mu, dc = qz_pairs(Ld, Md, left, label, groups, base)
        head = []
    else:
        a, b, VR, VL, head = split
        mu, dc = 1.0, None
    # the finite/infinite split on the whole pencil balanced with every factor (free = 1): QZ ran
    # with the factors beyond BALANCE_FREE only, but the split must not depend on the units at all
    # (a mass row at rounding level beside its L row is judged in the unit of the slowest row)
    Lf, Mf, muf, dcf, rf = balance_pencil(Ld, Md, free=1.0, groups=groups, base=base)
    split_info: dict = {}
    # a row whose mass may be rounding noise beside a slow row left out of the unit: ambiguous
    unsettled = None if groups is None else unsettled_mass_rows(Lf * rf, Mf * rf, groups[0])
    finite, note, amb, _kept = finite_split(a / muf, b, Lf, Mf, Md, unit=muf, info=split_info,
                                            unsettled=unsettled)
    if mu != 1.0:
        note += f"; QZ ran on s / {mu:.3e} (balance_pencil)"
    if dc is not None and np.any(dc != 1.0) and np.any(unit_column_factors(Ld, Md, groups) != 1.0):
        note += "; unknowns put in comparable units first (unit_column_factors)"
    w = a[finite] / b[finite]
    V = VR[:, finite]
    res = np.maximum(backward_residual(Ld, Md, w, V), row_residual(Lf, Mf, w / muf, V * dcf[:, None]))
    w, V, res, rnote = refine_pairs(Ld, Md, Lf, Mf, muf, dcf, w, V, res)
    r = EVPResult(w, V, res, "dense QZ (scipy.linalg.eig)", label, int((~finite).sum()),
                  VL[:, finite] if left else None)
    r.infinite_ambiguous = undecided(amb, split_info, int((~finite).sum()))
    amb_kept = split_info.get("ambiguous_kept")
    if amb_kept is not None and amb_kept.any():
        r.values_ambiguous = np.asarray(amb_kept)[finite]
    r.unit = muf
    r.log += head + [note] + ([rnote] if rnote else [])
    return r


def check_target(target: Any) -> None:
    """The shift of shift-invert: a finite (real or complex) number, never text or a flag (audit
    inputs: target=nan factorised a NaN matrix, "0.2" was a bare UFuncTypeError)."""
    from ..errors import OptionError
    if isinstance(target, np.ndarray) and target.ndim == 0:      # one number (np.array(0.2j))
        target = target[()]
    ok = isinstance(target, numbers.Number) and not isinstance(target, (bool, np.bool_))
    if ok:
        z = complex(target)
        ok = np.isfinite(z.real) and np.isfinite(z.imag)
    if not ok:
        raise OptionError(f"shift-invert: target={target!r} must be a finite number",
                          fix="target=0.1+0.2j (the eigenvalues nearest it are returned)")


@renames("conatus.solvers.evp:solve_sparse")
def solve_sparse(L, M, target: complex, n_modes: int = 6, *, label: str = "",
                 tol: float = ARNOLDI_TOL, groups=None) -> EVPResult:
    """``n_modes`` eigenvalues nearest ``target`` by shift-invert Arnoldi on (L + target M)^{-1} M
    (``k=`` is the deprecated former name of ``n_modes``: k is a wavenumber everywhere else).

    Works for singular, non-symmetric M (no M-inner product assumed): the
    standard problem  -(L + s M)^{-1} M x = nu x  has nu = 1 / (sigma - s).

    The start vector is fixed (:func:`~conatus._kernels.arnoldi.start_vector`), so two identical
    calls return the same bits; the modes are sorted by distance to ``target``, and at equal
    distance (a conjugate pair about a real target) the larger imaginary part comes first.
    """
    from ..errors import OptionError, check_count
    L = sp.csc_matrix(L, dtype=complex)
    M = sp.csc_matrix(M, dtype=complex)
    _require_mass(M, L)
    n = L.shape[0]
    # target: a finite number; n_modes: an integer the Arnoldi method can return (audit inputs,
    # target=nan factorised a NaN matrix, "0.2" was a bare UFuncTypeError, and
    # n_modes was clipped to n - 2 while the log said the requested count)
    check_target(target)
    check_count(n_modes, "n_modes", "shift-invert")
    if n_modes > n - 2:
        raise OptionError(f"shift-invert: n_modes={n_modes} > {n - 2} (= size - 2, the most the "
                          f"Arnoldi method returns for a pencil of size {n})",
                          fix=f"n_modes <= {n - 2}, or method='dense' for every mode")
    # target on an eigenvalue (hunt): L + target M is singular (SuperLU raised a bare
    # RuntimeError at target = 0 beside a neutral mode), or so nearly singular that nu of that mode
    # is ~1e15 and every other mode fell under the INF_TOL max|nu| test and was dropped as
    # infinite. The shift is then moved by GUARD (relative to max(|target|, eigen_scale)), off the
    # real axis; the eigenvalues returned are those of L + s M, nearest the target as asked.
    # the unit of the balanced pencil (eigen_scale of the raw pencil was 1.0 for a
    # first-order form, and the guard moved a shift by 1e-5 beside eigenvalues of 2e-14)
    unit = max(abs(complex(target)), balance_factors(L, M, free=1.0, groups=groups)[0])
    step = SHIFT_GUARD * unit * SHIFT_GUARD_DIRECTION
    shift, moved = complex(target), ""
    # the balanced pencil of solve_dense (hunt): R^-1 (L + s M) C^-1 with the rows
    # and the lift columns scaled and the eigenvalue in the unit mu; nu = 1/(sigma - shift/mu)
    mu, dc, rr = balance_factors(L, M, groups=groups)
    Ls = (sp.diags(1.0 / rr) @ L @ sp.diags(1.0 / dc)).tocsc()
    Ms = (sp.diags(mu / rr) @ M @ sp.diags(1.0 / dc)).tocsc()
    v0 = start_vector(n, complex)
    for attempt in range(2):
        try:
            lu = spla.splu((Ls + (shift / mu) * Ms).tocsc())
            op = spla.LinearOperator((n, n), matvec=lambda x, lu=lu: -lu.solve(Ms @ x),
                                     dtype=complex)
            nu, V = spla.eigs(op, k=n_modes, which="LM", tol=tol, v0=v0)
            nu = nu / mu                      # 1/(s - shift) in the caller's unit
            V = V / dc[:, None]
        except RuntimeError as exc:          # "Factor is exactly singular"
            if attempt:
                from ..errors import RankError
                raise RankError(f"shift-invert: L + s M is singular at s = {target} and at "
                                f"s = {shift}", why="the pencil is singular for every s (an "
                                "unknown is undetermined)", fix="method='dense' names the "
                                "singular pencil; add the missing condition or gauge") from exc
            shift, moved = complex(target) + step, "factorisation exactly singular"
            continue
        if attempt or np.abs(nu).max(initial=0.0) * abs(step) <= 1.0:
            break
        shift, moved = complex(target) + step, "an eigenvalue within the guard distance"
    # nu = 0 <=> sigma = infinity (M singular): counted, never returned as a finite mode.
    scale = max(np.abs(nu).max(initial=0.0), 1e-300)
    keep = np.abs(nu) > INF_TOL * scale
    w = shift + 1.0 / nu[keep]
    V = V[:, keep]
    n_inf = int((~keep).sum())
    uncertified = ""
    if moved and shift != complex(target):
        # the modes nearest the shift are not those nearest the target (GPT numerical review
        # GL12: {1, 1 +- 1e-5 i, 2, 3}, target 1, one mode: 1 + 1e-5 i was returned, not 1). More
        # modes are taken until every eigenvalue within the distance of the n_modes-th nearest
        # the target is inside the disk about the shift that Arnoldi has covered (the farthest
        # Ritz value returned), then the n_modes nearest the target are kept
        kk, d_step = n_modes, abs(shift - complex(target))
        while True:
            dt = np.sort(np.abs(w - complex(target)))
            covered = float(np.abs(1.0 / nu[keep]).max(initial=0.0)) if keep.any() else 0.0
            if dt.size >= n_modes and dt[n_modes - 1] + d_step <= covered * (1 - 64 * np.finfo(float).eps) \
                    or kk >= n - 2:
                if not (dt.size >= n_modes and dt[n_modes - 1] + d_step <= covered):
                    uncertified = (f"the shift was moved by {d_step:.2e} from the target and "
                                   f"{kk} modes nearest the shift do not cover the disk of the "
                                   f"{n_modes} nearest the target: they are the nearest among "
                                   "those found, not certified (method='dense' for all)")
                break
            kk = min(2 * kk + 2, n - 2)
            nu, V = spla.eigs(op, k=kk, which="LM", tol=tol, v0=v0)
            nu = nu / mu
            V = V / dc[:, None]
            scale = max(np.abs(nu).max(initial=0.0), 1e-300)
            keep = np.abs(nu) > INF_TOL * scale
            w = shift + 1.0 / nu[keep]
            V = V[:, keep]
            n_inf = int((~keep).sum())
    sel = nearest_first(w, complex(target))[:n_modes]
    w, V = w[sel], V[:, sel]
    res = backward_residual(L, M, w, V)
    r = EVPResult(w, V, res, f"shift-invert Arnoldi (scipy eigs), target {target}", label, n_inf)
    r.log.append(f"ARPACK tol = {tol:g}" + (" (machine precision, declared default ARNOLDI_TOL)"
                                             if tol == 0 else " (given)"))
    if moved:
        r.log.append(f"target {target}: {moved}; Arnoldi ran at the shift {shift:.6g} "
                     f"(target + SHIFT_GUARD {SHIFT_GUARD:.1e} x {unit:.3e}); the eigenvalues "
                     "are those of L + s M")
    r.log.append(f"{n_modes} modes requested nearest {target}; {n_inf} infinite eigenvalues "
                 f"(|nu| <= {INF_TOL:.1e} max|nu|) removed")
    if uncertified:
        import warnings

        from ..errors import CorrectnessWarning
        r.log.append(uncertified)
        warnings.warn("shift-invert: " + uncertified, CorrectnessWarning, stacklevel=3)
    if w.size < n_modes:
        import warnings

        from ..errors import CorrectnessWarning
        msg = (f"shift-invert: {w.size} of the {n_modes} modes requested nearest {target} are "
               f"returned; {n_inf} Ritz value(s) nu = 1/(s - shift) were at or below "
               f"INF_TOL max|nu| = {INF_TOL * scale:.1e}: infinite eigenvalues (M singular on the "
               "tau and boundary rows), or finite ones too far from the shift to tell apart; "
               "method='dense' returns the whole finite spectrum")
        r.log.append(msg)
        warnings.warn(msg, CorrectnessWarning, stacklevel=3)
    return r


def drift_filter(lo: EVPResult, hi: EVPResult, tol: float = REQUIRED) -> EVPResult:
    """Keep the modes of ``lo`` that reappear in ``hi`` (a finer resolution) within ``tol``.

    ``tol`` has no default: it decides which modes are returned.

    Drift ratio = |sigma_lo - nearest sigma_hi| / max(min(|sigma_lo|, |sigma_lo - c|), floor),
    c the common shift of the finer spectrum, the floor from its eigenvalues nearest the mode
    (:func:`drift_ratios`: no unit of sigma enters). Spurious tau modes move by
    orders of magnitude between resolutions; resolved physical modes do not. An under-resolved
    physical mode also moves: a removed mode is not converged by this test, not necessarily spurious.
    Eigenvalues only: ``eigenvalues(drift_plan=)`` also compares the eigenvectors
    (:func:`~conatus.solvers.spurious.check_drift_modes`).
    """
    tol = check_drift_tol(tol, "drift_filter()", "tol")      # given and in range
    if hi.values.size == 0:
        raise ValueError("drift test needs a non-empty high-resolution spectrum")
    size, floors = drift_references(lo.values, hi.values)
    d = drift_ratios(lo.values, hi.values, floors)
    keep = np.nonzero(d <= tol)[0]
    # kept only because of the floor: displaced by more than tol |sigma| (GL3: the stability
    # margin of a mode near 0 is |sigma| itself; check_selected warns when it is the one reported)
    raw = np.array([np.min(np.abs(hi.values - s)) for s in lo.values]) if hi.values.size else \
        np.zeros(lo.values.size)
    floored = (raw > tol * size) & (size < floors)
    out = lo.select(keep, f"resolution drift <= {tol:.0e} against {hi.values.size} modes at the "
                          f"finer resolution; {lo.values.size - keep.size} unresolved or spurious "
                          "(tau) modes removed")
    out.drift = d[keep]
    out.drift_floored = floored[keep]
    out.set_aside = np.asarray(lo.values)[np.setdiff1d(np.arange(lo.values.size), keep)]
    out._kept_index = keep                          # places in ``lo``, read by plan_evp._faster_with
    out.unit = lo.unit
    return out


def biorthogonality(res: EVPResult, M, idx: Sequence[int]) -> np.ndarray:
    """Matrix y_i^H M x_j over the chosen modes (diagonal-dominant for distinct eigenvalues)."""
    if res.left is None:
        raise ValueError("left eigenvectors not computed (solve_dense(..., left=True))")
    Y = res.left[:, idx]
    X = res.vectors[:, idx]
    return Y.conj().T @ (M @ X)


def sensitivity(res: EVPResult, i: int, M, dL, dM=None) -> complex:
    """d sigma / dp for mode i from its left and right eigenvectors.

    From (L + sigma M) x = 0 and y^H (L + sigma M) = 0:
        d sigma/dp = - y^H (dL/dp + sigma dM/dp) x / (y^H M x).
    """
    if res.left is None:
        raise ValueError("left eigenvectors not computed (solve_dense(..., left=True))")
    # a multiple eigenvalue: inside the eigenspace QZ returns unrelated
    # left and right bases, and -y_i^H dL x_i / y_i^H M x_i matched no branch (the crossing
    # L = -(I + p B), B = [[1, 2], [2, -1]] gave 1, -1 for the Rellich slopes +-sqrt(5)). A
    # multiple eigenvalue has no single derivative: refused, with the slopes of its branches
    cluster = multiple_eigenvalue(res, i)
    if cluster.size > 1:
        from ..errors import SpectralError
        try:
            slopes = cluster_sensitivity(res, cluster, M, dL, dM)
            known = (f"the branches through it have the slopes {np.array2string(slopes, precision=8)} "
                     "(eigenvalues of the derivative projected on the eigenspace, "
                     "cluster_sensitivity)")
        except SpectralError as exc:
            known = str(exc).split("\n")[0]
        raise SpectralError(f"sensitivity: eigenvalue {complex(res.values[i]):.10g} (mode {i}) is "
                            f"multiple (modes {cluster.tolist()} within MULTIPLE_TOL = "
                            f"{MULTIPLE_TOL:g} of it): it has no single derivative; {known}",
                            fix="solvers.evp.cluster_sensitivity(res, idx, M, dL, dM) for the "
                                "slopes of the branches")
    x, y, s = res.vectors[:, i], res.left[:, i], res.values[i]
    num = y.conj() @ (dL @ x)
    if dM is not None:
        num = num + s * (y.conj() @ (dM @ x))
    return complex(-num / (y.conj() @ (M @ x)))


#: Two eigenvalues closer than MULTIPLE_TOL times max(|sigma|, spectral scale of the result) are
#: one multiple eigenvalue for :func:`sensitivity` (QZ separates a double eigenvalue by about
#: sqrt(eps) when it is defective, by rounding when it is semisimple).
MULTIPLE_TOL = 1e-6
#: Y^H M X of a multiple eigenvalue with sigma_min below DEFECTIVE_TOL times ||Y|| ||M X|| is
#: singular: the eigenvalue is defective and :func:`cluster_sensitivity` refuses it.
DEFECTIVE_TOL = 1e-8


def multiple_eigenvalue(res: EVPResult, i: int) -> np.ndarray:
    """Indices of the modes of ``res`` within MULTIPLE_TOL of mode ``i`` (``i`` included)."""
    from .._scales import spectral_scale
    w = np.asarray(res.values)
    unit = max(abs(w[i]), spectral_scale(w), np.finfo(float).tiny)
    return np.flatnonzero(np.abs(w - w[i]) <= MULTIPLE_TOL * unit)


def cluster_sensitivity(res: EVPResult, idx: Sequence[int], M, dL, dM=None) -> np.ndarray:
    """Slopes d sigma / dp of the branches through a multiple eigenvalue (modes ``idx``).

    For a semisimple eigenvalue sigma with right basis X and left basis Y (Y^H M X invertible),
    the branches of L(p) + s M(p) through it have the slopes eig(-(Y^H M X)^-1 Y^H (dL + sigma dM) X)
    (first-order perturbation of a semisimple eigenvalue; for a simple one this is
    :func:`sensitivity`). A defective eigenvalue (Y^H M X singular) has no slopes: its branches go
    as a fractional power of dp, refused."""
    from ..errors import SpectralError
    if res.left is None:
        raise ValueError("left eigenvectors not computed (solve_dense(..., left=True))")
    idx = np.asarray(idx, dtype=int)
    X, Y = res.vectors[:, idx], res.left[:, idx]
    s = complex(np.mean(np.asarray(res.values)[idx]))
    G = Y.conj().T @ (M @ X)
    sv = np.linalg.svd(G, compute_uv=False)
    scale = np.linalg.norm(Y, axis=0).max() * np.linalg.norm(M @ X, axis=0).max()
    if not sv.size or sv[-1] <= DEFECTIVE_TOL * scale:
        raise SpectralError(f"eigenvalue {s:.10g} of multiplicity {idx.size} is defective "
                            f"(Y^H M X has sigma_min/scale {sv[-1] / scale if sv.size else 0:.1e})"
                            ": its branches are not differentiable in p (Puiseux series)",
                            fix="perturb the problem off the degeneracy, or follow the branches "
                                "with ParametricEVP.track")
    D = Y.conj().T @ (dL @ X)
    if dM is not None:
        D = D + s * (Y.conj().T @ (dM @ X))
    return np.linalg.eigvals(-np.linalg.solve(G, D))


def matrix_derivative(build: Callable[[float], tuple], p: float, rel_h: float = 1e-3):
    """(dL/dp, dM/dp) by Richardson-extrapolated central differences (error O(h^4)).

    ``build(p) -> (L, M)`` must keep the sparsity layout fixed (same plan structure).
    """
    h = rel_h * max(abs(p), 1.0)

    def cd(hh):
        Lp, Mp = build(p + hh)
        Lm, Mm = build(p - hh)
        return (Lp - Lm) / (2 * hh), (Mp - Mm) / (2 * hh)

    L1, M1 = cd(h)
    L2, M2 = cd(h / 2)
    return (4 * L2 - L1) / 3, (4 * M2 - M1) / 3
