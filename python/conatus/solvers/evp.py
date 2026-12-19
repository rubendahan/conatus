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
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .._deprecation import renames
from ..tolerances import REQUIRED, require

__all__ = ["EVPResult", "solve_dense", "solve_sparse", "drift_filter", "sensitivity",
           "matrix_derivative", "biorthogonality", "check_drift_tol", "cluster_sensitivity",
           "eigen_scale", "balance_pencil", "pencil_groups", "drift_floors",
           "unit_column_factors"]

INF_TOL = 1e3 * np.finfo(float).eps     # |beta| <= INF_TOL |alpha| (scaled) -> infinite eigenvalue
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


def _norm1(A) -> float:
    if sp.issparse(A):
        return float(abs(A).sum(axis=0).max()) if A.nnz else 0.0
    return float(np.linalg.norm(A, 1))


@dataclass
class EVPResult:
    """Eigenvalues sigma of (L + sigma M) x = 0 for one group, with residuals and a filter log."""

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
    # empty when every removed pair is proven infinite (beta = 0, or a zero
    # row/column of M)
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
        stricter ``conatus.tolerances.UNRESOLVED_TAIL_TOL`` (under-resolved physical modes). Empty if the tail test did not run. Kept and ranked as any mode: the result
        says it (``unresolved_note``) when the selected mode ``order()[0]`` is one of them."""
        if self.tails is None:
            return np.zeros(0, dtype=int)
        from ..tolerances import UNRESOLVED_TAIL_TOL
        ok = np.ones(self.values.size, bool) if self.spurious is None else ~self.spurious
        return np.nonzero(ok & (self.tails > UNRESOLVED_TAIL_TOL))[0]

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
        # short text: the filters, and every check that was skipped (a warning)
        log = self.log if full else [s for s in self.log if s.startswith("kept ") or "skipped" in s]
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
        for i in [j for j in self.order(key) if j not in flagged][:n]:
            d = "" if self.drift is None else f", drift {self.drift[i]:.1e}"
            lines.append(f"  {e} = {self.values[i]: .12e}  residual {self.residuals[i]:.1e}{d}")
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


def _residuals(L, M, w, V) -> np.ndarray:
    """Relative backward residual ||L x + w M x|| / ((||L|| + |w| ||M||) ||x||). When ||L|| +
    |w| ||M|| vanishes (w = 0 in a group where L = 0: the k = 0 mode of a periodic advection-
    diffusion operator) the scale is ||M|| instead: the residual of such a mode was 0/0 = NaN
    (Y3); M = 0 is refused before any solve."""
    nL, nM = _norm1(L), _norm1(M)
    R = L @ V + (M @ V) * w[None, :]
    scale = nL + np.abs(w) * nM
    scale = np.where(scale > 0, scale, nM)
    return np.linalg.norm(R, axis=0) / (scale * np.linalg.norm(V, axis=0))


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
    if _norm1(M) == 0.0:
        raise EquationError("M is identically zero: the eigenvalue appears in no equation "
                            "(see EVP.check())")


#: independent points of the regularity test of L + s M (times ||L||/||M||). A regular pencil is
#: singular at its eigenvalues, so one singular sample proves nothing.
PENCIL_SHIFTS = (0.3719 + 0.6153j, -0.5827 + 0.2391j, 0.1643 - 0.8761j)


def pencil_sigma_ratio(L: np.ndarray, M: np.ndarray, shift: complex) -> float:
    """sigma_min / sigma_max of L + s M at s = shift ||L||/||M||, rows and columns equilibrated
    (two sweeps), so that bad scaling is not read as singularity."""
    nL, nM = _norm1(L), _norm1(M)
    A = np.asarray(L + shift * (nL / max(nM, 1e-300) if nL > 0 else 1.0) * M, dtype=complex)
    for _ in range(2):
        A = A / np.maximum(np.abs(A).max(axis=1, keepdims=True), 1e-300)
        A = A / np.maximum(np.abs(A).max(axis=0, keepdims=True), 1e-300)
    sv = np.linalg.svd(A, compute_uv=False)
    return float(sv[-1] / sv[0]) if sv.size and sv[0] > 0 else 0.0


def numerically_singular_pencil(L: np.ndarray, M: np.ndarray, tol: float,
                                groups=None) -> tuple[bool, float]:
    """(L + s M rank-deficient at every shift of PENCIL_SHIFTS, the largest ratio). The rank is
    numerical: the answer holds to the tolerance ``tol`` on sigma_min / sigma_max. The samples are
    taken on the balanced pencil (:func:`balance_pencil` with every factor), so the shifts are in
    the unit of the eigenvalue and the unknowns in comparable units (the wave equation
    s u = v, s v = c^2 u'' was sampled 2e7 frequencies away from its spectrum at c = 3e5 and refused
    as singular, with a suggestion to add a gauge)."""
    L = L.toarray() if sp.issparse(L) else np.asarray(L)
    M = M.toarray() if sp.issparse(M) else np.asarray(M)
    if _norm1(M) > 0:
        L, M, *_ = balance_pencil(L, M, free=1.0, groups=groups)
    best = 0.0
    for s in PENCIL_SHIFTS:
        best = max(best, pencil_sigma_ratio(L, M, s))
        if best >= tol:
            return False, best
    return True, best


def refuse_singular_pencil(L: np.ndarray, M: np.ndarray, a: np.ndarray, b: np.ndarray,
                           label: str = "") -> None:
    """Refuse a pencil whose determinant vanishes for every s.

    A QZ pair with alpha and beta both at rounding level of the pencil is indeterminate, neither a
    finite nor an infinite eigenvalue. Such a pair is only a candidate: a regular pencil near
    singularity can show one, so the sampled rank of L + s M decides. A regular pencil with
    infinite eigenvalues has beta = 0 and alpha != 0, and is not concerned."""
    from ..errors import RankError
    n = a.size
    eps = np.finfo(float).eps
    size = max(float(np.abs(a).max(initial=0.0)), float(np.abs(b).max(initial=0.0)))
    if not n or not np.any((np.abs(a) <= 100 * n * eps * size) & (np.abs(b) <= 100 * n * eps * size)):
        return
    singular, ratio = numerically_singular_pencil(L, M, 10 * n * eps)
    if singular:
        raise RankError(f"pencil L + s M{f' [{label}]' if label else ''} is singular: "
                        f"sigma_min/sigma_max <= {ratio:.1e} at {len(PENCIL_SHIFTS)} independent s",
                        why="its determinant vanishes for every s, so it has no discrete spectrum: "
                            "QZ returns an indeterminate pair alpha = beta = 0, and the other "
                            "pairs depend on rounding",
                        fix="an unknown is undetermined or two equations are dependent: add the "
                            "missing condition or gauge")


def _row_max(A, mask=None) -> np.ndarray:
    """Largest |entry| of each row of A (dense or sparse), over the columns of ``mask`` if given."""
    if sp.issparse(A):
        A = abs(sp.csr_matrix(A))
        if mask is not None:
            A = A[:, np.flatnonzero(mask)]
        return np.asarray(A.max(axis=1).toarray()).ravel() if A.shape[1] else np.zeros(A.shape[0])
    A = np.abs(np.asarray(A))
    if mask is not None:
        A = A[:, mask]
    return A.max(axis=1, initial=0.0)


def _col_nonzero(A) -> np.ndarray:
    return (np.asarray(abs(sp.csc_matrix(A)).max(axis=0).toarray()).ravel() > 0 if sp.issparse(A)
            else np.asarray(A).any(axis=0))


#: A row whose ratio |L| / |M| is below UNIT_FLOOR times the median ratio of its row group does
#: not set the eigenvalue unit: the last rows of a truncated Chebyshev operator hold
#: only the zeroth-order term, so s u = u'' + a u with a = 1e-16 (or (r - 20) u at r = 20, where the
#: coefficient cancels to rounding) set the unit to |a| and every finite mode was removed.
#: Applied only within the row groups of a model's pencil (``pencil_groups``), never to a bare pencil.
UNIT_FLOOR = 1e-8
#: UNIT_FLOOR applies to a row group only when at least UNIT_FLOOR_MIN_ROWS of its rows carry an M
#: entry above rounding (n eps of the group's largest M row); the median is taken over those rows.
#: With fewer, the group keeps every row as a bare pencil does (review r052h4_adv, A: F733's pencil
#: J = -I, M = diag(1, 1e-17) given as one group had its median set by the noise row; the genuine
#: rate 1 fell under the floor, the unit rose to the noise ratio and -1e17 came back finite, silent).
UNIT_FLOOR_MIN_ROWS = 3


def _lift_columns(aL, aM) -> np.ndarray:
    """Mask of the columns without M that enter only the rows with M (tau and lift unknowns)."""
    n = aL.shape[1]
    P = np.diff(sp.csr_matrix(aM).indptr) > 0
    Q = np.diff(sp.csc_matrix(aM).indptr) > 0
    outside = np.diff(sp.csc_matrix(sp.csr_matrix(aL)[np.flatnonzero(~P)]).indptr) > 0 \
        if (~P).any() else np.zeros(n, bool)
    return ~Q & ~outside


def _abs_csc(A):
    a = abs(sp.csc_matrix(A)) if sp.issparse(A) else sp.csc_matrix(np.abs(np.asarray(A)))
    a.eliminate_zeros()
    return a


def eigen_scale(L, M, row_groups=None) -> float:
    """Unit of the eigenvalue of L + s M: the smallest, over the rows where M has an entry, of
    (largest |L| entry over the columns where M has an entry) / (largest |M| entry).

    The tau and boundary rows (no M) and the tau columns (no M) are left out, so the number scales
    as the eigenvalue does: exactly by c when the physical rows of L are multiplied by c (a change of
    time unit), by 1/H^2 for a diffusion operator whose coordinate is stretched by H, and not at all
    when an equation is multiplied by a constant (the ratio is taken row by row).

    A row with M whose L entries all lie on columns without M (s u = kappa dz(q) with q = dz(u), a
    first-order form) takes its ratio over the columns without M that are not tau or
    lift columns: it gave no ratio before, and the unit was 1.0 in any units. A row whose ratio is
    below UNIT_FLOOR times the median ratio of its row group (``row_groups``: one integer per row;
    all rows with M form one group when not given; the median over the rows whose M is above
    rounding, and only when UNIT_FLOOR_MIN_ROWS of them remain) is left out: a truncation row that holds only a
    near-zero zeroth-order coefficient is not the slowest physical rate. Without
    ``row_groups`` (a bare pencil) no row is left out: the rows share no physical rate, so a median
    means nothing. 1.0 when no row gives a ratio. The unit is invariant under a scaling of the columns of each unknown only
    after :func:`unit_column_factors` (``balance_factors`` applies them first)."""
    aL, aM = _abs_csc(L), _abs_csc(M)
    Q = np.diff(aM.indptr) > 0
    mq = _row_max(aM)
    P = mq > 0
    lq = _row_max(aL, Q)
    if (P & (lq == 0)).any():
        other = ~Q & ~_lift_columns(aL, aM)
        if other.any():
            lo = _row_max(aL, other)
            lq = np.where(lq > 0, lq, lo)
    rho = np.full(mq.shape, np.nan)
    rho[P] = lq[P] / mq[P]
    ok = P & (rho > 0) & np.isfinite(rho)
    if not ok.any():
        return 1.0
    keep = ok.copy()
    if row_groups is not None:
        # the floor needs rows that share one physical rate (the rows of one equation component);
        # the rows of a bare pencil share nothing, and a median over two or three of them is set by
        # the fast rows: L = -diag(1, 1e16), M = I lost its slow row and kept 1e16 as finite, and a
        # rounding-noise row of M (5e16) and a genuine 1e13 row discarded the genuine rate 1, so the
        # infinite eigenvalue of the noise row came back finite
        # the median over the rows whose M is above rounding of the group's M only, and only with
        # UNIT_FLOOR_MIN_ROWS of them: a noise row of M (a huge ratio) or a lone fast row set the
        # median of a small group otherwise (review r052h4_adv, A); a group without enough
        # genuine rows keeps every row, as a bare pencil
        g = np.asarray(row_groups)
        n_eps = mq.shape[0] * np.finfo(float).eps
        for gid in np.unique(g[ok]):
            sel = ok & (g == gid)
            genuine = sel & (mq > n_eps * float(mq[sel].max()))
            if int(genuine.sum()) < UNIT_FLOOR_MIN_ROWS:
                continue
            med = float(np.median(rho[genuine]))
            keep[sel] = rho[sel] >= UNIT_FLOOR * med
    # the smallest ratio: the slowest physical row sets the unit, so the rule (a row of M
    # below n eps of its L row, after balancing, is numerically zero) now reads "an eigenvalue more
    # than 1/(n eps) times the slowest scale cannot be told from infinity". A row of M at rounding
    # level (1e-17 where the exact M has a zero row, a huge ratio) never sets the unit, even
    # beside a genuine 1e13 row (test_f7: a median there made the noise row count as mass)
    return float(rho[keep].min())


#: Column groups whose unit factors (from :func:`unit_column_factors`) span no more than
#: COLUMN_FREE are left as given: a pencil whose unknowns are in
#: comparable units is solved as before, bit for bit. Measured: an impedance of 1e6
#: between two unknowns lost nothing, 1e7 lost 10 of 16 modes.
COLUMN_FREE = 1e4


def pencil_groups(gm) -> tuple[np.ndarray, np.ndarray]:
    """(row groups, column groups) of a ``GroupMatrices``: one integer per row for each (equation,
    component, kind) and per column for each (unknown, component, kind), the blocks a change of
    unit or a factor on an equation scales as a whole."""
    def ids(items):
        keys: dict = {}
        return np.array([keys.setdefault((a, tuple(np.ravel(b)) if b is not None else b, c),
                                         len(keys)) for a, b, c in items], dtype=np.int64)
    return ids(gm.rows), ids(gm.cols)


def _infer_groups(aL, aM) -> tuple[np.ndarray, np.ndarray]:
    """Groups of a bare pencil: rows with and without M; columns with M, tau/lift columns, and the
    other columns without M (auxiliary unknowns such as a flux, a pressure)."""
    P = np.diff(sp.csr_matrix(aM).indptr) > 0
    Q = np.diff(aM.indptr) > 0
    lift = _lift_columns(aL, aM)
    rg = np.where(P, 0, 1).astype(np.int64)
    cg = np.where(Q, 0, np.where(lift, 1, 2)).astype(np.int64)
    return rg, cg


def unit_column_factors(L, M, groups=None, *, every: bool = False) -> np.ndarray:
    """Factor of each column of L + s M that puts the column groups in comparable units.

    A two-sided balance of the group blocks by a least-squares fit of logarithms: with
    the largest |entry| of each block (row group I, column group J) of L and of M, the logarithms
    r_I, c_J and m that best fit log max|L_IJ| = r_I + c_J and log max|M_IJ| = r_I + c_J - m (least
    squares) are found; the factor of group J is exp(c_J) relative to the median group carrying M,
    applied to every group when the factors span more than COLUMN_FREE, to none otherwise. A
    change of unit of an unknown, a factor on an equation or a
    change of time unit shifts r, c and m exactly, so the balanced pencil does not depend on them
    (velocity and stress of a steel rod in SI units, impedance 4e7, lost every leading
    mode). Using the largest entry of each block keeps near-zero coefficients (rounding residues,
    1e-16 terms) from moving the fit. Tau and lift columns are left to :func:`balance_factors`.
    ``groups``: (row groups, column groups) from :func:`pencil_groups`; inferred from the structure
    of M when not given (:func:`_infer_groups`), which separates auxiliary unknowns without M but not
    two unknowns that both carry M. ``every``: the factors whatever their span (no COLUMN_FREE
    band): the exact unit of each unknown, for judgements that must not depend on units at all
    (the significance of an unknown in the spectral-tail test)."""
    aL, aM = _abs_csc(L), _abs_csc(M)
    n = aL.shape[1]
    rg, cg = _infer_groups(aL, aM) if groups is None else (np.asarray(groups[0]),
                                                            np.asarray(groups[1]))
    lift = _lift_columns(aL, aM)
    _, rg = np.unique(rg, return_inverse=True)
    _, cg = np.unique(cg, return_inverse=True)
    nr, nc = int(rg.max(initial=-1)) + 1, int(cg.max(initial=-1)) + 1
    out = np.ones(n)
    if nc < 2:
        return out

    def cells(a):
        c = a.tocoo()
        ok = ~lift[c.col] & (c.data > 0)
        key = rg[c.row[ok]] * nc + cg[c.col[ok]]
        mx = np.zeros(nr * nc)
        np.maximum.at(mx, key, c.data[ok])
        idx = np.flatnonzero(mx)
        return idx // nc, idx % nc, np.log(mx[idx])

    rows, rhs = [], []
    for (I, J, v), with_m in ((cells(aL), 0.0), (cells(aM), -1.0)):
        for i, j, x in zip(I, J, v, strict=True):
            e = np.zeros(nr + nc + 1)
            e[i], e[nr + j], e[-1] = 1.0, 1.0, with_m
            rows.append(e)
            rhs.append(x)
    if not rows:
        return out
    sol = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    c = sol[nr:nr + nc]
    used = np.zeros(nc, bool)
    used[np.unique(cg[~lift])] = True
    withM = np.zeros(nc, bool)
    withM[np.unique(cg[np.diff(aM.indptr) > 0])] = True
    ref_set = c[used & withM] if (used & withM).any() else c[used]
    if not ref_set.size:
        return out
    # all or nothing: the full factors when the groups in use span more than COLUMN_FREE, none
    # otherwise (a band applied to each group about the median left an impedance of 1e8 split
    # as 1e4 on each side, unbalanced)
    span = float(np.exp(c[used].max() - c[used].min()))
    if span <= COLUMN_FREE and not every:
        return out
    ref = float(np.median(ref_set))
    f = np.where(used, np.exp(c - ref), 1.0)
    return f[cg]


#: Scale factors of :func:`balance_pencil` within [1/BALANCE_FREE, BALANCE_FREE] are not applied,
#: and larger ones only beyond it: a pencil already in units near its own is solved as in 0.3.0,
#: bit for bit. Measured: applying every factor moved a marginal index-2 Jordan pair at
#: infinity of pipe flow (m = 0) across the n eps rank line, where it came back as a finite pair
#: +-8e12; with 1e4 a residual imbalance cost up to 3e-9 relative on s u = c u'' (Neumann, SI
#: lengths) and 5e-10 on a random pencil; with 1e2 (1e4 on the lift columns, which move such
#: Jordan pairs most) the worst of 42 scalings is 1.6e-11.
BALANCE_FREE = 1e2


def _beyond(f: float, free: float = BALANCE_FREE) -> float:
    """The part of a scale factor beyond [1/free, free] (1.0 inside it)."""
    return float(f / min(max(f, 1.0 / free), free))


def balance_factors(L, M, free: float = BALANCE_FREE,
                    groups=None) -> tuple[float, np.ndarray, np.ndarray]:
    """(mu, dc, r) of :func:`balance_pencil`, for a dense or sparse pencil; ``free``: an eigenvalue
    unit within [1/free, free] is not applied, nor a lift-column factor within [1/free^2, free^2]
    (1.0: every factor). The lift columns get the wider band: a factor of 127 on them was enough
    to move a marginal Jordan pair at infinity of the pipe-flow tutorial (m = k = 1) from removed
    to kept as an ambiguous finite 2.6e13. The column groups are first put in comparable units
    (:func:`unit_column_factors`, ``groups``), with their own band COLUMN_FREE whatever ``free``.
    ``groups = (row groups, None)``: the row groups set the unit only (UNIT_FLOOR of
    :func:`eigen_scale`), the columns are grouped as for a bare pencil (the pencil of a
    ``DynamicalSystem`` built from a model, whose rows are known but not its column kinds)."""
    n = L.shape[0]
    def beyond(f: float) -> float:
        return _beyond(f, free)
    aL, aM = _abs_csc(L), _abs_csc(M)
    dg = unit_column_factors(aL, aM, None if groups is None or groups[1] is None else groups)
    if np.any(dg != 1.0):
        inv = sp.diags(1.0 / dg)
        aL, aM = (aL @ inv).tocsc(), (aM @ inv).tocsc()
    mu = beyond(eigen_scale(aL, aM, None if groups is None else groups[0]))
    P = np.diff(aM.tocsr().indptr) > 0              # rows with an M entry
    Q = np.diff(aM.indptr) > 0                      # columns with an M entry
    dc = np.ones(n)
    if P.any() and (~Q).any():
        # typical size of each row: its largest entry over the columns with M (and mu M on the
        # rows with M); rows without any such entry (a gauge on a Lagrange unknown) do not count
        t = _row_max(aL, Q)
        t[P] = np.maximum(t[P], mu * _row_max(aM)[P])
        # only the columns that enter the rows with M alone (tau and lift unknowns); a column that
        # also enters a row without M (pressure, in the continuity row) is left as given
        lift = np.flatnonzero(_lift_columns(aL, aM))
        if lift.size:
            tt = np.where(t > 0, t, np.inf)
            sub = sp.diags(1.0 / tt) @ aL[:, lift]
            v = np.asarray(sub.max(axis=0).toarray()).ravel()
            dc[lift] = [_beyond(x, free * free) if x > 0 else 1.0 for x in v]
    rL = _row_max(aL @ sp.diags(1.0 / dc))
    rM = mu * _row_max(aM @ sp.diags(1.0 / dc))
    r = np.maximum(rL, rM)
    return mu, dc * dg, np.where(r > 0, r, 1.0)


def balance_pencil(Ld: np.ndarray, Md: np.ndarray, free: float = BALANCE_FREE, groups=None):
    """(Le, Me, mu, dc, r): the dense pencil L + s M written as R^-1 (L + (mu sigma) M) C^-1, with
    s = mu sigma, Le = R^-1 L C^-1 and Me = mu R^-1 M C^-1, every row of [Le, Me] of largest entry 1.

    QZ is backward stable in the norm of the whole pencil. Rows are equilibrated (audit invariance: an equation written times 1e-8 lost 8 digits), but with the eigenvalue in its own
    unit a physical row of size kappa/H^2 sat beside O(1) tau and boundary rows: s T = kappa T'' in
    SI units lost 3 digits (kappa = 1.4e-7, H = 4 km), and with s = c u'' at c = 1e16 the M rows fell
    below n eps of the L rows and every finite mode was removed as infinite (hunt).
    Four steps, so that the balanced pencil is the same, to rounding, after multiplying an
    equation by a constant, rescaling the eigenvalue, changing the unit of an unknown or
    stretching a coordinate: the column groups (unknowns) are put in comparable units
    (:func:`unit_column_factors`); mu = eigen_scale(L, M) puts the eigenvalue in the
    unit of the slowest physical row; each column without M that enters only the rows with M (a
    tau or lift unknown, whose size is free) is divided by its largest entry relative to the
    typical size of those rows (their largest entry on the columns with M, and mu M), so it
    follows the eigenvalue unit; each row is then divided by its largest entry. A column without M
    that also enters a row without M (pressure, in the continuity row) is left to the first step.
    Each factor is applied only beyond its band (BALANCE_FREE, COLUMN_FREE; :func:`_beyond`), so
    a pencil in units near its own is solved as in 0.3.0. Within a group the columns that carry M
    are left as given (their equilibration compounds the range of M on Chebyshev operators). Right
    vectors of L + s M are C^-1 y = y / dc; left vectors are R^-1 z = z / r."""
    mu, dc, r = balance_factors(Ld, Md, free, groups)
    r = r[:, None]
    return Ld / dc / r, (mu * Md) / dc / r, mu, dc, r


def _row_residuals(Lf, Mf, sigma, Y) -> np.ndarray:
    """Largest row-wise backward residual of each balanced pair: max_i |((Lf + sigma Mf) y)_i| /
    ((||Lf_i||_1 + |sigma| ||Mf_i||_1) ||y||_inf) (the residual relative to the whole
    pencil could not see an error that lived in rows 1e-8 of its norm)."""
    if not Y.shape[1]:
        return np.zeros(0)
    R = np.abs(Lf @ Y + (Mf @ Y) * sigma[None, :])
    nl = np.abs(Lf).sum(axis=1)[:, None]
    nm = np.abs(Mf).sum(axis=1)[:, None]
    den = (nl + np.abs(sigma)[None, :] * nm) * np.abs(Y).max(axis=0)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(den > 0, R / den, 0.0)
    return q.max(axis=0)


#: Decoupled parts of a pencil (blocks of a block-diagonal form under row and column
#: permutations) whose eigenvalue units differ by more than SPLIT_SPAN are solved one by one.
SPLIT_SPAN = 1e4


def _decoupled_parts(L, M) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """[(rows, columns)] of the connected parts of the pattern of |L| + |M| (rows and columns as
    the two sides of a bipartite graph), or None when there is one part or a part is not square."""
    from scipy.sparse.csgraph import connected_components
    n = L.shape[0]
    B = sp.csr_matrix((_abs_csc(L) + _abs_csc(M)) > 0, dtype=float)
    G = sp.bmat([[None, B], [B.T, None]]).tocsr()
    k, lab = connected_components(G, directed=False)
    if k < 2:
        return None
    parts = []
    for c in range(k):
        rows = np.flatnonzero(lab[:n] == c)
        cols = np.flatnonzero(lab[n:] == c)
        if rows.size != cols.size:
            return None
        if rows.size:
            parts.append((rows, cols))
    return parts if len(parts) > 1 else None


def _qz(Ld, Md, left, label, groups):
    """Every QZ pair of the dense pencil, on the pencil balanced by :func:`balance_pencil`:
    (alpha in the caller's unit, beta, right vectors, left vectors or None, mu, dc), with
    s = alpha / beta. A singular pencil is refused (:func:`refuse_singular_pencil`)."""
    Le, Me, mu, dc, r = balance_pencil(Ld, Md, groups=groups)
    out = sl.eig(-Le, Me, left=left, right=True, homogeneous_eigvals=True)
    (a, b), *vecs = out
    if left:
        VL, VR = vecs
        VL = VL / r            # y^H (L + s M) = 0  <=>  (D^-1 y)^H D (L + s M) = 0, D = 1/r
    else:
        VL, VR = None, vecs[0]
    VR = VR / dc[:, None]      # (L + s M) C^-1 y = 0  <=>  x = C^-1 y
    refuse_singular_pencil(Le, Me, a, b, label)
    return a * mu, b, VR, VL, mu, dc


def _qz_parts(Ld, Md, parts, left, label, groups):
    """Every QZ pair of a block-diagonal pencil, part by part (the eigenvalues of a block-diagonal
    pencil are those of its blocks), in the indexing of the whole pencil: (alpha, beta, right
    vectors, left vectors or None, log lines); None when a part has no M (its determinant is
    constant: the whole-pencil path decides between regular and singular) or when the units of
    the parts lie within SPLIT_SPAN of each other. Only the QZ runs part by part: which pairs are
    infinite is decided afterwards on the whole pencil (:func:`solve_dense`), since the rank of M
    is a property of the whole pencil in one eigenvalue unit (judged part by part, the
    root 1e16 of L = -diag(1, 1e16), M = I was finite in its own part's unit, while the same
    pencil written L = -I, M = diag(1, 1e-16) is numerically singular)."""
    n = Ld.shape[0]
    if any(not Md[np.ix_(r, c)].any() for r, c in parts):
        return None
    sub = []
    for r, c in parts:
        g = None if groups is None else (np.asarray(groups[0])[r], np.asarray(groups[1])[c])
        Lp, Mp = Ld[np.ix_(r, c)], Md[np.ix_(r, c)]
        sub.append((Lp, Mp, g, balance_factors(Lp, Mp, free=1.0, groups=g)[0]))
    units = [u for *_, u in sub]
    if max(units) / max(min(units), np.finfo(float).tiny) <= SPLIT_SPAN:
        return None
    a = np.zeros(n, dtype=complex)
    b = np.zeros(n, dtype=complex)
    VR = np.zeros((n, n), dtype=complex)
    VL = np.zeros((n, n), dtype=complex) if left else None
    log = [f"{len(parts)} decoupled parts (block-diagonal under row and column permutations) "
           f"with eigenvalue units {min(units):.3e} .. {max(units):.3e}, QZ run on each part (more "
           "than SPLIT_SPAN apart: one QZ in a single unit would lose the fast or the slow modes); "
           "the finite/infinite split is decided on the whole pencil"]
    pos = 0
    for i, ((r, c), (Lp, Mp, g, u)) in enumerate(zip(parts, sub, strict=True)):
        ap, bp, vr, vl, mu, _dc = _qz(Lp, Mp, left, label, g)
        k = ap.size
        cols = np.arange(pos, pos + k)
        a[cols], b[cols] = ap, bp
        VR[np.ix_(c, cols)] = vr
        if left:
            VL[np.ix_(r, cols)] = vl
        log.append(f"part {i + 1} ({r.size} rows): eigenvalue unit {u:.3e}"
                   + (f", QZ ran on s / {mu:.3e}" if mu != 1.0 else ""))
        pos += k
    return a, b, VR, VL, log


def solve_dense(L, M, *, left: bool = False, label: str = "", groups=None,
                _split: bool = True) -> EVPResult:
    """All eigenvalues by the QZ algorithm (scipy.linalg.eig) on the balanced pencil
    (:func:`balance_pencil`), infinite ones counted and removed. ``groups``: (row groups, column
    groups) of the pencil (:func:`pencil_groups`), for the balance of the units of the unknowns.
    Decoupled parts whose units are more than SPLIT_SPAN apart go through QZ one by one; the
    finite/infinite split is always decided on the whole pencil (:func:`_finite_eigenvalues`).
    ``_split`` (internal): False runs one QZ on the whole pencil."""
    Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
    Md = M.toarray() if sp.issparse(M) else np.asarray(M)
    _require_mass(Md, Ld)
    parts = _decoupled_parts(Ld, Md) if _split else None
    split = None if parts is None else _qz_parts(Ld, Md, parts, left, label, groups)
    if split is None:
        a, b, VR, VL, mu, dc = _qz(Ld, Md, left, label, groups)
        head = []
    else:
        a, b, VR, VL, head = split
        mu, dc = 1.0, None
    # the finite/infinite split on the whole pencil balanced with every factor (free = 1): QZ ran
    # with the factors beyond BALANCE_FREE only, but the split must not depend on the units at all
    # (a mass row at rounding level beside its L row is judged in the unit of the slowest row)
    Lf, Mf, muf, dcf, _rf = balance_pencil(Ld, Md, free=1.0, groups=groups)
    finite, note, amb, _kept = _finite_eigenvalues(a / muf, b, Lf, Mf, Md, unit=muf)
    if mu != 1.0:
        note += f"; QZ ran on s / {mu:.3e} (balance_pencil)"
    if dc is not None and np.any(dc != 1.0) and np.any(unit_column_factors(Ld, Md, groups) != 1.0):
        note += "; unknowns put in comparable units first (unit_column_factors)"
    w = a[finite] / b[finite]
    V = VR[:, finite]
    res = np.maximum(_residuals(Ld, Md, w, V), _row_residuals(Lf, Mf, w / muf, V * dcf[:, None]))
    w, V, res, rnote = _refine_pairs(Ld, Md, Lf, Mf, muf, dcf, w, V, res)
    r = EVPResult(w, V, res, "dense QZ (scipy.linalg.eig)", label, int((~finite).sum()),
                  VL[:, finite] if left else None)
    r.infinite_ambiguous = amb
    r.unit = muf
    r.log += head + [note] + ([rnote] if rnote else [])
    return r


#: A finite QZ pair whose row-wise backward residual (:func:`_row_residuals`) exceeds this is
#: refined by Newton on the pencil equilibrated at its own eigenvalue (:func:`_refine_pairs`).
REFINE_RESIDUAL = 1e-10
#: At most this many pairs are refined in one solve (each costs one dense factorisation).
REFINE_MAX = 16
#: Newton steps per refined pair.
REFINE_STEPS = 4
#: A refined value that moved more than this fraction of the distance from its QZ value to the
#: nearest other eigenvalue left the basin of the pair QZ meant: the refinement is rejected.
REFINE_BASIN = 0.5


def _refine_pairs(Ld, Md, Lf, Mf, muf, dcf, w, V, res):
    """(w, V, residuals, log sentence or ""): the finite pairs whose row residual exceeds
    REFINE_RESIDUAL, refined by Newton on the eigenpair (bordered system, normalisation fixed by
    the QZ vector) on the fully balanced pencil with its rows equilibrated at that eigenvalue.

    QZ is backward stable in the norm of the whole balanced pencil, in one eigenvalue unit (the
    slowest row): an eigenvalue far beyond that unit carries an error of rounding times the ratio
    of the units (review r051s2_adv, C3: a genuine 1e-8 mass row, L = -diag(1, 2, 1e5) V,
    M = diag(1, 1, 1e-8) V, gave 9.9997e12 for 1e13 at t = 1 and 1e12, exact at t = 1e-12). Each
    row equilibrated at the eigenvalue itself (|L_i| + |s| |M_i|) puts the pair in its own unit,
    so Newton restores the digits in every unit. A step is kept only when the row residual
    decreases; pairs QZ resolved (the usual case) are returned bit for bit.

    Newton converges to the eigenpair nearest its start, which is not the one QZ meant when the
    QZ error exceeds the gap to a neighbour (review r052h_adv, 2a: the cluster
    1e13 (1, 1 + 1e-9, 1 + 2e-9) at unit 1e-12 gave two pairs on 1 + 2e-9 and lost 1 + 1e-9; 2b:
    a spurious Orr-Sommerfeld pair jumped onto its neighbour). A refined value is rejected, and
    the QZ pair kept with its own residual, when it moved more than half the distance from its
    QZ value to the nearest other eigenvalue, or when it lands within its uncertainty of another
    eigenvalue (that uncertainty: the larger of its move and n times its row residual times
    |s|). The refinement runs in complex arithmetic (a real QZ vector of a real pencil may
    refine to a complex one). The sentence names the pairs left above REFINE_RESIDUAL (beyond
    REFINE_MAX, or rejected) with their worst residual."""
    over = np.flatnonzero(res > REFINE_RESIDUAL)
    if not over.size:
        return w, V, res, ""
    over = over[np.argsort(-res[over], kind="stable")]
    bad, skipped = over[:REFINE_MAX], over[REFINE_MAX:]
    w_in, V_in = w, V
    w0 = np.asarray(w, dtype=complex)
    w, V, res = w0.copy(), np.asarray(V, dtype=complex).copy(), res.copy()
    n = Lf.shape[0]
    aL = np.abs(Lf).max(axis=1)
    aM = np.abs(Mf).max(axis=1)
    before, done = float(res[bad].max()), []
    new = {}
    for i in bad:
        sig = complex(w[i]) / muf
        y = V[:, i] * dcf
        nrm = float(np.linalg.norm(y))
        if not nrm > 0 or not np.isfinite(sig):
            continue
        c = y / nrm ** 2                                  # c^H y = 1 fixes the scale
        best = (float(res[i]), sig, y)
        for _ in range(REFINE_STEPS):
            d = 1.0 / np.maximum(aL + abs(sig) * aM, np.finfo(float).tiny)
            K = np.zeros((n + 1, n + 1), dtype=complex)
            K[:n, :n] = (Lf + sig * Mf) * d[:, None]
            K[:n, n] = (Mf @ y) * d
            K[n, :n] = c.conj()
            rhs = -np.concatenate([((Lf + sig * Mf) @ y) * d, [c.conj() @ y - 1.0]])
            try:
                step = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            y, sig = y + step[:n], sig + step[n]
            rr = float(_row_residuals(Lf, Mf, np.array([sig]), y[:, None])[0])
            if rr < best[0]:
                best = (rr, sig, y)
            if abs(step[n]) <= 4 * np.finfo(float).eps * abs(sig):
                break
        if best[0] < res[i]:
            new[int(i)] = best
    # the basin and distinctness checks, against the QZ values and the other refined values
    rejected = []
    final = w0.copy()
    for i, (_rr, sig, _y) in new.items():
        final[i] = sig * muf
    for i, (rr, sig, y) in new.items():
        wi = sig * muf
        move = abs(wi - w0[i])
        others = np.delete(np.arange(w0.size), i)
        if others.size:
            gap = float(np.abs(w0[others] - w0[i]).min())
            unc = max(move, n * rr * abs(wi))
            near = float(np.abs(final[others] - wi).min())
            if move > REFINE_BASIN * gap or near <= unc:
                rejected.append(int(i))
                final[i] = w0[i]
                continue
        x = y / dcf
        res[i] = max(float(_residuals(Ld, Md, np.array([wi]), x[:, None])[0]), rr)
        w[i], V[:, i] = wi, x * (np.linalg.norm(V[:, i]) / np.linalg.norm(x))
        done.append(int(i))
    parts = []
    if done:
        parts.append(f"{len(done)} eigenvalue(s) refined by Newton on the pencil with its rows "
                     f"equilibrated at the eigenvalue itself (row residual of QZ up to {before:.1e} "
                     f"> REFINE_RESIDUAL = {REFINE_RESIDUAL:g}, after {float(res[done].max()):.1e})")
    if rejected:
        parts.append(f"{len(rejected)} refinement(s) rejected (Newton moved more than half the "
                     "distance to the nearest other eigenvalue, or landed within its uncertainty "
                     "of another eigenvalue: a cluster closer than the QZ error); their QZ values "
                     f"are kept with row residual up to {float(res[rejected].max()):.1e}")
    stuck = [int(i) for i in bad if int(i) not in new]
    if stuck:
        parts.append(f"{len(stuck)} pair(s) above REFINE_RESIDUAL whose Newton refinement did not "
                     f"lower the residual, kept as QZ gives them (row residual up to "
                     f"{float(res[stuck].max()):.1e})")
    if skipped.size:
        parts.append(f"{skipped.size} pair(s) above REFINE_RESIDUAL not refined (REFINE_MAX = "
                     f"{REFINE_MAX}), row residual up to {float(res[skipped].max()):.1e}")
    if not done:
        # nothing changed: the values and vectors as given (bit for bit)
        return w_in, V_in, res, "; ".join(parts)
    return w, V, res, "; ".join(parts)


def _finite_eigenvalues(a: np.ndarray, b: np.ndarray, Le: np.ndarray, Me: np.ndarray,
                        Md: np.ndarray, unit: float = 1.0, info: dict | None = None):
    """(mask of the finite eigenvalues alpha/beta of the QZ pairs, the sentence for the log, the
    moduli of the pairs removed as infinite on numerical rank alone, the moduli of the pairs kept
    as finite although they are ambiguous).

    A pair is "under the threshold" when beta = 0 exactly, or when |beta| <= INF_TOL |alpha|
    after scaling by ||L|| / ||M|| (rows equilibrated). A regular pencil has at least
    n - rank(M) infinite eigenvalues (more with Jordan blocks at infinity) and none when M is
    nonsingular, so the threshold alone does not decide (earlier versions: L = -diag(1, 1e13),
    M = I lost its exact eigenvalue 1e13 as infinite).

    The numerical rank of M counts the singular values of Me above n eps sigma_max(Me), where Me
    is M with each row divided by the largest entry of that row in L or M (the rows of the pencil
    equilibrated together, as for QZ). D (L + s M) has the eigenvalues of L + s M for every positive
    diagonal D and gives the same Me, so the rank no longer depends on the scale of each equation.
    Two earlier versions did: the rank of M as given
    depended on the scale of each equation, so L = -I, M = diag(1, 1e-17) lost its
    root 1e17 while the same pencil with its second row times 1e17 kept it; the rank of M with each
    row divided by its own largest M entry turned a row of rounding noise
    (1e-17 ||M|| where the exact M has a zero row) into a row of order one. A row of M that is
    below n eps of the L entries of its row is numerically zero in either scaling; the pair it
    removes is reported as ambiguous (a finite eigenvalue that large cannot be told from infinity
    in double precision), with its modulus, in the log and in ``EVPResult.infinite_ambiguous``.
    Pairs with beta = 0, or removed by an exactly zero row or column of M, are infinite.

    With M of full rank every pair with beta != 0 is finite; the pairs under the threshold are
    named in the log. With M singular, a pair is infinite when beta = 0, when it is one of the
    n - rank(M) pairs of smallest |beta| / |alpha| under the threshold, or when its scaled
    |beta| / |alpha| is below n eps (the rank tolerance). The other pairs under the threshold
    (|beta| / |alpha| between n eps and INF_TOL) are kept as finite and named as ambiguous with
    their modulus. When fewer pairs are under the threshold than n - rank(M), the pairs of
    smallest |beta| / |alpha| that the rank says should be infinite are kept and named too.
    ``unit``: the eigenvalue unit of the balanced pencil (alpha / beta times ``unit`` is the
    eigenvalue); the moduli in the sentence and in the returned arrays are in the caller's unit.

    ``info`` (a dict, optional) receives ``nonsingular``: True when M has full numerical rank on
    the equilibrated pencil, so that no pair can be infinite (a caller then keeps
    every root, recomputing those QZ deflated to beta = 0)."""
    n = a.size
    eps = np.finfo(float).eps
    scale = max(_norm1(Le), 1e-300) / max(_norm1(Me), 1e-300)
    ratio = np.abs(b) * scale / np.maximum(np.abs(a), np.finfo(float).tiny)
    under = (b == 0) | (np.abs(b) * scale <= INF_TOL * np.abs(a))
    sv = sl.svdvals(Me) if n else np.zeros(0)
    rank_tol = n * eps
    rank = int(np.count_nonzero(sv > rank_tol * sv[0])) if n and sv[0] > 0 else 0
    deficiency = n - rank
    # null directions of M that are exact: zero rows or zero columns of M as given
    structural = max(int(np.count_nonzero(~Md.any(axis=1))), int(np.count_nonzero(~Md.any(axis=0)))) if n else 0
    rule = (f"|beta| <= {INF_TOL:.1e} |alpha| after scaling by ||L||/||M||, rows equilibrated; "
            f"M has numerical rank {rank} of {n} (singular values of M with the rows of the pencil "
            "equilibrated, above n eps sigma_max)")
    none = np.zeros(0)
    if info is not None:
        info["nonsingular"] = deficiency == 0
    if deficiency == 0:
        infinite = b == 0
        kept = under & ~infinite
        note = (f"{int(infinite.sum())} infinite eigenvalue(s) removed (beta = 0); M is "
                f"nonsingular ({rule}), so no other pair is infinite"
                + (f": {int(kept.sum())} pair(s) under the threshold kept as finite eigenvalues "
                   f"(|sigma| >= {unit * np.abs(a[kept] / b[kept]).min():.3e})" if kept.any() else ""))
        # beta = 0 with M nonsingular is a contradiction, not a proof: QZ deflated a pair whose
        # finite eigenvalue lies beyond the range of this unit (review r051s2_adv, B: four fast
        # modes, one unstable, were dropped with nothing reported). Named, and reported in the
        # ambiguous array with an unknown (infinite) modulus, so an unstable count is never
        # presented as exact
        amb_inf = np.full(int(infinite.sum()), np.inf) if infinite.any() else none
        if infinite.any():
            note += (f"; {int(infinite.sum())} of them with beta = 0 although M is nonsingular: "
                     "ambiguous (a finite eigenvalue beyond what QZ resolves in this unit cannot "
                     "be told from an infinite one; EVPResult.infinite_ambiguous)")
        return ~infinite, note, amb_inf, none
    order = np.argsort(np.where(under, ratio, np.inf), kind="stable")
    by_rank = np.zeros(n, bool)
    by_rank[order[:min(deficiency, int(under.sum()))]] = True
    infinite = (b == 0) | by_rank | (under & (ratio <= rank_tol))
    note = f"{int(infinite.sum())} infinite eigenvalue(s) removed ({rule})"
    # pairs removed on numerical rank alone: beyond the exact null directions (zero rows or columns
    # of M). A pair with beta = 0 exactly counts too when no exact null direction accounts for it:
    # QZ deflates beta to 0 for a finite eigenvalue far beyond the unit (J = diag(c, 1 + c, 1e8 + c)
    # V, M = V at c = 1e-12 removed 1e8 with nothing reported: review r051s2_adv, C1);
    # its modulus is then unknown (inf)
    soft = infinite
    n_soft = max(0, int(infinite.sum()) - structural)
    amb_inf = none
    if n_soft:
        idx = np.nonzero(soft)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            mod = np.where(b[idx] != 0, np.abs(a[idx] / np.where(b[idx] != 0, b[idx], 1.0)), np.inf)
        # an exact zero row gives beta at rounding level (the largest moduli): the smallest moduli
        # are the ones only the numerical rank removed
        order_ = np.argsort(mod, kind="stable")[:n_soft]
        amb_inf = unit * np.sort(mod[order_])
        note += (f"; {n_soft} of them removed on numerical rank alone (M has {deficiency} "
                 f"direction(s) below n eps, {structural} exact zero row(s)/column(s)): ambiguous, "
                 "a finite eigenvalue of modulus "
                 f"{amb_inf.min():.3e} .. {amb_inf.max():.3e} cannot be told from an infinite one "
                 "in double precision (EVPResult.infinite_ambiguous)")
    amb = np.nonzero(under & ~infinite)[0]
    kept = none
    if amb.size:
        sizes = unit * np.abs(a[amb] / b[amb])
        kept = np.sort(sizes)
        note += (f"; {amb.size} pair(s) under the threshold beyond n - rank(M) = {deficiency}, with "
                 f"|beta|/|alpha| above n eps = {rank_tol:.1e}, are ambiguous (finite eigenvalues, "
                 "or a Jordan block at infinity) and are kept as finite eigenvalues of modulus "
                 f"{sizes.min():.3e} .. {sizes.max():.3e}")
    short = deficiency - int(under.sum())
    if short > 0:
        rest = np.argsort(np.where(infinite, np.inf, ratio), kind="stable")[:short]
        rest = rest[~infinite[rest]]
        if rest.size:
            sizes = unit * np.abs(a[rest] / b[rest])
            kept = np.sort(np.concatenate([kept, sizes]))
            note += (f"; M has {deficiency} null direction(s) but only {int(under.sum())} pair(s) "
                     f"are under the threshold: the {rest.size} pair(s) of smallest |beta|/|alpha| "
                     f"(modulus {sizes.min():.3e} .. {sizes.max():.3e}) are ambiguous and kept as "
                     "finite eigenvalues")
    return ~infinite, note, amb_inf, kept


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
    for attempt in range(2):
        try:
            lu = spla.splu((Ls + (shift / mu) * Ms).tocsc())
            op = spla.LinearOperator((n, n), matvec=lambda x, lu=lu: -lu.solve(Ms @ x),
                                     dtype=complex)
            nu, V = spla.eigs(op, k=n_modes, which="LM", tol=tol)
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
            nu, V = spla.eigs(op, k=kk, which="LM", tol=tol)
            nu = nu / mu
            V = V / dc[:, None]
            scale = max(np.abs(nu).max(initial=0.0), 1e-300)
            keep = np.abs(nu) > INF_TOL * scale
            w = shift + 1.0 / nu[keep]
            V = V[:, keep]
            n_inf = int((~keep).sum())
        sel = np.argsort(np.abs(w - complex(target)), kind="stable")[:n_modes]
        w, V = w[sel], V[:, sel]
    res = _residuals(L, M, w, V)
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
