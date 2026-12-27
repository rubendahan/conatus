"""Generic pseudo-arclength continuation with test functions (MatCont-style), for the bifurcation core.

The curve is H(z) = 0, H : R^{N+1} -> R^N (z gathers state, extra unknowns and the active
parameter(s)). From a converged point z_k with unit tangent t_k, predictor z_k + ds t_k, Newton
corrector on the bordered system [H_z ; t_k^T] (Keller 1977, Allgower & Georg 1990), next tangent
from [H_z ; t_k^T] t = (0, 1), oriented along t_k. This is the scheme of
``conatus.continuation.PseudoArclength`` without singling out a parameter, so the same driver
follows equilibria (z = (x, p)), periodic orbits (z = (u, T, p)) and codimension-2 curves
(z = (x, p1, p2) plus the minimally augmented test functions).

**Events.** Each test function φ_k(point) is evaluated at every accepted point; a sign change
between two points is an event. A test returns a number, or :class:`Factors`: the factors of a
characteristic product (eigenvalues, sums of eigenvalues, multipliers + 1, ...), whose sign is
that of the product of the factors above their declared rounding level (exact neutral modes are
left out and counted). The fold and LPC tests are located by a secant on the tangent component
until |t_p| <= fold_tol (resp. crossing_tol). Every other test is located by a safeguarded secant
(Illinois, with bisection when the bracket does not halve) on its sign bracket, until the bracket
is narrower than ``crossing_tol`` times the step: the size of the smallest factor depends on the
spectators and on the time unit, the sign change does not. Each iterate is one corrected point,
on the hyperplane of the step. The event reports the bracket and, for factors, the value at both
ends of the factor that changed sign, ``converged`` and, if False, the reason.

**Crossing count.** A curve may store ``data["crossing_count"]`` on each point (the number of
eigenvalues across the stability boundary) and give the driver the multiplicity of each event
kind. When the count changes by more than the located events explain (two crossings in one step,
which leave the sign of a product unchanged), the step is bisected until each part is explained;
a change left unexplained in a bracket narrower than ``crossing_tol`` times the step is reported
as an ``"unresolved crossing"`` event (``converged=False``), never dropped. A ``classify`` callback may relabel
or discard an event after location (e.g. a neutral saddle is not a Hopf point); discarded events
are kept in ``rejected`` with their reason, never dropped silently.

Settings: :class:`conatus.continuation.ContinuationSettings` (every step and tolerance explicit,
event budget/tolerances shown by ``explain()``). The weighted norm ‖z‖² = Σ w_i z_i² takes declared
weights (default 1, shown).
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..continuation.core import ContinuationSettings
from ..errors import ConvergenceError, OptionError
from .._repr import compact_repr

__all__ = ["CurvePoint", "CurveEvent", "Curve", "ArclengthDriver"]


@dataclass
class CurvePoint:
    """One accepted (or event) point of a curve: arclength, unknowns z, unit tangent, residual,
    corrector iterations, test-function values and per-curve data (eigenvalues, multipliers)."""
    __repr__ = compact_repr   # one line, arrays by shape

    s: float
    z: np.ndarray
    tangent: np.ndarray
    residual: float
    iterations: int
    tests: dict = dc_field(default_factory=dict)
    data: dict = dc_field(default_factory=dict)     # eigenvalues, multipliers, ... (per curve kind)
    status: str = "converged"
    factors: dict = dc_field(default_factory=dict)  # test name -> Factors (factor tests only)

    def explain(self) -> str:
        """The point in one sentence: arclength, residual, test functions."""
        tests = ", ".join(f"{k} = {v:.3g}" for k, v in self.tests.items()
                          if isinstance(v, (int, float)))
        return (f"curve point ({self.status}) at arclength s = {self.s:.6g}: residual "
                f"{self.residual:.1e} after {self.iterations} corrector iteration(s)"
                + (f"; test functions {tests}" if tests else "")
                + (f"; data: {', '.join(self.data)}" if self.data else "")
                + f"; unknowns of {np.size(self.z)} entries in .z")


def factor_test(factors: np.ndarray) -> float:
    """Test function built from the factors of a characteristic product: the sign of the product
    (accumulated phase, so nothing underflows) and the size |z| / (1 + |z|) of its smallest factor.

    Its value is the distance of the critical factor to zero. The product itself carries every
    other factor: adding decoupled stable variables moved a located event by 6e-4 and marked it
    converged (external review of 0.2.3). The function is flat where another factor is the
    smallest; ``locate`` then bisects its sign bracket."""
    z = np.asarray(factors, dtype=complex)
    if z.size == 0:
        return 1.0
    size = np.abs(z)
    if not np.all(size > 0):
        return 0.0
    return float(np.sign(np.cos(float(np.sum(np.angle(z))))) * np.min(size / (1.0 + size)))


@dataclass
class Factors:
    """Factors of a characteristic product, the value of a factor test function.

    ``values``: the factors (complex; the product is real). ``zero``: factors with |f| <= zero are
    at rounding level (an exactly neutral mode, e.g. a decoupled y' = 0): they are left out of the
    sign and counted in :attr:`zeros`, so a persistent neutral mode neither hides nor creates a
    sign change."""

    values: np.ndarray
    zero: float = 0.0
    #: absolute accuracy of a factor near 0, independent of the other factors (collocation
    #: multipliers: 10 max(|μ_triv − 1|, n eps)); 0 when the factors are exact to rounding of
    #: their own size (eigenvalues). Sets the location uncertainty of an event (LOCATION_REL).
    floor: float = 0.0
    #: per factor, the imaginary part below which the factor is real (its rounding band); None:
    #: 1e-8 of the largest factor (:func:`_crossing_index`). Set for eigenvalue factors, where a
    #: stiff spectator 1e8 made that level 1 and passed a complex factor with Im = 1 for a real
    #: one.
    imag_tol: np.ndarray | None = None

    def _split(self):
        z = np.asarray(self.values, dtype=complex).ravel()
        small = np.abs(z) <= self.zero
        return z[~small], int(small.sum())

    @property
    def zeros(self) -> int:
        """Number of factors at rounding level (left out of the sign)."""
        return self._split()[1]

    def signed(self) -> float:
        """Sign of the product of the factors above rounding level, times the smallest of them
        (the smallest positive float when every factor is at rounding level). Never 0."""
        z, _ = self._split()
        if z.size == 0:
            return np.finfo(float).tiny
        sg = float(np.sign(np.cos(float(np.sum(np.angle(z))))))
        return (sg or 1.0) * max(float(np.abs(z).min()), np.finfo(float).tiny)

    def real(self, everything: bool = False) -> np.ndarray:
        """The real factors above rounding level (``everything``: all of them), sorted
        (|Im f| <= 1e-8 |f|)."""
        z = np.asarray(self.values, dtype=complex).ravel() if everything else self._split()[0]
        r = z[np.abs(z.imag) <= 1e-8 * np.abs(z)].real
        return np.sort(r)


#: Number of factors each event kind moves across the stability boundary (crossing-count check).
#: An upper bound (a zero-Hopf point moves 2 on a fold curve, 1 on a Hopf curve).
MULTIPLICITY = {"fold": 1, "branch point": 1, "hopf": 2, "pd": 1, "ns": 2, "lpc": 1, "bpc": 1,
                "bt": 1, "zh": 2, "hh": 2}
#: A factor event is converged only when floor / (rate of change of its critical factor over the
#: step) is at most this fraction of the step (declared in ``conatus.tolerances.DECLARED``).
LOCATION_REL = 1e-6
#: Tests located on their value (unit tangent component), not on a sign bracket.
VALUE_TESTS = ("fold", "lpc")
#: Corrector polish (``ArclengthDriver(polish=k)``): after the scaled criterion is met,
#: up to k further Newton steps, each kept only when it lowers the scaled residual by at least this
#: factor (declared in ``conatus.tolerances.DECLARED``). No absolute floor (decision D-scales).
POLISH_DROP = 10.0


def _sign_change(fa: float, fb: float) -> bool:
    """A sign change from fa to fb (a step ending exactly on a root belongs to that interval)."""
    return bool(np.isfinite(fa) and np.isfinite(fb) and fa != 0 and np.sign(fa) != np.sign(fb))


def _assign(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """Indices j with zb[j[i]] matched to za[i], by the assignment of least total cost
    Σ |za_i − zb_j|^(1/2): a concave cost keeps a factor that did not move (a spectator) with
    itself rather than pairing the values in sorted order, which put a slow spectator between the
    two ends of the crossing factor."""
    from scipy.optimize import linear_sum_assignment
    i, j = linear_sum_assignment(np.sqrt(np.abs(za[:, None] - zb[None, :])))
    out = np.empty(za.size, dtype=int)
    out[i] = j
    return out


def _crossing_index(fa: Factors | None, fb: Factors | None) -> tuple[int, int] | None:
    """The factor that changed sign between two points: its indices (i, j) in ``fa.values`` and
    ``fb.values``, or None.

    All the factors are matched as complex numbers (:func:`_assign`); real ones are those with
    |Im f| <= ``Factors.imag_tol`` (when both ends give it) or else 1e-8 of the largest factor at
    both ends (a complex factor with |Im f| near 1e-8 |f|,
    a slow mode plus a stiff one, was counted as real at one end only: 0.3.1 review). A matched
    real factor counts when its sign changes or when it enters or leaves the rounding level, and
    not when it is at rounding level at both ends: the sign of an exactly neutral factor is noise
    (GPT review of 0.5.0, GP3). Of those, the one closest to 0."""
    if fa is None or fb is None:
        return None
    za = np.asarray(fa.values, dtype=complex).ravel()
    zb = np.asarray(fb.values, dtype=complex).ravel()
    if za.size != zb.size or za.size == 0 or za.size > 400:
        return None
    j = _assign(za, zb)
    zbj = zb[j]
    ta, tb = fa.imag_tol, fb.imag_tol
    if ta is not None and tb is not None and np.size(ta) == za.size and np.size(tb) == zb.size:
        real = (np.abs(za.imag) <= np.asarray(ta)) & (np.abs(zbj.imag) <= np.asarray(tb)[j])
    else:
        tiny = 1e-8 * max(float(np.abs(za).max()), float(np.abs(zbj).max()))
        real = (np.abs(za.imag) <= tiny) & (np.abs(zbj.imag) <= tiny)
    ra, rb = za.real, zbj.real
    ina, inb = np.abs(ra) <= fa.zero, np.abs(rb) <= fb.zero
    flip = np.flatnonzero(real & ~(ina & inb) & ((np.sign(ra) != np.sign(rb)) | (ina != inb)))
    if flip.size == 0:
        return None
    k = int(flip[np.argmin(np.abs(ra[flip]) + np.abs(rb[flip]))])
    return k, int(j[k])


def _crossing_pair(fa: Factors | None, fb: Factors | None) -> tuple[float, float] | None:
    """The factor that changed sign between two points (:func:`_crossing_index`): (value at a,
    value at b), real parts, or None."""
    ij = _crossing_index(fa, fb)
    if ij is None:
        return None
    return (float(np.asarray(fa.values, dtype=complex).ravel()[ij[0]].real),
            float(np.asarray(fb.values, dtype=complex).ravel()[ij[1]].real))


def _value(f: Factors, i: int) -> float:
    """Real part of factor i of f."""
    return float(np.asarray(f.values, dtype=complex).ravel()[i].real)


def _match(ref: np.ndarray, other: np.ndarray) -> np.ndarray | None:
    """Indices that reorder ``other`` onto ``ref`` (least total |ref_i − other_j|), or None."""
    if ref.size != other.size:
        return None
    from scipy.optimize import linear_sum_assignment
    _, j = linear_sum_assignment(np.abs(np.asarray(ref)[:, None] - np.asarray(other)[None, :]))
    return j


def flipped(ev: CurveEvent, values: np.ndarray, key: str, factors: Callable) -> np.ndarray | None:
    """Which factors changed sign across the final bracket of ``ev``.

    ``values``: the eigenvalues (or multipliers) at the located point, ``key``: where the bracket
    ends store them in ``point.data``, ``factors(values)``: the factors built from them (any shape).
    When the driver identified the critical factor (``ev.data["critical_factor"]``, its value at
    the located point, which is a bracket end), the mask holds that factor alone. Otherwise the
    ends are matched to ``values`` by least distance (the bracket is narrow) and a factor counts
    when it changes sign or enters or leaves the rounding level of the test, not when it is at
    rounding level at both ends (an exactly neutral factor: GPT review of 0.5.0, GP3). Returns a
    boolean array of the shape of ``factors(values)``, or None when the bracket ends are not
    stored or differ in size. Used to classify an event by the factor that crossed, not by the
    factor closest to 0 at the located point, which a slow spectator can be."""
    crit = ev.data.get("critical_factor")
    if crit is not None:
        d = np.abs(np.asarray(factors(np.asarray(values)), dtype=complex) - crit)
        if d.size and np.isfinite(d).any():
            return d <= np.nanmin(d)
    ends = ev.data.get("bracket_ends")
    if ends is None:
        return None
    zero = max((float(q.factors[ev.kind].zero) for q in ends if ev.kind in q.factors), default=0.0)
    out = []
    for q in ends:
        v = np.asarray(q.data.get(key, ()))
        j = _match(np.asarray(values), v)
        if j is None:
            return None
        out.append(np.real(factors(v[j])))
    ina, inb = np.abs(out[0]) <= zero, np.abs(out[1]) <= zero
    return (((out[0] < 0) != (out[1] < 0)) | (ina != inb)) & ~(ina & inb)


@dataclass
class CurveEvent:
    """A located sign change of a test function (``converged``/``reason`` tell how well)."""

    kind: str                         # "fold", "branch point", "hopf", "pd", "ns", "lpc", "bt", ...
    between: tuple[int, int]
    point: CurvePoint | None
    test_value: float | None
    converged: bool
    reason: str = ""
    detail: str = ""
    data: dict = dc_field(default_factory=dict)

    def explain(self, names: Mapping[str, int] | None = None) -> str:
        """One line: kind, location (``names``: label -> index in z), test value, residual."""
        loc = ""
        if self.point is not None and names:
            loc = " at " + ", ".join(f"{k} = {self.point.z[i]:.12g}" for k, i in names.items())
        conv = "" if self.converged else f" [not converged: {self.reason}]"
        val = "" if self.test_value is None else f", |test| = {abs(self.test_value):.1e}"
        if "bracket" in self.data:
            val = f", bracket {self.data['bracket']:.1e} of the step"
            if "crossing_factor" in self.data:
                f0, f1 = self.data["crossing_factor"]
                val += f", factor {f0:+.2e} -> {f1:+.2e} across it"
            if "rounding_band" in self.data:
                val += (f" (located on the factor itself: it is within the rounding level "
                        f"{self.data['rounding_band']:.1e} near the crossing)")
        res = "" if self.point is None else f", residual {self.point.residual:.1e}"
        crit = f" [located by {self.data['criterion']}]" if self.data.get("criterion") else ""
        return (f"  {self.kind}{loc}{conv} between points {self.between}{val}{res}"
                f"{(': ' + self.detail) if self.detail else ''}{crit}")


@dataclass
class Curve:
    """A continued curve: points, events, rejected events (with reason), corrector failures."""
    __repr__ = compact_repr   # one line, arrays by shape (as)

    kind: str
    names: dict                       # parameter/extra name -> index in z
    points: list = dc_field(default_factory=list)
    events: list = dc_field(default_factory=list)
    rejected: list = dc_field(default_factory=list)
    refused: list = dc_field(default_factory=list)
    stop_reason: str = ""
    settings: ContinuationSettings | None = None
    notes: list = dc_field(default_factory=list)
    context: Any = None               # the object that built the curve (system, orbit problem...)

    def column(self, name: str) -> np.ndarray:
        """Values of the named unknown (a parameter, ``T``, ``kappa``) along the curve."""
        return np.array([p.z[self.names[name]] for p in self.points])

    def events_of(self, kind: str) -> list:
        """The events of one kind (``"fold"``, ``"hopf"``, ``"pd"``, ...)."""
        return [e for e in self.events if e.kind == kind]

    def explain(self) -> str:
        """Range of every named unknown, stop reason, settings, events and rejected events."""
        cols = ", ".join(f"{k} in [{self.column(k).min():.6g}, {self.column(k).max():.6g}]"
                         for k in self.names)
        lines = [f"{self.kind} curve: {len(self.points)} points, {cols}; stop: {self.stop_reason}"]
        lines += ["  " + s for s in self.notes]
        if self.settings is not None:
            lines.append(self.settings.explain())
        lines.append(f"  corrector failures (step halved): {len(self.refused)}; "
                     f"max residual on the curve {max(p.residual for p in self.points):.1e}")
        lines += [e.explain(self.names) for e in self.events] or ["  no event detected"]
        for e, why in self.rejected:
            lines.append(f"  (rejected {e.kind} between {e.between}: {why})")
        return "\n".join(lines)


class ArclengthDriver:
    """Continuation of H(z) = 0 with test functions.

    ``H(z) -> (N,)``, ``Hz(z) -> (N, N+1)`` dense or sparse; ``tests``: name -> φ(point) (float);
    ``data(z) -> dict`` stored on each point (and passed to the tests via ``point.data``);
    ``classify(kind, event) -> (kind, None) | (None, reason)``; ``on_accept(point)`` is called after
    each accepted point (e.g. to update the phase reference of a periodic orbit).
    """

    def __init__(self, H: Callable, Hz: Callable, settings: ContinuationSettings, *,
                 tests: Mapping[str, Callable] | None = None, data: Callable | None = None,
                 classify: Callable | None = None, on_accept: Callable | None = None,
                 weights: np.ndarray | None = None, scale: Callable | None = None,
                 scale_text: str = "scale(z)", count_check: bool = False, polish: int = 0,
                 accept: Callable | None = None) -> None:
        self.H, self.Hz, self.cfg = H, Hz, settings
        self.tests = dict(tests or {})
        self.data_fn, self.classify, self.on_accept = data, classify, on_accept
        self.w = weights
        self.scale_fn, self.scale_text = scale, scale_text
        # compare data["crossing_count"] with the located events (MULTIPLICITY): only when every
        # family that moves the count is an active test
        self.count_check = count_check
        # extra Newton steps after convergence while the scaled residual falls by POLISH_DROP
        # (periodic orbits, whose trivial multiplier error follows the residual)
        self.polish = int(polish)
        # accept(point) -> None or (status, why): a corrected point that is not a point of the
        # curve (an orbit collapsed onto an equilibrium) is refused like a corrector
        # failure, with that typed status (see _screen and run)
        self.accept = accept
        # least-squares (minimum-norm) bordered solves: set by run() when the bordered matrix is
        # exactly singular at the start (an exactly neutral decoupled mode, y' = 0)
        self.min_norm = False
        self.n_H = 0
        # band events whose critical factor is followed forward ([event, test, point, index,
        # value]): _band_event / _advance_pending
        self._pending: list = []

    def explain(self) -> str:
        """Corrector, norm, residual scale and test functions."""
        tests = ", ".join(sorted(self.tests)) or "none"
        return (f"ArclengthDriver: Newton corrector on H(z) = 0 bordered by t·W(z - z_pred) = 0 "
                f"(z = unknowns and parameter)\n"
                f"  norm: {'unit weights' if self.w is None else 'declared diagonal weights'}; "
                f"residual test max|H| / {'1' if self.scale_fn is None else self.scale_text} <= "
                f"{self.cfg.tolerance:g}"
                + (f"; then up to {self.polish} polish step(s), each kept while it lowers that "
                   f"residual by >= {POLISH_DROP:g}x and is shorter than the previous Newton step"
                   if self.polish else "")
                + ("; corrected points screened by an acceptance check (refused like a corrector "
                   "failure, typed status in the stop reason)" if self.accept is not None else "")
                + "\n" + self.cfg.explain()
                + f"\n  test functions: {tests}"
                + ("; classification callback" if self.classify is not None else "")
                + f"\n  H evaluations so far: {self.n_H}")

    # --- linear algebra ----------------------------------------------------------------------
    def _w(self, m: int) -> np.ndarray:
        return np.ones(m) if self.w is None else np.asarray(self.w, float)

    def _bordered(self, z: np.ndarray, t: np.ndarray):
        A = self.Hz(z)
        row = (self._w(z.size) * t)[None, :]
        if sp.issparse(A):
            K = sp.vstack([A, sp.csr_matrix(row)], format="csc")
            lu = spla.splu(K)
            return K, lu.solve
        K = np.vstack([np.asarray(A), row])
        if self.min_norm:
            # an exactly neutral direction: minimum-norm solves keep it fixed (declared in notes).
            # Rows divided by their largest entry first: lstsq cuts singular values
            # below eps x max(shape) x the largest one, so a stiff row (rate 1e20) dropped the
            # arclength row of size 1, the tangent came out 0 and the test functions NaN
            d = np.abs(K).max(axis=1)
            d = np.where(d > 0, d, 1.0)
            Kd = K / d[:, None]
            return K, lambda r: np.linalg.lstsq(Kd, r / d, rcond=None)[0]
        lu = sla.lu_factor(K)
        return K, lambda r: sla.lu_solve(lu, r)

    def _exactly_singular(self, z: np.ndarray, t: np.ndarray) -> bool:
        """The dense bordered matrix at z has an exactly zero pivot (LAPACK's LinAlgWarning)."""
        A = self.Hz(z)
        if sp.issparse(A):
            return False
        K = np.vstack([np.asarray(A), (self._w(z.size) * t)[None, :]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", sla.LinAlgWarning)
            sla.lu_factor(K)
        return any(issubclass(w.category, sla.LinAlgWarning) for w in caught)

    def norm(self, v: np.ndarray) -> float:
        """Weighted norm ‖v‖² = Σ w_i v_i² (declared weights, default 1)."""
        return float(np.sqrt(np.sum(self._w(v.size) * v * v)))

    def tangent(self, z: np.ndarray, t_prev: np.ndarray) -> np.ndarray:
        """Unit tangent at z from [H_z ; t_prev^T] t = (0, 1), oriented along t_prev."""
        _, solve = self._bordered(z, t_prev)
        rhs = np.zeros(z.size)
        rhs[-1] = 1.0
        t = solve(rhs)
        t = t / self.norm(t)
        return t if np.dot(self._w(z.size) * t_prev, t) >= 0 else -t

    def _rel(self, h: np.ndarray, z: np.ndarray) -> float:
        if self.scale_fn is None or not h.size:
            return float(np.max(np.abs(h))) if h.size else 0.0
        sc = np.asarray(self.scale_fn(z), float)
        if sc.ndim == 0:
            return float(np.max(np.abs(h))) / max(float(sc), 1e-300)
        # one scale per equation (0.3.1 review): a stiff decoupled row no longer loosens the others
        return float(np.max(np.abs(h) / np.maximum(sc, 1e-300)))

    def correct(self, z_pred: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, float, int]:
        """Newton on H(z) = 0, t·W(z - z_pred) = 0; raises ConvergenceError on failure."""
        z = z_pred.copy()
        w = self._w(z.size)
        rel = nrm = np.inf
        step = np.inf                 # weighted norm of the last Newton step (polish contraction)
        for k in range(self.cfg.max_newton + 1):
            h = np.asarray(self.H(z))
            self.n_H += 1
            N = float(np.sum(w * t * (z - z_pred)))
            # the arclength row against the size of its terms, Σ |w t| (|z| + |z_pred|) (
            # |N| <= tolerance was absolute, never reached once a component of z is ~1e6 or more,
            # e.g. κ = ω² of a Hopf curve at a time unit 1e6)
            nsc = float(np.sum(np.abs(w * t) * (np.abs(z) + np.abs(z_pred))))
            rel, nrm = self._rel(h, z), (abs(N) / nsc if nsc > 0 else abs(N))
            if rel <= self.cfg.tolerance and nrm <= self.cfg.tolerance:
                if self.polish:
                    z, rel = self._polish(z, z_pred, t, w, h, N, rel, step)
                return z, rel, k
            if k == self.cfg.max_newton or not np.all(np.isfinite(h)):
                break
            _, solve = self._bordered(z, t)
            dz = solve(-np.concatenate([h, [N]]))
            if not np.all(np.isfinite(dz)):
                break
            step = self.norm(dz)
            z = z + dz
        raise ConvergenceError(f"corrector not converged in {self.cfg.max_newton} its "
                               f"(|H|/scale = {rel:.2e}, |N| = {nrm:.2e})")

    def _polish(self, z, z_pred, t, w, h, N, rel, step=np.inf):
        """At most ``self.polish`` Newton steps after the scaled criterion is met, each kept only
        when the scaled residual falls by POLISH_DROP, the arclength row stays within the
        tolerance and the step is shorter than the previous Newton step ``step``
        (weighted norm: Newton contracting. An orbit that had collapsed onto an
        equilibrium was "polished" to a state of 1e-154 with residuals 1e-39 -> 1e-154: a residual
        drop alone does not tell convergence from a state shrinking to zero). The scaled test stops at about tolerance x the row terms;
        0.5.0's absolute test overshot to rounding, and the Floquet multipliers of an orbit are only
        as accurate as its residual: a trivial multiplier at 1e-9 from 1 mixed up with a slow
        spectator at 6e-10 (f820). No absolute floor (decision D-scales)."""
        for _ in range(self.polish):
            try:
                _, solve = self._bordered(z, t)
                dz = solve(-np.concatenate([h, [N]]))
            except (np.linalg.LinAlgError, RuntimeError, FloatingPointError):
                break
            if not np.all(np.isfinite(dz)) or not self.norm(dz) < step:
                break
            zt = z + dz
            ht = np.asarray(self.H(zt))
            self.n_H += 1
            if not np.all(np.isfinite(ht)):
                break
            Nt = float(np.sum(w * t * (zt - z_pred)))
            nsc = float(np.sum(np.abs(w * t) * (np.abs(zt) + np.abs(z_pred))))
            rt = self._rel(ht, zt)
            if rt * POLISH_DROP > rel or (abs(Nt) / nsc if nsc > 0 else abs(Nt)) > self.cfg.tolerance:
                break
            z, h, N, rel, step = zt, ht, Nt, rt, self.norm(dz)
        return z, rel

    def _screen(self, pt: CurvePoint) -> CurvePoint:
        """The ``accept`` check of a corrected point: a refused point raises
        ConvergenceError, its typed status in ``.status``, so every caller of the corrector (step,
        event location) treats it as a failed correction, never as a converged point."""
        if self.accept is not None:
            out = self.accept(pt)
            if out:
                status, why = out
                err = ConvergenceError(f"{status}: {why}")
                err.status = status
                raise err
        return pt

    def _point(self, s, z, t, rel, its, status="converged") -> CurvePoint:
        pt = CurvePoint(s, z, t, rel, its, status=status)
        if self.data_fn is not None:
            pt.data = dict(self.data_fn(z))
        for k, f in self.tests.items():
            r = f(pt)
            if isinstance(r, Factors):
                pt.factors[k] = r
                pt.tests[k] = r.signed()
            else:
                pt.tests[k] = float(r)
        return pt

    def _at(self, a: CurvePoint, s: float, b: CurvePoint) -> CurvePoint:
        """The corrected point at arclength a.s + s on the hyperplane of a's tangent. Exactly at a
        branch point the bordered matrix is singular: LAPACK then warns (LinAlgWarning, an exactly
        zero pivot) or returns non-finite values, both caught here; the tangent is then the chord
        of the bracket (a, b), declared in the point status."""
        z, rel, _ = self.correct(a.z + s * a.tangent, a.tangent)
        singular = False
        with np.errstate(all="ignore"), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", sla.LinAlgWarning)
            try:
                tz = self.tangent(z, a.tangent)
            except RuntimeError as err:   # sparse LU (splu): "Factor is exactly singular"
                if "singular" not in str(err).lower():
                    raise
                singular, tz = True, None
        for w in caught:
            if issubclass(w.category, sla.LinAlgWarning):
                singular = True
            else:                     # any other warning is passed on unchanged
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        status = "event"
        if singular or not np.all(np.isfinite(tz)):
            tz = (b.z - a.z) / self.norm(b.z - a.z)
            status = "event; tangent = chord of the bracket (singular bordered matrix)"
        return self._screen(self._point(a.s + s, z, tz, rel, 0, status))

    # --- driver ------------------------------------------------------------------------------
    def run(self, z0: np.ndarray, t0: np.ndarray, *, kind: str, names: Mapping[str, int],
            bounds: Mapping[str, tuple[float, float]] | None = None,
            stop: Callable[[CurvePoint], str | None] | None = None) -> Curve:
        """Continue from a converged z0 along the initial direction t0 (re-oriented tangent).

        The start point is accepted when max|H| / scale <= 10 x the corrector tolerance (it is
        recorded with its own residual; a Newton-converged start passes)."""
        cfg = self.cfg
        for k, b in (bounds or {}).items():
            # a reversed or non-finite interval stopped the curve at its start point without a
            # word (the input fuzz case passed on an earlier refusal)
            try:
                lo, hi = (float(v) for v in b)
            except (TypeError, ValueError):
                raise OptionError(f"bounds[{k!r}] = {b!r}: a pair (low, high) of numbers") from None
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                raise OptionError(f"bounds[{k!r}] = {b!r}: low < high, both finite",
                                  why="the curve stops when the parameter leaves [low, high]",
                                  fix=f"bounds=({min(lo, hi)}, {max(lo, hi)})")
        z0 = np.asarray(z0, float)
        r0 = self._rel(np.asarray(self.H(z0)), z0)
        if r0 > 10 * cfg.tolerance:
            raise ConvergenceError(f"starting point is not converged: |H|/scale = {r0:.2e}",
                                   fix="converge the starting point first (Newton), then continue")
        t0n = np.asarray(t0, float) / self.norm(np.asarray(t0, float))
        notes = []
        if self._exactly_singular(z0, t0n):
            self.min_norm = True
            notes.append("the bordered Jacobian [H_z; t] is exactly singular at the start (a "
                         "direction on which H does not depend, e.g. an exactly neutral decoupled "
                         "mode y' = 0): Newton steps and tangents are minimum-norm least-squares "
                         "solutions, which keep that direction fixed")
        self._pending = []
        t = self.tangent(z0, t0n)
        cv = Curve(kind=kind, names=dict(names), settings=cfg, notes=notes)
        cv.points.append(self._point(0.0, z0, t, r0, 0, "start"))
        if self.on_accept is not None:
            self.on_accept(cv.points[-1])
        ds = abs(cfg.ds)
        screened = None               # typed refusal (accept) since the last accepted point
        while len(cv.points) <= cfg.max_points:
            last = cv.points[-1]
            try:
                z, rel, its = self.correct(last.z + ds * last.tangent, last.tangent)
                tn = self.tangent(z, last.tangent)
                pt = self._screen(self._point(last.s + ds, z, tn, rel, its))
            except (ConvergenceError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as e:
                first = str(e).splitlines()[0]
                cv.refused.append((ds, first))
                if getattr(e, "status", None):
                    screened = (e.status, first)
                ds /= 2
                if ds < cfg.ds_min:
                    cv.stop_reason = f"ds < ds_min after corrector failure ({first})"
                    if screened is not None:
                        # the typed status leads the stop reason (explain() line 1)
                        cv.stop_reason = (f"{screened[1]}; every step down to ds_min = "
                                          f"{cfg.ds_min:g} refused (last failure: {first})")
                    break
                continue
            screened = None
            cv.points.append(pt)
            self._events(cv, len(cv.points) - 2)
            if self.on_accept is not None:
                self.on_accept(pt)
            if bounds:
                out = [k for k, (lo, hi) in bounds.items() if not lo <= z[names[k]] <= hi]
                if out:
                    cv.stop_reason = f"{out[0]} = {z[names[out[0]]]:.6g} left {bounds[out[0]]}"
                    break
            if stop is not None:
                why = stop(pt)
                if why:
                    cv.stop_reason = why
                    break
            ds = min(ds * cfg.adapt, cfg.ds_max) if its <= cfg.fast_iterations else ds
        if not cv.stop_reason:
            cv.stop_reason = f"max_points = {cfg.max_points} reached"
        return cv

    def _events(self, cv: Curve, i: int) -> None:
        a, b = cv.points[i], cv.points[i + 1]
        step = b.s - a.s
        budget = [self.cfg.event_max_iterations]

        def count(p):
            c = p.data.get("crossing_count") if p.data else None
            return None if c is None else int(c)

        def resolve(p, q, missed=None):
            cp, cq = count(p), count(q)
            checked = self.count_check and cp is not None and cq is not None
            need = abs(cq - cp) if checked else 0
            # what a bracket shows of its crossings: the change of the count, the tests that change
            # sign. A half that shows the same as a bracket whose located events did not explain the
            # count (``missed``) holds the same crossings: it is bisected on the count alone, and its
            # events are located once, in the final bracket. A double real eigenvalue (the cell mode
            # of a periodic layer, whose phase is free) was located again at every halving, 40
            # corrected points each time
            shown = (need, frozenset(n for n in self.tests if _sign_change(p.tests[n], q.tests[n])))
            final = (q.s - p.s) <= self.cfg.crossing_tol * step or budget[0] <= 0
            events, rejected = [], []
            if not need or final or shown != missed:
                events, rejected = self._events_in(p, q, (i, i + 1), step)
                have = sum(MULTIPLICITY.get(e.kind, 0) for e in events)
                if need <= have:
                    return events, rejected
            else:
                have = 0
            if (q.s - p.s) > self.cfg.crossing_tol * step and budget[0] > 0:
                budget[0] -= 1
                try:
                    m = self._at(p, 0.5 * (q.s - p.s), q)
                except (ConvergenceError, FloatingPointError, np.linalg.LinAlgError,
                        RuntimeError) as e:
                    why = f"corrector failed at the midpoint ({str(e).splitlines()[0]})"
                    if need and not final and shown == missed:
                        events, rejected = self._events_in(p, q, (i, i + 1), step)
                        have = sum(MULTIPLICITY.get(e.kind, 0) for e in events)
                        if need <= have:
                            return events, rejected
                else:
                    e1, r1 = resolve(p, m, shown)
                    e2, r2 = resolve(m, q, shown)
                    return e1 + e2, r1 + r2
            else:
                why = ("bracket narrower than crossing_tol x step" if budget[0] > 0 else
                       f"bisection budget event_max_iterations = {self.cfg.event_max_iterations} "
                       "exhausted")
            un = CurveEvent("unresolved crossing", (i, i + 1), q, None, False,
                            f"the crossing count changes from {cp} to {cq} between arclength "
                            f"{p.s:.12g} and {q.s:.12g} (relative width {(q.s - p.s) / step:.1e}) "
                            f"and the located events account for {have}: two crossings at one "
                            f"point (a double eigenvalue), or crossings whose signs cancel ({why})")
            un.data.update(count=(cp, cq), bracket=(q.s - p.s) / step)
            return events + [un], rejected

        self._advance_pending(cv, i)
        events, rejected = resolve(a, b)
        cv.events += events
        cv.rejected += rejected
        for ev in events:
            if "_band_pending" in ev.data:
                self._band_event(cv, ev, i)

    # --- events whose test changed sign at a rounding-band edge (GPT review of 0.5.0, GP3) -----
    @staticmethod
    def _drop(cv: Curve, ev: CurveEvent, why: str) -> None:
        cv.events[:] = [e for e in cv.events if e is not ev]
        ev.data.pop("_band_pending", None)
        cv.rejected.append((ev, why))

    def _band_event(self, cv: Curve, ev: CurveEvent, i: int) -> None:
        """The test of ``ev`` changed sign in step (i, i + 1) where its critical factor entered or
        left the rounding band without changing sign. Follow that factor back through the
        stored points: a sign change in an earlier step is located there; a return outside the
        band with the same sign means no crossing (rejected, with the reason); else the factor is
        followed forward from point i + 1 (``_advance_pending``). Until then the event stays
        unresolved (``converged=False``)."""
        name, pt, idx = ev.data["_band_pending"]
        pts = cv.points
        fo = self._follow(name, pt, idx, pts[i + 1])
        if fo is None:
            ev.data.pop("_band_pending", None)
            return
        j, g = fo
        k, cur, gk = i + 1, j, g
        while k > 0:
            fp = self._follow(name, pts[k], cur, pts[k - 1])
            if fp is None:
                break
            if fp[1] * gk < 0 or fp[1] == 0:
                self._relocate(cv, ev, name, k - 1, fp[0], fp[1], cur, gk)
                return
            if abs(fp[1]) > pts[k - 1].factors[name].zero:
                if abs(g) > pts[i + 1].factors[name].zero:
                    self._drop(cv, ev, (f"the critical factor of {name} entered and left the rounding "
                                        f"level with one sign (points {k - 1} to {i + 1}): no crossing"))
                    return
                break
            k, cur, gk = k - 1, fp[0], fp[1]
        if abs(g) <= pts[i + 1].factors[name].zero:
            self._pending.append([ev, name, i + 1, j, g])
        else:
            ev.data.pop("_band_pending", None)

    def _advance_pending(self, cv: Curve, i: int) -> None:
        """Follow each pending band event's factor over step (i, i + 1) (:meth:`_band_event`)."""
        keep = []
        for item in self._pending:
            ev, name, k, j, g = item
            if k != i:
                continue
            fo = self._follow(name, cv.points[i], j, cv.points[i + 1])
            if fo is None:
                ev.data.pop("_band_pending", None)
                continue
            if fo[1] * g < 0 or fo[1] == 0:
                self._relocate(cv, ev, name, i, j, g, fo[0], fo[1])
            elif abs(fo[1]) > cv.points[i + 1].factors[name].zero:
                self._drop(cv, ev, (f"the critical factor of {name} entered and left the rounding "
                                    f"level with one sign (left it at point {i + 1}): no crossing"))
            else:
                keep.append([ev, name, i + 1, fo[0], fo[1]])
        self._pending = keep

    def _relocate(self, cv: Curve, ev: CurveEvent, name: str, k: int, jk: int, gk: float,
                  jn: int, gn: float) -> None:
        """Locate the zero of the followed factor in step (k, k + 1) (factor index jk, value gk at
        point k; jn, gn at k + 1) and update ``ev`` in place, then classify it again."""
        p, q = cv.points[k], cv.points[k + 1]
        width = q.s - p.s
        L, H = [0.0, p, jk, gk], [width, q, jn, gn]
        if gk == 0 or gn == 0:
            tr = (L, L) if gk == 0 else (H, H)
        else:
            tr = self._bracket_factor(name, p, q, L, H, self.cfg.crossing_tol * width, width)
        ev.data.pop("_band_pending", None)
        ev.kind, ev.between = name, (k, k + 1)
        if isinstance(tr, str):
            ev.converged, ev.reason = False, tr
            return
        L, H = self._refine(name, p, q, *tr)
        best = L[1] if abs(L[3]) <= abs(H[3]) else H[1]
        ev.point, ev.test_value = best, best.tests.get(name)
        ev.converged, ev.reason = True, ""
        ev.data.update(bracket=(H[0] - L[0]) / width, bracket_ends=(L[1], H[1]),
                       crossing_factor=(L[3], H[3]), critical_factor=L[3] if best is L[1] else H[3],
                       rounding_band=float(max(p.factors[name].zero, q.factors[name].zero)),
                       criterion=(f"zero of the critical factor of {name}, followed by identity "
                                  "from the step where the test changed sign at the rounding "
                                  f"level, bracketed to crossing_tol x step = "
                                  f"{self.cfg.crossing_tol:g} x {width:.3g}"))
        ev.data.pop("crossing_count", None)
        ev.data["step_ends"] = (p, q)
        if p.tangent[-1] * q.tangent[-1] < 0:
            ev.data["tp_sign_change"] = True
        else:
            ev.data.pop("tp_sign_change", None)
        unc = self._uncertainty(name, p, q, width)
        if unc is not None:
            ev.data["location_uncertainty"] = unc / width
            if unc > LOCATION_REL * width:
                ev.converged, ev.reason = False, self._uncertain_text(unc, width)
        if self.classify is not None:
            kind, why = self.classify(name, ev)
            if kind is None:
                self._drop(cv, ev, why)
            else:
                ev.kind = kind

    def _events_in(self, a: CurvePoint, b: CurvePoint, between, step: float):
        """Locate and classify the sign changes of every test between a and b."""
        events, rejected = [], []
        tp_change = bool(a.tangent[-1] * b.tangent[-1] < 0)
        for name in self.tests:
            if not _sign_change(a.tests[name], b.tests[name]):
                continue
            fa, fb = a.factors.get(name), b.factors.get(name)
            if fa is not None and fb is not None and np.size(fa.values) != np.size(fb.values):
                # the set of factors changed (a multiplier became resolved): the sign change says
                # nothing about a crossing; a real crossing still moves the count
                continue
            ev = self.locate(name, a, b, between, step=step)
            if ev.data.get("pole"):
                # (C2): a sign change through a pole (l1 at det J = 0) is no event
                rejected.append((ev, ev.reason))
                continue
            if tp_change and name not in VALUE_TESTS:
                ev.data["tp_sign_change"] = True
            # the corrected points that bracket the step (a classify callback may need them: the
            # orbit guard on an unidentifiable trivial multiplier)
            ev.data["step_ends"] = (a, b)
            if self.classify is not None:
                kind, why = self.classify(name, ev)
                if kind is None:
                    rejected.append((ev, why))
                    continue
                ev.kind = kind
            events.append(ev)
        return events, rejected

    def locate(self, name: str, a: CurvePoint, b: CurvePoint, between,
               step: float | None = None) -> CurveEvent:
        """Locate the sign change of φ_name between a and b (each iterate = one corrected point).

        Fold and LPC: secant on the value until |φ| <= fold_tol (LPC: crossing_tol). Other tests:
        Illinois secant on the sign bracket, bisection when the bracket did not halve in two
        iterations, until the bracket is narrower than crossing_tol x ``step`` (default b.s - a.s)."""
        cfg = self.cfg
        f = self.tests[name]
        width0 = b.s - a.s
        step = width0 if step is None else step
        value_mode = name in VALUE_TESTS
        tol = cfg.fold_tol if name == "fold" else cfg.crossing_tol
        lo, hi = [0.0, a.tests[name], a], [width0, b.tests[name], b]   # [s, f, point]
        best, why = b, f"budget event_max_iterations = {cfg.event_max_iterations} exhausted"
        conv = abs(hi[1]) <= tol if value_mode else False
        last_side, widths = 0, [width0]
        tol_w = cfg.crossing_tol * step
        wlo = whi = 1.0                       # Illinois weights of the two ends
        for k in range(cfg.event_max_iterations):
            w = hi[0] - lo[0]
            if conv or (not value_mode and w <= tol_w):
                conv = True
                break
            # secant on the factor that changed sign when it can be identified, else on φ
            pair = None if value_mode else _crossing_pair(lo[2].factors.get(name),
                                                          hi[2].factors.get(name))
            gl, gh = pair if pair is not None else (lo[1], hi[1])
            gl, gh = wlo * gl, whi * gh
            s2 = hi[0] - gh * w / (gh - gl) if gh != gl else 0.5 * (lo[0] + hi[0])
            if not lo[0] <= s2 <= hi[0] or (len(widths) >= 3 and widths[-1] > 0.5 * widths[-3]):
                s2 = 0.5 * (lo[0] + hi[0])    # outside the bracket, or no halving in 2 steps
            if not value_mode:
                # at least half the target width from each end (Dekker): a secant converging from
                # one side then lands on the other side and closes the bracket
                s2 = min(max(s2, lo[0] + 0.5 * tol_w), hi[0] - 0.5 * tol_w)
            try:
                pt = self._at(a, s2, b)
            except (ConvergenceError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as e:
                why = f"corrector failed at iterate {k} ({str(e).splitlines()[0]})"
                break
            f2 = pt.tests[name] if name in pt.tests else float(f(pt))
            best = pt
            if f2 == 0 or (value_mode and abs(f2) <= tol):
                conv = True
            if np.sign(f2) == np.sign(lo[1]):
                lo, wlo = [s2, f2, pt], 1.0
                whi = whi / 2 if last_side == -1 else whi
                last_side = -1
            else:
                hi, whi = [s2, f2, pt], 1.0
                wlo = wlo / 2 if last_side == 1 else wlo
                last_side = 1
            widths.append(hi[0] - lo[0])
        else:
            conv = conv or (not value_mode and hi[0] - lo[0] <= cfg.crossing_tol * step)
        band, crit, pending, unc, pole = None, None, None, None, False
        fl, fh = lo[2].factors.get(name), hi[2].factors.get(name)
        if not value_mode and conv and fl is not None and fh is not None:
            # the critical factor itself must change sign across the final bracket. 0.3.1 review:
            # a crossing factor entering the rounding band (|f| <= 10 n eps max|λ|) leaves the
            # product and flips φ before the factor reaches 0 (a branch point at p = 0 placed at
            # -6.7e-7 beside a stiff spectator). GPT review of 0.5.0 (GP3): with a neutral or slow
            # factor also at rounding level, or a step that did not hold the zero, that band
            # entry stayed the converged event (BPC, PD, NS at 1e-3 to 6e-2 from the zero). The
            # factor is followed by its own identity, whatever the other factors do; when its
            # zero is not bracketed the event is unresolved.
            ij = _crossing_index(fl, fh)
            ends = None
            if ij is not None:
                gl, gh = _value(fl, ij[0]), _value(fh, ij[1])
                if gl * gh <= 0:
                    ends = [lo[0], lo[2], ij[0], gl], [hi[0], hi[2], ij[1], gh]
            if ends is None:
                tr = self._track_factor(name, a, b, lo, hi, width0, tol_w)
                if isinstance(tr, str):
                    conv, why = False, tr
                    if ij is not None and tr.startswith("the test changes sign where the critical"):
                        # the zero lies in a neighbouring step: _events looks for it there
                        pending = (name, hi[2], ij[1])
                else:
                    ends, band = tr, float(max(fl.zero, fh.zero))
            if ends is not None:
                unc = self._uncertainty(name, a, b, width0)
                if unc is not None and unc > LOCATION_REL * step:
                    conv = False
                    why = self._uncertain_text(unc, step)
                L, H = self._refine(name, a, b, *ends)
                lo, hi = [L[0], L[1].tests[name], L[1]], [H[0], H[1].tests[name], H[1]]
                crit = (L[3], H[3])
                best = L[1] if abs(L[3]) <= abs(H[3]) else H[1]
                critical = L[3] if best is L[1] else H[3]
        if not value_mode and conv and crit is None:
            best = min((lo[2], hi[2]), key=lambda q: abs(q.tests[name]))
        if not value_mode and crit is None and fl is None and fh is None:
            # a plain test function: a root shrinks |φ| from the step ends to the bracket
            # ends, a pole (l1 where det J = 0) makes it grow
            va, vb = abs(a.tests[name]), abs(b.tests[name])
            if not (lo[2] is a and hi[2] is b) and min(abs(lo[1]), abs(hi[1])) > max(va, vb):
                conv = False
                why = (f"sign change through a pole: |{name}| grows from {max(va, vb):.2e} at "
                       f"the step ends to {min(abs(lo[1]), abs(hi[1])):.2e} at the bracket "
                       "ends")
                pole = True
        ev = CurveEvent(name, between, best, best.tests.get(name), bool(conv), "" if conv else why)
        if value_mode:
            ev.data["criterion"] = (f"|test {name}| <= {'fold_tol' if name == 'fold' else 'crossing_tol'}"
                                    f" = {tol:g}, secant budget {cfg.event_max_iterations}")
        else:
            ev.data["bracket"] = (hi[0] - lo[0]) / step
            ev.data["bracket_ends"] = (lo[2], hi[2])
            ev.data["criterion"] = (f"sign change of {name} bracketed to arclength width <= "
                                    f"crossing_tol x step = {cfg.crossing_tol:g} x {step:.3g}, "
                                    f"budget {cfg.event_max_iterations}")
            fl, fh = lo[2].factors.get(name), hi[2].factors.get(name)
            if crit is not None:
                ev.data["crossing_factor"] = crit
                ev.data["critical_factor"] = critical
            elif not conv and _crossing_pair(fl, fh) is not None:
                ev.data["crossing_factor"] = _crossing_pair(fl, fh)
            if fl is not None and fh is not None:
                if fl.zeros or fh.zeros:
                    ev.data["neutral_factors"] = max(fl.zeros, fh.zeros)
            if band is not None:
                ev.data["rounding_band"] = band
            if unc is not None:
                ev.data["location_uncertainty"] = unc / step
            if pending is not None:
                ev.data["_band_pending"] = pending
            if pole:
                ev.data["pole"] = True
        return ev

    @staticmethod
    def _uncertain_text(unc: float, step: float) -> str:
        return (f"the critical factor is accurate to its floor only: its zero is located to "
                f"{unc / step:.1e} of the step, above LOCATION_REL = {LOCATION_REL:g}")

    def _uncertainty(self, name: str, a: CurvePoint, b: CurvePoint, width: float) -> float | None:
        """Arclength uncertainty of the zero of the critical factor between a and b: its accuracy
        floor (``Factors.floor``) over its rate of change across the step. None when unknown."""
        fa, fb = a.factors.get(name), b.factors.get(name)
        ij = _crossing_index(fa, fb)
        if ij is None or not (fa.floor or fb.floor):
            return None
        rate = abs(_value(fb, ij[1]) - _value(fa, ij[0])) / max(width, 1e-300)
        return float(max(fa.floor, fb.floor)) / max(rate, 1e-300)

    def _follow(self, name: str, ref: CurvePoint, i: int, pt: CurvePoint) -> tuple[int, float] | None:
        """The factor of ``pt`` matched (:func:`_assign`) to factor ``i`` of ``ref``: (index, real
        value), or None."""
        fr, fp = ref.factors.get(name), pt.factors.get(name)
        if fr is None or fp is None:
            return None
        zr = np.asarray(fr.values, dtype=complex).ravel()
        zp = np.asarray(fp.values, dtype=complex).ravel()
        if zr.size != zp.size or zr.size == 0:
            return None
        k = int(_assign(zr, zp)[i])
        return k, float(zp[k].real)

    def _track_factor(self, name: str, a: CurvePoint, b: CurvePoint, lo: list, hi: list,
                      width0: float, tol_w: float):
        """Bracket the zero of the critical factor itself between the step ends a and b, when the
        final bracket of φ does not hold a sign change of that factor (it entered or left the
        rounding band there). The factor that changes sign between a and b is followed from point
        to point by its identity (:meth:`_follow`), independently of the other factors (neutral,
        slow or stiff); Illinois secant on its value, bisection when the bracket does not halve.
        Returns the two ends [s, point, index, value], or the reason why the zero is not
        bracketed (then the event is unresolved)."""
        fa, fb = a.factors.get(name), b.factors.get(name)
        zero = max(float(lo[2].factors[name].zero), float(hi[2].factors[name].zero))
        ij = _crossing_index(fa, fb)
        if ij is None:
            return (f"the test changes sign where a factor enters or leaves the rounding level "
                    f"{zero:.1e}, and no factor changes sign between the step ends: no crossing "
                    "is bracketed")
        ga, gb = _value(fa, ij[0]), _value(fb, ij[1])
        if ga * gb > 0:
            return (f"the test changes sign where the critical factor enters or leaves the "
                    f"rounding level {zero:.1e}; that factor keeps one sign between the step ends "
                    f"({ga:+.2e} -> {gb:+.2e}): its zero is not in this step and is not located")
        L, H = [0.0, a, ij[0], ga], [width0, b, ij[1], gb]
        if ga == 0 or gb == 0:
            return (L, L) if ga == 0 else (H, H)
        # the band-entry bracket is on one side of the zero: start from its end nearer the zero
        for end in (lo, hi):
            if end[2] is a or end[2] is b:
                continue
            ref = L if end[0] - L[0] <= H[0] - end[0] else H
            fo = self._follow(name, ref[1], ref[2], end[2])
            if fo is None:
                continue
            if np.sign(fo[1]) == np.sign(L[3]) and end[0] > L[0]:
                L = [end[0], end[2], fo[0], fo[1]]
            elif np.sign(fo[1]) == np.sign(H[3]) and end[0] < H[0]:
                H = [end[0], end[2], fo[0], fo[1]]
        return self._bracket_factor(name, a, b, L, H, tol_w, width0)

    def _bracket_factor(self, name: str, a: CurvePoint, b: CurvePoint, L: list, H: list,
                        tol_w: float, width0: float):
        """Illinois secant on the critical factor between the ends L, H = [s from a, point,
        index, value] of opposite signs, each iterate a corrected point between a and b followed
        by identity (:meth:`_follow`). Returns (L, H) narrower than tol_w, or the reason."""
        wl = wh = 1.0
        last, widths = 0, [H[0] - L[0]]
        for _ in range(self.cfg.event_max_iterations):
            w = H[0] - L[0]
            if w <= tol_w:
                return L, H
            gl, gh = wl * L[3], wh * H[3]
            s2 = H[0] - gh * w / (gh - gl) if gh != gl else 0.5 * (L[0] + H[0])
            if not L[0] <= s2 <= H[0] or (len(widths) >= 3 and widths[-1] > 0.5 * widths[-3]):
                s2 = 0.5 * (L[0] + H[0])
            s2 = min(max(s2, L[0] + 0.5 * tol_w), H[0] - 0.5 * tol_w)
            try:
                pt = self._at(a, s2, b)
            except (ConvergenceError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as e:
                return f"corrector failed while following the critical factor ({str(e).splitlines()[0]})"
            ref = L if s2 - L[0] <= H[0] - s2 else H
            fo = self._follow(name, ref[1], ref[2], pt)
            if fo is None:
                return "the critical factor cannot be followed (the set of factors changed)"
            if fo[1] == 0:
                end = [s2, pt, fo[0], 0.0]
                return end, end
            if np.sign(fo[1]) == np.sign(L[3]):
                L, wl = [s2, pt, fo[0], fo[1]], 1.0
                wh = wh / 2 if last == -1 else wh
                last = -1
            else:
                H, wh = [s2, pt, fo[0], fo[1]], 1.0
                wl = wl / 2 if last == 1 else wl
                last = 1
            widths.append(H[0] - L[0])
        if H[0] - L[0] <= tol_w:
            return L, H
        return (f"budget event_max_iterations = {self.cfg.event_max_iterations} exhausted while "
                f"following the critical factor (bracket {(H[0] - L[0]) / max(width0, 1e-300):.1e} "
                "of the step)")

    def _refine(self, name: str, a: CurvePoint, b: CurvePoint, L: list, H: list):
        """One corrected point at the secant root of the critical factor inside the final bracket
        [s, point, index, value] x 2 (the ends are within crossing_tol x step; the secant root is
        closer still on a smooth factor); kept when the factor is smaller there."""
        if L[1] is H[1] or not (L[0] < H[0]) or L[3] == H[3] or min(abs(L[3]), abs(H[3])) == 0:
            return L, H
        s2 = H[0] - H[3] * (H[0] - L[0]) / (H[3] - L[3])
        if not L[0] < s2 < H[0]:
            return L, H
        try:
            pt = self._at(a, s2, b)
        except (ConvergenceError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
            return L, H
        ref = L if s2 - L[0] <= H[0] - s2 else H
        fo = self._follow(name, ref[1], ref[2], pt)
        if fo is None or abs(fo[1]) >= min(abs(L[3]), abs(H[3])):
            return L, H
        new = [s2, pt, fo[0], fo[1]]
        if fo[1] == 0:
            return new, new
        return (new, H) if np.sign(fo[1]) == np.sign(L[3]) else (L, new)


def term_scale(Hz: Callable, unit: np.ndarray) -> Callable:
    """Residual scale of a corrector, row by row: s_i(z) = Σ_j |H_z,ij(z)| (|z_j| + u_j), the size
    of the terms of equation i, with declared units u_j (for equilibria).
    An equation multiplier, a time unit or a unit of any component changes H_i and s_i alike. A
    row with no derivative at z takes the largest row's scale."""
    unit = np.asarray(unit, float)

    def scale(z):
        A = Hz(z)
        A = abs(A) if hasattr(A, "multiply") else np.abs(np.asarray(A))
        rows = np.asarray(A @ (np.abs(z) + unit)).ravel()
        top = float(rows.max(initial=0.0))
        return np.where(rows > 0, rows, top if top > 0 else 1.0)
    return scale


def state_units(z0: np.ndarray, n_state: int, groups: np.ndarray | None = None, *,
                n_par: int = 0, par_floor: float = 0.0,
                check: tuple[Callable, Callable, float] | None = None) -> np.ndarray:
    """Units u_j of :func:`term_scale` from the start point (one implementation for every
    corrector: continue_equilibria, the codim-2 curves and the orbit curves).

    State entries (the first ``n_state``): |z0_j|. An entry at rounding level of its group
    (<= 100 eps x the group's largest |z0|; ``groups``: one label per state entry, e.g. the
    variable of a collocation node; all one group by default) takes the group's largest |z0|; a
    group at rounding level of the whole state (a component that is zero, or zero up to rounding
    after a Newton correction: a decoupled w = 1e-23) takes the state's largest |z0|.

    A state that is exactly zero has no size of its own: its unit is the predictor step scale
    ``par_floor`` (ds_max, the distance a step moves the curve), never 1
    and never its own rounding noise; without a step scale the start cannot be judged and the
    call is refused. A state that is not zero but at rounding level of the other entries
    (parameters, κ, T, the step bound) is ambiguous: a Newton remainder of a zero state (x = 9e-18
    beside b2 = -1) or a genuine small state beside a large parameter (x = 1e-6 beside p = 1e10).
    With ``check = (H, Hz, tol)`` its own size is kept when the start already satisfies
    max_i |H_i(z0)| / s_i <= tol in those units (the genuine state; r051n2: taking ds_max there
    accepted uncorrected points, error 4e-3); otherwise, or without ``check``, it is zero.

    The last ``n_par`` entries are continuation parameters: max(|z0_j|, ``par_floor``) (a
    parameter starting at 0, e.g. a Bogdanov-Takens point at the origin, has no other size).
    Other entries (κ, T): |z0_j|."""
    az = np.abs(np.asarray(z0, float)).copy()
    eps100 = 100 * np.finfo(float).eps
    if n_par:
        az[-n_par:] = np.maximum(az[-n_par:], float(par_floor))
    g = np.zeros(n_state, int) if groups is None else np.asarray(groups)

    def with_state(xs, top):
        out = az.copy()
        st = xs.copy()
        for k in np.unique(g):
            m = g == k
            gt = float(xs[m].max(initial=0.0))
            gt = gt if gt > eps100 * top else top
            st[m] = np.where(xs[m] > eps100 * gt, xs[m], gt)
        out[:n_state] = st
        return out

    xs = az[:n_state].copy()
    top = float(xs.max(initial=0.0))
    # a state at rounding level of the other entries (parameters, κ, T, the step bound): a Hopf
    # point at x = 9e-18 beside b2 = -1 took units 1e-17 and failed the start test by 0.25 (lot
    # rnd4: Bogdanov-Takens tests); a pitchfork start x = 1e-20 at p = -1 by 0.33 (hunt
    # 7G). Its own size is kept when the start converges in it (see above).
    ref = max(float(az[n_state:].max(initial=0.0)), float(par_floor) if n_par else 0.0)
    if 0.0 < top <= eps100 * ref:
        own = with_state(xs, top)
        keep = False
        if check is not None:
            H, Hz, tol = check
            z = np.asarray(z0, float)
            h = np.abs(np.asarray(H(z), float)).ravel()
            keep = bool(np.all(h <= tol * term_scale(Hz, own)(z)))
        if keep:
            return own
        top = 0.0
    if top == 0.0:
        # D7: a zero state takes the step scale; 1 would be a unit of its own
        if not (np.isfinite(par_floor) and par_floor > 0):
            raise OptionError("the start point has a zero state and no step scale: its residual "
                              "units cannot be judged",
                              why="a zero state has no size of its own; the corrector measures it "
                                  "against the distance a step moves the curve",
                              fix="give ContinuationSettings(ds_max=...) > 0")
        return with_state(np.zeros(n_state), float(par_floor))
    return with_state(xs, top)
