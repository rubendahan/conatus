"""Floquet exponents as certified roots.

A root is never reported as a bare number: it carries its residual, its convergence in the
discretisation parameters and a status ``certified`` / ``provisional`` / ``retracted``.
Im μ is defined modulo 1 for a period-2π base flow; the fold to [0, 1/2] (with the
conjugate symmetry of a real problem) is explicit and recorded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..errors import OptionError
from ..errors import check_count  # noqa: F401  (moved to conatus.errors, shared; re-exported here)

__all__ = ["fold_floquet", "CertifiedRoot", "SecantRoot", "SecantRun", "determinant_secant",
           "unconverged"]

# : Second point of the determinant secants (``secant_root``.find_root``,
#: secant stops on the caller's ``tol`` and reports a stall); declared in
#: ``conatus.tolerances.DECLARED`` (it was a literal signature default).
SECANT_STEP = 1e-4 * (1 + 1j)
#: Iteration cap of the secant searches (find_root, secant_root): a budget with a declared
#: default (rule); the accuracy tol stays required. A search that ends on the
#: cap or stalls raises ConvergenceError (carrying the last iterate as ``err.result``) unless
#: ``allow_unconverged=True`` is written (the reasons used to come back
#: in a second tuple element, so ``secant_root(...)[0]`` was a number with nothing attached).
SECANT_MAX_ITERATIONS = 50


#: Stall rule of the determinant secants of ``find_root`` (Hill, cascade): the search stops when
#: the step has not halved against the best step so far for this many consecutive iterations (a
#: budget, not an accuracy test: the stop is reported as a stall, never as convergence).
SECANT_STALL_STEPS = 6


@dataclass
class SecantRun:
    """Outcome of :func:`determinant_secant`: the last iterate and its determinant, the secant
    steps actually taken, the last step and why the search ended ("" when converged)."""

    mu: complex
    f: complex
    iterations: int
    last_step: float
    converged: bool
    reason: str


def _log_form(v) -> tuple[complex, float]:
    """(phase, log|f|) of a determinant value: a (phase, logabs) pair as given by slogdet, or a
    number (log|0| = -inf)."""
    if isinstance(v, tuple):
        ph, la = v
        return complex(ph), float(la)
    v = complex(v)
    if v == 0:
        return 1.0 + 0j, float("-inf")
    return v / abs(v), float(np.log(abs(v)))


def _value(ph: complex, la: float) -> complex:
    """f = phase e^{log|f|} (0 below the smallest double: for reporting only)."""
    return ph * np.exp(la) if np.isfinite(la) else 0j


def determinant_secant(f, start: complex, step: complex, *, tol: float, max_iterations: int,
                       stall_after: int | None = None) -> SecantRun:
    """Secant iteration on ``f`` (a scaled determinant) from ``start`` and ``start + step``,
    (one copy: a zero secant denominator is not reported as "not converged"
    and the step not taken is not counted).

    ``f(mu)`` returns either a number or a pair ``(phase, log|f|)`` (``slogdet``); the step
    ``-(mu_k - mu_{k-1}) / (1 - f_{k-1}/f_k)`` uses the ratio f_{k-1}/f_k formed from the
    logarithms, so it cannot underflow (until 0.5.0 a determinant below the smallest double times
    the previous step gave a zero step, accepted as convergence: GP4 of the 0.5.0 review).

    Converged: the error estimated from the steps is below ``tol``. With q = d_k/d_{k-1} the ratio
    of the last two steps, the error bound of a contracting sequence is d_k/(1 - q) (q < 1); at a
    simple root q is small and this is the step, at a root of multiplicity m the secant converges
    linearly (q -> 2^(-1/m)) and the step alone understates the error about m-fold. An exact zero of
    ``f`` is a root. A step that does not move the iterate (arithmetic stagnation) is a stall,
    never convergence. Otherwise the reason names the stop: equal determinants at the last two
    iterates (stalled, no step possible), no halving of the step for ``stall_after`` iterations
    (stalled), or the budget."""
    mus = [complex(start), complex(start + step)]
    lf = [_log_form(f(mus[0])), _log_form(f(mus[1]))]
    best, stall, taken, reason = float("inf"), 0, 0, ""
    converged = False
    d_prev = float(abs(step))
    if lf[0][1] == float("-inf"):                       # the start is an exact zero
        return SecantRun(mus[0], 0j, 0, 0.0, True, "")
    for _ in range(max_iterations):
        (p1, l1), (p0, l0) = lf[-1], lf[-2]
        if l1 == float("-inf"):                         # exact zero of the determinant
            converged = True
            break
        if l0 == float("-inf"):
            q = complex("inf")
        else:
            q = (p0 / p1) * np.exp(min(l0 - l1, 700.0))  # f_{k-1}/f_k
        if q == 1:
            reason = ("secant stalled, not converged: equal determinants at the last two iterates "
                      "(zero secant denominator, no step possible)")
            break
        dmu = mus[-1] - mus[-2]
        mu_new = mus[-1] + (dmu / (q - 1) if np.isfinite(q) else 0j)
        d = abs(mu_new - mus[-1])
        if not np.isfinite(q) or d == 0 or mu_new == mus[-1]:
            reason = ("secant stalled, not converged: the step does not move the iterate "
                      "(arithmetic stagnation, no evidence of a root)")
            break
        mus.append(mu_new)
        lf.append(_log_form(f(mu_new)))
        taken += 1
        rate = d / d_prev if d_prev > 0 else float("inf")
        d_prev = d
        if d < tol and rate < 1 and d / (1 - rate) < tol:
            converged = True
            break
        if stall_after is not None:
            if d < 0.5 * best:
                best, stall = d, 0
            else:
                stall += 1
                if stall >= stall_after:
                    reason = (f"secant stalled, not converged: the step did not halve in "
                              f"{stall_after} consecutive iterations")
                    break
    else:
        reason = f"secant not converged: budget of {max_iterations} iterations exhausted"
    last = float(abs(mus[-1] - mus[-2]))
    if reason:
        reason += f" (last step {last:.1e}, tol {tol:g})"
    return SecantRun(complex(mus[-1]), _value(*lf[-1]), taken, last, converged, reason)


@dataclass
class SecantRoot:
    """Result of :func:`conatus.floquet.hill_general.secant_root`.

    ``mu``: the last iterate; ``converged``: the last secant step is below ``tol``;
    ``residual``: the scaled determinant |det M(mu) / det M(start)| at ``mu`` (what the secant
    drives to zero); ``iterations``: secant steps taken (none for a stop on equal determinants); ``last_step``: |mu_k - mu_(k-1)|;
    ``reasons``: why it is not converged (empty when converged).

    v0.1 returned the tuple ``(mu, reasons)``; unpacking ``mu, why = secant_root(...)`` and
    indexing ``[0]``/``[1]`` keep working through v0.1 with a DeprecationWarning; use
    ``r.mu`` and ``r.reasons``."""

    mu: complex
    converged: bool
    residual: float
    iterations: int
    last_step: float
    tol: float
    reasons: list[str] = field(default_factory=list)

    def _legacy(self) -> tuple[complex, list[str]]:
        import warnings
        warnings.warn("secant_root(...) returns a SecantRoot (mu, converged, residual, iterations, "
                      "reasons); unpacking it as the v0.1 tuple (mu, reasons) or indexing it is "
                      "deprecated: use r.mu and r.reasons", DeprecationWarning, stacklevel=3)
        return (self.mu, self.reasons)

    def __iter__(self):
        return iter(self._legacy())

    def __getitem__(self, i):
        return self._legacy()[i]

    def __len__(self) -> int:
        return 2

    def explain(self) -> str:
        """The root, whether it converged (last step vs tol), iterations and scaled determinant."""
        state = "converged" if self.converged else "NOT converged"
        return (f"secant root mu = {self.mu.real:.12g}{self.mu.imag:+.12g}i: {state} (last step "
                f"{self.last_step:.1e}, tol {self.tol:g}) in {self.iterations} iteration(s); "
                f"scaled determinant |det M(mu)/det M(start)| = {self.residual:.2e}"
                + (f"; {'; '.join(self.reasons)}" if self.reasons else ""))

    __str__ = explain


def unconverged(result, where: str, *, max_iterations: int, tol: float):
    """The ConvergenceError of a root search that did not reach ``tol``, carrying ``result``
    (``err.result``): raised unless the caller wrote ``allow_unconverged=True``."""
    from ..errors import ConvergenceError
    err = ConvergenceError(
        f"{where}: not converged: {'; '.join(result.reasons) or 'stopped before tol'} "
        f"(max_iterations={max_iterations}, tol={tol:g}); last iterate mu = {complex(result.mu):.10g}",
        where=where,
        why="a root that did not reach the requested accuracy is not a root; returning it as a "
            "number would let it be used as one",
        fix="start closer (a better seed), raise max_iterations if the steps still decrease, or "
            "loosen tol above the round-off floor of the determinant; allow_unconverged=True "
            "returns the last iterate, flagged converged=False (err.result holds it)")
    err.result = result
    return err


def check_allow_unconverged(value, where: str) -> bool:
    """``allow_unconverged`` as a bool (anything else refused: it decides raise vs return)."""
    if not isinstance(value, bool):
        from ..errors import OptionError
        raise OptionError(f"{where}(allow_unconverged={value!r})",
                          why="allow_unconverged is True (return an unconverged root, flagged) or "
                              "False (raise ConvergenceError, the default)",
                          fix="allow_unconverged=True")
    return value




def fold_floquet(mu: complex) -> tuple[complex, str]:
    """Canonical representative of a Floquet exponent: Im μ in [0, 1/2].

    μ and μ + i k (k integer) are the same Floquet mode (harmonic relabelling); for a real
    operator μ and conj(μ) are both exponents. Returns the folded value and a description of
    what was done, so that the fold is never silent.
    """
    k = round(mu.imag)
    m = complex(mu.real, mu.imag - k)
    note = f"shifted Im by {-k:+d}" if k else "no shift"
    if m.imag < 0:
        m = m.conjugate()
        note += ", conjugated (real problem)"
    return m, note


#: Distance to the nearest integer under which a sampled winding number counts as that integer
#: in :meth:`CertifiedRoot.certify` (a contour sampled finely enough lands within 1e-3; 0.05
#: leaves room for a coarse contour while far from the half-integers of an under-sampled one).
WINDING_INTEGER_TOL = 0.05


@dataclass
class CertifiedRoot:
    """A Floquet exponent with the evidence that it is one."""

    mu: complex                              # as solved (unfolded)
    residual: float                          # ||M(μ) x|| / (||M||_F ||x||)
    iterations: int
    params: dict
    convergence: dict = field(default_factory=dict)   # resolution label -> μ
    status: str = "provisional"              # certified / provisional / retracted
    reasons: list[str] = field(default_factory=list)
    #: the secant reached its tol; False only with allow_unconverged=True
    converged: bool = True

    @property
    def folded(self) -> complex:
        return fold_floquet(self.mu)[0]

    def certify(self, *, residual_tol: float, convergence_tol: float,
                contrast: float | None = None, contrast_max: float | None = None,
                winding: float | None = None, scale: float | None = None) -> CertifiedRoot:
        """Set the status from explicit tolerances (no default: the caller declares them).

        Certified requires: the secant converged (a root kept with ``allow_unconverged=True`` is
        never certified), the residual below ``residual_tol`` and a resolution study
        (>= 2 resolutions) whose spread is below ``convergence_tol``. Optional evidence, checked
        when given: ``contrast`` = σ_min/σ_2 of M(μ)
        must be below ``contrast_max``; ``winding`` = winding
        number of det M on a small circle around μ (``winding``) must be a positive integer to
        ``WINDING_INTEGER_TOL`` (``winding()`` returns the integer its adaptive walk certified, or
        raises). What was checked is listed in ``reasons`` / ``explain()``.

        The spread and the root-to-study gap are compared with ``convergence_tol * max(s, |μ|)``:
        ``s`` = ``scale`` when given, else ``params['omega']`` (the frequency of the base state:
        the unit of μ, whose imaginary part is defined modulo ω), else 0, a test relative to
        |μ| alone. Until 0.5.0 s was the number 1 in the unit of μ, so below |μ| = 1 the test was
        absolute and a study changing by a factor 3 at μ = 1e-9 was certified."""
        self.reasons = []
        ok = True
        mu = complex(self.mu)
        if not (np.isfinite(mu.real) and np.isfinite(mu.imag)):
            ok = False
            self.reasons.append(f"root μ = {mu} is not finite")
        if not self.converged:
            ok = False
            self.reasons.append("secant not converged (allow_unconverged=True)")
        if contrast is not None:
            if contrast_max is None:
                raise OptionError("certify(contrast=...) needs contrast_max",
                                  fix="contrast_max=1e-6 (σ_min/σ_2 at an isolated simple root)")
            if not contrast < contrast_max:
                ok = False
                self.reasons.append(f"singular-value contrast {contrast:.2e} >= {contrast_max:.1e}")
            else:
                self.reasons.append(f"checked: singular-value contrast {contrast:.2e} < "
                                    f"{contrast_max:.1e}")
        if winding is not None:
            if not (abs(winding - round(winding)) < WINDING_INTEGER_TOL and round(winding) >= 1):
                ok = False
                self.reasons.append(f"winding number {winding:.3f} is not a positive integer "
                                    f"(to {WINDING_INTEGER_TOL:g})")
            else:
                self.reasons.append(f"checked: winding number {winding:.3f}")
        if not (np.isfinite(self.residual) and 0 <= self.residual < residual_tol):
            ok = False
            self.reasons.append(f"residual {self.residual:.2e} >= {residual_tol:.1e}")
        if len(self.convergence) < 2:
            ok = False
            self.reasons.append("no resolution study (need >= 2 resolutions)")
        else:
            vals = [complex(v) for v in self.convergence.values()]
            if not all(np.isfinite(v.real) and np.isfinite(v.imag) for v in vals):
                ok = False
                self.reasons.append("resolution study holds a non-finite value")
            else:
                if scale is not None:
                    if not (np.isfinite(scale) and scale > 0):
                        raise OptionError(f"certify(scale={scale!r}): a positive number (the unit "
                                          "of μ, e.g. the frequency of the base state)")
                    floor, unit = float(scale), f"scale = {float(scale):g}"
                elif isinstance(self.params.get("omega"), (int, float)) and self.params["omega"] > 0:
                    floor, unit = float(self.params["omega"]), f"omega = {self.params['omega']:g}"
                else:
                    floor, unit = 0.0, "no scale given: relative to |μ|"
                bound = convergence_tol * max(floor, abs(vals[-1]))
                spread = max(abs(v - vals[-1]) for v in vals[-2:])
                if not spread < bound:
                    ok = False
                    self.reasons.append(f"resolution spread {spread:.2e} >= {bound:.2e} "
                                        f"(convergence_tol x max(s, |μ|), {unit})")
                # the study must be about this root (audit of 0.1.2, F05: a root μ = 100 was
                # certified by a study converged at 0, and μ = NaN after it)
                gap = abs(mu - vals[-1])
                if not gap < bound:
                    ok = False
                    self.reasons.append(f"root μ differs from the finest resolution of the study "
                                        f"by {gap:.2e} >= {bound:.2e} (convergence_tol x "
                                        f"max(s, |μ|), {unit}): the study is not evidence for "
                                        "this root")
                if ok:
                    self.reasons.append(f"checked: resolution spread {spread:.2e} and gap "
                                        f"{gap:.2e} < {bound:.2e} (convergence_tol x max(s, |μ|), "
                                        f"{unit})")
        self.__dict__["status"] = "certified" if ok else "provisional"
        self.__dict__["_evidence"] = self._evidence_key() if ok else None
        if ok and contrast is None and winding is None:
            self.reasons.append("certified on residual and resolution study only (no contrast "
                                "or winding evidence passed)")
        return self

    #: fields whose change after certify() withdraws the certification
    _EVIDENCE_FIELDS = ("mu", "residual", "iterations", "params", "convergence", "converged")

    def _evidence_key(self) -> tuple:
        return (complex(self.mu), float(self.residual), int(self.iterations), bool(self.converged),
                repr(sorted(self.params.items(), key=repr)),
                tuple((k, complex(v)) for k, v in self.convergence.items()))

    def __getattribute__(self, name):
        # a certified root whose root or evidence changed is no longer certified (audit of 0.1.2,
        # The status survived replacing μ by NaN; an in-place change of the
        # study or the parameters was seen only by explain()). The status is compared on each read,
        # so certify() must run again.
        if name == "status":
            object.__getattribute__(self, "_check_evidence")()
        return object.__getattribute__(self, name)

    def _check_evidence(self) -> None:
        """Withdraw a certification whose root or evidence changed since certify()."""
        d = object.__getattribute__(self, "__dict__")
        if d.get("status") != "certified":
            return
        try:
            same = self._evidence_key() == d.get("_evidence")
        except (TypeError, ValueError):
            same = False
        if not same:
            d["status"] = "provisional"
            self.reasons.append("root or evidence changed after certify(): certify again")

    def retract(self, why: str) -> None:
        self.status = "retracted"
        self.reasons.append(why)

    def explain(self) -> str:
        self._check_evidence()          # a resolution study changed in place counts too
        f, note = fold_floquet(self.mu)
        head = "" if self.converged else "NOT CONVERGED (allow_unconverged=True): "
        conv = ", ".join(f"{k}: {v.real:.12f}{v.imag:+.12f}i" for k, v in self.convergence.items())
        return (head + f"Floquet exponent μ = {self.mu.real:.12f}{self.mu.imag:+.12f}i "
                f"(folded {f.real:.12f}{f.imag:+.12f}i, {note}); status {self.status}; "
                f"residual {self.residual:.2e}; {self.iterations} iterations; "
                f"resolution study [{conv}]" + (f"; reasons: {'; '.join(self.reasons)}" if self.reasons else ""))


#: Initial points of :func:`adaptive_winding` per unit of the determinant degree, when the degree
#: is known (affine Hill pencils): a cluster of d zeros near the centre turns the phase by d times
#: the arc and leaves the modulus constant, so a step of 2 pi / (4 d) or less is needed before the
#: halving tests can see the turn (GP5 of the 0.5.0 review: 16 zeros, 8 points, winding 0).
WINDING_POINTS_PER_DEGREE = 4
#: Cap on the initial points set from the degree (evaluations of det M); above it the walk keeps
#: the requested points, and the cross-check walk and the degree bound remain.
WINDING_DEGREE_POINTS_MAX = 4096


def adaptive_winding(slogdet, center: complex, radius: float, n_points: int, *,
                     degree: int | None = None) -> float:
    """Winding number of det M on the circle |mu - center| = radius, by the adaptive walk of
    :mod:`conatus.contour.count` (principal phase increment <= pi/4 per step and per half step,
    log det resolved by every step; ``n_points`` initial points, refined where needed).

    ``slogdet(mu) -> (phase, log|det|)``. A sampled winding closed on its first point is an
    integer by construction, so "a non-integer value means under-resolved" never fired: a
    coarse sampling returned a clean but wrong integer (critic-science). The
    walk returns the integer it certified, or raises ConvergenceError (a root on the circle, a
    determinant that jumps).

    Aliasing (GP5 of the 0.5.0 review): when every half step turns the phase by a multiple of
    2 pi with a constant modulus (many zeros near the centre), every test of the walk passes and
    the count is wrong. Two defences: (i) the walk runs twice, from a different number of initial
    points and a start rotated by half a step, and a disagreement refuses the count; (ii) with
    ``degree`` (an upper bound on the degree of det M, known for a Hill operator linear in the
    exponent) the initial points are at least ``WINDING_POINTS_PER_DEGREE * degree`` (capped at
    ``WINDING_DEGREE_POINTS_MAX``) and a winding outside [0, degree] is refused."""
    import math

    from ..contour.count import PHASE_STEP_MAX, MAX_EVALUATIONS, _walk
    from ..contour.operators import SingularPoint
    from ..errors import ConvergenceError

    if not (isinstance(n_points, int) and n_points >= 4):
        raise OptionError(f"winding(n_points={n_points!r}): an integer >= 4 (initial points; "
                          "the walk refines where the phase needs it)")
    if degree is not None and not (isinstance(degree, (int, np.integer)) and degree >= 0):
        raise OptionError(f"winding(degree={degree!r}): a non-negative integer")

    class _Circle:
        def __init__(self, offset: float) -> None:
            self.offset = offset

        def point(self, s):
            return center + radius * np.exp(1j * (0.5 * math.pi * np.asarray(s) + self.offset))

        def describe(self) -> str:
            return f"the circle |mu - ({complex(center):.6g})| = {radius:g}"

    class _Det:
        def slogdet(self, z):
            ph, la = slogdet(z)
            if not (math.isfinite(la) and abs(ph) > 0):
                raise SingularPoint(z)
            return complex(ph), float(la)

    pts = n_points
    if degree is not None:
        pts = max(pts, min(WINDING_POINTS_PER_DEGREE * int(degree), WINDING_DEGREE_POINTS_MAX))
    per_quarter = max(2, -(-pts // 4) + 1)
    w1 = round(_walk(_Det(), _Circle(0.0), PHASE_STEP_MAX, per_quarter, MAX_EVALUATIONS)["winding"])
    # cross-check: one more initial step per quarter, start rotated by half a step
    half = 0.25 * math.pi / per_quarter
    w2 = round(_walk(_Det(), _Circle(half), PHASE_STEP_MAX, per_quarter + 1,
                     MAX_EVALUATIONS)["winding"])
    where = f"|mu - ({complex(center):.6g})| = {radius:g}"
    if w1 != w2:
        raise ConvergenceError(
            f"winding on {where} refused: two samplings of the circle give {w1} and {w2}",
            why="the phase of det M is only known modulo 2 pi between samples; two walks that "
                "disagree show that at least one aliased (many zeros near the centre turn the "
                "phase by a multiple of 2 pi per step with a constant modulus)",
            fix="raise n_points (to a few times the number of zeros expected inside), or shrink "
                "the circle")
    if degree is not None and not 0 <= w1 <= degree:
        raise ConvergenceError(
            f"winding on {where} refused: {w1} is outside [0, {degree}] (degree of det M)",
            why="det M is a polynomial of degree at most the given bound with no pole: its "
                "winding counts zeros, between 0 and the degree",
            fix="raise n_points, or shrink the circle")
    return float(w1)
