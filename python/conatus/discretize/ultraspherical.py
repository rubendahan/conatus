"""Sparse Olver–Townsend operators on [-1, 1].

Coefficient spaces: lam = 0 is Chebyshev T; lam >= 1 (integer) is the
ultraspherical/Gegenbauer basis C^(lam). Derivatives raise lam by one, conversions
S_lam : C^(lam) -> C^(lam+1) are upper-bidiagonal, multiplication by a polynomial
coefficient is banded. All matrices are square N x N (the top modes that
leave the space are dropped exactly as in Olver & Townsend, SIAM Rev. 2013), and
scipy.sparse only: no dense differentiation matrix is ever built here.

Interval scaling (x in [a, b], t = 2(x - a)/L - 1) is applied by the callers:
d/dx = (2/L) d/dt.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.special import eval_gegenbauer

from ..ir.tails import VARIATION_FLOOR, coefficient_tail
from ..tolerances import NCC_ROUNDING, NCC_TAIL_TOL, OFFSET_ROUNDING
from .rounding import CoefficientRounding, rounding_window
from ..errors import DiscretizationError, OptionError, UnderResolvedWarning, scalar_of, warn_user

__all__ = [
    "check_lam", "conversion", "conversion_chain", "differentiation", "multiplication_by_t",
    "multiplication", "NCCReport", "NCCResolutionWarning", "suggested_size", "ncc_policy", "evaluation_row", "integration_row", "basis_values",
]


def check_lam(lam: float) -> int:
    """The level ``lam`` as an int (T: 0, C^(k): k); a non-integer or negative level is refused."""
    if float(lam) != int(lam) or lam < 0:
        raise NotImplementedError(
            f"ultraspherical index lam={lam}: only integer lam >= 0 (Chebyshev T and C^(k)) on a "
            "Chebyshev T axis; Legendre, Jacobi and Ultraspherical trial bases have their own "
            "operators (discretize/jacobi_family.py)")
    return int(lam)


def conversion(N: int, lam: int) -> sp.csr_matrix:
    """S_lam : C^(lam) -> C^(lam+1) (lam = 0: T -> C^(1))."""
    lam = check_lam(lam)
    n = np.arange(N, dtype=float)
    if lam == 0:
        diag = np.full(N, 0.5)
        diag[0] = 1.0
        upper = -0.5 * np.ones(max(N - 2, 0))
    else:
        diag = lam / (n + lam)
        upper = -lam / (n[2:] + lam)
    return sp.diags([diag, upper], [0, 2], shape=(N, N), format="csr")


def conversion_chain(N: int, lam_from: int, lam_to: int) -> sp.csr_matrix:
    """S_{to-1} ... S_{from}; identity if lam_from == lam_to."""
    if lam_to < lam_from:
        raise ValueError(f"cannot convert C^({lam_from}) down to C^({lam_to})")
    out = sp.identity(N, format="csr")
    for lam in range(lam_from, lam_to):
        out = conversion(N, lam) @ out
    return out.tocsr()


def differentiation(N: int, lam: int, order: int = 1) -> sp.csr_matrix:
    """d^order/dt^order : C^(lam) -> C^(lam+order) (lam = 0 means T)."""
    lam = check_lam(lam)
    out = sp.identity(N, format="csr")
    for k in range(lam, lam + order):
        n = np.arange(1, N, dtype=float)
        vals = n if k == 0 else np.full(N - 1, 2.0 * k)
        out = sp.diags([vals], [1], shape=(N, N), format="csr") @ out
    return out.tocsr()


def multiplication_by_t(N: int, lam: int) -> sp.csr_matrix:
    """Multiplication by t in C^(lam) (tridiagonal, the Jacobi operator)."""
    lam = check_lam(lam)
    n = np.arange(N, dtype=float)
    if lam == 0:
        sub = 0.5 * np.ones(N - 1)
        sub[0] = 1.0                         # t T_0 = T_1
        sup = 0.5 * np.ones(N - 1)           # t T_n = (T_{n+1} + T_{n-1}) / 2
    else:
        sub = (n[:-1] + 1) / (2 * (n[:-1] + lam))          # coefficient of C_{n+1}
        sup = (n[1:] + 2 * lam - 1) / (2 * (n[1:] + lam))  # coefficient of C_{n-1}
    return sp.diags([sub, sup], [-1, 1], shape=(N, N), format="csr")


@dataclass(frozen=True)
class NCCReport:
    """What was done to a non-constant coefficient (never silent)."""

    name: str
    n_coeffs: int            # Chebyshev coefficients of a kept (= bandwidth)
    n_given: int             # coefficients available
    tail: float              # max |a_k| over the last 3 kept coefficients / max |a_k|
    dropped_max: float       # max |a_k| over dropped coefficients (0 if none)
    cutoff: float | None     # user cutoff (None: nothing dropped)
    exact: bool = False      # exact polynomial coefficients (no sampling, so no tail to measure)
    tail_tol: float = NCC_TAIL_TOL   # refusal threshold of the sampled tail (declared)
    rounding: float = 0.0    # > 0: the tail is at this rounding level of its computation (not judged)
    constant: bool = False   # its variation is below VARIATION_FLOOR of its constant part
    hidden: bool = False     # the rounding of a large constant hides the threshold (warned)

    @property
    def accepted_tail(self) -> float:
        """Largest sampled tail accepted: ncc_tail_tol, or the declared ncc_cutoff if larger."""
        return max(self.tail_tol, self.cutoff or 0.0)

    @property
    def resolved(self) -> bool:
        """True when the NCC is exact, rounding-level, or its tail is within the accepted level;
        False when a large constant hides whether it is (``hidden``)."""
        if self.hidden:
            return False
        return self.exact or self.rounding > 0 or self.tail <= self.accepted_tail

    def floor_tails(self) -> list[tuple[float, str]]:
        """NCC report protocol (``conatus.tolerances.ncc_floor_text``): the relative accuracy of
        each represented coefficient, ``[(tail, name)]``; empty when exact or at rounding level.
        Every report class stored in a plan's ``ncc_reports`` implements it (the
        compound, mapped-metric and polynomial reports had no ``tail`` and explain() raised)."""
        if self.exact or (self.rounding > 0 and not self.hidden):
            return []
        return [(max(float(self.tail), float(self.dropped_max or 0.0)), self.name)]

    def explain(self) -> str:
        """Coefficients used, tail or exactness, and the accepted level of the NCC, one line."""
        s = (f"NCC {self.name}: {self.n_coeffs} of {self.n_given} Chebyshev coefficients used "
             f"(bandwidth {self.n_coeffs}), ")
        s += "exact polynomial coefficients" if self.exact else f"relative tail {self.tail:.2e}"
        if self.cutoff is None:
            s += ", no truncation"
        else:
            s += (f", declared ncc_cutoff={self.cutoff:g} dropped terms up to "
                  f"{self.dropped_max:.2e}")
        if self.constant:
            s += (f", its variation is below {VARIATION_FLOOR:g} of its constant part: kept, "
                  "but not judged")
        elif self.hidden:
            s += (f", within the rounding of its evaluation, set by a large constant in its data (<= {self.rounding:.1e} "
                  "absolute): whether N resolves it cannot be judged, not judged")
        elif self.rounding > 0:
            s += (f", tail at the rounding level of its computation (<= {self.rounding:.1e} "
                  "absolute: numerically zero or exact up to rounding), not judged")
        elif not self.exact:
            s += (f", sampled tail accepted up to {self.accepted_tail:g} (ncc_tail_tol="
                  f"{self.tail_tol:g}" + (f", ncc_cutoff={self.cutoff:g}" if self.cutoff is not None
                                          else "") + ")")
        return s


class NCCResolutionWarning(UserWarning):
    """Former warning on an under-resolved non-constant coefficient (before v0.1).

    No longer emitted since v0.1: an NCC whose sampled Chebyshev tail
    exceeds ``ncc_tail_tol`` (default :data:`conatus.tolerances.NCC_TAIL_TOL`) is refused with a
    ``DiscretizationError`` naming the resolution to use or the cutoff to declare. The class stays
    importable for one cycle so that warning filters in user code keep working."""


def check_tail_tol(tail_tol: float) -> float:
    """Validate a declared ``ncc_tail_tol`` (a finite number > 0; None was removed in v0.1)."""
    if tail_tol is None:
        raise OptionError(
            "ncc_tail_tol=None is no longer accepted (v0.1)",
            why="None used to mean 'use an under-resolved coefficient as is, with a warning'; an "
                "under-resolved non-constant coefficient is now refused, never used silently",
            fix=f"drop ncc_tail_tol (default {NCC_TAIL_TOL:g}), raise the resolution, or declare "
                "the accepted error: ncc_cutoff=1e-8 (truncation) or ncc_tail_tol=1e-8")
    tail_tol = scalar_of(tail_tol)                 # a 0-d array is one number
    if isinstance(tail_tol, (bool, np.bool_)) or not isinstance(tail_tol, numbers.Real) \
            or not (math.isfinite(float(tail_tol)) and tail_tol > 0):      # text: a bare TypeError before
        raise OptionError(f"ncc_tail_tol={tail_tol!r} must be a finite number > 0",
                          fix=f"drop ncc_tail_tol (default {NCC_TAIL_TOL:g}) or e.g. ncc_tail_tol=1e-8")
    return float(tail_tol)


def check_cutoff(cutoff: Any) -> float | None:
    """Validate a declared ``ncc_cutoff``: None (nothing dropped) or a relative level in [0, 1)
    (audit inputs: ``ncc_cutoff=nan`` kept only the first Chebyshev coefficient of
    every non-constant coefficient, U = 1 - y^2 became its mean without a word, and ``inf`` also
    switched off the under-resolution refusal; a negative cutoff was printed as declared)."""
    if cutoff is None:
        return None
    cutoff = scalar_of(cutoff)                     # a 0-d array is one number
    if isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, numbers.Real) \
            or not (math.isfinite(float(cutoff)) and 0 <= cutoff < 1):
        raise OptionError(f"ncc_cutoff={cutoff!r} must be None or a finite number in [0, 1)",
                          why="the cutoff is relative to the largest coefficient: coefficients "
                              "below cutoff x max|a| are dropped (NaN or >= 1 would drop all but "
                              "the first)",
                          fix="drop ncc_cutoff (nothing dropped) or e.g. ncc_cutoff=1e-10")
    return float(cutoff)


def ncc_policy(tail_tol: float, cutoff: float | None) -> str:
    """One line for ``Plan.explain()``: how non-constant coefficients are accepted."""
    s = (f"sampled Chebyshev tail of every non-constant coefficient <= ncc_tail_tol = {tail_tol:g}"
         + (" (declared default)" if tail_tol == NCC_TAIL_TOL else " (declared)"))
    if cutoff is not None:
        s += f", or <= the declared ncc_cutoff = {cutoff:g} (truncation)"
    return s + "; above: refused, never truncated silently"


def suggested_size(a: np.ndarray, tol: float, tail: float | None = None) -> int | None:
    """Coefficient count predicted to bring the relative tail of ``a`` under ``tol`` (geometric
    decay fitted on the envelope of the second half of the coefficients); None if they do not
    decay. A declared estimate, never applied."""
    a = np.abs(np.asarray(a))
    n = a.size
    amax = float(a.max()) if n else 0.0
    if n < 6 or amax == 0:
        return None
    env = np.maximum.accumulate(a[::-1])[::-1] / amax       # monotone envelope (parity zeros)
    k = np.arange(n // 2, n)
    y = np.log10(np.maximum(env[k], 1e-300))
    slope = float(np.polyfit(k, y, 1)[0])
    if not slope < -1e-3:
        return None
    if tail is None:
        tail = coefficient_tail(a)
    extra = (np.log10(tol) - np.log10(max(tail, 1e-300))) / slope
    m = int(np.ceil(n + max(extra, 1.0) + 3))
    return m + (m % 2)


def _round_up(x: float) -> float:
    """Smallest 1eK, 2eK or 5eK >= x (a readable cutoff to suggest)."""
    e = 10.0 ** np.floor(np.log10(x))
    for m in (1, 2, 5, 10):
        if m * e >= x * (1 - 1e-12):
            return float(f"{m * e:.0e}")
    return float(x)


def _ncc_coeffs(a_T: np.ndarray, name: str, cutoff: float | None, *,
                tail_tol: float | None = None, exact: bool = False,
                axis: str | None = None, floor: float | CoefficientRounding = 0.0,
                mean_free: bool = True,
                mean_rounding: float = OFFSET_ROUNDING) -> tuple[np.ndarray, NCCReport]:
    """Chebyshev coefficients of an NCC, truncated at the declared ``cutoff`` (None: all kept),
    with their report.

    Resolution: the relative tail of the coefficients *as sampled on the
    grid* (the last 3 of ``a_T``, before any cutoff) must not exceed ``tail_tol`` (None here:
    :data:`NCC_TAIL_TOL`), or the declared ``cutoff`` if it is larger (a cutoff declares that the
    coefficient is accepted to that relative accuracy). Above, DiscretizationError: it names the
    coefficient, its tail, the resolution predicted to resolve it and the cutoff to declare
    instead; nothing is truncated or used silently. ``exact=True``: the coefficients are an exact
    polynomial (not a grid sample), there is no tail to measure (e.g. the polar metric r, r^2).
    ``axis``: name of the sampled direction (for the message). ``floor``: a number, the
    absolute level below which the coefficient is zero to rounding; or the measured rounding of its
    evaluation (``rounding.CoefficientRounding``), asked for only when the tail is above the accepted
    level: a tail above it is refused; within it, warned, or only said by the report when nothing
    can be hidden (U'' of a linear U; ``CoefficientRounding.verdict``).

    ``mean_free`` (default; ``a_T[0]`` is the coefficient of the constant function): the tail and
    the cutoff are relative to the variation, the largest coefficient above ``a_T[0]`` (before 0.5.1,
    relative to max |a|: U = 1e8 + tanh(z / 0.05) at N = 32 was accepted with a tail of
    1e-11 and its eigenvalues were wrong; the same U without the mean is refused).
    ``mean_free=False`` where the first function is not a constant (the radial series of l > 0 on
    the ball, a derivative of data).

    ``mean_rounding``: rounding that a constant ``a_T[0]`` leaves in the other coefficients of this
    basis, in eps x ``|a_T[0]|`` (measured per basis; ``OFFSET_ROUNDING`` for a Chebyshev series).
    A tail above the accepted level then has two outcomes: above that rounding it is refused,
    whatever the constant; within it, the coefficient is accepted with an ``UnderResolvedWarning``
    and the report says that it cannot be judged
    (before 0.5.3 the rounding was taken as ``NCC_ROUNDING`` x eps x ``|a_T[0]|`` and the
    coefficient accepted silently: an unresolved layer passed under a constant of 1e6)."""
    tol = NCC_TAIL_TOL if tail_tol is None else tail_tol
    a = np.asarray(a_T)
    n_given = a.size
    amax = float(np.max(np.abs(a))) if a.size else 0.0
    accepted = max(tol, cutoff or 0.0)
    mean_free = mean_free and n_given > 1
    # the reference of tail and cutoff: the variation (mean left out) or the largest coefficient
    ref = float(np.max(np.abs(a[1:]))) if mean_free else amax
    constant = mean_free and ref > 0 and not ref > VARIATION_FLOOR * abs(complex(a[0]))
    if constant:
        ref = 0.0                 # a constant to rounding: nothing to judge or truncate
    last = float(np.max(np.abs(a[-3:]))) if a.size else 0.0
    measured = floor if isinstance(floor, CoefficientRounding) else None
    floor = 0.0 if measured is not None else float(floor)
    rounding = not exact and amax > 0 and last <= floor
    hidden = False
    if not exact and ref > 0:
        given_tail = coefficient_tail(a, mean_free=mean_free)
        if not rounding and not given_tail <= accepted:
            a0 = abs(complex(a[0])) if mean_free else 0.0
            level = whole = mean_rounding * np.finfo(float).eps * a0
            if measured is not None:
                env = measured.level
                level, whole = max(level, float(np.max(env[rounding_window(n_given)]))), max(level, float(np.max(env)))
                said = measured.verdict(last, level, ref, whole, a0, accepted)
            else:
                said = "hidden" if last <= level else "refused"
            if said == "refused":
                raise _unresolved(a, name, given_tail, accepted, tol, axis)
            floor, rounding, hidden = whole if said == "rounding" else level, True, said == "hidden"
        if hidden:
            say_hidden(name, _hidden_text(name, given_tail, accepted, float(floor), axis, n_given))
    keep = n_given
    dropped = 0.0
    if cutoff is not None and amax > 0:
        big = np.nonzero(np.abs(a) > cutoff * (ref if ref > 0 else amax))[0]
        keep = int(big[-1]) + 1 if big.size else 1
        dropped = float(np.max(np.abs(a[keep:]))) if keep < n_given else 0.0
    a = a[:keep]
    if exact or not ref > 0:
        tail = 0.0
    elif mean_free:
        tail = float(np.max(np.abs(a[-3:]))) / ref if a.size > 1 else 0.0
    else:
        tail = float(np.max(np.abs(a[-3:]))) / amax
    rep = NCCReport(name, keep, n_given, tail, dropped, cutoff, exact, tol,
                    float(floor) if rounding else 0.0, constant and not exact, hidden)
    return a, rep


def has_derivative(f) -> bool:
    """True when the coefficient expression ``f`` differentiates its data (d, grad, div, curl,
    lap): its constant parts then carry the amplified interpolation error of the data as their
    only variation, which a mean-free tail would judge (review r051 R3)."""
    from ..ir import expr as E
    kinds = (E.Differentiate, E.Gradient, E.Divergence, E.Curl, E.Laplacian)
    return any(isinstance(x, kinds) for x in f.walk())


def component_rounding(size: float) -> float:
    """Rounding level of a component of a tensor coefficient whose components are all at most
    ``size``: ``NCC_ROUNDING`` x eps x ``size``, with no factor for derivatives (a worst-case
    bound such as n^2 per derivative is far above the rounding the data actually carry, and a
    component of real content under it would never be judged). A component no larger than this
    is zero to the rounding of the whole coefficient (u_r / r of a solid-body rotation A r e_phi,
    V' + V / r of the potential vortex B / r: 1e-14 against 2): it is not judged. Any other
    component is judged against its own size, never against another component (a constant
    c e_z, or the -4c e_z of lap(c (1 - r^2) e_z), must not hide an unresolved layer in u_phi)."""
    return NCC_ROUNDING * np.finfo(float).eps * size


_HELD: ContextVar[dict | None] = ContextVar("conatus_hidden_coefficients", default=None)


@contextmanager
def held_hidden() -> Iterator[dict]:
    """The warnings "cannot be judged" of the ``with`` block go to the dict it gives, the last one of each
    coefficient by name: a Newton solve, which assembles its coefficients at every step, warns once."""
    texts: dict = {}
    token = _HELD.set(texts)
    try:
        yield texts
    finally:
        _HELD.reset(token)


def say_hidden(name: str, text: str) -> None:
    """Warn that the rounding of a large constant hides the resolution of the coefficient ``name``
    (:func:`held_hidden`)."""
    held = _HELD.get()
    if held is None:
        warn_user(text, UnderResolvedWarning)
    else:
        held[name] = text


def _hidden_text(name: str, tail: float, accepted: float, level: float, axis: str | None, n: int) -> str:
    """The warning on an NCC whose resolution the rounding of a large constant hides."""
    along = f" along {axis}" if axis else ""
    return (f"the resolution of the non-constant coefficient {name}{along} cannot be judged: its relative "
            f"tail {tail:.1e} ({n} grid coefficients, over its variation) is above the accepted {accepted:g} "
            f"but within the rounding of its evaluation, set by a large constant (or linear part) in its data "
            f"(about {level:.1e} absolute). Its relative error is at least about {tail:.0e}; this is not a bound: "
            "an unresolved part, of another term too, would not be seen. Write the constant as a separate term (a "
            f"parameter times the unknown) and keep the variation alone in {name}")


def _unresolved(a: np.ndarray, name: str, given_tail: float, accepted: float, tol: float,
                axis: str | None):
    """The DiscretizationError of an under-resolved NCC: what to write instead."""
    n_given = a.size
    along = f" along {axis}" if axis else ""
    n_new = suggested_size(a, tol, given_tail)
    grow = (f"raise the resolution{along} to about N = {n_new} (predicted from the decay of its "
            f"coefficients; N = {n_given} now)" if n_new is not None else
            f"raise the resolution{along} (its coefficients do not decay at N = {n_given}: is the "
            "coefficient smooth on this interval?)")
    cut = _round_up(given_tail)
    return DiscretizationError(
        f"NCC {name}: not resolved on this grid (relative Chebyshev tail {given_tail:.2e} of its "
        f"{n_given} grid coefficients > {accepted:g})",
        where=f"non-constant coefficient {name}{along}",
        why="on N grid points the coefficient is replaced by its N-term interpolant; with this "
            f"tail the equations solved are not the ones written (error ~{given_tail:.0e} in the "
            f"coefficient). Conatus never truncates it silently (refused above ncc_tail_tol = "
            f"{tol:g}" + (", the declared default conatus.tolerances.NCC_TAIL_TOL)"
                          if tol == NCC_TAIL_TOL else ", as declared)"),
        fix=f"{grow}; or accept this truncation explicitly: ncc_cutoff={cut:g} (drops the "
            f"coefficients below {cut:g} x max, the coefficient is then represented to ~{cut:g}), "
            f"or ncc_tail_tol={cut:g} (keeps all {n_given} coefficients, accepts this tail); "
            "plan.explain() reports either",
        doc="docs/site/guide/errors.md#discretizationerror")


def multiplication(a_T: np.ndarray, N: int, lam: int, *, name: str = "a",
                   cutoff: float | None = None, tail_tol: float | None = None,
                   exact: bool = False, axis: str | None = None,
                   floor: float | CoefficientRounding = 0.0) -> tuple[sp.csr_matrix, NCCReport]:
    """M_lam[a]: multiplication by a(t) = sum_k a_k T_k(t) acting on C^(lam) coefficients.

    Built as sum_k a^(lam)_k C^(lam)_k(X_lam) (Olver–Townsend) on an extended space of size
    N + deg(a) + 1 so that the N x N truncation is exact. No coefficient of ``a`` is dropped
    unless the user passes ``cutoff``; either way the NCCReport says what happened.
    ``tail_tol`` (declared ncc_tail_tol) and ``exact``: see ``_ncc_coeffs``.
    """
    lam = check_lam(lam)
    a, rep = _ncc_coeffs(a_T, name, cutoff, tail_tol=tail_tol, exact=exact, axis=axis,
                         floor=floor)
    m = a.size
    Ne = N + m + 1
    a_ext = np.zeros(Ne, dtype=np.result_type(a, float))
    a_ext[:m] = a
    a_lam = conversion_chain(Ne, 0, lam) @ a_ext
    X = multiplication_by_t(Ne, lam)
    I = sp.identity(Ne, format="csr")
    Pm1 = I
    out = a_lam[0] * I
    if m > 1:
        P = X if lam == 0 else 2 * lam * X
        out = out + a_lam[1] * P
        for k in range(1, m - 1):
            if lam == 0:
                Pn = 2 * (X @ P) - Pm1
            else:
                Pn = ((2 * (k + lam)) * (X @ P) - (k + 2 * lam - 1) * Pm1) / (k + 1)
            Pm1, P = P, Pn.tocsr()
            out = out + a_lam[k + 1] * P
    out = out.tocsr()[:N, :N]
    out.eliminate_zeros()
    return out.tocsr(), rep


def basis_values(N: int, lam: int, t: float, deriv: int = 0) -> np.ndarray:
    """Row [d^deriv/dt^deriv P_n(t)]_{n<N} for P = T (lam = 0) or C^(lam)."""
    lam = check_lam(lam)
    if deriv:
        # derivative of C^(lam)_n (or T_n) = factor * C^(lam+deriv)_{n-deriv}
        D = differentiation(N, lam, deriv)
        return basis_values(N, lam + deriv, t) @ D
    n = np.arange(N)
    if lam == 0:
        if t == 1.0:
            return np.ones(N)
        if t == -1.0:
            return (-1.0) ** n
        return np.cos(n * np.arccos(np.clip(t, -1, 1)))
    return eval_gegenbauer(n, lam, t)


def evaluation_row(N: int, lam: int, t: float, deriv: int = 0) -> np.ndarray:
    """Trace row at t in [-1, 1] (the caller has checked the position): ``basis_values``."""
    return basis_values(N, lam, t, deriv)


def integration_row(N: int, lam: int) -> np.ndarray:
    """[int_{-1}^{1} P_n(t) dt]_{n<N}, exact (Gauss–Legendre on enough nodes)."""
    lam = check_lam(lam)
    if lam == 0:
        n = np.arange(N)
        out = np.zeros(N)
        even = n % 2 == 0
        out[even] = 2.0 / (1.0 - n[even] ** 2)
        return out
    from .jacobi_family import gauss_legendre    # refined weights
    x, w = gauss_legendre(N // 2 + 2)
    n = np.arange(N)
    return eval_gegenbauer(n[:, None], lam, x[None, :]) @ w
