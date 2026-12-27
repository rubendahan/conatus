"""Propagator e^{A T} of a steady linear problem M X' + L X = 0 without forming its generator A.

The state s is admissible (it satisfies the algebraic rows for some value of the other unknowns)
and A = "-M^-1 L" exists on the admissible states only. A is stiff: its norm is set by the fast
decayed modes (about N^4), so a matrix exponential of an explicit A loses eps ||A|| T, times the
sensitivity of the slow modes. Here A is never formed. One step is the [7/8] Pade approximant of
the exponential, written as a product of 8 factors,

    r(z) = prod_{j<7} (1 - z/n_j)/(1 - z/d_j) * 1/(1 - z/d_7),
    (1 - z/n)/(1 - z/d) = rho + (1 - rho)/(1 - z/d),     rho = d/n,

each of which is one solve with the pencil, (I - b h A)^-1 s = state part of (M + b h L)^-1 M s,
b = 1/d_j. The solve imposes the algebraic rows, so every factor maps admissible states to
admissible states; r is L-stable (r -> 0 at infinity), so the fast modes, and the infinite
eigenvalues left by rounding, are damped instead of amplified. Then T = 2^m h by m squarings.

Shift. e^{A T} = e^{s T} e^{(A - s) T} for any number s, and A - s is the pencil (M, L + s M).
s = (largest growth rate) + i (mid frequency of the modes that matter): the frequency of a frame
offset and the size of the gain leave the exponential.

Step h. A mode of A - s with decay rate g contributes e^{-g T}: those with g T > ``DECAY_KEPT``
are zero in double precision even when the eigenvector condition number is 1/eps. The step is the
largest T / 2^m with |lambda - s| h <= ``STEP_RATE`` for every other mode (and for the rate
DECAY_KEPT/T, so that the dropped modes are damped as they should be), where the truncation
error of r is below rounding. The largest such h, because each squaring doubles the relative
rounding error: a smaller step is less accurate as well as more expensive. Only the products
lambda T enter, so no unit of time does. The modes are read off one resolvent (I - b T A)^-1, whose
large eigenvalues are those of the slow modes, accurate where the fast ones are not.

Check. The propagator with step h/2 is compared, as a matrix in the energy norm, with the one with
step h computed from coefficients changed at random by one part in 1/eps: other solves, another
number of squarings, and one sample of the rounding with which the operator was assembled. It is a
measured difference, not a bound.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

__all__ = ["PencilPropagator", "SteadyPropagator", "steady_propagator"]

EPS = float(np.finfo(float).eps)
#: Modes whose amplitude at T is below e^-DECAY_KEPT times the leading one do not set the step:
#: e^-72 = eps^2, so they are below rounding even with an eigenvector condition number 1/eps.
DECAY_KEPT = 72.0
#: Largest |lambda - s| h of the modes that matter. The [7/8] approximant is then within
#: 7.4e-18 x 2^16 = 5e-13 of the exponential per step (h/2, the step of the returned propagator:
#: 7e-18).
STEP_RATE = 2.0
#: An eigenvalue mu of the resolvent (I - b T A)^-1 gives the rate lambda = (1 - 1/mu)/(b T) with a
#: relative error of about eps/|mu| (times the condition number): below PROBE_TRUST times the
#: largest it is used only to look closer.
PROBE_TRUST = 1e-8
#: The rates are read again after the shift when |s| T moved by more than this (a frame offset).
PROBE_RANGE = 1e4
#: Number of such readings (each gains about 1/(eps |s| T)).
PROBE_PASSES = 5
#: A mode that the first reading cannot resolve and that is not clearly decaying (decay rate below
#: this fraction of its modulus) is read again with a resolvent at its own time scale.
PROBE_DAMPED = 0.1
#: Backward error above which an overdetermined system is taken as inconsistent (1e4 eps: the clean
#: systems give a few eps, whatever their condition number).
PENCIL_BACKWARD_TOL = 1e4 * 2.220446049250313e-16
#: Largest number of further halvings of h when the two propagators disagree.
STEP_HALVINGS = 8
#: The relative difference above which two propagators have no digit in common: halving goes on
#: whatever its trend, and a gain is refused.
NO_DIGIT = 0.1


#: Entries of a power below this (times its largest when that is below 1) are set to 0: the fast modes
#: would otherwise become subnormal numbers, 2 to 4 times slower to multiply (far below any digit of
#: the result). Not relative to a large entry: a coupling of 1e120 must not remove the diagonal.
FLUSH = 1e-100


class _SingularPencil(Exception):
    """The equations do not determine the evolution of the admissible states."""


def _pade_roots() -> tuple[np.ndarray, np.ndarray]:
    """(roots of the numerator, roots of the denominator) of the [7/8] Pade approximant of e^z,
    both with constant term 1."""
    k = 8
    num = [math.comb(k - 1, j) * math.factorial(2 * k - 1 - j) for j in range(k)]
    den = [(-1) ** j * math.comb(k, j) * math.factorial(2 * k - 1 - j) for j in range(k + 1)]

    def roots(c):
        z = np.roots(np.array(c[::-1], dtype=float)).astype(complex)
        return z[np.argsort(z.imag)]
    return roots(num), roots(den)


_NUM, _DEN = _pade_roots()


def _power2(a: np.ndarray) -> np.ndarray:
    """1/a rounded to a power of two (1 where a is 0): scaling by it changes no digit."""
    return np.ldexp(1.0, -np.rint(np.log2(np.where(a > 0, a, 1.0))).astype(int))


class PencilPropagator:
    """Rational functions of A = "-M^-1 L" on the admissible states, by solves with M + b h (L + s M).

    ``Zq``: basis of the admissible states (columns, state coordinates) orthonormal in the energy;
    ``proj``: its left inverse (energy-orthogonal projection of a state on the basis). ``state``,
    ``other``: columns of the evolved and of the other unknowns; the latter have no mass."""

    def __init__(self, M: np.ndarray, L: np.ndarray, state: np.ndarray, other: np.ndarray,
                 Zq: np.ndarray, proj: np.ndarray):
        self.M, self.L = np.asarray(M, dtype=complex), np.asarray(L, dtype=complex)
        self.Zq, self.proj = Zq, proj
        self.k = Zq.shape[1]
        self.solves = 0
        # A combination of non-state unknowns that no equation sees (the mean pressure at k = 0, a
        # redundant tau) is a null vector of M + b h L for every h: a maximal independent set of
        # their columns is kept, which changes no state
        Lo = self.L[:, other]
        cn = np.abs(Lo).max(axis=0, initial=0.0)
        rn = np.abs(Lo).max(axis=1, initial=0.0)
        keep = other
        if other.size:
            R, piv = sla.qr(_power2(rn)[:, None] * Lo * _power2(cn), mode="r", pivoting=True)
            d = np.abs(np.diag(R))
            r = int(np.sum(d > max(Lo.shape) * EPS * d[0])) if d.size and d[0] > 0 else 0
            keep = np.sort(other[piv[:r]])
        self.dropped = int(other.size - keep.size)
        self.cols = np.concatenate([state, keep])
        self.ns = state.size
        self.state = state

    def perturbed(self, rng: np.random.Generator) -> PencilPropagator:
        """The same pencil with every coefficient changed by a random relative amount below eps."""
        out = object.__new__(PencilPropagator)
        out.__dict__.update(self.__dict__)
        out.M = self.M * (1 + EPS * rng.uniform(-1, 1, self.M.shape))
        out.L = self.L * (1 + EPS * rng.uniform(-1, 1, self.L.shape))
        return out

    def shifted_inverse(self, bh: complex, s: complex) -> np.ndarray:
        """(I - bh (A - s))^-1 on the admissible states, in the basis ``Zq``."""
        K = ((1 + bh * s) * self.M + bh * self.L)[:, self.cols]
        R = self.M[:, self.state] @ self.Zq
        r = _power2(np.abs(K).max(axis=1))
        K = r[:, None] * K
        c = _power2(np.abs(K).max(axis=0))
        K, R = K * c, r[:, None] * R
        self.solves += 1
        n, q = K.shape
        if n < q:
            raise _SingularPencil(f"{n} independent equations for {q} unknowns")
        if n == q:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")            # an exactly zero pivot is tested below
                lu, piv = sla.lu_factor(K, check_finite=False)
            if not np.all(np.diag(lu) != 0) or not np.all(np.isfinite(lu)):
                raise _SingularPencil("the matrix M + b h L of the equations is singular")
            X = sla.lu_solve((lu, piv), R, check_finite=False)
        else:
            Q, U = sla.qr(K, mode="economic", check_finite=False)
            d = np.abs(np.diag(U))
            if not d.min() > max(K.shape) * EPS * d.max():
                # a chain of very unequal couplings (dt(a) = 1e15 b, dt(b) = 1e15 c) gives small
                # pivots to a regular matrix: decided on the balanced one
                from ..discretize.equation_scale import equilibrate
                d = np.abs(np.diag(sla.qr(equilibrate(K)[0], mode="r", pivoting=True)[0]))
            if not d.min() > max(K.shape) * EPS * d.max():
                raise _SingularPencil("the matrix M + b h L of the equations is singular on the "
                                     "evolved unknowns")
            X = sla.solve_triangular(U, Q.conj().T @ R, check_finite=False)
            eta = float(np.linalg.norm(K @ X - R) / max(
                np.linalg.norm(K) * np.linalg.norm(X) + np.linalg.norm(R), np.finfo(float).tiny))
            if not eta <= PENCIL_BACKWARD_TOL:
                raise _SingularPencil(f"the equations are not consistent (backward error {eta:.1e})")
        return self.proj @ (c[:self.ns, None] * X[:self.ns])

    def power(self, h: float, s: complex, m: int) -> np.ndarray:
        """r(h (A - s))^(2^m), about e^{(A - s) 2^m h}."""
        eye = np.eye(self.k)
        E = None
        for j, d in enumerate(_DEN):
            S = self.shifted_inverse(h / d, s)
            if j < _NUM.size:
                rho = d / _NUM[j]
                S = rho * eye + (1 - rho) * S
            E = S if E is None else E @ S
        for _ in range(m):
            size = np.abs(E)
            E[size < FLUSH * min(1.0, size.max())] = 0
            E = E @ E
        return E

    def rates(self, h: float, s: complex) -> tuple[np.ndarray, np.ndarray]:
        """(eigenvalues of A - s, whether each is resolved) from the resolvent at the scale h."""
        b = 1 / _DEN[0]
        mu = np.linalg.eigvals(self.shifted_inverse(b * h, s))
        top = float(np.abs(mu).max(initial=0.0))
        mu = mu[np.abs(mu) > mu.size * EPS * top]        # below: infinite, or lost in rounding
        return (1 - 1 / mu) / (b * h), np.abs(mu) > PROBE_TRUST * top

    def survey(self, T: float) -> tuple[complex, float]:
        """(shift s, largest |lambda - s| over the modes that matter over T, at least DECAY_KEPT/T)."""
        s, rho = 0j, 0.0
        for _ in range(PROBE_PASSES):
            lam, ok = self.rates(T, s)
            if not np.any(ok):
                raise _SingularPencil("no eigenvalue of the steady operator could be read")
            fast = lam[~ok & (-lam.real < PROBE_DAMPED * np.abs(lam))]
            lam = lam[ok]
            if fast.size:
                # possibly undamped modes far faster than 1/T: read at their own scale, where an
                # apparent growth due to rounding disappears and a true wave remains
                near, good = self.rates(1 / float(np.abs(fast).max()), s)
                near = near[good]
                lam = np.concatenate([lam, near[np.abs(near) > np.abs(fast).min() / 2]])
            kept = lam[(lam.real.max() - lam.real) * T <= DECAY_KEPT]
            ds = complex(kept.real.max(), (kept.imag.max() + kept.imag.min()) / 2)
            # the dropped modes start at DECAY_KEPT/T: resolved too, so that r damps them like e^z
            rho = max(float(np.abs(kept - ds).max()), DECAY_KEPT / T)
            s += ds
            if abs(ds) * T <= PROBE_RANGE or abs(ds) <= rho:
                break
        return s, rho


@dataclass
class SteadyPropagator:
    """e^{A T} = e^{s T} E in energy-orthonormal coordinates, and how it was obtained."""

    E: np.ndarray
    s: complex
    h: float                # step of the returned propagator, T = 2^m h
    m: int
    change: float           # measured relative difference of ||E||^2 (module docstring, "Check")
    rho: float              # largest |lambda - s| of the modes that matter (>= DECAY_KEPT/T)
    solves: int


def steady_propagator(p: PencilPropagator, T: float, tol: float, *, s: complex,
                      rho: float) -> SteadyPropagator:
    """The propagator over T with the step rule and the check of the module docstring, from the
    ``(s, rho)`` of :meth:`PencilPropagator.survey`. The step is halved again while the check is
    above ``tol`` (an operator so nonnormal that its eigenvalues do not tell its time scales); the
    pair with the smallest difference is returned, for the caller to judge."""
    m = max(0, math.ceil(math.log2(rho * T / STEP_RATE))) if rho * T > STEP_RATE else 0
    rng = np.random.default_rng(0)                  # the same result at every call
    best, last = None, math.inf
    for i in range(STEP_HALVINGS + 1):
        with np.errstate(all="ignore"):             # an overflow gives a refused difference
            q = p.perturbed(rng)
            E0 = q.power(T / 2 ** (m + i), s, m + i)
            E = p.power(T / 2 ** (m + i + 1), s, m + i + 1)
            change = math.inf
            if np.all(np.isfinite(E)) and np.all(np.isfinite(E0)):
                size = float(np.linalg.norm(E, 2))
                if size > 0:
                    # sigma_1 moves by at most the norm of the difference; G = sigma_1^2: twice
                    change = 2 * float(np.linalg.norm(E - E0, 2)) / size
        if best is None or change < best.change:
            best = SteadyPropagator(E, s, T / 2 ** (m + i + 1), m + i + 1, change, rho, 0)
        if change <= tol or (change <= NO_DIGIT and change > last / 2):
            break
        last = change
    best.solves = p.solves + 8 * (i + 1)
    return best
