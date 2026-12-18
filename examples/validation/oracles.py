"""Independent oracles of the validation checks: NumPy and SciPy only, no Conatus import.

Two methods for the Orr-Sommerfeld equation, each different from the ultraspherical tau
discretisation of the library:

* :func:`collocation_spectrum`: Chebyshev collocation at Gauss-Lobatto points with dense
  differentiation matrices; the clamped conditions v = v' = 0 are built into the fourth derivative
  by writing v = (1 - y^2) q. It returns the whole spectrum. Dense fourth-derivative matrices lose
  digits to rounding as their size grows, so this oracle is good to about 1e-7 here; its change
  between two of its own resolutions is printed next to every comparison.
* :func:`shooting_eigenvalue`: integration of the equation across the channel in compound-matrix
  form (the six 2 x 2 minors of two solutions that satisfy the conditions at the lower wall), with
  an explicit Runge-Kutta method of order 8 and a secant iteration on the eigenvalue. It uses no
  discretisation matrix and refines one eigenvalue from a starting guess to about 1e-11.

Both work on the dimensionless problem: y in [-1, 1], profile U(y), wave exp(i alpha (x - c t)),

    (U - c) (D^2 - alpha^2) v - U'' v = (D^2 - alpha^2)^2 v / (i alpha Re),   v = Dv = 0 at y = -1, 1.

:func:`squire_spectrum` is the second-order companion (wall-normal vorticity of an oblique wave).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla
from scipy.integrate import solve_ivp

# Profiles of the checks: name -> (U, U''), functions of the dimensionless wall-normal coordinate.
PROFILES = {
    "poiseuille": (lambda y: 1.0 - y**2, lambda y: -2.0 + 0.0 * y),
    "couette": (lambda y: 1.0 * y, lambda y: 0.0 * y),
    "couette-poiseuille": (lambda y: 1.0 - y**2 + 0.3 * y, lambda y: -2.0 + 0.0 * y),
    "cosine": (lambda y: np.cos(0.5 * np.pi * y), lambda y: -0.25 * np.pi**2 * np.cos(0.5 * np.pi * y)),
}


def cheb(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Differentiation matrix (n + 1) x (n + 1) and the Gauss-Lobatto points y_j = cos(pi j / n)."""
    y = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.ones(n + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(n + 1)
    dy = y[:, None] - y[None, :]
    D = (c[:, None] / c[None, :]) / (dy + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    return D, y


def collocation_spectrum(profile: str, Re: float, alpha: float, n: int = 128) -> np.ndarray:
    """Every eigenvalue c of the Orr-Sommerfeld equation by Chebyshev collocation with n + 1 points."""
    U, ddU = PROFILES[profile]
    D, y = cheb(n)
    D2 = D @ D
    D3 = D2 @ D
    D4 = D2 @ D2
    yi = y[1:-1]
    # v = (1 - y^2) q with q = 0 at the walls: v'''' = (1 - y^2) q'''' - 8 y q''' - 12 q''
    S = np.diag(np.concatenate([[0.0], 1.0 / (1.0 - yi**2), [0.0]]))
    D4 = ((np.diag(1.0 - y**2) @ D4 - 8.0 * np.diag(y) @ D3 - 12.0 * D2) @ S)[1:-1, 1:-1]
    D2 = D2[1:-1, 1:-1]
    one = np.eye(n - 1)
    lap = D2 - alpha**2 * one
    A = np.diag(U(yi)) @ lap - np.diag(ddU(yi)) - (D4 - 2.0 * alpha**2 * D2 + alpha**4 * one) / (1j * alpha * Re)
    c = sla.eigvals(A, lap)
    return c[np.isfinite(c)]


def squire_spectrum(profile: str, Re: float, alpha: float, k2: float, n: int = 128) -> np.ndarray:
    """Eigenvalues c of the Squire equation (U - c) eta = (D^2 - k2) eta / (i alpha Re), eta = 0 at
    the walls: the wall-normal vorticity modes of an oblique wave with alpha^2 + beta^2 = k2."""
    U, _ = PROFILES[profile]
    D, y = cheb(n)
    D2 = (D @ D)[1:-1, 1:-1]
    yi = y[1:-1]
    return sla.eigvals(np.diag(U(yi)) - (D2 - k2 * np.eye(n - 1)) / (1j * alpha * Re))


def _dispersion(c: complex, profile: str, Re: float, alpha: float, rtol: float) -> complex:
    """The compound-matrix determinant at the upper wall: zero when c is an eigenvalue.

    With phi'''' = a phi'' + b phi and two solutions phi1, phi2 that vanish with their first
    derivative at y = -1, the minors z1 = phi1 phi2' - phi1' phi2, ..., z6 = phi1'' phi2''' -
    phi1''' phi2'' obey a linear system of six equations; z1(1) = 0 is the condition that a
    combination of phi1 and phi2 also satisfies the conditions at y = 1."""
    U, ddU = PROFILES[profile]

    def rhs(y, z):
        u = U(y) - c
        a = 2.0 * alpha**2 + 1j * alpha * Re * u
        b = -(alpha**4 + 1j * alpha * Re * (alpha**2 * u + ddU(y)))
        return [z[1], z[2] + z[3], z[4] + a * z[1], z[4], z[5] + a * z[3] - b * z[0], -b * z[1]]

    z0 = np.zeros(6, dtype=complex)
    z0[5] = 1.0
    sol = solve_ivp(rhs, (-1.0, 1.0), z0, method="DOP853", rtol=rtol, atol=1e-200)
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        raise RuntimeError(f"shooting oracle: integration failed at c = {c} ({sol.message})")
    return sol.y[0, -1]


def shooting_eigenvalue(profile: str, Re: float, alpha: float, guess: complex, *, rtol: float = 1e-13,
                        tol: float = 1e-12, max_iter: int = 25) -> tuple[complex, int, float]:
    """(c, iterations, last step): the root of the dispersion relation nearest ``guess``, by a
    secant iteration in the complex plane, stopped when a step is below ``tol`` (relative) or after
    ``max_iter`` iterations. The integration does not use the guess; the guess only selects which
    eigenvalue is refined. The last step is the size of the final correction: the caller reads it
    as the precision reached."""
    c0, c1 = complex(guess), complex(guess) * (1.0 + 1e-4) + 1e-5j
    f0 = _dispersion(c0, profile, Re, alpha, rtol)
    step = abs(c1 - c0)
    for it in range(1, max_iter + 1):
        f1 = _dispersion(c1, profile, Re, alpha, rtol)
        if f1 == f0:
            return c1, it, step
        c2 = c1 - f1 * (c1 - c0) / (f1 - f0)
        c0, f0, c1 = c1, f1, c2
        step = abs(c1 - c0)
        if step <= tol * max(1.0, abs(c1)):
            return c1, it, step
    return c1, max_iter, step
