"""Is an eigenvalue zero at every point of a curve of equilibria (a free phase, a conserved quantity)?

At a point x of the curve the smallest singular value of J(x) is that of the exact equilibrium up to the
error of x, so it cannot be compared with rounding before that error is removed. The point is therefore refined
first, on a copy: Newton at fixed parameter, without its component along the near-null directions (along a circle of
equilibria they lead nowhere). A neutral mode then falls to a few eps; a slow rate stays where it is.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

_EPS = float(np.finfo(float).eps)

#: The Jacobian counts as singular when, at the refined point and with the terms of its rows and columns brought to
#: size 1, its smallest singular value is below NEUTRAL_LEVEL eps. Measured: at most 80 on 2600 curves with a neutral
#: mode (two others are missed), at least 1100 on 3000 ordinary ones (the lowest: dense, rates from 1 to 1e10).
NEUTRAL_LEVEL = 150.0
#: Above this value, at the point as it is, no refinement is tried: the Jacobian is not near-singular.
NEUTRAL_GATE = 1e-2
#: Points of the curve examined: both ends, the middle, and two between.
NEUTRAL_POINTS = 5
_REFINEMENTS = 5       # Newton is quadratic here: 1e-3 needs three
_NEAR = 6              # near-null directions followed


def _smallest_singular(B: np.ndarray, m: int):
    """The m smallest singular values of B (ascending), their left and right vectors, and a solver with B: inverse
    iteration on one LU, some twenty times cheaper than an SVD at n = 800."""
    lu, piv, _ = sla.lapack.dgetrf(B)                # lu_factor would warn the user of the zero pivot
    d = np.diag(lu).copy()
    tiny = _EPS * max(float(np.abs(d).max()), _EPS)
    np.fill_diagonal(lu, np.where(np.abs(d) < tiny, tiny, d))       # a singular B: its null vector still comes out
    V = np.linalg.qr(np.random.default_rng(0).standard_normal((len(B), m)))[0]
    for _ in range(3):
        V = np.linalg.qr(sla.lu_solve((lu, piv), V, trans=1, check_finite=False))[0]
        V = np.linalg.qr(sla.lu_solve((lu, piv), V, check_finite=False))[0]
    U, s, Wt = np.linalg.svd(B @ V, full_matrices=False)
    return s[::-1], U[:, ::-1], (V @ Wt.T)[:, ::-1], lambda b: sla.lu_solve((lu, piv), b, check_finite=False)


def _unit_scales(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factors of the rows and of the columns that bring the largest entry of each to 1, the same matrix whatever
    the units. Ruiz's sweeps alone end on a matrix that depends on where they start (a beam with one unit per grid
    value lost four digits); they start here from the factors that bring all the logarithms closest to 0, which
    are unique (Curtis and Reid)."""
    E = (T > 0).astype(float)
    L = np.log(np.where(T > 0, T, 1.0))
    rows, cols = np.maximum(E.sum(axis=1), 1.0), np.maximum(E.sum(axis=0), 1.0)
    # one free constant per block, without effect on the scaled matrix: the small diagonal settles it
    v = np.linalg.solve(np.diag(cols * (1 + 1e-10)) - E.T @ (E / rows[:, None]),
                        E.T @ (L.sum(axis=1) / rows) - L.sum(axis=0))
    r, c = np.exp(-(L.sum(axis=1) + E @ v) / rows), np.exp(v)
    T = T * r[:, None] * c
    for _ in range(12):
        a, b = np.sqrt(T.max(axis=1)), np.sqrt(T.max(axis=0))
        a[a == 0], b[b == 0] = 1.0, 1.0
        r, c, T = r / a, c / b, T / a[:, None] / b
    return r, c


def _is_singular(system, z: np.ndarray, pars) -> bool:
    """J is singular up to rounding at the equilibrium nearest to the point z = (x, p), p fixed."""
    n, par, x = system.n, pars(z), np.array(z[:-1], float)
    J = np.asarray(system.J(x, par), float)
    # the size of the terms of each entry, by its answer to a small relative change of the state and the parameter:
    # p - x^2 - y^2 is rounding on a circle, and scaling by the entry itself would make it 1
    h = 1e-7
    moved = z * (1 + h * np.cos(1.0 + np.arange(n + 1)))
    T = np.abs(J) + np.abs(np.asarray(system.J(moved[:-1], pars(moved)), float) - J) / h
    r, c = _unit_scales(T)
    T = T * r[:, None] * c
    level = NEUTRAL_LEVEL * _EPS
    if system.J_error is not None:                   # a Jacobian by finite differences is known less well
        level = max(level, 3 * float(np.linalg.norm(system.J_error(x, par) * r[:, None] * c)))
    last = np.inf
    for k in range(_REFINEMENTS + 1):
        s, U, V, solve = _smallest_singular(J * r[:, None] * c, min(n, _NEAR))
        if s[0] <= level:
            return True
        if s[0] > NEUTRAL_GATE or k == _REFINEMENTS:
            return False
        g, size = r * system.G(x, par), float((T @ np.abs(x / c)).max())
        if size == 0:                                # the state zero has no error to remove
            return False
        # a direction whose singular value is below the residual is not known to be regular: not followed
        near = max(1, int((s <= 100 * max(float(np.abs(g).max()) / size, n * _EPS)).sum()))
        d = solve(g - U[:, :near] @ (U[:, :near].T @ g))
        d -= V[:, :near] @ (V[:, :near].T @ d)
        step = float(np.abs(d).max() / np.abs(x / c).max())
        if step <= 4 * _EPS or step > last / 2:      # as close as double precision goes
            return False
        x, last = x - c * d, step
        J = np.asarray(system.J(x, par), float)
    return False


def always_neutral(system, points, pars) -> bool:
    """An eigenvalue is zero at every point examined. Nothing of the curve is changed."""
    if len(points) < 3:                  # one zero eigenvalue is a bifurcation, not a neutral mode
        return False
    calls = system.n_G
    k = np.unique(np.linspace(0, len(points) - 1, NEUTRAL_POINTS).round().astype(int))
    try:                                 # the ends first: an ordinary curve is settled by one of them
        with np.errstate(all="ignore"):
            return all(_is_singular(system, points[i].z, pars) for i in [k[-1], *k[:-1]])
    except Exception:                    # noqa: BLE001 (user functions, beside the curve: no reason to lose it)
        return False
    finally:
        system.n_G = calls
