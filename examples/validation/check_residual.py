"""Residual of the continuous equations, evaluated without any Conatus operator.

A small backward residual of the matrix problem says that the discrete problem is solved. It does
not say that the discrete problem is the Orr-Sommerfeld equation. Here the computed eigenfunction
is taken on its grid (values at the Chebyshev points, nothing else), interpolated by NumPy
(numpy.polynomial.chebyshev), differentiated by NumPy, and put into the continuous equations at
2001 equally spaced points, walls included. The residual is divided by the largest sum of the
magnitudes of the terms of the equation.

Two forms of the same problem (plane Poiseuille flow, Re = 8000, alpha = 1):

* the fourth-order equation for v: its residual needs v'''', and the fourth derivative of a
  polynomial of degree N - 1 multiplies the rounding of its coefficients by about N^8 / 105 at the
  walls, so the residual stops falling near N = 64 and then grows with N. The table shows both
  the whole channel and the part |y| <= 0.9;
* the equations in velocity and pressure (second derivatives only), where the residual keeps
  falling to the rounding level.

The conditions at the walls are evaluated from the same interpolant.

Oracle: the equations themselves. The eigenvalue used is the computed one nearest the root of the
dispersion relation found by oracles.shooting_eigenvalue.

Run: python examples/validation/check_residual.py
"""
import numpy as np
from numpy.polynomial import Chebyshev

from _report import Report, main
from models import leading, primitive, scalar
from oracles import PROFILES, collocation_spectrum, shooting_eigenvalue

PROFILE, RE, ALPHA = "poiseuille", 8000.0, 1.0
SIZES = (32, 48, 64, 96, 128)
POINTS = np.linspace(-1.0, 1.0, 2001)
INNER = np.abs(POINTS) <= 0.9


def interpolant(y: np.ndarray, f: np.ndarray) -> Chebyshev:
    """The polynomial of degree len(y) - 1 through the grid values (complex), by NumPy."""
    deg = y.size - 1
    return Chebyshev.fit(y, f.real, deg, domain=[-1, 1]) + 1j * Chebyshev.fit(y, f.imag, deg, domain=[-1, 1])


def nearest_mode(res, c_ref: complex):
    i = int(np.argmin(np.abs(np.asarray(res.values) - c_ref)))
    return complex(res.values[i]), res.mode(i), float(res.residuals[i])


def scalar_residual(n: int, c_ref: complex) -> tuple[float, float, float, float, float]:
    U, ddU = PROFILES[PROFILE]
    c, mode, backward = nearest_mode(scalar(PROFILE, RE, ALPHA).eigenvalues(N=n), c_ref)
    v = interpolant(np.asarray(mode.coordinate("y")), np.asarray(mode["v"]))
    y = POINTS
    lap = v.deriv(2)(y) - ALPHA**2 * v(y)
    bih = v.deriv(4)(y) - 2 * ALPHA**2 * v.deriv(2)(y) + ALPHA**4 * v(y)
    terms = [(U(y) - c) * lap, -ddU(y) * v(y), -bih / (1j * ALPHA * RE)]
    r, size = np.abs(sum(terms)), np.max(sum(np.abs(t) for t in terms))
    walls = max(abs(v(-1.0)), abs(v(1.0)), abs(v.deriv(1)(-1.0)), abs(v.deriv(1)(1.0))) / np.max(np.abs(v(y)))
    return r.max() / size, r[INNER].max() / size, walls, backward, abs(c - c_ref)


def primitive_residual(n: int, c_ref: complex) -> tuple[float, float, float, float]:
    U, _ = PROFILES[PROFILE]
    dU = lambda y: -2.0 * y
    c, mode, backward = nearest_mode(primitive(PROFILE, RE, ALPHA).eigenvalues(N=n), c_ref)
    grid = np.asarray(mode.coordinate("y"))
    u, v, p = (interpolant(grid, np.asarray(mode[name])) for name in ("u", "v", "p"))
    y, nu, ia = POINTS, 1.0 / RE, 1j * ALPHA
    rows = [[ia * (U(y) - c) * u(y), dU(y) * v(y), ia * p(y), -nu * (u.deriv(2)(y) - ALPHA**2 * u(y))],
            [ia * (U(y) - c) * v(y), p.deriv(1)(y), -nu * (v.deriv(2)(y) - ALPHA**2 * v(y))],
            [ia * u(y), v.deriv(1)(y)]]
    size = max(np.max(sum(np.abs(t) for t in row)) for row in rows)
    r = max(np.max(np.abs(sum(row))) for row in rows) / size
    top = max(np.max(np.abs(u(y))), np.max(np.abs(v(y))))
    walls = max(abs(f(s)) for f in (u, v) for s in (-1.0, 1.0)) / top
    return r, walls, backward, abs(c - c_ref)


def run() -> int:
    rep = Report("residual", "residual of the continuous equations, evaluated with NumPy only")
    guess = leading(collocation_spectrum(PROFILE, RE, ALPHA, 128), 1)[0]
    c_ref, _, _ = shooting_eigenvalue(PROFILE, RE, ALPHA, guess)
    print(f"\n{PROFILE}, Re = {RE:g}, alpha = {ALPHA:g}, least stable mode, oracle c = {c_ref:.12f}")
    print("\n  fourth-order equation for v")
    print("     N   residual   residual, |y|<=0.9   wall conditions   matrix residual   |c - c*|")
    best_all, best_inner, worst_wall = np.inf, np.inf, 0.0
    for n in SIZES:
        r, ri, w, b, e = scalar_residual(n, c_ref)
        best_all, best_inner, worst_wall = min(best_all, r), min(best_inner, ri), max(worst_wall, w if n >= 48 else 0.0)
        print(f"  {n:4d}   {r:8.1e}   {ri:18.1e}   {w:15.1e}   {b:15.1e}   {e:8.1e}", flush=True)
    print("\n  velocity and pressure (u, v, p)")
    print("     N   residual   wall conditions   matrix residual   |c - c*|")
    last, worst_wall_p = np.inf, 0.0
    for n in SIZES:
        r, w, b, e = primitive_residual(n, c_ref)
        last, worst_wall_p = r, max(worst_wall_p, w if n >= 48 else 0.0)
        print(f"  {n:4d}   {r:8.1e}   {w:15.1e}   {b:15.1e}   {e:8.1e}", flush=True)
    rep.section("what the tables must show")
    rep.row("v equation: smallest residual over the sizes", best_all, 1e-6)
    rep.row("v equation: smallest residual in |y| <= 0.9", best_inner, 1e-9)
    rep.row("v equation: wall conditions v = v' = 0, N >= 48", worst_wall, 1e-9)
    rep.row(f"(u, v, p): residual at N = {SIZES[-1]}", last, 1e-9)
    rep.row("(u, v, p): wall conditions u = v = 0, N >= 48", worst_wall_p, 1e-9)
    return rep.finish()


if __name__ == "__main__":
    main(run)
