"""F1112: a direction the equations fix only weakly.
(a) Allen-Cahn kink eps^2 u'' + u - u^3 = 0, u(+-1) = +-1, N = 64, guess tanh(x / (sqrt2 eps)): the
kink's translation is pinned only by exponentially small wall forces. The 0.5.2 candidate kept iterating
after the residual passed, drifted along that translation and returned NOT converged 0.57 (eps 0.1) and
0.24 (eps 0.07) away; 0.5.1 converged with the discretization error. (b) Swift-Hohenberg + 1e-6 cos(2x) u
at tol 1e-13: not converged after 40 iterations. (c) control: Bratu near the fold (lambda_c (1 - 1e-8)),
where the steps along the slow direction are real corrections (0.5.1 converged 2.4e-7 off), also with
damping 0.05 to 0.3 on the upper branch (the first fix of this lot stopped those 2.7e-7 off), and the
periodic damped SH + 1e-3 cos(x + 0.4) (phase -0.4 within 1e-9).
Oracles: scipy solve_bvp (tol 1e-12) for (a); for (b) the pinned phases have sin 2 phi = 0 (the
coefficient is even about 0 and pi/2); (c) the closed form 2 log(cosh a / cosh a x).
Pass: (a) converged, error below the discretization error (measured at tol 1e-8: 2.9e-6, 2.2e-4) x 3;
(b) converged with |sin 2 phi| < 1e-6; (c) converged within 1e-9."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.integrate import solve_bvp
from scipy.optimize import brentq

start(1112, "Newton: a weakly fixed direction neither blocks convergence nor drifts the result")
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, RealFourier, diff,  # noqa: E402
                        exp, interp, lift)
from conatus.solvers import NewtonSolver, PeriodicNewtonSolver  # noqa: E402

xs = np.linspace(-1, 1, 1001)


def cheb(c, x):
    return np.polynomial.chebyshev.chebval(x, np.asarray(c).ravel())


def quiet(f, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **k)


for ep, tol, disc in ((0.1, 1e-10, 2.9e-6), (0.1, 1e-11, 2.9e-6), (0.07, 1e-12, 2.2e-4)):
    e2 = ep * ep
    xm = np.linspace(-1, 1, 401)
    ref = solve_bvp(lambda x, y, e2=e2: np.vstack([y[1], (y[0] ** 3 - y[0]) / e2]), lambda a, b: np.array([a[0] + 1, b[0] - 1]),
                    xm, np.vstack([np.tanh(xm / (np.sqrt(2) * ep)), 1 / (np.sqrt(2) * ep) / np.cosh(xm / (np.sqrt(2) * ep)) ** 2]),
                    tol=1e-12, max_nodes=200000)
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 64, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = NLBVP([u, t1, t2])
    pb.add_equation((Parameter("e2", e2) * diff(diff(u, x), x) + u - u * u * u + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(u, x, -1), -1))
    pb.add_equation((interp(u, x, 1), 1))
    sol = quiet(NewtonSolver(pb, tol=tol, damping=1.0, max_iterations=50, params={"e2": e2}).solve,
                {u: lambda X, ep=ep: np.tanh(X / (np.sqrt(2) * ep))}, require_convergence=False)
    err = float(np.abs(cheb(sol.coeffs["u"], xs) - ref.sol(xs)[0]).max())
    check(sol.converged and err < 3 * disc,
          f"Allen-Cahn eps {ep}, tol {tol:g}: converged={sol.converged}, error {err:.1e} (discretization {disc:g})")

cs = CartesianCoordinates("x")
x = cs["x"]
D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
u, w = Field("u", D), Field("w", D)
lin = u + diff(diff(u, x), x)
pb = NLBVP([u])
pb.add_equation((Parameter("r", 0.1) * u - lin - diff(diff(lin, x), x) - u * u * u + w * u, 0))
s = PeriodicNewtonSolver(pb, tol=1e-13, damping=1.0, max_iterations=40, ncc={w: lambda X: 1e-6 * np.cos(2 * X)})
sol = quiet(s.solve, {u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X + 0.3)}, require_convergence=False)
c = np.asarray(sol.coeffs["u"]).ravel()
ph = float(np.arctan2(-c[3], c[2]))
check(sol.converged and abs(np.sin(2 * ph)) < 1e-6,
      f"Swift-Hohenberg + 1e-6 cos(2x) u, tol 1e-13: converged={sol.converged}, phase {ph:.3e}")

a_star = brentq(lambda a: a * np.tanh(a) - 1.0, 0.5, 2.0, xtol=1e-15)
lam = 2 * a_star ** 2 / np.cosh(a_star) ** 2 * (1 - 1e-8)
a = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - lam, 1e-12, a_star, xtol=1e-15)
cs = CartesianCoordinates("x")
x = cs["x"]
b = Chebyshev(x, 64, (-1, 1), dealias=3 / 2)
D = Domain(cs, [b])
v, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
pb = NLBVP([v, t1, t2])
pb.add_equation((diff(diff(v, x), x) + Parameter("lam", lam) * exp(v) + lift(t1, b, -1) + lift(t2, b, -2), 0))
pb.add_equation((interp(v, x, -1), 0))
pb.add_equation((interp(v, x, 1), 0))
ex = 2 * np.log(np.cosh(a) / np.cosh(a * xs))
for tol in (1e-10, 1e-13):
    sol = quiet(NewtonSolver(pb, tol=tol, damping=1.0, max_iterations=50, params={"lam": lam}).solve,
                {v: lambda X: 0.98 * 2 * np.log(np.cosh(a) / np.cosh(a * X))}, require_convergence=False)
    err = float(np.abs(cheb(sol.coeffs["u"], xs) - ex).max() / np.abs(ex).max())
    check(sol.converged and err < 1e-9, f"Bratu at lambda_c (1 - 1e-8), tol {tol:g}: converged={sol.converged}, error {err:.1e}")
# damped Newton near the fold (review of r052k6, B1): a damped step contracts by 1 - d per iteration,
# and a fixed "does not shrink" bound of 0.9 took every damped step for a drift (d = 0.1, tol 1e-10:
# 2.7e-7 off with a false weak-direction note; the base 9e-11)
au = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - lam, a_star, 20.0, xtol=1e-15)
exu = 2 * np.log(np.cosh(au) / np.cosh(au * xs))
for d, tol in ((0.05, 1e-10), (0.1, 1e-10), (0.3, 1e-10), (0.3, 1e-13)):
    sol = quiet(NewtonSolver(pb, tol=tol, damping=d, max_iterations=2000, params={"lam": lam}).solve,
                {v: lambda X: 1.02 * 2 * np.log(np.cosh(au) / np.cosh(au * X))}, require_convergence=False)
    err = float(np.abs(cheb(sol.coeffs["u"], xs) - exu).max() / np.abs(exu).max())
    check(sol.converged and err < max(10 * tol, 1e-12) and (tol < 2.2e-13 or not any("weakly" in n for n in sol.notes)),
          f"Bratu upper branch at lambda_c (1 - 1e-8), damping {d}, tol {tol:g}: converged={sol.converged} "
          f"in {len(sol.iterations) - 1}, error {err:.1e}")
# periodic, damped: SH + 1e-3 cos(x + 0.4) (pinned at first order), damping 0.05, tol 1e-10
cs = CartesianCoordinates("x")
x = cs["x"]
D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
u, w = Field("u", D), Field("w", D)
lin = u + diff(diff(u, x), x)
pb = NLBVP([u])
pb.add_equation((Parameter("r", 0.1) * u - lin - diff(diff(lin, x), x) - u * u * u + w, 0))
s = PeriodicNewtonSolver(pb, tol=1e-10, damping=0.05, max_iterations=2000, ncc={w: lambda X: 1e-3 * np.cos(X + 0.4)})
sol = quiet(s.solve, {u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X + 0.3)}, require_convergence=False)
c = np.asarray(sol.coeffs["u"]).ravel()
ph = float(np.arctan2(-c[3], c[2]))
check(sol.converged and abs(ph + 0.4) < 1e-9, f"SH + 1e-3 cos(x + 0.4), damping 0.05, tol 1e-10: converged={sol.converged}, "
      f"phase {ph:.12f}")
passed("a kink and a weakly pinned pattern converge without drifting; near the fold the slow steps are kept, damped or not")
