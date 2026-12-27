"""F1211: a nonlinear equation times a factor K, a number, -1, or moved to the right-hand side.

Accurate Allen-Cahn solves (error 4e-12) written so were refused as not converged, for a rounding estimate made of
the terms of the undistributed product. Anchor: SciPy solve_bvp. Same verdict as the
plain form, and as many iterations until the residual is within tol (the steps after that are rounding)."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.integrate import solve_bvp

from conatus.errors import ConatusError
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp, lift
from conatus.solvers import NewtonSolver

start(1211, "the verdict of Newton does not depend on a factor of the equation")
EP, TOL = 0.2, 1e-10
q = 1 / (np.sqrt(2) * EP)
g = np.linspace(-1, 1, 401)
bvp = solve_bvp(lambda x, y: np.vstack([y[1], (y[0] ** 3 - y[0]) / EP ** 2]), lambda a, b: np.array([a[0] + 1, b[0] - 1]),
                g, np.vstack([np.tanh(q * g), q / np.cosh(q * g) ** 2]), tol=1e-12, max_nodes=200000)
xs = np.linspace(-1, 1, 501)
ref = bvp.sol(xs)[0]


def solve(form):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 64, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    core = Parameter("e2", EP ** 2) * diff(diff(u, x), x) + u - u * u * u
    tau = lift(t1, b, -1) + lift(t2, b, -2)
    pb = NLBVP([u, t1, t2])
    if form == "right":
        pb.add_equation((tau, core))
    else:
        pb.add_equation(({"plain": lambda: core, "minus": lambda: -core, "two": lambda: 2 * core}.get(
            form, lambda: Parameter("K", float(form)) * core)() + tau, 0))
    pb.add_equation((interp(u, x, -1), -1))
    pb.add_equation((interp(u, x, 1), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = NewtonSolver(pb, tol=TOL, max_iterations=50).solve({u: lambda X: np.tanh(q * X)}, require_convergence=False)
    uu = np.polynomial.chebyshev.chebval(xs, np.asarray(sol.coeffs["u"]).ravel())
    return sol.converged, sum(i.rel_residual > TOL for i in sol.iterations), float(np.abs(uu - ref).max())


try:
    ok, its, err = solve("plain")
except ConatusError as exc:
    check(False, f"plain form refused: {type(exc).__name__}")
check(ok and err < 1e-9, f"plain form: converged={ok}, {its} iterations, error {err:.1e}")
for form in ("minus", "two", "right", "1e-12", "1e-6", "1", "1e6", "1e12"):
    try:
        ok, n, err = solve(form)
    except ConatusError as exc:
        check(False, f"form {form} refused: {type(exc).__name__}")
    check(ok and n == its and err < 1e-9, f"form {form}: converged={ok}, {n} iterations (plain {its}), error {err:.1e}")
passed(f"nine ways to write the equation: all converged, residual within tol after {its} iterations")
