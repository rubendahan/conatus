"""F1215: an Allen-Cahn front whose guess is displaced, at a tolerance the front's drift passes.

The front is held in place by forces of order exp(-sqrt(2) / eps): the last step passed with the Jacobian of the
iterate before, or the truncated equations pinned the front where the guess had put it. The solve was "converged",
up to 0.6 off, without a warning. Anchor: the odd symmetry of the solution, u(0) = 0, and SciPy solve_bvp."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.integrate import solve_bvp

from conatus.errors import CorrectnessWarning, RankError
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp, lift
from conatus.solvers import NewtonSolver

start(1215, "a front placed by the guess is not returned as converged without a warning")
xs = np.linspace(-1, 1, 501)


def front(ep):
    q, g = 1 / (np.sqrt(2) * ep), np.linspace(-1, 1, 401)
    return solve_bvp(lambda x, y: np.vstack([y[1], (y[0] ** 3 - y[0]) / ep ** 2]), lambda a, b: np.array([a[0] + 1, b[0] - 1]),
                     g, np.vstack([np.tanh(q * g), q / np.cosh(q * g) ** 2]), tol=1e-12, max_nodes=200000).sol(xs)[0]


def solve(ep, N, x0, tol):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = NLBVP([u, t1, t2])
    pb.add_equation((Parameter("e2", ep ** 2) * diff(diff(u, x), x) + u - u * u * u + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(u, x, -1), -1))
    pb.add_equation((interp(u, x, 1), 1))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sol = NewtonSolver(pb, tol=tol, max_iterations=60).solve(
            {u: lambda X: np.tanh((X - x0) / (np.sqrt(2) * ep))}, require_convergence=False)
    uu = np.polynomial.chebyshev.chebval(xs, np.asarray(sol.coeffs["u"]).ravel())
    return sol.converged, any(issubclass(q.category, CorrectnessWarning) for q in rec), uu


for ep, N in ((0.2, 64), (0.1, 48), (0.1, 32)):
    ref = front(ep)
    check(abs(ref[250]) < 1e-6 or ep < 0.15, f"anchor eps {ep}: u(0) = {ref[250]:.1e}")
    for x0 in (0.0, 0.01, 0.1):
        for tol in (1e-3, 1e-4, 1e-8):
            try:
                ok, warned, uu = solve(ep, N, x0, tol)
            except RankError as err:          # the displaced front runs away: refused, with the table of iterations
                check(ep < 0.15 and "Newton iterate" in str(err), f"eps {ep}, N {N}, guess at {x0}, tol {tol:g}: {str(err)[:80]}")
                continue
            err = float(np.abs(uu - ref).max())
            check(warned or err <= max(10 * tol, 1e-3),
                  f"eps {ep}, N {N}, guess at {x0}, tol {tol:g}: converged={ok}, no warning, error {err:.1e}")
            if ep == 0.2:
                # at tol 1e-3 the front is still 2.6e-3 off when the steps pass: the stated error says it
                check(ok and (not warned or err > tol), f"control eps {ep}, guess at {x0}, tol {tol:g}: converged={ok}, warned={warned}")
passed("eps 0.2 converged, with a warning only when the error is above tol; eps 0.1 right, warned or refused for every guess and tolerance")
