"""F1110: Berman porous channel f'''' = Re (f' f'' - f f'''), f(+-1) = +-1,
f'(+-1) = 0, Re = 1, N = 32 and 64, tol 1e-13 and 1e-14. The 0.5.2 candidate returned NOT converged at
iteration 2 (f''(1) already exact to 1e-15): its accuracy bound took the residual over each equation's own
terms, which is the rounding of terms that do not cancel, and its note spoke of an offset that the problem
does not have. Oracle: scipy solve_bvp (tol 1e-12) for f''(1). Pass: converged, f''(1) within 1e-8 of the
oracle, no word of an offset."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.integrate import solve_bvp

start(1110, "Newton: a residual at the rounding of terms that do not cancel never blocks convergence")
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp, lift  # noqa: E402
from conatus.solvers import NewtonSolver  # noqa: E402

ym = np.linspace(-1, 1, 201)
ref = solve_bvp(lambda y, F: np.vstack([F[1], F[2], F[3], (F[1] * F[2] - F[0] * F[3])]),
                lambda a, b: np.array([a[0] + 1, b[0] - 1, a[1], b[1]]), ym,
                np.vstack([1.5 * ym - 0.5 * ym ** 3, 1.5 - 1.5 * ym ** 2, -3 * ym, -3 + 0 * ym]), tol=1e-12, max_nodes=100000)
F2 = float(ref.sol(1.0)[2])
for N in (32, 64):
    for tol in (1e-13, 1e-14):
        cs = CartesianCoordinates("y")
        y = cs["y"]
        b = Chebyshev(y, N, (-1, 1), dealias=3 / 2)
        D = Domain(cs, [b])
        f = Field("f", D)
        ts = [Field(f"t{i}", D.without(y)) for i in range(4)]
        d = lambda g, y=y: diff(g, y)  # noqa: E731
        pb = NLBVP([f, *ts])
        pb.add_equation((d(d(d(d(f)))) - Parameter("Re", 1.0) * (d(f) * d(d(f)) - f * d(d(d(f))))
                         + lift(ts[0], b, -1) + lift(ts[1], b, -2) + lift(ts[2], b, -3) + lift(ts[3], b, -4), 0))
        pb.add_equation((interp(f, y, -1), -1))
        pb.add_equation((interp(f, y, 1), 1))
        pb.add_equation((interp(d(f), y, -1), 0))
        pb.add_equation((interp(d(f), y, 1), 0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = NewtonSolver(pb, tol=tol, damping=1.0, max_iterations=30, params={"Re": 1.0}).solve(
                {f: lambda Y: 1.5 * Y - 0.5 * Y ** 3}, require_convergence=False)
        c = np.polynomial.chebyshev.chebder(np.asarray(sol.coeffs["f"]).ravel(), 2)
        e = abs(float(np.polynomial.chebyshev.chebval(1.0, c)) - F2)
        check(sol.converged and e < 1e-8 and "offset" not in sol.explain(),
              f"Berman Re = 1, N = {N}, tol {tol:g}: converged={sol.converged}, f''(1) error {e:.1e}")
passed("Berman at tol 1e-13 / 1e-14 converges to the oracle, with no offset note")
