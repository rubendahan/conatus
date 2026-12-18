"""F1014 (review of 0.5.0, R1): PeriodicNewtonSolver's convergence scale grew as
(N/2)^4 for a fourth-order equation, so a wrong state was returned "converged" at large N.

Each equation was measured against max_i (|J| |x|_v)_i, |x|_v the largest coefficient of the
variable, whose top-mode row is (1 - k_max^2)^2 max|u| for Swift-Hohenberg. At N = 128 and 256
and tol = 1e-8 a guess 30 % off the rolls was converged at iteration 0 with |A - A_ODD| = 0.11
(1e7 x tol), silently (0.5.0 and wip/r051 alike).

Oracle: A_ODD = 0.365243301464940, the odd-subspace Chebyshev solve of the same rolls
(examples/patterns/swift_hohenberg.py, independent of this solver and of N). Sweep N = 16, 64,
128, 256 and tol = 1e-6, 1e-8, 1e-10 from the guess 0.7 A cos x. Pass: every solve converged
after at least one Newton correction, |A - A_ODD| <= 10 tol.
"""
import numpy as np
from _acceptance import check, passed, start

start(1014, "PeriodicNewtonSolver: accuracy follows tol at every N (no k_max^4 scale)")
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, diff  # noqa: E402
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition  # noqa: E402

A_ODD = 0.365243301464940
worst = 0.0
for N in (16, 64, 128, 256):
    for tol in (1e-6, 1e-8, 1e-10):
        cs = CartesianCoordinates("x")
        x = cs["x"]
        u = Field("u", Domain(cs, [RealFourier(x, N, (0, 2 * np.pi), dealias=2)]))
        rr = Parameter("r", 0.1)
        opl = lambda f, x=x: f + diff(diff(f, x), x)  # noqa: E731
        pb = NLBVP([u])
        pb.add_equation((rr * u - opl(opl(u)) - u * u * u, 0))
        s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=30,
                                 phase=PhaseCondition(u, x, kind="sin1"))
        sol = s.solve({u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X)}, require_convergence=False)
        err = abs(sol.harmonic("u", x, 1) - A_ODD)
        where = f"N = {N}, tol = {tol:g}"
        check(sol.converged, f"{where}: not converged\n{sol.explain()}")
        check(len(sol.iterations) >= 2, f"{where}: converged at iteration 0 from a guess 30 % off, "
              f"|A - A_ODD| = {err:.2e}\n{sol.explain()}")
        check(err <= 10 * tol, f"{where}: converged, |A - A_ODD| = {err:.2e} = {err / tol:.1e} x tol"
              f"\n{sol.explain()}")
        worst = max(worst, err / tol)
passed(f"12 solves (N = 16 to 256, tol = 1e-6 to 1e-10): |A - A_ODD| <= {worst:.2g} x tol")
