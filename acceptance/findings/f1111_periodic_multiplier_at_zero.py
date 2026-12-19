"""F1111: conserved Swift-Hohenberg r u - (1 + d^2)^2 u - u^3 + tau = 0,
mean(u) = 0, on (0, 2 pi), r = 0.3, N = 32, phase condition 'sin1'. The multiplier tau is 0 at the
solution (an odd pattern has u^3 of zero mean). The 0.5.2 candidate never converged (40 iterations): tau sat
at 1e-18 and its step was judged against its own zero size. Oracle: a NumPy cosine-Galerkin Newton on the
odd modes, u(0). Pass: converged within 10 iterations, max |u| within 10 tol of the oracle,
|tau| < 1e-12;
control mean(u) = 0.1 (tau = 0.12) converges as before."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.optimize import root

start(1111, "PeriodicNewtonSolver: an unknown that is zero at the solution converges at its equation's rounding")
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, diff, integ  # noqa: E402
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition  # noqa: E402

ks = np.arange(1, 32, 2)
X = 2 * np.pi * np.arange(128) / 128
C = np.cos(np.outer(ks, X))
a0 = np.zeros(ks.size)
a0[0] = 0.6
ga = root(lambda a: (0.3 - (1 - ks ** 2) ** 2) * a - 2 / 128 * (C @ ((a @ C) ** 3)), a0, tol=1e-15).x
UMAX = abs(float(np.sum(ga)))


def solve(M, tol):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    u, tau = Field("u", D), Field("tau", Domain(cs, []))
    lin = u + diff(diff(u, x), x)
    pb = NLBVP([u, tau])
    pb.add_equation((Parameter("r", 0.3) * u - lin - diff(diff(lin, x), x) - u * u * u + tau, 0))
    pb.add_equation((integ(u), 2 * np.pi * M))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=40,
                             phase=PhaseCondition(u, x, kind="sin1", equation=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return s.solve({u: lambda X: M + 0.6 * np.cos(X)}, require_convergence=False)


for tol in (1e-8, 1e-11, 1e-13):
    sol = solve(0.0, tol)
    e = abs(float(np.max(np.abs(sol.grid("u")))) - UMAX)
    t = abs(float(np.ravel(sol.coeffs["tau"])[0]))
    check(sol.converged and len(sol.iterations) - 1 <= 10 and e < 10 * tol and t < 1e-12,
          f"mean 0, tol {tol:g}: converged={sol.converged} in {len(sol.iterations) - 1}, max|u| error {e:.1e}, |tau| {t:.1e}")
sol = solve(0.1, 1e-11)
check(sol.converged, f"control mean 0.1: converged={sol.converged}")
passed("a multiplier that is zero at the solution no longer blocks convergence")
