"""F1212: damped Newton next to the Bratu fold, tol 1e-12.

A step that shrinks by 1 - damping per iteration was taken for a drift as soon as rounding hid the difference: the
solve stopped 4 to 25 times the tolerance off. Anchor: the closed form of the upper Bratu branch."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.optimize import brentq

from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, exp, interp, lift
from conatus.solvers import NewtonSolver

start(1212, "a damped Newton solve near a fold reaches its tolerance")
# u = 2 log(cosh(a) / cosh(a x)), lam = 2 a^2 / cosh(a)^2 on [-1, 1]; the fold is at a tanh(a) = 1
a_star = brentq(lambda a: a * np.tanh(a) - 1, 1.0, 1.5, xtol=1e-15)
lam_c = 2 * a_star ** 2 / np.cosh(a_star) ** 2
xs = np.linspace(-1, 1, 501)
for delta, d in ((1e-6, 0.1), (1e-8, 0.01), (1e-8, 0.05), (1e-8, 1.0)):
    lam = lam_c * (1 - delta)
    # the root in extended precision: in double, a is only known to eps / sqrt(delta), 4e-12 of the answer
    a = np.longdouble(brentq(lambda a, lam=lam: 2 * a * a / np.cosh(a) ** 2 - lam, a_star, 3.0, xtol=1e-15))
    for _ in range(4):
        c = np.cosh(a)
        a = a - (2 * a * a / c ** 2 - np.longdouble(lam)) / (4 * a / c ** 2 * (1 - a * np.tanh(a)))
    exact = lambda x, a=a: np.asarray(2 * np.log(np.cosh(a) / np.cosh(a * x)), float)  # noqa: E731
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 64, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = NLBVP([u, t1, t2])
    pb.add_equation((diff(diff(u, x), x) + Parameter("lam", lam) * exp(u) + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(u, x, -1), 0))
    pb.add_equation((interp(u, x, 1), 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = NewtonSolver(pb, tol=1e-12, damping=d, max_iterations=4000).solve(
            {u: lambda X, f=exact: 1.02 * f(X)}, require_convergence=False)
    uu = np.polynomial.chebyshev.chebval(xs, np.asarray(sol.coeffs["u"]).ravel())
    err = float(np.abs(uu - exact(xs)).max() / exact(0.0))
    print(f"delta {delta:g}, damping {d}: converged={sol.converged} in {len(sol.iterations) - 1}, error {err:.2e}")
    # tol, and the rounding of the residual amplified by the fold: eps / sqrt(delta), 2.2e-12 at 1e-8
    check(sol.converged and err <= 1e-12 + 2 * np.finfo(float).eps / np.sqrt(delta),
          f"delta {delta:g}, damping {d}: converged={sol.converged}, error {err:.2e}")
passed("damping 0.01 to 1, within tol + 2 eps / sqrt(delta) at 1e-6 and 1e-8 from the fold")
