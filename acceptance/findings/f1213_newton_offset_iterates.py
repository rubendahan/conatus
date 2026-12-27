"""F1213: u'' - (u - c)^3 = f, Robin condition, u = c + v(z) with a constant c up to 1e12.

The rounding of the iterate grew at every iteration, until a coefficient of the linearized equation was refused as
unresolved. Anchor: the manufactured v. The iterate stays at the rounding of c, and the verdict says what is lost."""
import warnings

import numpy as np
from _acceptance import check, passed, start

from conatus.errors import ConatusError
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp, lift
from conatus.solvers import NewtonSolver

start(1213, "an offset of the unknown does not make the Newton iterates noisy")


def v(z):
    return np.cos(2 * z) + z / 2


for c in (0.0, 1e3, 1e6, 1e9, 1e12):
    cs = CartesianCoordinates("z")
    z = cs["z"]
    b = Chebyshev(z, 24, (0, 1), dealias=1)
    D = Domain(cs, [b])
    u, F, t1, t2 = Field("u", D), Field("f", D), Field("t1", D.without(z)), Field("t2", D.without(z))
    w = u - Parameter("c", c)
    pb = NLBVP([u, t1, t2])
    pb.add_equation((diff(diff(u, z), z) - w * w * w - F + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(diff(u, z), z, "left"), 0.5))
    pb.add_equation((interp(diff(u, z), z, "right") + 2 * interp(u, z, "right"), -2 * np.sin(2.0) + 0.5 + 2 * v(1.0) + 2 * c))
    s = NewtonSolver(pb, tol=1e-11, max_iterations=30, ncc={F: lambda q: -4 * np.cos(2 * q) - v(q) ** 3})
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            sol = s.solve({u: lambda q, c=c: c + v(q) + 0.2 * q * (1 - q)}, require_convergence=False)
        except ConatusError as exc:
            check(False, f"c = {c:g} refused: {type(exc).__name__}")
    a = np.array(np.asarray(sol.coeffs["u"]).ravel(), dtype=float)
    a[0] -= c
    q = np.linspace(0, 1, 201)
    err = float(np.abs(np.polynomial.chebyshev.chebval(2 * q - 1, a) - v(q)).max())
    check(err <= 1e-12 + 100 * np.finfo(float).eps * c, f"c = {c:g}: error {err:.1e}, converged={sol.converged}")
    check(sol.converged or len(W) > 0, f"c = {c:g}: not converged and no warning")
passed("error at the rounding of c for c = 0 to 1e12")
