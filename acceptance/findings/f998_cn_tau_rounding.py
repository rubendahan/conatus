"""F998 (hunt 6J item 1): the tau entries of the state stay at the rounding level, every scheme.

Under CNAB1, CNAB2 and CNLF2 the tau (multiplier) entries of X had an undamped mode: a 1e-16
perturbation per step grew to 4e-8 .. 1.2e-7 after 800 steps (u itself stayed below 1e-13), so
comparisons of whole states (GPU against CPU, restarts) showed 1e-8 gaps that meant nothing, and
the returned taus were wrong (the same mode as the pressure of 6D D2). Now the multipliers are
written from the step mean, which does not depend on the input taus.

Oracle: an unperturbed twin run (the gap is the response to the injected noise only) and the
closed form of the Cole-Hopf Burgers solution for the u error. Problem: Burgers on (0, pi) with
u = 0 at both walls, two tau variables, Chebyshev N = 48; perturbation 1e-16 uniform per step on
the whole state, 800 steps of dt = 1e-3.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(998, "tau entries at rounding level over 800 steps, every scheme")
from conatus.discretize import discretize  # noqa: E402
from conatus.ir import IVP, CartesianCoordinates, Chebyshev, Domain, Field, diff, dt, interp, lap, lift  # noqa: E402
from conatus.timestep import IVPSolver  # noqa: E402

warnings.simplefilter("ignore")
nu, a = 0.1, 0.5


def exact(X, t):
    e = a * np.exp(-nu * t)
    return 2 * nu * e * np.sin(X) / (1 + e * np.cos(X))


cs = CartesianCoordinates("x")
x = cs["x"]
b = Chebyshev(x, 48, (0, np.pi), dealias=1.5)
D = Domain(cs, [b])
u = Field("u", D)
t1, t2 = Field("t1", D.without(x)), Field("t2", D.without(x))
pb = IVP([u, t1, t2], name="burgers taus")
pb.add_equation((dt(u) - nu * lap(u) + lift(t1, b, -1) + lift(t2, b, -2), -u * diff(u, x)))
pb.add_equation((interp(u, x, "left"), 0))
pb.add_equation((interp(u, x, "right"), 0))
plan = discretize(pb)
SCHEMES = ("SBDF1", "SBDF2", "SBDF3", "SBDF4", "RK111", "RK222", "RK443", "RKSMR", "RKGFY",
           "CNAB1", "CNAB2", "MCNAB2", "CNLF2")
worst = {}
for scheme in SCHEMES:
    ref, s = (IVPSolver(plan, scheme, 1e-3, backend="cpu") for _ in range(2))
    for v in (ref, s):
        v.set_state({u: lambda X: exact(X, 0.0)})
    rng = np.random.default_rng(1)
    for _ in range(800):
        ref.step()
        s.step()
        s.X = s.X + 1e-16 * rng.uniform(-1, 1, s.X.shape)
    dX = float(np.max(np.abs(s.X - ref.X)))
    du = float(np.max(np.abs(s.coeffs("u") - ref.coeffs("u"))))
    worst[scheme] = dX
    check(dX < 1e-10 and du < 1e-12, f"{scheme}: gap after 800 steps: X {dX:.1e}, u {du:.1e}")
passed("X gaps " + ", ".join(f"{k} {v:.0e}" for k, v in worst.items()))
