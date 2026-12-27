"""F1200: an integer parameter wrapped around in int64.

Expert layer: dt(u) = c P**2 u with P = 10**10 given as a Python int, one explicit Euler step of 0.1
with c = 1e-20: u must be 1.1 and came out as 1.0077, with no warning; u/P with an int P was a bare
ValueError. In an LBVP, the factor P + Q with P = Q = 5 * 10**18 came out as -0.84 of its value, and
P**2 with a NumPy int64 wrapped around in the matrix. Fix: a parameter is taken as float where it
enters an evaluation or a matrix. Oracle: closed forms, the coefficient in Python integer arithmetic.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(1200, "an integer parameter gives the result of the same float")
from conatus.discretize import discretize  # noqa: E402
from conatus.ir import (IVP, LBVP, CartesianCoordinates, Constant, Domain, Field, Parameter,  # noqa: E402
                        RealFourier, dt)

cs = CartesianCoordinates("x")
D = Domain(cs, [RealFourier(cs["x"], 8, (0, 2 * np.pi), dealias=1.5)])
u, g = Field("u", D), Field("g", D)
P, Q = Parameter("P"), Parameter("Q")


def euler(coef, scale, params):
    """Error of one explicit Euler step of dt(u) = (scale * coef = 1) u from u = 1."""
    from conatus.timestep import IVPSolver
    pb = IVP([u])
    pb.add_equation((dt(u), Constant(scale) * coef * u))
    s = IVPSolver(discretize(pb, params=params), "RK111", 0.1)
    s.set_state({u: lambda x: 1 + 0 * x})
    s.run(1)
    return float(np.max(np.abs(np.asarray(s.grid("u")) - 1.1)))


def lbvp(lhs, rhs, params):
    """Error of the solution u = 1 of (lhs = 1) u = (rhs = 1) g, g = 1."""
    pb = LBVP([u])
    pb.add_equation((lhs * u, rhs * g))
    v = np.asarray(discretize(pb, params=params).solve({g: lambda x: 1 + 0 * x}).grid("u"))
    return float(np.max(np.abs(v - 1)))


one, big = Constant(1.0), 5 * 10 ** 18
ROWS = [("control: explicit P**2, float", euler, (P ** 2, 1e-20, {"P": 1e10})),
        ("explicit P**2, int 10**10", euler, (P ** 2, 1e-20, {"P": 10 ** 10})),
        ("explicit P + Q, int 5e18", euler, (P + Q, 1e-19, {"P": big, "Q": big})),
        ("LBVP right side (P + Q) g, int 5e18", lbvp, (one, Constant(1e-19) * (P + Q), {"P": big, "Q": big})),
        ("LBVP matrix P**2, int64 10**10", lbvp, (Constant(1e-20) * P ** 2, one, {"P": np.int64(10 ** 10)})),
        # last: a bare ValueError in 0.5.2, which ends the script
        ("explicit u/P, int 7", euler, (P ** -1, 7.0, {"P": 7}))]
bad = []
for name, run, args in ROWS:
    no, out = refused(run, *args)
    print(f"{name}: " + (f"refused {type(out).__name__}" if no else f"error {out:.2e}"))
    if no or out > 1e-12:
        bad.append(f"{name}: {type(out).__name__ if no else f'{out:.2e}'}")
check(not bad, "; ".join(bad))
passed(f"{len(ROWS)} rows to 1e-12")
