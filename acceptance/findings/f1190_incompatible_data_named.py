"""F1190 (7E-6): data that break the compatibility condition of a problem with
a gauge constant were solved without a word.

u'' + tc = f, u'(+-1) = 0, integ(u) = 0 with f = -pi^2 cos(pi x) + 0.3, and Stokes flow in a channel
with div(u) + tau_p = q, u = 0 on the walls, mean(q) = 0.25: no solution exists. The gauge constant
takes the value 0.3 (0.25), another equation is solved, the residual is 2e-16 and nothing was said.
Fix: a CorrectnessWarning and an explain() line name the constant and its value. Oracle: the
compatibility integral in closed form. Controls: compatible data, and a constant that a flow rate
determines (G = 3 Q / 2), raise nothing.
"""
import warnings

from _acceptance import check, passed, start

start(1190, "incompatible data of a Neumann or Stokes problem named")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.expert import (LBVP, CartesianCoordinates, Chebyshev, Domain, Field, diff,  # noqa: E402
                            discretize, integ, interp, lift)


def run(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = f()
    return sol, any("tc = " in str(m.message) or "tau_p = " in str(m.message) or "G = " in str(m.message)
                    for m in w)


def line(neumann, f, Q=0.0):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 32, (-1, 1), dealias=1)
    D, P = Domain(cs, [b]), Domain(cs, [b]).without(x)
    u, F, c = Field("u", D), Field("F", D), Field("tc" if neumann else "G", P)
    t1, t2 = Field("t1", P), Field("t2", P)
    pb = LBVP([u, t1, t2, c])
    pb.add_equation((diff(diff(u, x), x) + lift(t1, b, -1) + lift(t2, b, -2) + c, F))
    for side in ("left", "right"):
        pb.add_equation((interp(diff(u, x) if neumann else u, x, side), 0))
    pb.add_equation((integ(u, x), Q))
    sol, said = run(lambda: discretize(pb).solve({F: f}))
    return float(np.ravel(sol.grid(c.name))[0]), said, sol


def stokes(q0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(q=lambda x, z: q0 + np.sin(x) * np.cos(np.pi * z))
    m.equations("-lap(u) + grad(p) = 0", "div(u) = q")
    m.at("walls", u=0)
    sol, said = run(lambda: m.solve((16, 24)))
    return float(np.ravel(sol.grid("tau_p"))[0]), said, sol


def cos(x):
    return -np.pi**2 * np.cos(np.pi * x)


v, said, _ = line(True, cos)
check(abs(v) < 1e-12 and not said, f"compatible Neumann data: tc = {v:.1e}, no warning")
v, said, sol = line(True, lambda x: cos(x) + 0.3)
check(abs(v - 0.3) < 1e-12, f"Neumann defect 0.3: tc = {v:.15g}")
check(said and "NOT COMPATIBLE" in sol.explain(), "Neumann defect 0.3: warned and in explain()")
v, said, _ = stokes(0.0)
check(abs(v) < 1e-12 and not said, f"compatible Stokes data: tau_p = {v:.1e}, no warning")
v, said, sol = stokes(0.25)
check(abs(v - 0.25) < 1e-12, f"Stokes defect 0.25: tau_p = {v:.15g}")
check(said and "NOT COMPATIBLE" in sol.explain(), "Stokes defect 0.25: warned and in explain()")
v, said, _ = line(False, lambda x: 0 * x, 2.0)
check(abs(v - 3.0) < 1e-10 and not said, f"pressure gradient of a given flow rate: G = {v:.12g}, no warning")
passed("defects 0.3 and 0.25 named, three controls silent")
