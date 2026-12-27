"""F1085: a BC refusal blamed the condition, not the time-varying term.

dt(u) = dz(dz(u) - cos(t)*u), u = 0 at the walls: dz(...) is kept whole (its two parts have the
same degree) and, holding t, is stepped explicitly, so u has no implicit z-derivative. The refusal
read "u is not differentiated along z in any implicit term: the condition 'u = 0' has no equation
to close" (the 0.5.2 candidate; 0.5.1 refused the equation as "the time t multiplies an unknown in
an implicit term" and fails this script too). Fix: the message names the term, its time-varying
coefficient and the spelling that keeps the constant part implicit; the advised spelling runs.
"""
from _acceptance import check, passed, start

start(1085, "a wall condition refused because its operator holds t says so")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import BoundaryConditionError  # noqa: E402


def sim(eq):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.equations(eq)
    m.at("walls", u=0)
    return m.simulate(N=16, scheme="SBDF2", dt=1e-3)


try:
    sim("dt(u) = dz(dz(u) - cos(t)*u)")
    msg = ""
except BoundaryConditionError as e:
    msg = str(e)
check("only in explicit terms" in msg and "varies in time (t)" in msg, f"message: {msg[:200]!r}")
s = sim("dt(u) = dz(dz(u)) - dz(cos(t)*u)").initial(u=lambda z: np.sin(np.pi * z))
s.run(steps=10)
check(bool(np.all(np.isfinite(s.grid("u")))), "the advised spelling steps")
passed("term named; dz(dz(u)) - dz(cos(t)*u) runs")
