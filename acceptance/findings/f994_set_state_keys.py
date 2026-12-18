"""F994 (hunt 6C C14): IVPSolver.set_state refuses data it cannot use.

A dict keyed by names, a key of another problem's unknown, or a plain state vector were
accepted and the state started from zero. Oracle: the state holds 0.5 or the call refuses.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(994, "set_state refuses unknown keys and state vectors")
import conatus.expert as X  # noqa: E402
from conatus.ir import IVP, CartesianCoordinates, Domain, Field, RealFourier  # noqa: E402
from conatus.ir import dt as ddt  # noqa: E402


def build(name="u"):
    cs = CartesianCoordinates("x")
    D = Domain(cs, [RealFourier(cs["x"], 8, (0.0, 1.0), dealias=1)])
    u = Field(name, D)
    pb = IVP([u], name="decay")
    pb.add_equation((ddt(u), -1.0 * u))
    return u, X.IVPSolver(X.discretize(pb), "RK443", 0.01)


u, s = build()
v, _ = build("v")
for data in ({"u": lambda x: 0.5 + 0 * x}, np.full(s.system.n, 0.5), [0.5],
             {u: lambda x: 0.5 + 0 * x, "w": 1.0}, {v: lambda x: 0.5 + 0 * x}):
    r, _ = refused(s.set_state, data)
    check(r, f"set_state({type(data).__name__}) accepted: max|u| = {np.abs(s.grid('u')).max():.3f}")
s.set_state({u: lambda x: 0.5 + 0 * x})
check(abs(np.abs(s.grid("u")).max() - 0.5) < 1e-14, "control: {u: 0.5} not held")
u2, _ = build()
s.set_state({u2: lambda x: 0.5 + 0 * x})                   # the same unknown, built again
check(abs(np.abs(s.grid("u")).max() - 0.5) < 1e-14, "control: an equal Field of a rebuild")
passed("names, vectors, extra keys and other unknowns refused; Field keys accepted")
