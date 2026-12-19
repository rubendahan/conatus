"""F1071: a vector offset hid an O(1) wall violation at the start.

u_t = lap(u) / 2 in a box periodic in x with walls in z, u = U0 e_x at the walls, data
(U0 + cos(pi z)) e_x: the start rule removed the constant part of scalar unknowns only, so from
U0 = 1e10 the violation passed as consistent (no InitialDataWarning, no damped start, CNAB2 error
2.8e-3, 245 times the U0 = 0 run; 0.5.1 and the 0.5.2 candidate), for a vector and for a velocity
with pressure. Fix: the offset is removed per component. Oracle: the exact sine series.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1071, "start rule: a vector offset wall value is not the scale of a wall violation")
import conatus as cn  # noqa: E402
from conatus.errors import InitialDataWarning  # noqa: E402

EPS = np.finfo(float).eps


def data(U0):
    return lambda x, z: np.stack(np.broadcast_arrays(U0 + np.cos(np.pi * z) + 0 * x, 0 * x + 0 * z))


def series(z, t):
    n = np.arange(2, 20000, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-0.5 * n ** 2 * np.pi ** 2 * t) * np.sin(n * np.pi * z[None, :])).sum(0)


def run(U0, ns):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="vheat", kappa=0.5)
    if ns:
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) + grad(p) - kappa*lap(u) = -u@grad(u)", "div(u) = 0")
    else:
        m.vector("u")
        m.equations("dt(u) - kappa*lap(u) = 0")
    m.at("walls", u=(U0, 0.0))
    s = m.simulate(N=(8, 32), scheme="CNAB2", dt=1.25e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(u=data(U0))
        s.run(steps=80)
    g = np.asarray(s.grid("u"))
    z = np.ravel(s.coordinate("z"))
    return sum(issubclass(x.category, InitialDataWarning) for x in w), float(np.abs(g[0] - U0 - series(z, s.t)[None, :]).max())


out = []
for ns in (False, True):
    n0, e0 = run(0.0, ns)
    n, e = run(1e10, ns)
    kind = "velocity" if ns else "vector"
    check(n0 == 1 and n == 1, f"{kind}: InitialDataWarning {n0} at U0 = 0, {n} at U0 = 1e10")
    check(e <= 2 * e0 + 100 * EPS * 1e10, f"{kind}: error {e:.1e} at U0 = 1e10, {e0:.1e} at U0 = 0 (0.5.1: 2.8e-3)")
    out.append(f"{kind} {e0:.0e}/{e:.0e}")
passed("; ".join(out))
