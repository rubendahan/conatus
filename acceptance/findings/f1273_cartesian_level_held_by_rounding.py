"""F1273: a Cartesian time stepper returned a mean made of rounding.

lap(q) - e q = cos(pi z), dz(q) = 0, e = 1e-16: the mean of q is the rounding of the source over e (46
times q). Oracle: q = -cos(pi z)/(pi^2 + e).
"""
from _acceptance import check, passed, start

start(1273, "a mean held by a coefficient near rounding")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def error(e):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.scalar("q")
    m.given(S=lambda z: np.cos(np.pi * z))
    m.equations("dt(u) - lap(u) = q*u", f"lap(q) - {e!r}*q = S")
    m.at("walls", "dz(u) = 0", "dz(q) = 0")
    try:
        s = m.simulate(24, scheme="SBDF2", dt=1e-3)
        s.initial(u=lambda z: np.cos(np.pi * z))
        s.run(steps=4)
    except cn.errors.RankError:
        return None
    z = np.ravel(s.coordinate("z"))
    return float(np.max(np.abs(np.asarray(s.grid("q")) * (np.pi ** 2 + e) + np.cos(np.pi * z))))


for e in (1e-13, 1e-16):
    r = error(e)
    check(r is None, f"e = {e:g}: " + ("refused" if r is None else f"accepted, relative error {r:.1e}"))
r = error(1e-6)
check(r is not None and r < 1e-7, f"e = 1e-6: relative error {r}")
passed("refused at 1e-13 and 1e-16, right at 1e-6")
