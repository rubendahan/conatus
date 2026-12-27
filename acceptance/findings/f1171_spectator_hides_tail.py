"""F1171: a large decoupled unknown removed the under-resolved warning of the others.

nu u'' - u = -1 on (0, 1), nu = 1e-6, N = 32 is unresolved (the wall layer is 1e-3 thick) and was
warned; beside a decoupled w'' = 1e13 the same u, with the same error, was "not judged, below 1e-10
of the largest unknown", without a warning. So was u written in a unit 1e11 times larger. Each
unknown and each datum is now judged on its own size.

Oracle: the closed form 1 - cosh((z - 1/2)/1e-3) / cosh(500). Control: the resolved w alone and a
resolved small unknown are silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1171, "an unresolved unknown is warned whatever stands beside it")
import conatus as cn  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402


def solve(eq, S):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="skip", nu=1e-6)
    m.scalar("u")
    m.scalar("w")
    m.equations(eq, f"dz(dz(w)) = {S!r}")
    m.at("walls", u=0, w=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(32)
    return sol, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


worst = 0.0
for a, S in ((1.0, 1.0), (1.0, 1e13), (1e-11, 1.0)):
    sol, msgs = solve(f"nu*dz(dz(u)) - u = {-a!r}", S)
    z = sol.coordinate("z").ravel()
    err = np.max(np.abs(sol.grid("u").ravel() / a - 1 + np.cosh((z - 0.5) / 1e-3) / np.cosh(500.0)))
    worst = max(worst, err)
    check(err < 1e-3 or any("u along z" in s for s in msgs), f"u = {a:g}, w = {S:g}: error {err:.1e}, silent")
for a, S in ((1.0, 1e13), (1e-12, 1.0)):
    check(not solve(f"dz(dz(u)) = {a!r}", S)[1], f"resolved u = {a:g} beside {S:g} warned")
passed(f"error {worst:.2g} warned beside 1e13 and in a unit of 1e11")
