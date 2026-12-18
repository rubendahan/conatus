"""F986 (hunt 7G): EmbeddedError judges every unknown given nonzero, at any scale.

On wip/r051 an unknown below 1e-13 of the largest one was left out of the estimate: Burgers u
(max 0.27) next to a decoupled scalar c = S cos x with S >= 3e12 was no longer judged; the steps
grew 3-6 x and the error of u reached 74-116 x tol, without a warning. Oracle: the Cole-Hopf closed
form of u, which does not depend on c. An unknown exactly zero at the start is still left out
while at round-off level, and named.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(986, "EmbeddedError: every unknown given nonzero is measured, whatever its scale")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

nu, a0, a1 = 0.1, 1.0, 0.8


def exact(x, t):
    E = a1 * np.exp(-nu * t)
    return 2 * nu * E * np.sin(x) / (a0 + E * np.cos(x))


def run(S, c_eq="dt(c) - nu*dx(dx(c)) = 0"):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="burgers", nu=nu)
    m.scalar("u")
    m.scalar("c")
    m.equations("dt(u) - nu*dx(dx(u)) = -u*dx(u)", c_eq)
    s = m.simulate(N=64, scheme="RK443", dt=1e-3)
    s.initial(u=lambda x: exact(x, 0.0), c=lambda x: S * np.cos(x))
    e = EmbeddedError(s.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while s.solver.t < 2.0 and n < 5000:
            e.step()
            n += 1
    err = float(np.abs(s.grid("u") - exact(np.asarray(s.coordinate("x")), s.solver.t)).max())
    return n, err, e, [str(x.message) for x in w if "EmbeddedError" in str(x.message)]


res = {}
for S in (1.0, 1e12, 3e12, 1e14, 1e16):
    n, err, e, ws = run(S)
    res[S] = (n, err)
    check(err < 3e-6, f"S = {S:g}: error of u {err:.2e} for tol 1e-6 ({n} steps; r051: 4.7e-5)")
    check(not e.skipped and not ws, f"S = {S:g}: unknowns left out {e.skipped} {ws}")
ns = [v[0] for v in res.values()]
check(max(ns) - min(ns) <= 2, f"steps depend on the spectator's scale: {res}")
n, err, e, ws = run(0.0, "dt(c) - nu*dx(dx(c)) = -u*dx(c)")
check(e.skipped == {"c"} and len(ws) == 1 and "left out so far: c" in e.explain(),
      f"a zero unknown is left out and named: {e.skipped}, {ws}")
passed("steps " + ", ".join(f"S={k:g}: {v[0]}" for k, v in res.items()) + "; zero unknown named")
