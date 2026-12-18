"""F996 (hunt 6G G4): EmbeddedError measures each unknown against its own variation.

Burgers u (Cole-Hopf closed form, the oracle) with a passive scalar c = S + cos x. The u equation
and its solution do not depend on S; with one denominator for all unknowns (the largest, mean
included) the velocity error reached 1.8e-4 (S = 300) and 8.2e-4 (S = 1e5) for tol = 1e-6. The
adaptive run must give the same steps for S = 0, 300, 1e5 and for c rescaled by 1e-12 and 1e12,
and an error of u near tol.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(996, "EmbeddedError per unknown, invariant to offsets and rescalings")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

warnings.simplefilter("ignore")
nu, a0, a1 = 0.1, 1.0, 0.8


def exact(x, t):
    E = a1 * np.exp(-nu * t)
    return 2 * nu * E * np.sin(x) / (a0 + E * np.cos(x))


def scalar_c(A, S):
    return lambda x: A * (S + np.cos(x))


out = {}
for S, A in ((0.0, 1.0), (300.0, 1.0), (1e5, 1.0), (0.0, 1e-12), (0.0, 1e12), (1e5, 1e-12)):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="burgers", nu=nu)
    m.scalar("u")
    m.scalar("c")
    m.equations("dt(u) - nu*dx(dx(u)) = -u*dx(u)", "dt(c) - nu*dx(dx(c)) = -u*dx(c)")
    s = m.simulate(N=64, scheme="RK443", dt=1e-3)
    s.initial(u=lambda x: exact(x, 0.0), c=scalar_c(A, S))
    e = EmbeddedError(s.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    while s.t < 2.0 and n < 5000:
        e.step()
        n += 1
    err = float(np.max(np.abs(s.grid("u") - exact(np.asarray(s.coordinate("x")), s.t))))
    out[(S, A)] = (n, err)
    check(err < 2e-5, f"S = {S:g}, scale {A:g}: error of u {err:.2e} for tol 1e-6 ({n} steps)")
ns = {v[0] for v in out.values()}
check(max(ns) - min(ns) <= 2, f"steps differ with the offset or scale of c: {out}")
passed("steps " + ", ".join(f"{k}: {v[0]}" for k, v in out.items()))
