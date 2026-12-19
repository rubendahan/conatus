"""F1132: a decaying solution was held only to tol x its peak.

In the 0.5.2 development build the scale of a fluctuation was the largest variation it had had, so
u' = -u from cos x with RK443 and tol 1e-6 had a relative error of 0.32 when the mode reached 6.6e-7 of
its start (0.5.1: 1.0e-5, 420 steps; development build 95 steps). Implicit heat from cos 2x: 0.27 (0.5.1
1.0e-5). Fix: each part of the error is judged on its current size.
Oracle: e^{-t} and e^{-4t}.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1132, "EmbeddedError: a decaying mode is held to tol of its current size")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

out = []
for label, eq, k, rate, T in (("u' = -u", "dt(u) = -u", 1, 1.0, 13.8),
                              ("heat", "dt(u) - dx(dx(u)) = 0", 2, 4.0, 3.45)):
    for scheme in ("RK443", "RK222"):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="dec")
        m.scalar("u")
        m.equations(eq)
        sim = m.simulate(N=16, scheme=scheme, dt=1e-3)
        sim.initial(u=(lambda x: np.cos(x)) if k == 1 else (lambda x: np.cos(2 * x)))
        e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
        n = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            while sim.solver.t < T - 1e-12 and n < 40000:
                e.step()
                n += 1
        t = sim.solver.t
        x = np.ravel(sim.coordinate("x"))
        a = float((np.ravel(np.asarray(sim.grid("u"))) * np.cos(k * x)).mean() * 2)
        rel = abs(a - np.exp(-rate * t)) / np.exp(-rate * t)
        check(rel < 1e-4, f"{label} {scheme}: {n} steps to amplitude {np.exp(-rate * t):.1e}, relative error {rel:.1e}")
        out.append(f"{label} {scheme}: {n}, {rel:.0e}")
passed("; ".join(out))
