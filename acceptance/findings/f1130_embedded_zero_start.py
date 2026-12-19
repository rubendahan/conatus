"""F1130: EmbeddedError accepted the first step from zero data unjudged.

A fluid at rest forced by f cos x cos(10 t), RK443, EmbeddedError(adapt=True, tol=1e-6): an unknown zero
at t0 had no scale in the 0.5.2 development build (running maxima), so the estimate of the first step was
0, the step was taken at the user's dt0 and dt doubled; final error 0.97 of an amplitude 0.1 at dt0 = 1
(0.5.1: 1.5e-8). Fix: each part of the error is judged on its current size, the larger at the start
and the end of the step, so a zero start is judged on the size the step gives it.
Oracle: the closed form a(t) = (D cos wt + w sin wt - D e^{-D t}) / (D^2 + w^2).
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1130, "EmbeddedError: the first step from zero data is judged")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

D, W = 0.01, 10.0
out = []
for scheme, dt0 in (("RK443", 1.0), ("RK443", 0.3), ("RK222", 0.3)):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="zs", D=D, w=W)
    m.scalar("u")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - D*dx(dx(u)) = f*cos(w*t)")
    sim = m.simulate(N=16, scheme=scheme, dt=dt0)
    sim.initial(u=0.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e.step()
        t1, rej1 = sim.solver.t, e.rejected
        while sim.solver.t < 3.0 - 1e-12 and n < 40000:
            e.step()
            n += 1
    t = sim.solver.t
    x = np.ravel(sim.coordinate("x"))
    a = float((np.ravel(np.asarray(sim.grid("u"))) * np.cos(x)).mean() * 2)
    err = abs(a - (D * np.cos(W * t) + W * np.sin(W * t) - D * np.exp(-D * t)) / (D * D + W * W))
    check(rej1 > 0 and t1 < 0.05, f"{scheme} dt0 = {dt0:g}: first step at t = {t1:.2e} after {rej1} rejections")
    check(err < 1e-6, f"{scheme} dt0 = {dt0:g}: {n + 1} steps to t = 3, error {err:.1e} (0.5.1: 1.5e-8 at dt0 = 1)")
    out.append(f"{scheme}/{dt0:g}: {n + 1} steps, {err:.0e}")
passed("; ".join(out))
