"""F1131: a moving mean or a uniform start set the scale of the fluctuation.

In the 0.5.2 development build the fluctuation of an unknown was judged against the motion of its mean
since t0 and, for data uniform at t0, against their size for the whole run. u_t - nu u_xx = q + amp cos x
cos 3t with amp = 1e-6, q = 1 (the mean rises by 10): error of the fluctuation 2.7 of itself, 15 steps
(0.5.1: 1.4e-5, 852 steps). Uniform start u0 = 300, forcing 1e-3 cos x cos 3t: error 0.22 of the
fluctuation (0.5.1: 7.8e-8). No warning in either. Fix: each part judged on its own current size.
Oracle: the closed forms of the forced mode.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1131, "EmbeddedError: the fluctuation is judged on itself, never on the mean")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

NU, W, T = 0.1, 3.0, 10.0


def data(U0, amp):
    return lambda x: U0 + amp * np.cos(x)


def run(U0, q, amp, uniform):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="mm", nu=NU, w=W, q=q, amp=amp)
    m.scalar("u")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - nu*dx(dx(u)) = q + amp*f*cos(w*t)")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=U0 if uniform else data(U0, amp))
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while sim.solver.t < T - 1e-12 and n < 40000:
            e.step()
            n += 1
    t = sim.solver.t
    x = np.ravel(sim.coordinate("x"))
    g = np.ravel(np.asarray(sim.grid("u")))
    a = float(((g - g.mean()) * np.cos(x)).mean() * 2)
    forced = amp * (NU * np.cos(W * t) + W * np.sin(W * t) - NU * np.exp(-NU * t)) / (NU ** 2 + W ** 2)
    ex = forced if uniform else amp * np.exp(-NU * t) + forced
    size = amp / W if uniform else amp
    return n, abs(a - ex) / size


out = []
for U0, q, amp, uniform, bound in ((0.0, 1.0, 1e-6, False, 1e-4), (300.0, 1.0, 1e-6, False, 1e-4),
                                    (300.0, 0.0, 1e-3, True, 1e-5), (1.0, 0.0, 1e-6, True, 1e-5)):
    n, rel = run(U0, q, amp, uniform)
    floor = 10 * np.finfo(float).eps * (U0 + q * T) / (amp / W if uniform else amp)   # the oracle's grid rounding
    kind = "uniform start" if uniform else "drifting mean"
    check(rel < bound + floor, f"{kind} U0 = {U0:g}, q = {q:g}, amp = {amp:g}: {n} steps, error {rel:.1e} of the fluctuation")
    out.append(f"{kind} {U0:g}/{q:g}/{amp:g}: {n}, {rel:.0e}")
passed("; ".join(out))
