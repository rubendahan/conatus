"""F1070: EmbeddedError on uniform, seeded and offset unknowns.

R1: the 0.5.2 candidate measured a uniform unknown on the change of its step; at a turning point the
estimate stopped falling with dt (oscillator dt(u) = v, dt(v) = -u, uniform data, RK222, tol 1e-6:
40000 steps to t = 0.0042; 0.5.1: 9901 to 4 pi). R2: a 1e-12 seed became the scale of the evolving
mean (RK443: 40000 steps to t = 1.1; 0.5.1: 776), and a seed of 1e-9 on the logistic equation hit
the 40000-step cap at t = 5.3 on 0.5.1 (its mean error was judged on the seed's variation). Fix:
each part of the step error (uniform, the rest) is judged on its current size; a
seed held only to the rounding of the mean says so and meets the accuracy it states. R3: rho = 1000 + 1e-6 cos x driving w, tol 1e-8: ConvergenceError at t = 0 (0.5.1 met it).
Oracles: cos t, the logistic closed form, a tight ODE solve of the driven pair.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1070, "EmbeddedError: uniform, seeded and offset unknowns")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402


def run(sim, tol, T, cap=40000):
    e = EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)
    n = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while sim.solver.t < T - 1e-12 and n < cap:
            e.step()
            n += 1
    return n, e


def seeded(seed):
    return lambda x: 1.0 + seed * np.cos(3 * x)


def logistic0(seed):
    return lambda x: 0.01 + seed * np.cos(3 * x)


out = []
for scheme, seed, n051 in (("RK222", 0.0, 9901), ("RK443", 0.0, 776), ("RK443", 1e-12, 776)):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="osc", D=0.01)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) - D*dx(dx(u)) - v = 0", "dt(v) - D*dx(dx(v)) + u = 0")
    sim = m.simulate(N=16, scheme=scheme, dt=1e-3)
    sim.initial(u=seeded(seed), v=0.0)
    n, e = run(sim, 1e-6, 4 * np.pi)
    t = sim.solver.t
    err = abs(float(np.mean(np.asarray(sim.grid("u")))) - np.cos(t))
    check(t >= 4 * np.pi - 1e-9 and n <= 1.3 * n051 and err < 1e-4,
          f"oscillator {scheme} seed {seed:g}: {n} steps to t = {t:.3f} (0.5.1: {n051}), error {err:.1e}")
    out.append(f"osc {scheme}/{seed:g} {n}")

for seed in (1e-13, 1e-9):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="logistic", D=0.01)
    m.scalar("u")
    m.equations("dt(u) - D*dx(dx(u)) = u - u*u")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=logistic0(seed))
    n, e = run(sim, 1e-6, 10.0)
    t = sim.solver.t
    exact = 0.01 * np.exp(t) / (0.99 + 0.01 * np.exp(t))
    err = abs(float(np.mean(np.asarray(sim.grid("u")))) - exact)
    check(t >= 10.0 - 1e-9 and err < 1e-5,
          f"logistic seed {seed:g}: {n} steps to t = {t:.3f} (0.5.1: 349 / cap at t ~ 5.5), error {err:.1e}")
    # the seed (linear about the mean): s0 exp(0.91 t) / (0.99 + 0.01 e^t)^2
    x = np.ravel(sim.coordinate("x"))
    s_num = float((np.ravel(np.asarray(sim.grid("u"))) * np.cos(3 * x)).mean() * 2)
    s_ex = seed * np.exp((1 - 0.09) * t) / (0.99 + 0.01 * np.exp(t)) ** 2
    rel = abs(s_num - s_ex) / s_ex
    tt = np.linspace(0.0, t, 2001)            # the seed's largest size: the stated accuracy's unit
    s_pk = float(np.max(seed * np.exp((1 - 0.09) * tt) / (0.99 + 0.01 * np.exp(tt)) ** 2)) if seed else 0.0
    if seed == 1e-13:        # the mean's rounding above tol x the seed's largest variation: said
        check("u" in e.floored, f"logistic seed 1e-13: accuracy said ({e.floored})")
    if "u" in e.floored:     # tol out of reach for the seed (main's rule, r052j3): said, and met
        a = e.floored["u"]
        rpk = abs(s_num - s_ex) / s_pk          # a is relative to the largest variation
        check(rpk <= 10 * max(a, 1e-6), f"logistic seed {seed:g}: seed error {rpk:.1e} of its peak "
              f"({rel:.1e} of its final size), stated accuracy {a:.1e}")
    else:
        check(n <= 1.5 * 349 and rel < 1e-4, f"logistic seed {seed:g}: {n} steps, seed error {rel:.1e}")
    out.append(f"logistic {seed:g} {n} seed {rel:.0e}" + (f"/{e.floored['u']:.0e}" if "u" in e.floored else ""))

from scipy.integrate import solve_ivp  # noqa: E402

R0, amp = 1000.0, 1e-6
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="bq", kap=0.1, nuw=0.05, amp=amp, G=1 / amp, R0=R0, w=3.0)
m.scalar("rho")
m.scalar("wv")
m.given(f=lambda x: np.cos(x))
m.equations("dt(rho) - kap*dx(dx(rho)) = amp*f*cos(w*t)", "dt(wv) - nuw*dx(dx(wv)) = -G*(rho - R0)")
sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
sim.initial(rho=lambda x: 1000.0 + 1e-6 * np.cos(x), wv=0.0)
n, e = run(sim, 1e-8, 4.0)
t = sim.solver.t
r = solve_ivp(lambda s, y: [-0.1 * y[0] + np.cos(3 * s), -0.05 * y[1] - y[0]], (0, t), [1.0, 0.0],
              rtol=1e-13, atol=1e-15, method="DOP853")
x = np.ravel(sim.coordinate("x"))
eb = abs(float(((np.ravel(np.asarray(sim.grid("rho"))) - R0) * np.cos(x)).mean() * 2) / amp - r.y[0, -1])
ew = abs(float((np.ravel(np.asarray(sim.grid("wv"))) * np.cos(x)).mean() * 2) - r.y[1, -1])
check(t >= 4.0 - 1e-9 and eb < 3e-6 and ew < 1e-5 and e.last > 0,
      f"rho = 1000 + 1e-6 cos x, tol 1e-8: {n} steps, error rho' {eb:.1e}, w {ew:.1e} (0.5.1: 1011, 2.3e-10, 1.3e-7)")
out.append(f"R0 {n}")
passed("; ".join(out))
