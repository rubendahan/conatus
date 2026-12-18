"""F991 (hunts 6D D1, 6G SG1): rows without a time derivative hold at the new time, every scheme.

Heat quench T_t = K T_xx on (0, 1), T = 0 at both walls, T0 = cos(pi x) (T0(0) = 1): the boundary
rows hold from the first step on. Before, CNAB1/2, CNLF2 and RKGFY flipped the wall value
(-1, 1, -1, ...) and RKSMR decayed it by 0.47 per step. Oracle: the sine series of cos(pi x),
b_n = 4 n / (pi (n^2 - 1)) (n even), at t = 0.1; the same with K = 1e-12 and 1e12 (dt scaled by
1/K, so K dt is the same) for the wall value. Taylor-Green velocity plus grad(eps cos x cos 2y)
(div u0 = 5 eps cos x cos 2y != 0): div u at machine precision after one step for every scheme.
Control: a consistent start (sin(pi x)) keeps its closed form exp(-K pi^2 t) sin(pi x).
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(991, "algebraic rows imposed at the new time in every scheme")
import conatus as cn  # noqa: E402
from conatus.expert import SCHEMES  # noqa: E402

warnings.simplefilter("ignore")


def series(x, t, K, nmax=4000):
    n = np.arange(2, nmax, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-K * n ** 2 * np.pi ** 2 * t)
            * np.sin(n * np.pi * x[None, :])).sum(0)


def heat(K, scheme, dt, T0):
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=K)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    s = m.simulate(N=48, scheme=scheme, dt=dt)
    s.initial(T=T0)
    return s


worst = {}
for sch in SCHEMES:
    for K in (1e-12, 1.0, 1e12):
        s = heat(K, sch, 1e-4 / K, lambda x: np.cos(np.pi * x))
        for k in range(3):
            s.run(steps=1)
            w = abs(complex(s.evaluate("T(x=0)")))
            check(w < 1e-10, f"{sch}, K = {K:g}: T(x=0) = {w:.3e} after step {k + 1} (wall value 0)")
    s = heat(0.5, sch, 1e-4, lambda x: np.cos(np.pi * x))
    s.run(until=0.1)
    x = np.asarray(s.coordinate("x"))
    e = float(np.max(np.abs(s.grid("T") - series(x, s.t, 0.5))))
    worst[sch] = e
    # the quench is not smooth at t = 0: the CN schemes ring in the top modes (not L-stable)
    check(e < 2e-2, f"{sch}: error {e:.2e} against the sine series at t = 0.1")
    c = heat(0.5, sch, 1e-4, lambda x: np.sin(np.pi * x))
    c.run(until=0.1)
    ec = float(np.max(np.abs(c.grid("T") - np.exp(-0.5 * np.pi ** 2 * c.t) * np.sin(np.pi * x))))
    check(ec < 2e-4, f"{sch} control (consistent start): error {ec:.2e} (first order: 7e-5)")

eps = 0.1
for sch in SCHEMES:
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), name="TG", nu=0.1)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
    s = m.simulate(N=(16, 16), scheme=sch, dt=0.01)
    s.initial(u=lambda x, y: np.stack([np.sin(x) * np.cos(y) - eps * np.sin(x) * np.cos(2 * y),
                                       -np.cos(x) * np.sin(y) - 2 * eps * np.cos(x) * np.sin(2 * y)]))
    d0 = float(np.max(np.abs(s.evaluate("div(u)"))))
    s.run(steps=1)
    d1 = float(np.max(np.abs(s.evaluate("div(u)"))))
    check(d0 > 0.1 and d1 < 1e-12, f"{sch}: max|div u| {d0:.2e} at t0, {d1:.2e} after one step")
passed("wall value 0 from step 1 for every scheme and K in 1e-12..1e12; div u = 0 after one step; "
       "worst series error " + f"{max(worst.values()):.1e}")
