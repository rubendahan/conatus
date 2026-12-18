"""F992 (hunt 6D D2): the pressure returned with the state is at the state's time.

Taylor-Green with a uniform drift U0 = (1, 0.5) on the 2-pi torus (closed form for u and
p = (cos 2(x - U0 t) + cos 2(y - U0 t)) e^{-4 nu t} / 4); hydrostatic rest (b = z, dz p = b,
p = z^2/2 + c, u = 0). Before, CNAB1/2, CNLF2 and RKGFY returned p wrong by about 100 % every
step (2 P - p_n), RK222/RK443/RKSMR to first order. Now: p error of order >= 1.8 for every scheme
of order >= 2 (first order for SBDF1, RK111, CNAB1), relative error below 2 % at dt = 0.01 (5 % for the first-order schemes), and
the hydrostatic pressure exact after every step.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(992, "pressure at the state's time, every scheme")
import conatus as cn  # noqa: E402
from conatus.expert import SCHEMES  # noqa: E402

warnings.simplefilter("ignore")
nu, U0 = 0.1, (1.0, 0.5)


def tg(scheme, dt, T=1.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), name="TG", nu=nu)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
    s = m.simulate(N=(16, 16), scheme=scheme, dt=dt)
    s.initial(u=lambda x, y: np.stack([np.sin(x) * np.cos(y) + U0[0], -np.cos(x) * np.sin(y) + U0[1]]))
    s.run(until=T)
    x, y = np.meshgrid(s.coordinate("x"), s.coordinate("y"), indexing="ij")
    t = s.t
    pe = 0.25 * (np.cos(2 * (x - U0[0] * t)) + np.cos(2 * (y - U0[1] * t))) * np.exp(-4 * nu * t)
    p = s.grid("p")
    return float(np.max(np.abs(p - p.mean() - pe))) / float(np.max(np.abs(pe)))


first = {"SBDF1", "RK111", "CNAB1"}
orders = {}
for sch in SCHEMES:
    e = [tg(sch, dt) for dt in (0.02, 0.01, 0.005)]
    o = float(np.log2(e[1] / e[2]))
    orders[sch] = o
    lim = 5e-2 if sch in first else 2e-2          # first order: 2.3e-2 (before: about 1 for CN)
    check(e[1] < lim, f"{sch}: relative p error {e[1]:.2e} at dt = 0.01")
    check(o > (0.9 if sch in first else 1.8), f"{sch}: p errors {e} order {o:.2f}")

for sch in SCHEMES:
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(0, 1)), name="rest", nu=1.0)
    m.velocity("u")
    m.pressure("p")
    m.scalar("b")
    m.equations("dt(u) + grad(p) - nu*lap(u) - b*ez = 0", "div(u) = 0", "dt(b) - lap(b) = 0")
    m.at("walls", u=0)
    m.at("bottom", b=0)
    m.at("top", b=1)
    s = m.simulate(N=(8, 16), scheme=sch, dt=0.01)
    s.initial(b=lambda x, z: z + 0 * x)
    for k in range(4):
        s.run(steps=1)
        z = np.asarray(s.coordinate("z"))[None, :]
        p = s.grid("p")
        pe = z ** 2 / 2
        err = float(np.max(np.abs((p - p.mean()) - (pe - pe.mean()))))
        check(err < 1e-10, f"{sch}: hydrostatic p error {err:.2e} after step {k + 1}")
passed("orders " + ", ".join(f"{k} {v:.2f}" for k, v in orders.items()) + "; hydrostatic exact")
