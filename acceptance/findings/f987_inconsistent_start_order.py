"""F987 (hunt 7A): initial data that violate a wall condition keep the scheme's order.

Lot r051c projected such a state at t0 with the first step's operator (a layer of width sqrt(dt)
in the data): against the exact series RK443 fell from order 3 to 1 and SBDF2 from 2 to 1 (2e5 x
worse at dt = 3e-4); 0.5.0 kept the state, but CNAB2 was O(1) wrong (hunt 6G SG1). Now the state
is kept and the schemes that do not damp stiff modes (CNAB1/2, CNLF2, RKGFY) take their first step
with RK443 substeps. Oracle: the exact series of T_t = T_xx / 2 on (0, 1), T = 0 at the walls,
T0 = cos(pi x): T = sum_{n even} 4n/(pi(n^2-1)) exp(-n^2 pi^2 t / 2) sin(n pi x), at t = 0.1.
Second oracle (D0.2 test A0): the DAE dt(u) - dz(w) + u = 0, w - dz(u) = 0, u = 0 at the bottom,
w = 0 at the top, w not given, against u = exp(-(1 + pi^2/4) t) sin(pi z / 2).
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(987, "inconsistent start: kept as given, scheme order against the exact series")
import conatus as cn  # noqa: E402

K = 0.5


def series(x, t):
    n = np.arange(2, 20000, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-K * n ** 2 * np.pi ** 2 * t)
            * np.sin(n * np.pi * x[None, :])).sum(0)


def heat(scheme, dt):
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=K)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    s = m.simulate(N=32, scheme=scheme, dt=dt)
    s.initial(T=lambda x: np.cos(np.pi * x))
    s.run(steps=int(round(0.1 / dt)))
    return float(np.abs(np.asarray(s.grid("T")) - series(np.ravel(s.coordinate("x")), s.t)).max())


def dae(scheme, dt):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="dae")
    m.scalar("u")
    m.scalar("w")
    m.equations("dt(u) - dz(w) + u = 0", "w - dz(u) = 0")
    m.at("bottom", u=0)
    m.at("top", w=0)
    s = m.simulate(N=24, scheme=scheme, dt=dt)
    s.initial(u=lambda z: np.sin(np.pi * z / 2))
    s.run(steps=int(round(0.5 / dt)))
    z = np.ravel(s.coordinate("z"))
    return float(np.abs(np.asarray(s.grid("u")) - np.exp(-(1 + np.pi ** 2 / 4) * s.t) * np.sin(np.pi * z / 2)).max())


out = []
warnings.simplefilter("ignore")
for scheme, p, dts in (("RK443", 3, (2.5e-3, 1.25e-3)), ("SBDF2", 2, (2.5e-3, 1.25e-3)),
                       ("CNAB2", 2, (2.5e-3, 1.25e-3)), ("RKGFY", 2, (2.5e-3, 1.25e-3))):
    for name, f in (("heat", heat), ("dae", dae)):
        e = [f(scheme, dt) for dt in dts]
        o = float(np.log2(e[0] / e[1]))
        out.append(f"{name} {scheme} {o:.2f}")
        check(o > p - 0.3, f"{name} {scheme}: errors {e}, order {o:.2f}, expected {p}")
        check(e[1] < 1e-3, f"{name} {scheme}: error {e[1]:.2e} not small (r051c: order 1; 0.5.0 CNAB2: O(1))")
passed("orders " + ", ".join(out))
