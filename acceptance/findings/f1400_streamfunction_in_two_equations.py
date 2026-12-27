"""F1400, silent wrong result then overflow: the clamped streamfunction equation written in two or three
equations, dt(lap(q)) - g = 0 with g - lap(lap(q)) = 0. The fourth-order term is then in an equation without a time
derivative; its taus went into the last Chebyshev modes and gave two growing modes (rate 4e6 at N = 48).

Oracle: the closed-form slowest mode, cos(p z)/cos p - cosh(k z)/cosh k with p tan p = -k tanh k, rate -(k^2 + p^2).
Pass: after 2000 steps the field is that mode times exp(rate t), to 1e-4, with RK222, SBDF2 and CNAB2."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.optimize import brentq

start(1400, "clamped streamfunction written in two or three equations: the slowest mode decays at its rate")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
DT, STEPS = 1e-5, 2000
p = brentq(lambda p: p * np.sin(p) + np.tanh(1.0) * np.cos(p), np.pi / 2, np.pi, xtol=1e-14)
RATE = -(1 + p * p)


def mode(x, z):
    return np.cos(x) * (np.cos(p * z) / np.cos(p) - np.cosh(z) / np.cosh(1.0))


def lap_mode(x, z):
    return RATE * np.cos(x) * np.cos(p * z) / np.cos(p)


worst = {}
for name, eqs in {"two": ("dt(lap(q)) - g = 0", "g - lap(lap(q)) = 0"),
                  "three": ("dt(w) - g = 0", "w - lap(q) = 0", "g - lap(lap(q)) = 0")}.items():
    for scheme in ("RK222", "SBDF2", "CNAB2"):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)))
        for u in ("q", "g", "w")[:len(eqs)]:
            m.scalar(u)
        m.equations(*eqs)
        m.at("walls", "q = 0", "dz(q) = 0")
        s = m.simulate((8, 48), scheme=scheme, dt=DT)
        s.initial(q=mode, **({"w": lap_mode} if name == "three" else {}), check=False)
        try:
            s.run(steps=STEPS)
        except (FloatingPointError, cn.errors.ConatusError) as e:      # an overflow is the fault itself
            check(False, f"{name} equations, {scheme}: the run stopped ({type(e).__name__})")
        x, z = (np.asarray(s.coordinate(c)).reshape(shape) for c, shape in (("x", (-1, 1)), ("z", (1, -1))))
        exact = mode(x, z) * np.exp(RATE * STEPS * DT)
        worst[name, scheme] = float(np.abs(np.asarray(s.grid("q")) - exact).max() / np.abs(exact).max())
        check(worst[name, scheme] < 1e-4, f"{name} equations, {scheme}: relative error {worst[name, scheme]:.1e}")
passed(f"largest relative error {max(worst.values()):.0e} over {len(worst)} runs")
