"""F1460: a run under-resolved in one unknown was not warned when another unknown, unrelated to it, was 1e12 times larger.

dt(c) = D c'' - w c' on (0, 1), c = 0 and c0 at the ends, w = sin(2 pi z) brings smooth data to a front at z = 1/2 that N = 32 does
not hold. Alone, c is warned; beside dt(T) = T'' with T of 1e12 c0 or more, nothing was said and explain() read "none so far".

Oracle: the run without T, whose equation does not hold it: the same c, so the same warning. Control: with D = 0.1 no run is warned."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1460, "a small unknown beside a large one is judged by the resolution check of a run")
import conatus as cn  # noqa: E402


def warned(c0, big, D):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="small", D=D)
    m.scalar("c")
    m.given(w=lambda z: np.sin(2 * np.pi * z))
    eqs, init = ["dt(c) - D*lap(c) = -explicit(w*dz(c))"], {"c": lambda z: c0 * z}
    if big:
        m.scalar("T")
        eqs.append("dt(T) - lap(T) = 0")
        init["T"] = lambda z: big * (1 + 0.1 * z)
    m.equations(*eqs)
    m.at("bottom", c=0)
    m.at("top", c=c0)
    if big:
        m.at("bottom", T=big)
        m.at("top", T=1.1 * big)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = m.simulate(N=32, scheme="SBDF2", dt=1e-3)
        sim.initial(**init)
        sim.run(steps=600)
    return any("the run is under-resolved" in str(x.message) and "c along z" in str(x.message) for x in w)


for c0, big in ((1.0, 1e12), (1.0, 1e13), (1e-10, 300.0), (1e-8, 1e5)):
    check(warned(c0, 0, 2e-5), f"c0 = {c0:g} alone: no warning")
    check(warned(c0, big, 2e-5), f"c0 = {c0:g} beside {big:g}: no warning")
    check(not warned(c0, big, 0.1), f"c0 = {c0:g} beside {big:g}, resolved: warned")
passed("warned beside 1e12, 1e13, T = 300 (c = 1e-10) and p = 1e5 (c = 1e-8); silent when resolved")
