"""F1090 (hunt 9A R1), silent wrong result: m.linearize(about=U).optimal_gain about a steady base
time-stepped the propagator with dt = T/steps and returned G with no accuracy check. A Galilean frame offset c
(walls and base moved by c, G exactly invariant) put i k c dt on the imaginary axis of the implicit stages:
plane Couette Re = 1000, (kx, kz) = (0.035, 1.6), N = 48, T = 117, 1170 steps of RK443 gave G = 579.05 at
c = 100 (51 % low), plane Poiseuille Re = 3000, kx = 1, T = 15 gave 1.1e-175 for 20.36, no warning.

Oracles: an independent Orr-Sommerfeld-Squire discretisation with the matrix exponential (NumPy/SciPy, hunt 9A,
reproduces the Butler and Farrell 1992 optimum G = 1185 at T = 117): G(117) = 1184.563339 (Couette),
G(15) = 20.36251771 (Poiseuille); a frame change leaves G unchanged. Pass: every offset 0 to 1e6 gives the oracle
to 1e-6, or a ResolutionWarning says the value is not resolved."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1090, "optimal gain about a steady base under a frame offset: exact or warned")
import conatus as cn  # noqa: E402


def gain(lin, k, T, steps):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = lin.optimal_gain(48, k=k, t0=0.0, T=T, steps=steps, scheme="RK443")
    return g.G, any(issubclass(x.category, cn.errors.ResolutionWarning) for x in w)


def profile(c, three):
    """U = base + c, as a function of y only (its argument names are coordinates)."""
    if three:
        return lambda y: (y + c, 0 * y, 0 * y)
    return lambda y: (1 - y * y + c, 0 * y)


n = 0
for c in (0.0, 10.0, 100.0, 1e6):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 0.035, complex=True), y=cn.walls(-1, 1),
                        z=cn.periodic(2 * np.pi / 1.6, complex=True)), name="Couette", Re=1000.0)
    u = m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - lap(u)/Re + grad(p) = -u@grad(u)", "div(u) = 0")
    m.at("bottom", u=(c - 1, 0, 0))
    m.at("top", u=(c + 1, 0, 0))
    lin = m.linearize(about={u: profile(c, True)})
    G, warned = gain(lin, (0.035, 1.6), 117.0, 1170)
    err = abs(G - 1184.563339) / 1184.563339
    print(f"  Couette c = {c:g}: G = {G:.10g}, relative error {err:.1e}, warned {warned}")
    check(err < 1e-6 or warned, f"Couette c = {c:g}: G = {G:.6g} for 1184.563339, no warning")
    n += 1
for c in (0.0, 100.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), name="Poiseuille",
                 Re=3000.0, G=2 / 3000.0)
    u = m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - lap(u)/Re + grad(p) = -u@grad(u) + G*ex", "div(u) = 0")
    m.at("walls", u=(c, 0))
    lin = m.linearize(about={u: profile(c, False)})
    G, warned = gain(lin, 1.0, 15.0, 150)
    err = abs(G - 20.36251771) / 20.36251771
    print(f"  Poiseuille c = {c:g}: G = {G:.10g}, relative error {err:.1e}, warned {warned}")
    check(err < 1e-6 or warned, f"Poiseuille c = {c:g}: G = {G:.6g} for 20.36251771, no warning")
    n += 1
passed(f"{n} steady gains under frame offsets 0 to 1e6: equal to the oracle or warned")
