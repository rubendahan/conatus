"""F1011 (r051s, hunt 6F F4): critical() when the unstable side is below the neutral value.

Oracle: s u = nu u'' + (q - nu q^2) u on (0, pi), u = 0 at the walls. Top growth (sin x):
q - nu (1 + q^2), so the neutral viscosity is nu(q) = q / (1 + q^2), unstable below it. The
critical viscosity is the maximum over q: nu_c = 1/2 at q = 1 (closed form). A minimum over q
returned the end of the declared interval.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1011, "critical() maximises the neutral value when the unstable side is below it")
import conatus as cn  # noqa: E402
import conatus.expert as X  # noqa: E402

m = cn.Model(cn.Box(x=cn.walls(0, np.pi)), nu=1.0, q=1.0)
m.scalar("u")
m.eigenvalue("s", growth="real")
m.equations("s*u - nu*dx(dx(u)) - (q - nu*q**2)*u = 0")
m.at("walls", "u=0")
P = m.parametric(16, over=("nu", "q"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    c = X.critical(P, "nu", bracket=(0.05, 2.0), over={"q": (0.2, 3.0)}, xtol=1e-9)
check(abs(c.value - 0.5) < 1e-7, f"nu_c = {c.value:.10g}, oracle 0.5")
check(abs(c.over["q"] - 1.0) < 1e-3, f"q_c = {c.over['q']:.6g}, oracle 1")
# control: at fixed q the single crossing is q / (1 + q^2)
for q in (0.5, 2.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = X.critical(P, "nu", bracket=(0.05, 2.0), values={"q": q}, xtol=1e-9)
    check(abs(c.value - q / (1 + q * q)) < 1e-7, f"q = {q}: nu = {c.value:.10g}, oracle {q / (1 + q * q)}")
passed("nu_c = 1/2 at q = 1, and q/(1+q^2) at fixed q")
