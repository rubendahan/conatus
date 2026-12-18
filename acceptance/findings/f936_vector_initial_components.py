"""F936 (vector initial data): initial data of a vector unknown of a cn.Model must give its components.

Before 0.5.1 ``initial(u=lambda x, y: sin(x)*cos(y))`` copied the value into both components:
u.x = u.y, and div(u) is not zero. Oracle: NumPy on the grid. The scalar callable is refused with
a typed error; the Taylor-Green tuple gives exactly sin(x)cos(y), -cos(x)sin(y), whose divergence
is zero by construction; a uniform tuple (1, -0.5) fills each component.
"""
import numpy as np
from _acceptance import check, is_refusal, passed, start

start(936, "a vector unknown's initial data must give its components")
import conatus as cn  # noqa: E402


def tg():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), name="TG", nu=0.1)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
    return m.simulate(N=(16, 16), scheme="RK443", dt=1e-2)


try:
    tg().initial(u=lambda x, y: np.sin(x) * np.cos(y))
    check(False, "a scalar callable for a vector unknown was accepted")
except Exception as err:  # noqa: BLE001
    check(is_refusal(err), f"not a typed refusal: {type(err).__name__}: {err}")
sim = tg().initial(u=lambda x, y: (np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y)))
x, y = np.meshgrid(sim.coordinate("x"), sim.coordinate("y"), indexing="ij")
g = np.asarray(sim.grid("u"))
check(np.allclose(g[0], np.sin(x) * np.cos(y), atol=1e-13) and np.allclose(g[1], -np.cos(x) * np.sin(y), atol=1e-13),
      "tuple callable: components differ from NumPy")
g = np.asarray(tg().initial(u=(1.0, -0.5)).grid("u"))
check(np.all(g[0] == 1.0) and np.all(g[1] == -0.5), "uniform tuple not set component by component")
passed("scalar callable refused; tuple callable and uniform tuple exact")
