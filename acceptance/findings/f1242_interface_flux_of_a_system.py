"""F1242: compound interval, a system where the derivative of one unknown jumps in the equation of
another.

dx(k dx(u)) = 0 with k = 0.1 | 1 and dx(dx(v)) + dx(dx(u)) = 0, u(-1) = v(-1) = v(1) = 0, u(1) = 1.
k u' is continuous, so u' jumps; the second equation says that v' + u' is continuous, so v + u is
linear: v = (x + 1)/2 - u. dx(v) was made continuous: v = 0 at all points, residual at rounding.
"""
import warnings

from _acceptance import check, passed, start

start(1242, "compound interval: interface conditions of a coupled system")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="system")
m.scalar("u")
m.scalar("v")
m.given(k=lambda x: np.where(x < 0, 0.1, 1.0))
m.equations("dx(k*dx(u)) = 0", "dx(dx(v)) + dx(dx(u)) = 0")
m.at("x=-1", u=0, into=0)
m.at("x=1", u=1, into=0)
m.at("walls", v=0)
sol = m.solve((24, 24))
x = sol.coordinate("x")
u = np.where(x < 0, 10 / 11 * (x + 1), 10 / 11 + x / 11)
eu = float(np.max(np.abs(sol.grid("u") - u)))
ev = float(np.max(np.abs(sol.grid("v") - ((x + 1) / 2 - u))))
check(eu < 1e-12, f"control: error of u {eu:.2e}")
check(ev < 1e-12, f"error of v {ev:.3f}: dx(v) is continuous instead of dx(v) + dx(u)")
passed(f"errors {eu:.1e} (u), {ev:.1e} (v)")
