"""F1280: compound interval: interface conditions for a parameter value given after compilation.

dx(K(s - p)*dx(u)) = 0 on [-1, 0, 1], K = 0.1 | 1 with its jump at zero, compiled at p = 0.1 and
solved at p = 0: the jump is then at the interface, where the compiled problem has dx(u) continuous.
The solution was wrong by 0.41 with a residual at rounding. It must be refused, naming p, and the
same model solved at p = 0 must give u(0) = 10/11.
"""
import warnings

from _acceptance import check, passed, start

start(1280, "compound interval: interface conditions of a parameter value given later")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import BoundaryConditionError  # noqa: E402

warnings.simplefilter("ignore")


def error(sol):
    x = sol.coordinate("x")
    exact = np.where(x < 0, 10 / 11 * (x + 1), 1 - (1 - x) / 11)
    return float(np.max(np.abs(sol.grid("u") - exact)))


m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="layers", p=0.1)
m.scalar("u")
m.given(s=lambda x: x)
m.function("K", lambda x: np.where(x < 0, 0.1, 1.0))
m.equations("dx(K(s - p)*dx(u)) = 0")
m.at("x=-1", u=0)
m.at("x=1", u=1)
try:
    err = error(m.compile((24, 24)).discretize(params={"p": 0.0}).solve())
    check(err < 1e-12, f"compiled at p = 0.1, solved at p = 0: error {err:.3g}, no message")
except BoundaryConditionError as e:
    check("p = 0" in str(e), f"the refusal does not name the value: {e}")
err = error(m.solve((24, 24), p=0.0))
check(err < 1e-12, f"compiled and solved at p = 0: error {err:.3g}")
passed("stale interface conditions refused; compiled for the value, right")
