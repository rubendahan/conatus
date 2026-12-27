"""F1240: the interface condition of a compound interval follows from the values of the coefficient.

dx(K dx(u)) = 0 on cn.walls(-1, 0, 1), K = 0.1 | 1, u(-1) = 0, u(1) = 1. Oracle: the flux K u' is
continuous, u is piecewise linear with u(0) = 10/11. With the jump written as a user function of a
continuous field s = x, as dx(u)/K(s) or as 11 + 9*sign(s), dx(u) was made continuous instead:
error 0.409, residual at rounding, no warning. Also the decay rate of the rod K = 1 | 4,
s^2 with cos s = -2/3.
"""
import warnings

from _acceptance import check, passed, start

start(1240, "compound interval: the flux condition whatever the spelling of the coefficient")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")


def step(a, b):
    return lambda x: np.where(x < 0, a, b)


def solve(eq, fn=None, **given):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="layers")
    m.scalar("u")
    m.given(**given)
    if fn is not None:
        m.function("K", fn)
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    sol = m.solve((24, 24))
    x = sol.coordinate("x")
    exact = np.where(x < 0, 10 / 11 * (x + 1), 10 / 11 + x / 11)
    return float(np.max(np.abs(sol.grid("u") - exact))), m


err, _ = solve("dx(k*dx(u)) = 0", k=step(0.1, 1.0))
check(err < 1e-12, f"control, jump given as a field: error {err:.2e}")
bad = []
for eq, fn in (("dx(K(s)*dx(u)) = 0", step(0.1, 1.0)), ("dx(dx(u)/K(s)) = 0", step(10.0, 1.0)),
               ("dx((11 + 9*sign(s))*dx(u)) = 0", None),
               ("dx(abs(9 + 11*sign(s))*dx(u)) = 0", None)):
    err, m = solve(eq, fn, s=lambda x: x)
    if not err < 1e-12:
        bad.append(f"{eq}: error {err:.3f}")
    elif "flux" not in m.explain(N=(24, 24)):
        bad.append(f"{eq}: explain() does not state the flux condition")

m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="rod")
m.scalar("u")
m.eigenvalue("s", growth="real")
m.given(z=lambda x: x)
m.function("K", step(1.0, 4.0))
m.equations("s*u - dx(K(z)*dx(u)) = 0")
m.at("x=-1", u=0)
m.at("x=1", u=0)
rate = float(np.max(np.real(m.eigenvalues(N=(32, 32)).values)))
if not abs(rate / -np.arccos(-2 / 3) ** 2 - 1) < 1e-10:
    bad.append(f"rod: decay rate {rate:.6f} instead of {-np.arccos(-2 / 3) ** 2:.6f}")
check(not bad, "; ".join(bad))
passed("flux condition for a user function, a quotient, sign and abs; rate of the rod")
