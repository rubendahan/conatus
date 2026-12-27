"""F1340: the boundary condition q = 0 at a wall where div(mu*grad(q)) has mu = 0 gave growing modes between flat walls, a decay
rate 26 to 40 % off in an annulus and a steady answer wrong by 1, without a word.

Oracles: 1 - s for the steady problem with a zero derivative; -j^2/4, j the zeros of J_1, for mu*lap(q).
"""
import warnings

from _acceptance import check, passed, start

start(1340, "a value imposed where the diffusion vanishes")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")


def model(geometry, equation, low, mu):
    m = cn.Model(geometry)
    m.scalar("q")
    m.given(mu=mu)
    m.equations(equation)
    names = ("bottom", "top") if isinstance(geometry, cn.Box) else ("inner", "outer")
    m.at(names[0], low)
    m.at(names[1], "q = 0")
    return m


DIV = "dt(q) - div(mu*grad(q)) = 0"
flat, ring = (cn.Box(z=cn.walls(0, 1)), lambda z: z), (cn.Annulus(1.0, 2.0), lambda phi, r: r - 1 + 0 * phi)
for name, run in (
        ("flat walls", lambda: model(flat[0], DIV, "q = 0", flat[1]).simulate(32, scheme="RK222", dt=1e-3)),
        ("annulus", lambda: model(ring[0], DIV, "q = 0", ring[1]).simulate((8, 24), scheme="RK222", dt=1e-3)),
        ("steady", lambda: model(flat[0], "-div(mu*grad(q)) = 1", "q = 0", flat[1]).solve(32))):
    try:
        run()
    except cn.errors.BoundaryConditionError as e:
        check("cannot be imposed" in str(e), f"{name}: {str(e)[:80]}")
    else:
        check(False, f"{name}: accepted")

try:
    model(flat[0], "dt(q) - mu*lap(q) - 0.5*dz(q) = 0", "q = 0", flat[1]).simulate(32, scheme="RK222", dt=1e-3)
except cn.errors.BoundaryConditionError as e:
    check("cannot be represented here" in str(e), f"solution like the square root of the distance: {str(e)[:80]}")
else:
    check(False, "solution like the square root of the distance: accepted")

s = (1 - np.cos(np.pi * (np.arange(64) + 0.5) / 64)) / 2
q = np.ravel(np.asarray(model(flat[0], "-div(mu*grad(q)) = 1", "dz(q) = 0", flat[1]).solve(64).grid("q")))
e1 = min(np.abs(q - (1 - s)).max(), np.abs(q[::-1] - (1 - s)).max())
check(e1 < 5e-3, f"steady problem with a zero derivative: error {e1:.1e}")
g = model(flat[0], "dt(q) - mu*lap(q) = 0", "q = 0", flat[1]).simulate(32, scheme="RK222", dt=1e-3).plan
g = g.matrices(g.groups[0])
w = np.linalg.eigvals(np.linalg.solve(g.L.toarray(), g.M.toarray()))
rate = 1 / np.abs(w).max()
e2 = abs(rate / (3.8317059702075125 ** 2 / 4) - 1)
check(e2 < 1e-8, f"mu*lap(q): rate {rate:.8f}, relative error {e2:.1e}")
passed(f"four refusals; zero derivative right to {e1:.1e}; mu*lap(q) accepted and right to {e2:.1e}")
