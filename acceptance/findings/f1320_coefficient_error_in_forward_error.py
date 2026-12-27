"""F1320: a nearly singular solve accepted with a stated error that left out its coefficients.

lap(u) - dz(rho)/rho u = f, rho = exp(-D z): the coefficient is -D. The rounding of dz(rho), that of the
largest rho, is multiplied by 1/rho: at D = 34, N = 96 the answer was 1.3e-2 off while explain() stated
4.6e-7. Never in a release. Oracle: u = sin(3 z). Control: D = 20 solved.
Code: conatus/discretize/conditioning.py.
"""
from _acceptance import check, passed, start

start(1320, "coefficient error in the stated accuracy")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

LIMIT = 1e-7


def run(D, N):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(rho=lambda z: np.exp(-D * z), f=lambda z: (D - 9) * np.sin(3 * z))
    m.equations("lap(u) - dz(rho)/rho*u = f")
    m.at("z=0", u=0)
    m.at("z=1", u=float(np.sin(3.0)))
    sol = m.solve(N)
    return float(np.max(np.abs(np.ravel(sol.grid("u")) - np.sin(3 * np.ravel(sol.coordinate("z"))))))


refused = 0
for N in (40, 48, 64, 96, 128):
    e = run(20, N)
    check(e < LIMIT, f"D = 20, N = {N}: solved, error {e:.1e}")
    for D in (30, 32, 34):
        try:
            e = run(D, N)
        except cn.errors.RankError:
            refused += 1
            continue
        check(e < LIMIT, f"D = {D}, N = {N}: solved, error {e:.1e}")
passed(f"D = 20 solved within {LIMIT:g}; {refused} of 15 at D = 30 to 34 refused as nearly singular")
