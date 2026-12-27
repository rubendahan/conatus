"""F1192 (7B-8, U53RR-N6): the check that data lie in a symmetry subspace depended on the
scale of the equation.

c (u'' - u) = c F on a sine axis: from c = 1e6 the rounding of the transform was refused as
"components outside the symmetry subspace"; data of size 1e-13 with an even part of 10 % were accepted
and the even part dropped without a word. Oracle: the closed form.
Code: conatus/discretize/plan.py, conatus/model/sincos.py.
"""
from _acceptance import check, passed, start

start(1192, "data of a symmetry subspace judged against their own equation")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def run(c, a, bad):
    m = cn.Model(cn.Box(z=cn.walls(0, 1, basis="sincos")))
    m.scalar("u")
    m.given(F=lambda z: a * (np.sin(np.pi * z) + 0.3 * np.sin(5 * np.pi * z) + bad * np.cos(2 * np.pi * z)))
    try:
        m.equations(f"{c!r}*(dz(dz(u)) - u) = {c!r}*F")
        m.at("walls", u=0)
        sol = m.solve(32)
    except Exception as err:  # noqa: BLE001 -- a refusal is a result here
        return type(err).__name__
    z = np.ravel(sol.coordinate("z"))
    ue = -np.sin(np.pi * z) / (np.pi**2 + 1) - 0.3 * np.sin(5 * np.pi * z) / (25 * np.pi**2 + 1)
    return float(np.max(np.abs(np.ravel(sol.grid("u")) / a - ue)) / np.max(np.abs(ue)))


for c in (1e-12, 1.0, 1e6, 1e8, 1e12):
    e = run(c, 1.0, 0.0)
    check(not isinstance(e, str) and e < 1e-13, f"c = {c:g}: {e}")
for c, a in ((1.0, 1.0), (1e12, 1.0), (1e-12, 1.0), (1.0, 1e-13)):
    e = run(c, a, 0.1)
    check(e in ("SymmetryError", "InputTypeError"), f"asymmetric data, c = {c:g}, size {a:g}: {e}")
passed("accepted and refused alike at every scale")
