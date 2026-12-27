"""F1195 (U53RR-N4): a level that only a coefficient of rounding size holds was returned as
an answer.

u'' + 1e-17 u = cos(pi z), u' = 0 on both walls: the exact mean is 0 and max |u| 0.10; the mean
returned was the rounding of f over 1e-17 (about 8), the rank report "full", no warning. Oracle: the
closed form. Controls: e = 1 and e = 1e-4, right and silent; e = 1e-12 with <f> = 1, u = 1e12, right
to 1e-8 and silent. Code: conatus/discretize/conditioning.py.
"""
import warnings

from _acceptance import check, passed, start

start(1195, "near-singular Neumann problem: accuracy stated")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def run(e, mean):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(f=lambda z: np.cos(np.pi * z) + mean)
    m.equations(f"dz(dz(u)) + {e!r}*u = f")
    m.at("walls", "dz(u) = 0")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(64)
    z = np.ravel(sol.coordinate("z"))
    ue = np.cos(np.pi * z) / (e - np.pi**2) + mean / e
    err = float(np.max(np.abs(np.ravel(sol.grid("u")) - ue)) / np.max(np.abs(ue)))
    return err, any("singular" in str(x.message) for x in w)


err, said = run(1e-17, 0.0)
check(said, f"e = 1e-17: relative error {err:.1e}, warned: {said}")
for e, mean in ((1.0, 0.0), (1e-4, 0.0), (1e-12, 1.0)):
    c, s = run(e, mean)
    check(c < 1e-8 and not s, f"e = {e:g}, mean {mean:g}: error {c:.1e}, warned: {s}")
passed(f"e = 1e-17 (error {err:.0e}) warned, three right answers silent")
