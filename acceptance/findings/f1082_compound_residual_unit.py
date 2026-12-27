"""F1082: explain() residual of a compound LBVP read the unit.

lap(u) - u = f on z in [0, 0.5] + [0.5, 1] (compound Chebyshev), u = sin 3z + z. With u in unit
1e12 the answer was unchanged but explain() said "max relative residual 6.19e-05" (1.4e-16 in unit
1): the residual was measured against the whole right-hand side, and the interface rows (terms of
size 1e12, right-hand side 0) carry a rounding of eps 1e12 (0.5.0, 0.5.1). Fix: the residual is
taken per equation, against the size of that equation's own terms. Oracle: the closed form and the
unit-1 residual.
"""
import re

from _acceptance import check, passed, start

start(1082, "compound LBVP: the residual does not depend on the unit of the unknown")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def solve(a):
    s = "u" if a == 1 else f"(u/{a!r})"
    m = cn.Model(cn.Box(z=cn.walls(0, 0.5, 1)))
    m.scalar("u")
    m.given(f=lambda z: -10 * np.sin(3 * z) - z)
    m.equations(f"lap({s}) - {s} = f")
    m.at("bottom", f"{s} = 0")
    m.at("top", f"{s} = {float(np.sin(3.0)) + 1!r}")
    sol = m.solve({"z": (16, 16)})
    z = np.ravel(sol.coordinate("z"))
    err = float(np.abs(np.ravel(sol.grid("u")) / a - (np.sin(3 * z) + z)).max())
    res = float(re.search(r"max relative residual ([0-9.eE+-]+)", sol.explain()).group(1))
    return err, res


out = []
for a in (1, 1e12, 1e-12):
    err, res = solve(a)
    check(err < 1e-12, f"unit {a:g}: error {err:.1e}")
    check(res < 1e-13, f"unit {a:g}: explain() residual {res:.1e} (0.5.1 in unit 1e12: 6.2e-5)")
    out.append(f"{a:g}: err {err:.0e} res {res:.0e}")
passed("; ".join(out))
