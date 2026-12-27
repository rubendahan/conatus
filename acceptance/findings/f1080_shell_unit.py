"""F1080: a shell LBVP with its unknown in another unit was refused.

lap(u) - u = f on the shell 1 < r < 2, dr(u) = 2 inside, dr(u) + u = 8 outside, exact u = r^2
(f = 6 - r^2). Written with U = 1e12 u (lap(U/1e12) - U/1e12 = f) or U = 1e-12 u, the shell
recipe looked for the literal node lap(U) and refused ("has no lap(u) term to write in first-order
form"; 0.5.0, 0.5.1). Fix: a numeric factor of an unknown is taken out of every linear operator
before the compiler's structural rules. Oracle: the closed form, in every unit.
"""
from _acceptance import check, passed, start

start(1080, "shell LBVP with the unknown in another unit is solved")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def solve(a):
    s = "u" if a == 1 else f"(u/{a!r})"
    m = cn.Model(cn.Shell(1.0, 2.0))
    m.scalar("u")
    m.given(f=lambda phi, theta, r: 6 - r ** 2 + 0 * phi * theta)
    m.equations(f"lap({s}) - {s} = f")
    m.at("inner", f"dr({s}) = 2")
    m.at("outer", f"dr({s}) + {s} = 8")
    sol = m.solve((8, 8, 16))
    r = np.asarray(sol.coordinate("r")).ravel()
    return float(np.abs(np.asarray(sol.grid("u")) / a - (r ** 2)[None, None, :]).max() / 4)


out = []
for a in (1, 1e12, 1e-12):
    e = solve(a)
    check(e < 1e-12, f"unit {a:g}: error {e:.1e} against u = r^2")
    out.append(f"{a:g}: {e:.0e}")
passed("; ".join(out))
