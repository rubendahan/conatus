"""F1084: known data inside a boundary-condition text was refused.

lap(u) = f on [0.5, 2], u = sin z + z^2, g given = u: the conditions "u - g = 0", "dz(u - g) = 0",
"2*(u - g) = 0", "(u - g)/3 = 0", "dz(u - g) - (u - g) = 0" raised NonlinearLHSError ("LHS term
'(-g + u)(z=0.5)' is not linear in the variables (degrees [0, 1])"; 0.5.0, 0.5.1): the
distribution of 0.5.2 covered equations, not condition texts. Fix: a condition's left side is
distributed and its data moved to the right. Oracle: the closed form.
"""
import re

from _acceptance import check, passed, start

start(1084, "boundary-condition texts with known data on the left are solved")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

ue = lambda z: np.sin(z) + z ** 2                                       # noqa: E731
DATA = dict(g=ue, f=lambda z: 2 - np.sin(z), dg=lambda z: np.cos(z) + 2 * z)


def solve(bot, top):
    m = cn.Model(cn.Box(z=cn.walls(0.5, 2.0)))
    m.scalar("u")
    toks = set(re.findall(r"[A-Za-z_]\w*", bot + " " + top)) | {"f"}
    m.given(**{k: v for k, v in DATA.items() if k in toks})
    m.equations("lap(u) = f")
    m.at("bottom", bot)
    m.at("top", top)
    s = m.solve(N=32)
    z = np.ravel(s.coordinate("z"))
    return float(np.abs(np.ravel(s.grid("u")) - ue(z)).max())


out = []
for bot, top in [("u - g = 0", "u - g = 0"), ("u - g = 0", "dz(u - g) = 0"),
                 ("2*(u - g) = 0", "(u - g)/3 = 0"), ("dz(u - g) - (u - g) = 0", "u = g"),
                 ("u = g", "u = g")]:
    e = solve(bot, top)
    check(e < 1e-12, f"{bot!r} / {top!r}: error {e:.1e}")
    out.append(f"{e:.0e}")
passed("errors " + " ".join(out))
