"""F1083: the Start line named no unknown.

Two decoupled heat equations dt(u) = lap(u), dt(w) = lap(w), zero walls; one of them starts at
1e-12 (1 + z), off its walls. InitialDataWarning "Start: the initial state violates the algebraic
rows ... by 2.2e-28 (relative 2.2e-10)" did not say whose rows (0.5.0, 0.5.1), so a user could not
tell it concerned a tiny spectator. Fix: the line names the unknowns of the most violated row.
"""
import warnings

from _acceptance import check, passed, start

start(1083, "the Start line names the unknown whose rows the initial state violates")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import InitialDataWarning  # noqa: E402

out = []
for bad, good in (("u", "w"), ("w", "u")):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.scalar("w")
    m.equations("dt(u) - lap(u) = 0", "dt(w) - lap(w) = 0")
    m.at("walls", u=0)
    m.at("walls", w=0)
    s = m.simulate(N=16, scheme="SBDF2", dt=1e-3)
    s.initial(**{bad: lambda z: 1e-12 * (1 + z), good: lambda z: np.sin(np.pi * z)})
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        s.run(steps=1)
    lines = [str(x.message) for x in W if issubclass(x.category, InitialDataWarning)
             and "violates the algebraic rows" in str(x.message)]
    check(len(lines) == 1, f"{bad} off its walls: {len(lines)} Start warning(s)")
    check(f"in a row of {bad})" in lines[0], f"{bad} off its walls: {lines[0][:160]}")
    out.append(f"{bad} named")
passed("; ".join(out))
