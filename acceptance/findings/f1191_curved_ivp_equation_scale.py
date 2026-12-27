"""F1191 (7B-7): a curved time stepper refused an equation written times 1e6 or more.

c (dt(u) - lap(u)) = 0 on a disk, an annulus, a ball and a shell: "the IVP system a M + b L is
numerically singular", because the condition estimate was read on the matrix as written. Oracle: the
same run with c = 1, to 1e-12.
"""
from _acceptance import check, passed, start

start(1191, "curved time stepping with an equation times a constant")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

GEO = {"disk": (lambda: cn.Disk(1.0), "wall", lambda phi, r: (1 - r * r) * (1 + 0.2 * r * np.cos(phi)), (16, 16)),
       "annulus": (lambda: cn.Annulus(1.0, 2.0), "walls", lambda phi, r: (r - 1) * (2 - r), (16, 16)),
       "ball": (lambda: cn.Ball(1.0), "wall", lambda phi, theta, r: 1 - r * r, (8, 4, 12)),
       "shell": (lambda: cn.Shell(1.0, 2.0), "walls", lambda phi, theta, r: (r - 1) * (2 - r), (8, 4, 12))}


def run(name, c):
    geo, wall, u0, N = GEO[name]
    m = cn.Model(geo())
    m.scalar("u")
    m.equations(f"{c!r}*(dt(u) - lap(u)) = 0")
    m.at(wall, u=0)
    sim = m.simulate(N, scheme="SBDF2", dt=1e-3)
    sim.initial(u=u0)
    sim.run(steps=20)
    return np.array(sim.grid("u"))


for name in GEO:
    ref = run(name, 1.0)
    for c in (1e-12, 1e6, 1e8, 1e12):
        try:
            e = float(np.max(np.abs(run(name, c) - ref)) / np.max(np.abs(ref)))
        except Exception as err:  # noqa: BLE001 -- the refusal is the finding
            check(False, f"{name}, c = {c:g}: {type(err).__name__}")
        check(e < 1e-12, f"{name}, c = {c:g}: {e:.1e} from c = 1")
passed("four geometries, c = 1e-12 to 1e12")
