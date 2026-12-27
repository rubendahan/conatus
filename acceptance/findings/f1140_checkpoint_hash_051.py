"""F1140: reading the equations in another unit must not change the
checkpoint identity.

An intermediate state of the unit fix took the numbers out of every linear operator in the compiled
equations; the equations hash a checkpoint stores changed, so a 0.5.1 or 0.5.2 checkpoint of
dt(u) - div(0.01*grad(u)) = 0 or dt(u) - 0.01*lap(u) = -dx(0.5*u*u) was refused on restart
("equations: hash ... in the checkpoint, ... now") unless allow=("equations",). Fix: the compiler
rules read a view with the numbers out; the equations are not rewritten. Oracle: the hashes 0.5.1
(47bbd274) writes for the same models at (8, 8) (a restart compares exactly these), then a save and
restart of the two forms on this tree.
"""
import os
import tempfile
import warnings

from _acceptance import check, passed, start

start(1140, "the checkpoint identity of equations with numbers inside operators is that of 0.5.1")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.io._identity import equations_hash  # noqa: E402

warnings.simplefilter("ignore")
H051 = {"dt(u) - lap(u) = 0": "a81c3d946f1d19a0",
        "dt(u) - div(0.01*grad(u)) = 0": "6b4e9a84dc7ece98",
        "dt(u) - lap(u/2) = 0": "487e874533402cf6",
        "dt(u) - 0.01*lap(u) = -dx(0.5*u*u)": "1291ddddc421f6e2",
        "dt(u) - lap(u) + integ(2*u) = 0": "fa1c847f7aa23c2b"}


def model(eq):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.scalar("u")
    m.equations(eq)
    m.at("bottom", "u = 0")
    m.at("top", "u = 0")
    return m


for eq, h in H051.items():
    now = equations_hash(model(eq).compile((8, 8)).problem)
    check(now == h, f"'{eq}': equations hash {now}, 0.5.1 wrote {h}")
with tempfile.TemporaryDirectory() as d:
    for eq in ("dt(u) - div(0.01*grad(u)) = 0", "dt(u) - 0.01*lap(u) = -dx(0.5*u*u)"):
        s = model(eq).simulate((16, 16), scheme="SBDF2", dt=1e-3)
        s.initial(u=lambda x, z: np.sin(x) * np.sin(np.pi * z))
        s.run(steps=3)
        path = os.path.join(d, "c.h5")
        s.save(path)
        r = model(eq).simulate((16, 16), scheme="SBDF2", dt=1e-3)
        r.restart(path)
        r.run(steps=2)
        check(abs(r.solver.t - 5e-3) < 1e-12, f"'{eq}': restart reached t={r.solver.t:g}")
passed(f"{len(H051)} hashes equal to 0.5.1's; two restarts")
