"""F1174: the check of random initial data changed the start of an IVP.

sim.initial(u=lambda z: 1e-3*rng.standard_normal(z.shape)), rng = default_rng(0), on a box: the check
of callable data called the function twice before the run did, so the run started from the third
draw, not from the first, and initial(..., check=False) gave another trajectory. The generators
the callable holds are now put back after the check.

Oracle: the first draw of the same generator (NumPy), and the run with check=False. The same with the
global NumPy generator, on a box, a disk and a shell, with the draw that follows the check: here and
not in the test suite, whose tests share that generator.
"""
import numpy as np
from _acceptance import check, passed, start

start(1174, "a seeded random start does not depend on the check")
import conatus as cn  # noqa: E402


def begin(on):
    rng = np.random.default_rng(0)
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="seeded", k=0.1)
    m.scalar("u")
    m.equations("dt(u) = k*lap(u)")
    m.at("walls", u=0)
    s = m.simulate(N=16, scheme="SBDF1", dt=1e-6)
    s.initial(u=lambda z: rng.standard_normal(np.shape(z)), check=on)
    return s.grid("u").ravel()


first = np.random.default_rng(0).standard_normal(16)
a, b = begin(True), begin(False)
check(np.abs(b - first).max() < 1e-12, "check=False does not start from the first draw")
check(np.array_equal(a, b), f"the check changed the start by {np.abs(a - b).max():.1e}")


def begin_global(geo, N, wall, on):
    np.random.seed(0)  # noqa: NPY002
    m = cn.Model(geo, name="seeded", k=0.1)
    m.scalar("u")
    m.equations("dt(u) = k*lap(u)")
    m.at(wall, u=0)
    s = m.simulate(N=N, scheme="SBDF1", dt=1e-6)
    draw = {1: lambda z: np.random.standard_normal(np.shape(z)),  # noqa: NPY002
            2: lambda phi, r: np.random.standard_normal(np.broadcast(phi, r).shape),  # noqa: NPY002
            3: lambda phi, theta, r: np.random.standard_normal(  # noqa: NPY002
                np.broadcast(phi, theta, r).shape)}[np.size(N)]
    s.initial(u=draw, check=on)
    return s.grid("u").copy(), np.random.standard_normal(3)  # noqa: NPY002


for geo, N, wall in ((cn.Box(z=cn.walls(-1, 1)), 16, "walls"), (cn.Disk(1.0), (16, 8), "wall"),
                     (cn.Shell(0.5, 1.0), (8, 6, 12), "walls")):
    (a, after_a), (b, after_b) = (begin_global(geo, N, wall, on) for on in (True, False))
    check(np.abs(b).max() > 0 and np.array_equal(a, b), f"global generator, N = {N}: the check changed the start")
    check(np.array_equal(after_a, after_b), f"global generator, N = {N}: the check moved the next draw")
passed("the run starts from the first draw, with and without the check")
