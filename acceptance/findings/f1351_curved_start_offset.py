"""F1351: on a curved geometry a large constant hid a violated wall condition at the start.

T_t = lap(T) / 2 with T = T0 at the walls and data T0 + g, g of order one at the wall: the start rule
judged the wall residual against the wall value on the disk, annulus, pipe, ball and shell; the
constant part was removed in boxes only. From T0 = 1e10 the data passed as consistent: no
InitialDataWarning, no damped first steps for CNAB2. Oracle: the equations are linear and T0 solves
them, so the run is T0 plus the run around 0. Control: data that meet the condition are silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1351, "start rule on curved geometries: an offset is not the scale of a wall violation")
import conatus as cn  # noqa: E402
from conatus.errors import InitialDataWarning  # noqa: E402

BOUND = 1e4 * np.finfo(float).eps * 1e10


def ring(r):
    return np.cos(np.pi * (r - 0.5))


def ring0(r):
    return np.sin(np.pi * (r - 0.5))


def centre(r):
    return r ** 2


def centre0(r):
    return 1 - r ** 2


CASES = {"disk": (cn.Disk(1.0), (8, 24), "wall", centre, centre0),
         "annulus": (cn.Annulus(0.5, 1.5), (8, 24), "walls", ring, ring0),
         "pipe": (cn.Pipe(1.0, 2.0), (8, 16, 4), "wall", centre, centre0),
         "ball": (cn.Ball(1.0), (8, 6, 16), "wall", centre, centre0),
         "shell": (cn.Shell(0.5, 1.5), (8, 6, 24), "walls", ring, ring0)}


def data(name, T0, f):
    if name == "pipe":
        return lambda phi, r, z: T0 + f(r) + 0 * phi + 0 * z
    if name in ("ball", "shell"):
        return lambda phi, theta, r: T0 + f(r) + 0 * phi + 0 * theta
    return lambda phi, r: T0 + f(r) + 0 * phi


def run(name, T0, good, steps):
    domain, N, at, bad, meets = CASES[name]
    m = cn.Model(domain, name="heat", kappa=0.5)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at(at, T=T0)
    s = m.simulate(N=N, scheme="CNAB2", dt=2e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(T=data(name, T0, meets if good else bad))
        s.run(steps=steps)
    return sum(issubclass(x.category, InitialDataWarning) for x in w), np.asarray(s.grid("T")) - T0


out = []
for name in CASES:
    n0, v0 = run(name, 0.0, False, 40)
    n, v = run(name, 1e10, False, 40)
    e = float(np.abs(v - v0).max())
    k = run(name, 1e10, True, 2)[0]
    out.append((name, n0, n, k, e))
line = "; ".join(f"{a} {n0}/{n} {e:.0e}" for a, n0, n, _, e in out)
for name, n0, n, k, e in out:
    check(n0 == 1 and n == 1, f"{name}: InitialDataWarning {n0} at T0 = 0, {n} at T0 = 1e10 (all, with the distance to the run around 0: {line})")
    check(e < BOUND, f"{name}: {e:.1e} off the run around 0")
    check(k == 0, f"{name}: consistent data warned")
passed(line)
