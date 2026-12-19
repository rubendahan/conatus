"""F1036: an offset wall value hid an O(1) wall violation at the start.

T_t = T_xx / 2 on (0, 1), T = T0 at the walls, T(0) = T0 + cos(pi x): the start rule judged the
wall residual (1) against the wall value T0 with a relative 1e-10, so from T0 = 1e10 the data
passed as consistent: no InitialDataWarning, no damped first steps, CNAB2 and RKGFY error 3e-3
against 4.5e-5 at T0 = 0 (0.5.1; 0.5.0 has no start rule and is O(1) wrong for the CN family at
every T0, hunt SG1). Fix: rows and corrections judged with each unknown's constant removed,
floored at the rounding of the offset. Oracle: the exact sine series of T - T0. Control:
consistent data T0 + sin(pi x) beside an unknown of unit 1e-12: no warning.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1036, "start rule: an offset wall value is not the scale of a wall violation")
import conatus as cn  # noqa: E402
from conatus.errors import InitialDataWarning  # noqa: E402

EPS = np.finfo(float).eps


def _shifted(T0, f):
    return lambda x: T0 + f(np.pi * x)


def series(x, t):
    n = np.arange(2, 20000, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-0.5 * n ** 2 * np.pi ** 2 * t) * np.sin(n * np.pi * x[None, :])).sum(0)


def run(T0, scheme, data, dt=1.25e-3, steps=80):
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=0.5)
    m.scalar("T")
    m.scalar("S")
    m.equations("dt(T) - kappa*lap(T) = 0", "dt(S) - kappa*lap(S) = 0")
    m.at("walls", T=T0, S=0)
    s = m.simulate(N=32, scheme=scheme, dt=dt)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(T=data, S=lambda x: 1e-12 * np.sin(np.pi * x))
        s.run(steps=steps)
    n = sum(issubclass(x.category, InitialDataWarning) for x in w)
    e = float(np.abs(np.asarray(s.grid("T")) - T0 - series(np.ravel(s.coordinate("x")), s.t)).max())
    return n, e


out = []
for scheme in ("CNAB2", "RKGFY", "SBDF2"):
    n0, e0 = run(0.0, scheme, lambda x: np.cos(np.pi * x))
    for T0 in (1e6, 1e10, 1e12):
        n, e = run(T0, scheme, _shifted(T0, np.cos))
        check(n == 1, f"{scheme} T0 = {T0:g}: {n} InitialDataWarning (expected 1)")
        if T0 <= 1e10:
            check(e <= 2 * e0 + 100 * EPS * T0, f"{scheme} T0 = {T0:g}: error {e:.1e} (T0 = 0: {e0:.1e})")
        out.append(f"{scheme} {T0:g}: {e:.1e}")
    for T0 in (0.0, 1e10, 1e12, 1e14):     # (the data's tail check read the rounding of 1e10 as a tail)
        n, _ = run(T0, scheme, _shifted(T0, np.sin), steps=2)
        check(n == 0, f"{scheme} consistent data T0 = {T0:g}: {n} InitialDataWarning (expected none)")
passed("; ".join(out))
