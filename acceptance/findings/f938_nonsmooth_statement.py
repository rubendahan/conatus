"""F938 (non-smooth terms): a term abs() of the fields is stated at run time, and the statement is true.

Before 0.5.1 dt(u) = abs(u - 1.5) gave a rate error set by N, not dt, with no run-time statement.
Oracle: the exact pointwise solution (no derivative in space): u - 1.5 = v0 exp(t) where v0 > 0
and v0 exp(-t) where v0 < 0. A CorrectnessWarning is given; halving dt leaves the error unchanged
within 25 %; N = 256 at least halves it.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(938, "a non-smooth pointwise term is stated at run time")
import conatus as cn  # noqa: E402
from conatus.errors import CorrectnessWarning  # noqa: E402


def err(N, dt, seen=None):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="kink")
    m.scalar("u")
    m.equations("dt(u) = abs(u - 1.5)")
    sim = m.simulate(N=N, scheme="RK443", dt=dt).initial(u=lambda x: 1.5 + 0.5 * np.sin(x))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim.run(until=0.5)
    if seen is not None:
        seen += [x for x in w if issubclass(x.category, CorrectnessWarning)]
    v0 = 0.5 * np.sin(sim.coordinate("x"))
    exact = 1.5 + np.where(v0 > 0, v0 * np.exp(sim.t), v0 * np.exp(-sim.t))
    return float(np.max(np.abs(np.asarray(sim.grid("u")) - exact)))


seen = []
e1 = err(32, 1e-2, seen)
check(len(seen) == 1 and "abs()" in str(seen[0].message), f"statement: {[str(x.message) for x in seen]}")
e2, e3 = err(32, 5e-3), err(256, 5e-3)
check(0.8 < e1 / e2 < 1.25, f"error changed with dt: {e1:.3e} vs {e2:.3e}")
check(e3 < 0.5 * e1, f"error did not fall with N: {e1:.3e} vs {e3:.3e}")
passed(f"warned once; error {e1:.2e} (dt) {e2:.2e} (dt/2) {e3:.2e} (N=256)")
