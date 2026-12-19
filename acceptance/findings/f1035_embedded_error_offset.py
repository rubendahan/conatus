"""F1035: EmbeddedError hid the error of an unknown carrying an offset.

An unknown whose variation was below 1e-8 of its largest coefficient was measured against that
whole size, offset included: u = U0 + amp A(t) cos x, A' = -0.1 A + cos 3t, RK443,
EmbeddedError(adapt=True, tol=1e-6) took 12 steps to t = 4 with an error of A of 0.57 and no
warning for U0 = 1e9, amp = 1 and for U0 = 300, amp = 1e-6 (0.5.0 from U0 / amp ~ 1e7, 0.5.1 from
1e8). Fix (lots r052j to r052j3): the difference is split on the grid into its uniform part and the
rest, each judged on the current size of that part; the offset enters only through its rounding
(4 eps x the mean), as a floor of both scales.
Oracle: the closed form of A. A second unknown of unit 1e-12, slower (it does not set the steps),
runs beside u.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1035, "EmbeddedError: an offset is not the scale of an unknown's error")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

NU, W = 0.1, 3.0
EPS = np.finfo(float).eps


def shifted(U0, amp):
    return lambda x: U0 + amp * np.cos(x)


def A(t):
    return np.exp(-NU * t) + (NU * np.cos(W * t) + W * np.sin(W * t) - NU * np.exp(-NU * t)) / (NU ** 2 + W ** 2)


out, n0 = [], None
for U0, amp in ((0.0, 1.0), (300.0, 1e-6), (1e6, 1.0), (1e9, 1.0), (1e12, 1.0)):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="forced", nu=NU, amp=amp, w=W)
    m.scalar("u")
    m.scalar("v")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - nu*dx(dx(u)) = amp*f*cos(w*t)", "dt(v) - nu*dx(dx(v)) = 0")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=shifted(U0, amp), v=lambda x: 1e-12 * np.sin(x))
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        while sim.solver.t < 4.0 and n < 20000:
            e.step()
            n += 1
    x = np.ravel(sim.coordinate("x"))
    ea = abs(float(((np.asarray(sim.grid("u")) - U0) * np.cos(x)).mean() * 2) / amp - A(sim.solver.t))
    eb = abs(float((np.asarray(sim.grid("v")) * np.sin(x)).mean() * 2) / 1e-12 - np.exp(-NU * sim.solver.t))
    floor = 4 * EPS * U0 / (2 * amp)          # the oracle reads A on the grid, U0 to eps U0
    check(ea <= 10 * max(1e-6, floor) and eb < 3e-6,
          f"U0 = {U0:g}, amp = {amp:g}: {n} steps, error of A {ea:.1e} (floor {floor:.0e}), of v {eb:.1e}")
    check(np.isfinite(e.last) and e.last > 0, f"U0 = {U0:g}: last estimate {e.last:.2e} (r052j: 0)")
    n0 = n if n0 is None else n0
    if U0 == 1e12:           # 4 eps U0 / variation 4.4e-4 > tol for the whole run: must be said
        check("u" in e.floored, f"U0 = 1e12: accuracy {4 * EPS * U0 / 2:.1e} said ({e.floored})")
    if "u" in e.floored:     # tol out of reach at U0's rounding (main's rule, r052j3): said once
        warned = [w for w in ws if "EmbeddedError" in str(w.message)]
        a = e.floored["u"]
        check(len(warned) == 1 and ea <= 10 * max(1e-6, a),
              f"U0 = {U0:g}: {n} steps, said {len(warned)} time(s), error {ea:.1e}, stated {a:.1e}")
    else:
        check(abs(n - n0) <= 0.05 * n0 + 2, f"U0 = {U0:g}: {n} steps, {n0} without the offset")
    out.append(f"{U0:g}/{amp:g}: {n} steps, {ea:.0e}" + (f" (said: {e.floored['u']:.0e})" if "u" in e.floored else ""))
passed("; ".join(out))
