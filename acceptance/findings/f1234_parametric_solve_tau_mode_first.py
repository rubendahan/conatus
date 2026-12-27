"""F1234: a parametric pencil reported a tau mode as the least stable one.

Plane Poiseuille flow, Re = 1000, k = 1, streamfunction form (clamped walls): two tau modes grow like
N^4. eigenvalues() flags them; P.solve() returned the spectrum without the test, order()[0] = 14700.87
at N = 64 for a stable flow, and P.track() followed that mode. Fix: the same flag and ranking, and a
warning from track(). Oracle: the velocity-pressure form, which has no such mode.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1234, "parametric pencil: solve() ranks the tau modes last, track() warns on one")
import conatus as cn  # noqa: E402
from conatus.model import taus  # noqa: E402


def box():
    return cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1))


m = cn.Model(box(), nu=1e-3)
m.scalar("s")
m.given(U=lambda y: 1 - y * y)
m.equations("dt(lap(s)) - nu*lap(lap(s)) = -U*dx(lap(s)) + dy(dy(U))*dx(s)")
m.at("walls", "s = 0", "dy(s) = 0")
v = cn.Model(box(), nu=1e-3)
v.velocity("u")
v.pressure("p")
v.given(U=lambda y: 1 - y * y)
v.equations("dt(u) + grad(p) - nu*lap(u) = -U*dx(u) - (u@ey)*dy(U)*ex", "div(u) = 0")
v.at("walls", u=0)
ref = v.linearize(about={"u": 0, "p": 0}).eigenvalues(64, k=1.0)
truth = ref.values[ref.order()[0]]
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter("always")
    # taus in the last Chebyshev modes, as before 0.5.3: Conatus no longer places them so, a problem written by hand can
    rule, taus.tau_level = taus.tau_level, lambda *args, **kw: 0
    P = m.linearize(about={"s": 0}).parametric(64, over="nu", k=1.0)
    res = P.solve(nu=1e-3)
    taus.tau_level = rule
    placed = np.asarray(m.linearize(about={"s": 0}).parametric(64, over="nu", k=1.0).solve(nu=1e-3).values)
    check(np.nanmax(placed.real) < 0, f"the taus Conatus places itself give a growing mode, {np.nanmax(placed.real):.3g}")
    first = res.values[res.order()[0]]
    check(abs(first - truth) < 1e-6, f"P.solve: least stable {first:.8g}, truth {truth:.8g}")
    del rec[:]
    j = int(np.argmax(res.values.real))
    P.track(res.values[j], res.vectors[:, j], nu=1.1e-3)
    check(any("tau mode" in str(w.message) for w in rec), "P.track followed a tau mode without a word")
    del rec[:]
    i = int(res.order()[0])
    t = P.track(res.values[i], res.vectors[:, i], nu=1.1e-3)
    check(not rec and t.sigma.real < 0, "control: the physical mode is followed with a warning")
passed(f"least stable {first:.6g}; tau mode followed with a warning, physical mode silently")
