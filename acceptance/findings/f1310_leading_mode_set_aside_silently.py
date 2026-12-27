"""F1310: least_stable() on a grid too coarse for the leading mode returned a slower one without a word.

Rayleigh-Benard convection at Ra = 1e7, k = 3.1, N = 16 with drift=24: 525.8 for 2151.4; rotating convection
at Ta = 1e8, N = 24: a decaying mode for a growing one; Swift-Hohenberg on a long box: the same. The drift or
tail test had set the leading mode aside, and only eigenvalues(drift=) said so. 240 solves (Swift-Hohenberg,
Orr-Sommerfeld, Rayleigh-Benard, rotating convection; N 12 to 48). Oracle: the growth at N = 128, drift 160.
Asked: no wrong growth without a warning, no such warning on a right one. Then 112 solves of convection beside a
slow scalar, dt(C) - tau lap(C) = w, with least_stable() and eigenvalues(drift=): the kept modes are the slow ones
and the convective modes, 1e4 to 1e6 times larger, were called tau modes (-0.195 for 69948).
"""
import warnings
from functools import partial

import numpy as np
from _acceptance import check, passed, start

start(1310, "least_stable: a faster mode set aside is said")
import conatus as cn  # noqa: E402
import conatus.expert as X  # noqa: E402

nat = cn.problems.native


def call(f):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            out = f()
        except cn.errors.ConatusError as err:
            out = err
    return out, [str(w.message) for w in rec if "raise N by half at least" in str(w.message)
                 or "set aside" in str(w.message)]


def sh(L, clamped):
    m = cn.Model(cn.Box(z=cn.walls(0, L)), r=0.1)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = r*u - u - 2*dz(dz(u)) - dz(dz(dz(dz(u))))")
    m.at("walls", "u = 0", "dz(u) = 0" if clamped else "dz(dz(u)) = 0")
    return m


def rotating(Ta, k):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=1e4, Ta=Ta)
    m.velocity("u")
    m.scalar("v")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) - sqrt(Ta)*v*ex = Ra*T*ez", "div(u) = 0",
                "dt(v) - lap(v) + sqrt(Ta)*(u@ex) = 0", "dt(T) - lap(T) = u@ez")
    m.at("walls", "u = 0", "v = 0", "T = 0")
    return m.linearize(about={"u": 0, "p": 0, "v": 0, "T": 0})


C = []                                   # (name, builder, parameter, fixed values, value)
for L in (20.0, 40.0, 60.0, 100.0):
    for clamped in (True, False):
        C.append((f"Swift-Hohenberg L={L:g} {'clamped' if clamped else 'free'}", partial(sh, L, clamped), "r", {}, 0.1))
for alpha, Re in ((1.0, 1e4), (1.0, 1e5), (1.0, 1e6), (0.2, 1e5), (0.5, 3e4)):
    for flow in ("poiseuille", "couette"):
        C.append((f"{flow} alpha={alpha:g}", partial(nat.orr_sommerfeld, Re=Re, alpha=alpha, flow=flow), "Re", {}, Re))
for k, Ra in ((3.1, 1e4), (3.1, 1e7), (10.0, 1e5), (30.0, 1e7), (100.0, 1e9)):
    C.append((f"Rayleigh-Benard k={k:g}", partial(nat.rayleigh_benard_evp, k=k, Ra=Ra, Pr=1.0), "Ra", {"k": k}, Ra))
for Ta, k, Ra in ((1e4, 5.7, 1e4), (1e8, 25.0, 3e6)):
    C.append((f"rotating Rayleigh-Benard Ta={Ta:g}", partial(rotating, Ta, k), "Ra", {"k": k}, Ra))



def pencil(m, p, fix, N, D, tol):
    return m.parametric(N, over=p, drift=D, drift_tol=tol, **fix)


n = right = refused = said = 0
silent, false = [], []
for name, build, p, fix, val in C:
    m = build()
    ref, _ = call(partial(pencil(m, p, fix, 128, 160, 1e-6).least_stable, **{p: val}))
    if isinstance(ref, Exception):
        print(f"no reference for {name}, {p} = {val:g} (not resolved at N = 128): not counted")
        continue
    for N in (12, 16, 24, 32, 48):
        for tol in (1e-6, 1e-4):
            P = pencil(m, p, fix, N, 3 * N // 2, tol)
            r, words = call(partial(P.least_stable, **{p: val}))
            n += 1
            if isinstance(r, Exception):
                refused += 1
                continue
            g = P.resolve_growth()[0]
            # by the growth: the two mirror modes of plane Couette flow have the same one
            wrong = abs(g(r.sigma) - g(ref.sigma)) > 10 * tol * abs(ref.sigma)
            line = f"{name}, {p} = {val:g}, N = {N}, drift_tol {tol:g}: {r.sigma:.6g} for {ref.sigma:.6g}"
            right += not wrong
            said += wrong and bool(words)
            if wrong and not words:
                silent.append(line)
            if words and not wrong:
                false.append(line)
print(f"{n} solves: {right} right, {refused} refused, {said} wrong and said, {len(silent)} wrong and silent, "
      f"{len(false)} right and warned", *silent, *false, sep="\n  ")
check(not silent, f"{len(silent)} wrong leading modes returned without a warning, first: {silent[:1]}")
check(not false, f"{len(false)} right leading modes warned about, first: {false[:1]}")
def slow_scalar(Ra, k, tau):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=Ra, tau=tau)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.scalar("C")
    m.equations("dt(u) + grad(p) - lap(u) = Ra*T*ez", "div(u) = 0", "dt(T) - lap(T) = u@ez",
                "dt(C) - tau*lap(C) = u@ez")
    m.at("walls", u=0, T=0, C=0)
    return m.linearize(about={"u": 0, "p": 0, "T": 0, "C": 0})


slow, slow_silent, slow_false = 0, [], []
for Ra, k in ((1e8, 3.1), (1e9, 3.1), (1e10, 3.1), (1e9, 20.0)):
    for tau in (1e-2, 1e-3):
        lin = slow_scalar(Ra, k, tau)
        ref = pencil(lin, "Ra", {"k": k}, 96, 120, 1e-5).least_stable(Ra=Ra).sigma.real
        for N in (12, 14, 16, 20, 24, 32, 40):
            for tol in (1e-6, 1e-4):
                P = pencil(lin, "Ra", {"k": k}, N, 3 * N // 2, tol)
                a, wa = call(partial(P.least_stable, Ra=Ra))
                b, wb = call(partial(lin.eigenvalues, N, k=k, drift=3 * N // 2, drift_tol=tol))
                slow += 1
                for how, s, words in (("least_stable", a.sigma.real, wa),
                                      ("eigenvalues", b.values[b.order()[0]].real, wb)):
                    wrong = abs(s - ref) > 10 * tol * abs(ref)
                    if wrong != bool(words):
                        (slow_silent if wrong else slow_false).append(
                            f"{how}, Ra = {Ra:g}, k = {k:g}, tau = {tau:g}, N = {N}, drift_tol {tol:g}: {s:.6g} for {ref:.6g}")
print(f"slow scalar, {slow} solves by two routes: {len(slow_silent)} wrong and silent, {len(slow_false)} right and warned",
      *slow_silent, *slow_false, sep="\n  ")
check(not slow_silent, f"{len(slow_silent)} convective modes hidden beside a slow scalar, first: {slow_silent[:1]}")
check(not slow_false, f"{len(slow_false)} right leading modes warned about, first: {slow_false[:1]}")
# named case: plane Poiseuille flow, alpha = 0.2, Re = 1e5, N = 48: the wall mode for the centre mode
m = nat.orr_sommerfeld(Re=1e5, alpha=0.2, flow="poiseuille")
r, words = call(partial(pencil(m, "Re", {}, 48, 72, 1e-4).least_stable, Re=1e5))
centre = 0.974989 - 0.0249743j
check(abs(r.sigma - centre) < 1e-2 or (words and "0.97" in words[0]),
      f"Poiseuille flow: wall mode {r.sigma:.6g} returned for the centre mode {centre:.6g}, said: {words[:1]}")
c, _ = call(lambda: X.critical(sh(40.0, False).parametric(24, over="r", drift=36, drift_tol=1e-6), "r",
                               bracket=(0.05, 0.3), xtol=1e-8))
check(isinstance(c, Exception) and "same sign" not in str(c) and "not established" in str(c),
      f"critical() states a sign it did not establish: {str(c)[:200]}")
passed(f"{n + slow} solves, {said} wrong ones said, {right} right ones silent")
