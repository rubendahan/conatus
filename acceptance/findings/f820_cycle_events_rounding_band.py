"""F820 (GPT review of 0.5.0, GP3): a branch point of cycles (BPC), period doubling (PD) and
Neimark-Sacker (NS) event is placed at the zero of its own critical multiplier factor, or reported
unresolved; never converged at the edge of the rounding band.

Oracle, closed form. Exact cycle (cos t, sin t) of c' = -s + c rr, s' = c + s rr, rr = 0.1 (1 - c^2
- s^2), period 2 pi / e (time unit e). A decoupled block (u, v) carries the critical multiplier:
BPC exp(2 pi eps p) (u' = a u, v' = -0.5 v), PD -exp(2 pi eps p) (half-angle rotation, the
reviewer's construction), NS exp(2 pi (eps p +- 0.3 i)); a = eps p, critical at p = 0 for every
eps. Decoupled spectators w' = e sigma w: stable (-1), slow (-1e-10), exactly neutral (0), stiff
(-1e8), unstable (+2.4, multiplier 3.5e6, the reviewer's case). Parameter scalings eps = 1, 1e-5,
1e-7, 1e-12; time units e = 1e-12, 1, 1e12. Two close PD crossings (p = 0 and p = 1e-3) and a
fold of cycles (LPC at p = -1, Bautin-type normal form) with the same spectators (time units 1
and 1e12).

Pass: every converged event of the family lies at its oracle within 1e-6 (relative to the
distance between the two close crossings for the double case), with its crossing factor of
opposite signs at the two bracket ends; the classified multiplier is the critical one (not the
spectator); where the critical factor leaves the rounding level on both sides of the zero (eps =
1, 1e-5) exactly one converged event is found; elsewhere (eps = 1e-7, 1e-12) an event is either at
its oracle or not converged (its location uncertainty, from the accuracy floor of the factor, is
stated). Before the fix (0.5.0): BPC at p = -6.3e-4 with a
slow spectator, PD at 0.0626 and NS at -0.0313 for eps = 1e-7, all converged.
"""
import numpy as np
from _acceptance import check, passed, start

start(820, "cycle events at the zero of their own critical factor, or unresolved")
from conatus.bifurcation import (CollocationMesh, PeriodicOrbitProblem, continue_orbits,  # noqa: E402
                                 ir_system, ode_problem)
from conatus.continuation import ContinuationSettings  # noqa: E402

SPECTATORS = {"stable": -1.0, "slow": -1e-10, "neutral": 0.0, "stiff": -1e8, "unstable": 2.4}


def block(kind, a, c, s, u, v):
    """The critical (u, v) block: multipliers as in the module docstring."""
    r2 = u * u + v * v
    if kind == "bpc":
        return a * u - u ** 3, -0.5 * v
    if kind == "pd":
        f = -.5 * v + .5 * (a - .1) * u + .5 * (a + .1) * (c * u + s * v) - r2 * u
        g = .5 * u + .5 * (a - .1) * v + .5 * (a + .1) * (s * u - c * v) - r2 * v
        return f, g
    return a * u - .3 * v - r2 * u, .3 * u + a * v - r2 * v


def run(kind, eps, sigma, e=1.0, p0=-0.1, ds=0.07, points=4, double=None):
    names = ["c", "s", "u", "v"] + (["u2", "v2"] if double is not None else []) + ["w"]

    def rhs(X, P):
        c, s = X["c"], X["s"]
        rr = 0.1 * (1 - c * c - s * s)
        f, g = block(kind, eps * P["p"], c, s, X["u"], X["v"])
        out = [-s + c * rr, c + s * rr, f, g]
        if double is not None:
            out += list(block(kind, eps * (P["p"] - double), c, s, X["u2"], X["v2"]))
        return [e * q for q in out] + [e * sigma * X["w"]]

    system = ir_system(ode_problem(names, {"p": p0}, rhs, kind), ["p"])
    mesh = CollocationMesh.uniform(24, 4)
    problem = PeriodicOrbitProblem(system, "p", mesh)
    U = np.zeros((mesh.npts, len(names)))
    t = 2 * np.pi * mesh.times()
    U[:, 0], U[:, 1] = np.cos(t), np.sin(t)
    cfg = ContinuationSettings(ds=ds, ds_min=1e-8, ds_max=ds, tolerance=1e-11, max_points=points,
                               crossing_tol=1e-10, dp_fd=None)
    return continue_orbits(problem, np.r_[U.ravel(), 2 * np.pi / e, p0], cfg)


def oracle_multiplier(kind, eps, p):
    if kind == "bpc":
        return np.exp(2 * np.pi * eps * p)
    if kind == "pd":
        return -np.exp(2 * np.pi * eps * p)
    return np.exp(2 * np.pi * (eps * p + 0.3j))


def check_event(where, kind, ev, eps, p_true):
    p = float(ev.point.z[-1])
    f0, f1 = ev.data.get("crossing_factor", (np.nan, np.nan))
    check(abs(p - p_true) <= 1e-6, f"{where}: converged {kind} at p = {p:.3e} (oracle {p_true})"
          f", crossing factor {f0:.2e} -> {f1:.2e}")
    check(f0 * f1 <= 0, f"{where}: crossing factor {f0:.2e} -> {f1:.2e} has one sign")
    mu = oracle_multiplier(kind, eps, p)
    if kind == "pd":
        check(abs(ev.data["multiplier"] - mu) <= 1e-6, f"{where}: PD multiplier "
              f"{ev.data['multiplier']} (oracle {mu})")
    elif kind == "ns":
        check(abs(abs(ev.data["multiplier"]) - 1) <= 1e-6 and abs(ev.data["angle"] - 0.6 * np.pi)
              <= 1e-6, f"{where}: NS multiplier {ev.data.get('multiplier')} (oracle {mu})")
    else:
        check(ev.data["critical_distance"] <= 1e-6 and "+1.0000" in ev.detail,
              f"{where}: BPC classified on {ev.detail}")


runs = 0
for kind in ("bpc", "pd", "ns"):
    for eps in (1.0, 1e-5, 1e-7, 1e-12):
        for sname, sigma in SPECTATORS.items():
            cv = run(kind, eps, sigma)
            where = f"{kind}, eps = {eps:g}, {sname} spectator"
            evs = cv.events_of(kind)
            good = [ev for ev in evs if ev.converged]
            for ev in good:
                check_event(where, kind, ev, eps, 0.0)
            if eps >= 1e-5:
                check(len(good) == 1, f"{where}: events {[(v.kind, v.converged, v.reason) for v in cv.events]}"
                      f", rejected {[(v.kind, w) for v, w in cv.rejected]}")
            runs += 1
    # time units (period 2 pi / e), with the unstable and the neutral spectators
    for e in (1e-12, 1e12):
        for sname in ("unstable", "neutral"):
            cv = run(kind, 1e-5, SPECTATORS[sname], e=e)
            where = f"{kind}, e = {e:g}, {sname} spectator"
            good = [ev for ev in cv.events_of(kind) if ev.converged]
            for ev in good:
                check_event(where, kind, ev, 1e-5, 0.0)
            check(len(good) == 1, f"{where}: events {[(v.kind, v.converged, v.reason) for v in cv.events]}")
            runs += 1

# two close PD crossings (p = 0 and p = 1e-3), each placed and classified on its own multiplier
for sname in ("unstable", "neutral", "slow"):
    cv = run("pd", 1e-3, SPECTATORS[sname], double=1e-3, points=5)
    where = f"two PD crossings, {sname} spectator"
    good = sorted((ev for ev in cv.events_of("pd") if ev.converged), key=lambda v: v.point.z[-1])
    check(len(good) == 2, f"{where}: events {[(v.kind, float(v.point.z[-1]), v.converged) for v in cv.events]}")
    for ev, p_true in zip(good, (0.0, 1e-3), strict=True):
        p = float(ev.point.z[-1])
        check(abs(p - p_true) <= 1e-8, f"{where}: PD at p = {p:.6e} (oracle {p_true})")
        check(abs(ev.data["multiplier"] + 1) <= 1e-8, f"{where}: multiplier {ev.data['multiplier']}")
    runs += 1


# LPC: r' = r (e)(p + 2 r^2 - r^4) in polar form; cycles r^2 = 1 +- sqrt(1 + p), fold at p = -1
def run_lpc(sigma, e=1.0):
    def rhs(X, P):
        x, y = X["x"], X["y"]
        r2 = x * x + y * y
        q = P["p"] + 2 * r2 - r2 * r2
        return [e * (q * x - y), e * (q * y + x), e * sigma * X["w"]]

    system = ir_system(ode_problem(["x", "y", "w"], {"p": -0.75}, rhs, "lpc"), ["p"])
    mesh = CollocationMesh.uniform(24, 4)
    problem = PeriodicOrbitProblem(system, "p", mesh)
    t = 2 * np.pi * mesh.times()
    r = np.sqrt(1.5)                                   # p = r^4 - 2 r^2 = -0.75
    U = np.column_stack([r * np.cos(t), r * np.sin(t), 0 * t])
    cfg = ContinuationSettings(ds=0.05, ds_min=1e-8, ds_max=0.1, tolerance=1e-11, max_points=20,
                               crossing_tol=1e-10, dp_fd=None)
    # bounded away from p = 0, where the small cycles shrink to the Hopf point
    return continue_orbits(problem, np.r_[U.ravel(), 2 * np.pi / e, -0.75], cfg,
                           direction=np.r_[np.zeros(U.size), 0.0, -1.0], bounds={"p": (-2.0, -0.3)})


for sname, sigma in SPECTATORS.items():
    # e = 1e-12 (period 6e12) is left out: the continuation stalls there (p moves by 1e-6 per
    # step; recorded in the 0.5.1 records as a separate time-unit limitation of continue_orbits)
    for e in ((1.0, 1e12) if sname in ("neutral", "unstable") else (1.0,)):
        cv = run_lpc(sigma, e)
        where = f"LPC, {sname} spectator, e = {e:g}"
        lpc = cv.events_of("lpc")
        check(len(lpc) == 1 and lpc[0].converged, f"{where}: events "
              f"{[(v.kind, float(v.point.z[-1]), v.converged) for v in cv.events]}")
        check(abs(float(lpc[0].point.z[-1]) + 1) <= 1e-6, f"{where}: LPC at p = {float(lpc[0].point.z[-1]):.8f}")
        check(not [v for v in cv.events_of("bpc") if v.converged],
              f"{where}: a fold of cycles also reported as BPC")
        runs += 1

passed(f"{runs} continuations: BPC, PD, NS at the zero of the critical multiplier (or unresolved) "
       "for 5 spectators, eps 1 to 1e-12, time units 1e-12 to 1e12; two close PD crossings; LPC")
