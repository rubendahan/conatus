"""F931 (hunt 6N N3, N6): two period doublings closer than the multiplier accuracy, with a
nonnormal coupling, are not reported as a converged Neimark-Sacker; continue_orbits states that two
events inside one step are not resolved.

0.5.0 classified NS when |Im mu| > hopf_imag_tol max(1, |mu|): rounding split the ill-conditioned
near-double real pair at -1 into a complex pair (|Im mu| ~ 1e-6), and a converged NS was reported
at p = 5e-8 where the exact multipliers are real for every p.

Oracle, closed form: base cycle (cos t, sin t); two half-angle PD blocks with a1 = p,
a2 = p - delta and a block-triangular coupling K (u1 += K u2, v1 += K v2), multipliers -exp(2 pi p)
and -exp(2 pi (p - delta)): PD at p = 0 and p = delta, no NS. Pass: no converged NS for
(K, delta) = (1e2, 1e-7), (1e2, 1e-8), (1e3, 1e-8), (1e4, 1e-9); every converged PD within 1e-6 of 0
or delta; controls K = 0, delta = 1e-7 and K = 1e2, delta = 1e-5: two PD. The step-resolution
note is in the curve notes.
"""
import numpy as np
from _acceptance import check, passed, start

start(931, "no Neimark-Sacker from a split double PD pair; step resolution stated")
from conatus.bifurcation import (CollocationMesh, PeriodicOrbitProblem, continue_orbits,  # noqa: E402
                                 ir_system, ode_problem)
from conatus.continuation import ContinuationSettings  # noqa: E402


def run(delta, K, ds=0.04):
    def rhs(X, P):
        c, s = X["c"], X["s"]
        rr = 0.5 * (1 - c * c - s * s)
        p = P["p"]
        out = [-s + c * rr, c + s * rr]
        for j, a in ((1, p), (2, p - delta)):
            u, v = X[f"u{j}"], X[f"v{j}"]
            r2 = u * u + v * v
            f = -.5 * v + .5 * (a - .1) * u + .5 * (a + .1) * (c * u + s * v) - r2 * u
            g = .5 * u + .5 * (a - .1) * v + .5 * (a + .1) * (s * u - c * v) - r2 * v
            if j == 1:
                f, g = f + K * X["u2"], g + K * X["v2"]
            out += [f, g]
        return out
    names = ["c", "s", "u1", "v1", "u2", "v2"]
    pb = PeriodicOrbitProblem(ir_system(ode_problem(names, {"p": -0.3}, rhs, "pd2"), ["p"]), "p",
                              CollocationMesh.uniform(30, 4))
    t = 2 * np.pi * pb.mesh.times()
    U = np.zeros((pb.mesh.npts, 6))
    U[:, 0], U[:, 1] = np.cos(t), np.sin(t)
    cfg = ContinuationSettings(ds=ds, ds_min=1e-9, ds_max=ds, tolerance=1e-11, max_points=40)
    return continue_orbits(pb, np.r_[U.ravel(), 2 * np.pi, -0.3], cfg, bounds={"p": (-0.31, 0.3)})


runs = 0
for K, delta in ((1e2, 1e-7), (1e2, 1e-8), (1e3, 1e-8), (1e4, 1e-9), (0.0, 1e-7), (1e2, 1e-5)):
    cv = run(delta, K)
    where = f"K = {K:g}, delta = {delta:g}"
    ns = [float(e.point.z[-1]) for e in cv.events_of("ns") if e.converged]
    pd = sorted(float(e.point.z[-1]) for e in cv.events_of("pd") if e.converged)
    check(not ns, f"{where}: converged Neimark-Sacker at {ns} (no NS exists); rejected "
          f"{[w[:120] for _, w in cv.rejected]}")
    for p in pd:
        check(min(abs(p), abs(p - delta)) <= 1e-6, f"{where}: PD at {p:.3e}, oracle 0 and {delta:g}")
    if K == 0.0 or delta >= 1e-5:
        check(len(pd) == 2, f"{where}: PD {pd}, two expected")
    check(any("two events of one test inside a step" in n for n in cv.notes),
          f"{where}: no step-resolution note in {cv.notes}")
    runs += 1
passed(f"{runs} curves: no NS from a split double PD (K to 1e4, delta to 1e-9); controls give two PD")
