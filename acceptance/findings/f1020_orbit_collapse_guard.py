"""F1020 (0.5.0 review): an orbit branch continued past a fold of cycles
collapsed onto the equilibrium, and the collapsed points were kept as converged orbits.

r051n's orbits_units case at the state unit k = 1e-8: at point 5 (p = -1.012) the corrector converged
onto x = y = 0 (a constant state solves the collocation equations for any T and p), |mu_triv - 1| = 1,
and wip/r051 kept 15 such points "converged" (residual 7.8e-13) down to p = -2.01, with no event and no
warning. Fix: a corrected orbit whose amplitude (in each variable's own units) is below
ORBIT_COLLAPSE_REL of the largest on its curve, or with no multiplier within TRIVIAL_LOST of 1, is
refused like a corrector failure; the curve stops with the status 'collapsed onto an equilibrium'.

Oracle, closed form: x' = e(q x - y), y' = e(q y + x), w' = -e w, q = p + 2 r2 - r2^2,
r2 = (x^2 + y^2) / k^2. Orbits: circles r2 = 1 +- sqrt(1 + p), period 2 pi / e; fold of cycles at
p = -1, subcritical Hopf at p = 0, no orbit for p < -1. Pass: at k = 1e-8 (e = 1, 1e3) every point is on
the closed form with p >= -1, and the curve either passes the fold on the closed form or stops loudly
(corrector failure or the collapse status; a guard refusal is named in explain()); at k = 1 (control)
no step is refused by the guard, and at k = 1e-12, 1e6 every point is on the closed form; a Hopf-born
branch of amplitude 7e-3 (p = -1e-4) is not stopped by the guard.
"""
import numpy as np
from _acceptance import check, passed, start

start(1020, "continue_orbits: a cycle collapsed onto the equilibrium is never a converged orbit")
from conatus.bifurcation import (CollocationMesh, PeriodicOrbitProblem, continue_orbits,  # noqa: E402
                                 ir_system, ode_problem)
from conatus.continuation import ContinuationSettings  # noqa: E402

TAGS = ("collapsed onto an equilibrium", "trivial multiplier lost")


def run(k, e, p0, r2, direction, bounds, **kw):
    def rhs(X, P):
        x, y = X["x"], X["y"]
        s2 = (x * x + y * y) / (k * k)
        q = P["p"] + 2 * s2 - s2 * s2
        return [e * (q * x - y), e * (q * y + x), -e * X["w"]]
    pb = PeriodicOrbitProblem(ir_system(ode_problem(["x", "y", "w"], {"p": p0}, rhs, "f1020"), ["p"]),
                              "p", CollocationMesh.uniform(24, 4))
    t = 2 * np.pi * pb.mesh.times()
    r = np.sqrt(r2) * k
    U = np.column_stack([r * np.cos(t), r * np.sin(t), 0 * t])
    cfg = dict(ds=0.05, ds_min=1e-8, ds_max=0.1, tolerance=1e-11, max_points=20, crossing_tol=1e-10,
               dp_fd=None)
    cfg.update(kw)
    cv = continue_orbits(pb, np.r_[U.ravel(), 2 * np.pi / e, p0], ContinuationSettings(**cfg),
                         direction=np.r_[np.zeros(U.size), 0.0, direction], bounds={"p": bounds})
    where = f"k = {k:g}, e = {e:g}, p0 = {p0:g}"
    for i, pt in enumerate(cv.points):
        V = pb.split(pt.z)[0]
        p, s2 = float(pt.z[-1]), float(np.mean(V[:, 0] ** 2 + V[:, 1] ** 2)) / k ** 2
        # q = 0 read as p = r2^2 - 2 r2: well conditioned at the fold (r2 = 1 +- sqrt(1 + p) is not:
        # an error 1e-12 in p moves r2 by 1e-6 there)
        err = abs(p - (s2 * s2 - 2 * s2)) / max(1.0, s2 * s2)
        check(p >= -1 - 1e-9 and err <= 1e-8 and abs(pt.z[-2] * e / (2 * np.pi) - 1) <= 1e-6,
              f"{where}: point {i} p = {p:.6f} r2 = {s2:.3e} is not an orbit (closed-form error {err:.1e})")
    return cv, where


n = 0
for e in (1.0, 1e3):
    cv, where = run(1e-8, e, -0.75, 1.5, -1.0, (-2.0, -0.3))
    lower = min(float(np.mean(np.sum(cv.context.split(q.z)[0][:, :2] ** 2, axis=1))) / 1e-16
                for q in cv.points) < 0.8                      # r2 < 0.8: the lower branch, past the fold
    loud = not cv.stop_reason.startswith(("p = ", "max_points"))
    check(lower or loud, f"{where}: stopped before the fold without a failure: {cv.stop_reason}")
    named = [w for _, w in cv.refused if w.startswith(TAGS)]
    check(not named or TAGS[0] in cv.explain() or TAGS[1] in cv.explain(),
          f"{where}: a guard refusal is not named in explain()")
    n += 1
for k in (1.0, 1e-12, 1e6):
    cv, where = run(k, 1.0, -0.75, 1.5, -1.0, (-2.0, -0.3))
    bad = [w for _, w in cv.refused if w.startswith(TAGS)] + [cv.stop_reason] * cv.stop_reason.startswith(TAGS)
    check(not bad or k != 1.0, f"{where}: control refused by the guard: {bad[:1]}")
    n += 1
cv, where = run(1.0, 1.0, -1e-4, 1 - np.sqrt(1 - 1e-4), -1.0, (-0.2, 0.0), ds=0.005, ds_max=0.02,
                max_points=100)
check(len(cv.points) > 3 and not cv.stop_reason.startswith(TAGS)
      and not any(w.startswith(TAGS) for _, w in cv.refused),
      f"{where}: a Hopf-born branch of small amplitude was stopped: {cv.stop_reason}")
n += 1
passed(f"{n} curves on the closed form, no collapsed point converged")
