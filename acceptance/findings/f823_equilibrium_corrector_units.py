"""F823 (hunt 6C on 0.5.0, C1): the corrector of continue_equilibria corrects every point whatever
the state and parameter units.

0.5.0 divided |G_i| by max_j |[G_x G_p]_ij| max(1, max|z|): the state floored at 1 and mixed with
the parameter, so a small state or a large parameter accepted Euler-predicted points with 0
corrector iterations. Oracles, closed form:
  (a) Lorenz with the states divided by k: nontrivial equilibrium X = Y = sqrt(b (r - 1)) / k,
      Z = (r - 1) / k; Hopf at r = s (s + b + 3) / (s - b - 1) = 470/19 for s = 10, b = 8/3, every k
      (0.5.0: r = 24.7264 for k = 1e8, converged).
  (b) x' = p - c x^2, y' = sqrt(c) x - y: y = sqrt(p) for every c (0.5.0: error 1.6e-2 at c = 1e16).
  (c) x' = p - P0 x^2: x = sqrt(p / P0), parameter unit P0 (0.5.0: relative error 4.2e-3 at 1e8).
  (d) time unit 1e6 on (b) at c = 1e16. Large states (c < 1) are left out: the arclength norm
      weighs state and parameter alike, so the curve does not reach p = 5 in the point budget.
"""
import numpy as np
from _acceptance import check, passed, start

start(823, "equilibrium corrector independent of state and parameter units")
import conatus.expert as X  # noqa: E402
from conatus.bifurcation import continue_equilibria, ir_system, ode_problem  # noqa: E402

runs = 0
s_, b_ = 10.0, 8.0 / 3.0
cfg = X.ContinuationSettings(ds=0.05, ds_min=1e-8, ds_max=0.2, tolerance=1e-10, max_points=400)
# k < 1 (states 1e6) is left out: the arclength step then moves r by 1e-7 per point (the
# arclength norm weighs state and parameter alike, declared; not the corrector)
for k in (1.0, 1e3, 1e6, 1e8, 1e10):
    pb = ode_problem(["x", "y", "z"], {"r": 20.0},
                     lambda V, P, k=k: [s_ * (V["y"] - V["x"]), P["r"] * V["x"] - V["y"] - k * V["x"] * V["z"],
                                        k * V["x"] * V["y"] - b_ * V["z"]], "lorenz")
    x0 = np.array([np.sqrt(b_ * 19.0) / k, np.sqrt(b_ * 19.0) / k, 19.0 / k])
    cv = continue_equilibria(ir_system(pb, ["r"]), x0, "r", cfg, marginal_tol=1e-9, bounds=(15.0, 30.0))
    rr = cv.column("r")
    xx = np.array([q.z[0] for q in cv.points])
    err = float(np.abs(xx * k / np.sqrt(b_ * (rr - 1)) - 1).max())
    check(err <= 1e-8, f"Lorenz, state unit 1/{k:g}: branch relative error {err:.2e}")
    hopf = [e for e in cv.events if e.kind == "hopf"]
    check(len(hopf) == 1 and hopf[0].converged and abs(hopf[0].point.z[-1] - 470 / 19) <= 1e-7,
          f"Lorenz, state unit 1/{k:g}: Hopf {[(e.kind, float(e.point.z[-1]), e.converged) for e in cv.events]}"
          f", truth {470 / 19}")
    runs += 1

for c, e in ((1.0, 1.0), (1e8, 1.0), (1e12, 1.0), (1e16, 1.0), (1e20, 1.0), (1e16, 1e6)):
    pb = ode_problem(["x", "y"], {"p": 1.0},
                     lambda V, P, c=c, e=e: [e * (P["p"] - c * V["x"] ** 2), e * (np.sqrt(c) * V["x"] - V["y"])],
                     "fold state unit")
    cfgb = X.ContinuationSettings(ds=0.2, ds_min=1e-8, ds_max=0.5, tolerance=1e-10, max_points=200)
    cv = continue_equilibria(ir_system(pb, ["p"]), np.array([1 / np.sqrt(c), 1.0]), "p", cfgb,
                             marginal_tol=1e-9, bounds=(0.5, 6.0))
    p = cv.column("p")
    y = np.array([q.z[1] for q in cv.points])
    err = float(np.abs(y - np.sqrt(p)).max())
    check(err <= 1e-8 and p.max() > 5.0, f"x' = p - c x^2, c = {c:g}, time unit {e:g}: max |y - sqrt(p)| {err:.2e}")
    runs += 1

for P0 in (1.0, 1e3, 1e6, 1e8, 1e10):
    cfgc = X.ContinuationSettings(ds=0.02 * P0, ds_min=1e-8 * P0, ds_max=0.1 * P0, tolerance=1e-10,
                                  max_points=200)
    pb = ode_problem(["x"], {"p": P0}, lambda V, P, P0=P0: [P["p"] - P0 * V["x"] * V["x"]], "fold par unit")
    cv = continue_equilibria(ir_system(pb, ["p"]), np.array([1.0]), "p", cfgc, marginal_tol=1e-9,
                             bounds=(0.5 * P0, 6.0 * P0))
    p = cv.column("p")
    x = np.array([q.z[0] for q in cv.points])
    err = float(np.abs(x / np.sqrt(p / P0) - 1).max())
    check(err <= 1e-8 and p.max() > 5.0 * P0, f"x' = p - P0 x^2, P0 = {P0:g}: relative error {err:.2e}")
    runs += 1
passed(f"{runs} curves: branches within 1e-8 and the Lorenz Hopf point within 1e-7 for state units "
       "1e-10 to 1, c to 1e20 and parameter units to 1e10")
