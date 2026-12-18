"""F824 (hunt 6C on 0.5.0, C2): on a Hopf curve through a fold-Hopf point, the pole of l1 is no
generalized Hopf point, and the fold-Hopf point is not called Bogdanov-Takens beside a fast mode.

Oracle, closed form: x' = e (b1 + x^2 + u^2 + v^2), w' = e (b2 + x + i W) w (w = u + i v), and a
decoupled y' = -e R y. Hopf curve b2 = -x, b1 = -b2^2, omega = e W on the whole curve (never 0: no
BT point); det J = 0 once, at b1 = b2 = 0 (the zero-Hopf point); l1 ~ -1/(x W) has a pole there and
no zero (no Bautin point). 0.5.0: a gh event at b2 = 7.8e-13 with l1 = 1.3e12 (converged for some
steps) and, with R = 2000, the zero-Hopf point rejected as "the Bogdanov-Takens point".
Pass: no gh event on any curve (a pole is rejected with its reason), exactly one converged zh at
b2 = 0 within 1e-8, for W = 1, 0.3; R none, 10, 2000, 1e5; time units e = 1e-6 and 1 (1e6 is
left out: the absolute residual test of continue_codim2 is not reached at that rate, the curve
stops with that reason; recorded in the 0.5.1 records); several first steps.
"""
import numpy as np
from _acceptance import check, passed, start

start(824, "Hopf curve: the pole of l1 is no gh, zero-Hopf is not BT beside a fast mode")
import conatus.expert as X  # noqa: E402
from conatus.bifurcation import continue_codim2, ir_system, ode_problem  # noqa: E402


def system(W, R, e):
    names = ["x", "u", "v"] + (["y"] if R else [])

    def rhs(V, P):
        x, u, v = V["x"], V["u"], V["v"]
        f = [P["b1"] + x * x + u * u + v * v, (P["b2"] + x) * u - W * v, W * u + (P["b2"] + x) * v]
        if R:
            f.append(-R * V["y"])
        return [e * q for q in f]
    return ir_system(ode_problem(names, {"b1": -1.0, "b2": 1.0}, rhs, "fold-Hopf"), ["b1", "b2"]), len(names)


runs = 0
for W, R, e, ds0 in ((1.0, None, 1.0, 0.05), (0.3, None, 1.0, 0.05), (1.0, 10.0, 1.0, 0.05),
                     (1.0, 2000.0, 1.0, 0.05), (1.0, 1e5, 1.0, 0.05), (1.0, 2000.0, 1e-6, 0.05),
                     (1.0, None, 1.0, 0.057), (1.0, None, 1.0, 0.071),
                     (1.0, None, 1.0, 0.085)):
    ds, n = system(W, R, e)
    cfg = X.ContinuationSettings(ds=ds0, ds_min=1e-9, ds_max=2 * ds0, tolerance=1e-10, max_points=60)
    x0 = np.zeros(n)
    x0[0] = -1.0
    cv = continue_codim2(ds, x0, "hopf", ("b1", "b2"), cfg, par={"b1": -1.0, "b2": 1.0},
                         direction=-1.0, bounds={"b2": (-1.0, 1.5)})
    where = f"W = {W:g}, R = {R}, time unit {e:g}, ds = {ds0:g}"
    evs = [(v.kind, float(v.point.z[cv.names["b2"]]), v.converged) for v in cv.events]
    check(not cv.events_of("gh"), f"{where}: gh reported at the pole of l1: {evs}")
    zh = [v for v in cv.events_of("zh") if v.converged]
    check(len(zh) == 1 and abs(float(zh[0].point.z[cv.names["b2"]])) <= 1e-8,
          f"{where}: events {evs}, rejected {[(v.kind, w[:80]) for v, w in cv.rejected]}")
    check(not cv.events_of("bt"), f"{where}: bt reported: {evs}")
    runs += 1
passed(f"{runs} Hopf curves: no gh at the pole of l1, one zero-Hopf at 0, never BT")
