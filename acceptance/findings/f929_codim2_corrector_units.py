"""F929 (review of 0.5.0, continuation scales): the codim-2 corrector measures each row against the size of its
terms, so a Hopf curve is computed the same in every time unit.

0.5.0 tested max|H| <= tolerance (absolute), and the arclength row |N| <= tolerance too: at time
unit 1e6 (kappa = omega^2 ~ 1e12) the curve stopped ("corrector not converged, |H| = 1.1e-10"), and
at 1e-12 every predicted point passed uncorrected.

Oracle, closed form: x' = e (b1 + x^2 + u^2 + v^2), w' = e (b2 + x + i) w (w = u + i v), y' = -2000 e y.
Hopf curve b2 = -x, b1 = -x^2 with omega = e; one zero-Hopf point at b1 = b2 = 0.
Pass for e = 1e-6, 1e-3, 1, 1e3, 1e6: one converged zh at b2 = 0 within 1e-7 (event location),
every point on b1 = -b2^2 within 1e-8.
"""
import numpy as np
from _acceptance import check, passed, start

start(929, "codim-2 corrector relative row by row: Hopf curve the same in every time unit")
import conatus.expert as X  # noqa: E402
from conatus.bifurcation import continue_codim2, ir_system, ode_problem  # noqa: E402

runs = 0
for e in (1e-6, 1e-3, 1.0, 1e3, 1e6):
    def rhs(V, P, e=e):
        x, u, v = V["x"], V["u"], V["v"]
        f = [P["b1"] + x * x + u * u + v * v, (P["b2"] + x) * u - v, u + (P["b2"] + x) * v,
             -2000.0 * V["y"]]
        return [e * q for q in f]
    ds = ir_system(ode_problem(["x", "u", "v", "y"], {"b1": -1.0, "b2": 1.0}, rhs, "fold-Hopf"),
                   ["b1", "b2"])
    cfg = X.ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=60)
    cv = continue_codim2(ds, np.array([-1.0, 0, 0, 0]), "hopf", ("b1", "b2"), cfg,
                         par={"b1": -1.0, "b2": 1.0}, direction=-1.0, bounds={"b2": (-1.0, 1.5)})
    b1, b2 = cv.column("b1"), cv.column("b2")
    curve = float(np.max(np.abs(b1 + b2 ** 2)))
    check(curve <= 1e-8 and b2.min() < -0.5, f"time unit {e:g}: curve error {curve:.1e}, b2 down to "
          f"{b2.min():.3g}, stop {cv.stop_reason}")
    zh = [v for v in cv.events_of("zh") if v.converged]
    check(len(zh) == 1 and abs(float(zh[0].point.z[cv.names["b2"]])) <= 1e-7,
          f"time unit {e:g}: events {[(v.kind, float(v.point.z[cv.names['b2']]), v.converged) for v in cv.events]}"
          f", stop {cv.stop_reason}")
    runs += 1
passed(f"{runs} Hopf curves: zero-Hopf at b2 = 0 within 1e-7 for time units 1e-6 to 1e6")
