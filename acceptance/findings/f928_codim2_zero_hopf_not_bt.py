"""F928 (GPT review of 0.5.0, GL5): on a Hopf curve, a fold-Hopf (zero-Hopf) point is not called
Bogdanov-Takens because of a stiff spectator, a time unit, the order of the variables or where the
curve starts; a true Bogdanov-Takens point is not called zero-Hopf.

0.5.0 rejected the zero-Hopf event as BT when |kappa| <= 1e-6 max(1, |lambda|max^2): a stable
spectator w' = -K w with K = 1e4 did it. A first fix compared kappa with 1e-6 omega0^2 (omega at the start
of the curve); this lot tests whether kappa vanishes AT the event (|kappa| at the event against
1e-6 |kappa| at the curve point before it).

Oracles, closed form. (a) x' = c (a + x^2 + u^2 + v^2), (u + iv)' = c (b + x + x^2 + i)(u + iv),
w' = -c K w: Hopf curve b = -x - x^2, a = -x^2, omega = c for every point; det J = 0 once, at
a = b = 0 (zero-Hopf, omega = c, never BT). K = 1 to 1e8, c = 1, 1e-3, 1e-12, variables renamed and
in reverse order. (b) Bogdanov-Takens normal form x' = c u, u' = c (a + b u + x^2 + x u), v' = -c v,
w' = -c K w: Hopf curve a = -b^2 (b > 0) with kappa = omega^2 = 2 b c^2, vanishing at the BT point
a = b = 0; no converged zero-Hopf event there.
Pass: (a) one converged zh at a = b = 0 within 1e-8 and the curve a = -x^2 within 1e-8 on every
point; (b) no converged zh.
"""
import math

import numpy as np
from _acceptance import check, passed, start

start(928, "zero-Hopf is not BT whatever the spectator, unit or order; BT is not zero-Hopf")
from conatus.bifurcation import continue_codim2, ir_system, ode_problem  # noqa: E402
from conatus.continuation import ContinuationSettings  # noqa: E402


def system(K, c, rev, kind):
    names = {"x": "s_fold", "u": "re_osc", "v": "im_osc", "w": "spect"} if rev else \
        {k: k for k in "xuvw"}
    order = [names[k] for k in "xuvw"][::-1 if rev else 1]

    def rhs(q, p):
        x, u, v, w = (q[names[k]] for k in "xuvw")
        if kind == "zh":
            f = {"x": p["a"] + x ** 2 + u ** 2 + v ** 2, "u": (p["b"] + x + x ** 2) * u - v,
                 "v": u + (p["b"] + x + x ** 2) * v, "w": -K * w}
        else:
            f = {"x": u, "u": p["a"] + p["b"] * u + x ** 2 + x * u, "v": -v, "w": -K * w}
        out = [c * f[k] for k in "xuvw"]
        return out[::-1] if rev else out
    return ir_system(ode_problem(order, {"a": -.04, "b": -.24}, rhs), ["a", "b"]), order, names["x"]


runs = 0
for K in (1.0, 1e3, 1e4, 1e8):
    for c in (1.0, 1e-3, 1e-12):
        for rev in (False, True):
            ds, order, xname = system(K, c, rev, "zh")
            x0 = np.zeros(4)
            x0[order.index(xname)] = 0.2
            cfg = ContinuationSettings(ds=.03, ds_min=1e-9, ds_max=.05, tolerance=1e-11, max_points=20,
                                       dp_fd=None)
            cv = continue_codim2(ds, x0, "hopf", ("a", "b"), cfg, omega=c, tests=("zh",),
                                 bounds={"b": (-.5, .1)})
            ia, ib = cv.names["a"], cv.names["b"]
            xs = np.array([p.z[order.index(xname)] for p in cv.points])
            curve = float(np.max(np.abs(cv.column("a") + xs ** 2)))
            zh = [e for e in cv.events_of("zh") if e.converged]
            where = f"K = {K:g}, time unit {c:g}, reversed {rev}"
            check(curve <= 1e-8 and len(cv.points) > 8, f"{where}: curve error {curve:.1e} over "
                  f"{len(cv.points)} points, stop {cv.stop_reason}")
            check(len(zh) == 1 and abs(zh[0].point.z[ia]) <= 1e-8 and abs(zh[0].point.z[ib]) <= 1e-8,
                  f"{where}: events {[(e.kind, e.converged) for e in cv.events]}, rejected "
                  f"{[w for _, w in cv.rejected]}")
            runs += 1

for K in (1.0, 1e8):
    for c in (1.0, 1e-3):
        b0 = 0.3
        ds, order, xname = system(K, c, False, "bt")
        cfg = ContinuationSettings(ds=.02, ds_min=1e-9, ds_max=.05, tolerance=1e-11, max_points=40,
                                   dp_fd=None)
        cv = continue_codim2(ds, np.array([-b0, 0., 0., 0.]), "hopf", ("a", "b"), cfg,
                             par={"a": -b0 ** 2, "b": b0}, omega=c * math.sqrt(2 * b0), direction=-1.0,
                             bounds={"b": (-.2, .5)})
        zh = [e for e in cv.events_of("zh") if e.converged]
        check(not zh, f"BT normal form, K = {K:g}, time unit {c:g}: zero-Hopf reported at "
              f"{[float(e.point.z[cv.names['b']]) for e in zh]}")
        runs += 1
passed(f"{runs} Hopf curves: zero-Hopf at a = b = 0 for spectators 1 to 1e8, time units 1 to 1e-12 "
       "and reversed, renamed variables; no zero-Hopf at a BT point")
