"""F933 (review of 0.5.0, continuation scales): the Krylov continuation corrector (KrylovArclength) measures G and
the arclength row against the size of their own terms, so a branch is corrected in every unit.

0.5.0 divided ‖R‖ by max(1, ‖x_pred‖) x min(1, rate of G): for a state of size 1e-6 and a slow G
(time unit 1e-9) the test became absolute and the secant predictor was accepted uncorrected.

Oracle, closed form: G = c (x1^2 / k^2 - p, x2 / k - 1): branch x1 = k sqrt(p), x2 = k.
Pass for (k, c) = (1, 1), (1e-6, 1e-9), (1e-10, 1), (1, 1e-12), (1e6, 1): every point within 1e-8
relative of the branch, p reaches 2.
"""
import math

import numpy as np
from _acceptance import check, passed, start

start(933, "Krylov continuation corrector relative per block")
from conatus.continuation.krylov import KrylovArclength, KrylovContinuationSettings  # noqa: E402
from conatus.ecs.newton import NewtonKrylovHookstep  # noqa: E402

runs = 0
for k, c in ((1.0, 1.0), (1e-6, 1e-9), (1e-10, 1.0), (1.0, 1e-12), (1e6, 1.0)):
    def G(x, p, k=k, c=c):
        return c * np.array([x[0] ** 2 / k ** 2 - p, x[1] / k - 1.0])

    def Jv(x, v, p, k=k, c=c):
        return c * np.array([2 * x[0] * v[0] / k ** 2, v[1] / k])

    def Gp(x, p, c=c):
        return c * np.array([-1.0, 0.0])
    st = KrylovContinuationSettings(ds=0.05 * k, ds_min=1e-8 * k, ds_max=0.2 * k, max_points=30, p_weight=k)
    ka = KrylovArclength(G, Jv, Gp, st, NewtonKrylovHookstep(tol=1e-10, max_iterations=20, radii="relative"),
                         report=lambda x, p: 0.0)
    pts = ka.run(np.array([k, k]), 1.0, np.array([k * math.sqrt(1.05), k]), 1.05, p_bounds=(0.5, 2.0))
    err = max(abs(q.x[0] / (k * math.sqrt(q.p)) - 1) for q in pts)
    check(err <= 1e-8 and pts[-1].p >= 2.0, f"k = {k:g}, c = {c:g}: branch error {err:.1e}, p up to "
          f"{pts[-1].p:.3g}, stop {ka.stop_reason}")
    runs += 1
passed(f"{runs} branches within 1e-8 for state units 1e-10 to 1e6 and rates 1e-12 to 1")
