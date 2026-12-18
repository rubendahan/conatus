"""F934 (review of 0.5.0, continuation scales): continue_equilibria runs beside a decoupled mode of rate 1e20
and an exactly neutral one, instead of raising a bare LinAlgError.

0.5.0: with y0' = -1e20 y0 and y1' = 0 the bordered matrix is exactly singular (neutral y1), the
minimum-norm solve (lstsq) cut the arclength row of size 1 against the row of size 1e20 (its cutoff
is eps x size x the largest singular value), the tangent came out 0 and the branch-point test
raised "LinAlgError: Array must not contain infs or NaNs". The rows are now divided by their
largest entry before lstsq.

Oracle, closed form: x' = e (a x - x^2), a = 1e-5 p: the trivial branch x = 0 for every p (y0 = y1
= 0). Pass for e = 1, 1e6, 1e12: no exception, every point at x = y0 = y1 = 0, p reaches the bound
0.3 (the location of the branch point beside a 1e13-times faster spectator is a separate
check).
"""
import numpy as np
from _acceptance import check, passed, start

start(934, "equilibrium continuation beside a rate-1e20 mode and a neutral mode, no LinAlgError")
import conatus.expert as C  # noqa: E402
from conatus.bifurcation import continue_equilibria  # noqa: E402

runs = 0
for e in (1.0, 1e6, 1e12):
    def rhs(X, P, e=e):
        return [e * (1e-5 * P["p"] * X["x"] - X["x"] ** 2), e * -1e8 * X["y0"], e * 0.0 * X["y1"]]
    ds = C.ir_system(C.ode_problem(["x", "y0", "y1"], {"p": -0.3}, rhs), ["p"])
    cfg = C.ContinuationSettings(ds=0.07, ds_min=1e-9, ds_max=0.07, tolerance=1e-10, max_points=12)
    try:
        cv = continue_equilibria(ds, np.zeros(3), "p", cfg, marginal_tol=e * 1e-14, bounds=(-0.3, 0.3))
    except Exception as ex:  # noqa: BLE001 -- any exception is the finding
        check(False, f"e = {e:g}: {type(ex).__name__}: {ex}")
    off = max(float(np.abs(q.z[:3]).max()) for q in cv.points)
    check(off == 0.0 and cv.points[-1].z[-1] >= 0.3 - 1e-12,
          f"e = {e:g}: max|state| {off:.1e}, p up to {cv.points[-1].z[-1]:.3g}, stop {cv.stop_reason}")
    runs += 1
passed(f"{runs} branches to p = 0.3 for rates 1e8 to 1e20 beside a neutral mode")
