"""F1043: solve_dense's Newton refinement (0.5.2 candidate)
converged two QZ pairs onto one eigenvalue of the cluster 1e13 (1, 1 + 1e-9, 1 + 2e-9) at time unit
1e-12, lost 1 + 1e-9, reported residuals 9e-15 and 4e-13 and logged "3 eigenvalue(s) refined":
L = -diag(1, 2, 1e5 (1, 1 + d, 1 + 2d)) V, M = diag(1, 1, 1e-8, 1e-8, 1e-8) V. Fix: a refined value
that leaves the basin of its QZ value (moves more than half the distance to the nearest other
eigenvalue) or lands within its uncertainty of another eigenvalue is rejected; the QZ value is kept
with its residual, and the log says so.
Oracle: the diagonal factors (V mixes the columns only).
"""
import numpy as np
from _acceptance import check, passed, start

start(1043, "solve_dense refinement never merges two eigenvalues of a cluster")
from conatus.expert import solve_dense  # noqa: E402

rng = np.random.default_rng(3)
V = np.eye(5) + 0.2 * rng.standard_normal((5, 5))
for d in (1e-6, 1e-9):
    dd = np.array([1.0, 2.0, 1e5, 1e5 * (1 + d), 1e5 * (1 + 2 * d)])
    mm = np.array([1.0, 1.0, 1e-8, 1e-8, 1e-8])
    ex = (dd / mm)[2:]
    for t in (1e-12, 1.0, 1e12):
        r = solve_dense(t * (-np.diag(dd) @ V), np.diag(mm) @ V)
        o = np.argsort(r.values.real)
        fast, res = r.values[o].real[2:] / t, r.residuals[o][2:]
        near = [int(np.argmin(np.abs(ex - f))) for f in fast]
        # a duplicate is acceptable only when flagged: residuals above rounding and the log naming it
        flagged = any("rejected" in s for s in r.log) and res.max() > 1e-10
        silent_dup = len(set(near)) < 3 and not flagged
        conv_wrong = any(rr < 1e-13 and abs(f - ex[k]) > 0.25 * d * 1e13
                         for f, rr, k in zip(fast, res, near, strict=True))
        check(not silent_dup and not conv_wrong,
              f"d = {d:g}, t = {t:g}: (w - 1e13)/1e13 = {(fast - 1e13) / 1e13}, residuals {res}")
passed()
