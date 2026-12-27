"""F1201: problems.pipe_evp(k=0) raised a bare ZeroDivisionError.

The axial period was 2 pi / k. A mode with k = 0 does not depend on z: any period holds it. Oracle:
the k = 0 spectrum of pipe flow is s = -j^2/Re, j the zeros of J_m and J_(m+1) (scipy.special).
"""
import numpy as np
from _acceptance import check, failed, passed, refused, start
from scipy.special import jn_zeros

start(1201, "pipe_evp at k = 0 gives the Bessel decay rates")
from conatus import problems  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.solvers import eigenvalues  # noqa: E402


def leading(m, k):
    """The six least stable eigenvalues of the group (m, 0) of the recipe built with ``k``."""
    r = problems.pipe_evp(N=32, Re=1000.0, m=m, k=k)
    plan = discretize(r.problem, ncc=r.ncc)
    v = eigenvalues(plan, plan.group(m, 0.0)).values
    return v[np.argsort(-v.real)][:6]


worst = 0.0
for m in (0, 1, 2):
    ref = -np.sort(np.concatenate([jn_zeros(m, 6), jn_zeros(m + 1, 6)]))[:6] ** 2 / 1000.0
    control = float(np.max(np.abs(leading(m, 1.0) / ref - 1)))
    check(control < 1e-9, f"control, group ({m}, 0) of the k = 1 plan: relative error {control:.1e}")
    no, out = refused(leading, m, 0.0)
    if no:
        failed(f"m = {m}, k = 0: {type(out).__name__}: {out}")
    err = float(np.max(np.abs(out / ref - 1)))
    check(err < 1e-9, f"m = {m}, k = 0: relative error {err:.1e}")
    worst = max(worst, err)
passed(f"m = 0, 1, 2: relative error {worst:.1e}")
