"""F1230: the drift test kept a wrong mode whose eigenvalue fell on that of another unknown.

s u = u'' - A u, s v = v'' + c u on (-1, 1), Dirichlet. At N = 32 one coarse mode of u is 4 % off its
own eigenvalue; with A = -928.262 that wrong value lies on the resolved first eigenvalue of v, so the
finer spectrum has it: drift 1e-13, kept, no warning. The drift test compares eigenvalues only. Fix:
the kept modes are paired one to one with the finer eigenvalues, and a mode without one is marked
(drift_unconfirmed) and warned. Oracle: the
closed form -A - (n pi / 2)^2 of the eigenvalues of u, which has none near the mode's value. Control:
A = 0, every eigenvalue double, all right: no mark, no warning.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1230, "drift test: a mode kept on another mode's eigenvalue is marked and warned")
import conatus as cn  # noqa: E402

LAM = -(np.arange(1, 400) * np.pi / 2) ** 2


def solve(A, c):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A, c=c)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u))", "s*v = dz(dz(v)) + c*u")
    m.at("walls", u=0, v=0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = m.eigenvalues(N=32, drift=48, drift_tol=1e-6)
    return res, [str(w.message) for w in rec if "Correctness" in w.category.__name__]


one = cn.Model(cn.Box(z=cn.walls(-1, 1)))
one.scalar("u")
one.eigenvalue("s", growth="real")
one.equations("s*u = dz(dz(u))")
one.at("walls", u=0)
mu = np.sort(one.eigenvalues(N=32).values.real)[::-1]
err = np.array([np.abs(LAM - x).min() / abs(x) for x in mu])
k = int(np.flatnonzero(err > 1e-2)[0])
A = float(mu[k] - LAM[0])
for c in (0.0, 1.0):
    res, warned = solve(A, c)
    wrong = []
    for i in np.flatnonzero(np.abs(res.values - LAM[0]) < 1e-5 * abs(LAM[0])):
        q = res.mode(i)
        if np.abs(q["u"]).max() > 1e-2 * np.abs(q["v"]).max():     # a mode of u
            wrong.append(int(i))
    off = float(np.abs(LAM - A - LAM[0]).min())
    check(off > 1.0, f"the case is not the one described (nearest eigenvalue of u {off:.2g} away)")
    if not wrong:
        continue                                                 # removed: right as well
    mark = getattr(res, "drift_unconfirmed", None)
    check(bool(warned) and mark is not None and bool(mark[wrong].all()),
          f"c = {c:g}: a mode of u at s = {res.values[wrong[0]].real:.6g} is kept with drift "
          f"{res.drift[wrong[0]]:.0e}, no warning; the nearest eigenvalue of u is {off:.3g} away "
          f"({100 * err[k]:.1f} % of its size)")
res, warned = solve(0.0, 0.0)
check(not warned and not np.any(getattr(res, "drift_unconfirmed", False)),
      "control: double eigenvalues, all right, are warned")
passed(f"mode {100 * err[k]:.1f} % off its eigenvalue marked and warned; double eigenvalues silent")
