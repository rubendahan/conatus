"""F1181: a front 1e-2 off passed the run-time resolution check without a word.

The check compared one coefficient, the largest of the last 10 %, with the variation (RUN_TAIL_TOL =
1e-3). The omitted coefficients of a thin layer add up: 10 to 120 times that tail on a shell wall layer.
Here the viscous front u = -tanh(z / 0.01) of u_t + u u_z = 0.005 u_zz on N = 288 Chebyshev coefficients:
tail about 7.5e-4, error above 3e-3 between the nodes, silent. Now the wall tail (what the last
coefficients can add up to) warns. Oracle: the exact front. Control: N = 768 is resolved and silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start
from numpy.polynomial import chebyshev as Ch

start(1181, "the run-time check sees a layer whose last coefficients add up")
import conatus as cn  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402

NU = 0.005


def run(N):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="front", nu=NU)
    m.scalar("u")
    m.equations("dt(u) - nu*dz(dz(u)) = -u*dz(u)")
    m.at("bottom", u=float(np.tanh(0.5 / NU)))
    m.at("top", u=-float(np.tanh(0.5 / NU)))
    s = m.simulate(N=N, scheme="RK443", dt=1e-4)
    s.initial(u=lambda z: -np.tanh(z / (2 * NU)), check=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.run(steps=20)
    z, g = np.ravel(s.coordinate("z")), np.ravel(np.asarray(s.grid("u")))
    c = np.linalg.solve(Ch.chebvander(z, z.size - 1), g)
    zf = np.cos(np.linspace(0, np.pi, 8001))
    err = float(np.abs(Ch.chebval(zf, c) + np.tanh(zf / (2 * NU))).max())
    return err, sum(issubclass(x.category, UnderResolvedWarning) for x in w)


err, said = run(288)
check(err > 3e-3, f"N = 288: the case is not under-resolved (error {err:.1e})")
check(said >= 1, f"N = 288: error {err:.1e}, no UnderResolvedWarning")
fine, quiet = run(768)
check(fine < 1e-4 and quiet == 0, f"N = 768: error {fine:.1e}, {quiet} warning(s)")
passed(f"N 288: error {err:.1e}, warned; N 768: {fine:.1e}, silent")
