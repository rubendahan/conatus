"""F1383: on a half line, a diffusion 1 + exp(-y) was taken for a polynomial and gave growing modes.

dt(q) = nu (mu q')' with mu > 0 and q = 0 or q' = 0 at the wall cannot grow. Its coefficients fall below the accepted
level at the resolutions below, but the polynomial that is left is wrong far from the wall. It must be refused, or have no growing
mode. Control: mu = 1 + y^2, a polynomial, is accepted.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start

start(1383, "a half line: a coefficient that is not a polynomial is refused")
import conatus as cn  # noqa: E402
from conatus.errors import DiscretizationError  # noqa: E402

bad = []
for name, mu in (("1 + exp(-y)", lambda y: 1 + np.exp(-y)), ("1 + exp(-y/2)", lambda y: 1 + np.exp(-y / 2)),
                 ("1 + y^2", lambda y: 1 + y**2)):
    for wall in ("q = 0", "dy(q) = 0"):
        for n in (32, 48, 64):
            m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)), nu=0.1)
            m.scalar("q")
            m.given(mu=mu)
            m.equations("dt(q) - nu*div(mu*grad(q)) = 0")
            m.at("wall", wall)
            try:
                g = m.simulate(n, scheme="RK222", dt=1e-3).plan.matrices()
            except DiscretizationError:
                verdict, wrong = "refused", "y^2" in name
            else:
                w = sl.eigvals(-g.L.toarray(), g.M.toarray())
                rate = w[np.isfinite(w) & (np.abs(w) < 1e13)].real.max()
                verdict, wrong = f"largest rate {rate:.3e}", rate > 1e-9
            print(f"{name}, {wall}, N = {n}: {verdict}")
            if wrong:
                bad.append(f"{name}, {wall}, N = {n}: {verdict}")
check(not bad, "; ".join(bad))
passed("18 rows")
