"""F1382: on a half line, a condition with a coefficient and a constant wind had growing modes.

(a) dt(q) + nu q'''' = 0, q = 0 and (1 + y^2) dy(q) = 0 at y = 0, the clamped problem: |q|^2 cannot grow, the library had
+28 at N = 8 and +1.1e4 at N = 32. (b) dt(q) = nu q'' + c q', q = 0, scale 2: |q|^2 cannot grow either, the library had a
growing mode while the layer nu / c is not resolved.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start

start(1382, "a half line: a coefficient in a condition, and a constant wind")
import conatus as cn  # noqa: E402

bad = []
for name, scale, nu, eq, walls in (
        ("clamped", 1.0, 0.1, "dt(q) + nu*lap(lap(q)) = 0", ("q = 0", "(1 + Y**2)*dy(q) = 0")),
        ("wind", 2.0, 0.1, "dt(q) - nu*lap(q) - 2*dy(q) = 0", ("q = 0",))):
    for n in (8, 16, 32):
        m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=scale)), nu=nu)
        m.scalar("q")
        if name == "clamped":
            m.given(Y=lambda y: y)
        m.equations(eq)
        m.at("wall", *walls)
        g = m.simulate(n, scheme="RK222", dt=1e-3).plan.matrices()
        w = sl.eigvals(-g.L.toarray(), g.M.toarray())
        rate = w[np.isfinite(w) & (np.abs(w) < 1e10)].real.max()
        print(f"{name}, N = {n}: largest rate {rate:.3e}")
        if rate > 1e-9:
            bad.append(f"{name}, N = {n}: {rate:.3e}")
check(not bad, "; ".join(bad))
passed("6 rows")
