"""F1420: on a half line, w = lap(q) as a second unknown gave growing modes that the same equation in one line has not.

dt(q) = nu ((0.1 + y^2) q'' + 12 q'), q = 0 at the wall, nu = 0.1. No solution grows (maximum principle). The library had the rates
+3.6 and +3.8 at N = 16 and 32 with w, and lost the run. Oracle: the one equation, its rates and its solution after 12000 steps.
Control: the one equation itself.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start

start(1420, "a laplacian as second unknown on a half line has no growing mode")
import conatus as cn  # noqa: E402

FORMS = {"one equation": ["dt(q) - nu*(0.1 + Y**2)*lap(q) - nu*12*dy(q) = 0"],
         "two equations": ["dt(q) - nu*(0.1 + Y**2)*w - nu*12*dy(q) = 0", "w - lap(q) = 0"]}
bad = []
for n in (16, 32):
    found = {}
    for form, equations in FORMS.items():
        m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)), nu=0.1)
        for name in "qw"[:len(equations)]:
            m.scalar(name)
        m.given(Y=lambda y: y)
        m.equations(*equations)
        m.at("wall", "q = 0")
        s = m.simulate(n, scheme="RK222", dt=1e-3)
        g = s.plan.matrices()
        w = sl.eigvals(-g.L.toarray(), g.M.toarray())
        rate = w[np.isfinite(w) & (np.abs(w) < 1e10)].real.max()
        s.initial(q=lambda y: y * np.exp(-y**2), check=False)
        try:
            s.run(steps=12000)
            q = np.ravel(s.grid("q"))
        except Exception as err:  # noqa: BLE001 -- no longer finite: the finding
            print(type(err).__name__)
            q = np.full(n, np.inf)
        found[form] = q
        print(f"N = {n}, {form}: largest rate {rate:.3e}, max|q| after 12000 steps {np.abs(q).max():.1e}")
        if rate > 0 or not np.abs(q).max() < 1:
            bad.append(f"{form}, N = {n}: rate {rate:.2e}")
    if not np.abs(found["two equations"] - found["one equation"]).max() < 1e-8:
        bad.append(f"N = {n}: the two writings differ")
check(not bad, "; ".join(bad))
passed("4 rows")
