"""F1381: a flow towards the centre of a line, c*x*dx(q), had a false mode at rate 0.

dt(q) = nu q'' + c x q' on the whole line: the exact rates are -c, -2c, -3c, ... The library had a slowest rate of
-1e-5 at N = 64 (c = 0.5): a part of the start never decayed. Control: the outflow -c x q', where a rate near 0 is right (q = 1 is steady).
"""
import scipy.linalg as sl
from _acceptance import check, passed, start

start(1381, "a flow towards the centre of a line has no mode at rate 0")
import conatus as cn  # noqa: E402

C, bad = 0.5, []
for sign, want in (("-", -C), ("+", 0.0)):
    for n in (32, 64, 96):
        m = cn.Model(cn.Box(x=cn.line(scale=1.0)), nu=0.1, c=C)
        m.scalar("q")
        m.given(X=lambda x: x)
        m.equations(f"dt(q) - nu*lap(q) {sign} c*X*dx(q) = 0")
        g = m.simulate(n, scheme="RK222", dt=1e-3).plan.matrices()
        rate = sl.eigvals(-g.L.toarray(), g.M.toarray()).real.max()
        print(f"{sign} c x dx(q), N = {n}: slowest rate {rate:.6e} (expected {want})")
        if abs(rate - want) > 1e-2:
            bad.append(f"{sign}, N = {n}: {rate:.3e}")
check(not bad, "; ".join(bad))
passed("6 rows")
