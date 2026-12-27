"""F1380: a flow towards the wall of a half line, c*y*dy(q), had a growth rate of the order of N^2.

dt(q) = nu q'' + c y q', nu = 0.1, c = 0.5: the exact rates are -c, -3c, ... (dy(q) = 0 at the wall) and -2c, -4c, ...
(q = 0). The library had +36, +144, +571 at N = 16, 32, 64. Oracles: a closed form in time, and d/dt |q|^2 <= -c |q|^2, so
that no rate is above -c/2.
Written explicit(c*Z*dy(q)), the same term was wrong by up to 10 % on the half line and the line: Z = y was taken by its
series on functions that decay.
Control: the same equation without y.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start

start(1380, "a flow towards the wall of a half line has no growing mode")
import conatus as cn  # noqa: E402

NU, C = 0.1, 0.5


def exact(y, t, odd):
    u = 1 + 2 * NU * np.expm1(2 * C * t) / C
    return (y * u**-1.5 * np.exp(C * t) if odd else u**-0.5) * np.exp(-np.exp(2 * C * t) / u * y * y)


def start_of(odd):
    return lambda y: exact(y, 0.0, odd)


bad = []
for wall, odd in (("dy(q) = 0", False), ("q = 0", True)):
    for form in ("dt(q) - nu*lap(q) = 0", "dt(q) - nu*lap(q) - c*Z*dy(q) = 0", "dt(q) - nu*lap(q) = explicit(c*Z*dy(q))"):
        for n in (32, 64):
            m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.25)), **({"nu": NU} | ({"c": C} if "c*" in form else {})))
            m.scalar("q")
            if "Z" in form:
                m.given(Z=lambda y: y)
            m.equations(form)
            m.at("wall", wall)
            s = m.simulate(n, scheme="RK222", dt=1e-3)
            g = s.plan.matrices()
            w = sl.eigvals(-g.L.toarray(), g.M.toarray())
            rate = w[np.isfinite(w) & (np.abs(w) < 1e10)].real.max()
            line = f"{form}, {wall}, N = {n}: largest rate of the implicit part {rate:.3e}"
            if "- c*Z" in form and rate > -C / 2 or rate > 1e-9:
                bad.append(line)
            if "Z" in form:
                s.initial(q=start_of(odd), check=False)
                try:
                    s.run(steps=3000)
                    error = float(np.abs(np.ravel(s.grid("q")) - exact(np.ravel(s.coordinate("y")), s.t, odd)).max())
                except Exception as err:  # noqa: BLE001 -- no longer finite: the finding
                    error = float("inf")
                    print(type(err).__name__)
                line += f", error after 3000 steps {error:.1e}"
                if not error < (1e-3 if n == 32 else 1e-5):
                    bad.append(line)
            print(line)
check(not bad, "; ".join(bad))
passed("12 rows")
