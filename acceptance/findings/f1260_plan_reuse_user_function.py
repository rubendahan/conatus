"""F1260: two simulate() of one model reused the operators of a user function that had changed.

u_t = (K(s) u_x)_x on (-1, 1), u(+-1) = 0, u = cos(pi x / 2) at t = 0, K from m.function with a
closure: K = 1, then K = 4. The second run kept the matrices of K = 1 (max u 0.781 instead of
0.373 at t = 0.1), without a message. Fix: the operators are reused only when every coefficient
evaluates to the same bits. Oracles: the decay exp(-K pi^2 t / 4); a model built from scratch.
The control checks that an unchanged function is still reused.
"""
import numpy as np
from _acceptance import check, passed, start

start(1260, "operators are not reused when a user function returns new values")
import conatus as cn  # noqa: E402


def model(K):
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="decay")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", K)
    m.equations("dt(u) - dx(K(s)*dx(u)) = 0")
    m.at("walls", u=0)
    return m


def run(m):
    s = m.simulate(N=16, scheme="RK443", dt=1e-2)
    s.initial(u=lambda x: np.cos(np.pi * x / 2))
    s.run(until=0.1)
    return np.array(s.grid("u")), s.explain()


p = [1.0]
m = model(lambda x: p[0] * (1 + 0 * x))
u1, _ = run(m)
again, text = run(m)
p[0] = 4.0
u4, _ = run(m)
fresh, _ = run(model(lambda x: 4.0 * (1 + 0 * x)))
ratio = float(np.linalg.norm(u4) / np.linalg.norm(u1))
exact = float(np.exp(-3 * np.pi ** 2 / 4 * 0.1))
check(abs(ratio / exact - 1) < 1e-4, f"K 1 -> 4: amplitude ratio {ratio:.6f}, exact {exact:.6f}")
check(np.array_equal(u4, fresh), "K 1 -> 4: not the run of a model built with K = 4")
check("operators reused" in text and np.array_equal(u1, again), "an unchanged function is not reused")
passed(f"ratio {ratio:.6f} (exact {exact:.6f}); reuse kept for an unchanged function")
