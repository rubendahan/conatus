"""F1261: a function whose result changed was taken for the same data or the same function.

(a) plan.solve({q: f}) of q u = q, f given at discretization, its closure going from 2 to 4: the
matrix kept q = 2, the right-hand side took 4, u = 2 with a residual at rounding. Oracle: u = 1.
(b) K(s) u = K(s) with a user function K going from 2 to 4 between two plan.solve(): u = 2 as well.
(c) two callable objects that compare equal (__eq__), declared under one name in two models: the
second model ran the function of the first. Oracle: the decay exp(-K pi^2 t / 4) for K = 4.
"""
import numpy as np
from _acceptance import check, passed, start

start(1261, "a callable is compared by its values, a function by its identity")
import conatus as cn  # noqa: E402
from conatus.discretize import discretize  # noqa: E402

p = [2.0]


def f(z):
    return p[0] + 0 * z


m = cn.Model(cn.Box(z=cn.walls(0, 1)))
m.scalar("u")
m.given("q", f)
m.equations("q*u = q")
c = m.compile(8)
q = c.fields["q"]
plan = discretize(c.problem, ncc={q: f})
e2 = float(np.abs(np.asarray(plan.solve({q: f}).grid("u")) - 1).max())
p[0] = 4.0
e4 = float(np.abs(np.asarray(plan.solve({q: f}).grid("u")) - 1).max())
check(e2 < 1e-12, f"control: q = 2, error {e2:.2e}")
check(e4 < 1e-12, f"(a) q 2 -> 4: u off 1 by {e4:.2e}")


w = [2.0]
mk = cn.Model(cn.Box(z=cn.walls(0, 1)))
mk.scalar("u")
mk.given(s=lambda z: 1 + 0 * z)
mk.function("K", lambda x: w[0] * x)
mk.equations("K(s)*u = K(s)")
plan_k = mk.discretize(8)
k2 = float(np.abs(np.asarray(plan_k.solve().grid("u")) - 1).max())
w[0] = 4.0
k4 = float(np.abs(np.asarray(plan_k.solve().grid("u")) - 1).max())
check(k2 < 1e-12, f"control: K = 2, error {k2:.2e}")
check(k4 < 1e-12, f"(b) K 2 -> 4: u off 1 by {k4:.2e}")


class Gain:
    def __init__(self, a):
        self.a = a

    def __call__(self, x):
        return self.a * (1 + 0 * x)

    def __eq__(self, other):
        return isinstance(other, Gain)

    def __hash__(self):
        return 1


def decay(K):
    d = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="decay")
    d.scalar("u")
    d.given(s=lambda x: x)
    d.function("K", K)
    d.equations("dt(u) - dx(K(s)*dx(u)) = 0")
    d.at("walls", u=0)
    s = d.simulate(N=16, scheme="RK443", dt=1e-2)
    s.initial(u=lambda x: np.cos(np.pi * x / 2))
    s.run(until=0.1)
    return d, float(np.linalg.norm(np.asarray(s.grid("u"))))


one, four = Gain(1.0), Gain(4.0)
keep, a1 = decay(one)
_, a4 = decay(four)
exact = float(np.exp(-3 * np.pi ** 2 / 4 * 0.1))
check(abs(a4 / a1 / exact - 1) < 1e-4, f"(c) amplitude ratio {a4 / a1:.6f}, exact {exact:.6f}")
passed(f"(a) error {e4:.1e}; (b) error {k4:.1e}; (c) ratio {a4 / a1:.6f} (exact {exact:.6f})")
