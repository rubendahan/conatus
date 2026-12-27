"""F1152: data powers outside the reals and evaluator domains.

A native LBVP u'' = g**0.5 with g = z on (-1, 1) was solved into NaN with a RuntimeWarning only
(0.5.1, 0.5.2): the reference evaluator's power did not refuse non-finite values, as its pointwise
functions do. Fix: refused with a typed error. An expression evaluated on a domain without one of
its coordinates raised a bare AttributeError: now a typed refusal. Oracles: closed forms
(g = (1 + z)^2 gives u = z^3/6 + z^2/2 - z/6 - 1/2; the integral of 1 + z over (0, 2 pi) x (0, 1)
is 3 pi). An integer or Fraction parameter under a power in the expert layer (P**2 * f) is taken
as float first: an int P = 10**10 wrapped around in int64 (max |u| 92 % off, silent, 0.5.0 on),
and a Fraction crashed in the finiteness check. Oracle: u'' = P^2 on (-1, 1), u(+-1) = 0 gives
u = P^2 (x^2 - 1) / 2 at the grid points.
"""
from fractions import Fraction
import warnings

import numpy as np
from _acceptance import check, failed, passed, refused, start

start(1152, "a power of data outside the reals is refused, never solved into NaN")
import conatus as cn  # noqa: E402
from conatus.expert import CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, integ  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.ir import LBVP, Parameter, interp, lap, lift  # noqa: E402
from conatus.reference.evaluate import ReferenceEvaluator, evaluate  # noqa: E402


def lbvp(g):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)))
    m.scalar("u")
    m.given(g=g)
    m.equations("dz(dz(u)) = g**0.5")
    m.at("walls", u=0)
    return m.solve(N=16)


with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    no, out = refused(lbvp, lambda z: z)
if not no:
    u = np.asarray(out.grid("u"))
    failed(f"u'' = g**0.5 with g < 0 solved, finite values {int(np.isfinite(u).sum())} of {u.size}")
s = lbvp(lambda z: (1 + z) ** 2)
z = np.ravel(s.coordinate("z"))
err = float(np.max(np.abs(np.ravel(s.grid("u")) - (z ** 3 / 6 + z ** 2 / 2 - z / 6 - 0.5))))
check(err < 1e-12, f"control g = (1 + z)^2: error {err:.2e}")

cs = CartesianCoordinates("x", "z")
x, zc = cs.coords
bx = RealFourier(x, 8, (0, 2 * np.pi), dealias=1)
D = Domain(cs, [bx, Chebyshev(zc, 8, (0, 1), dealias=1)])
b = Field("b", D)
ev = ReferenceEvaluator(D)
data = np.broadcast_to(1 + ev.grid(zc), ev.shape_of(b)).copy()
v = float(np.ravel(evaluate(integ(b, (x, zc)), {b: data}))[0])
check(abs(v - 3 * np.pi) < 1e-12, f"control integral {v!r}, exact 3 pi")
no, out = refused(evaluate, integ(b, (x, zc)), {b: data}, None, Domain(cs, [bx]))
check(no, f"evaluation on a domain without z returned {out!r}")
# an exact parameter under a power, expert LBVP u'' = P**2 * f, f = 1
cs1 = CartesianCoordinates("x")
x1 = cs1["x"]
b1 = Chebyshev(x1, 16, (-1, 1), dealias=1)
D1 = Domain(cs1, [b1])
u1, f1 = Field("u", D1), Field("f", D1)
t1, t2 = Field("tau1", D1.without(x1)), Field("tau2", D1.without(x1))
for pv in (10 ** 10, Fraction(1, 3)):
    pb = LBVP([u1, t1, t2])
    pb.add_equation((lap(u1) + lift(t1, b1, -1) + lift(t2, b1, -2), Parameter("P", pv) ** 2 * f1))
    pb.add_equation((interp(u1, x1, "left"), 0))
    pb.add_equation((interp(u1, x1, "right"), 0))
    no, sol = refused(lambda pb=pb: discretize(pb).solve({f1: lambda X: 1 + 0 * X}))
    if no:
        failed(f"P = {pv!r}: refused instead of solved: {sol}")
    X1 = np.ravel(ReferenceEvaluator(D1).grid(x1))
    exact = float(pv) ** 2 * (X1 ** 2 - 1) / 2
    perr = float(np.max(np.abs(np.ravel(np.asarray(sol.grid("u"))) - exact)))
    check(perr <= 1e-10 * float(pv) ** 2, f"P = {pv!r}: u off P^2 (x^2 - 1)/2 by {perr:.3e} "
                                          f"(max |u| exact {float(np.max(np.abs(exact))):.6e})")
passed(f"refused; control error {err:.1e}")
