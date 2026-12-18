"""F926 (GPT review of 0.5.0, GL9): Newton's convergence test measures every equation against the
size of its own terms; an unrelated large variable never makes an unsolved equation "converged".

0.5.0 divided the residual of the whole system by one scale (NewtonSolver: the largest |A x| or |b|
over all rows; PeriodicNewtonSolver: ||J||_inf ||x||_inf). With an unrelated v = 1e12 the scale was
1e12, so u = 1 was returned as a converged root of u^2 = 2 after 0 iterations (GL9), and a field
with error 0.9 was returned converged by the all-Fourier solver (GL9b).

Oracles, closed form: u^2 = 2 has the root sqrt(2) from u0 = 1 (Newton converges to the positive
root); u + u^3 = f with f = q + q^3, q = 0.2 + 0.1 cos x, has the unique real solution q (u + u^3 is
strictly increasing). Sweep: v = 1e-12 to 1e12, equation multipliers 1e-8 to 1e8, both orders of
variables and equations. Pass: every solve converged, root within 1e-8 (field within 1e-8).
"""
import math

import numpy as np
from _acceptance import check, passed, start

start(926, "Newton convergence equation by equation: no unrelated variable masks an unsolved one")
import conatus.expert as X  # noqa: E402
from conatus.solvers.periodic import PeriodicNewtonSolver  # noqa: E402

runs = 0
for amp in (1e-12, 1e-6, 1.0, 1e6, 1e12):
    for mult in (1.0, 1e-8, 1e8):
        for rev in (False, True):
            cs = X.CartesianCoordinates("x")
            dom = X.Domain(cs, [])
            u, v = X.Field("u", dom), X.Field("v", dom)
            pb = X.NLBVP([v, u] if rev else [u, v], name="root and constant")
            eqs = [(mult * u * u, 2.0 * mult), (v, amp)]
            for e in (eqs[::-1] if rev else eqs):
                pb.add_equation(e)
            r = X.NewtonSolver(pb, tol=1e-10).solve({u: lambda x: 1.0 + 0 * x, v: lambda x, a=amp: a + 0 * x},
                                                     require_convergence=False)
            val = r.value("u")
            where = f"NewtonSolver v = {amp:g}, multiplier {mult:g}, reversed {rev}"
            check(r.converged, f"{where}: not converged\n{r.explain()}")
            check(abs(val - math.sqrt(2)) <= 1e-8, f"{where}: u = {val!r}, converged, oracle sqrt(2)\n"
                  f"{r.explain()}")
            runs += 1

q = lambda x: 0.2 + 0.1 * np.cos(x)  # noqa: E731
xx = 2 * np.pi * np.arange(16) / 16
for amp in (1e-12, 1.0, 1e6, 1e12):
    for mult in (1.0, 1e-8, 1e8):
        cs = X.CartesianCoordinates("x")
        dom = X.Domain(cs, [X.RealFourier(cs["x"], 16, (0, 2 * np.pi), dealias=2)])
        u, f = X.Field("u", dom), X.Field("f", dom)
        v = X.Field("v", dom.without(cs["x"]))
        pb = X.NLBVP([u, v], name="forced root and constant")
        pb.add_equation((mult * (u + u * u * u), mult * f))
        pb.add_equation((v, amp))
        sv = PeriodicNewtonSolver(pb, tol=1e-10, ncc={f: lambda x: q(x) + q(x) ** 3})
        r = sv.solve({u: lambda x: 1 + 0 * x, v: amp}, require_convergence=False)
        err = float(np.max(abs(r.grid("u") - q(xx))))
        where = f"PeriodicNewtonSolver v = {amp:g}, multiplier {mult:g}"
        check(r.converged and err <= 1e-8, f"{where}: converged {r.converged}, field error {err:.2e}\n"
              f"{r.explain()}")
        runs += 1
passed(f"{runs} solves: roots within 1e-8 for unrelated variables 1e-12 to 1e12, equation multipliers "
       "1e-8 to 1e8 and both orders")
