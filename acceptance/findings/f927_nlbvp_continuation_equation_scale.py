"""F927 (GL9 sibling): the NLBVP continuation corrector measures every equation against
the size of its own terms.

0.5.0 (NLBVPContinuation) divided max|G| by one scale for all rows, max(|A x|, |b|, |p G_p|): an
unrelated equation v = 1e12 set it, so every predicted point of the Bratu branch was accepted as
corrected and the fold moved.

Oracle, closed form: u'' + lam e^u = 0 on [-1, 1], u(+-1) = 0, has the solutions
u = -2 ln(cosh(th x) / cosh th) with lam = 2 th^2 / cosh^2 th; the fold is at th tanh th = 1,
lam_c = 0.8784576797812... Cases: Bratu alone (control), with a decoupled v = 1e12 and v = 1e-12,
equations in both orders. Pass: one fold, at lam_c within 1e-8.
"""
import math

from _acceptance import check, passed, start
from scipy.optimize import brentq

start(927, "NLBVP continuation corrector equation by equation")
import conatus as cn  # noqa: E402
from conatus.expert import ContinuationSettings, NewtonSolver, NLBVPContinuation  # noqa: E402

th = brentq(lambda t: t * math.tanh(t) - 1.0, 0.5, 2.0)
lam_c = 2 * th ** 2 / math.cosh(th) ** 2
runs = 0
for V, rev in ((None, False), (1e12, False), (1e12, True), (1e-12, False)):
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="Bratu", lam=0.3)
    m.scalar("u")
    eqs = ["bratu: dx(dx(u)) + lam*exp(u) = 0"]
    if V is not None:
        m.scalar("v")
        eqs.append(f"spectator: v = {V!r}")
    m.equations(*(eqs[::-1] if rev else eqs))
    m.at("walls", u=0)
    pb = m.compile(48, dealias=1)
    newton = NewtonSolver(pb.problem, tol=1e-13, max_iterations=20, params={"lam": 0.3})
    guess = {pb.fields["u"]: lambda x: 0 * x}
    if V is not None:
        guess[pb.fields["v"]] = lambda x, V=V: V + 0 * x
    sol = newton.solve(guess)
    st = ContinuationSettings(ds=0.2, ds_min=1e-8, ds_max=0.6, adapt=1.5, fast_iterations=3,
                              tolerance=1e-12, max_newton=15, max_points=8, dp_fd=1e-6)
    br = NLBVPContinuation(newton, "lam", st).run(sol.coeffs, 0.3, +1, p_bounds=(0.3, 1.0))
    folds = [f.p for f in br.folds()]
    check(len(folds) == 1 and abs(folds[0] - lam_c) <= 1e-8,
          f"v = {V}, reversed {rev}: folds {folds}, oracle {lam_c:.13f}")
    runs += 1
passed(f"{runs} branches: Bratu fold at {lam_c:.10f} within 1e-8 with spectators 1e-12 and 1e12")
