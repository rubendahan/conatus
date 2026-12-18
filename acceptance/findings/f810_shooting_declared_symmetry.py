"""F810: ShootingRPO validates the declared symmetry and checks the full closure after Newton.

Oracle (analytic): r' = r(1 - r^2), theta' = 1, w' = q f(v). The limit cycle r = 1 has period
2 pi; under the declared w -> -w the fixed subspace is w = 0, kept by the flow only when q f = 0.
Earlier versions returned q = 1 (f = 1) as a converged orbit with residual 1e-15 and full closure
6.28. f = 1: refused before Newton. f = v^8: invisible on the probes, but w drifts by
2 pi x 35/128 over the orbit: refused by the full-closure check. Control: q = 0 converges, T = 2 pi,
projected and full residuals both small.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(810, "ShootingRPO refuses an invalid declared symmetry and checks the full closure")
import conatus as cn  # noqa: E402
from conatus.ecs import NewtonKrylovHookstep  # noqa: E402
from conatus.ecs.shooting import ShootingRPO  # noqa: E402
from conatus.ecs.subspace import DiagonalSymmetry, DiagonalSymmetryGroup  # noqa: E402
from conatus.errors import ExperimentalWarning, NewtonNotConverged, SymmetryError  # noqa: E402

warnings.filterwarnings("ignore", category=ExperimentalWarning)


def problem(rhs_w):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)))
    for name in ("u", "v", "w"):
        m.scalar(name)
    m.equations("dt(u)-dx(dx(u))=-v+u*(1-u*u-v*v)", "dt(v)-dx(dx(v))=u+v*(1-u*u-v*v)", f"dt(w)={rhs_w}")
    sim = m.simulate(N=8, scheme="RK443", dt=0.01)
    sim.initial(u=1, v=0, w=0)
    s = sim.solver
    g = DiagonalSymmetryGroup(s, [DiagonalSymmetry("flip_w", {}, {"u": 1, "v": 1, "w": -1})])
    return s, lambda: ShootingRPO(s, g, shifts=[], nsteps=120, dT_rel=1e-5, cache_stages=True)


def newton():
    return NewtonKrylovHookstep(tol=1e-10, max_iterations=20)


s, make = problem("1")
try:
    make()
    check(False, "w' = 1 under w -> -w accepted")
except SymmetryError:
    pass
s, make = problem("v*v*v*v*v*v*v*v")
p = make()
try:
    z = p.solve(s.X.copy(), 2 * np.pi, {}, newton())
    check(False, f"w' = v^8: returned {z.status}, full closure {np.linalg.norm(p.phi(z.X, z.T) - z.X):.2e}")
except NewtonNotConverged as e:
    check("full closure" in str(e), f"refused for another reason: {e}")
s, make = problem("0")
p = make()
z = p.solve(s.X.copy(), 2 * np.pi, {}, newton())
closure = float(np.linalg.norm(p.phi(z.X, z.T) - z.X))
check(z.status == "converged" and z.kind == "relative_periodic_orbit" and abs(z.T - 2 * np.pi) < 1e-4
      and z.residual < 1e-9 and z.residual_full < 1e-9 and closure < 1e-8,
      f"control: {z.status} {z.kind} T {z.T} residuals {z.residual:.1e} / {z.residual_full:.1e}, closure {closure:.1e}")
passed("invalid symmetry refused before Newton, hidden drift refused by the full-closure check, control converged")
