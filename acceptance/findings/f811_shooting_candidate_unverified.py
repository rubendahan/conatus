"""F811: ShootingRPO.result() of an unsolved candidate is not labelled a converged orbit.

Oracle (analytic): on the unit-circle oscillator the candidate T = 1 has closure |e^i - 1| =
2 sin(1/2) = 0.959 relative; earlier versions returned status converged, kind
relative_periodic_orbit. Control: solve() from the same state at T = 2 pi converges.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(811, "ShootingRPO candidate inspection returns an unverified candidate")
import conatus as cn  # noqa: E402
from conatus.ecs import NewtonKrylovHookstep  # noqa: E402
from conatus.ecs.shooting import ShootingRPO  # noqa: E402
from conatus.ecs.subspace import DiagonalSymmetry, DiagonalSymmetryGroup  # noqa: E402
from conatus.errors import ExperimentalWarning  # noqa: E402

warnings.filterwarnings("ignore", category=ExperimentalWarning)
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)))
for name in ("u", "v"):
    m.scalar(name)
m.equations("dt(u)-dx(dx(u))=-v+u*(1-u*u-v*v)", "dt(v)-dx(dx(v))=u+v*(1-u*u-v*v)")
sim = m.simulate(N=8, scheme="RK443", dt=0.01)
sim.initial(u=1, v=0)
s = sim.solver
g = DiagonalSymmetryGroup(s, [DiagonalSymmetry("identity", {}, {"u": 1, "v": 1})])
p = ShootingRPO(s, g, shifts=[], nsteps=120, dT_rel=1e-5, cache_stages=True)
c = p.result(s.X.copy(), 1.0, {})
check(c.status == "unverified" and c.kind == "candidate" and abs(c.residual - 2 * np.sin(0.5)) < 1e-6,
      f"candidate: status {c.status}, kind {c.kind}, residual {c.residual:.4f}")
z = p.solve(s.X.copy(), 2 * np.pi, {}, NewtonKrylovHookstep(tol=1e-10, max_iterations=20))
check(z.status == "converged" and z.kind == "relative_periodic_orbit", f"control: {z.status} {z.kind}")
passed("candidate unverified (residual 2 sin(1/2)); solved orbit converged")
