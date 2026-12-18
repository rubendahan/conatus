"""F812: the primitive-period check uses the reflection only when it is a symmetry.

Oracle (analytic): theta' = 1 + e cos(theta) on the unit circle (a zero spectator z), period
2 pi / sqrt(1 - e^2). R u(x) = -u(-x) maps theta to theta + pi; it commutes with the flow only at
e = 0. At e = 0.3 the half-map tangential multiplier is (1 - e)/(1 + e), so no relation through R
holds; earlier versions reported status repeated, primitive_reflect True and a multiplier-power
relation. e = 1e-6: still no symmetry. Control e = 0: two laps of R Phi_{T/2}, reported.
"""
import numpy as np
from _acceptance import check, passed, start

start(812, "primitive-period check: reflection only after validated equivariance")
import conatus as cn  # noqa: E402
from conatus.ecs import NewtonKrylovHookstep, find_relative_periodic_orbit  # noqa: E402

for e, repeated in ((0.0, True), (0.3, False), (1e-6, False)):
    T = 2 * np.pi / np.sqrt(1 - e * e)
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), e=e)
    for name in ("z", "u", "v"):
        m.scalar(name)
    m.equations("dt(z)=0", "dt(u)-dx(dx(u))=-v*(1+e*u)+u*(1-u*u-v*v)",
                "dt(v)-dx(dx(v))=u*(1+e*u)+v*(1-u*u-v*v)")
    sim = m.simulate(N=8, scheme="RK443", dt=0.01)
    sim.initial(z=0, u=1, v=0)
    sol = find_relative_periodic_orbit(sim, sim.solver.X.copy(), T, 0.0,
                                       NewtonKrylovHookstep(tol=1e-8, max_iterations=20),
                                       steps=3840, reflect=False)
    refl = sol.params.get("primitive_reflect", False)
    check((sol.status == "repeated") == repeated and refl == repeated,
          f"e = {e}: status {sol.status}, primitive_reflect {refl}")
    if not repeated:
        check(not any("powers" in n for n in sol.notes), f"e = {e}: multiplier-power relation stated")
passed("reflected return published at e = 0 only; no power relation without a validated symmetry")
