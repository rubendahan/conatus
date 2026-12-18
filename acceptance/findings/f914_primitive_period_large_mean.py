"""F914 (open since 0.3.1): an orbit about a large mean state is not read as repeated.

The 1-D ECS primitive-period check divided the aligned distance between the states at T/k and 0
by the norm of the state. With a mean of 1e9 and a solve accurate to 1e-10 relative, one lap of an
orbit of excursion 1 read as eight laps. Oracle: states written in closed form on the Fourier grid
(one lap of a period-T orbit; two laps of a period-T/2 orbit); the mean only moves the origin.
"""
from types import SimpleNamespace

import numpy as np
from _acceptance import check, passed, start

start(914, "the ECS primitive-period check does not depend on the mean of the state")
from conatus.ecs import FourierOps, ks_solver  # noqa: E402
from conatus.ecs.solutions import ECSSolution, _guard_multiple  # noqa: E402

L, N, NS = 22.0, 32, 16
k1 = 2 * np.pi / L


def run(mean, laps, residual):
    s = ks_solver(L=L, N=N, dealias=1.5, scheme="RK443", timestep=0.01)
    u = s.system.variables[0]
    states = []
    for j in range(NS + 1):
        th = 2 * np.pi * laps * j / NS
        s.set_state({u: lambda x, th=th: mean + np.cos(k1 * x) * np.cos(th)
                     + 0.6 * np.sin(2 * k1 * x) * np.sin(th) + 0.3 * np.cos(3 * k1 * x)})
        states.append(np.array(s.X))
    orb = SimpleNamespace(ops=FourierOps(s), nsteps=NS, reflect=True,
                          flow=lambda T: SimpleNamespace(trajectory=lambda X: states))
    sol = ECSSolution("relative_periodic_orbit", states[0], {"T": 10.0, "nsteps": NS}, residual,
                      SimpleNamespace(relative_residual=residual, iterations=3), 0.0)
    return _guard_multiple(sol, orb)


for mean in (0.0, 1e9, -1e9):
    for res in (1e-15, 1e-10):
        sol = run(mean, 1, res)
        check(sol.status != "repeated", f"one lap, mean {mean:g}, residual {res:g}: {sol.params}")
sol = run(1e9, 1, 1e-10)
check(any("NOT JUDGED" in n for n in sol.notes), "accuracy above the excursion: not said")
for mean in (0.0, 1e9):
    sol = run(mean, 2, 1e-15)
    check(sol.status == "repeated" and sol.params.get("repetitions") == 2,
          f"two laps, mean {mean:g}: {sol.status} {sol.params}")
passed("one lap never repeated at means 0 and +-1e9; two laps found; unresolved case said")
