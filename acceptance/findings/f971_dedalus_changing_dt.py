"""F971 (hunt 6L DL2, 0.5.0): a dt that changes inside or between time loops is not complete.

0.5.0 read the dt of the loop once and ran solver.run(n) with it, complete=True, for
`timestep *= 1.1` in the loop, `timestep = min(max_dt, 1.5*timestep)`, a dt halved under an if,
steps in if/else branches, two loops with dt and dt/2, a small step before the loop (errors up to
1.6e-2 against Dedalus 3.0.5). Contract: such a script is complete=False with the line named;
loops with one fixed dt (same dt in two loops, dt set at the top of the body, two equal steps per
pass) stay complete and take Dedalus's number of steps (oracle: Dedalus's loop in Python).
"""
import warnings

from _acceptance import check, passed, start

start(971, "from_dedalus: a changing time step is reported, a fixed one reproduced")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
HEAD = """import numpy as np
import dedalus.public as d3
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.RealFourier(xc, size=16, bounds=(0, 2*np.pi), dealias=1)
u = dist.Field(name='u', bases=xb)
u['g'] = 0
problem = d3.IVP([u], namespace=locals())
problem.add_equation('dt(u) = 1')
solver = problem.build_solver(d3.RK222)
timestep = 1e-3
"""
LOOP = "while solver.proceed:\n    solver.step(timestep)\n"
VARYING = {
    "dt *= 1.1": "solver.stop_iteration = 20\nwhile solver.proceed:\n    solver.step(timestep)\n"
                 "    timestep *= 1.1\n",
    "min()": "solver.stop_iteration = 20\nwhile solver.proceed:\n"
             "    timestep = min(2e-3, 1.5*timestep)\n    solver.step(timestep)\n",
    "halved under if": "solver.stop_sim_time = 0.02\nwhile solver.proceed:\n"
                       "    solver.step(timestep)\n    if solver.iteration == 10:\n"
                       "        timestep = timestep/2\n",
    "branches": "solver.stop_iteration = 20\nwhile solver.proceed:\n"
                "    if solver.iteration < 10:\n        solver.step(timestep)\n    else:\n"
                "        solver.step(2*timestep)\n",
    "two loops dt, dt/2": "solver.stop_sim_time = 0.01\n" + LOOP + "solver.stop_sim_time = 0.02\n"
                          "while solver.proceed:\n    solver.step(timestep/2)\n",
    "first small step": "solver.stop_iteration = 20\nsolver.step(1e-5)\n" + LOOP,
    "dt list": "dts = [1e-3]*10 + [2e-3]*10\nsolver.stop_iteration = 20\n"
               "while solver.proceed:\n    solver.step(dts[solver.iteration])\n",
    "name rebound in loop 1, read by loop 2": "solver.stop_iteration = 5\n"
               "while solver.proceed:\n    solver.step(timestep)\n    timestep *= 2\n"
               "solver.stop_iteration = 10\n" + LOOP,
}
for name, loop in VARYING.items():
    tr = cn.from_dedalus(HEAD + loop)
    bad = tr.lines("unsupported")
    check(not tr.complete and bad and all(r.lineno > 0 for r in bad),
          f"{name}: complete={tr.complete}, unsupported lines {[r.lineno for r in bad]}")
# controls (Dedalus's loop by hand): same dt twice -> 0.02 in 20 steps; dt set in the body;
# two steps per pass with stop_iteration 21 -> 22 steps
for loop, n in (("solver.stop_sim_time = 0.01\n" + LOOP + "solver.stop_sim_time = 0.02\n" + LOOP, 20),
                ("solver.stop_iteration = 20\nwhile solver.proceed:\n    timestep = 2e-3\n"
                 "    solver.step(timestep)\n", 20),
                ("solver.stop_iteration = 21\nwhile solver.proceed:\n    solver.step(timestep)\n"
                 "    solver.step(timestep)\n", 22)):
    tr = cn.from_dedalus(HEAD + loop)
    check(tr.complete and tr.steps() == n, f"control: complete={tr.complete} steps={tr.steps()} != {n}")
passed(f"{len(VARYING)} changing-dt loops reported, 3 fixed-dt controls reproduced")
