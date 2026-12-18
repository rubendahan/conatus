"""F970 (hunt 6L DL1, 0.5.0): tr.steps() follows Dedalus's float clock, not stop_sim_time / dt.

Dedalus 3.0.5 adds dt to its float sim_time at each step and stops when sim_time >= stop_sim_time
(core/solvers.py, proceed). dt = 0.1 summed ten times is 0.9999999999999999, so Dedalus takes
11 steps to stop_sim_time = 1; 0.5.0 counted round(1 / 0.1) = 10 with complete=True (88 of 231
(dt, T) pairs off by one, the guide's example among them), and None when T / dt was not whole.
Oracle: the loop of Dedalus written out in plain Python below (checked against Dedalus itself in
tests/translate/check_hunt6l_dedalus.py). Control: dt = 1/8 (binary exact) gives T / dt.
"""
import warnings

from _acceptance import check, passed, start

start(970, "from_dedalus: number of steps on Dedalus's float clock")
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
"""


def dedalus_loop(dt, T, I=None):
    t, n = 0.0, 0
    while not (t >= T or (I is not None and n >= I)):
        t += dt
        n += 1
    return t, n


bad = []
cases = 0
for dt in (0.1, 0.05, 0.01, 2.5e-3, 1e-3, 0.125, 1 / 3, 0.2, 0.3, 0.7, 0.02):
    for T in (0.025, 0.1, 0.3, 0.5, 1, 1.5, 2, 3, 7, 10, 0.0105):
        for I in (None, 7):
            src = HEAD + f"solver.stop_sim_time = {T!r}\n" + (
                f"solver.stop_iteration = {I}\n" if I else "") + (
                f"while solver.proceed:\n    solver.step({dt!r})\n")
            tr = cn.from_dedalus(src)
            t, n = dedalus_loop(dt, T, I)
            cases += 1
            if not tr.complete or tr.steps() != n:
                bad.append((dt, T, I, tr.steps(), n))
check(not bad, f"{len(bad)} of {cases} cases off Dedalus's count, e.g. {bad[:4]}")
tr = cn.from_dedalus(HEAD + "solver.stop_sim_time = 1\nwhile solver.proceed:\n    solver.step(0.1)\n")
s = tr.ivp_solver()
s.run(tr.steps())
check(tr.steps() == 11 and abs(float(s.grid("u").mean()) - 1.1) < 1e-12,
      f"dt=0.1 to 1: {tr.steps()} steps, u = {float(s.grid('u').mean())}; Dedalus 11, u = 1.1")
check(cn.from_dedalus(HEAD + "solver.stop_sim_time = 1\nwhile solver.proceed:\n"
                             "    solver.step(0.125)\n").steps() == 8, "control dt = 1/8")
passed(f"{cases} (dt, stop_sim_time, stop_iteration) cases equal Dedalus's loop")
