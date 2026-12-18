"""F977 (hunt 6L DL8, 0.5.0): two IVPs in sequence on the same field are not one.

0.5.0 translated the second problem alone ("approximated: the last one is returned"), starting
from the initial data instead of the state the first stage left (170 % off). Contract:
unsupported (complete=False) naming the second solver. Control: one IVP stays complete.
"""
import warnings

from _acceptance import check, passed, start

start(977, "from_dedalus: a second IVP stage after a run is unsupported")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
SRC = """import numpy as np
import dedalus.public as d3
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.RealFourier(xc, size=16, bounds=(0, 2*np.pi), dealias=1)
u = dist.Field(name='u', bases=xb)
x = dist.local_grid(xb)
u['g'] = np.sin(x)
problem = d3.IVP([u], namespace=locals())
problem.add_equation('dt(u) = 1')
solver = problem.build_solver(d3.RK222)
solver.stop_iteration = 5
while solver.proceed:
    solver.step(0.1)
"""
STAGE2 = """problem2 = d3.IVP([u], namespace=locals())
problem2.add_equation('dt(u) + u = 0')
solver2 = problem2.build_solver(d3.RK222)
solver2.stop_iteration = 5
while solver2.proceed:
    solver2.step(0.1)
"""
check(cn.from_dedalus(SRC).complete, "control: one stage")
tr = cn.from_dedalus(SRC + STAGE2)
check(not tr.complete and any("second solver" in r.note for r in tr.lines("unsupported")),
      f"two stages: complete={tr.complete}")
passed("a second IVP stage is unsupported")
