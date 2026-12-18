"""F973 (hunt 6L DL4, 0.5.0): from_dedalus: a field or solver passed to a user module is not skipped.

`add_bump(u, x)` (from mytools import add_bump), `mytools.scale(u, 3)`, `set_mode(u)` writing
u['c'], `tweak(solver)` setting stop_iteration were skipped as output only, losing the change
(rel 0.70, 0.67, 1.20 against Dedalus 3.0.5; 20 steps against 5), while the same helper defined in
the script is refused. Contract: complete=False naming the line; calls of output modules (plots,
logs) and calls that pass no field stay skipped (control).
"""
import warnings

from _acceptance import check, passed, start

start(973, "from_dedalus: calls of user modules on fields or the solver are unsupported")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
HEAD = """import numpy as np
import dedalus.public as d3
import mytools
from mytools import add_bump
import matplotlib.pyplot as plt
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.RealFourier(xc, size=16, bounds=(0, 2*np.pi), dealias=1)
u = dist.Field(name='u', bases=xb)
x = dist.local_grid(xb)
u['g'] = np.sin(x)
problem = d3.IVP([u], namespace=locals())
problem.add_equation('dt(u) = 0')
solver = problem.build_solver(d3.RK222)
"""
LOOP = "solver.stop_iteration = 5\nwhile solver.proceed:\n    solver.step(1e-3)\n"
for call in ("add_bump(u, x)\n", "mytools.scale(u, 3)\n", "mytools.set_mode(u)\n",
             "mytools.tweak(solver)\n", "h = mytools.Helper()\nh.apply(u)\n",
             "mytools.fill(u['g'])\n"):
    tr = cn.from_dedalus(HEAD + call + LOOP)
    check(not tr.complete and tr.lines("unsupported"), f"{call!r}: complete={tr.complete}")
tr = cn.from_dedalus(HEAD + "plt.plot(x, np.copy(u['g']))\nmytools.banner('run')\n" + LOOP)
check(tr.complete, "control: plot and a call without a field must stay output")
passed("calls of user modules on fields / solver are unsupported; output calls skipped")
