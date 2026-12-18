"""F972 (hunt 6L DL3, 0.5.0): from_dedalus: a stop rule or dt from an ignored module is not dropped.

`solver.stop_sim_time = args.tend` (argparse), through a name, or from os.environ, was recorded
"skipped (output only)": with a stop_iteration cap of 1000, Dedalus ran 10 steps and the
translation 1000, complete=True; `stop_iteration = args.n` alone gave complete=True and
steps() None. Contract: complete=False naming the line. Control: np.pi/300 is translated.
"""
import warnings

from _acceptance import check, passed, start

start(972, "from_dedalus: stop rules from argparse / os.environ are unsupported, not skipped")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
HEAD = """import numpy as np
import argparse, os
import dedalus.public as d3
parser = argparse.ArgumentParser()
parser.add_argument('--tend', type=float, default=0.01)
args = parser.parse_args()
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.RealFourier(xc, size=16, bounds=(0, 2*np.pi), dealias=1)
u = dist.Field(name='u', bases=xb)
problem = d3.IVP([u], namespace=locals())
problem.add_equation('dt(u) = 1')
solver = problem.build_solver(d3.RK222)
"""
LOOP = "while solver.proceed:\n    solver.step(1e-3)\n"
for stop in ("solver.stop_sim_time = args.tend\nsolver.stop_iteration = 1000\n",
             "tend = args.tend\nsolver.stop_sim_time = tend\nsolver.stop_iteration = 1000\n",
             "solver.stop_iteration = int(args.tend*1000)\n",
             "solver.stop_sim_time = float(os.environ['TEND'])\nsolver.stop_iteration = 1000\n"):
    tr = cn.from_dedalus(HEAD + stop + LOOP)
    check(not tr.complete and any("solver.stop" in r.source for r in tr.lines("unsupported")),
          f"{stop!r}: complete={tr.complete}")
tr = cn.from_dedalus(HEAD + "timestep = args.tend/10\nsolver.stop_iteration = 5\n"
                            "while solver.proceed:\n    solver.step(timestep)\n")
check(not tr.complete, "dt from argparse: complete=True")
tr = cn.from_dedalus(HEAD + "solver.stop_sim_time = np.pi/300\nsolver.stop_iteration = 1000\n" + LOOP)
check(tr.complete and tr.steps() == 11, f"control np.pi/300: {tr.complete} {tr.steps()}")
passed("stop rules and dt from ignored modules are unsupported with their line")
