"""F1016 (hunt 7H-5, 0.5.1): from_dedalus refused ordinary scripts or gave a misleading message.

(a) `xc = x - 2; r2 = xc**2 + z**2` then `u['g'] = np.exp(-r2/0.1)*...` was "arithmetic on grids
outside field data" (disk: `x = r*np.cos(phi)`, "function of a grid outside field data");
(b) `vort = -d3.div(d3.skew(u))` used only by an analysis task, `b_mean = d3.Average(b, 'x')`
unused, a CFL built and never asked: the translation was incomplete;
(c) `d3.Differentiate(u, coords['x'])` in an equation string: "a component index is a
non-negative integer"; (d) `solver.sim_time = 1.0`: "attribute assignment .sim_time".
Contract: (a) translated, the data equal to the same script with the expression inline; (b)
skipped "ignored: output-only", complete; used by an equation, still unsupported (control);
(c) translated, the equation equal to the one written with a dx lambda; (d) the message names
set_state(..., t=1.0). Dedalus check: tests/translate/check_r052c_dedalus.py.
"""
import warnings

import numpy as np

from _acceptance import check, passed, start

start(1016, "from_dedalus: grid aliases, output-only expressions, coords['x'], sim_time message")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
S = """import numpy as np
import dedalus.public as d3
coords = d3.CartesianCoordinates('x', 'z')
dist = d3.Distributor(coords, dtype=np.float64)
xb = d3.RealFourier(coords['x'], size=16, bounds=(0, 4), dealias=3/2)
zb = d3.ChebyshevT(coords['z'], size=12, bounds=(-1, 1), dealias=3/2)
u = dist.Field(name='u', bases=(xb, zb))
tau_1 = dist.Field(name='tau_1', bases=xb)
tau_2 = dist.Field(name='tau_2', bases=xb)
x, z = dist.local_grids(xb, zb)
#GRID
lift = lambda A, n: d3.Lift(A, zb.derivative_basis(2), n)
#HELPERS
problem = d3.IVP([u, tau_1, tau_2], namespace=locals())
problem.add_equation("dt(u) - 0.05*lap(u) + lift(tau_1, -1) + lift(tau_2, -2) = RHS")
problem.add_equation("u(z=-1) = 0")
problem.add_equation("u(z=1) = 0")
u['g'] = IC
solver = problem.build_solver(d3.SBDF2)
#STOPS
solver.stop_iteration = 10
while solver.proceed:
    solver.step(0.01)
"""


def tr_of(grid="", helpers="", rhs="0", ic="np.sin(np.pi*x/2)*(1 - z**2)", stops=""):
    return cn.from_dedalus(S.replace("#GRID", grid).replace("#HELPERS", helpers)
                           .replace("RHS", rhs).replace("IC", ic).replace("#STOPS", stops))


def run(tr):
    s = tr.ivp_solver()
    s.run(10)
    return np.asarray(s.grid("u"))


def unsup(tr):
    return [(r.lineno, r.note[:70]) for r in tr.lines("unsupported")]


a = tr_of(grid="xc = x - 2\nr2 = xc**2 + z**2", ic="np.exp(-r2/0.1)*(1 - z**2)")
ref = tr_of(ic="np.exp(-((x - 2)**2 + z**2)/0.1)*(1 - z**2)")
check(a.complete and np.array_equal(run(a), run(ref)),
      f"(a) grid alias chain: complete={a.complete} {unsup(a)}")
for h in ("vort = -d3.div(d3.skew(d3.grad(u)))", "b_mean = d3.Average(u, 'x')"):
    t = tr_of(helpers=h)
    check(t.complete and any(r.note.startswith("ignored: output-only") for r in t.report),
          f"(b) {h}: complete={t.complete} {unsup(t)}")
t = tr_of(helpers="w = d3.Average(u, 'x')", rhs="w")
check(not t.complete, "(b) control: an untranslated expression used by an equation is unsupported")
c = tr_of(rhs="- u*d3.Differentiate(u, coords['x'])")
cref = tr_of(helpers="dx = lambda A: d3.Differentiate(A, coords['x'])", rhs="- u*dx(u)")
check(c.complete and str(c.problem.equations[0]) == str(cref.problem.equations[0]),
      f"(c) coords['x'] in an equation: complete={c.complete} {unsup(c)}")
d = tr_of(stops="solver.sim_time = 1.0")
check(any("set_state" in r.note and "t=1.0" in r.note for r in d.lines("unsupported")),
      f"(d) sim_time message: {unsup(d)}")
passed("grid aliases substituted, output-only expressions skipped, coords['x'] read as the "
       "coordinate, the sim_time message gives the recipe")
