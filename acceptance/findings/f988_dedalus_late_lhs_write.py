"""F988 (hunt 7H a05, 0.5.0): from_dedalus: a field on the left-hand side written after build_solver.

`nu['g'] = 0.03`, `dt(u) - nu*lap(u) ... `, `solver = problem.build_solver(d3.SBDF2)`,
`nu['g'] = 0.08`, time loop. Dedalus 3.0.5 builds the IVP's LHS matrices in build_solver and runs
with 0.03 there; the translation replayed the last value (0.08): 3.1 % off after 20 SBDF2 steps,
reported complete. Contract: the late write is unsupported, naming the field, the line and the
reason; the same field on the right-hand side only, a variable written late (initial state) and a
write before build_solver stay translated (control). Dedalus check:
tests/translate/check_r051v_late_write_dedalus.py.
"""
import warnings

from _acceptance import check, passed, start

start(988, "from_dedalus: a left-hand-side field written after build_solver is unsupported")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
S = """import numpy as np
import dedalus.public as d3
coords = d3.CartesianCoordinates('x', 'z')
dist = d3.Distributor(coords, dtype=np.float64)
xb = d3.RealFourier(coords['x'], size=16, bounds=(0, 2*np.pi), dealias=3/2)
zb = d3.ChebyshevT(coords['z'], size=12, bounds=(-1, 1), dealias=3/2)
u = dist.Field(name='u', bases=(xb, zb))
nu = dist.Field(name='nu')
nu['g'] = 0.03
k = dist.Field(name='k', bases=zb)
k['g'] = 1.0
tau_1 = dist.Field(name='tau_1', bases=xb)
tau_2 = dist.Field(name='tau_2', bases=xb)
x, z = dist.local_grids(xb, zb)
dx = lambda A: d3.Differentiate(A, coords['x'])
lift = lambda A, n: d3.Lift(A, zb.derivative_basis(2), n)
problem = d3.IVP([u, tau_1, tau_2], namespace=locals())
problem.add_equation("dt(u) - EQ")
problem.add_equation("u(z=-1) = 0")
problem.add_equation("u(z=1) = 0")
u['g'] = np.sin(x)*(1 - z**2)
#BEFORE
solver = problem.build_solver(d3.SBDF2)
#LATE
solver.stop_iteration = 20
while solver.proceed:
    solver.step(0.01)
"""
T = "lift(tau_1, -1) + lift(tau_2, -2)"
LHS_NU = f"nu*lap(u) + {T} = - u*dx(u)"
LHS_K = f"0.03*k*lap(u) + {T} = - u*dx(u)"
RHS_NU = f"0.03*lap(u) + {T} = - u*dx(u) + (nu - 0.03)*lap(u)"


def tr_of(eq, before="", late=""):
    return cn.from_dedalus(S.replace("EQ", eq).replace("#BEFORE", before).replace("#LATE", late))


# k: build_solver leaves it at the dealias scale; Dedalus needs change_scales(1) before the write
for eq, late, line in ((LHS_NU, "nu['g'] = 0.08", 24),
                       (LHS_K, "k.change_scales(1)\nk['g'] = 1 + 0.5*z", 25)):
    tr = tr_of(eq, late=late)
    bad = tr.lines("unsupported")
    check(not tr.complete and len(bad) == 1 and bad[0].lineno == line
          and "Dedalus keeps the value at build_solver on the left-hand side" in bad[0].note,
          f"{late!r} after build_solver with the field on the LHS: complete={tr.complete}, "
          f"{[(r.lineno, r.note[:60]) for r in bad]}")
for eq, kw in ((RHS_NU, {"late": "nu['g'] = 0.08"}),
               (LHS_NU, {"late": "u['g'] = np.cos(x)*(1 - z**2)"}),
               (LHS_NU, {"before": "nu['g'] = 0.08"}),
               (LHS_K, {"before": "k['g'] = 1 + 0.5*z"})):
    tr = tr_of(eq, **kw)
    check(tr.complete, f"control {kw}: complete={tr.complete} "
                       f"{[(r.lineno, r.note[:60]) for r in tr.lines('unsupported')]}")
passed("LHS late writes refused with the field, line and reason; RHS, variable and early writes "
       "translated")
