"""F974 (hunt 6L DL5, 0.5.0): from_dedalus: CartesianCoordinates(..., right_handed=False) is not dropped.

Dedalus flips the sign of curl and cross on a left-handed system; 0.5.0 accepted the keyword and
dropped it (Coriolis term rel 0.13 after 5 steps, LBVP curl of the opposite sign) with
complete=True. Contract: refused (complete=False naming the line). Control: right_handed=True.
"""
import warnings

from _acceptance import check, passed, start

start(974, "from_dedalus: a left-handed coordinate system is refused")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
SRC = """import numpy as np
import dedalus.public as d3
coords = d3.CartesianCoordinates('x', 'y', 'z', right_handed={rh})
dist = d3.Distributor(coords, dtype=np.float64)
xb = d3.RealFourier(coords['x'], size=8, bounds=(0, 2*np.pi), dealias=1)
yb = d3.RealFourier(coords['y'], size=8, bounds=(0, 2*np.pi), dealias=1)
zb = d3.RealFourier(coords['z'], size=8, bounds=(0, 2*np.pi), dealias=1)
u = dist.VectorField(coords, name='u', bases=(xb, yb, zb))
ez = dist.VectorField(coords, name='ez')
ez['g'][2] = 1
problem = d3.IVP([u], namespace=locals())
problem.add_equation("dt(u) = cross(ez, u)")
solver = problem.build_solver(d3.RK222)
solver.stop_iteration = 2
while solver.proceed:
    solver.step(0.1)
"""
tr = cn.from_dedalus(SRC.format(rh="False"))
check(not tr.complete and any(r.lineno == 3 for r in tr.lines("unsupported")),
      f"right_handed=False: complete={tr.complete}")
check(cn.from_dedalus(SRC.format(rh="True")).complete, "control right_handed=True")
# Sibling: Dedalus orients a frame by the order of declaration (checked against Dedalus
# 3.0.5: cross(a, c) of the opposite sign for x, z, y), Conatus by the names; odd orders refused,
# cyclic orders translated
for order, ok in (("'x', 'z', 'y'", False), ("'z', 'y', 'x'", False), ("'y', 'x', 'z'", False),
                  ("'y', 'z', 'x'", True), ("'z', 'x', 'y'", True)):
    src = SRC.format(rh="True").replace("'x', 'y', 'z', right_handed=True", order)
    tr = cn.from_dedalus(src)
    if ok:
        check(tr.complete, f"control order {order}: complete={tr.complete}")
    else:
        check(not tr.complete and any(r.lineno == 3 for r in tr.lines("unsupported")),
              f"order {order}: complete={tr.complete}")
passed("left-handed system and odd orders of x, y, z refused, cyclic orders translated")
