"""F976 (hunt 6L DL7, 0.5.0): from_dedalus: LBVP right-hand sides with integ, interpolation or cross() solve.

A scalar unknown w = integ(b), Integrate(b, x), b(x=0.3) raised a bare AttributeError in the
reference evaluator with complete=True; w = cross(a, c) raised NotImplementedError. Contract:
supported (or refused with complete=False). Oracles: closed forms (integral of x**2 on [0, 1] is
1/3, 0.3**2 = 0.09; (sin y, 1, 0) x (0, 0, cos x) = (cos x, -sin y cos x, 0)).
"""
import warnings

import numpy as np

from _acceptance import check, passed, start

start(976, "from_dedalus: LBVP right-hand sides with reductions and cross products")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
INTEG = """import numpy as np
import dedalus.public as d3
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.Chebyshev(xc, size=16, bounds=(0, 1), dealias=1)
w = dist.Field(name='w')
b = dist.Field(name='b', bases=xb)
x = dist.local_grid(xb)
b['g'] = x**2
problem = d3.LBVP([w], namespace=locals())
problem.add_equation("w = {rhs}")
solver = problem.build_solver()
solver.solve()
"""
for rhs, exact in (("integ(b)", 1 / 3), ("d3.Integrate(b, xc)", 1 / 3), ("b(x=0.3)", 0.09)):
    tr = cn.from_dedalus(INTEG.format(rhs=rhs))
    check(tr.complete, f"{rhs}: complete={tr.complete}")
    w = float(np.ravel(tr.discretize().solve().grid("w"))[0])
    check(abs(w - exact) < 1e-12, f"{rhs}: w = {w}, exact {exact}")
CROSS = """import numpy as np
import dedalus.public as d3
coords = d3.CartesianCoordinates('x', 'y', 'z')
dist = d3.Distributor(coords, dtype=np.float64)
xb = d3.RealFourier(coords['x'], size=8, bounds=(0, 2*np.pi), dealias=1)
yb = d3.RealFourier(coords['y'], size=8, bounds=(0, 2*np.pi), dealias=1)
zb = d3.RealFourier(coords['z'], size=8, bounds=(0, 2*np.pi), dealias=1)
bs = (xb, yb, zb)
w = dist.VectorField(coords, name='w', bases=bs)
a = dist.VectorField(coords, name='a', bases=bs)
c = dist.VectorField(coords, name='c', bases=bs)
x, y, z = dist.local_grids(*bs)
a['g'][0] = np.sin(y)
a['g'][1] = 1 + 0*x
c['g'][2] = np.cos(x)
problem = d3.LBVP([w], namespace=locals())
problem.add_equation("w = cross(a, c)")
solver = problem.build_solver()
solver.solve()
"""
tr = cn.from_dedalus(CROSS)
check(tr.complete, "cross: complete=False")
g = np.asarray(tr.discretize().solve().grid("w"))
X = np.linspace(0, 2 * np.pi, 8, endpoint=False)
x, y, z = np.meshgrid(X, X, X, indexing="ij")
ref = np.stack([np.cos(x), -np.sin(y) * np.cos(x), 0 * x])
check(np.abs(g - ref).max() < 1e-12, f"cross: max error {np.abs(g - ref).max():.2e}")
passed("integ, Integrate, interpolation and cross right-hand sides match closed forms")
