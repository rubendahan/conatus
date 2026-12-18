"""F975 (hunt 6L DL6, 0.5.0): an LBVP right-hand side nonlinear in its data with dealias != 1.

Dedalus evaluates the right-hand side on the dealias grid and truncates; Conatus evaluates it on
the scale-1 grid (w = abs(b), dealias 3/2: up to 6e-2 apart) and 0.5.0 called it complete.
Contract: approximated, naming the difference. Oracle for the size of the difference: abs(sin x)
on 16 and 24 points, transformed in NumPy. Controls: dealias=1, and a right-hand side affine in
the data, stay complete.
"""
import warnings

import numpy as np

from _acceptance import check, passed, start

start(975, "from_dedalus: LBVP data evaluated off the dealias grid is declared")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
SRC = """import numpy as np
import dedalus.public as d3
xc = d3.Coordinate('x')
dist = d3.Distributor(xc, dtype=np.float64)
xb = d3.RealFourier(xc, size=16, bounds=(0, 2*np.pi), dealias={d})
w = dist.Field(name='w', bases=xb)
b = dist.Field(name='b', bases=xb)
x = dist.local_grid(xb)
b['g'] = np.sin(x)
problem = d3.LBVP([w], namespace=locals())
problem.add_equation("w = {rhs}")
solver = problem.build_solver()
solver.solve()
"""
# the two evaluations differ (so the declaration is not idle): truncated FFT of abs(sin x)
x16 = 2 * np.pi * np.arange(16) / 16
x24 = 2 * np.pi * np.arange(24) / 24
c16 = np.fft.rfft(np.abs(np.sin(x16)))[:8] / 16
c24 = np.fft.rfft(np.abs(np.sin(x24)))[:8] / 24
check(np.abs(c16 - c24).max() > 1e-3, "oracle: the two grids should differ for abs(sin x)")
for rhs in ("abs(b)", "b**3", "b*b"):
    tr = cn.from_dedalus(SRC.format(d="3/2", rhs=rhs))
    check(not tr.complete and any("dealias grid" in r.note for r in tr.lines("approximated")),
          f"{rhs} with dealias 3/2: complete={tr.complete}")
for d, rhs in (("1", "abs(b)"), ("3/2", "2*b + 1")):
    check(cn.from_dedalus(SRC.format(d=d, rhs=rhs)).complete, f"control {rhs} dealias {d}")
passed("nonlinear LBVP data with dealias != 1 declared approximated; controls complete")
