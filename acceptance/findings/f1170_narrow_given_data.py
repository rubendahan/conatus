"""F1170: a coefficient or a source narrower than the probe spacing passed without a word.

s u = u'' + V(z) u on (-1, 1), u(+-1) = 0, V = 1 + a Gaussian well of width 1e-4 and mass 10 that
is exactly 0 at every node of the N = 64 grid: the least stable eigenvalue came back as -1.467 for
25.98, with no warning; the same field in a boundary-value problem and in a run was as silent. The
probe of the callables sampled 2 N + 7 points per line; it now samples 8192 and refines where the
misfit is largest, and explain() names the width below which a feature can be missed.

Oracle: the eigenvalue of the delta limit, V0 + k^2 with k (coth k(1 + z0) + coth k(1 - z0)) = 10.
Control: the smooth V = 1 + sin z is silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.optimize import brentq

start(1170, "given data narrower than the grid spacing are warned on every path")
import conatus as cn  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402

g, z0 = 10.0, 0.0052
k = brentq(lambda q: q * (1 / np.tanh(q * (1 + z0)) + 1 / np.tanh(q * (1 - z0))) - g, 1.0, 20.0)
exact = 1 + k ** 2


def well(w):
    return lambda z: 1 + g / (w * np.sqrt(np.pi)) * np.exp(-((z - z0) / w) ** 2)


def model(V, eq):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="well")
    m.scalar("u")
    m.given(V=V)
    if eq.startswith("s"):
        m.eigenvalue("s", growth="real")
    m.equations(eq)
    m.at("walls", u=0)
    return m


def caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message) for x in w)


for w in (5e-4, 1e-4):
    V = well(w)
    res, said = caught(lambda V=V: model(V, "s*u = dz(dz(u)) + V*u").eigenvalues(N=64))
    s = res.values[int(res.order()[0])].real
    check(said or abs(s - exact) < 0.5, f"w = {w:g}: s = {s:.3f} for {exact:.2f}, no warning")
    check(caught(lambda V=V: model(V, "dz(dz(u)) + V*u = 1").solve(N=64))[1], f"w = {w:g}: silent LBVP")
    check(caught(lambda V=V: model(V, "dt(u) = dz(dz(u)) + V*u").simulate(N=64, scheme="SBDF2", dt=1e-3))[1],
          f"w = {w:g}: silent IVP")
check(not caught(lambda: model(lambda z: 1 + np.sin(z), "dz(dz(u)) + V*u = 1").solve(N=64))[1],
      "smooth data warned")
passed(f"widths 5e-4 and 1e-4 warned (s = {exact:.2f} missed by the grid)")
