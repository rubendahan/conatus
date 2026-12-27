"""F1272: eigenvalues of Stokes flow between walls had growing modes with a scaled equation.

dt(u) = lap(u) - grad(p), c div(u) = 0, wavenumber 1, no-slip: every mode decays. Oracle: the slowest
rate -(1 + q^2), q tan(q) = -tanh(1).
"""
from _acceptance import check, passed, start

start(1272, "Stokes modes with a scaled continuity equation")
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import eig  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
q = brentq(lambda q: np.tanh(1) * np.cos(q) + q * np.sin(q), np.pi / 2 + 1e-9, np.pi - 1e-9)
exact = -(1 + q * q)
for c in (1.0, 1e4, 1e8):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)))
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - lap(u) + grad(p) = 0", f"{c!r}*div(u) = 0")
    m.at("walls", u=0)
    plan = m.simulate((4, 32), scheme="RK222", dt=1e-2).plan
    g = plan.matrices(next(g for g in plan.groups if getattr(g[0], "k", 0) == 1))
    M, L = g.M.toarray(), g.L.toarray()
    w, V = eig(-L, M)
    size = np.linalg.norm(M @ V, axis=0) / (np.linalg.norm(M) * np.linalg.norm(V, axis=0))
    top = float(np.max(w[np.isfinite(w) & (size > 1e-10)].real))
    check(abs(top / exact - 1) < 1e-6, f"c = {c:g}: slowest rate {top:.6g}, exact {exact:.6g}")
passed(f"slowest rate {exact:.6g} for c = 1 to 1e8")
