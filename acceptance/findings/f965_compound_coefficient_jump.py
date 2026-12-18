"""F965 (hunt 7E A03): a coefficient that jumps at the interface of a compound interval.

dx(k*dx(u)) = 0 on cn.walls(-1, 0, 1), k = 1 | 10, u(-1) = 0, u(1) = 1. Oracle (weak solution, flux
k u' continuous): u piecewise linear with u(0) = K/(K+1) = 10/11. Up to 0.5.0 the interface rule was
the continuity of dx(u) whatever the coefficients: u(0) = 1/2, residual 0, no warning. Also
sol.explain() raised AttributeError ('_CompoundNCCReport' has no 'tail') for any LBVP with an NCC
on a compound axis. A non-divergence form with the jump on the highest derivative is refused.
"""
import warnings

from _acceptance import check, passed, start

start(965, "compound interval: flux continuity where a coefficient jumps")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import BoundaryConditionError  # noqa: E402

warnings.simplefilter("ignore")
Kv = 10.0
m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="jump")
m.scalar("u")
m.given(k=lambda x: np.where(x < 0, 1.0, Kv))
m.equations("dx(k*dx(u)) = 0")
m.at("x=-1", u=0)
m.at("x=1", u=1)
sol = m.solve((24, 24))
X, U = sol.coordinate("x"), sol.grid("u")
exact = np.where(X < 0, (X + 1) * Kv / (Kv + 1), Kv / (Kv + 1) + X / (Kv + 1))
err = float(np.max(np.abs(U - exact)))
check(err < 1e-12, f"max error {err:.2e} against the flux-continuous solution (u(0) = 10/11)")
try:
    txt = sol.explain()
except AttributeError as e:
    check(False, f"sol.explain() raised AttributeError: {e}")
check("interface conditions" in txt, "sol.explain() does not state the interface conditions")
check("flux" in m.explain(N=(24, 24)), "model explain() does not state the flux condition")

m2 = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="non-divergence")
m2.scalar("u")
m2.given(k=lambda x: np.where(x < 0, 1.0, Kv))
m2.equations("k*dx(dx(u)) + dx(k)*dx(u) = 0")
m2.at("x=-1", u=0)
m2.at("x=1", u=1)
try:
    m2.solve((24, 24))
    check(False, "expanded form with dx(k) of a jump was solved instead of refused")
except BoundaryConditionError as e:
    check("x = 0" in str(e) and "k" in str(e), f"refusal does not name k and the interface: {e}")
passed(f"flux continuity, error {err:.1e}; explain states the rule; dx(k) of a jump refused")
