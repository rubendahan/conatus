"""F1029 (r052h, review r051s2_adv, C3): solve_dense lost digits on a genuine 1e-8 mass row, and how
many depended on the time unit: L = -diag(1, 2, 1e5) V, M = diag(1, 1, 1e-8) V (eigenvalues 1, 2,
1e13) gave 9.9997e12 (relative error 3e-5) at t = 1 and 1e12, exact at t = 1e-12 (0.5.0, 0.5.1).
QZ is backward stable in the norm of the whole pencil balanced in ONE eigenvalue unit (the slowest
row); the fast pair carries rounding times the ratio of the units. Fix: pairs whose row-wise
residual exceeds REFINE_RESIDUAL are refined by Newton on the pencil equilibrated at their own
eigenvalue. Oracle: the eigenvalues of the diagonal factors (V mixes columns only).
Control: a pencil QZ resolves is returned bit for bit (no refinement).
"""
import numpy as np
from _acceptance import check, passed, start

start(1029, "solve_dense: fast pairs in their own unit, every time unit")
from conatus.expert import solve_dense  # noqa: E402

rng = np.random.default_rng(3)
V = np.eye(3) + 0.2 * rng.standard_normal((3, 3))
exact = np.array([1.0, 2.0, 1e13])
for t in (1e-12, 1.0, 1e12):
    for eq in (1.0, 1e-12, 1e12):
        L = -np.diag([1.0, 2.0, 1e5]) @ V
        M = np.diag([1.0, 1.0, 1e-8]) @ V
        L[2] *= eq
        M[2] *= eq
        r = solve_dense(t * L, M)
        w = np.sort(r.values.real / t)
        err = float(np.max(np.abs(w - exact) / exact)) if w.size == 3 else np.inf
        check(err < 1e-12, f"t = {t:g}, eq3 x {eq:g}: {w}, relative error {err:.1e}")
L0, M0 = -np.diag([1.0, 2.0, 3.0]) @ V, V
r = solve_dense(L0, M0)
check(not any("refined" in s for s in r.log), "control: no refinement on a resolved pencil")
passed()
