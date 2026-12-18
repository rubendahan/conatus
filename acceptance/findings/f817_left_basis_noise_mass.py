"""F817 (cleanliness audit of 11/11, finding 1): a rounding-noise entry of M adds no unstable
direction to the projection condition of a connection.

Oracle: J = c diag(-1, 1), M = diag(1, 1e-18). The second row is algebraic to rounding: one finite
eigenvalue, -c, and one infinite one (the rule of pencil_spectrum and solve_dense). 0.5.0's
unstable_left_basis counted one unstable direction (np.isfinite on the raw QZ quotient 1e18 c).
Required for c = 1 and 1e-8: zero columns. Control: M = diag(1, 1e-3) has the genuine finite
eigenvalue 1e3 c, unstable along the second coordinate: one column, ±e2.
"""
import numpy as np
from _acceptance import check, passed, start

start(817, "unstable_left_basis: a rounding-noise mass entry adds no unstable direction")
from conatus.bifurcation import DynamicalSystem  # noqa: E402
from conatus.manifolds import unstable_left_basis  # noqa: E402


def linear(A, M):
    return DynamicalSystem(2, params={}, origin="linear", G=lambda q, p: A @ q, J=lambda q, p: A,
                           Gp=lambda *a: np.zeros(2), JF_dir=None,
                           B=lambda q, u, v, p: np.zeros(2), C=lambda q, u, v, w, p: np.zeros(2), M=M)


for c in (1.0, 1e-8):
    J = c * np.diag([-1.0, 1.0])
    Psi = unstable_left_basis(linear(J, np.diag([1.0, 1e-18])), np.zeros(2), unstable_tol=c * 1e-3)
    check(Psi.shape == (2, 0), f"c = {c:g}, M = diag(1, 1e-18): {Psi.shape[1]} unstable direction(s)")
    Psi = unstable_left_basis(linear(J, np.diag([1.0, 1e-3])), np.zeros(2), unstable_tol=c * 1e-3)
    check(Psi.shape == (2, 1) and abs(abs(Psi[1, 0]) - 1.0) < 1e-14,
          f"c = {c:g}, M = diag(1, 1e-3): basis {Psi.tolist()}")
passed("noise row: 0 directions; genuine eigenvalue 1e3 c: e2")
