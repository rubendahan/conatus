"""F814 (GPT numerical review of 0.5.0, GL8): the left unstable basis of a connection's projection
condition holds no stable direction at any time unit, coordinate order or equation scaling.

Oracle: A = c Q B Qᵀ with Q = [u v w] orthonormal, B = [[0.1, -0.2, 0], [0.2, 0.1, 0], [0, 0, -0.4]]:
unstable plane span(u, v), stable eigenvector w. The condition Ψᵀ M δx must vanish on w and have
rank 2 on span(u, v). 0.5.0 at c = 1e-12: |Ψᵀ w| = 0.98, projector error 1.39 (an absolute 1e-12
cutoff turned the pair into two real copies and QR completed the rank-1 columns with noise).
Required for c = 1, 1e-6, 1e-12, 1e-14, three coordinate orders and rows scaled by (1, 1e4, 1e-4):
|Ψᵀ M w| < (1e-12 + 10 eps cond(D)) ‖Ψᵀ M‖ (D the row scaling: rounding of Ψᵀ D), or a typed
refusal.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(814, "unstable_left_basis: no stable direction at time units 1 to 1e-14")
from conatus.bifurcation import DynamicalSystem  # noqa: E402
from conatus.manifolds import unstable_left_basis  # noqa: E402


def linear(A, M):
    n = A.shape[0]
    return DynamicalSystem(n, params={}, origin="linear", G=lambda q, p: A @ q, J=lambda q, p: A,
                           Gp=lambda *a: np.zeros(n), JF_dir=None,
                           B=lambda q, u, v, p: np.zeros(n), C=lambda q, u, v, w, p: np.zeros(n), M=M)


u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
v = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
w = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
B = np.array([[0.1, -0.2, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, -0.4]])
n_ok = n_refused = 0
for c in (1.0, 1e-6, 1e-12, 1e-14):
    for perm in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
        for rows in ((1.0, 1.0, 1.0), (1.0, 1e4, 1e-4)):
            Q = np.column_stack([u, v, w])[list(perm)]
            D = np.diag(rows)
            where = f"c = {c:g}, order {perm}, rows {rows}"
            no, Psi = refused(unstable_left_basis, linear(D @ (c * Q @ B @ Q.T), D), np.zeros(3),
                              unstable_tol=c * 1e-3)
            if no:
                n_refused += 1
                continue
            check(Psi.shape == (3, 2), f"{where}: basis shape {Psi.shape}")
            C = Psi.T @ D
            leak = np.linalg.norm(C @ Q[:, 2]) / np.linalg.norm(C)
            # rounding of C = Psi^T D is eps x cond(D) relative: 1e-12 for unit rows, 2.2e-7 for
            # rows (1, 1e4, 1e-4) (cond 1e8); 1.65e-12 with OpenBLAS in the 0.5.1 wheel, 0.98 in 0.5.0
            bound = 1e-12 + 10 * np.finfo(float).eps * np.linalg.cond(D)
            check(leak < bound, f"{where}: stable direction in the condition, {leak:.2e} (bound {bound:.1e})")
            sv = np.linalg.svd(C @ Q[:, :2], compute_uv=False)
            check(sv[-1] > 1e-6 * sv[0], f"{where}: condition on the unstable plane {sv}")
            n_ok += 1
passed(f"{n_ok} bases free of the stable direction (rounding of the row scaling), {n_refused} refusals")
