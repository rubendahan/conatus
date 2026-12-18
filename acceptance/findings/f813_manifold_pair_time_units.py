"""F813 (GPT numerical review of 0.5.0, GL7): an unstable complex pair stays a plane at every time
unit, coordinate order and equation scaling, or the call is refused.

Oracle: A = c [[0.1, -0.2], [0.2, 0.1]] has eigenvalues c (0.1 ± 0.2 i) and every nonzero state is
unstable: the unstable manifold of 0 is the whole plane and the linear chart P(s) is exact. 0.5.0 at
c = 1e-12 (unstable_tol = c 1e-3): two real copies of one eigenvector (rank 1), invariance defect
2.0, explain() 'exact'. Required for c = 1, 1e-6, 1e-12, 1e-14, with the coordinates swapped and
with the second equation multiplied by 1e6: a pair, a chart of rank 2, defect < 1e-12, and a left
unstable basis spanning the plane; or a typed refusal.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(813, "unstable_manifold: a complex pair at time units 1 to 1e-14 is a plane")
from conatus.bifurcation import DynamicalSystem  # noqa: E402
from conatus.manifolds import unstable_left_basis, unstable_manifold  # noqa: E402


def linear(A, M):
    n = A.shape[0]
    return DynamicalSystem(n, params={}, origin="linear", G=lambda q, p: A @ q, J=lambda q, p: A,
                           Gp=lambda *a: np.zeros(n), JF_dir=None,
                           B=lambda q, u, v, p: np.zeros(n), C=lambda q, u, v, w, p: np.zeros(n), M=M)


A0 = np.array([[0.1, -0.2], [0.2, 0.1]])
P = np.array([[0.0, 1.0], [1.0, 0.0]])
D = np.diag([1.0, 1e6])
n_ok = n_refused = 0
for c in (1.0, 1e-6, 1e-12, 1e-14):
    for name, A, M in (("plain", c * A0, np.eye(2)), ("swapped", P @ (c * A0) @ P.T, np.eye(2)),
                       ("row x 1e6", D @ (c * A0), D)):
        where = f"c = {c:g}, {name}"
        ds = linear(A, M)
        no, man = refused(unstable_manifold, ds, np.zeros(2), order=3, degree=2, eigvec_scale=1.0,
                          unstable_tol=c * 1e-3)
        if no:
            n_refused += 1
            continue
        DP = np.column_stack([man([1.0, 0.0]), man([0.0, 1.0])])
        sv = np.linalg.svd(DP, compute_uv=False)
        lam = np.sort_complex(man.eigenvalues)
        check(man.dim == 2 and man.pairs == [(0, 1)], f"{where}: dim {man.dim}, pairs {man.pairs}")
        check(np.allclose(lam, np.sort_complex(np.linalg.eigvals(c * A0)), rtol=1e-12, atol=0),
              f"{where}: eigenvalues {lam}")
        check(sv[-1] > 0.5 * sv[0], f"{where}: chart singular values {sv}")
        d = max(man.defect([1.0, 0.0]), man.defect([0.3, -0.7]))
        check(d < 1e-12, f"{where}: invariance defect {d:.2e}")
        Psi = unstable_left_basis(ds, np.zeros(2), unstable_tol=c * 1e-3)
        check(Psi.shape == (2, 2) and np.allclose(Psi @ Psi.T, np.eye(2), rtol=0, atol=1e-12),
              f"{where}: left unstable basis {Psi.tolist()}")
        n_ok += 1
passed(f"{n_ok} charts of rank 2 with defect < 1e-12, {n_refused} refusals, over 4 time units x 3 forms")
