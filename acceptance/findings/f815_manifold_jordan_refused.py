"""F815 (GPT numerical review of 0.5.0, GL15): a defective eigenvalue is not returned as a
full-dimensional chart.

Oracle: A = [[1, 1], [0, 1 + δ]] has eigenvectors e1 and (1, δ)/|(1, δ)|: at δ = 0 one eigenvector
(a Jordan block). 0.5.0 at δ = 0: dim 2, chart rank 1, defect 0, no caveat. Required: δ = 0 is
refused with UnsupportedError (the message names dims=); δ = 1e-8 is refused or gives a chart of rank
2 with defect < 1e-12; δ = 1e-4, 1 and A = I (a semisimple double eigenvalue) give a chart of rank 2,
defect < 1e-12. The left unstable basis is the whole plane in every case.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(815, "unstable_manifold: a Jordan block is refused, not a rank-1 chart")
from conatus.bifurcation import DynamicalSystem  # noqa: E402
from conatus.errors import UnsupportedError  # noqa: E402
from conatus.manifolds import unstable_left_basis, unstable_manifold  # noqa: E402


def linear(A):
    return DynamicalSystem(2, params={}, origin="linear", G=lambda q, p: A @ q, J=lambda q, p: A,
                           Gp=lambda *a: np.zeros(2), JF_dir=None,
                           B=lambda q, u, v, p: np.zeros(2), C=lambda q, u, v, w, p: np.zeros(2))


cases = [("delta 0", np.array([[1.0, 1.0], [0.0, 1.0]]), "refuse"),
         ("delta 1e-8", np.array([[1.0, 1.0], [0.0, 1.0 + 1e-8]]), "either"),
         ("delta 1e-4", np.array([[1.0, 1.0], [0.0, 1.0001]]), "chart"),
         ("delta 1", np.array([[1.0, 1.0], [0.0, 2.0]]), "chart"),
         ("A = I", np.eye(2), "chart")]
for name, A, want in cases:
    ds = linear(A)
    # order 1 (as in the review): at delta = 1 the eigenvalues 1, 2 are resonant at order 2
    no, man = refused(unstable_manifold, ds, np.zeros(2), order=1, degree=2, eigvec_scale=1.0,
                      unstable_tol=1e-9)
    if no:
        check(want != "chart", f"{name}: refused, a chart was expected")
        check(isinstance(man, UnsupportedError) and "dims" in str(man),
              f"{name}: refusal {type(man).__name__} without the dims= advice")
    else:
        check(want != "refuse", f"{name}: returned a chart of dim {man.dim} (defective eigenvalue)")
        DP = np.column_stack([man([1.0, 0.0]), man([0.0, 1.0])])
        check(np.linalg.matrix_rank(DP) == 2, f"{name}: chart rank {np.linalg.matrix_rank(DP)}")
        check(man.defect([0.4, -0.3]) < 1e-12, f"{name}: defect {man.defect([0.4, -0.3]):.2e}")
    Psi = unstable_left_basis(ds, np.zeros(2), unstable_tol=1e-9)
    check(Psi.shape == (2, 2) and np.allclose(Psi @ Psi.T, np.eye(2), rtol=0, atol=1e-12),
          f"{name}: left unstable basis {Psi.tolist()}")
passed("Jordan block refused (dims= advice); delta 1e-4, 1 and A = I give rank-2 charts")
