"""F1331, silent wrong result: optimal_gain of a channel written with its streamfunction. The false growing
modes of the taus in Chebyshev T (see F1330) enter the propagator exp(T A).

Oracle: a Galerkin discretisation written here with NumPy (polynomials times (1 - z^2)^2, which hold the wall
conditions; Gauss-Legendre quadrature; SciPy's matrix exponential), norm of q in L2. Both approach the limit from below and
slowly in this norm. Pass: at N = 32, 48, 64 the gain grows with N and stays below the Galerkin value at 120 functions, and
at N = 96 it is within 1.5 % of it."""
import warnings

import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start
from numpy.polynomial import legendre as Le

start(1331, "optimal gain in streamfunction form against a Galerkin solution")
import conatus as cn  # noqa: E402

RE, T, K = 1e3, 2.0, 1.0


def galerkin(n):
    x, w = Le.leggauss(2 * n + 20)
    b = Le.legfromroots([-1, -1, 1, 1])
    F = [[], [], []]
    for j in range(n):
        c = Le.legmul(b, np.eye(n)[j])
        c = c / np.sqrt(np.sum(w * Le.legval(x, Le.legder(c, 2)) ** 2))
        for d in range(3):
            F[d].append(Le.legval(x, Le.legder(c, d) if d else c))
    F = [np.array(f) for f in F]

    def ip(a, b_):
        return (a * w) @ b_.T
    lap = F[2] - K * K * F[0]
    U = 1 - x * x
    # weak form of dt(lap q) = lap(lap q)/Re - i k (U lap q + 2 q), tested with F[0]
    M = ip(F[0], lap)
    A = np.linalg.solve(M, ip(lap, lap) / RE - 1j * K * ip(F[0], U * lap + 2 * F[0]))
    R = np.linalg.cholesky(ip(F[0], F[0])).T
    return np.linalg.norm(R @ sl.expm(T * A) @ np.linalg.inv(R), 2) ** 2


m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(-1, 1)), nu=1 / RE)
m.scalar("q")
m.given(U=lambda z: 1 - z * z)
m.equations("dt(lap(q)) - nu*lap(lap(q)) = -U*dx(lap(q)) + dz(dz(U))*dx(q)")
m.at("walls", "q = 0", "dz(q) = 0")
lin = m.linearize(about={"q": 0})
ref = galerkin(120)
G = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for N in (32, 48, 64, 96):
        G[N] = float(lin.optimal_gain(N, k=K, t0=0.0, T=T, steps=200, scheme="RK222", fields=("q",)).G)
        check(np.isfinite(G[N]) and G[N] < ref, f"N {N}: G {G[N]:.6g}, Galerkin {ref:.6g}")
check(G[32] < G[48] < G[64] < G[96], f"not increasing: {G}")
check(abs(G[96] / ref - 1) < 0.015, f"N 96: G {G[96]:.6g}, Galerkin {ref:.6g}")
passed(f"G {', '.join(f'{v:.3f}' for v in G.values())}; Galerkin {ref:.3f}")
