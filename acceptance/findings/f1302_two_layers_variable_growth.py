"""F1302: the same growth on an interval in two pieces.

dt(q) = dz(mu dz q), mu = exp(5z) on the pieces [-1, 0] and [0, 1], q = 0 at the ends: every rate is negative
(oracle: Legendre-Galerkin), a run from noise blew up. Control: mu = 1.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start
from numpy.polynomial import legendre as Le

start(1302, "a diffusion that varies inside the pieces of an interval decays")
import conatus as cn  # noqa: E402


def oracle(mu, n=50):
    x, w = Le.leggauss(4 * n)
    B = [Le.Legendre.basis(j + 2) - Le.Legendre.basis(j) for j in range(n)]
    V, D = np.stack([p(x) for p in B], 1), np.stack([p.deriv()(x) for p in B], 1)
    return -sl.eigh(D.T @ (D * (w * mu(x))[:, None]), V.T @ (V * w[:, None]), eigvals_only=True)[0]


bad = []
for name, mu in (("1", lambda z: 1 + 0 * z), ("exp(5z)", lambda z: np.exp(5 * z))):
    m = cn.Model(cn.Box(z=cn.walls(-1, 0, 1)))
    m.scalar("q")
    m.given(mu=mu)
    m.equations("dt(q) - dz(mu*dz(q)) = 0")
    m.at("walls", q=0)
    s = m.simulate((24, 24), scheme="RK222", dt=1e-6)
    A = s.plan.matrices()
    want = oracle(mu)
    w = np.linalg.eigvals(np.linalg.solve(A.L.toarray() + 0.99 * want * A.M.toarray(), A.M.toarray()))
    off = (0.99 * want - 1 / w[np.argmax(np.abs(w))]).real / want - 1
    s.initial(q=lambda z: 1e-3 * np.random.default_rng(1).standard_normal(np.shape(z)), check=False)
    try:
        s.run(steps=1000)
        size = float(np.abs(np.asarray(s.grid("q"))).max())
    except Exception as err:  # noqa: BLE001 -- no longer finite: the finding
        size = float("inf")
        print(type(err).__name__)
    print(f"mu = {name}: slowest rate off by {off:.1e}, noise of 1e-3 after 1000 steps {size:.1e}")
    if not size < 1e-2 or abs(off) > 1e-5:
        bad.append(f"{name}: size {size:.1e}, rate off by {off:.1e}")
check(not bad, "; ".join(bad))
passed("2 rows")
