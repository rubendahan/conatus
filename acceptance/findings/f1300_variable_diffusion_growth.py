"""F1300: diffusion with a smooth positive coefficient that varies between the walls grew.

dt(q) = div(mu grad q), mu = 1e-4 exp(2z), q = 0 at both walls, N = 24 and 48: every rate is negative
(oracle: Legendre-Galerkin with exact integrals, symmetric), but the operator had a mode growing at
+0.34 (N = 24) and +7.9 (N = 48), and a run from noise blew up. Control: a constant coefficient.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start
from numpy.polynomial import legendre as Le

start(1300, "a diffusion that varies between the walls decays")
import conatus as cn  # noqa: E402


def oracle(mu, n=40):
    x, w = Le.leggauss(4 * n)
    B = [Le.Legendre.basis(j + 2) - Le.Legendre.basis(j) for j in range(n)]
    V, D = np.stack([p(x) for p in B], 1), np.stack([p.deriv()(x) for p in B], 1)
    return -sl.eigh(D.T @ (D * (w * mu(x))[:, None]), V.T @ (V * w[:, None]), eigvals_only=True)[0]


bad = []
for name, mu in (("constant", lambda z: 1e-4 + 0 * z), ("1e-4 exp(2z)", lambda z: 1e-4 * np.exp(2 * z))):
    for n in (24, 48):
        m = cn.Model(cn.Box(z=cn.walls(-1, 1)))
        m.scalar("q")
        m.given(mu=mu)
        m.equations("dt(q) - dz(mu*dz(q)) = 0")
        m.at("walls", q=0)
        s = m.simulate(n, scheme="RK222", dt=0.05)
        g = s.plan.matrices()
        w = sl.eigvals(-g.L.toarray(), g.M.toarray())
        w = w[np.isfinite(w) & (np.abs(w) < 1e8)].real
        rate, want = w[np.argmin(np.abs(w - oracle(mu)))], oracle(mu)
        s.initial(q=lambda z: 1e-3 * np.random.default_rng(1).standard_normal(np.shape(z)), check=False)
        try:
            s.run(steps=1000)
            size = float(np.abs(np.asarray(s.grid("q"))).max())
        except Exception as err:  # noqa: BLE001 -- no longer finite: the finding
            size = float("inf")
            print(type(err).__name__)
        print(f"mu {name}, N = {n}: largest rate {w.max():.3e}, slowest decay {rate:.6e} (exact {want:.6e}), "
              f"noise of 1e-3 after 1000 steps {size:.1e}")
        if w.max() > 0 or not size < 1e-2 or abs(rate / want - 1) > 1e-5:
            bad.append(f"{name}, N = {n}: rate {w.max():.2e}, size {size:.1e}")
check(not bad, "; ".join(bad))
passed("4 rows")
