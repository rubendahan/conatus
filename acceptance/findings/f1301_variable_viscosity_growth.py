"""F1301: a flow between walls with a smooth viscosity that varies between them grew.

Stokes flow, stress mu grad(u), mu = 1e-2 exp(2z), no slip, horizontal wavenumbers 5 and 10: every rate is
negative (oracle: a clamped streamfunction Galerkin method, symmetric). 0.01*div(u) = 0 is written for
div(u) = 0 so that another cause of growth, the tau term of continuity, plays no part.
Control: a constant viscosity.
"""
import numpy as np
import scipy.linalg as sl
from _acceptance import check, passed, start
from numpy.polynomial import Polynomial
from numpy.polynomial import legendre as Le

start(1301, "a flow whose viscosity varies between the walls decays")
import conatus as cn  # noqa: E402


def oracle(mu, k, n=36):
    x, w = Le.leggauss(4 * n)
    clamp = Polynomial([1, 0, -2, 0, 1]).convert(kind=Le.Legendre)
    F = [np.stack([(Le.Legendre.basis(j) * clamp).deriv(d)(x) if d else (Le.Legendre.basis(j) * clamp)(x)
                   for j in range(n)], 1) for d in range(3)]
    s = 1 / np.linalg.norm(F[1] * np.sqrt(w)[:, None], axis=0)
    G = [lambda v, f=f * s: f.T @ (f * v[:, None]) for f in F]
    m = mu(x) * w
    return -sl.eigh(G[2](m) + 2 * k**2 * G[1](m) + k**4 * G[0](m), G[1](w) + k**2 * G[0](w), eigvals_only=True)[0]


bad = []
for name, mu in (("constant", lambda z: 1e-2 + 0 * z), ("1e-2 exp(2z)", lambda z: 1e-2 * np.exp(2 * z))):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 5), z=cn.walls(-1, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(mu=mu)
    m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "0.01*div(u) = 0")
    m.at("walls", u=0)
    s = m.simulate((8, 32), scheme="RK222", dt=2e-3)
    rates = []
    for g, k in zip(s.plan.groups[1:3], (5.0, 10.0), strict=True):
        A = s.plan.matrices(g)
        want = oracle(mu, k)
        w = np.linalg.eigvals(np.linalg.solve(A.L.toarray() + 0.99 * want * A.M.toarray(), A.M.toarray()))
        rates.append((0.99 * want - 1 / w[np.argmax(np.abs(w))]).real / want - 1)
    s.initial(u=lambda x, z: 1e-3 * np.random.default_rng(1).standard_normal((2,) + np.broadcast(x, z).shape), check=False)
    try:
        s.run(steps=1000)
        size = float(np.abs(np.asarray(s.grid("u"))).max())
    except Exception as err:  # noqa: BLE001 -- no longer finite: the finding
        size = float("inf")
        print(type(err).__name__)
    print(f"mu {name}: slowest rates off by {rates[0]:.1e}, {rates[1]:.1e}; noise of 1e-3 after 1000 steps {size:.1e}")
    if not size < 1e-2 or max(map(abs, rates)) > 1e-4:
        bad.append(f"{name}: size {size:.1e}, rates {rates}")
check(not bad, "; ".join(bad))
passed("2 rows")
