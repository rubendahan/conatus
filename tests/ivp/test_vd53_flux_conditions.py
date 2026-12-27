"""Conditions that hold a coefficient varying between the walls: a flux mu*dz(q), a stress, an integral.

The condition imposed is the one written: its rows are those of the same condition with the numbers mu(-1),
mu(1). No mode grows, and long runs follow a Legendre-Galerkin solution, where a flux is a natural condition
(d/dt (v, q) = -(mu v', q') + the flux through the walls: symmetric, so nothing can grow)."""
import re

import numpy as np
import pytest
import scipy.linalg as sl
from numpy.polynomial import legendre as Le
from test_vd53_variable_diffusion import LX, growing, slowest

import conatus as cn
from conatus.discretize import discretize
from conatus.expert import EVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, integ, interp, lift


def mu(z):
    return np.exp(2 * z)


def ka(z):
    return 2 + np.sin(z)


EQ = "dt(q) - div(mu*grad(q)) = 0"
A, B = float(mu(-1.0)), float(mu(1.0))
KA, KB = float(ka(-1.0)), float(ka(1.0))
# name: (condition at the bottom, at the top, the same with numbers, (robin at -1, at 1, flux given at 1) or None)
KINDS = {
    "flux": ("mu*dz(q) = 0", "mu*dz(q) = 0", ("dz(q) = 0", "dz(q) = 0"), (0, 0, 0)),
    "flux at the top": ("dz(q) = 0", "mu*dz(q) = 0", ("dz(q) = 0", "dz(q) = 0"), (0, 0, 0)),
    "Robin": ("mu*dz(q) - ka*q = 0", "mu*dz(q) + ka*q = 0",
              (f"{A!r}*dz(q) - {KA!r}*q = 0", f"{B!r}*dz(q) + {KB!r}*q = 0"), (KA, KB, 0)),
    "data": ("mu*dz(q) - q = 0", "mu*dz(q) + q = 0.7", (f"{A!r}*dz(q) - q = 0", f"{B!r}*dz(q) + q = 0.7"), (1, 1, 0.7)),
    "three factors": ("ka*mu*dz(q) = 0", "ka*(mu*(dz(q) + ka*q)) = 0", ("dz(q) = 0", f"dz(q) + {KB!r}*q = 0"),
                      (0, B * KB, 0)),
}


def model(low, high, eq=EQ, geometry=None):
    m = cn.Model(geometry or cn.Box(z=cn.walls(-1, 1)))
    m.scalar("q")
    given = {"mu": mu, "ka": ka, "zz": lambda z: z}          # a field that no equation uses is refused
    given = {k: f for k, f in given.items() if re.search(rf"\b{k}\b", " ".join((eq, low, high)))}
    if given:
        m.given(**given)
    m.equations(eq)
    m.at("bottom", low)
    m.at("top", high)
    return m


class Galerkin:
    """dt(q) = (mu q')', flux mu q' = a q at -1, = g - b q at 1, on Legendre polynomials."""

    def __init__(self, a, b, g, n=60):
        x, w = Le.leggauss(4 * n)
        V, D = Le.legvander(x, n - 1), np.stack([Le.legval(x, Le.legder(c)) for c in np.eye(n)], axis=1)
        lo, hi = Le.legvander(np.array([-1.0, 1.0]), n - 1)
        self.G = V.T @ (V * w[:, None])
        self.K = D.T @ (D * (w * mu(x))[:, None]) + a * np.outer(lo, lo) + b * np.outer(hi, hi)
        self.load, self.project = g * hi, lambda f: V.T @ (w * f(x))

    def rate(self):
        """The slowest decay; the constant, which a problem with two zero fluxes keeps, is left out."""
        w = sl.eigh(self.K, self.G, eigvals_only=True)
        return -w[w > 1e-8 * w[5]][0]

    def at(self, t, f, z):
        """The solution at time t from q = f."""
        w, X = sl.eigh(self.K, self.G)
        c, load = X.T @ self.project(f), X.T @ self.load
        flat = np.abs(w) * t < 1e-10
        gain = np.where(flat, t, -np.expm1(-w * t) / np.where(flat, 1, w))
        return Le.legval(z, X @ (np.exp(-w * t) * c + gain * load))


def condition_rows(plan, group=None):
    gm = plan.matrices(group) if group is not None else plan.matrices()
    R = gm.L.toarray()[[r[2] == "boundary" for r in gm.rows]]
    return R / np.abs(R).max(axis=1, keepdims=True)


@pytest.mark.parametrize("n", [24, 33, 48, 65])
@pytest.mark.parametrize("kind", KINDS)
def test_the_condition_is_the_one_written(kind, n):
    low, high, (low0, high0), gal = KINDS[kind]
    plan = model(low, high).simulate(n, scheme="RK222", dt=1e-3).plan
    want = condition_rows(model(low0, high0).simulate(n, scheme="RK222", dt=1e-3).plan)
    np.testing.assert_allclose(condition_rows(plan), want, atol=1e-10)
    assert growing(plan.matrices()) == 0.0
    rate = Galerkin(*gal).rate()
    assert slowest(plan.matrices(), rate) == pytest.approx(rate, rel=1e-6)


@pytest.mark.parametrize("scheme, dt", [("RK222", 1e-3), ("SBDF2", 1e-4)])
@pytest.mark.parametrize("n", [24, 33])
@pytest.mark.parametrize("kind", KINDS)
def test_long_run(kind, n, scheme, dt):
    low, high, _, gal = KINDS[kind]
    def f(z):                                # meets the conditions, so that no layer starts at the walls
        return (1 - z * z)**4 * (1 + z) + gal[2] * ((1 + z) / 2)**2 * (2 - z)
    s = model(low, high).simulate(n, scheme=scheme, dt=dt).initial(q=f, check=False)
    z, exact = np.ravel(s.coordinate("z")), Galerkin(*gal)
    done = 0
    for steps in (1000, 12000):
        s.run(steps=steps - done)
        done = steps
        assert np.abs(np.ravel(s.grid("q")) - exact.at(steps * dt, f, z)).max() < 2e-4


@pytest.mark.parametrize("eq", ["dt(q) - mu*lap(q) = 0", "dt(q) - lap(q) = 0"])
def test_other_equations(eq):
    """mu*lap(q), and a constant diffusion: the flux condition is dz(q) = 0."""
    for n in (24, 33, 48):
        a, b = (model(c, c, eq).simulate(n, scheme="RK222", dt=1e-3).plan for c in ("mu*dz(q) = 0", "dz(q) = 0"))
        np.testing.assert_allclose(condition_rows(a), condition_rows(b), atol=1e-11)
        assert growing(a.matrices()) == 0.0


@pytest.mark.parametrize("n", [32, 48, 49])
@pytest.mark.parametrize("top", ["q = 0", "m*dz(q) = 0"])
def test_only_the_condition_has_a_coefficient(top, n):
    """A constant diffusion on -0.5..1.3 and a coefficient that grows by 1e3 in the conditions alone: cosines."""
    m = cn.Model(cn.Box(z=cn.walls(-0.5, 1.3)), nu=0.3)
    m.scalar("q")
    m.given(m=lambda z: np.exp(6.9 * (z + 0.5) / 1.8))
    m.equations("dt(q) - nu*lap(q) = 0")
    m.at("bottom", "m*dz(q) = 0")
    m.at("top", top)
    gm = m.simulate(n, scheme="RK222", dt=1e-3).plan.matrices()
    want = -0.3 * (np.pi / 1.8 * (0.5 if top == "q = 0" else 1.0))**2
    assert growing(gm) == 0.0
    assert slowest(gm, want) == pytest.approx(want, rel=1e-7)


@pytest.mark.parametrize("n", [24, 33])
def test_stress_condition(n):
    """w = 0 and mu*(dz(u) + dx(w)) = 0 at the walls: free slip, a natural condition for the streamfunction."""
    m = cn.Model(cn.Box(x=cn.periodic(LX), z=cn.walls(-1, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(mu=mu)
    m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0")
    m.at("walls", "u@ez = 0", "mu*(dz(u@ex) + dx(u@ez)) = 0")
    plan = m.simulate((8, n), scheme="RK222", dt=1e-3).plan
    x, w = Le.leggauss(200)
    basis = [Le.Legendre.basis(j + 2) - Le.Legendre.basis(j) for j in range(40)]
    F = [np.stack([p.deriv(d)(x) if d else p(x) for p in basis], axis=1) for d in range(3)]
    def gram(d, v): return F[d].T @ (F[d] * v[:, None])
    for g, k in zip(plan.groups[1:3], (5.0, 10.0), strict=True):
        r = mu(x) * w
        want = -sl.eigh(gram(2, r) + 2 * k**2 * gram(1, r) + k**4 * gram(0, r), gram(1, w) + k**2 * gram(0, w),
                        eigvals_only=True)[0]
        assert growing(plan.matrices(g)) == 0.0
        assert slowest(plan.matrices(g), want) == pytest.approx(want, rel=1e-5 if n > 24 else 1e-3)


@pytest.mark.parametrize("n", [(16, 16), (17, 24)])
def test_pieces(n):
    """A smooth coefficient cut in two pieces, its flux continuous at the interface and zero at the walls."""
    plan = model("mu*dz(q) = 0", "mu*dz(q) = 0", geometry=cn.Box(z=cn.walls(-1, 0.2, 1))).simulate(
        n, scheme="RK222", dt=1e-3).plan
    assert growing(plan.matrices()) == 0.0
    rate = Galerkin(0, 0, 0).rate()
    assert slowest(plan.matrices(), rate) == pytest.approx(rate, rel=1e-6)


def test_mapped_domain():
    """Curved wall: mu*dz(q) = 0 has the rates of dz(q) = 0."""
    box = cn.MappedBox(x=cn.periodic(LX), z=cn.between(bottom=lambda x: -1 + 0.05 * np.cos(5 * x), top=1))
    a, b = (model(c, c, geometry=box).simulate((16, 24), scheme="RK222", dt=1e-3).plan.matrices()
            for c in ("mu*dz(q) = 0", "dz(q) = 0"))
    assert growing(a) == 0.0
    rate = slowest(b, Galerkin(0, 0, 0).rate())
    assert slowest(a, rate.real) == pytest.approx(rate, rel=1e-6)


def test_steady_problem():
    """-(mu q')' + q = 1 + z with a given flux, against the Galerkin solution."""
    m = model("mu*dz(q) - q = 0", "mu*dz(q) + q = 0.7", "-div(mu*grad(q)) + q = 1 + zz")
    g = Galerkin(1, 1, 0.7)
    for n in (24, 33):
        s = m.solve(n)
        z = np.ravel(s.coordinate("z"))
        want = Le.legval(z, np.linalg.solve(g.K + g.G, g.project(lambda x: 1 + x) + g.load))
        assert np.abs(np.ravel(s.grid("q")) - want).max() < 1e-7


@pytest.mark.parametrize("n", [24, 33])
def test_integral_condition_and_eigenvalues(n):
    """integ(mu*q) = 0 beside a value: the row is the integral of the product with each polynomial; and the
    eigenvalues with a flux condition."""
    cs = CartesianCoordinates("z")
    z, s = cs["z"], Parameter("s")
    b = Chebyshev(z, n, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    q, m = Field("q", D), Field("mu", D)
    t1, t2 = Field("t1", D.without(z)), Field("t2", D.without(z))
    x, w = Le.leggauss(200)
    T = np.cos(np.arange(n) * np.arccos(x)[:, None])
    for flux in (False, True):
        pb = EVP([q, t1, t2], eigenvalue=s)
        pb.add_equation((s * q - diff(m * diff(q, z), z) + lift(t1, b, -1) + lift(t2, b, -2), 0))
        pb.add_equation((interp(m * diff(q, z), z, -1) if flux else interp(q, z, -1), 0))
        pb.add_equation((interp(m * diff(q, z), z, 1) if flux else integ(m * q, z), 0))
        gm = discretize(pb, ncc={m: mu}).matrices()
        if flux:
            rate = Galerkin(0, 0, 0).rate()
            assert growing(gm) == 0.0
            assert slowest(gm, rate) == pytest.approx(rate, rel=1e-6)
        else:
            np.testing.assert_allclose(gm.L.toarray()[n + 1, :n], (w * mu(x)) @ T, atol=1e-11)
