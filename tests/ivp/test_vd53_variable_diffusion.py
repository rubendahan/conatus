"""Diffusion and viscosity that vary between the walls: the discrete operator has no growing mode
the equations do not have, and its slowest rates are those of a Galerkin method.

Oracles (NumPy/SciPy only): Legendre-Galerkin with exact integrals for the scalar, a clamped
streamfunction Galerkin method for the velocity. Both are symmetric: their rates are negative."""
import numpy as np
import pytest
import scipy.linalg as sl
from numpy.polynomial import Polynomial
from numpy.polynomial import legendre as Le

import conatus as cn

LX = 2 * np.pi / 5
MU = {"exp 2z": lambda z: np.exp(2 * z), "exp 5z": lambda z: np.exp(5 * z),
      "step": lambda z: 1 + 0.99 * np.tanh(z / 0.2)}


def scalar_rate(mu, k=0.0, n=60, cuts=(-1.0, 1.0)):
    """Slowest rate of dt(q) = div(mu grad q), q = 0 at the ends (cuts: end points of the quadrature)."""
    x0, w0 = Le.leggauss(4 * n)
    x = np.concatenate([a + (x0 + 1) * (b - a) / 2 for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    w = np.concatenate([w0 * (b - a) / 2 for a, b in zip(cuts[:-1], cuts[1:], strict=True)])
    basis = [Le.Legendre.basis(j + 2) - Le.Legendre.basis(j) for j in range(n)]
    B, D = (np.stack([p.deriv(d)(x) if d else p(x) for p in basis], axis=1) for d in (0, 1))
    K = D.T @ (D * (w * mu(x))[:, None]) + k**2 * B.T @ (B * (w * mu(x))[:, None])
    return -sl.eigh(K, B.T @ (B * w[:, None]), eigvals_only=True)[0]


def stokes_rate(mu, k, n=40):
    """Slowest rate of the flow u = curl(psi) with viscosity mu, stress mu grad(u), no slip."""
    x, w = Le.leggauss(4 * n)
    clamp = Polynomial([1, 0, -2, 0, 1]).convert(kind=Le.Legendre)
    basis = [Le.Legendre.basis(j) * clamp for j in range(n)]
    F = [np.stack([p.deriv(d)(x) if d else p(x) for p in basis], axis=1) for d in range(3)]
    s = 1 / np.linalg.norm(F[1] * np.sqrt(w)[:, None], axis=0)
    F = [f * s for f in F]
    def gram(d, v): return F[d].T @ (F[d] * v[:, None])
    m = mu(x) * w
    return -sl.eigh(gram(2, m) + 2 * k**2 * gram(1, m) + k**4 * gram(0, m), gram(1, w) + k**2 * gram(0, w),
                    eigvals_only=True)[0]


def growing(gm):
    """Largest real part > 0 among the eigenvalues near s, for s over twelve decades (dense, scaled)."""
    M, L = gm.M.toarray(), gm.L.toarray()
    best = 0.0
    for s in 10.0 ** np.arange(-2, 10):
        K = L + s * M
        r = 1 / np.abs(K).max(axis=1)
        w = np.linalg.eigvals(np.linalg.solve(K * r[:, None], M * r[:, None]))
        with np.errstate(all="ignore"):
            lam = s - 1 / w
        near = np.isfinite(lam) & (np.abs(lam - s) < 10 * s) & (lam.real > 0.01 * s)
        best = max(best, lam[near].real.max(initial=0.0))
    return best


def slowest(gm, target):
    """Eigenvalue nearest to ``target``."""
    M, L, s = gm.M.toarray(), gm.L.toarray(), 0.99 * target
    w = np.linalg.eigvals(np.linalg.solve(L + s * M, M))
    return s - 1 / w[np.argmax(np.abs(w))]


def scalar(mu, geometry=None, walls=None):
    m = cn.Model(geometry or cn.Box(x=cn.periodic(LX), z=cn.walls(-1, 1)))
    m.scalar("q")
    m.given(mu=mu)
    m.equations("dt(q) - div(mu*grad(q)) = 0")
    (walls or (lambda m: m.at("walls", q=0)))(m)
    return m


def noise(x, z):
    return 1e-3 * np.random.default_rng(1).standard_normal(np.broadcast(x, z).shape)


@pytest.mark.parametrize("name", MU)
@pytest.mark.parametrize("n", [24, 48, 96])
def test_scalar_has_no_growing_mode_and_the_right_rate(name, n):
    if name == "step" and n < 96:
        pytest.skip("the step is not resolved on 48 points: refused")
    plan = scalar(MU[name]).simulate((8, n), scheme="RK222", dt=1e-3).plan
    for g, k in zip(plan.groups[:3], (0.0, 5.0, 10.0), strict=False):
        gm = plan.matrices(g)
        assert growing(gm) == 0.0
        want = scalar_rate(MU[name], k)
        assert slowest(gm, want) == pytest.approx(want, rel=1e-6 if n >= 48 else 1e-3)


@pytest.mark.parametrize("walls", ["flux", "mixed", "radiation"])
def test_scalar_other_conditions(walls):
    at = {"flux": lambda m: m.at("walls", "dz(q) = 0"),
          "mixed": lambda m: (m.at("bottom", q=0), m.at("top", "dz(q) = 0")),
          "radiation": lambda m: (m.at("bottom", "q - dz(q) = 0"), m.at("top", "q + dz(q) = 0"))}[walls]
    for n in (24, 48):
        plan = scalar(MU["exp 2z"], walls=at).simulate((8, n), scheme="RK222", dt=1e-3).plan
        assert [growing(plan.matrices(g)) for g in plan.groups[:3]] == [0.0] * 3


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2"])
def test_marching_from_noise_decays(scheme):
    s = scalar(MU["exp 2z"]).simulate((8, 32), scheme=scheme, dt=1e-5)
    s.initial(q=noise, check=False)
    s.run(steps=100)
    first = np.abs(np.asarray(s.grid("q"))).max()
    s.run(steps=300)
    assert np.abs(np.asarray(s.grid("q"))).max() < first


@pytest.mark.parametrize("name", MU)
def test_velocity(name):
    """With a small factor on div(u), so that the tau of continuity plays no part."""
    n, nu = 72 if name == "step" else 48, 1e-2
    m = cn.Model(cn.Box(x=cn.periodic(LX), z=cn.walls(-1, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(mu=lambda z: nu * MU[name](z))
    m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "0.01*div(u) = 0")
    m.at("walls", u=0)
    plan = m.simulate((8, n), scheme="RK222", dt=1e-3).plan
    for g, k in zip(plan.groups[1:3], (5.0, 10.0), strict=False):
        gm = plan.matrices(g)
        assert growing(gm) == 0.0
        want = nu * stokes_rate(MU[name], k)
        assert slowest(gm, want) == pytest.approx(want, rel=1e-5)


def test_two_pieces():
    n = 48
    m = scalar(MU["exp 5z"], cn.Box(x=cn.periodic(LX), z=cn.walls(-1, 0, 1)))
    plan = m.simulate((8, (n, n)), scheme="RK222", dt=1e-3).plan
    for g, k in zip(plan.groups[:2], (0.0, 5.0), strict=False):
        assert growing(plan.matrices(g)) == 0.0
        want = scalar_rate(MU["exp 5z"], k)
        assert slowest(plan.matrices(g), want) == pytest.approx(want, rel=1e-7)


def test_mapped_domain():
    """Flat map: the rates of the plain box. Wavy map: no growing mode."""
    for wave, bottom in ((0, lambda x: -1 + 0 * x), (1, lambda x: -1 + 0.1 * np.cos(5 * x))):
        box = cn.MappedBox(x=cn.periodic(LX), z=cn.between(bottom=bottom, top=1))
        gm = scalar(MU["exp 2z"], box).simulate((16 if wave else 8, 24), scheme="RK222", dt=1e-3).plan.matrices()
        assert growing(gm) == 0.0
        if not wave:
            assert slowest(gm, scalar_rate(MU["exp 2z"])) == pytest.approx(scalar_rate(MU["exp 2z"]), rel=1e-6)


def test_the_two_sides_of_the_split_agree():
    """The same diffusion written implicit, and half implicit half explicit: both sides are the same
    operator up to truncation, so the runs agree better and better with N (smooth data, which
    satisfies the equation at the walls)."""
    def run(n, text, **given):
        m = cn.Model(cn.Box(z=cn.walls(-1, 1)))
        m.scalar("q")
        m.given(**given)
        m.equations(text)
        m.at("walls", q=0)
        s = m.simulate(n, scheme="RK222", dt=5e-7)
        s.initial(q=lambda z: (1 - z**2)**3)
        s.run(steps=400)
        return np.asarray(s.grid("q"))
    off = [np.abs(run(n, "dt(q) - div(mu*grad(q)) = 0", mu=lambda z: np.exp(2 * z))
                  - run(n, "dt(q) - div(half*grad(q)) = explicit(div(half*grad(q)))",
                        half=lambda z: 0.5 * np.exp(2 * z))).max() for n in (18, 32)]
    assert off[0] < 1e-3
    assert off[1] < 1e-8


def test_a_new_value_of_a_parameter_is_used():
    """The matrices are linear in a parameter that multiplies the diffusion."""
    def matrices(c):
        m = cn.Model(cn.Box(z=cn.walls(-1, 1)), c=c)
        m.scalar("q")
        m.given(mu=lambda z: np.exp(2 * z))
        m.equations("dt(q) - c*dz(mu*dz(q)) = 0")
        m.at("walls", q=0)
        return m.simulate(24, scheme="RK222", dt=1e-3).plan.matrices().L.toarray()[:24, :24]
    np.testing.assert_allclose(matrices(3.0), 3 * matrices(1.0), rtol=1e-13, atol=0)


@pytest.mark.parametrize("walls", ["no condition", "dz(q) = 0"])
def test_a_coefficient_that_vanishes_at_both_walls(walls):
    """mu = 1 - z**2, Legendre's equation: rates -n(n+1). Nothing is divided by mu, and the
    projection does not depend on it: no growing mode, slowest rates right."""
    from conatus.expert import IVP, CartesianCoordinates, Chebyshev, Domain, Field, diff, discretize, dt
    n = 48
    if walls == "no condition":
        cs = CartesianCoordinates("z")
        z = cs["z"]
        D = Domain(cs, [Chebyshev(z, n, (-1, 1), dealias=1.5)])
        q, mu = Field("q", D), Field("mu", D)
        pb = IVP([q])
        pb.add_equation((dt(q) - diff(mu * diff(q, z), z), 0))
        gm = discretize(pb, ncc={mu: lambda z: 1 - z**2}).matrices()
    else:
        m = scalar(lambda z: 1 - z**2, cn.Box(z=cn.walls(-1, 1)), lambda m: m.at("walls", walls))
        gm = m.simulate(n, scheme="RK222", dt=1e-3).plan.matrices()
    assert growing(gm) == 0
    for k in (1, 2, 3):
        # q' = 0 is not a property of the Legendre polynomials: it costs O(1/n**2)
        assert slowest(gm, -k * (k + 1)) == pytest.approx(-k * (k + 1), rel=1e-9 if walls == "no condition" else 1e-2)
