"""Rows of an equation whose highest derivative has a coefficient that varies between the walls.

Oracle: the residual of each Chebyshev polynomial is expanded with numpy.polynomial, cut at N terms
in T, and compared as values with the assembled rows (Gegenbauer values from SciPy). An equation
without such a coefficient, or whose taus are already in the space of its rows, keeps its matrices."""
import numpy as np
import pytest
from numpy.polynomial import chebyshev as Ch
from scipy.special import eval_gegenbauer

import conatus as cn
from conatus.discretize import discretize
from conatus.discretize.projection import size_projection
from conatus.expert import EVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp, lift


def _interpolant(f, n):
    """Chebyshev coefficients of the interpolant of f on the n Gauss points."""
    x = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    return np.linalg.solve(Ch.chebvander(x, n - 1), f(x))


def _pad(c, n):
    return np.concatenate([c, np.zeros(max(n - len(c), 0))])[:n]


FORMS = {
    "div": ("dt(q) - dz(mu*dz(q)) = 0", lambda a, u: Ch.chebder(Ch.chebmul(a, Ch.chebder(u)))),
    "mulap": ("dt(q) - mu*dz(dz(q)) = 0", lambda a, u: Ch.chebmul(a, Ch.chebder(u, 2))),
}


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("n", [17, 32])
def test_rows_are_the_whole_residual_cut_in_chebyshev(form, n):
    text, exact = FORMS[form]
    mu = _interpolant(lambda z: np.exp(2 * z), n)
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)))
    m.scalar("q")
    m.given(mu=lambda z: Ch.chebval(z, mu))
    m.equations(text)
    m.at("walls", q=0)
    gm = m.simulate(n, scheme="RK222", dt=1.0).plan.matrices()
    L = gm.L.toarray()[:n, :n]
    t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    V = np.stack([eval_gegenbauer(k, 2, t) for k in range(n)], axis=1)
    want = np.stack([-Ch.chebval(t, _pad(exact(mu, np.eye(n)[j]), n)) for j in range(n)], axis=1)
    np.testing.assert_allclose(V @ L, want, rtol=0, atol=1e-11 * np.abs(want).max())


def test_projection_is_the_conversion_of_the_kept_terms():
    """[I, -U12 U22^-1] U c is U11 times the first n of the coefficients c (dense check)."""
    from conatus.discretize import ultraspherical as us
    n, extra = 12, 9
    for level, lam in ((0, 1), (0, 2), (1, 2), (0, 4), (2, 4)):
        U = us.conversion_chain(n + extra, level, lam).toarray()
        got = size_projection(n, extra, level, lam) @ U
        np.testing.assert_allclose(got[:, :n], U[:n, :n], atol=1e-13 * np.abs(U).max())
        np.testing.assert_allclose(got[:, n:], 0, atol=1e-12 * np.abs(U).max())
    assert (size_projection(n, 0, 0, 2) != np.eye(n)).sum() == 0
    assert (size_projection(n, extra, 2, 2).toarray() == np.eye(n, n + extra)).all()


def _model(eqs, given=None, geometry=None):
    m = cn.Model(geometry or cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)))
    m.scalar("q")
    if given:
        m.given(**given)
    m.equations(*eqs)
    m.at("walls", q=0)
    return m


CASES = [
    ("dt(q) - lap(q) = 0", False), ("dt(q) - div(mu*grad(q)) = 0", True), ("dt(q) - mu*lap(q) = 0", True),
    ("dt(q) + mu*dx(q) - lap(q) = 0", False),                # advection by a profile
    ("mu*dt(q) - lap(q) = 0", False), ("dt(q) - lap(q) - mu*dz(q) = 0", False),
    ("dt(q) - lap(q) - dx(mu*dx(q)) = 0", False),            # varies, but not under d2/dz2
    ("dt(q) - lap(mu*q) = 0", False),                        # an equation for mu*q
    ("dt(q) - lap(mu*q) - div(mu*grad(q)) = 0", True),
]


@pytest.mark.parametrize("text, projected", CASES)
def test_only_a_varying_top_coefficient_is_concerned(text, projected):
    given = {"mu": lambda z: np.exp(z)} if "mu" in text else None
    plan = _model([text], given).simulate((8, 24), scheme="RK222", dt=0.1).plan
    assert [p is not None for p in plan._projected].count(True) == projected
    assert ("projected on the taus' family" in plan.explain()) == projected


@pytest.mark.parametrize("geometry, n", [(None, (8, 24)), (cn.Box(z=cn.walls(-1, 0.3, 1)), (24, 16)), (cn.MappedBox(
    x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: -1 + 0.1 * np.cos(x), top=1)), (16, 24))])
def test_a_function_that_returns_a_constant_is_a_constant(geometry, n):
    """Same path as a number; the values decide, not the text of the function."""
    text = "dt(q) - div(mu*grad(q)) = 0"
    def plan(f):
        return _model([text], {"mu": f}, geometry).simulate(n, scheme="RK222", dt=0.1).plan
    def whole(f):
        p = plan(f)
        got = p._projected if hasattr(p, "_projected") else p._read_projections()[0]
        return any(level is not None for level in got)
    assert not whole(lambda z: 0 * z + 0.3)
    assert whole(lambda z: 0.3 + 1e-9 * z)


def test_a_jump_between_two_constants_keeps_its_rows():
    """Constant in each piece: no product is cut, nothing to project."""
    box = cn.Box(z=cn.walls(-1, 0.3, 1))
    m = _model(["dt(q) - div(mu*grad(q)) = 0"], {"mu": lambda z: np.where(z < 0.3, 1.0, 5.0)}, box)
    assert m.simulate((24, 16), scheme="RK222", dt=0.1).plan._projected.count(None) == len(
        m.simulate((24, 16), scheme="RK222", dt=0.1).plan._projected)


def test_taus_in_the_space_of_the_rows_are_left_alone():
    """The conditions lifted in C^(2) on second-order rows: nothing to project."""
    cs = CartesianCoordinates("z")
    for level, want in ((0, 0), (1, 1), (2, None)):
        b = Chebyshev(cs["z"], 24, (-1, 1), dealias=1)
        D = Domain(cs, [b])
        z, s = cs["z"], Parameter("s")
        q, mu = Field("q", D), Field("mu", D)
        t1, t2 = Field("t1", D.without(z)), Field("t2", D.without(z))
        pb = EVP([q, t1, t2], eigenvalue=s)
        pb.add_equation((s * q - diff(mu * diff(q, z), z) + lift(t1, b, -1, lam=level) + lift(t2, b, -2, lam=level), 0))
        pb.add_equation((interp(q, z, -1), 0))
        pb.add_equation((interp(q, z, 1), 0))
        assert discretize(pb, ncc={mu: lambda z: np.exp(z)})._projected[0] == want


def test_each_piece_is_projected():
    """Two pieces: every block of the rows is the T expansion of its own piece."""
    n = (18, 21)
    m = _model(["dt(q) - dz(mu*dz(q)) = 0"], {"mu": lambda z: np.exp(2 * z)}, cn.Box(z=cn.walls(-1, 0.5, 1)))
    gm = m.simulate(n, scheme="RK222", dt=1.0).plan.matrices()
    ends, o = (-1, 0.5, 1), 0
    for k, size in enumerate(n):
        a, b = ends[k:k + 2]
        mu = _interpolant(lambda t, a=a, b=b: np.exp(2 * (a + (t + 1) * (b - a) / 2)), size)
        t = np.cos(np.pi * (np.arange(size) + 0.5) / size)
        V = np.stack([eval_gegenbauer(j, 2, t) for j in range(size)], axis=1)
        want = np.stack([-(2 / (b - a))**2 * Ch.chebval(t, _pad(FORMS["div"][1](mu, np.eye(size)[j]), size))
                         for j in range(size)], axis=1)
        got = V @ gm.L.toarray()[o:o + size, o:o + size]
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-11 * np.abs(want).max())
        o += size
