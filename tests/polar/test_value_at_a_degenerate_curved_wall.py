"""A value imposed at a curved wall where the diffusion vanishes: refused as between flat walls; the centre of a
disk or a ball is no wall, and nothing is said there."""
import warnings

import numpy as np
import pytest
from scipy.linalg import eigh

import conatus as cn
from conatus.errors import BoundaryConditionError, CorrectnessWarning

DIV, LAP = "dt(q) - div(mu*grad(q)) = 0", "dt(q) - mu*lap(q) = 0"
SUM = "dt(q) - mu*lap(q) - grad(mu)@grad(q) = 0"            # DIV written out: a shell takes lap(q) only
SHAPES = {"annulus": (lambda: cn.Annulus(1.0, 2.0), (8, 24)), "shell": (lambda: cn.Shell(1.0, 2.0), (4, 4, 24)),
          "disk": (lambda: cn.Disk(2.0), (8, 24)), "ball": (lambda: cn.Ball(2.0), (4, 4, 24))}


def build(shape, mu, form=DIV, conditions=None, N=None):
    geometry, size = SHAPES[shape]
    m = cn.Model(geometry())
    m.scalar("q")
    m.given(mu=(lambda phi, r: mu(r) + 0 * phi) if len(size) == 2 else (lambda phi, theta, r: mu(r) + 0 * phi + 0 * theta))
    m.equations(form)
    hollow = shape in ("annulus", "shell")
    for place, text in (conditions or {"walls" if hollow else "wall": "q = 0"}).items():
        m.at(place, text)
    return m.simulate(N or size, scheme="RK222", dt=1e-3)


def silent(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        sim = build(*args, **kw)
    assert sim.plan._walls_not_read == []                       # silence is a verdict
    return sim


@pytest.mark.parametrize("shape, mu, place", [
    ("annulus", lambda r: r - 1, 1), ("annulus", lambda r: 2 - r, 2), ("shell", lambda r: r - 1, 1),
    ("shell", lambda r: 2 - r, 2), ("disk", lambda r: 4 - r**2, 2), ("ball", lambda r: 4 - r**2, 2)])
def test_refused_at_a_wall(shape, mu, place):
    with pytest.raises(BoundaryConditionError, match=f"q at r = {place} cannot be imposed|at r = {place} "):
        build(shape, mu, SUM if shape == "shell" else DIV)


@pytest.mark.parametrize("shape, mu", [("disk", lambda r: r**2), ("ball", lambda r: r**2), ("annulus", lambda r: r),
                                       ("shell", lambda r: r)])
def test_the_centre_is_no_wall(shape, mu):
    silent(shape, mu, SUM if shape == "shell" else DIV)


def test_the_other_form_and_the_other_condition_are_accepted():
    silent("annulus", lambda r: r - 1, LAP)
    silent("annulus", lambda r: r - 1, conditions={"inner": "dr(q) = 0", "outer": "q = 0"})
    with pytest.warns(CorrectnessWarning, match="the equation itself gives the value"):
        build("annulus", lambda r: (r - 1)**2)
    with pytest.warns(CorrectnessWarning, match="do not resolve the layer"):
        build("annulus", lambda r: 1e-4 + r - 1)


def test_no_slip_in_an_annulus():
    m = cn.Model(cn.Annulus(1.0, 2.0))
    m.velocity("u")
    m.pressure("p")
    m.given(mu=lambda phi, r: r - 1 + 0 * phi)
    m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0")
    m.at("walls", u=0)
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        m.simulate((8, 24), scheme="RK222", dt=1e-3)


def galerkin_rate(n=40):
    """Slowest rate of dt(q) = (1/r) (r (r - 1) q')' on 1 < r < 2 with q(2) = 0 and no condition at r = 1
    (Legendre polynomials times (2 - r), exact quadrature)."""
    from numpy.polynomial import legendre as Le
    x, w = Le.leggauss(2 * n + 4)
    r, w = (3 + x) / 2, w / 2
    B = np.stack([Le.Legendre.basis(j)(x) * (2 - r) for j in range(n)], axis=1)
    D = np.stack([2 * Le.Legendre.basis(j).deriv()(x) * (2 - r) - Le.Legendre.basis(j)(x) for j in range(n)], axis=1)
    return -eigh(D.T @ (D * (w * r * (r - 1))[:, None]), B.T @ (B * (w * r)[:, None]), eigvals_only=True)[0]


def test_the_condition_that_the_message_offers_is_right():
    """dr(q) = 0 at the degenerate wall: the slowest rate converges to that of the Galerkin method as 1/N^2."""
    exact, error = galerkin_rate(), []
    np.testing.assert_allclose(galerkin_rate(30), exact, rtol=1e-10)
    for N in (24, 48):
        p = build("annulus", lambda r: r - 1, conditions={"inner": "dr(q) = 0", "outer": "q = 0"}, N=(8, N)).plan
        g = p.matrices(next(g for g in p.groups if g.m == 0))
        w = np.linalg.eigvals(np.linalg.solve(g.L.toarray(), g.M.toarray()))        # 1 / decay rate
        error.append(abs(-1 / w[np.argmax(np.abs(w))] - exact) / abs(exact))
    assert error[0] < 0.02 and error[1] < 0.35 * error[0], error
