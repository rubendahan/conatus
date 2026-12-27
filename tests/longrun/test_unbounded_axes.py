"""Long runs on a line and a half line with a coefficient that grows with the coordinate, against closed forms.

``dt(q) = nu q'' + s c y q'`` (s = 1: a flow towards the wall, s = -1: away from it) keeps the form ``q = A(t) y^j
exp(-a(t) y^2)``, with j = 0 (flux 0 at the wall) or j = 1 (value 0). With C = s c and u = 1 + 2 nu a0 (exp(2 C t) - 1) / C:
``a = a0 exp(2 C t) / u`` and ``A = u^(-1/2)`` (j = 0) or ``u^(-3/2) exp(C t)`` (j = 1)."""
import numpy as np
import pytest
import scipy.linalg as sl

import conatus as cn

NU, C, A0 = 0.1, 0.5, 1.0
#: Largest error over 12000 steps, over the size of the start (1 at most): the truncation at N modes.
#: The outflow widens the solution like exp(c t), beyond any grid: it runs to t = 1.2, the inflow to t = 12.
BAR = 1e-5


def exact(y, t, j, s):
    rate = s * C
    u = 1 + 2 * NU * A0 * np.expm1(2 * rate * t) / rate
    size = u**-0.5 if j == 0 else u**-1.5 * np.exp(rate * t)
    return size * y**j * np.exp(-A0 * np.exp(2 * rate * t) / u * y * y)


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2"])
@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "explicit"])
@pytest.mark.parametrize("s", [1, -1], ids=["inflow", "outflow"])
@pytest.mark.parametrize("j", [0, 1], ids=["flux", "value"])
@pytest.mark.parametrize("axis", ["half line", "line"])
def test_growing_coefficient(axis, j, s, explicit, scheme):
    half = axis == "half line"
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.25) if half else cn.line(scale=0.5 if s > 0 else 1.0)), nu=NU, c=C)
    m.scalar("q")
    m.given(Z=lambda y: y)
    sign, other = ("-", "") if s > 0 else ("+", "-")
    m.equations(f"dt(q) - nu*lap(q) = explicit({other}c*Z*dy(q))" if explicit else f"dt(q) - nu*lap(q) {sign} c*Z*dy(q) = 0")
    if half:
        m.at("wall", "q = 0" if j else "dy(q) = 0")
    sim = m.simulate(64, scheme=scheme, dt=1e-3 if s > 0 else 1e-4).initial(q=lambda y: exact(y, 0.0, j, s), check=False)
    y = np.ravel(sim.coordinate("y"))
    for n in (1000, 11000):
        sim.run(steps=n)
        assert np.abs(np.ravel(sim.grid("q")) - exact(y, sim.t, j, s)).max() < BAR


def finite_interval(mu, j, t, at, n=200, end=30.0):
    """q(t) of dt(q) = nu (mu q')', from y^j exp(-y^2), at the points ``at``: Chebyshev collocation on [0, end], NumPy."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    sign = (-1.0)**np.arange(n + 1)
    c = np.r_[2, np.ones(n - 1), 2] * sign
    D = np.outer(c, 1 / c) / (x[:, None] - x[None] + np.eye(n + 1))
    D = (D - np.diag(D.sum(1))) * 2 / end
    y = (x + 1) * end / 2                                   # y[0]: the far end, y[n]: the wall
    A, inside, walls = NU * D @ np.diag(mu(y)) @ D, np.arange(1, n), [0, n]
    B = np.vstack([np.eye(n + 1)[0], np.eye(n + 1)[n] if j else D[n]])
    lift = -np.linalg.solve(B[:, walls], B[:, inside])
    q = np.zeros(n + 1)
    q[inside] = sl.expm(t * (A[np.ix_(inside, inside)] + A[np.ix_(inside, walls)] @ lift)) @ (y**j * np.exp(-y**2))[inside]
    q[walls] = lift @ q[inside]
    w = np.r_[0.5, np.ones(n - 1), 0.5] * sign / np.where(at[:, None] == y, 1e-300, at[:, None] - y)
    return np.where(at < end, (w @ q) / w.sum(1), 0.0)


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2"])
@pytest.mark.parametrize("j", [0, 1], ids=["flux", "value"])
@pytest.mark.parametrize("way", ["explicit remainder", "finite interval"])
def test_a_coefficient_that_decays(way, j, scheme):
    """mu = 1 + exp(-y) is refused on a half line: the two ways out that the message names are right."""
    def mu(y):
        return 1 + np.exp(-y)

    condition = "q = 0" if j else "dy(q) = 0"
    if way == "finite interval":
        m, N = cn.Model(cn.Box(y=cn.walls(0.0, 20.0)), nu=NU), 96
    else:
        m, N = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)), nu=NU, K=2.0), 64
    m.scalar("q")
    m.given(mu=mu)
    if way == "finite interval":
        m.equations("dt(q) - nu*div(mu*grad(q)) = 0")
        m.at("walls", condition)
    else:
        m.equations("dt(q) - nu*K*lap(q) = explicit(nu*div((mu - K)*grad(q)))")
        m.at("wall", condition)
    sim = m.simulate(N, scheme=scheme, dt=1e-3).initial(q=lambda y: y**j * np.exp(-y**2), check=False)
    sim.run(steps=12000)
    y = np.ravel(sim.coordinate("y"))
    assert np.abs(np.ravel(sim.grid("q")) - finite_interval(mu, j, sim.t, y)).max() < BAR


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2"])
@pytest.mark.parametrize("N", [32, 64])
def test_a_laplacian_as_second_unknown(N, scheme):
    """w = lap(q) beside dt(q) = nu ((0.1 + y^2) w + 12 dy(q)): lost before (rate 38 nu at N = 32); the one equation is the reference."""
    found = []
    for equations in (["dt(q) - nu*(0.1 + Y**2)*w - nu*12*dy(q) = 0", "w - lap(q) = 0"],
                      ["dt(q) - nu*(0.1 + Y**2)*lap(q) - nu*12*dy(q) = 0"]):
        m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)), nu=NU)
        for name in "qw"[:len(equations)]:
            m.scalar(name)
        m.given(Y=lambda y: y)
        m.equations(*equations)
        m.at("wall", "q = 0")
        sim = m.simulate(N, scheme=scheme, dt=1e-3).initial(q=lambda y: y * np.exp(-y**2), check=False)
        sim.run(steps=12000)
        found.append(np.ravel(sim.grid("q")))
    assert np.abs(found[1]).max() < 1
    assert np.abs(found[0] - found[1]).max() < 1e-8
