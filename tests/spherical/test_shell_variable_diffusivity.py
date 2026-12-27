"""Variable diffusivity in a shell, as a user writes it: rates of decay, steady solution and a run, degree by degree.

The reference is a collocation in r written here (NumPy and SciPy): with q = f(r) P_l(cos theta),
div(a grad q) = a f'' + (a' + 2 a / r) f' - l (l + 1) a f / r^2. The shell asks for a term in lap(q), so the
diffusion is split, nu*lap(q) + nu*div((a-1)*grad(q)), or its product is written out."""
import numpy as np
import pytest
import scipy.linalg as sl
from numpy.polynomial import Chebyshev

import conatus as cn

RI, RO, NU = 0.5, 1.5, 0.3
SPLIT, PRODUCT = "nu*lap(q) + nu*div((a-1)*grad(q))", "nu*a*lap(q) + nu*grad(a)@grad(q)"


def a(r):
    return 1 + r * r


def radial(degree, M=40):
    """(nodes, matrix on the inner nodes) of the diffusion of one degree, zero on both walls."""
    t = np.cos(np.pi * np.arange(M + 1) / M)
    c = np.r_[2, np.ones(M - 1), 2] * (-1.0) ** np.arange(M + 1)
    X = t[:, None] - t + np.eye(M + 1)
    D = np.outer(c, 1 / c) / X
    D -= np.diag(D.sum(1))
    D *= 2 / (RO - RI)
    r = (RI + RO) / 2 + (RO - RI) / 2 * t
    A = a(r)[:, None] * (D @ D) + (2 * r + 2 * a(r) / r)[:, None] * D - np.diag(degree * (degree + 1) * a(r) / r**2)
    return r, NU * A[1:-1, 1:-1]


def curve(r, inner):
    return Chebyshev.fit(r, np.r_[0, inner, 0], len(r) - 1, domain=[RI, RO])


def model(text, eigenvalue=False):
    m = cn.Model(cn.Shell(RI, RO), nu=NU)
    m.scalar("q")
    if eigenvalue:
        m.eigenvalue("s", growth="real")
    m.given(a=a)
    m.equations(text)
    m.at("walls", q=0)
    return m


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("text", [SPLIT, PRODUCT])
def test_rates_of_decay(text, degree):
    true = np.sort(np.linalg.eigvals(radial(degree)[1]).real)[::-1][:2]
    res = model(f"s*q = {text}", eigenvalue=True).eigenvalues(N=(4, 6, 24), m=0, ell=degree)
    assert np.sort(res.values[res.order()[:2]].real)[::-1] == pytest.approx(true, rel=1e-8)


@pytest.mark.parametrize("text", [SPLIT, PRODUCT])
def test_steady_solution(text):
    r, A = radial(0)
    m = model(f"-({text}) = 1 + 0*a")
    sol = m.solve((4, 4, 24))
    q = curve(r, np.linalg.solve(-A, np.ones(len(A))))
    # the peak of the solution, on the grid of the library whatever the order of its nodes
    nodes = (RI + RO) / 2 + (RO - RI) / 2 * np.cos(np.pi * (np.arange(24) + 0.5) / 24)
    assert np.sort(sol.grid("q")[0, 0]) == pytest.approx(np.sort(q(nodes)), rel=1e-9)


@pytest.mark.parametrize("text", [SPLIT, "nu*lap(q) + explicit(nu*div((a-1)*grad(q)))", PRODUCT])
def test_run(text):
    """Three degrees at once, implicit and explicit, against the exponential of the radial matrices."""
    def start(r):
        return (r - RI) * (RO - r) * (1 + r)
    steps, dt = 400, 2.5e-4
    m = model(f"dt(q) = {text}")
    sim = m.simulate((4, 5, 16), scheme="RK443", dt=dt)
    sim.initial(q=lambda phi, theta, r: start(r) * (1 + np.cos(theta) + 1.5 * np.cos(theta) ** 2 - 0.5) + 0 * phi)
    sim.run(steps=steps)
    q = sim.grid("q")[0]
    x = np.polynomial.legendre.leggauss(q.shape[0])[0]
    x = x if np.abs(q[-1]).max() > np.abs(q[0]).max() else x[::-1]     # the sum is largest at the pole x = 1
    nodes = (RI + RO) / 2 + (RO - RI) / 2 * np.cos(np.pi * (np.arange(16) + 0.5) / 16)
    true = 0
    for degree, angular in enumerate((1 + 0 * x, x, 1.5 * x * x - 0.5)):
        r, A = radial(degree)
        true = true + angular[:, None] * curve(r, sl.expm(A * steps * dt) @ start(r)[1:-1])(nodes)
    err = min(np.abs(q - true).max(), np.abs(q - true[:, ::-1]).max())
    assert err < 1e-6 * np.abs(true).max()                             # without the 2/r it is above 1e-2
