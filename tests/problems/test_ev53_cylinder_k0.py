"""problems.pipe_evp and taylor_couette_evp at k = 0 (a bare ZeroDivisionError before).

Oracles. Pipe, any m: the axial velocity obeys the heat equation (s = -j^2/Re, J_m(j) = 0) and the
cross-stream flow the 2-D Stokes problem in a disk (J_(m+1)(j) = 0), both free of the base flow
where it is one-way coupled: scipy.special.jn_zeros. Taylor-Couette, m != 0: the base flow has uniform
vorticity, so (s + i m Omega) w = lap(w)/Re with w = lap(psi), psi = psi' = 0 on both walls, and the
axial velocity (s + i m Omega) v = lap(v)/Re, v = 0: a Chebyshev collocation written here in NumPy.
"""
import warnings

import numpy as np
import pytest
import scipy.linalg as sla
from scipy.special import jn_zeros

from conatus import problems as P
from conatus.discretize import discretize
from conatus.errors import OptionError, UnsupportedError
from conatus.solvers import eigenvalues


def _leading(r, m, n):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = discretize(r.problem, ncc=r.ncc)
        res = eigenvalues(plan, plan.group(m, 0.0))
    assert res.residuals.max() < 1e-11
    return res.values[np.argsort(-res.values.real)][:n]


@pytest.mark.parametrize("k", [0, 0.0, -0.0])
@pytest.mark.parametrize("m", [0, 1, 2, -1])
def test_pipe_k0_bessel(m, k):
    Re = 1000.0
    a = abs(m)
    j = np.sort(np.concatenate([jn_zeros(a, 6), jn_zeros(a + 1, 6)]))[:6]
    got = _leading(P.pipe_evp(N=32, Re=Re, m=m, k=k), m, 6)
    assert np.max(np.abs(got.imag)) < 1e-12
    assert np.max(np.abs(got.real + j ** 2 / Re) / (j ** 2 / Re)) < 1e-9


def _cheb(n, a, b):
    """Nodes and first derivative matrix on [a, b] (Trefethen's cheb)."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.r_[2, np.ones(n - 1), 2] * (-1.0) ** np.arange(n + 1)
    X = np.tile(x[:, None], (1, n + 1))
    dX = X - X.T + np.eye(n + 1)
    D = np.outer(c, 1 / c) / dX
    D -= np.diag(D.sum(axis=1))
    return a + (b - a) * (x + 1) / 2, D * 2 / (b - a)


def _tc_oracle(eta, mu, Re, m, n=40):
    ri, ro = eta / (1 - eta), 1 / (1 - eta)
    A = (mu - eta ** 2) / (1 - eta ** 2) / ri
    B = ri * (1 - mu) / (1 - eta ** 2)
    r, D = _cheb(n, ri, ro)
    L = D @ D + np.diag(1 / r) @ D - np.diag(m ** 2 / r ** 2)
    adv = np.diag(1j * m * (A + B / r ** 2))
    inner = slice(1, n)
    axial = sla.eigvals((L / Re - adv)[inner, inner])
    a, b = (L / Re - adv) @ L, L.astype(complex)
    for row, bc in ((0, np.eye(n + 1)[0]), (n, np.eye(n + 1)[n]), (1, D[0]), (n - 1, D[n])):
        a[row], b[row] = bc, 0.0
    psi = sla.eigvals(a, b)
    s = np.concatenate([axial, psi[np.isfinite(psi) & (np.abs(psi) < 1e3)]])
    return s[np.argsort(-s.real)]


@pytest.mark.parametrize("m, mu", [(1, 0.0), (2, 0.0), (1, -0.5), (3, 0.2)])
def test_taylor_couette_k0_collocation(m, mu):
    got = _leading(P.taylor_couette_evp(N=32, Re=60.0, eta=0.5, mu=mu, m=m, k=0.0), m, 5)
    ref = _tc_oracle(0.5, mu, 60.0, m)
    assert max(np.min(np.abs(ref - s)) for s in got) < 1e-8
    assert max(np.min(np.abs(got - s)) for s in ref[:5]) < 1e-8


def test_taylor_couette_mean_group_refused():
    with pytest.raises(UnsupportedError, match="mean group"):
        P.taylor_couette_evp(N=16, Re=60.0, eta=0.5, mu=0.0, m=0, k=0.0)


@pytest.mark.parametrize("k", [-1.0, float("nan"), float("inf"), "1", None, 1j])
def test_bad_wavenumbers_are_typed(k):
    for f in (lambda: P.pipe_evp(N=8, Re=100.0, m=1, k=k),
              lambda: P.taylor_couette_evp(N=8, Re=60.0, eta=0.5, mu=0.0, m=1, k=k)):
        with pytest.raises(OptionError, match="k="):
            f()


def test_nonzero_k_keeps_its_period():
    for k in (1.0, 3.16, 1):
        assert P.pipe_evp(N=8, Re=100.0, m=1, k=k).bases["z"].bounds == (0, 2 * np.pi / k)
