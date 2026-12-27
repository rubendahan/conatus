"""The native eigenvalue recipes at k = 0 (a bare ZeroDivisionError before).

Oracles. Pipe: s = -j^2/Re, j the zeros of J_m and J_(m+1). Taylor-Couette, m != 0: the independent
Chebyshev collocation of test_ev53_cylinder_k0.py. Rayleigh-Benard: the uniform mode has no vertical
velocity (div(u) = 0 and the walls), so the horizontal velocity and the temperature diffuse between
the walls: s = -Pr (n pi)^2 and -(n pi)^2, whatever Ra.
"""
import warnings

import numpy as np
import pytest
from scipy.special import jn_zeros

import conatus as cn
from conatus.errors import ConatusError
from test_ev53_cylinder_k0 import _cheb, _tc_oracle

NS = cn.problems.native


def _leading(lin, N, n, **which):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = lin.eigenvalues(N, **which).values
    return v[np.argsort(-v.real)][:n]


@pytest.mark.parametrize("k", [0, 0.0])
@pytest.mark.parametrize("m", [0, 1, 2])
def test_pipe_bessel(m, k):
    Re = 1000.0
    s = -np.sort(np.concatenate([jn_zeros(m, 6), jn_zeros(m + 1, 6)]))[:6] ** 2 / Re
    got = _leading(NS.pipe_evp(k=k, Re=Re), (8, 32, 4), 6, m=m, kz=0.0)
    assert np.max(np.abs(got / s - 1)) < 1e-9


@pytest.mark.parametrize("m, mu", [(1, 0.0), (2, 0.0), (3, 0.2)])
def test_taylor_couette_collocation(m, mu):
    got = _leading(NS.taylor_couette_evp(eta=0.5, mu=mu, k=0.0, Re=60.0), (8, 32, 4), 5, m=m, kz=0.0)
    ref = _tc_oracle(0.5, mu, 60.0, m)
    assert max(np.min(np.abs(ref - s)) for s in got) < 1e-8
    assert max(np.min(np.abs(got - s)) for s in ref[:5]) < 1e-8


def test_taylor_couette_mean_group_diffuses():
    """m = k = 0: no radial velocity, u_phi and u_z diffuse between the walls, s = (D2 + D/r - c/r^2)/Re
    with c = 1 and 0 (the expert recipe refuses this group; the native formulation covers it)."""
    Re, n = 60.0, 40
    r, D = _cheb(n, 1.0, 2.0)
    L, i = D @ D + np.diag(1 / r) @ D, slice(1, n)
    ref = [np.linalg.eigvals((L - np.diag(c / r ** 2))[i, i]).real / Re for c in (0, 1)]
    ref = np.sort(np.concatenate(ref))[::-1][:6]
    got = _leading(NS.taylor_couette_evp(eta=0.5, mu=0.0, k=0, Re=Re), (8, 32, 4), 6, m=0, kz=0.0)
    assert np.max(np.abs(got / ref - 1)) < 1e-8


@pytest.mark.parametrize("Ra", [10.0, 1e5])
def test_rayleigh_benard_uniform_mode_diffuses(Ra):
    Pr = 0.7
    n = np.arange(1, 8)
    s = np.sort(np.concatenate([-Pr * (n * np.pi) ** 2, -(n * np.pi) ** 2]))[::-1][:6]
    got = _leading(NS.rayleigh_benard_evp(k=0, Ra=Ra, Pr=Pr), 32, 6, k=0)
    assert np.max(np.abs(got / s - 1)) < 1e-9


RECIPES = {"pipe": lambda k: NS.pipe_evp(k=k, Re=100.0),
           "taylor_couette": lambda k: NS.taylor_couette_evp(eta=0.5, mu=0.0, k=k, Re=60.0),
           "rayleigh_benard": lambda k: NS.rayleigh_benard_evp(k=k, Ra=1000.0, Pr=1.0)}


@pytest.mark.parametrize("k", [-1.0, float("nan"), float("inf"), "1", None, 1j])
@pytest.mark.parametrize("name", RECIPES)
def test_bad_wavenumbers_are_typed(name, k):
    with pytest.raises(ConatusError, match="k="):
        RECIPES[name](k)


def test_nonzero_k_keeps_its_period():
    for k in (1.0, 3.117, 2):
        assert NS.rayleigh_benard_evp(k=k, Ra=1.0, Pr=1.0).model.geometry._axes["x"].bounds == (0, 2 * np.pi / k)
