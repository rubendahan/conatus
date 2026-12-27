"""Two identical Arnoldi calls return the same bits, in an order that rounding does not decide.

SciPy's ``eigs`` without ``v0`` draws its start vector from the operating system: shift-invert, the
eigenvalues of an equilibrium, the Floquet multipliers of an orbit and the isotypic spectrum came
back 1e-14 apart from call to call, and a conjugate pair about a real target in either order, so
that ``values[0]`` or ``order()[0]`` named another mode in the next call. Oracles: bitwise identity,
closed forms (2 x 2 rotation blocks, u'' with a rotation coupling), dense LAPACK spectra.
"""
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import conatus as cn
from conatus.ecs import (NewtonKrylovHookstep, equilibrium_eigenvalues, find_equilibrium,
                         find_relative_periodic_orbit, floquet_multipliers, ks_solver)
from conatus.solvers.evp import solve_sparse

CALLS = 4


def _same(runs):
    return all(np.array_equal(runs[0], r) for r in runs[1:])


def _newton(tol=1e-11):
    return NewtonKrylovHookstep(tol=tol, max_iterations=40, gmres_rtol=1e-3, gmres_max_iterations=80,
                                delta0=1.0, delta_min=1e-10, delta_max=10.0)


def test_tie_order_ignores_rounding():
    from conatus._kernels.arnoldi import largest_first, nearest_first
    w = np.array([-2 + 5j, -2 - 5j, -9 + 5j, -9 - 5j, 1.0, -1.0])
    want = [1.0, -1.0, -2 + 5j, -2 - 5j, -9 + 5j, -9 - 5j]
    rng = np.random.default_rng(3)
    for _ in range(20):
        p = rng.permutation(w.size)
        x = w[p] * (1 + 1e-15 * rng.standard_normal(w.size))
        assert np.allclose(x[nearest_first(x, 0.0)], want, rtol=0, atol=1e-12)
        assert np.allclose(x[largest_first(x, x.real)], [1.0, -1.0, -2 + 5j, -2 - 5j, -9 + 5j, -9 - 5j],
                           rtol=0, atol=1e-12)
    # eigenvalues that differ are never exchanged
    x = np.array([1.0, 1.0 + 1e-9, 1.0 + 2e-9])
    assert largest_first(x, x).tolist() == [2, 1, 0] and nearest_first(x, 0.0).tolist() == [0, 1, 2]


def test_shift_invert_conjugate_pairs_same_bits_same_order():
    """L + s M with 2 x 2 blocks a I + w J: eigenvalues a +- i w, at equal distance from target 0."""
    a, w = -np.arange(1.0, 31.0), 0.7
    L = np.zeros((60, 60))
    for i, ai in enumerate(a):
        L[2 * i:2 * i + 2, 2 * i:2 * i + 2] = -np.array([[ai, -w], [w, ai]])
    q = np.linalg.qr(np.random.default_rng(1).standard_normal((60, 60)))[0]
    runs = [solve_sparse(q @ L @ q.T, np.eye(60), 0.0, n_modes=6) for _ in range(CALLS)]
    assert _same([r.values for r in runs]) and _same([r.vectors for r in runs])
    want = [-1 + .7j, -1 - .7j, -2 + .7j, -2 - .7j, -3 + .7j, -3 - .7j]
    assert np.allclose(runs[0].values, want, rtol=0, atol=1e-11)


def test_shift_invert_native_pairs():
    """s u = u'' - w v, s v = v'' + w u, Dirichlet: s = -(n pi / 2)^2 +- i w."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), w=5.0)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dz(dz(u)) - w*v", "s*v = dz(dz(v)) + w*u")
    m.at("walls", u=0, v=0)
    runs = [m.eigenvalues(48, method="shift-invert", target=0.0, n_modes=6) for _ in range(CALLS)]
    assert _same([r.values for r in runs]) and _same([r.vectors for r in runs])
    assert _same([r.order() for r in runs])
    lam = -(np.arange(1, 4) * np.pi / 2) ** 2
    assert np.allclose(runs[0].values, np.stack([lam + 5j, lam - 5j], 1).ravel(), rtol=1e-11, atol=0)


@pytest.fixture(scope="module")
def ks():
    return ks_solver(L=22.0, N=32, dealias=1.5, scheme="RK443", timestep=0.01)


def test_equilibrium_eigenvalues_same_bits(ks):
    x = np.zeros(32)
    x[7] = -2.0
    sol = find_equilibrium(ks, ks.system.gather_state([x]), _newton())
    runs = [equilibrium_eigenvalues(ks, sol, n_modes=6, dense_max=0, arnoldi_tol=1e-12)
            for _ in range(CALLS)]
    assert _same(runs)
    # the complex pair of this symmetric state is double: the sixth place cuts it
    dense = equilibrium_eigenvalues(ks, sol, n_modes=8, dense_max=500, arnoldi_tol=1e-12)
    assert np.allclose(runs[0][:5], dense[:5], rtol=0, atol=1e-8) and runs[0][4].imag > 0.1
    assert np.abs(dense - runs[0][5]).min() < 1e-8


def test_floquet_multipliers_same_bits():
    """The shortest pre-periodic orbit of the Kuramoto-Sivashinsky equation (L = 22): the ARPACK
    route against the dense monodromy, multipliers and marginal directions."""
    d = json.loads((Path(__file__).parents[1] / "ecs" / "data" / "ks_l22_ppo10.json").read_text())
    s = ks_solver(L=22.0, N=32, dealias=1.5, scheme="RK443", timestep=d["T"] / d["nsteps"])
    sol = find_relative_periodic_orbit(s, s.system.gather_state([np.array(d["coeffs"])]), d["T"],
                                       d["ell"], _newton(1e-10), steps=d["nsteps"], reflect=True)
    runs = [floquet_multipliers(s, sol, n_modes=4, dense_max=0, arnoldi_tol=1e-12) for _ in range(3)]
    assert _same([r["multipliers"] for r in runs])
    assert runs[0]["marginal"] == runs[1]["marginal"] == runs[2]["marginal"]
    dense = floquet_multipliers(s, sol, n_modes=4, dense_max=200, arnoldi_tol=1e-12)
    assert np.allclose(runs[0]["multipliers"], dense["multipliers"], rtol=0, atol=1e-8)
    assert [m[:2] for m in runs[0]["marginal"]] == [m[:2] for m in dense["marginal"]]


def test_isotypic_spectrum_same_bits(ks):
    """About u = 0: s = q^2 - q^4 for q = 2 pi n / L, each twice (cosine and sine)."""
    from conatus.ecs.steady import isotypic_spectrum
    n = ks.system.n
    every = np.ones(n, bool)
    group = SimpleNamespace(field_entry=every, isotypic={"all": every})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = [isotypic_spectrum(ks, np.zeros(n), group, T=0.1, nsteps=10, k=6, tol=1e-10)
                ["eigenvalues"]["all"] for _ in range(3)]
    assert _same(runs)
    q2 = (2 * np.pi * np.arange(1, 6) / 22.0) ** 2
    want = np.sort(np.repeat(q2 - q2 ** 2, 2))[::-1][:6]
    assert np.allclose(runs[0].real, want, rtol=0, atol=1e-6)
