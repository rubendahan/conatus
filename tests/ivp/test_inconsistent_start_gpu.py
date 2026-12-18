"""The start rule of timestep/algebraic.py on the GPU paths.

On 0.5.0 CNAB1, CNAB2, CNLF2 and RKGFY kept T(0) = +-1 at the walls on every path (cpu run, cuda
run, cuda fused, cuda fused graph). The rule (state kept, rows imposed at each new time, two damped
RK443 first steps for the schemes with R(infinity) != 0) must hold on backend='cuda' with run(),
run_graph() and f_backend='fused' alike, with the numbers of the CPU run. Oracle: the exact sine
series of T0 = cos(pi x) (heat, T = 0 at the walls) and div(u) = 0 after one step (Navier-Stokes
from a velocity that is not divergence-free).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn

pytestmark = pytest.mark.gpu
K = 0.5
SCHEMES = ("SBDF2", "RK443", "CNAB1", "CNAB2", "CNLF2", "MCNAB2", "RKSMR", "RKGFY")


def _series(x, t):
    n = np.arange(2, 4000, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-K * n ** 2 * np.pi ** 2 * t)
            * np.sin(n * np.pi * x[None, :])).sum(0)


def _heat(scheme, backend):
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=K)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    return m.simulate(N=32, scheme=scheme, dt=1e-4, backend=backend).initial(T=lambda x: np.cos(np.pi * x))


def _go(sim, n, graph):
    sim.solver.run_graph(n) if graph else sim.run(steps=n)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_heat_wall_and_series_on_every_path(scheme):
    pytest.importorskip("cupy")
    out = {}
    for backend, graph in (("cpu", False), ("cuda", False), ("cuda", True)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = _heat(scheme, backend)
            walls = []
            for _ in range(3):
                _go(sim, 1, graph)
                walls.append(float(np.real(sim.evaluate("T(x=0)"))))
            _go(sim, 997, graph)
        x = np.ravel(sim.coordinate("x"))
        g = np.asarray(sim.grid("T"))
        assert max(abs(w) for w in walls) < 1e-12, (scheme, backend, graph, walls)
        err = float(np.abs(g - _series(x, sim.t)).max())
        assert err < 1e-4, (scheme, backend, graph, err)          # 0.5.0 CN family: about 1
        out[(backend, graph)] = g
    ref = out[("cpu", False)]
    for k, g in out.items():
        assert np.max(np.abs(g - ref)) < 1e-10, (scheme, k)


@pytest.mark.parametrize("scheme", ("RK443", "SBDF2", "CNAB2", "CNLF2", "RKGFY", "MCNAB2"))
def test_divergence_on_fused_and_graph_paths(scheme):
    pytest.importorskip("cupy")
    res = {}
    for backend, fb, graph in (("cpu", "evaluator", False), ("cuda", "evaluator", False),
                               ("cuda", "fused", False), ("cuda", "fused", True)):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="NS", nu=0.1)
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
        m.at("walls", u=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sim = m.simulate(N=(16, 24), scheme=scheme, dt=1e-3, backend=backend, f_backend=fb)
            sim.initial(u=lambda x, z: (0.1 * np.sin(x) * (1 - z ** 2) ** 2, 0 * x * z))
            _go(sim, 1, graph)
            d1 = float(np.abs(np.asarray(sim.evaluate("div(u)"))).max())
            _go(sim, 49, graph)
        assert d1 < 1e-10, (scheme, backend, fb, graph, d1)
        res[(backend, fb, graph)] = np.asarray(sim.grid("u"))
    ref = res[("cpu", "evaluator", False)]
    for k, g in res.items():
        assert np.max(np.abs(g - ref)) < 1e-9, (scheme, k)
