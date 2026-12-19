"""Lot on backend='cuda': offsets are not scales in EmbeddedError and in the start rule, with the numbers of the CPU run. Oracles as in tests/ivp/test_offset_scales.py."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InitialDataWarning
from conatus.expert import EmbeddedError

pytestmark = pytest.mark.gpu


def test_offset_wall_violation_seen_on_cuda():
    pytest.importorskip("cupy")
    T0 = 1e10
    out = {}
    for backend, graph in (("cpu", False), ("cuda", False), ("cuda", True)):
        m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=0.5)
        m.scalar("T")
        m.equations("dt(T) - kappa*lap(T) = 0")
        m.at("walls", T=T0)
        s = m.simulate(N=32, scheme="CNAB2", dt=1.25e-3, backend=backend)
        s.initial(T=lambda x: T0 + np.cos(np.pi * x))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.solver.run_graph(80) if graph else s.run(steps=80)
        assert any(issubclass(x.category, InitialDataWarning) for x in w), (backend, graph)
        out[(backend, graph)] = np.asarray(s.grid("T")) - T0
    ref = out[("cpu", False)]
    for k, g in out.items():
        assert np.max(np.abs(g - ref)) < 1e-4, k        # rounding of T0 = 1e10 is 2e-6


def test_embedded_offset_on_cuda():
    pytest.importorskip("cupy")
    nu, w, U0 = 0.1, 3.0, 1e9
    res = {}
    for backend in ("cpu", "cuda"):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="forced", nu=nu, w=w)
        m.scalar("u")
        m.given(f=lambda x: np.cos(x))
        m.equations("dt(u) - nu*dx(dx(u)) = f*cos(w*t)")
        sim = m.simulate(N=16, scheme="RK443", dt=1e-3, backend=backend)
        sim.initial(u=lambda x: U0 + np.cos(x))
        e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
        n = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            while sim.solver.t < 4.0 and n < 5000:
                e.step()
                n += 1
        t = sim.solver.t
        A = np.exp(-nu * t) + (nu * np.cos(w * t) + w * np.sin(w * t) - nu * np.exp(-nu * t)) / (nu ** 2 + w ** 2)
        x = np.ravel(sim.coordinate("x"))
        a = float(((np.asarray(sim.grid("u")) - U0) * np.cos(x)).mean() * 2)
        res[backend] = (n, abs(a - A))
    # 0.5.1: 12 steps, error 0.57; the floor of U0 = 1e9 is 1.1e-5 of the variation
    assert res["cpu"][1] < 2e-4 and res["cuda"][1] < 2e-4, res
    assert abs(res["cuda"][0] - res["cpu"][0]) <= 0.05 * res["cpu"][0] + 2, res
