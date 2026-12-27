"""The factorizations kept on the device are bounded as on the CPU: a run with a variable step kept every one,
until the card was full. A captured graph points into its factors: it keeps them alive when the system drops them."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import conatus as cn
from conatus.timestep.device import DeviceFactorCache
from conatus.timestep.system import FACTOR_CACHE_SIZE


def _gpu():
    from conatus.runtime import cuda
    return cuda.available()


needs_gpu = pytest.mark.skipif(not _gpu(), reason="needs a CUDA device")


def _heat(backend, scheme="RK222", **kw):
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), name="heat")
    m.scalar("T")
    m.equations("dt(T) - lap(T) = -T**2")
    m.at("walls", T=0)
    s = m.simulate((16, 16), scheme=scheme, dt=1e-3, backend=backend, **kw)
    s.initial(T=lambda x, z: np.cos(np.pi * z) * (1 + 0.1 * np.cos(np.pi * x)))
    return s


def test_the_device_store_is_bounded_and_waits_before_it_frees(monkeypatch):
    waits = []
    stream = SimpleNamespace(synchronize=lambda: waits.append(len(store)))
    trims = []
    monkeypatch.setattr("conatus.runtime.cuda.pool_trim", lambda: trims.append(len(store)))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: stream)))
    store = DeviceFactorCache()
    for k in range(FACTOR_CACHE_SIZE):
        store[k] = k
    store[3] = 3                                         # known: nothing is freed
    assert not waits and store.get(0) == 0
    for k in range(FACTOR_CACHE_SIZE, FACTOR_CACHE_SIZE + 5):
        store[k] = k
        assert store.get(0) == 0                         # used every time: kept
    assert len(store) == FACTOR_CACHE_SIZE and waits == trims == [FACTOR_CACHE_SIZE] * 5
    store.used = {}
    store.get(0), store.get(-1)
    store["new"] = 1
    assert store.used == {0: 0, "new": 1}                # what a captured graph keeps
    store.clear()
    store.clear()                                        # empty: nothing to free
    assert trims[-1] == 0 and len(trims) == 7


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("geometry", ["box", "annulus"])
def test_a_variable_step_does_not_fill_the_card(geometry):
    from conatus.runtime import cuda
    s = _heat("cuda") if geometry == "box" else None
    if s is None:
        m = cn.Model(cn.Annulus(1.0, 2.0), name="heat")
        m.scalar("T")
        m.equations("dt(T) - lap(T) = -T**2")
        m.at("walls", T=0)
        s = m.simulate((8, 16), scheme="RK222", dt=1e-3, backend="cuda")
        s.initial(T=lambda phi, r: (r - 1) * (2 - r))
    system = s.solver.system
    cuda.pool_trim()                                     # what earlier tests left
    held = []
    for k in range(60):
        system.factor(1.0, 1e-3 * (1 + k / 100))
        st = cuda.pool_stats()
        held.append(st["live_bytes"] + st["cached_bytes"])
    assert system.n_factorizations == FACTOR_CACHE_SIZE
    assert max(held[20:]) < 1.2 * max(held[:20])         # what is dropped goes back to the card


@pytest.mark.gpu
@needs_gpu
def test_a_captured_graph_outlives_the_factors_that_the_system_drops():
    s, plain = _heat("cuda"), _heat("cuda")
    s.solver.run_graph(5)
    graph = s.solver._graph
    assert 1 <= len(graph["factors"]) < FACTOR_CACHE_SIZE
    for k in range(2 * FACTOR_CACHE_SIZE):               # other steps: the factors of the graph leave the store
        s.solver.system.factor(1.0, 1e-2 * (1 + k / 100))
    s.solver.run_graph(5)
    assert s.solver._graph is graph                      # replayed, not captured again
    plain.run(steps=10)
    a, b = (np.asarray(x.solver.X.get()) for x in (s, plain))
    assert np.abs(a - b).max() < 1e-13 * np.abs(b).max()
