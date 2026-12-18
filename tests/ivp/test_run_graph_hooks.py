"""``sim.solver.run_graph`` and the per-step hooks of a Simulation (0.5.1).

Before 0.5.1, ``run_graph`` advanced ``sim.t`` and the iteration but never called what
``sim.run`` calls between steps (outputs, particles, dye, checkpoints, properties, watch): tracers
stayed where they were (error 0.3 against the closed form x0 + t after 30 graph steps on an L40S)
and no output row or checkpoint was written, without a message. It now refuses, naming the hooks
and pointing to ``sim.run``, before anything moves. The refusal comes before the backend check, so
it is tested here on the CPU; the GPU tests at the end run the closed-form case on a CUDA device.

Oracle: uniform flow u = (1, 0) on a doubly periodic box is a steady Navier-Stokes solution, a
tracer starting at x0 is at x0 + t.
"""
import gc

import numpy as np
import pytest

import conatus as cn
from conatus.errors import OptionError, UnsupportedError
from conatus.runtime import cuda

X0 = np.array([[0.5, 1.0], [2.0, 3.0]])


def _sim(backend="cpu", scheme="RK443"):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), name="uniform",
                 nu=0.05)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
    sim = m.simulate(N=(8, 8), scheme=scheme, dt=0.01, backend=backend)
    sim.initial(u=lambda x, y: (1 + 0 * x * y, 0 * x * y))
    return sim


def _attach(sim, kind, d):
    """Attach one per-step hook; returns the text the refusal must name."""
    if kind == "output":
        sim.output(d / "fields.h5", tasks=["u"], every=5, mode="w")
        return "sim.output("
    if kind == "particles":
        sim.particles(X0, path=d / "tracers.h5", every=5, velocity="u", mode="w")
        return "sim.particles("
    if kind == "particles_no_file":
        sim.particles(X0, velocity="u")
        return "sim.particles("
    if kind == "checkpoints":
        sim.checkpoints(d / "ck", every=10)
        return "sim.checkpoints("
    if kind == "properties":
        sim.properties(every=5, umax=lambda s: float(np.abs(s.grid("u")).max()))
        return "sim.properties("
    raise AssertionError(kind)


def _snapshot(sim):
    return sim.t, sim.iteration, np.array(sim.solver.X, copy=True)


@pytest.mark.parametrize("kind", ["output", "particles", "particles_no_file", "checkpoints",
                                  "properties"])
@pytest.mark.parametrize("scheme", ["RK443", "SBDF2"])
def test_run_graph_refuses_each_hook_before_moving(tmp_path, kind, scheme):
    pytest.importorskip("h5py")
    sim = _sim(scheme=scheme)
    sim.run(steps=3)                         # mid-run: the refusal must not touch this state
    named = _attach(sim, kind, tmp_path)
    before = sorted(p.name for p in tmp_path.rglob("*"))
    t, it, X = _snapshot(sim)
    with pytest.raises(UnsupportedError) as e:
        sim.solver.run_graph(10)
    msg = str(e.value)
    assert named in msg and "sim.run(steps=n)" in msg, msg
    assert sim.t == t and sim.iteration == it
    assert np.array_equal(np.asarray(sim.solver.X), X)       # bit for bit
    assert sorted(p.name for p in tmp_path.rglob("*")) == before
    assert getattr(sim.solver, "_graph", None) is None        # nothing captured either


def test_refusal_names_every_hook_and_the_watch(tmp_path):
    pytest.importorskip("h5py")
    sim = _sim()
    for kind in ("output", "particles", "checkpoints"):
        _attach(sim, kind, tmp_path)

    class _OpenWatch:                        # the two attributes run() and the refusal read
        closed, run_id = False, "live-1"
    sim.watching = _OpenWatch()
    with pytest.raises(UnsupportedError) as e:
        sim.solver.run_graph(1)
    msg = e.value.message
    for name in (f"sim.output({str(tmp_path / 'fields.h5')!r})",
                 f"sim.particles({str(tmp_path / 'tracers.h5')!r})",
                 f"sim.checkpoints({str(tmp_path / 'ck')!r})", "sim.watch('live-1')"):
        assert name in msg, (name, msg)
    assert e.value.doc == "docs/site/guide/gpu.md"
    _OpenWatch.closed = True                 # a closed watch is no longer called by run()
    assert "sim.watch" not in "".join(sim._per_step_hooks())


def test_without_hooks_the_refusal_is_unchanged():
    """No hook attached: run_graph behaves as before (on the CPU, the backend refusal)."""
    sim = _sim()
    assert sim._per_step_hooks() == []
    with pytest.raises(OptionError, match="needs backend='cuda'") as e:
        sim.solver.run_graph(5)
    assert not isinstance(e.value, UnsupportedError)
    assert sim.iteration == 0


def test_a_solver_whose_simulation_is_gone_has_no_hooks(tmp_path):
    """The solver holds its Simulation weakly: it does not keep it alive, and once it is gone
    the solver alone has nothing attached (bare-solver behaviour)."""
    pytest.importorskip("h5py")
    sim = _sim()
    _attach(sim, "output", tmp_path)
    solver = sim.solver
    del sim
    gc.collect()
    assert solver._simulation() is None
    with pytest.raises(OptionError, match="needs backend='cuda'"):
        solver.run_graph(5)


def test_run_after_the_refusal_follows_the_closed_form(tmp_path):
    """The fix the message gives: sim.run(steps=n) writes every row and moves the tracers."""
    pytest.importorskip("h5py")
    sim = _sim()
    pt = sim.particles(X0, path=tmp_path / "tracers.h5", every=5, velocity="u", mode="w")
    sim.output(tmp_path / "fields.h5", tasks=["u"], every=5, mode="w")
    sim.run(steps=10)
    with pytest.raises(UnsupportedError):
        sim.solver.run_graph(10)
    sim.run(steps=20)
    pos = np.asarray(pt.positions(unwrapped=True))
    assert sim.iteration == 30
    assert np.abs(pos[:, 0] - X0[:, 0] - sim.t).max() < 1e-12
    f = cn.io.read(tmp_path / "fields.h5")
    assert np.allclose(np.asarray(f.sim_time), 0.05 * np.arange(7), atol=1e-12)


# -- on a CUDA device: the closed-form case, with and without hooks ---------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not cuda.available(), reason="no CUDA device on this node")
def test_gpu_run_graph_refuses_with_hooks_and_still_runs_without(tmp_path):
    pytest.importorskip("h5py")
    sim = _sim("cuda")
    pt = sim.particles(X0, path=tmp_path / "tracers.h5", every=5, velocity="u", mode="w")
    sim.run(steps=10)
    t, it, X = sim.t, sim.iteration, sim.solver.X.copy()
    with pytest.raises(UnsupportedError, match="sim.particles"):
        sim.solver.run_graph(10)
    assert sim.t == t and sim.iteration == it and bool((sim.solver.X == X).all())
    sim.run(steps=20)
    pos = np.asarray(pt.positions(unwrapped=True))
    assert np.abs(pos[:, 0] - X0[:, 0] - sim.t).max() < 1e-12
    bare = _sim("cuda")                       # nothing attached: the graph path is unchanged
    ref = _sim("cuda")
    bare.solver.run_graph(30)
    ref.run(steps=30)
    assert bare.iteration == ref.iteration == 30
    assert float(abs(bare.solver.X - ref.solver.X).max()) < 1e-13
