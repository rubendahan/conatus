"""``sim.run(until=T, callback=cb, every=k)`` where ``cb`` changes dt (``sim.solver.set_dt``, the
CFL loop of Dedalus scripts) ends at ``t == T`` (0.5.1). Up to 0.5.0 the step count was
fixed at the start: halving dt at t = 0.1 ended ``run(until=1)`` at t = 0.55, doubling it at 1.9,
without a word. Now the steps left are recounted after each callback (the code of the settable
watch, ``Simulation._run_chunked``), a dt that does not divide the time left is refused before
the next step, and every ``run(until=)`` checks that it landed on ``until``.

Oracle (independent of Conatus): the closed-form solution of the heat equation
T = cos x cos(pi z / 2) e^{-r1 t} + sin 2x sin(pi z) e^{-r2 t} / 2 on a periodic x Chebyshev box,
and the step arithmetic t = 0.1 + k dt_new (iteration counts)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ResolutionError
from conatus.timestep.run_checks import check_landed, steps_to

KAPPA = 0.1
R1 = KAPPA * (1 + (np.pi / 2) ** 2)
R2 = KAPPA * (4 + np.pi ** 2)


def exact(x, z, t):
    return (np.cos(x) * np.cos(np.pi * z / 2) * np.exp(-R1 * t)
            + 0.5 * np.sin(2 * x) * np.sin(np.pi * z) * np.exp(-R2 * t))


def heat(dt=0.01, scale=1.0):
    """The heat problem in time units of ``scale`` (kappa / scale): the same solution at t / scale."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="heat_until",
                 kappa=KAPPA / scale)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = m.simulate(N=(8, 16), scheme="RK443", dt=dt * scale)
        sim.initial(T=lambda x, z: exact(x, z, 0.0))
    return sim


def err(sim, scale=1.0):
    x, z = sim.coordinate("x")[:, None], sim.coordinate("z")[None, :]
    return float(np.abs(sim.grid("T") - exact(x, z, sim.t / scale)).max())


def set_at(it, new):
    def cb(s):
        if s.iteration == it:
            s.solver.set_dt(new)
    return cb


@pytest.mark.parametrize("new, steps_after", [(0.005, 180), (0.02, 45)])
def test_callback_changing_dt_lands_on_until(new, steps_after):
    sim = heat()
    sim.run(until=1.0, callback=set_at(10, new), every=1)
    assert sim.t == pytest.approx(1.0, abs=1e-13)       # was 0.55 (halved) and 1.90 (doubled)
    assert sim.iteration == 10 + steps_after and sim.dt == new
    assert err(sim) < 1e-6                              # the state is the one of t = 1


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_landing_is_scale_free(scale):
    sim = heat(scale=scale)
    sim.run(until=1.0 * scale, callback=set_at(10, 0.005 * scale), every=1)
    assert sim.t == pytest.approx(scale, rel=1e-13) and sim.iteration == 190
    assert err(sim, scale) < 1e-6


def test_non_dividing_dt_is_refused_before_the_next_step():
    sim = heat()
    with pytest.raises(ResolutionError) as info:
        sim.run(until=1.0, callback=set_at(10, 0.0123), every=1)
    msg = str(info.value)
    assert "until = 1" in msg and "0.0123" in msg and "nearest" in msg
    assert sim.iteration == 10 and sim.t == pytest.approx(0.1, abs=1e-15)   # no step after it


def test_callback_every_k_and_output_cadence_unchanged(tmp_path):
    h5py = pytest.importorskip("h5py")
    sim = heat()
    sim.output(tmp_path / "rows.h5", ["T"], every=4, mode="w")
    sim.run(until=0.5, callback=set_at(6, 0.005), every=3)   # dt changed at iteration 6
    assert sim.t == pytest.approx(0.5, abs=1e-13) and sim.iteration == 6 + 88
    with h5py.File(tmp_path / "rows.h5") as f:
        t, it, d = f["scales/sim_time"][()], f["scales/iteration"][()], f["tasks/T"][()]
    assert list(it) == list(range(0, 94, 4))              # one row every 4 steps, from t = 0
    want = [0.01 * k if k <= 6 else 0.06 + 0.005 * (k - 6) for k in it]
    assert np.allclose(t, want, rtol=0, atol=1e-13)
    x, z = sim.coordinate("x")[:, None], sim.coordinate("z")[None, :]
    assert max(np.abs(d[k] - exact(x, z, t[k])).max() for k in range(len(t))) < 1e-6


def test_callback_without_dt_change_is_bit_identical():
    plain = heat()
    plain.run(until=0.37)
    seen = []
    sim = heat()
    sim.run(until=0.37, callback=lambda s: seen.append(s.iteration), every=5)
    assert np.array_equal(plain.solver.X, sim.solver.X) and sim.iteration == plain.iteration == 37
    assert seen == list(range(5, 37, 5))                  # the callback cadence of one solver.run


def test_run_steps_keeps_its_count():
    sim = heat()
    sim.run(steps=50, callback=set_at(10, 0.02), every=1)  # steps=n: n steps, whatever dt becomes
    assert sim.iteration == 50 and sim.t == pytest.approx(0.1 + 40 * 0.02, abs=1e-13)


def test_adaptive_embedded_error_loop_unaffected():
    from conatus.expert import EmbeddedError
    sim = heat(dt=0.05)
    ee = EmbeddedError(sim.solver, adapt=True, tol=1e-7, safety=0.9)
    T = 0.6
    while sim.t < T - 1e-12:                               # the user's own loop, last step clipped
        if sim.t + sim.dt > T:
            sim.solver.set_dt(T - sim.t)
        ee.step()
    assert sim.t == pytest.approx(T, abs=1e-12) and err(sim) < 1e-5
    sim.solver.set_dt(0.01)                                # then a plain run(until=) from there
    sim.run(until=T + 0.2)
    assert sim.t == pytest.approx(T + 0.2, abs=1e-12) and sim.iteration > 20


def test_steps_to_and_check_landed():
    assert steps_to(1.0, 0.1, 0.005, "run(until=1.0)") == 180
    assert steps_to(1.0, 1.0, 0.02, "run(until=1.0)") == 0
    with pytest.raises(ResolutionError, match="until = 1"):
        steps_to(1.0, 0.1, 0.0123, "run(until=1.0)")
    check_landed(1.0, 1.0 + 1e-15, 0.0, 0.01, "run")
    check_landed(1e12, 1e12 * (1 + 1e-14), 0.0, 1e9, "run")
    for t in (0.55, 1.9, 1.0 + 1e-6):
        with pytest.raises(ResolutionError, match="not at until"):
            check_landed(1.0, t, 0.0, 0.01, "run(until=1.0)")
    # a summed clock (TerrainSimulation: t += dt) carries up to n ulps; allowed, a step is not
    check_landed(200.0, 199.99999999999292, 100.0, 0.1, "run", summed_steps=1000)


def test_terrain_run_until_lands():
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi),
                              z=cn.between(bottom=lambda x: 0.1 * np.cos(x), top=1.0)),
                 name="ter_until", kappa=0.1)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = m.simulate(N=(24, 8), scheme="RK222", dt=0.1)   # N_x = 24: the metric resolved
        sim.initial(T=lambda x, z: np.sin(np.pi * z) * (1 + 0.1 * np.cos(x)))
    seen = []
    sim.run(until=3.0, callback=lambda s: seen.append(s.t), every=10)
    assert sim.t == pytest.approx(3.0, abs=1e-12) and len(seen) == 3
