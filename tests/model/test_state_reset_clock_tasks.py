"""0.5.2: three run-loop findings, each against a closed form.

* K2: ``sim.properties`` after a second ``sim.initial()`` (or a ``restart``) returned the last
  evaluation of the previous trajectory (max 1.04 where the state's max was 2.95), with only
  ``evaluated_at`` showing it. Now ``initial()`` and ``restart()`` reset the properties, and a
  reduction re-evaluates when its evaluation is ahead of the clock.
* K5: ``TerrainSimulation.run(until=...)`` raised bare ValueError / OverflowError / TypeError for
  nan, inf and "300", ran ``until=True`` to t = 1, and summed its clock (t = 99.9999999999986
  after 1000 steps of 0.1). Now ``until`` is a finite real number (``OptionError`` otherwise) and
  the clock is t0 + k dt.
* K6: ``sim.output(path, {"tt": "t"})`` was refused ("'t' is not an unknown") while
  ``sim.evaluate("t")`` worked. A bare name that is not an unknown but that the simulation
  evaluates (the time, a parameter) is now an expression task, in outputs and in properties.

Oracle: the heat equation on a periodic x Chebyshev box, T = cos x cos(pi z/2) e^{-r t}
(r = kappa (1 + pi^2/4)), and the clock arithmetic t = t0 + k dt."""
from __future__ import annotations

import math
import warnings

import h5py
import numpy as np
import pytest

import conatus as cn
from conatus.errors import ConatusError, InputTypeError, OptionError

KAPPA = 0.1
R1 = KAPPA * (1 + (np.pi / 2) ** 2)


def mode(x, z):
    return np.cos(x) * np.cos(np.pi * z / 2)


def heat(dt=0.01, t0=None, amp=1.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="heat_r052b",
                 kappa=KAPPA)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = m.simulate(N=(8, 16), scheme="RK443", dt=dt)
        sim.initial(T=lambda x, z: amp * mode(x, z), **({} if t0 is None else {"t": t0}))
    return sim


def grid_max(sim, amp, t_elapsed):
    """The closed-form maximum over the simulation's grid points."""
    x, z = sim.coordinate("x")[:, None], sim.coordinate("z")[None, :]
    return float(np.max(amp * mode(x, z))) * math.exp(-R1 * t_elapsed)


# ---------------------------------------------------------------- K2: properties after a new state
def test_properties_after_second_initial_read_the_new_state():
    sim = heat()
    p = sim.properties(every=5, T="T")
    sim.run(steps=10)
    assert p.evaluated_at == (10, pytest.approx(0.1))
    assert p.max("T") == pytest.approx(grid_max(sim, 1.0, 0.1), rel=1e-7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.initial(T=lambda x, z: 3 * mode(x, z))
    # right after initial(): the new initial state, not the old iteration 10
    assert p.max("T") == pytest.approx(grid_max(sim, 3.0, 0.0), rel=1e-12)
    assert p.evaluated_at == (0, 0.0)
    sim.run(steps=3)            # fewer than every: the run does not evaluate, the read does
    assert p.max("T") == pytest.approx(grid_max(sim, 3.0, 0.03), rel=1e-7)   # 0.5.0: 1.04
    assert p.evaluated_at == (3, pytest.approx(0.03))
    sim.run(steps=2)            # iteration 5: the run evaluates again
    assert p.evaluated_at == (5, pytest.approx(0.05))
    assert p.max("T") == pytest.approx(grid_max(sim, 3.0, 0.05), rel=1e-7)


def test_properties_after_restart_read_the_checkpoint_state(tmp_path):
    sim = heat()
    p = sim.properties(every=5, T="T")
    sim.run(steps=5)
    ck = sim.save(tmp_path / "ck.h5")
    sim.run(steps=10)
    assert p.evaluated_at[0] == 15
    sim.restart(ck)
    assert sim.iteration == 5
    assert p.max("T") == pytest.approx(grid_max(sim, 1.0, 0.05), rel=1e-7)
    assert p.evaluated_at == (5, pytest.approx(0.05))


def test_properties_evaluation_ahead_of_the_clock_is_not_served():
    """A state set behind the last evaluation by another route (the expert solver): the
    evaluation at iteration 10 is ahead of the clock at 0, the reduction re-evaluates."""
    sim = heat()
    p = sim.properties(every=5, T="T")
    sim.run(steps=10)
    sim.solver.set_state({sim.compiled.fields["T"]: lambda x, z: 2 * mode(x, z)})
    assert p.max("T") == pytest.approx(grid_max(sim, 2.0, 0.0), rel=1e-12)
    assert p.evaluated_at == (0, 0.0)


# ---------------------------------------------------------------- K5: mapped-box until and clock
def terrain(dt=0.1):
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi),
                              z=cn.between(bottom=lambda x: 0.1 * np.cos(x), top=1.0)),
                 name="terrain_r052b", kappa=KAPPA)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = m.simulate(N=(24, 8), scheme="RK222", dt=dt)
    sim.initial(T=lambda x, z: np.sin(np.pi * z) * (1 + 0.1 * np.cos(x)))
    return sim


def test_terrain_clock_is_t0_plus_k_dt():
    sim = terrain()
    sim.run(steps=1000)
    assert sim.t == 1000 * 0.1                       # 100.0 exactly (0.5.0: 99.9999999999986)
    sim.run(until=200.0)
    assert sim.iteration == 2000 and sim.t == 2000 * 0.1
    sim.run(until=np.float64(200.5))                 # a NumPy real is a real number
    assert sim.iteration == 2005 and sim.t == 2005 * 0.1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, False, "300",
                                 1 + 0j])
def test_terrain_until_must_be_a_finite_real(bad):
    sim = terrain()
    X = sim.X.copy()
    with pytest.raises(OptionError, match="until"):
        sim.run(until=bad)
    assert sim.iteration == 0 and sim.t == 0.0 and np.array_equal(sim.X, X)


# ---------------------------------------------------------------- K6: "t" and parameters as tasks
def test_output_task_t_is_the_row_time(tmp_path):
    t0, dt = 0.37, 0.013
    sim = heat(dt=dt, t0=t0)
    path = tmp_path / "a.h5"
    sim.output(path, {"tt": "t", "k": "kappa", "T": "T"}, every=4)    # 0.5.0: InputTypeError
    sim.run(steps=12)
    with h5py.File(path) as f:
        st = f["scales/sim_time"][()]
        tt, k, T = f["tasks/tt"][()], f["tasks/k"][()], f["tasks/T"][()]
        desc = f.attrs["tasks"]
    np.testing.assert_allclose(st, t0 + dt * np.arange(0, 13, 4), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(np.ravel(tt), st)
    np.testing.assert_array_equal(np.ravel(k), KAPPA)
    x, z = sim.coordinate("x")[:, None], sim.coordinate("z")[None, :]
    for row, t in zip(T, st, strict=True):           # the state task is unchanged: closed form
        np.testing.assert_allclose(row, mode(x, z) * math.exp(-R1 * (t - t0)), atol=1e-7)
    assert "expression t" in str(desc) and "grid values of T" in str(desc)
    # the same tasks append to the file (descriptions compared on mode="a")
    sim.output(path, {"tt": "t", "k": "kappa", "T": "T"}, every=4, mode="a")


def test_properties_task_t_and_unknown_names_still_refused(tmp_path):
    sim = heat(dt=0.01, t0=0.5)
    p = sim.properties(every=2, tt="t")
    sim.run(steps=4)
    assert p.max("tt") == sim.t == pytest.approx(0.54, abs=1e-15)
    with pytest.raises(InputTypeError, match="not an unknown"):
        sim.output(tmp_path / "b.h5", {"x1": "Tt"}, every=1)
    with pytest.raises(InputTypeError, match="not an unknown"):
        sim.properties(every=1, x1="Tt")
    # a component of a name that is not an unknown stays refused (not read as an expression)
    with pytest.raises(ConatusError):
        sim.output(tmp_path / "c.h5", {"x1": "t.x"}, every=1)
