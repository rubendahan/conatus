""" and D4: two trajectories served as one.

D3: ``sim.initial()`` re-run (a notebook cell) after outputs were written appended the second
trajectory to the file of the first: times 0, .1, .2, .3, .1, .2, .3, no t = 0 row for the second,
a non-unique time index. D4: a Studio run id used again (the guide's ``rb_watch.py`` run twice)
served the scalars of both runs as one series (iterations 10..200, then 10..100).

Oracle (D3): u_t = kappa u_xx with u0 = A sin 3x has u = A exp(-9 kappa t) sin 3x. Controls:
initial() called again before any step is accepted; a new simulation writes its own file with
the closed-form amplitudes; a reader of one run id after two runs holds the second run only."""
import numpy as np
import pytest

import conatus as cn
from conatus.errors import OptionError
from conatus.studio.client import read_run
from conatus.telemetry import SpoolReader

KAPPA = 0.2


def _heat(A=1.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="heat", kappa=KAPPA)
    m.scalar("u")
    m.equations("dt(u) = kappa*dx(dx(u))")
    sim = m.simulate(32, scheme="RK443", dt=0.01)
    sim.initial(u=lambda x: A * np.sin(3 * x))
    return sim


def test_initial_after_written_rows_is_refused(tmp_path):
    sim = _heat()
    sim.output(tmp_path / "a.h5", ["u"], every=10, mode="w")
    sim.run(steps=30)
    with pytest.raises(OptionError, match="already wrote a trajectory"):
        sim.initial(u=lambda x: 2 * np.sin(3 * x))
    t = np.asarray(cn.io.read(tmp_path / "a.h5").sim_time)
    assert np.allclose(t, [0, .1, .2, .3])


def test_checkpoints_count_too(tmp_path):
    sim = _heat()
    sim.checkpoints(tmp_path / "chk", every=10)
    sim.run(steps=20)
    with pytest.raises(OptionError, match="CheckpointSeries"):
        sim.initial(u=0)


def test_control_initial_before_any_step_and_a_new_simulation(tmp_path):
    sim = _heat()
    sim.output(tmp_path / "b.h5", ["u"], every=10, mode="w")
    sim.initial(u=lambda x: 2 * np.sin(3 * x))           # nothing written yet: accepted
    sim.run(steps=30)
    data = cn.io.read(tmp_path / "b.h5")
    u = np.asarray(data.tasks["u"])
    amp = np.abs(u).max(axis=tuple(range(1, u.ndim)))
    t = np.arange(4) * 0.1
    assert np.allclose(np.asarray(data.sim_time), t)
    assert np.allclose(amp, 2 * np.exp(-9 * KAPPA * t), rtol=1e-6)


def test_properties_are_not_concerned():
    sim = _heat()
    sim.properties(every=5, m="u")
    sim.run(steps=10)
    sim.initial(u=0)                                       # last evaluation only: no history


def _watched(spool, A, steps):
    sim = _heat(A)
    sim.watch("same", stats={"amp": lambda s: float(np.abs(s.grid("u")).max())},
              scalars_every_s=1e-9, poll=5, spool=spool)
    sim.run(steps=steps)
    sim.unwatch()


def test_a_reused_run_id_starts_a_new_history(tmp_path):
    _watched(tmp_path, 1.0, 40)
    _watched(tmp_path, 2.0, 20)
    for st in (read_run(tmp_path, "same"), _poll(tmp_path)):
        its = [r["iteration"] for r in st.scalars]
        assert its and max(its) <= 20 and its == sorted(its), its
        amp = [r["amp"] for r in st.scalars if "amp" in r]
        assert amp and amp[0] > 1.5                          # the second run's amplitude
    assert (tmp_path / "same.jsonl.previous").exists()


def _poll(spool):
    r = SpoolReader(spool, max_scalars=1000, max_logs=100)
    r.poll()
    return r.runs["same"]


def test_reader_splits_a_file_at_a_second_header():
    from conatus.telemetry.reader import RunState
    st = RunState("x", 100, 100)
    st.ingest({"kind": "header", "run_id": "x", "wall": 1.0})
    st.ingest({"kind": "scalars", "run_id": "x", "wall": 1.0, "iteration": 10})
    st.ingest({"kind": "header", "run_id": "x", "wall": 2.0})
    st.ingest({"kind": "scalars", "run_id": "x", "wall": 2.0, "iteration": 5})
    assert [r["iteration"] for r in st.scalars] == [5]
