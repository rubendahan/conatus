"""GL2 (GPT numerical review of 0.5.0): after a restart that discarded the multistep history, the
FlowMap's map, jvp and vjp run the same start-up as a fresh solver.

Oracle: on u' = -u every Fourier mode is multiplied by the same factor; with startup='rk443' and
two half steps, the RK443 factor R(h) = -8 (h^3 - 6h - 6) / (3 (h + 2)^4) (elimination of its four
implicit stages, independent of Conatus) starts the BDF3 recurrence. Before the fix the restarted
map ran the start-up on every step (0.0820 instead of 0.0881, jvp/vjp 0.0881: 7.4 %)."""
import warnings
from pathlib import Path

import numpy as np
import pytest

import conatus as cn


def _R(h):
    return -8 * (h ** 3 - 6 * h - 6) / (3 * (h + 2) ** 4)


def _sbdf3(dt, steps):
    r = _R(dt / 2) ** 2
    y = [1.0, r, r * r]
    for _ in range(2, steps):
        y.append((3 * y[-1] - 1.5 * y[-2] + y[-3] / 3) / (11 / 6 + dt))
    return y[-1]


def _sim(a, scheme):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), a=a)
    m.scalar("u")
    m.equations("dt(u) + u = explicit(a*u)")
    return m.simulate(N=8, scheme=scheme, dt=0.5, startup="rk443", startup_substeps=2)


def _restarted(tmp_path: Path, scheme):
    old = _sim(0.1, scheme)
    old.initial(u=1.0).run(steps=10)
    path = old.save(tmp_path / "state.npz")
    sim = _sim(0.0, scheme)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # the CheckpointWarning of the discarded history
        sim.restart(path, allow=("a",))
    return sim


@pytest.mark.parametrize("scheme", ["SBDF3", "SBDF1", "CNAB2", "CNLF2"])
def test_restarted_flowmap_matches_its_derivatives(tmp_path, scheme):
    sim = _restarted(tmp_path, scheme)
    assert sim.solver._history_origin == 10
    x = np.array(sim.solver.X, copy=True)
    i = int(np.argmax(np.abs(x)))
    fm = sim.flowmap(2.5)
    val = fm(x)[i] / x[i]
    assert sim.solver._history_origin == 10 and sim.solver.iteration == 10   # restore=True
    jvp, vjp = fm.jvp(x, x)[i] / x[i], fm.vjp(x, x)[i] / x[i]
    fresh = _sim(0.0, scheme)
    fresh.initial(u=1.0)
    fval = fresh.flowmap(2.5)(x)[i] / x[i]
    assert val == pytest.approx(fval, rel=1e-13, abs=1e-15)
    assert jvp == pytest.approx(val, rel=1e-12, abs=1e-15)
    assert vjp == pytest.approx(val, rel=1e-12, abs=1e-15)
    if scheme == "SBDF3":
        assert val == pytest.approx(_sbdf3(0.5, 5), rel=1e-13)


def test_restore_puts_back_history_origin(tmp_path):
    sim = _restarted(tmp_path, "SBDF2")
    s = sim.solver
    fm = sim.flowmap(1.0)
    fm(np.array(s.X, copy=True))
    assert s._history_origin == 10
    s._history_origin = 7                          # an instance value is put back as it was
    fm(np.array(s.X, copy=True))
    assert s._history_origin == 7
