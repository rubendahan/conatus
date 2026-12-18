"""V7: a run with a pointwise term that is not smooth states its limit at run time.

On 0.5.0 ``dt(u) = abs(u - 1.5)`` gave a rate error of 1.5 % at N = 32, the same at every dt, and
only ``explain()`` said that pointwise terms are not alias-free. Oracle: the exact pointwise
solution, u - 1.5 = v0 exp(t) where v0 > 0 and v0 exp(-t) where v0 < 0 (the equation has no
derivative in space, so each point evolves alone). It checks the statement itself: at fixed N the
error does not fall with dt, and it falls with N."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning

T_END = 0.5


def _sim(rhs: str, N: int, dt: float):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="kink")
    m.scalar("u")
    m.equations(f"dt(u) = {rhs}")
    return m.simulate(N=N, scheme="RK443", dt=dt).initial(u=lambda x: 1.5 + 0.5 * np.sin(x))


def _error(N: int, dt: float) -> float:
    sim = _sim("abs(u - 1.5)", N, dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CorrectnessWarning)
        sim.run(until=T_END)
    x = sim.coordinate("x")
    v0 = 0.5 * np.sin(x)
    exact = 1.5 + np.where(v0 > 0, v0 * np.exp(T_END), v0 * np.exp(-T_END))
    return float(np.max(np.abs(sim.grid("u") - exact)))


def test_the_limit_is_stated_once_at_the_first_run():
    sim = _sim("abs(u - 1.5)", 32, 1e-2)
    with pytest.warns(CorrectnessWarning, match=r"abs\(\).*does not fall as dt does"):
        sim.run(steps=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        sim.run(steps=2)                            # stated once per simulation
    assert "Not smooth: abs()" in sim.explain()
    assert "Not smooth: abs()" in sim.explain(full=True)


@pytest.mark.parametrize("rhs", ["-u*u*u + u", "exp(-u) - 0.2", "abs(1.5)*u"])
def test_no_statement_for_smooth_terms(rhs):
    sim = _sim(rhs, 32, 1e-2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        sim.run(steps=2)
    assert "Not smooth" not in sim.explain()


def test_the_statement_is_true_error_set_by_n_not_by_dt():
    coarse, finer_dt = _error(32, 1e-2), _error(32, 5e-3)
    assert coarse > 1e-4                            # the kink costs accuracy at N = 32
    assert 0.8 < coarse / finer_dt < 1.25           # halving dt changes nothing
    assert _error(256, 5e-3) < 0.5 * coarse          # raising N does
