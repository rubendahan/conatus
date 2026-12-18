"""Observed order with a time-dependent interior coefficient (survey of Ruben's projects, 09/12:
another code measured order 1.1 instead of 3 when a base flow U(y, t) multiplying the unknown was
frozen over the Runge-Kutta stages).

u_t + cos(t) u_x = nu u_xx on the 2-pi torus, u0 = sin(x): exact u = exp(-nu t) sin(x - sin t)
(characteristics, independent of Conatus). The coefficient cos(t) is evaluated at each stage or
history time, so every scheme keeps its nominal order (RKSMR shows 3 here, above its 2)."""
import numpy as np
import pytest

import conatus as cn
from conatus.reference import transforms as T

NU = 0.1
ORDERS = {"SBDF1": 1, "SBDF2": 2, "SBDF3": 3, "SBDF4": 4, "RK111": 1, "RK222": 2, "RK443": 3,
          "CNAB1": 1, "CNAB2": 2, "MCNAB2": 2, "CNLF2": 2, "RKSMR": 2, "RKGFY": 2}


def _sim(scheme, n):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), nu=NU)
    m.scalar("u")
    m.equations("dt(u) - nu*dx(dx(u)) = explicit(-cos(t)*dx(u))")
    sim = m.simulate(N=32, scheme=scheme, dt=1.0 / n, startup="rk443")
    sim.initial(u=lambda x: np.sin(x))
    return sim


def _error(scheme, n):
    sim = _sim(scheme, n)
    sim.run(steps=n)
    s = sim.solver
    x = T.grid(s.plan.domain.bases[0], dealias=False)
    return float(np.max(np.abs(s.grid("u") - np.exp(-NU * s.t) * np.sin(x - np.sin(s.t)))))


@pytest.mark.parametrize("scheme", sorted(ORDERS))
def test_time_dependent_coefficient_keeps_the_order(scheme):
    n0 = 40 if ORDERS[scheme] < 4 else 20
    e1, e2 = _error(scheme, n0), _error(scheme, 2 * n0)
    p = np.log2(e1 / e2)
    assert p > ORDERS[scheme] - 0.15, (scheme, e1, e2, p)


def test_explain_states_stage_time_evaluation():
    txt = _sim("RK443", 10).explain()
    assert "evaluated at each stage time" in txt and "never frozen" in txt
    txt = _sim("CNAB2", 10).explain()
    assert "at the time of each level" in txt
