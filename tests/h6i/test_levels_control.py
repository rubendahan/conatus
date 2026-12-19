"""Adaptive time steps (EmbeddedError) honour their tolerance.

* no step is accepted with an error estimate above tol: dt pushed up after the controller
  settles gives attempts between tol and about 3 tol, each rejected and retried;
* the error is measured against the variation of an unknown, not its size: a constant added to
  the data does not change the estimate (0.5.2: against the running offset-free scales).

Oracles: Burgers with the Cole-Hopf closed form; the heat equation, whose mean is conserved
exactly, so the step error relative to the variation cannot depend on the mean.
"""
import numpy as np

import conatus as cn
from conatus.expert import EmbeddedError

NU, A0, A1 = 0.1, 1.0, 0.8


def _exact(x, t):
    E = A1 * np.exp(-NU * t)
    return 2 * NU * E * np.sin(x) / (A0 + E * np.cos(x))


def test_no_step_accepted_above_tol():
    """After the controller settles, dt is pushed up by 10 % to 30 % (estimate about 1.5 to 2.9 x
    the settled one for a 4th-order estimate): every such attempt above tol is rejected and
    retried, so every accepted estimate is <= tol and some rejections happened."""
    tol = 1e-6
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="burgers", nu=NU)
    m.scalar("u")
    m.equations("dt(u) - nu*dx(dx(u)) = -u*dx(u)")
    sim = m.simulate(N=64, scheme="RK443", dt=1e-3)
    sim.initial(u=lambda x: _exact(x, 0.0))
    e = EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)
    errs = [e.step() for _ in range(40)]
    for bump in (1.10, 1.15, 1.20, 1.25, 1.30) * 3:
        sim.solver.set_dt(sim.solver.dt * bump)
        errs += [e.step() for _ in range(5)]
    assert max(errs) <= tol, max(errs)
    assert e.rejected > 0                      # the level was actually exercised
    err = float(np.abs(sim.grid("u") - _exact(np.asarray(sim.coordinate("x")), sim.solver.t)).max())
    assert err < 1e-5


def _heat_estimate(U0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="heat", nu=NU)
    m.scalar("u")
    m.equations("dt(u) - nu*dx(dx(u)) = 0")
    sim = m.simulate(N=32, scheme="RK443", dt=0.2)
    sim.initial(u=lambda x: U0 + np.sin(x) + 0.5 * np.cos(2 * x))
    e = EmbeddedError(sim.solver)                       # measure only, fixed dt
    return e.step()


def test_error_is_measured_against_the_variation_not_the_mean():
    """Heat with u0 = U0 + sin x + cos(2x)/2: the estimate at U0 = 1e6 equals the one at U0 = 0.
    Measured against max |u| it would be 1e6 x smaller, every step accepted at a tol 1e6 times
    looser than asked."""
    e0, e6 = _heat_estimate(0.0), _heat_estimate(1e6)
    assert e0 > 1e-9                                    # the estimate is above round-off
    assert abs(e6 / e0 - 1.0) < 1e-2, (e0, e6)
