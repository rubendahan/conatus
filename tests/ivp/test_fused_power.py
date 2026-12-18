"""The fused right-hand side refused valid equations with a constant power
((1/s)*u*dx(u), (...)/c) with "node Power not supported". Constant powers (a number or parameter
raised to any exponent) and whole powers of field expressions are expanded; other powers are
refused with a message that names the term and the evaluator. Oracle: the reference evaluator
(f_backend='evaluator') and the same equation with r = 1/s written as a parameter."""
import numpy as np
import pytest

import conatus as cn
from conatus.timestep.spectral import SpectralError


def _run(text, f_backend, steps=20, **params):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi * 4)), **params)
    m.scalar("u")
    m.equations(text)
    sim = m.simulate(N=64, scheme="RK443", dt=0.01, f_backend=f_backend)
    sim.initial(u=lambda x: np.cos(x / 4) * (1 + np.sin(x / 4)))
    sim.run(steps=steps)
    return np.array(sim.solver.X, copy=True)


@pytest.mark.parametrize("text", [
    "dt(u) + lap(u) + lap(lap(u)) = -(1/s)*u*dx(u)",
    "dt(u) + lap(u) + lap(lap(u)) = -(u*dx(u))/s",
    "dt(u) + lap(u) + lap(lap(u)) = -dx(u**2)/(2*s)",
    "dt(u) + lap(u) + lap(lap(u)) = -s**(-1)*u*dx(u)",
])
def test_constant_powers_in_fused_rhs(text):
    ref = _run("dt(u) + lap(u) + lap(lap(u)) = -r*u*dx(u)", "evaluator", r=0.5, s=2.0, c=1.0)
    ev = _run(text, "evaluator", s=2.0, c=1.0)
    fu = _run(text, "fused", s=2.0, c=1.0)
    assert np.max(np.abs(fu - ev)) < 1e-12 * np.max(np.abs(ev))
    assert np.max(np.abs(ev - ref)) < 1e-10 * np.max(np.abs(ref))


def test_fractional_power_of_a_field_is_refused_with_the_way_out():
    with pytest.raises(SpectralError, match="f_backend='evaluator'"):
        _run("dt(u) + lap(u) + lap(lap(u)) = -sqrt(1 + u**2)*dx(u)", "fused", steps=1)
