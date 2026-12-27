"""A constant drift across a plane layer, dt(q) = q'' + P q' on -1/2 < z < 1/2, on a grid too coarse for the layer
of thickness 1/P at the outflow wall.

By the maximum principle no solution grows, whatever P. The discrete problem does grow while N is below about
1.3 sqrt(P) with a value at both walls, and 3 sqrt(P) with a flux at the inflow. The user must then be told during
the run, on every N and from a start that is itself resolved (a polynomial that meets the conditions).
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import UnderResolvedWarning

P = 1000.0
START = {"value": lambda z: (1 - 4 * z * z) * (1 + z), "flux": lambda z: (z + 0.5) * (1.5 - z)}


def layer(inflow, n, dt):
    m = cn.Model(cn.Box(z=cn.walls(-0.5, 0.5)), P=P)
    m.scalar("q")
    m.equations("dt(q) - lap(q) - P*dz(q) = 0")
    m.at("z=-0.5", "q = 0")
    m.at("z=0.5", "q = 0" if inflow == "value" else "dz(q) = 0")
    sim = m.simulate(n, scheme="SBDF2", dt=dt)
    sim.initial(q=START[inflow])
    return sim


@pytest.mark.parametrize("inflow", ["value", "flux"])
@pytest.mark.parametrize("n", [8, 12, 16, 20])
def test_a_drift_run_too_coarse_for_its_layer_says_so(inflow, n):
    """The warning comes within the first 200 steps, in which the false growth passes twice the start."""
    dt = 0.3 / (P * n)
    sim = layer(inflow, n, dt)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        sim.run(until=200 * dt)
    assert np.abs(np.asarray(sim.grid("q"))).max() > 2.4, "no false growth: the case no longer tests the warning"
    assert any(issubclass(w.category, UnderResolvedWarning) for w in seen)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="known limit: a drift whose wall layer the grid does not resolve grows between walls")
@pytest.mark.parametrize("n", [8, 16, 20])
def test_a_drift_never_grows_with_a_value_at_both_walls(n):
    """Maximum principle: max |q| never exceeds its value at the start, below 1.2 here."""
    dt = 0.3 / (P * n)
    sim = layer("value", n, dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run(until=200 * dt)
    assert np.abs(np.asarray(sim.grid("q"))).max() < 1.2
