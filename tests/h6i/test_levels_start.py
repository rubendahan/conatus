"""The start-consistency levels of the time steppers (timestep/algebraic.py).

* data violating a wall condition by 1e-6 or 1e-8 (relative to the row's terms, above the
  residual level 1e-10) are said inconsistent: InitialDataWarning, and explain() says so;
* with an algebraic unknown (psi of lap(psi) + w = 0), the same small violation is said, rather
  than taking the silent path "algebraic unknowns computed from the given ones";
* a quench (data violating the walls by their whole size) is said in any unit of the unknown:
  the consistency test is relative to the unknown's own size, never to an absolute 1;
* exact data stay silent.

Oracle: the heat equation on (0, 1), T = 0 at the walls; the data are known to violate the wall
rows exactly (by delta, or by the whole quench).
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InitialDataWarning


def _start(T0, scheme="CNAB2"):
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=0.5)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    s = m.simulate(N=32, scheme=scheme, dt=1e-3)
    s.initial(T=T0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.run(steps=3)
    return s, [str(x.message) for x in w if issubclass(x.category, InitialDataWarning)]


@pytest.mark.parametrize("delta", [1e-6, 1e-8])
def test_small_wall_violation_is_said(delta):
    """sin(pi x) + delta violates T = 0 by delta at both walls: the state is kept, the start says
    so and CNAB2 is damped."""
    s, msgs = _start(lambda x: np.sin(np.pi * x) + delta)
    assert msgs, f"delta = {delta:g}: no InitialDataWarning"
    assert "violates the algebraic rows" in s.explain()


def test_exact_data_still_silent():
    """The other side of the level: sin(pi x) meets the walls to rounding: no warning."""
    _, msgs = _start(lambda x: np.sin(np.pi * x))
    assert not msgs


@pytest.mark.parametrize("unit", [1.0, 1e-6, 1e-12])
def test_quench_is_said_in_any_unit(unit):
    """T0 = unit cos(pi x): the same violation (relative 1 at the walls) in another unit of T."""
    _, msgs = _start(lambda x: unit * np.cos(np.pi * x))
    assert msgs, f"unit {unit:g}: no InitialDataWarning"


def _start_psi(w0, scheme="CNAB2"):
    """w diffuses, psi is algebraic (lap(psi) + w = 0), only w is given: the start computes psi
    when the given w meets the rows, and says the state is inconsistent otherwise."""
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="wpsi", nu=0.5)
    m.scalar("w")
    m.scalar("psi")
    m.equations("dt(w) - nu*lap(w) = 0", "lap(psi) + w = 0")
    m.at("walls", w=0, psi=0)
    s = m.simulate(N=32, scheme=scheme, dt=1e-3)
    s.initial(w=w0)
    with warnings.catch_warnings(record=True) as wr:
        warnings.simplefilter("always")
        s.run(steps=3)
    return s, [str(x.message) for x in wr if issubclass(x.category, InitialDataWarning)]


@pytest.mark.parametrize("delta", [1e-6, 1e-8])
def test_small_violation_with_an_algebraic_unknown_is_said(delta):
    _, msgs = _start_psi(lambda x: np.sin(np.pi * x) + delta)
    assert msgs, f"delta = {delta:g}: no InitialDataWarning"


@pytest.mark.parametrize("unit", [1.0, 1e-12])
def test_quench_with_an_algebraic_unknown_is_said_in_any_unit(unit):
    _, msgs = _start_psi(lambda x: unit * np.cos(np.pi * x))
    assert msgs, f"unit {unit:g}: no InitialDataWarning"


def test_consistent_data_with_an_algebraic_unknown_are_silent():
    _, msgs = _start_psi(lambda x: np.sin(np.pi * x))
    assert not msgs
