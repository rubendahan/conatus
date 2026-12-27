"""A base state with the wrong number of components.

On Box(x, y) the velocity has 2 components; about={u: lambda y: (U, 0*y, 0*y)} gave a bare NumPy
ValueError ("operands could not be broadcast together ... (3,1,48) ... (2,1,48)") at the
discretization. Now a typed InputTypeError names both counts; 2 components and a single array
(broadcast to every component, as before) are accepted.
"""
from __future__ import annotations

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InputTypeError


def _model():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), name="P", Re=100.0)
    u = m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - lap(u)/Re + grad(p) = -u@grad(u)", "div(u) = 0")
    m.at("walls", u=0)
    return m, u


def _gain(base):
    m, u = _model()
    return m.linearize(about={u: base}, base_residual="accept").optimal_gain(
        16, k=1.0, t0=0.0, T=1.0, steps=50, scheme="RK443")


def test_three_components_on_a_2d_box_is_a_typed_refusal():
    with pytest.raises(InputTypeError, match="3 components given, the unknown has 2 components"):
        _gain(lambda y: (1 - y * y, 0 * y, 0 * y))
    m, u = _model()
    with pytest.raises(InputTypeError, match="3 components"):
        m.linearize(about={u: lambda y: (1 - y * y, 0 * y, 0 * y)},
                    base_residual="accept").eigenvalues(16, k=1.0)


def test_two_components_and_a_single_array_are_accepted():
    assert _gain(lambda y: (1 - y * y, 0 * y)).G > 0
    assert _gain(lambda y: 0 * y).G > 0
