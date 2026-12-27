"""A coordinate whose derivative name is an operator (native layer).

The derivative along a coordinate c is written dc(u). For a coordinate named iv that is div(u), the
divergence: read as either, the equation is another one without a word. Refused with both readings,
as dt(u) is for a coordinate named t. Oracle: the documented refusal, and the divergence under
another name as control.
"""
import pytest

import conatus as cn
from conatus.errors import EquationSyntaxError


def _box(name):
    m = cn.Model(cn.Box(**{name: cn.periodic(1.0), "z": cn.walls(0, 1)}))
    m.velocity("v")
    m.scalar("p")
    return m


def test_divergence_beside_a_coordinate_iv_is_refused_with_both_readings():
    with pytest.raises(EquationSyntaxError) as e:
        _box("iv").equations("div(v) = 0")
    msg = str(e.value)
    assert "'div' is ambiguous: the operator div(), or the derivative along the coordinate 'iv'" in msg, msg
    assert "diff(u, iv)" in msg, msg


def test_divergence_beside_another_coordinate_is_accepted():
    _box("ivv").equations("div(v) = 0")
