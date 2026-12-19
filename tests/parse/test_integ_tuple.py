"""Lot (r051an_adv note 3): ``integ(b, (phi, z))``, a tuple of coordinates as Dedalus and
Python write it, was a syntax error of the string parser while ``integ(b, phi, z)`` worked.
Oracle: the IR built by the Python API (``integ(b, (x, y))``) and the value of the integral of a
known function (closed form), the same for both spellings."""
import numpy as np
import pytest

from conatus.errors import EquationError
from conatus.expert import CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, integ
from conatus.ir.parse import parse_equation, parse_expr


@pytest.fixture
def box():
    cs = CartesianCoordinates("x", "y", "z")
    x, y, z = cs.coords
    D = Domain(cs, [RealFourier(x, 8, (0, 2 * np.pi), dealias=1), RealFourier(y, 8, (0, 2 * np.pi), dealias=1),
                    Chebyshev(z, 8, (0, 1), dealias=1)])
    return dict(b=Field("b", D), x=x, y=y, z=z)


@pytest.mark.parametrize("text", ["integ(b, (x, z))", "integ(b, (z, x))", "integ(b, (x, z,))",
                                  "integ(b, x, z)", "integ(b, (x,), z)"])
def test_tuple_is_the_same_integral(box, text):
    ref = integ(box["b"], (box["x"], box["z"]))
    assert parse_expr(text, box) == ref, text


def test_tuple_in_an_equation(box):
    eq = parse_equation("integ(b, (x, y, z)) = 1", box)
    assert eq.lhs == integ(box["b"])


@pytest.mark.parametrize("text, words", [
    ("(x, z)", "not a quantity"),
    ("b + (b, b)", "not a quantity"),
    ("diff(b, (x, z))", "only integ takes a tuple"),
    ("integ((b, b), x)", "not an argument of integ"),
    ("integ(b, (x, w))", "not a declared coordinate"),
])
def test_tuple_elsewhere_is_refused_with_a_fix(box, text, words):
    with pytest.raises(EquationError) as e:
        parse_expr(text, box)
    assert words in str(e.value), str(e.value)


def test_tuple_integral_value(box):
    """Value of the parsed integral (reference evaluator, grid oracle): b = cos(y)^2 (1 + z) over
    x in (0, 2 pi) and z in (0, 1) is 3 pi cos(y)^2, the same for both spellings."""
    from conatus.reference.evaluate import ReferenceEvaluator
    b = box["b"]
    ev = ReferenceEvaluator(b.domain)
    Y, Z = ev.grid(box["y"]), ev.grid(box["z"])
    data = np.broadcast_to(np.cos(Y) ** 2 * (1 + Z), ev.shape_of(b)).copy()
    exact = 3 * np.pi * np.cos(ev.grid(box["y"])) ** 2
    for text in ("integ(b, (x, z))", "integ(b, x, z)"):
        got = np.asarray(ev.evaluate(parse_expr(text, box), {b: data}, {}))
        assert np.allclose(np.broadcast_to(got, np.broadcast_shapes(got.shape, exact.shape)),
                           np.broadcast_to(exact, np.broadcast_shapes(got.shape, exact.shape)),
                           rtol=1e-12, atol=1e-12), text
