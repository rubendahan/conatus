"""Lot ir53: string parser items of and review c0.

- a repeated coordinate of integ() (integ(u, z, z), integ(b, (x, x))) was read as one integral:
  refused, naming the coordinate. Oracle: SymPy, the iterated integral of the text.
- a namespace name equal to a wall keyword (left = 0.3) turned u(z=left) into a trace at that
  value: refused. Oracle: the closed-form trace of u = z at the wall.
- the middle dot of u·grad(T), accepted by the native equations, was refused by every other string
  entry: the tokenizer reads it as '@'. Oracle: the same IR as the '@' spelling (structural
  equality), and bitwise equal sim.evaluate values.
- a coordinate named t (native layer): its derivative name dt is the time derivative; dt(u) is
  refused there with both readings, diff(u, t) stays. Controls: closed forms along t and tt.
The 34 non-repeated integ tuple forms of the adversarial review keep their result and message.
"""
import numpy as np
import pytest
import sympy as sp

import conatus as cn
from conatus.errors import CoordinateError, EquationSyntaxError, InputTypeError
from conatus.expert import (CartesianCoordinates, Chebyshev, Domain, Field, Parameter, RealFourier, integ,
                            interp)
from conatus.ir.parse import parse_equation, parse_expr, to_string
from conatus.reference.evaluate import ReferenceEvaluator


@pytest.fixture
def box():
    cs = CartesianCoordinates("x", "y", "z")
    x, y, z = cs.coords
    D = Domain(cs, [RealFourier(x, 8, (0, 2 * np.pi), dealias=1), RealFourier(y, 8, (0, 2 * np.pi), dealias=1),
                    Chebyshev(z, 8, (0, 1), dealias=1)])
    return dict(b=Field("b", D), x=x, y=y, z=z)


# ---- repeated integ coordinate ---------------------------------------------------------------

@pytest.mark.parametrize("text, coord", [("integ(b, x, x)", "x"), ("integ(b, (x, x))", "x"),
                                         ("integ(b, (x, z), x)", "x"), ("integ(b, (x,), (x,))", "x"),
                                         ("integ(b, (x, y, z, x))", "x"), ("integ(b, z, y, z)", "z")])
def test_repeated_coordinate_is_refused(box, text, coord):
    with pytest.raises(EquationSyntaxError) as e:
        parse_expr(text, box)
    assert f"the coordinate '{coord}' is given twice" in str(e.value), str(e.value)


@pytest.mark.parametrize("names, coord", [(("x", "x"), "x"), (("x", "z", "x"), "x"), (("z", "y", "z"), "z")])
def test_api_repeated_coordinate_is_refused_like_the_parser(box, names, coord):
    """The Python API integ(b, (x, x)) collapsed to integ(b, x) silently; it now refuses with the
    parser's message (same words, a CoordinateError rather than a syntax error)."""
    with pytest.raises(CoordinateError) as e:
        integ(box["b"], tuple(box[n] for n in names))
    text = "integ(b, (" + ", ".join(names) + "))"
    with pytest.raises(EquationSyntaxError) as p:
        parse_expr(text, box)
    msg = f"integ: the coordinate '{coord}' is given twice"
    assert msg in str(e.value) and msg in str(p.value), (str(e.value), str(p.value))
    assert e.value.why == p.value.why and e.value.fix == p.value.fix


def test_repeated_coordinate_is_not_the_single_integral(box):
    """Why the repeat cannot be read as integ(b, x): SymPy's iterated integral of b = 1 + z
    written integ(b, x, x) is (2 pi)^2 (1 + z), the single one 2 pi (1 + z)."""
    X, Z = sp.symbols("x z", real=True)
    double = sp.integrate(1 + Z, (X, 0, 2 * sp.pi), (X, 0, 2 * sp.pi))
    single = sp.integrate(1 + Z, (X, 0, 2 * sp.pi))
    assert sp.simplify(double - single) != 0
    b, z = box["b"], box["z"]
    ev = ReferenceEvaluator(b.domain)
    data = np.broadcast_to(1 + ev.grid(z), ev.shape_of(b)).copy()
    got = np.asarray(ev.evaluate(parse_expr("integ(b, x)", box), {b: data}, {}))
    ref = sp.lambdify(Z, single, "numpy")(ev.grid(z))
    shape = np.broadcast_shapes(got.shape, ref.shape)
    assert np.allclose(np.broadcast_to(got, shape), np.broadcast_to(ref, shape), rtol=1e-13, atol=1e-13)


def test_single_coordinates_unchanged(box):
    b, x, y, z = box["b"], box["x"], box["y"], box["z"]
    assert parse_expr("integ(b, x, z)", box) == integ(b, (x, z))
    assert parse_expr("integ(b, (z, x))", box) == integ(b, (x, z))
    assert parse_expr("integ(integ(b, x), z)", box) == integ(integ(b, x), z)
    assert parse_expr("integ(b)", box) == integ(b, (x, y, z))
    assert parse_equation("integ(b, (x, y, z)) = 1", box).lhs == integ(b)


# the forms of the adversarial review (section 5) that repeat no coordinate: same outcome
FORMS = [
    ('integ(b, (x, z))', 'OK integ(b, x, z)'),
    ('integ(b, ((x, z)))', 'OK integ(b, x, z)'),
    ('integ(b, ((x, y), z))', 'EquationSyntaxError: integ: a parenthesised list is not an argument of integ'),
    ('integ(b, (x, (y, z)))', 'EquationSyntaxError: integ: a parenthesised list is not an argument of integ'),
    ('integ(b, ())', "EquationSyntaxError: expected a number, a name or '(', found ')'"),
    ('integ(b, (x,),)', "EquationSyntaxError: expected a number, a name or '(', found ')'"),
    ('integ(b, (x))', 'OK integ(b, x)'),
    ('integ(b, (,))', "EquationSyntaxError: expected a number, a name or '(', found ','"),
    ('integ(b, (x,,z))', "EquationSyntaxError: expected a number, a name or '(', found ','"),
    ('integ(b, (x z))', "EquationSyntaxError: expected ')' to close the parenthesis, found 'z'"),
    ('integ(b, (x, 1))', 'EquationSyntaxError: integ: expected a coordinate name here'),
    ('integ(b, (x, -z))', "EquationSyntaxError: 'z' is a Coordinate, not a quantity"),
    ('integ(b, (x, z)(b))', 'EquationSyntaxError: a parenthesised list (a, b) is not a quantity'),
    ('integ(b, (x, z))[0]', 'EquationSyntaxError: TensorError: cannot take a component of a scalar'),
    ('(x, z)[0]', 'EquationSyntaxError: a parenthesised list (a, b) is not a quantity'),
    ('(b, b)[0]', 'EquationSyntaxError: a parenthesised list (a, b) is not a quantity'),
    ('integ(b, (x, z)) ** 2', 'OK integ(b, x, z)**2'),
    ('-(x, z)', 'EquationSyntaxError: a parenthesised list (a, b) is not a quantity'),
    ('integ(b, x=(x, z))', "EquationSyntaxError: integ() has no keyword argument 'x'"),
    ('integ(b, coords=(x, z))', "EquationSyntaxError: integ() has no keyword argument 'coords'"),
    ("interp(b, (z), 'left')", 'OK b(z=0)'),
    ("interp(b, (z,), 'left')", 'EquationSyntaxError: interp: a parenthesised list is not an argument of interp'),
    ('lift(b, (z,), -1)', 'EquationSyntaxError: lift: a parenthesised list is not an argument of lift'),
    ('diff(b, (x,))', 'EquationSyntaxError: diff: a parenthesised list is not an argument of diff'),
    ('dt((b, b))', 'EquationSyntaxError: dt: a parenthesised list is not an argument of dt'),
    ('integ(integ(b, (x,)), (z,))', 'OK integ(integ(b, x), z)'),
    ('integ(b, (z, x)) - integ(b, (x, z))', 'OK 0'),
    ('integ((b), (x, y, z))', 'OK integ(b, x, y, z)'),
    ("integ(b, (y, 'left'))", "EquationSyntaxError: a string is only allowed as a trace position ('left'/'right')"),
    ("integ(b, ('left',))", "EquationSyntaxError: a string is only allowed as a trace position ('left'/'right')"),
    ('integ(b, (b,))', "UndeclaredVariableError: 'b' is not a declared coordinate"),
    ('integ(b, (x, y)) * (2, 3)', 'EquationSyntaxError: a parenthesised list (a, b) is not a quantity'),
    ('integ(b, ((x,),))', 'EquationSyntaxError: integ: a parenthesised list is not an argument of integ'),
    ('integ(b, (((x))), z)', 'OK integ(b, x, z)'),
]


@pytest.mark.parametrize("text, outcome", FORMS)
def test_tuple_forms_unchanged(box, text, outcome):
    try:
        got = "OK " + to_string(parse_expr(text, box))
    except Exception as e:  # noqa: BLE001 -- the outcome is compared as text
        got = f"{type(e).__name__}: {str(e).splitlines()[0][:150]}"
    assert got == outcome


# ---- a declared name equal to a wall keyword --------------------------------------------------

@pytest.fixture
def line():
    cs = CartesianCoordinates("z")
    zc = cs["z"]
    D = Domain(cs, [Chebyshev(zc, 16, (-1, 1), dealias=1)])
    return Field("u", D), zc


@pytest.mark.parametrize("text", ["u(z=left)", "interp(u, z, left)", "u(z=right)"])
@pytest.mark.parametrize("value", [0.3, "param"])
def test_declared_wall_keyword_is_refused_as_a_position(line, text, value):
    u, _ = line
    name = "right" if "right" in text else "left"
    val = Parameter(name, 0.3) if value == "param" else value
    with pytest.raises(EquationSyntaxError) as e:
        parse_expr(text, {"u": u, name: val})
    msg = str(e.value)
    assert f"'{name}' is a wall position and also a name of the namespace" in msg and "quotes" in msg, msg


def test_repeated_trace_keyword_is_refused(line):
    u, zc = line
    with pytest.raises(EquationSyntaxError, match="the coordinate 'z' is given twice"):
        parse_expr("u(z=0, z=1)", dict(u=u))
    # a trace of a trace along the same coordinate is the trace of a constant along z: kept
    assert parse_expr("u(z=0)(z=1)", dict(u=u)) == interp(u, zc, 0.0)


def test_wall_keyword_controls(line):
    """The wall stays the wall: u = z traced at z = -1 is -1 (closed form), quoted or not; the
    declared name stays usable outside a trace position."""
    u, zc = line
    ev = ReferenceEvaluator(u.domain)
    data = np.broadcast_to(ev.grid(zc), ev.shape_of(u)).copy()
    for text, ns in (("u(z=left)", {}), ("u(z='left')", {"left": 0.3}), ("interp(u, z, 'left')", {"left": 0.3})):
        e = parse_expr(text, dict(u=u, **ns))
        assert e == interp(u, zc, "left")
        assert float(np.ravel(ev.evaluate(e, {u: data}, {}))[0]) == pytest.approx(-1, abs=1e-13)
    assert parse_expr("left*u", dict(u=u, left=0.3)) == 0.3 * u
    assert parse_expr("u(z=0.3)", dict(u=u, left=0.3)) == interp(u, zc, 0.3)


def test_native_model_refuses_wall_keywords_at_declaration():
    with pytest.raises(InputTypeError, match="reserved"):
        cn.Model(cn.Box(z=cn.walls(-1, 1)), left=0.3)


# ---- middle dot and minus sign ------------------------------------------------------------------

def test_middle_dot_and_minus_sign_read_as_ascii():
    cs = CartesianCoordinates("x", "z")
    x, z = cs.coords
    D = Domain(cs, [RealFourier(x, 8, (0, 2 * np.pi), dealias=1), Chebyshev(z, 8, (0, 1), dealias=1)])
    from conatus.expert import VectorField
    u, T = VectorField("u", D), Field("T", D)
    ns = dict(u=u, T=T)
    assert parse_expr("u\u00b7grad(T)", ns) == parse_expr("u@grad(T)", ns)
    assert parse_expr("\u2212T \u2212 2*T", ns) == parse_expr("-T - 2*T", ns)
    # one character for one: the caret of an error stays under the character written
    with pytest.raises(EquationSyntaxError) as e:
        parse_expr("u\u00b7grad(T) + ^", ns)
    assert "(column 13)" in str(e.value), str(e.value)
    # and the quoted line is what the user typed, not the rewritten copy
    assert "u\u00b7grad(T) + ^" in str(e.value) and "u@grad" not in str(e.value), str(e.value)


def test_sim_evaluate_middle_dot_bitwise():
    """Review c0: sim.evaluate refused u·grad(T), which m.equations accepts."""
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), Ra=2500, Pr=1)
    m.velocity("u"); m.pressure("p"); m.scalar("T")
    m.equations("dt(u) + grad(p) - Pr*lap(u) = Pr*Ra*T*ez - u\u00b7grad(u)", "div(u) = 0",
                "dt(T) - lap(T) = -u\u00b7grad(T)")
    m.at("bottom", u=0, T=0.5); m.at("top", u=0, T=-0.5)
    sim = m.simulate(N=(16, 16), scheme="RK443", dt=1e-3)
    sim.initial(T=lambda x, z: -z + 0.1 * np.cos(np.pi * x) * np.cos(np.pi * z))
    sim.run(steps=2)
    a, b = np.asarray(sim.evaluate("u@grad(T)")), np.asarray(sim.evaluate("u\u00b7grad(T)"))
    assert np.array_equal(a, b) and np.any(a != 0)


# ---- a coordinate named t ---------------------------------------------------------------------------

def test_coordinate_t_dt_refused_with_both_readings():
    m = cn.Model(cn.Box(t=cn.walls(0, 1)))
    m.scalar("u")
    with pytest.raises(EquationSyntaxError) as e:      # refused where the equation is declared
        m.equations("dt(dt(u)) = 1")
    msg = str(e.value)
    assert "'dt' is ambiguous: the time derivative, or the derivative along the coordinate 't'" in msg, msg
    assert "diff(u, t)" in msg and "rename the coordinate" in msg, msg


def test_coordinate_t_differentiable_with_diff():
    """u'' = 1 along a coordinate t, u(0) = u(1) = 0: u = (t^2 - t)/2 (closed form)."""
    m = cn.Model(cn.Box(t=cn.walls(0, 1)))
    m.scalar("u")
    m.equations("diff(diff(u, t), t) = 1")
    m.at("walls", u=0)
    s = m.solve(N=16)
    t = np.ravel(s.coordinate("t"))
    assert np.max(np.abs(np.ravel(s.grid("u")) - (t ** 2 - t) / 2)) < 1e-13


def test_coordinate_tt_is_differentiable():
    """Control: u'' = 1, u(0) = u(1) = 0 along a coordinate tt: u = (tt^2 - tt)/2."""
    m = cn.Model(cn.Box(tt=cn.walls(0, 1)))
    m.scalar("u")
    m.equations("dtt(dtt(u)) = 1")
    m.at("walls", u=0)
    s = m.solve(N=16)
    t = np.ravel(s.coordinate("tt"))
    assert np.max(np.abs(np.ravel(s.grid("u")) - (t ** 2 - t) / 2)) < 1e-13


def test_expert_coordinate_t_unchanged():
    """The expert layer keeps dt() as the time derivative and diff(u, t) along a coordinate t."""
    cs = CartesianCoordinates("t")
    tc = cs["t"]
    D = Domain(cs, [Chebyshev(tc, 8, (0, 1), dealias=1)])
    u = Field("u", D)
    from conatus.expert import diff, dt
    assert parse_expr("diff(u, t)", dict(u=u)) == diff(u, tc)
    assert parse_expr("dt(u)", dict(u=u)) == dt(u)
