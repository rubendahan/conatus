"""An integer parameter gives the result of the same number written as a float.

A Parameter keeps the value it was given; the evaluators and compilers did their arithmetic on it
as given, so a Python int became an int64 array on the explicit side of a Cartesian problem and a
NumPy integer stayed one everywhere: P**2 at P = 10**10 and P + Q at 5e18 wrapped around silently,
and u/P with an int P was refused by NumPy in a bare ValueError. Oracles: Python integer and
Fraction arithmetic for the coefficient, then closed forms: one explicit Euler step of
dt(u) = c u from u = 1 gives 1 + c dt, and c u = 1 gives 1 / c.
"""
from fractions import Fraction

import numpy as np
import pytest

from conatus.discretize import discretize
from conatus.discretize.param_keys import parameter_number
from conatus.errors import InputTypeError, OptionError
from conatus.ir import (IVP, LBVP, AnnulusBasis, CartesianCoordinates, Constant, DiskBasis, Domain,
                        Field, Parameter, PolarCoordinates, RealFourier, S2Coordinates, SphereBasis, dt)
from conatus.reference.evaluate import ReferenceEvaluator
from conatus.timestep import IVPSolver


def _box():
    cs = CartesianCoordinates("x")
    return Domain(cs, [RealFourier(cs["x"], 8, (0, 2 * np.pi), dealias=1.5)])


def _polar(basis):
    cs = PolarCoordinates("phi", "r")
    return Domain(cs, [RealFourier(cs["phi"], 4, (0, 2 * np.pi), dealias=1.5), basis(cs["r"])])


def _sphere():
    cs = S2Coordinates("phi", "theta")
    return Domain(cs, [RealFourier(cs["phi"], 8, (0, 2 * np.pi), dealias=1.5),
                       SphereBasis(cs["theta"], 4, 1.0, dealias=1.5)])


DOMAINS = {"box": _box, "disk": lambda: _polar(lambda r: DiskBasis(r, 8, 1.0, dealias=1.5)),
           "annulus": lambda: _polar(lambda r: AnnulusBasis(r, 8, (1.0, 2.0), dealias=1.5)),
           "sphere": _sphere}
# coefficient of u as an expression, and the same in Python integer / Fraction arithmetic
FORMS = {"(P+Q)u": (lambda P, Q: P + Q, lambda p, q: p + q),
         "P**2 u": (lambda P, Q: P ** 2, lambda p, q: p * p),
         "u/P": (lambda P, Q: P ** -1, lambda p, q: 1 / Fraction(p)),
         "P Q u": (lambda P, Q: P * Q, lambda p, q: p * q)}
I64 = np.int64
VALUES = {"int 5e18": (5 * 10 ** 18, 5 * 10 ** 18), "int 1e10": (10 ** 10, 10 ** 10),
          "int 1e20": (10 ** 20, 10 ** 20), "Fraction": (Fraction(1, 3), Fraction(2, 3)),
          "int64 5e18": (I64(5 * 10 ** 18), I64(5 * 10 ** 18)), "int64 1e10": (I64(10 ** 10), I64(10 ** 10)),
          "uint8": (np.uint8(200), np.uint8(100)), "negative": (-10 ** 10, -3 * 10 ** 9),
          "float": (1e10, 1e10), "small int": (7, 3)}


def _exact(v):
    return Fraction(v) if isinstance(v, (float, Fraction)) else Fraction(int(v))


def _case(form, vals, how):
    f, exact = FORMS[form]
    p, q = VALUES[vals]
    c = Fraction(exact(_exact(p), _exact(q)))
    named = how == "declared"
    P, Q = (Parameter("P", p), Parameter("Q", q)) if named else (Parameter("P"), Parameter("Q"))
    coef = f(P, Q)
    used = {x.name for x in coef.free_parameters()}
    params = None if named else {k: v for k, v in {"P": p, "Q": q}.items() if k in used}
    scale = 1.0 / float(abs(c))
    return coef, params, scale, float(c * Fraction(scale))


@pytest.mark.parametrize("how", ["declared", "params"])
@pytest.mark.parametrize("vals", VALUES)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("dom", DOMAINS)
def test_explicit_side(dom, form, vals, how):
    coef, params, scale, c = _case(form, vals, how)
    u = Field("u", DOMAINS[dom]())
    pb = IVP([u])
    pb.add_equation((dt(u), Constant(scale) * coef * u))
    s = IVPSolver(discretize(pb, params=params), "RK111", 0.1)
    s.set_state({u: lambda *g: 1 + 0 * sum(g)})
    s.run(1)
    assert np.max(np.abs(np.asarray(s.grid("u")) - (1 + 0.1 * c))) < 1e-13


@pytest.mark.parametrize("how", ["declared", "params"])
@pytest.mark.parametrize("vals", VALUES)
@pytest.mark.parametrize("form", ["P**2 u", "u/P", "P Q u"])
@pytest.mark.parametrize("dom", DOMAINS)
def test_implicit_side(dom, form, vals, how):
    coef, params, scale, c = _case(form, vals, how)
    D = DOMAINS[dom]()
    u, g = Field("u", D), Field("g", D)
    pb = LBVP([u])
    pb.add_equation((Constant(scale) * coef * u, g))
    sol = discretize(pb, params=params).solve({g: lambda *a: 1 + 0 * sum(a)})
    assert np.max(np.abs(np.asarray(sol.grid("u")) - 1 / c)) < 1e-12


@pytest.mark.parametrize("vals", VALUES)
def test_reference_evaluator_sums(vals):
    """The sum of two parameters, alone and next to a field (the finding: 1.8 relative)."""
    p, q = VALUES[vals]
    D = _box()
    b, P, Q = Field("b", D), Parameter("P"), Parameter("Q")
    total = float(_exact(p) + _exact(q))
    ev, par = ReferenceEvaluator(D), {"P": p, "Q": q}
    one = np.ones(ev.shape_of(b))
    for e, ref in ((b + P + Q, 1 + total), ((P + Q) * b, total), ((P + Q) ** 2 * b, total ** 2)):
        assert np.allclose(np.asarray(ev.evaluate(e, {b: one}, par)), ref, rtol=1e-15, atol=0)


@pytest.mark.parametrize("dtype, top", [(np.int64, 5 * 10 ** 18), (np.uint8, 200), (np.int32, 2 * 10 ** 9)])
def test_reference_evaluator_integer_data(dtype, top):
    """Sums and products of integer data, against Python integers."""
    D = _box()
    b = Field("b", D)
    ev = ReferenceEvaluator(D)
    data = np.full(ev.shape_of(b), top, dtype=dtype)
    for e, ref in ((b + b, 2 * top), (b * b, top * top), (b ** 3, top ** 3), (-b, -top)):
        assert np.allclose(np.asarray(ev.evaluate(e, {b: data}, {})), float(ref), rtol=1e-15, atol=0), e


def test_boolean_data_adds():
    """True + True is 2 (NumPy booleans add as a logical or)."""
    D = _box()
    b = Field("b", D)
    ev = ReferenceEvaluator(D)
    assert np.all(np.asarray(ev.evaluate(b + b, {b: np.ones(ev.shape_of(b), bool)}, {})) == 2.0)


# ---- the rule itself -----------------------------------------------------------------------------
def test_floats_and_complex_are_the_same_object():
    for v in (0.1, -0.0, 1e300, 2 + 1j, np.float64(0.1), np.float32(0.1), np.complex128(1j),
              np.array(0.3), np.arange(3.0)):
        assert parameter_number(v) is v


def test_integers_round_once_to_the_nearest_float():
    for v in (2 ** 53 + 1, 3 ** 40, -(2 ** 63), 10 ** 300, Fraction(1, 3)):
        assert parameter_number(v) == float(v) and type(parameter_number(v)) is float
    got = parameter_number(np.arange(3))
    assert got.dtype == float and got.tolist() == [0.0, 1.0, 2.0]
    assert parameter_number(np.uint8(200)) + parameter_number(np.uint8(100)) == 300.0


@pytest.mark.parametrize("big", [10 ** 400, -(10 ** 400), Fraction(10 ** 400, 3)], ids=["int", "neg", "frac"])
def test_beyond_the_float_range_is_a_typed_refusal(big):
    with pytest.raises(OptionError, match="beyond the float range"):
        parameter_number(big, "P")
    u = Field("u", _box())
    pb = IVP([u])
    pb.add_equation((dt(u), Parameter("P") * u))
    with pytest.raises(InputTypeError, match="beyond the float range"):
        discretize(pb, params={"P": big})


@pytest.mark.parametrize("n", [2, 3, -2, 0.5])
def test_literal_exponents_of_a_negative_parameter(n):
    """(-7)**n: integer powers stay real, a fractional one is refused or complex as for -7.0."""
    P = Parameter("P")
    ev = ReferenceEvaluator(_box())
    if n == 0.5:
        for v in (-7, -7.0):
            with pytest.raises(OptionError, match="non-finite"):
                ev.evaluate(P ** n, {}, {"P": v})
        return
    got = np.asarray(ev.evaluate(P ** n, {}, {"P": -7}))
    assert got.dtype == float and float(got) == pytest.approx(float(Fraction(-7) ** n), rel=1e-16)


def test_the_stored_value_is_the_one_given():
    """plan.params, which explain(), hashes and files read, keeps the user's number."""
    u = Field("u", _box())
    pb = IVP([u])
    pb.add_equation((dt(u), Parameter("P") ** 2 * u))
    plan = discretize(pb, params={"P": 3})
    assert type(plan.params["P"]) is int and plan.params["P"] == 3


@pytest.mark.parametrize("v", [10 ** 10, I64(10 ** 10), -3])
def test_time_coefficients_of_the_adjoint(v):
    from conatus.adjoint.rhs_transpose import eval_scalar
    P = Parameter("P")
    exact = Fraction(int(v))
    assert eval_scalar(P ** 2, {"P": v}) == pytest.approx(float(exact ** 2), rel=1e-15)
    assert eval_scalar(P ** -1, {"P": v}) == pytest.approx(float(1 / exact), rel=1e-15)
