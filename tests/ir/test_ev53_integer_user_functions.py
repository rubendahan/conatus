"""A user function that returns integers or booleans gives the result of the same function in floats.

The values of a user function (pointwise(), m.function) enter the arithmetic of an expression as a
parameter does. Kept as int64, K(s)**-1 is a bare ValueError in NumPy, K(s)**2 and K(s)*K(s) wrap
around at 10**10, and booleans add as a logical or. Oracle: the coefficient in Python integer
arithmetic, then closed forms (one explicit Euler step of dt(u) = c u; c u = g). Each integer
function runs next to the same one in floats.
"""
from fractions import Fraction

import numpy as np
import pytest

import conatus as cn
from conatus.adjoint.rhs_transpose import eval_scalar
from conatus.bifurcation import ir_system, ode_problem
from conatus.discretize import discretize
from conatus.discretize.param_keys import parameter_number
from conatus.errors import OptionError
from conatus.ir import (IVP, LBVP, AnnulusBasis, CartesianCoordinates, Chebyshev, Constant, DiskBasis,
                        Domain, Field, Parameter, PolarCoordinates, RealFourier, S2Coordinates,
                        SphereBasis, dt, interp, lap, lift, pointwise)
from conatus.reference.evaluate import ReferenceEvaluator
from conatus.timestep import IVPSolver

BIG = 10 ** 10
HUGE = np.array(10 ** 20, dtype=object)      # NumPy refuses the bare integer in np.where
# name: (function of the grid values, its value at 1 as a Python integer)
FUNCTIONS = {
    "float": (lambda a: np.where(a > 0, float(BIG), 3.0), BIG),
    "int64": (lambda a: np.where(a > 0, BIG, 3), BIG),
    "object": (lambda a: np.where(a > 0, HUGE, 3), 10 ** 20),      # Python integers above int64
    "bool": (lambda a: a > 0, 1),
    "bool as float": (lambda a: np.where(a > 0, 1.0, 0.0), 1),
}
FORMS = {
    "power": (lambda k: k ** 2, lambda n: Fraction(n) ** 2),
    "quotient": (lambda k: k ** -1, lambda n: 1 / Fraction(n)),
    "product": (lambda k: k * (k + k), lambda n: Fraction(n) * (2 * n)),
}
CASES = pytest.mark.parametrize("name", FUNCTIONS)
SHAPES = pytest.mark.parametrize("form", FORMS)


def _case(name, form):
    """(expression of the function node, scale that makes the coefficient 1, exact product of both)."""
    f, n = FUNCTIONS[name]
    build, exact = FORMS[form]
    c = exact(n)
    scale = 1.0 / float(c)
    return pointwise("K", f), build, scale, float(c * Fraction(scale))


def _box():
    cs = CartesianCoordinates("x")
    return Domain(cs, [RealFourier(cs["x"], 8, (0, 2 * np.pi), dealias=1.5)])


def _polar(radial):
    cs = PolarCoordinates("phi", "r")
    return Domain(cs, [RealFourier(cs["phi"], 4, (0, 2 * np.pi), dealias=1.5), radial(cs["r"])])


def _sphere():
    cs = S2Coordinates("phi", "theta")
    return Domain(cs, [RealFourier(cs["phi"], 8, (0, 2 * np.pi), dealias=1.5),
                       SphereBasis(cs["theta"], 4, 1.0, dealias=1.5)])


DOMAINS = {"box": _box, "disk": lambda: _polar(lambda r: DiskBasis(r, 8, 1.0, dealias=1.5)),
           "annulus": lambda: _polar(lambda r: AnnulusBasis(r, 8, (1.0, 2.0), dealias=1.5)),
           "sphere": _sphere}


def one(*grids):
    return 1 + 0 * sum(grids)


@CASES
@SHAPES
def test_reference_evaluator(name, form):
    K, build, scale, c = _case(name, form)
    D = _box()
    b = Field("b", D)
    ev = ReferenceEvaluator(D)
    out = np.asarray(ev.evaluate(Constant(scale) * build(K(b)), {b: np.ones(ev.shape_of(b))}, {}))
    assert out.dtype == float and np.max(np.abs(out - c)) < 1e-14


@CASES
@SHAPES
@pytest.mark.parametrize("dom", DOMAINS)
def test_explicit_side(dom, name, form):
    K, build, scale, c = _case(name, form)
    u = Field("u", DOMAINS[dom]())
    pb = IVP([u])
    pb.add_equation((dt(u), Constant(scale) * build(K(u))))
    s = IVPSolver(discretize(pb), "RK111", 0.1)
    s.set_state({u: one})
    s.run(1)
    assert np.max(np.abs(np.asarray(s.grid("u")) - (1 + 0.1 * c))) < 1e-12


@CASES
@SHAPES
@pytest.mark.parametrize("side", ["data", "coefficient"])
def test_lbvp(side, name, form):
    """K of given data on the right side, and in a non-constant coefficient."""
    K, build, scale, c = _case(name, form)
    if side == "data":
        D = _box()
        u, g, s = Field("u", D), Field("g", D), Field("s", D)
        pb = LBVP([u])
        pb.add_equation((u, Constant(scale) * build(K(s)) * g))
        sol = discretize(pb).solve({g: one, s: one})
        assert np.max(np.abs(np.asarray(sol.grid("u")) - c)) < 1e-12
        return
    # c u'' = 1 on (0, 1), u = 0 at both walls: u = z (z - 1) / (2 c)
    cs = CartesianCoordinates("z")
    z = cs["z"]
    bz = Chebyshev(z, 8, (0, 1), dealias=1.5)
    D = Domain(cs, [bz])
    u, g, s = Field("u", D), Field("g", D), Field("s", D)
    t1, t2 = Field("t1", D.without(z)), Field("t2", D.without(z))
    pb = LBVP([u, t1, t2])
    pb.add_equation((Constant(scale) * build(K(s)) * lap(u) + lift(t1, bz, -1) + lift(t2, bz, -2), g))
    pb.add_equation((interp(u, z, "left"), 0))
    pb.add_equation((interp(u, z, "right"), 0))
    sol = discretize(pb, ncc={s: lambda z: 1 + 0 * z}).solve({g: lambda z: 1 + 0 * z})
    zz = sol.coordinate("z")
    assert np.max(np.abs(np.asarray(sol.grid("u")) - zz * (zz - 1) / (2 * c))) < 1e-12


@pytest.mark.parametrize("two", [2.0, 2], ids=["float", "int"])
@pytest.mark.parametrize("equation", ["lap(u) = 1/K(s)", "lap(u)/K(s) = 1/4"])
def test_native_lbvp(equation, two):
    """u'' = 1/2 on (-1, 1), u(-1) = 0, u(1) = 1, K = 2: on the right side and as a coefficient."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)))
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", lambda a: np.where(a < 9, two, two + 1))
    m.equations(equation)
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    sol = m.solve(24)
    x, u = sol.coordinate("x"), np.asarray(sol.grid("u"))
    assert np.max(np.abs(u - ((x + 1) / 2 + (x ** 2 - 1) / 4))) < 1e-13


@CASES
@SHAPES
def test_time_coefficient_of_the_adjoint(name, form):
    K, build, scale, c = _case(name, form)
    assert eval_scalar(Constant(scale) * build(K(Parameter("t"))), {"t": 1.0}) == pytest.approx(c, rel=1e-14)


@CASES
@SHAPES
def test_pointwise_dynamical_system(name, form):
    """G(x) = c K-form(q) x + mu x**2 at x = 1, q = mu = 1 (a function of the state itself is refused:
    the system needs its first three derivatives)."""
    K, build, scale, c = _case(name, form)
    s = ir_system(ode_problem(["x"], {"mu": 1.0, "q": 1.0}, lambda X, Q: [
        Constant(scale) * build(K(Q["q"])) * X["x"] + Q["mu"] * X["x"] ** 2]), ["mu"], pointwise=True)
    assert s.G(np.array([1.0])) == pytest.approx([1 + c], rel=1e-14)


# ---- the rule itself -----------------------------------------------------------------------------
def test_values_become_float_once_and_complex_stays_complex():
    got = parameter_number(np.array([True, False]))
    assert got.dtype == float and got.tolist() == [1.0, 0.0]
    got = parameter_number(np.array([10 ** 20, 3], dtype=object))
    assert got.dtype == float and got.tolist() == [1e20, 3.0]
    got = parameter_number(np.array([10 ** 20, 1j], dtype=object))
    assert got.dtype == complex and got.tolist() == [1e20, 1j]
    z = np.array([1j, 2.0])
    assert parameter_number(z) is z
    with pytest.raises(OptionError, match="beyond the float range"):
        parameter_number(np.array([10 ** 400, 1], dtype=object), "K(u)")


def test_complex_function_in_the_reference_evaluator():
    D = _box()
    b = Field("b", D)
    ev = ReferenceEvaluator(D)
    K = pointwise("K", lambda a: 1j * a)
    out = np.asarray(ev.evaluate(K(b) ** 2, {b: np.ones(ev.shape_of(b))}, {}))
    assert out.dtype == complex and np.max(np.abs(out + 1)) < 1e-15
