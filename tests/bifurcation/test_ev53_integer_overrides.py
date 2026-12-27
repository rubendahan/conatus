"""Integer parameters of a DynamicalSystem: the values of the same floats, and the mapping untouched.

G(x; p) = c p^2 x + x^2 with c = 1e-20, p = 10**10, so that G(1) = 2, dG/dp = 2 c p x and
d2G/dp2 = 2 c x. A NumPy int64 squared 10**10 with a silent wrap-around, in G and in p**2 of the
second derivative. The oracle is the closed form."""
import numpy as np
import pytest

from conatus.bifurcation import continue_equilibria, ir_system, ode_problem
from conatus.continuation import ContinuationSettings
from conatus.ir import Constant

BIG = 10 ** 10
SETTINGS = ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.3, adapt=1.3, fast_iterations=3,
                                tolerance=1e-11, max_newton=12, max_points=15, dp_fd=None)
KINDS = pytest.mark.parametrize("p", [float(BIG), BIG, np.int64(BIG)], ids=["float", "int", "int64"])


def _system(pointwise, values=None):
    def rhs(X, Q):
        return [Constant(1e-20) * Q["p"] ** 2 * X["x"] + X["x"] ** 2]
    return ir_system(ode_problem(["x"], {"p": 1.0}, rhs), ["p"], pointwise=pointwise, values=values)


@KINDS
@pytest.mark.parametrize("how", ["override", "values"])
@pytest.mark.parametrize("pointwise", [True, False])
def test_right_hand_side_and_derivatives(pointwise, how, p):
    par = {"p": p}
    s = _system(pointwise, values=par if how == "values" else None)
    q = par if how == "override" else None
    x = np.array([1.0])
    assert s.G(x, q) == pytest.approx([2.0], rel=1e-14)
    assert s.J(x, q) == pytest.approx(np.array([[3.0]]), rel=1e-14)
    assert s.Gp(x, "p", q) == pytest.approx([2e-10], rel=1e-12)
    assert s.Gp(x, "p", q, order=2) == pytest.approx([2e-20], rel=1e-12)
    assert type(par["p"]) is type(p) and par["p"] == p            # the caller's mapping
    if how == "values":
        assert type(s.params["p"]) is type(p)                     # printed as given


@KINDS
def test_linear_operator_in_the_parameter(p):
    """The parameter on the left-hand side: L(p) and its derivatives by reconstruction."""
    from conatus.ir import (IVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, dt)
    cs = CartesianCoordinates("y")
    u = Field("u", Domain(cs, [RealFourier(cs["y"], 2, (0.0, 1.0), dealias=1)]))
    pb = IVP([u])
    pb.add_equation((dt(u) - Constant(1e-20) * Parameter("p") ** 2 * u, u ** 2))
    s = ir_system(pb, ["p"], values={"p": p}, pointwise=True)
    x = np.array([1.0])
    for q in (None, {"p": p}):
        assert s.G(x, q) == pytest.approx([2.0], rel=1e-12)
        assert s.Gp(x, "p", q) == pytest.approx([2e-10], rel=1e-10)
        assert s.Gp(x, "p", q, order=2) == pytest.approx([2e-20], rel=1e-10)


def test_continuation_from_an_integer_steps_as_a_float():
    """dx/dt = r - x**2 from r = 4, x = 2: the same curve for 4, 4.0 and np.int64(4)."""
    curves = []
    for r in (4.0, 4, np.int64(4)):
        s = ir_system(ode_problem(["x"], {"r": 1.0}, lambda X, Q: [Q["r"] - X["x"] ** 2]), ["r"],
                      values={"r": r})
        cv = continue_equilibria(s, np.array([2.0]), "r", SETTINGS, marginal_tol=1e-9, bounds=(0.5, 6))
        curves.append(np.array([p.z for p in cv.points]))
    a, b, c = curves
    assert np.array_equal(a, b) and np.array_equal(a, c)
    assert np.any(np.abs(a[:, 1] - np.round(a[:, 1])) > 1e-3)     # not integer steps
    assert np.max(np.abs(a[:, 1] - a[:, 0] ** 2)) < 1e-9
