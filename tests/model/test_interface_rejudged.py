"""Compound interval: the interface conditions are judged again whenever the values change.

A compiled problem serves other parameters, other data and derived problems (Newton, continuation,
a parametric pencil, a linearization): the conditions chosen at compilation must hold for each, or
be refused there with the value that changed. Oracles: closed forms and piecewise eigenvalues."""
from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest
from scipy.optimize import brentq

import conatus as cn
from conatus.errors import BoundaryConditionError


def step(a, b, at=0.0):
    return lambda x: np.where(x < at, a, b)


def model(eq, functions, params=None, right=1, **given):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="layers", **(params or {}))
    m.scalar("u")
    if "s" in eq.replace("sigma", ""):
        given["s"] = lambda x: x
    m.given(**given)
    for name, fn in functions.items():
        m.function(name, fn)
    if "sigma*" in eq:
        m.eigenvalue("sigma", growth="real")
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=right)
    return m


def two_layers(x, k1, k2):
    u0 = k2 / (k1 + k2)
    return np.where(x < 0, u0 * (x + 1), 1 + (u0 - 1) * (1 - x))


def error(sol, k1, k2):
    return np.max(np.abs(sol.grid("u") - two_layers(sol.coordinate("x"), k1, k2)))


def leading(k1, k2):
    """Largest eigenvalue of (k u')' = sigma u, u(-1) = u(1) = 0, u and k u' continuous at 0."""
    def f(w):
        a, b = w / np.sqrt(k1), w / np.sqrt(k2)
        return np.sqrt(k1) * np.cos(a) * np.sin(b) + np.sqrt(k2) * np.sin(a) * np.cos(b)
    w = np.linspace(1e-3, 20, 4001)
    i = np.flatnonzero(np.sign(f(w[1:])) != np.sign(f(w[:-1])))[0]
    return -brentq(f, w[i], w[i + 1], xtol=1e-14) ** 2


STEP = {"H": step(0.0, 1.0)}
THRESHOLD = {"H": step(0.0, 1.0), "S": lambda v: 9.0 * (v > 2)}


# ---- discretize(params=...) ------------------------------------------------------------------------

def test_discretize_refuses_the_value_that_brings_a_jump():
    c = model("(1 + a*H(s))*dx(dx(u)) = 0", STEP, {"a": 0.0}).compile((16, 16))
    sol = c.discretize().solve()
    assert np.max(np.abs(sol.grid("u") - (sol.coordinate("x") + 1) / 2)) < 1e-12
    with pytest.raises(BoundaryConditionError, match=r"a = 9 .*compiled for a = 0.*highest derivative"):
        c.discretize(params={"a": 9.0})


def test_flux_form_holds_for_every_value():
    c = model("dx((1 + a*H(s))*dx(u)) = 0", STEP, {"a": 0.0}).compile((16, 16))
    for a in (0.0, 0.5, 9.0):
        assert error(c.discretize(params={"a": a}).solve(), 1.0, 1 + a) < 1e-12


@pytest.mark.parametrize("eq, functions, at, to, k", [
    ("dx(K(s - p)*dx(u)) = 0", {"K": step(0.1, 1.0)}, 0.1, 0.0, (0.1, 1.0)),
    ("dx((1 + S(p)*H(s))*dx(u)) = 0", THRESHOLD, 0.0, 3.0, (1.0, 10.0)),
])
def test_threshold_in_a_parameter(eq, functions, at, to, k):
    m = model(eq, functions, {"p": at})
    c = m.compile((16, 16))
    with pytest.raises(BoundaryConditionError, match=f"do not hold for p = {to:g}"):
        c.discretize(params={"p": to})
    # the native call compiles for the value
    assert error(m.solve((16, 16), p=to), *k) < 1e-12
    m.params["p"] = to
    assert error(m.solve((16, 16)), *k) < 1e-12


def test_closure_that_changes_before_discretization():
    b = [1.0]
    c = model("dx(K(s)*dx(u)) = 0", {"K": lambda x: np.where(x < 0, 1.0, b[0])}).compile((16, 16))
    b[0] = 10.0
    with pytest.raises(BoundaryConditionError, match="functions and data given now"):
        c.discretize()


def test_new_data_of_a_solve():
    c = model("dx(k*dx(u)) = 0", {}, k=lambda x: 1 + 0 * x).compile((16, 16))
    plan = c.discretize()
    plan.solve()
    with pytest.raises(BoundaryConditionError, match="functions and data given now"):
        plan.solve({c.fields["k"]: lambda x: np.where(x < 0, 0.1, 1.0)})


# ---- Newton and continuation -------------------------------------------------------------------------

def nonlinear(eq, functions, p, **kw):
    from conatus.expert import NewtonSolver
    c = model(eq, functions, {"p": p}, right=0).compile((16, 16))
    return c, NewtonSolver(c.problem, tol=1e-10, max_iterations=30, ncc=c.ncc or None, **kw)


def test_newton_parameters():
    eq = "dx((1 + S(p)*H(s))*dx(u)) - u*u = -1"
    c, newton = nonlinear(eq, THRESHOLD, 0.0, params={"p": 3.0})
    with pytest.raises(BoundaryConditionError, match="p = 3"):
        newton.solve({c.fields["u"]: lambda x: 1 - x**2})
    c, newton = nonlinear(eq, THRESHOLD, 0.0, params={"p": 1.0})
    newton.solve({c.fields["u"]: lambda x: 1 - x**2})


def test_continuation_stops_at_the_value_where_a_jump_appears():
    from conatus.continuation import ContinuationSettings, NLBVPContinuation
    c, newton = nonlinear("dx((1 + S(p)*H(s))*dx(u)) - u*u = -p", THRESHOLD, 0.5)
    start = newton.solve({c.fields["u"]: lambda x: 1 - x**2})
    cont = NLBVPContinuation(newton, "p", ContinuationSettings(
        ds=0.2, ds_min=1e-3, ds_max=2.0, tolerance=1e-8, max_points=60))
    with pytest.raises(BoundaryConditionError, match=r"do not hold for p = 2\.\d"):
        cont.run(start.coeffs, 0.5, p_bounds=(0.4, 4.0))


# ---- pencils -----------------------------------------------------------------------------------------

def test_parametric_pencil_from_a_continuous_nominal_value():
    m = model("sigma*u - dx((r + (1 - r)*H(s))*dx(u)) = 0", STEP, {"r": 1.0}, right=0)
    P = m.parametric((24, 24), over="r")
    for r in (1.0, 0.1, 5.0):
        value = P.least_stable(r=r)
        assert abs(getattr(value, "value", getattr(value, "sigma", None)) - leading(r, 1.0)) < 1e-8


def test_parametric_pencil_refuses_a_verdict_that_changes():
    m = model("sigma*u - (r + (1 - r)*H(s))*dx(dx(u)) = 0", STEP, {"r": 1.0}, right=0)
    with pytest.raises(BoundaryConditionError, match="r = "):
        m.parametric((16, 16), over="r").least_stable(r=5.0)


def test_linearized_pencil():
    m = model("dt(u) - dx((r + (1 - r)*H(s))*dx(u)) = -u*u", STEP, {"r": 1.0}, right=0)
    P = m.linearize({"u": 0}).parametric((24, 24), over="r")
    value = P.least_stable(r=5.0)
    assert abs(getattr(value, "value", getattr(value, "sigma", None)) - leading(5.0, 1.0)) < 1e-8
    m = model("dt(u) - (r + (1 - r)*H(s))*dx(dx(u)) = -u*u", STEP, {"r": 1.0}, right=0)
    with pytest.raises(BoundaryConditionError, match="r = "):
        m.linearize({"u": 0}).parametric((16, 16), over="r").least_stable(r=5.0)


# ---- live parameters and reuse -------------------------------------------------------------------------

def test_write_on_a_live_plan():
    plan = model("(1 + a*H(s))*dx(dx(u)) = 0", STEP, {"a": 0.0}).compile((16, 16)).discretize()
    for write in (lambda: plan.params.update(a=9.0), lambda: plan.params.__setitem__("a", 9.0)):
        with pytest.raises(BoundaryConditionError, match="a = 9"):
            write()
        assert plan.params.get("a", 0.0) == 0.0


def test_bifurcation_system_names_the_value():
    from conatus.bifurcation.system import ir_system
    c = model("dt(u) - dx(dx(u)) = explicit(dx(a*H(s)*u*u))", STEP, {"a": 0.0}, right=0
              ).compile((16, 16))
    ds = ir_system(c.problem, ["a"], values={"a": 0.0}, ncc=c.ncc)
    x = np.zeros(ds.n)
    ds.G(x, {"a": 0.0})
    with pytest.raises(BoundaryConditionError, match="a = 0.5"):
        ds.G(x, {"a": 0.5})


def test_second_simulation_of_one_model():
    """Same model, new parameter value: the kept operators must not serve the new conditions."""
    m = model("dt(u) - dx((1 + S(p)*H(s))*dx(u)) = 0", THRESHOLD, {"p": 0.0}, right=0)
    rates = []
    for p in (0.0, 3.0):
        m.params["p"] = p
        sim = m.simulate(N=(20, 20), scheme="SBDF2", dt=1e-3)
        sim.initial(u=lambda x: np.cos(np.pi * x / 2))
        sim.run(until=1.0)
        a = np.max(np.abs(sim.grid("u")))
        sim.run(until=1.5)
        rates.append(np.log(np.max(np.abs(sim.grid("u"))) / a) / 0.5)
    np.testing.assert_allclose(rates, [leading(1.0, 1.0), leading(1.0, 10.0)], rtol=1e-3)


# ---- several compiled problems, copies -------------------------------------------------------------------

def test_two_compiled_problems_keep_their_own_rule():
    m = model("(1 + a*H(s))*dx(dx(u)) = 0", STEP, {"a": 0.0})
    first = m.compile((16, 16))
    other = model("dx((1 + a*H(s))*dx(u)) = 0", STEP, {"a": 9.0}).compile((16, 16))
    assert error(other.discretize(params={"a": 4.0}).solve(), 1.0, 5.0) < 1e-12
    first.discretize().solve()
    with pytest.raises(BoundaryConditionError, match="a = 9"):
        first.discretize(params={"a": 9.0})
    assert error(other.discretize().solve(), 1.0, 10.0) < 1e-12


def test_linearization_leaves_the_rule_of_its_model():
    m = model("dt(u) - dx((1 + S(p)*H(s))*dx(u)) = -u*u", THRESHOLD, {"p": 0.0}, right=0)
    c = m.compile((16, 16))
    m.linearize({"u": 0}).eigenvalues((16, 16))
    c.discretize()
    with pytest.raises(BoundaryConditionError, match="p = 3"):
        c.discretize(params={"p": 3.0})


def test_copies_of_a_problem():
    from conatus.discretize import discretize
    c = model("(1 + a*z)*dx(dx(u)) = 0", {}, {"a": 0.5}, z=lambda x: 0 * x).compile((16, 16))
    copied = copy.deepcopy(c.problem)
    discretize(copied, ncc=c.ncc, params={"a": 0.7})
    read = pickle.loads(pickle.dumps(c.problem))
    discretize(read, ncc=c.ncc)
    discretize(read, ncc=c.ncc, params={"a": 0.5})
    with pytest.raises(BoundaryConditionError, match="pickle"):
        discretize(read, ncc=c.ncc, params={"a": 0.7})


def test_closure_that_changes_between_two_solves_of_one_plan():
    b = [1.0]
    c = model("dx(k*dx(u)) = 0", {}, k=lambda x: np.where(x < 0, 1.0, b[0])).compile((16, 16))
    plan, k = c.discretize(), c.fields["k"]
    plan.solve({k: c.ncc[k]})
    b[0] = 10.0
    with pytest.raises(BoundaryConditionError, match="functions and data given now"):
        plan.solve({k: c.ncc[k]})


def test_without_interfaces_nothing_is_carried():
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="one", a=1.0)
    m.scalar("u")
    m.equations("dx(dx(u)) - a*u = 0")
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    assert not any(hasattr(v, "_interface_check") for v in m.compile(16).problem.variables)
