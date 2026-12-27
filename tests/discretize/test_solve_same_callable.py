"""``plan.solve({q: f})`` with the function given at discretization, after its result changed.

The matrix held the q of the discretization while the right-hand side took the new one: q u = q
gave u = 2 for q going from 2 to 4, with a residual at rounding. Oracle: u = 1 for every q, and the
closed form of a problem whose right-hand side alone changes.
"""
import numpy as np
import pytest

import conatus as cn
from conatus.discretize import discretize
from conatus.reference.evaluate import FieldData
from conatus.solvers import eigenvalues


def _plan(geometry, f, eq="q*u = q", N=(8, 8)):
    geo = {"flat": lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0.0, 1.0)),
           "mapped": lambda: cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=0.0, top=1.0)),
           "annulus": lambda: cn.Annulus(inner=1.0, outer=2.0),
           "shell": lambda: cn.Shell(1.0, 2.0)}[geometry]()
    m = cn.Model(geo)
    m.scalar("u")
    m.given("q", (lambda z: 2 + 0 * z) if geometry == "flat" else f)   # flat: q(z), separable
    m.equations(eq)
    c = m.compile(N if geometry != "shell" else (8, 4, 8))
    q = c.fields["q"]
    return discretize(c.problem, ncc={q: f}), q


@pytest.mark.parametrize("geometry", ["flat", "mapped", "annulus", "shell"])
def test_coefficient_whose_function_changed(geometry):
    p = [2.0]
    names = {"annulus": "phi, r", "shell": "phi, theta, r"}.get(geometry, "x, z")
    f = eval(f"lambda {names}: p[0] + 0 * ({names.replace(', ', ' + ')})", {"p": p})
    plan, q = _plan(geometry, f)
    assert np.abs(plan.solve({q: f}).grid("u") - 1).max() < 1e-10
    assert getattr(plan, "_rebound", None) is None, "nothing changed: no new plan"
    p[0] = 4.0
    r = plan.solve({q: f})
    assert np.abs(r.grid("u") - 1).max() < 1e-10
    rebuilt = plan._rebound
    plan.solve({q: f})
    assert plan._rebound is rebuilt, "the same new values reuse the rebuilt plan"
    p[0] = 5.0
    assert np.abs(plan.solve({q: f}).grid("u") - 1).max() < 1e-10


@pytest.mark.parametrize("geometry", ["flat", "mapped"])
def test_right_hand_side_whose_function_changed(geometry):
    p = [2.0]

    def f(x, z):
        return p[0] + 0 * (x + z)
    plan, q = _plan(geometry, f, "2*u = q")
    assert np.abs(plan.solve({q: f}).grid("u") - 1).max() < 1e-12
    p[0] = 4.0
    assert np.abs(plan.solve({q: f}).grid("u") - 2).max() < 1e-12


GEOMETRIES = ["flat", "mapped", "annulus", "shell"]


def _args(geometry):
    return {"annulus": "phi, r", "shell": "phi, theta, r"}.get(geometry, "x, z")


def _data(geometry, box):
    """Expert data returning box[0], whatever the coordinates."""
    a = _args(geometry)
    return eval(f"lambda {a}: box[0] + 0 * ({a.replace(', ', ' + ')})", {"box": box})


def _native(geometry, value=2.0):
    """A given field of the wall coordinate only (a coefficient cannot vary along a periodic one)."""
    r = _args(geometry).split(", ")[-1]
    return eval(f"lambda {r}: {value} + 0 * {r}")


def _model(geometry):
    geo = {"flat": lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0.0, 1.0)),
           "mapped": lambda: cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=0.0, top=1.0)),
           "annulus": lambda: cn.Annulus(inner=1.0, outer=2.0),
           "shell": lambda: cn.Shell(1.0, 2.0)}[geometry]()
    m = cn.Model(geo)
    m.scalar("u")
    return m, ((8, 4, 8) if geometry == "shell" else (8, 8))


def _off(sol, exact):
    return float(np.abs(np.asarray(sol.grid("u")) - exact).max()) / abs(exact)


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_new_coefficient_and_right_hand_side_that_change_again(geometry):
    """q u = f, plan built with (q1, f1), solved with (q2, f2): then the closure of f2 changes, then
    that of q2, then both go back. The mapped domain kept the first f2 of the rebuilt plan."""
    m, N = _model(geometry)
    m.given(q=_native(geometry), f=_native(geometry))
    m.equations("q*u = f")
    c = m.compile(N)
    q, f = c.fields["q"], c.fields["f"]
    plan = discretize(c.problem, ncc={q: _data(geometry, [2.0]), f: _data(geometry, [2.0])})
    a, b = [4.0], [3.0]
    data = {q: _data(geometry, a), f: _data(geometry, b)}
    for a[0], b[0] in ((4.0, 3.0), (4.0, 40.0), (4.0, 80.0), (2.0, 80.0), (4.0, 3.0)):
        assert _off(plan.solve(data), b[0] / a[0]) < 1e-10, (a, b)
    assert _off(plan.solve({q: data[q]}), 2.0 / 4.0) < 1e-10, "f not given: the one of the plan"
    assert _off(plan.solve(), 1.0) < 1e-10, "the plan itself is unchanged"


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("rhs", ["1", "K(s)", "f", "K(f)"])
def test_function_of_the_model_that_changes_between_two_solves(geometry, rhs):
    """K(s) u = rhs, one plan, K and f changing: one version of each in the matrix and in the
    right-hand side. The matrix kept K = 2 while the right-hand side called K = 4: u = 2 for 1."""
    p, h = [2.0], [3.0]
    m, N = _model(geometry)
    given = {"s": _native(geometry, 1.0)}
    if "f" in rhs:
        r = _args(geometry).split(", ")[-1]
        given["f"] = eval(f"lambda {r}: h[0] + 0 * {r}", {"h": h})
    m.given(**given)
    m.function("K", lambda x: p[0] * x)
    m.equations(f"K(s)*u = {rhs}")
    plan = m.discretize(N)
    for p[0], h[0] in ((2.0, 3.0), (4.0, 3.0), (4.0, 5.0), (2.0, 5.0)):
        exact = {"1": 1 / p[0], "K(s)": 1.0, "f": h[0] / p[0], "K(f)": h[0]}[rhs]
        for _ in range(2):
            assert _off(plan.solve(), exact) < 1e-10, (rhs, p, h)


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("where", ["given field", "function"])
def test_random_function_is_drawn_once_per_solve(geometry, where):
    """q u = q and K(s) u = K(s) with a random number: u = 1 only if the matrix and the right-hand
    side hold the same draw. One call per solve."""
    rng, calls = np.random.default_rng(0), []

    def draw(*x):
        calls.append(1)
        return 2 + rng.random() + 0 * x[-1]
    m, N = _model(geometry)
    if where == "function":
        m.given(s=_native(geometry, 1.0))
        m.function("K", lambda x: draw(x))
        m.equations("K(s)*u = K(s)")
        plan, data = m.discretize(N), None
    else:
        m.given(q=_native(geometry))
        m.equations("q*u = q")
        c = m.compile(N)
        q = c.fields["q"]
        data = {q: draw}
        plan = discretize(c.problem, ncc=data)
    plan.solve(data)
    for _ in range(3):
        before = len(calls)
        assert _off(plan.solve(data), 1.0) < 1e-10
        assert len(calls) == before + 1


def test_list_of_grid_values_edited_in_place():
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)))
    m.scalar("u")
    m.given(q=lambda x: 2 + 0 * x)
    m.equations("q*u = q")
    c = m.compile(8)
    q, v = c.fields["q"], [2.0] * 8
    d = FieldData(q, v, "grid")
    plan = discretize(c.problem, ncc={q: d})
    plan.solve({q: d})
    v[:] = [4.0] * 8
    assert _off(plan.solve({q: d}), 1.0) < 1e-12


def test_parameter_changed_before_the_rebuilt_plan_is_used_again():
    """q a u = 1 with the same new q: the plan kept for it must not answer for the former a."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), a=1.0)
    m.scalar("u")
    m.given(q=lambda x: 2 + 0 * x)
    m.equations("a*q*u = 1")
    c = m.compile(8)
    q = c.fields["q"]
    plan = c.discretize()
    new = {q: lambda x: 4 + 0 * x}
    assert _off(plan.solve(new), 1 / 4) < 1e-12
    plan.params["a"] = 5.0
    assert _off(plan.solve(new), 1 / 20) < 1e-12


def test_expert_eigenvalues_follow_the_function():
    """(K u')' = s u on (-1, 1): s = -K pi^2 / 4, on one plan."""
    p = [1.0]
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)))
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", lambda x: p[0] * (1 + 0 * x))
    m.eigenvalue("sigma", growth="real")
    m.equations("sigma*u - dx(K(s)*dx(u)) = 0")
    m.at("walls", u=0)
    plan = m.discretize(24)
    for p[0] in (1.0, 4.0, 1.0):
        assert abs(eigenvalues(plan).values.real.max() + p[0] * np.pi ** 2 / 4) < 1e-9


class _Container:
    """An array of another library: dtype, copy() without ``order``, get(key), __array__."""

    def __init__(self, a):
        self.a = np.asarray(a)

    dtype, shape, ndim = (property(lambda s, n=n: getattr(s.a, n)) for n in ("dtype", "shape", "ndim"))

    def copy(self, deep=True):
        return _Container(self.a.copy())

    def get(self, key):
        raise KeyError(key)

    def __array__(self, dtype=None, copy=None):
        return np.array(self.a, dtype=dtype)


class _NoCopy(_Container):
    """The same without a copy method: converted to an array."""

    copy = None


def _container(kind):
    if kind == "pandas":
        pd = pytest.importorskip("pandas")
        return lambda a: pd.Series(np.ravel(a))
    if kind == "xarray":
        return pytest.importorskip("xarray").DataArray
    return {"container": _Container, "no copy": _NoCopy}[kind]


KINDS = ["container", "no copy", "pandas", "xarray"]


@pytest.mark.parametrize("kind", KINDS)
def test_result_of_another_array_library(kind):
    """q K(q) u = 4 with q = K = p: u = 4 / p^2, for a table read through pandas, xarray, ..."""
    wrap, p = _container(kind), [2.0]
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)))
    m.scalar("u")
    m.given(q=lambda x: wrap(p[0] + 0 * x))
    m.function("K", lambda v: wrap(p[0] + 0 * np.asarray(v)))
    m.equations("q*K(q)*u = 4")
    plan = m.discretize(8)
    assert _off(plan.solve(), 1.0) < 1e-12
    assert getattr(plan, "_rebound", None) is None, "equal values: the plan is kept"
    p[0] = 4.0
    assert _off(plan.solve(), 0.25) < 1e-12


@pytest.mark.parametrize("kind", KINDS)
def test_native_calls_with_another_array_library(kind):
    """The same bits as with NumPy results from solve, eigenvalues, simulate and linearize."""
    def results(wrap):
        def model(eq, eigen=False, **given):
            m = cn.Model(cn.Box(x=cn.walls(-1, 1)))
            m.scalar("u")
            m.given(**given)
            m.function("K", two)
            if eigen:
                m.eigenvalue("sigma", growth="real")
            m.equations(eq)
            m.at("walls", u=0)
            return m

        def two(x):
            return wrap(2 + 0 * np.asarray(x))
        sim = model("dt(u) - dx(q*dx(u)) = f", q=two, f=two).simulate(N=16, scheme="RK222", dt=1e-2)
        sim.initial(u=0)
        sim.run(steps=5)
        lin = model("dt(u) - dx(K(s)*dx(u)) = 2 + q", q=two, s=lambda x: x).linearize(
            about={"u": lambda x: 1 - x * x})
        return [model("dx(q*dx(u)) = f", q=two, f=two).solve(16).grid("u"),
                model("dx(K(s)*dx(u)) = 2", s=lambda x: x).solve(16).grid("u"),
                model("sigma*u - dx(q*dx(u)) = 0", True, q=two).eigenvalues(16).values,
                sim.grid("u"), lin.eigenvalues(16).values]
    for a, b in zip(results(_container(kind)), results(np.asarray), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("how", ["source", "coefficient", "eigenvalues"])
def test_native_call_draws_a_random_function_once(how):
    """Discretization and solve are one computation: the first number of the generator is used."""
    rng, calls = np.random.default_rng(0), []

    def draw(x):
        calls.append(1)
        return 1 + rng.random() + 0 * np.asarray(x)
    first = 1 + np.random.default_rng(0).random()
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)))
    m.scalar("u")
    if how == "source":
        m.given(f=draw)
        m.equations("u = f")
    else:
        m.given(s=lambda x: 1 + 0 * x)
        m.function("K", draw)
        if how == "coefficient":
            m.equations("K(s)*u = 1")
        else:
            m.eigenvalue("sigma", growth="real")
            m.equations("sigma*u - K(s)*u = 0")
    if how == "eigenvalues":
        np.testing.assert_allclose(m.eigenvalues(8).values, first, rtol=1e-12)
    else:
        assert _off(m.solve(8), first if how == "source" else 1 / first) < 1e-12
    assert len(calls) == 1
