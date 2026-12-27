"""Reuse of the assembled operators and functions whose result changes between two simulate().

The operators of a model are kept between two ``simulate()`` calls. A user function of
``m.function`` may return something else at the second call for reasons no key can see (closure,
global variable, attribute, default argument, code, random numbers): the operators are reused only
when every coefficient evaluates to the same bits.

Oracles: u_t = (K u_x)_x on (-1, 1) with u(+-1) = 0 and u = cos(pi x / 2) at t = 0 decays as
exp(-K pi^2 t / 4) for a constant K; a model built from scratch with the changed function; closed
forms of the boundary-value and eigenvalue problems.
"""
import functools
import re

import numpy as np
import pytest

import conatus as cn

FLUX = "dt(u) - dx(K(s)*dx(u)) = 0"
STATE = [1.0]


def const(a):
    return lambda x: a * (1 + 0 * x)


def model(K=None, eq=FLUX, params=None, robin=False, **given):
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="decay", **(params or {}))
    m.scalar("u")
    if robin or re.search(r"\bs\b", eq):              # a given field no equation uses is refused
        given["s"] = lambda x: x
    if given:
        m.given(**given)
    if K is not None:
        m.function("K", K)
    m.equations(eq)
    if robin:
        m.at("x=-1", "dx(u) - K(s)*u = 0")
        m.at("x=1", u=0)
    else:
        m.at("walls", u=0)
    return m


def run(m, **kw):
    s = m.simulate(N=16, scheme="RK443", dt=1e-2, **kw)
    s.initial(u=lambda x: np.cos(np.pi * x / 2))
    s.run(until=0.1)
    return np.array(s.grid("u")), "operators reused" in s.explain()


class Gain:
    def __init__(self, a):
        self.a = a

    def __call__(self, x):
        return self.a * (1 + 0 * x)

    def method(self, x):
        return self.a * (1 + 0 * x)


def _global(x):
    return STATE[0] * (1 + 0 * x)


def _changes():
    """name -> (function returning 1, action after which it returns 4)."""
    p, g, h, a = [1.0], Gain(1.0), Gain(1.0), np.array([1.0])

    def default(x, a=1.0):
        return a * (1 + 0 * x)

    def code(x):
        return 1.0 * (1 + 0 * x)

    def other(x):
        return 4.0 * (1 + 0 * x)
    STATE[0] = 1.0
    return {"closure": (lambda x: p[0] * (1 + 0 * x), lambda: p.__setitem__(0, 4.0)),
            "global": (_global, lambda: STATE.__setitem__(0, 4.0)),
            "attribute": (g, lambda: setattr(g, "a", 4.0)),
            "bound method": (h.method, lambda: setattr(h, "a", 4.0)),
            "default argument": (default, lambda: setattr(default, "__defaults__", (4.0,))),
            "code": (code, lambda: setattr(code, "__code__", other.__code__)),
            "array of a partial": (functools.partial(lambda a, x: a[0] * (1 + 0 * x), a),
                                   lambda: a.__setitem__(0, 4.0))}


@pytest.mark.parametrize("how", ["closure", "global", "attribute", "bound method", "default argument",
                                 "code", "array of a partial"])
def test_function_that_returns_something_else_is_a_new_operator(how):
    f, change = _changes()[how]
    m = model(f)
    first, _ = run(m)
    _, reused = run(m)
    assert reused, "the same function with the same values is reused"
    change()
    second, reused = run(m)
    assert not reused
    amp = np.linalg.norm(second) / np.linalg.norm(first)
    assert abs(amp / np.exp(-3 * np.pi ** 2 / 4 * 0.1) - 1) < 1e-4, (how, amp)
    np.testing.assert_array_equal(second, run(model(const(4.0)))[0])


def test_function_redefined_under_the_same_name():
    m = model(const(1.0))
    run(m)
    m.functions["K"] = model(const(4.0)).functions["K"]
    u, reused = run(m)
    assert not reused
    np.testing.assert_array_equal(u, run(model(const(4.0)))[0])


def test_going_back_to_earlier_values_reuses_and_is_right():
    """Two operator sets are kept: 1, 4, 1 finds the first again, with the right matrices."""
    p = [1.0]
    m = model(lambda x: p[0] * (1 + 0 * x))
    first, _ = run(m)
    p[0] = 4.0
    run(m)
    p[0] = 1.0
    again, reused = run(m)
    assert reused
    np.testing.assert_array_equal(first, again)


@pytest.mark.parametrize("change", [1e-15, 1e-6])
def test_a_change_in_the_last_digits_is_seen(change):
    p = [0.0]
    m = model(lambda x: 1 + p[0] + 0 * x)
    run(m)
    p[0] = change
    assert not run(m)[1]


def test_random_function_is_never_reused():
    rng = np.random.default_rng(0)
    m = model(lambda x: 1 + rng.random() + 0 * x)
    a, _ = run(m)
    b, reused = run(m)
    assert not reused and np.abs(a - b).max() > 1e-3


@pytest.mark.parametrize("case", ["parameter argument", "condition", "given argument"])
def test_function_elsewhere_in_the_operator(case):
    """K of a parameter, K in a Robin condition, K of a given field whose closure changes."""
    p = [1.0]
    if case == "parameter argument":
        def make(c):
            return model(lambda x: c[0] * x, "dt(u) - K(a)*dx(dx(u)) = 0", params={"a": 1.0})
    elif case == "condition":
        def make(c):
            return model(lambda x: c[0] * (1 + 0 * x), "dt(u) - dx(dx(u)) = 0", robin=True)
    else:
        def make(c):
            return model(lambda x: x * x, "dt(u) - dx(dx(u)) + K(q)*u = 0", q=lambda x: c[0] * (1 + x * x))
    m = make(p)
    run(m)
    p[0] = 3.0
    u, reused = run(m)
    assert not reused
    np.testing.assert_array_equal(u, run(make([3.0]))[0])


@pytest.mark.parametrize("eq", ["dt(u) - dx(dx(u)) = -K(u)", "dt(u) - dx(dx(u)) = -K(s + t)*u"])
def test_function_of_the_unknown_or_of_time_is_evaluated_live(eq):
    """Such a term is explicit: it is in no matrix, so the operators are reused and the run
    still sees the new values."""
    p = [1.0]
    m = model(lambda x: p[0] * x, eq)
    first, _ = run(m)
    p[0] = 5.0
    u, reused = run(m)
    assert reused and np.abs(u - first).max() > 1e-3
    np.testing.assert_array_equal(u, run(model(lambda x: 5.0 * x, eq))[0])


def test_complex_coefficient_changed_in_its_imaginary_part():
    p = [1.0]

    def make(c):
        m = cn.Model(cn.Box(y=cn.periodic(2 * np.pi, complex=True), x=cn.walls(-1, 1)), name="wave")
        m.scalar("u")
        m.given(s=lambda x: x)
        m.function("K", lambda x: 1 + 1j * c[0] * (1 + 0 * x))
        m.equations("dt(u) - K(s)*lap(u) = 0")
        m.at("walls", u=0)
        return m

    def go(m):
        s = m.simulate(N=(4, 16), scheme="RK443", dt=1e-2)
        s.initial(u=lambda y, x: np.cos(np.pi * x / 2) + 0j * y)
        s.run(until=0.1)
        return np.array(s.grid("u")), "operators reused" in s.explain()
    m = make(p)
    a, _ = go(m)
    assert go(m)[1]
    p[0] = 3.0
    b, reused = go(m)
    assert not reused
    np.testing.assert_array_equal(b, go(make([3.0]))[0])
    i = np.unravel_index(np.abs(a).argmax(), a.shape)
    assert abs(b[i] / a[i] - np.exp(-2j * np.pi ** 2 / 4 * 0.1)) < 1e-4


def test_function_that_becomes_nan_is_refused_as_in_a_fresh_model():
    p = [1.0]
    m = model(lambda x: p[0] * (1 + 0 * x))
    run(m)
    p[0] = np.nan
    texts = []
    for mm in (m, model(const(np.nan))):
        with pytest.raises(cn.errors.ConatusError) as e:
            run(mm)
        texts.append(str(e.value))
    assert texts[0] == texts[1]


def test_geometry_edited_in_place_is_a_new_operator():
    a = {"a": 1.0}
    m = model(None, "dt(u) - a*dx(dx(u)) = 0", params=a)
    run(m)
    wide = cn.Box(x=cn.walls(-1, 3))
    for k, v in vars(wide).items():
        object.__setattr__(m.geometry, k, v)
    s = m.simulate(N=16, scheme="RK443", dt=1e-2)
    assert "operators reused" not in s.explain()


@pytest.mark.parametrize("value", [4, 4.0, np.float32(0.1)])
def test_equal_parameter_values_of_another_type_reuse_the_operators(value):
    """A parameter is held as a float: 4 and 4.0 are one value, float32(0.1) is not 0.1."""
    eq = "dt(u) - a*dx(dx(u)) = 0"
    m = model(None, eq, params={"a": 4.0 if value == 4 else 0.1})
    run(m)
    m.a = value
    u, reused = run(m)
    assert reused == (float(value) == 4.0)
    np.testing.assert_array_equal(u, run(model(None, eq, params={"a": value}))[0])


def test_boundary_value_and_eigenvalue_problems_see_the_change():
    """(K u')' = 1: u = (x^2 - 1) / (2 K); (K u')' = s u: s = -K pi^2 / 4."""
    p = [1.0]
    m = model(lambda x: p[0] * (1 + 0 * x), "dx(K(s)*dx(u)) = 1")
    e = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="modes")
    e.scalar("u")
    e.given(s=lambda x: x)
    e.function("K", lambda x: p[0] * (1 + 0 * x))
    e.eigenvalue("sigma", growth="real")
    e.equations("sigma*u - dx(K(s)*dx(u)) = 0")
    e.at("walls", u=0)
    for K in (1.0, 4.0):
        p[0] = K
        sol = m.solve(N=16)
        x = np.ravel(sol.coordinate("x"))
        assert np.abs(np.ravel(sol.grid("u")) - (x ** 2 - 1) / (2 * K)).max() < 1e-12
        assert abs(e.eigenvalues(N=24).values.real.max() + K * np.pi ** 2 / 4) < 1e-9


def test_steady_base_is_judged_again_when_a_function_changes():
    """U = 1 - x^2 solves K U'' = -2 for K = 1 only: refused after K becomes 4."""
    p = [1.0]
    m = model(lambda x: p[0] * (1 + 0 * x), "dt(u) - K(s)*dx(dx(u)) = 2 - 0.1*u*dx(u) - 0.2*(s - s**3)")
    lin = m.linearize(about={"u": lambda x: 1 - x * x})
    lin.eigenvalues(N=16)
    p[0] = 4.0
    with pytest.raises(cn.errors.OptionError, match="NOT a steady solution"):
        lin.eigenvalues(N=16)


class EqualGain(Gain):
    def __eq__(self, other):
        return isinstance(other, EqualGain)

    def __hash__(self):
        return 1


@pytest.mark.parametrize("make", [const, EqualGain])
def test_restart_identifies_a_function_by_what_it_holds(make, tmp_path):
    """The function of the restarted model is another object with the same name. A function with the
    same code and closure is accepted, bit for bit, and refused by name when the closure changed; an
    object, whose state cannot be compared, is refused with that reason unless ``allow`` names it."""
    def start(a):
        s = model(make(a)).simulate(N=16, scheme="RK443", dt=1e-2)
        s.initial(u=lambda x: np.cos(np.pi * x / 2))
        return s
    a = start(1.0)
    a.run(steps=3)
    path = a.save(tmp_path / "state.npz")
    if make is const:
        b = start(1.0).restart(path)
    else:
        with pytest.raises(cn.errors.OptionError, match="function K: cannot be compared"):
            start(1.0).restart(path)
        b = start(1.0).restart(path, allow=("K",))
    a.run(steps=2)
    b.run(steps=2)
    np.testing.assert_array_equal(a.solver.X, b.solver.X)
    with pytest.raises(cn.errors.OptionError, match="function K"):
        start(4.0).restart(path)


@pytest.mark.parametrize("case", ["no function", "function", "wall value"])
def test_steady_residual_is_kept_until_a_callable_changes(case):
    """One residual for any number of calls, with a user function or a callable wall value too; a
    changed one is judged again and the base, no longer steady, is refused."""
    p = [1.0]
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="base")
    m.scalar("u")
    m.given(s=lambda x: x)
    if case == "function":
        m.function("K", lambda x: p[0] * (1 + 0 * x))
    k = "K(s)*" if case == "function" else ""
    m.equations(f"dt(u) - {k}dx(dx(u)) = 2 - 0.1*u*dx(u) - 0.2*(s - s**3)")
    if case == "wall value":
        m.at("x=-1", u=lambda: p[0] - 1)
        m.at("x=1", u=0)
    else:
        m.at("walls", u=0)
    lin = m.linearize(about={"u": lambda x: 1 - x * x})
    seen, compute = [], lin._base_residual
    lin._base_residual = lambda *a: seen.append(1) or compute(*a)
    first = lin.eigenvalues(N=16).values
    np.testing.assert_array_equal(first, lin.eigenvalues(N=16).values)
    assert len(seen) == 1
    if case != "no function":
        p[0] = 4.0
        with pytest.raises(cn.errors.OptionError, match="NOT a steady solution"):
            lin.eigenvalues(N=16)


def test_linearization_keeps_a_bounded_number_of_base_residuals():
    from conatus.model.linearization import _BASE_REPORTS
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), a=1.0)
    m.scalar("u")
    m.equations("dt(u) - a*dx(dx(u)) = 0")
    m.at("walls", u=0)
    lin = m.linearize(about={"u": 0})
    for a in range(1, _BASE_REPORTS + 5):
        m.params["a"] = float(a)
        lin.eigenvalues(8)
        assert len(lin._base_reports) == min(a, _BASE_REPORTS)
