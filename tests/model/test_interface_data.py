"""Compound interval: the interface conditions with data given on the grid (``FieldData``).

``discretize(problem, ncc={k: FieldData(...)})`` replaces a given of the compiled problem by an array
over all the coordinates. The one-sided values are those of its interpolant along the wall, at every
point of the other coordinates. Reference: the same problem with the data written as a function."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize import discretize
from conatus.errors import BoundaryConditionError, CorrectnessWarning, DiscretizationError
from conatus.reference import FieldData
from conatus.reference import transforms as T

N2 = (8, (16, 16))


def smooth(x, z):
    return np.sin(2 * z) * np.cos(x)


def jumping(x, z):
    return np.where(z < 0, 1.0, 3.0) * np.cos(x) * np.exp(z)


def other(x, z):
    """What the model is compiled with, before the data replace it."""
    return np.cos(z) * np.sin(x)


def slab(eq, k, **boxes):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), **boxes, z=cn.walls(-1, 0, 1)), name="slab")
    m.scalar("u")
    m.given(k=k)
    m.equations(eq)
    m.at("bottom", u=0)
    m.at("top", u=0)
    return m


def on_grid(c, k, layout="grid"):
    field = c.fields["k"]
    values = c.discretize()._as_grid(field, k)
    if layout == "coeff":
        for i, coord in enumerate(field.domain.coordsys.coords):
            values = T.forward(values, field.domain.basis(coord), axis=i, dealias=False)
    return FieldData(field, values, layout)


def with_data(c, data):
    return discretize(c.problem, ncc={**c.ncc, data.field: data})


@pytest.mark.parametrize("layout", ["grid", "coeff"])
@pytest.mark.parametrize("eq, k", [
    ("lap(u) = k", smooth), ("lap(u) = dx(k)", smooth), ("lap(u) = dz(k)", smooth),
    ("lap(u) = k", jumping), ("lap(u) = dx(k)", jumping)])
def test_source_of_two_coordinates(eq, k, layout):
    c = slab(eq, other).compile(N2)
    sol = with_data(c, on_grid(c, k, layout)).solve()
    np.testing.assert_allclose(sol.grid("u"), slab(eq, k).solve(N2).grid("u"), atol=1e-13)


@pytest.mark.parametrize("layout", ["grid", "coeff"])
def test_jumping_source_differentiated_along_the_wall_is_refused(layout):
    c = slab("lap(u) = dz(k)", other).compile(N2)
    with pytest.raises(BoundaryConditionError, match="differentiates k"):
        with_data(c, on_grid(c, jumping, layout))


@pytest.mark.parametrize("eq", ["dt(u) - lap(u) = dz(k)", "dt(u) - lap(u) = -k*dz(u)",
                                "dt(u) - lap(u) = -dz(k*u)"])
def test_smooth_data_in_an_evolution_problem(eq):
    c = slab(eq, other).compile(N2)
    with_data(c, on_grid(c, smooth))


def test_jump_at_one_point_of_the_other_coordinate():
    c = slab("lap(u) = dz(k)", other).compile(N2)
    data = on_grid(c, smooth)
    with_data(c, data)
    data.data[3, 16:] += 0.01
    with pytest.raises(BoundaryConditionError, match="k jumps by up to 0.01"):
        with_data(c, data)
    c = slab("lap(u) = k", other).compile(N2)     # not differentiated: no condition depends on it
    with_data(c, FieldData(c.fields["k"], data.data, "grid")).solve()


def test_three_dimensional_box():
    n = (4, 6, (12, 12))

    def k(x, y, z):
        return np.sin(z) * np.cos(x) * np.sin(y)

    def start(x, y, z):
        return np.cos(z) * np.cos(x + y)
    box = {"y": cn.periodic(2 * np.pi)}
    c = slab("lap(u) = dz(k)", start, **box).compile(n)
    data = on_grid(c, k)
    np.testing.assert_allclose(with_data(c, data).solve().grid("u"),
                               slab("lap(u) = dz(k)", k, **box).solve(n).grid("u"), atol=1e-13)
    data.data[1, 2, 12:] += 0.5
    with pytest.raises(BoundaryConditionError, match="k jumps by up to 0.5"):
        with_data(c, data)


def test_vector_data():
    def q(x, z):
        return np.cos(x) * np.sin(z), np.sin(x) * np.cos(z)

    def solve(value):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 0, 1)), name="slab")
        m.scalar("u")
        m.given("q", value, rank=1)
        m.equations("lap(u) = div(q)")
        m.at("bottom", u=0)
        m.at("top", u=0)
        return m.compile(N2)
    c = solve(lambda x, z: (np.cos(x) * np.cos(z), np.cos(x) * np.sin(z)))
    field = c.fields["q"]
    data = FieldData(field, c.discretize()._as_grid(field, q), "grid")
    np.testing.assert_allclose(with_data(c, data).solve().grid("u"),
                               solve(q).discretize().solve().grid("u"), atol=1e-13)
    data.data[1, :, 16:] += 1.0
    with pytest.raises(BoundaryConditionError, match="q is discontinuous at the interface z = 0"):
        with_data(c, data)


def wall(eq, k, **params):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="wall", **params)
    m.scalar("u")
    m.given(k=k)
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    return m


@pytest.mark.parametrize("given_as", ["function", "grid"])
@pytest.mark.parametrize("eq", ["dx(k*dx(u)) - u = 0", "k*dx(dx(u)) - u = 0",
                                "dx(dx(u)) + dx(dx(k))*u = 0"])
def test_layer_without_enough_points_gets_the_resolution_message(eq, given_as):
    def layer(x):
        return 2 + np.tanh(8 * (x - 0.1))
    c = wall(eq, lambda x: 2 + 0 * x).compile((20, 20))
    k = c.fields["k"]
    data = layer if given_as == "function" else on_grid(c, layer)
    with pytest.raises(DiscretizationError, match="not resolved on this grid"):
        discretize(c.problem, ncc={**c.ncc, k: data}).solve()
    with pytest.raises(BoundaryConditionError):    # a jump of the size of the layer is still seen
        discretize(c.problem, ncc={**c.ncc, k: on_grid(c, lambda x: np.where(x < 0, 1.0, 3.0))})


@pytest.mark.parametrize("n", [24, 128, 512])
def test_second_derivative_of_data_on_the_grid(n):
    """Rounding of the interpolant is not a kink, and a kink is seen at every N."""
    c = wall("dx(dx(u)) = dx(dx(k))", lambda x: 0 * x).compile((n, n))
    sol = with_data(c, on_grid(c, lambda x: 1 + np.cos(3 * x))).solve()
    x = sol.coordinate("x")
    np.testing.assert_allclose(sol.grid("u"), np.cos(3 * x) - np.cos(3) + (x + 1) / 2, atol=1e-7)
    for size in (1.0, 1e-3):
        with pytest.raises(BoundaryConditionError, match=r"differentiates (dx\()?k"):
            with_data(c, on_grid(c, lambda x, a=size: 1 + a * np.abs(x)))


def test_source_is_not_evaluated_by_the_check():
    seen = []

    def k(x, z):
        seen.append(np.size(z))
        return smooth(x, z)
    c = slab("lap(u) = k", other).compile(N2)
    discretize(c.problem, ncc={**c.ncc, c.fields["k"]: k})
    assert set(seen) == {32}                       # the grid of the plan only


def test_live_parameters_are_judged_with_the_data_of_the_plan():
    c = wall("dx((1 + a*k)*dx(u)) = 0", lambda x: x / 4, a=0.0).compile((16, 16))
    plan = with_data(c, on_grid(c, lambda x: np.where(x < 0, 0.0, 1.0)))
    for params in (copy.deepcopy(plan.params), plan.params):
        with pytest.raises(BoundaryConditionError, match="do not hold for a = 1"):
            params["a"] = 1.0
    c.discretize().params["a"] = 1.0


def test_pencil_is_judged_again_only_when_a_coefficient_changes(monkeypatch):
    from conatus.solvers import parametric
    calls = []
    judge = parametric.judge_interfaces
    monkeypatch.setattr(parametric, "judge_interfaces",
                        lambda *args: calls.append(1) or judge(*args))
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="wall", a=1.0, b=1.0)
    m.scalar("u")
    m.given(k=lambda x: np.where(x < 0, 0.0, 1.0))
    m.eigenvalue("sigma", growth="real")
    m.equations("sigma*u - dx((1 + a*k)*dx(u)) - b*u = 0")
    m.at("walls", u=0)
    pencil = m.parametric((16, 16), over=["a", "b"])
    pencil.matrices(a=2.0, b=1.0)
    calls.clear()
    for b in (1.0, 2.0, 3.0):
        pencil.matrices(a=2.0, b=b)
    assert not calls
    pencil.matrices(a=3.0, b=3.0)
    assert len(calls) == 1


# ---- data without enough points: what is taken for truncation is said -------------------------------------

EXPLICIT = ["dx(dx(u)) = dx(k)", "dt(u) - dx(dx(u)) = dx(k)", "dt(u) - dx(dx(u)) = explicit(dx(k*u))",
            "dt(u) - dx(dx(u)) = explicit(dx(k*dx(u)))"]


def loud(run):
    """"refused", "warned", or None for a silent answer."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            run()
        except BoundaryConditionError:
            return "refused"
    hits = [w for w in seen if issubclass(w.category, CorrectnessWarning)
            and "differ at the interface x = 0" in str(w.message)]
    assert len(hits) < 2
    return "warned" if hits else None


@pytest.mark.parametrize("eq", EXPLICIT)
@pytest.mark.parametrize("n", [24, 64])
@pytest.mark.parametrize("jump, rest", [
    (1.0, 0.1), (0.1, 0.01), (1.0, 1.0), (0.1, 1.0), (0.3, "bump")])
def test_jump_in_unresolved_data_is_never_silent(eq, n, jump, rest):
    c = wall(eq, lambda x: 0 * x).compile((n, n))
    x = np.ravel(on_grid(c, lambda x: x).data)
    noise = np.random.default_rng(1).standard_normal(2 * n)
    k = (1 / (1 + ((x + 0.5) / 0.05) ** 2) if rest == "bump" else rest * noise) + jump * (x > 0)
    assert loud(lambda: with_data(c, FieldData(c.fields["k"], k, "grid"))) is not None


def test_warning_gives_the_difference_and_its_effect():
    n = 32
    c = wall("dx(dx(u)) = dx(k)", lambda x: 0 * x).compile((n, n))
    x = np.ravel(on_grid(c, lambda x: x).data)
    noise = np.random.default_rng(3).standard_normal(2 * n)
    k = FieldData(c.fields["k"], 0.5 * (x > 0) + noise, "grid")
    with pytest.warns(CorrectnessWarning, match=r"k by up to .* of its largest value.*truncation error "
                                                r".*Dirac mass of dx\(k\) is missing") as seen:
        plan = with_data(c, k)
    assert len(seen) == 1
    assert loud(plan.solve) is None                # the same data: said once


def test_source_given_to_solve_is_judged():
    c = wall("dx(dx(u)) = dx(k)", lambda x: 0 * x).compile((24, 24))
    plan = c.discretize()
    plan.solve({c.fields["k"]: on_grid(c, np.cos)})
    for data in (on_grid(c, lambda x: 1.0 * (x > 0)), lambda x: 1.0 * (x > 0)):
        assert loud(lambda d=data: plan.solve({c.fields["k"]: d})) == "refused"


@pytest.mark.parametrize("eq", [*EXPLICIT, "dx(dx(u)) = dx(dx(k))", "dx(dx(u)) + dx(k*u) = 0"])
@pytest.mark.parametrize("n", [24, 64, 256])
def test_resolved_data_gives_no_warning(eq, n):
    c = wall(eq, lambda x: 0 * x).compile((n, n))
    for name, k in {"cos": np.cos, "layer": lambda x: np.tanh(3 * x), "zero": lambda x: 0 * x,
                    "offset": lambda x: 1e9 + np.sin(x), "exp": lambda x: np.exp(5 * x)}.items():
        if name == "offset" and n == 256 and "dx(dx(k))" in eq:
            continue                               # dx(k) is known to about 0.1 there: refused (rounding)
        assert loud(lambda k=k: with_data(c, on_grid(c, k))) is None, name


@pytest.mark.parametrize("columns", [32, 128])
@pytest.mark.parametrize("rest, bound", [("noise", 5e-3), ("4 digits", 2e-4)])
def test_continuous_data_with_noise_or_few_digits_are_accepted(columns, rest, bound):
    """Each column is judged: the more there are, the more often one looks like a jump."""
    c = slab("lap(u) = dz(k)", other).compile((columns, (16, 16)))
    clean = on_grid(c, smooth).data

    def solve(values):
        return with_data(c, FieldData(c.fields["k"], values, "grid")).solve().grid("u")
    u = solve(clean)
    for seed in range(5):
        if rest == "noise":
            k = clean + 1e-3 * np.random.default_rng(seed).standard_normal(clean.shape)
        else:
            k = np.round(clean * (1 - seed / 40), 4) / (1 - seed / 40)
        assert np.max(np.abs(solve(k) - u)) < bound * np.max(np.abs(u))


@pytest.mark.parametrize("n, bound", [(16, 5e-3), (32, 1.2e-3), (64, 3e-4), (128, 8e-5)])
def test_continuous_data_with_an_algebraic_tail_are_accepted(n, bound):
    """k = x log|x|, u'' = k': u = x^2 log|x|/2 - x^2/4 + 1/4."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="wall")
    m.scalar("u")
    m.given(k=lambda x: 0 * x)
    m.equations("dx(dx(u)) = dx(k)")
    m.at("walls", u=0)
    c = m.compile((n, n))
    sol = with_data(c, on_grid(c, lambda x: x * np.log(np.abs(x)))).solve()
    x = sol.coordinate("x")
    assert np.max(np.abs(sol.grid("u") - x**2 / 2 * np.log(np.abs(x)) + x**2 / 4 - 0.25)) < bound
