"""A given vector has one value per component: one value for all of them was copied into each without a word."""
import warnings

import numpy as np
import pytest

import conatus as cn
import conatus.expert as expert
from conatus.errors import BoundaryConditionError, InputTypeError
from conatus.reference.evaluate import FieldData, on_grid
from conatus.solvers.periodic import PeriodicNewtonSolver

PERIODIC = cn.periodic(2 * np.pi)
#: domain, modes, a scalar function that is regular there, the wall
DOMAINS = {
    "box": (lambda: cn.Box(x=PERIODIC, z=cn.walls(0, 1)), (8, 12), lambda x, z: z * np.sin(x), "walls"),
    "joined": (lambda: cn.Box(x=PERIODIC, z=cn.walls(0, 0.5, 1)), (8, (8, 8)), lambda x, z: z * np.sin(x), "walls"),
    "cosines": (lambda: cn.Box(x=PERIODIC, z=cn.walls(0, 1, basis="sincos")), (8, 8), lambda x, z: np.sin(np.pi * z), "walls"),
    "half line": (lambda: cn.Box(x=PERIODIC, z=cn.half_line(0.0, scale=0.5)), (8, 24), lambda x, z: np.exp(-z) * np.sin(x), "wall"),
    "mapped": (lambda: cn.MappedBox(x=PERIODIC, z=cn.between(bottom=lambda x: 0.02 * np.cos(x), top=1.0)), (16, 12),
               lambda x, z: z * np.sin(x), "walls"),
    "disk": (lambda: cn.Disk(1.0), (8, 12), lambda phi, r: r * (1 - r**2), "wall"),
    "annulus": (lambda: cn.Annulus(0.5, 1.5), (8, 12), lambda phi, r: r * np.sin(phi), "walls"),
    "sphere": (lambda: cn.Sphere(1.0), (8, 6), lambda phi, theta: np.sin(theta), None),
    "shell": (lambda: cn.Shell(0.5, 1.5), (8, 6, 12), lambda theta, r: r * np.sin(theta), "walls"),
    "ball": (lambda: cn.Ball(1.0), (8, 6, 12), lambda theta, r: r * np.sin(theta), "wall")}


def built(name, make, explicit):
    """dt(q) - lap(q) + W.grad(q) = 0 with W given by ``make(f)``, f the function of the domain."""
    domain, modes, f, wall = DOMAINS[name]
    m = cn.Model(domain())
    m.scalar("q")
    m.given(rank=1, W=make(f))
    m.equations("dt(q) - lap(q) = -explicit(W@grad(q))" if explicit else "dt(q) - lap(q) + W@grad(q) = 0")
    if wall:
        m.at(wall, q=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = m.simulate(modes, scheme="RK222", dt=1e-3)
        sim.run(steps=1)
    return sim


def listed(f, count):
    """The function that returns ``f`` once in a list of ``count`` components, the others zero."""
    names = f.__code__.co_varnames[:f.__code__.co_argcount]
    return eval(f"lambda {', '.join(names)}: [f({', '.join(names)})] + [0.0] * {count - 1}", {"f": f})


def nothing(f):
    """The function that returns zeros of the shape of ``f``."""
    names = ", ".join(f.__code__.co_varnames[:f.__code__.co_argcount])
    return eval(f"lambda {names}: 0 * f({names})", {"f": f})


@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "explicit"])
@pytest.mark.parametrize("name", DOMAINS)
def test_another_number_of_components_is_refused(name, explicit):
    dim = 3 if name in ("shell", "ball") else 2
    text, zeros = {"joined": "z * np.sin(x)", "shell": "r * np.sin(theta)"}.get(name, ""), ", 0" * (dim - 1)
    for make, writing in ((lambda f: f, f"{text}{zeros}] for the first component alone"), (lambda f: 2.0, f": [2.0{zeros}]"),
                          (lambda f: listed(f, 1), "[f1, f2"), (lambda f: listed(f, dim + 1), "[f1, f2")):
        with pytest.raises(InputTypeError, match=f"{dim} components are needed") as said:
            built(name, make, explicit)
        assert writing in str(said.value), said.value
    if dim == 3:
        with pytest.raises(InputTypeError, match="3 components are needed, 2 components given"):
            built(name, lambda f: listed(f, 2), explicit)


@pytest.mark.parametrize("name", [n for n in DOMAINS if n != "cosines"])
def test_the_writing_named_by_the_refusal_is_accepted(name):
    dim = 3 if name in ("shell", "ball") else 2
    built(name, lambda f: listed(f, dim), True)
    for zero in (0, 0.0, nothing(DOMAINS[name][2])):     # zero is zero for every component
        built(name, lambda f, zero=zero: zero, True)


def test_the_values_and_the_forms():
    x, z = np.linspace(0, 1, 4)[:, None], np.linspace(1, 2, 5)[None, :]
    shape = (2, 4, 5)
    want = np.stack(np.broadcast_arrays(x * z, 0 * z))
    for raw in ([x * z, 0], (x * z, 0 * z), want):
        np.testing.assert_array_equal(on_grid(raw, 1, shape, "W"), want)
    uniform = on_grid(np.array([1.0, -2.0]), 1, shape, "W")          # the components alone
    assert np.all(uniform[0] == 1) and np.all(uniform[1] == -2) and uniform.shape == shape
    for zero in (0, 0.0, 0 * x * z, 0 * x):
        assert on_grid(zero, 1, shape, "W").shape == shape and not np.any(on_grid(zero, 1, shape, "W"))
        assert on_grid(zero, 2, (2, *shape), "T").shape == (2, *shape)
    np.testing.assert_array_equal(on_grid(x, 0, shape[1:], "s"), np.broadcast_to(x, shape[1:]))
    for raw in (x * z, (x * z)[None], [x * z], 1.0, np.ones((3, 4, 5)), [x, x, x]):
        with pytest.raises(InputTypeError, match="2 components are needed"):
            on_grid(raw, 1, shape, "W")
    with pytest.raises(InputTypeError, match="2 components are needed, a generator given"):
        on_grid((c for c in (x, z)), 1, shape, "W")
    with pytest.raises(InputTypeError, match="2 x 2 components are needed"):
        on_grid(x * z, 2, (2, *shape), "T")


def test_one_component_takes_one_value():
    """With one coordinate a vector has one component: one value is that component."""
    z = np.linspace(0, 1, 4)
    for raw in (z + 1, [z + 1], (z + 1)[None]):
        np.testing.assert_array_equal(on_grid(raw, 1, (1, 4), "W"), (z + 1)[None])
    np.testing.assert_array_equal(on_grid(2.0, 1, (1, 4), "W"), np.full((1, 4), 2.0))
    np.testing.assert_array_equal(on_grid(z, 2, (1, 1, 4), "T"), z[None, None])
    with pytest.raises(InputTypeError, match="1 components are needed, 2 components given"):
        on_grid([z, z], 1, (1, 4), "W")


@pytest.mark.parametrize("explicit", [False, True], ids=["implicit", "explicit"])
def test_a_vector_on_a_domain_with_one_coordinate(explicit):
    def run(W):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)))
        m.scalar("q")
        m.given(rank=1, W=W)
        m.equations("dt(q) - lap(q) = 1 - explicit(W@grad(q))" if explicit else "dt(q) - lap(q) + W@grad(q) = 1")
        m.at("walls", q=0)
        sim = m.simulate(12, scheme="RK222", dt=1e-2)
        sim.run(steps=3)
        return np.array(sim.grid("q"))
    np.testing.assert_array_equal(run(lambda z: z + 1), run(lambda z: [z + 1]))
    np.testing.assert_array_equal(run(2.0), run(lambda z: [2.0 + 0 * z]))
    assert np.abs(run(2.0) - run(0)).max() > 1e-6           # W has an effect


@pytest.mark.parametrize("door", ["forcing", "initial", "wall"])
def test_every_vector_given_on_a_mapped_box(door):
    """The first rows in x of the one value were read as the components."""
    def run(v):
        m = cn.Model(DOMAINS["mapped"][0]())
        m.vector("b")
        if door == "forcing":
            m.given(rank=1, F=v)
            m.equations("-lap(b) + b = F")
            m.at("walls", b=0)
            return np.array(m.solve((16, 12)).grid("b"))
        m.equations("dt(b) - lap(b) = 0")
        m.at("bottom", b=0)
        m.at("top", b=v if door == "wall" else 0)
        sim = m.simulate((16, 12), scheme="RK222", dt=1e-3)
        if door == "initial":
            sim.initial(b=v)
        sim.run(steps=2)
        return np.array(sim.grid("b"))
    f = (lambda x: np.sin(x) + 1) if door == "wall" else (lambda x, z: z * np.sin(x) + z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for wrong in (f, listed(f, 1), listed(f, 3)):
            with pytest.raises(InputTypeError, match="2 components are needed"):
                run(wrong)
        if door == "initial":
            with pytest.raises(InputTypeError, match="2 components are needed, one number given"):
                run(2.0)
        got = run(listed(f, 2))
        names = ", ".join(f.__code__.co_varnames[:f.__code__.co_argcount])
        full = eval(f"lambda {names}: np.stack([f({names}), 0 * f({names})])", {"f": f, "np": np})
        np.testing.assert_array_equal(got, run(full))
    assert np.abs(got[0]).max() > 1e-3 and np.abs(got[1]).max() < 1e-12 * np.abs(got[0]).max()


@pytest.mark.parametrize("value", [(1.0,), (1.0, 0.0, 0.0)])
def test_a_wall_vector_with_another_number_of_components(value):
    m = cn.Model(cn.Box(x=PERIODIC, z=cn.walls(0, 1)))
    m.vector("b")
    m.equations("dt(b) - lap(b) = 0")
    m.at("bottom", b=0)
    m.at("top", b=value)
    with pytest.raises(BoundaryConditionError, match="2 components are needed"):
        m.compile((8, 12))


def test_the_first_guess_of_the_periodic_newton_solver():
    c = expert.CartesianCoordinates("x", "y")
    dom = expert.Domain(c, [expert.RealFourier(a, 8, (0, 2 * np.pi), dealias=3 / 2) for a in c.coords])
    u, w = expert.VectorField("u", dom), expert.VectorField("w", dom)
    problem = expert.NLBVP([u])
    problem.add_equation((u - expert.lap(u) + 0.1 * expert.dot(u, u) * u, w))
    solver = PeriodicNewtonSolver(problem, tol=1e-10, ncc={w: lambda x, y: [np.sin(y) + np.cos(x), 0]})
    f = lambda x, y: np.sin(y) + np.cos(x)              # noqa: E731
    for one in (f, lambda x, y: [f(x, y)], 2.0, np.ones((12, 12))):
        with pytest.raises(InputTypeError, match="2 components are needed"):
            solver._coeffs_of_guess(u, one)
    a = solver._coeffs_of_guess(u, lambda x, y: [f(x, y), 0])
    assert np.abs(a[0]).max() > 0.5 and not np.any(a[1]) and not np.any(solver._coeffs_of_guess(u, 0.0))


@pytest.mark.parametrize("name", ["disk", "annulus", "sphere", "shell", "ball"])
def test_the_coefficients_of_a_vector_are_given_in_full(name):
    """np.array([1, 2]) is a uniform vector as values on a grid. As coefficients it was spread over all of them."""
    domain, modes, f, wall = DOMAINS[name]
    dim = 3 if name in ("shell", "ball") else 2
    m = cn.Model(domain())
    m.scalar("q")
    m.given(rank=1, W=listed(f, dim))
    m.equations("dt(q) - lap(q) = -explicit(W@grad(q))")
    if wall:
        m.at(wall, q=0)
    plan = m.compile(modes).discretize()
    W = next(g for g in plan._ncc_src if g.name == "W")
    shape = plan.space.coeff_shape(W.domain, 1)
    for wrong in (np.arange(1.0, dim + 1), np.ones(shape[1:]), np.ones(shape[-1]), 2.0):
        with pytest.raises(InputTypeError, match=f"{dim} components are needed"):
            plan.coeffs_from_data(W, FieldData(W, wrong, "coeff"))
    c = plan.coeffs_from_data(W, plan._ncc_src[W])
    assert c.shape == shape and np.any(c)
    np.testing.assert_array_equal(plan.coeffs_from_data(W, FieldData(W, c, "coeff")), c)
    assert not np.any(plan.coeffs_from_data(W, FieldData(W, 0.0, "coeff")))


def test_a_uniform_vector_on_a_grid_of_as_many_points():
    """np.array([1, 0]) was read along z when z had two points, and refused by NumPy otherwise."""
    m = cn.Model(cn.Box(x=PERIODIC, z=PERIODIC))
    m.scalar("q")
    m.given(rank=1, W=lambda x, z: np.array([1.0, 0.0]))
    m.equations("dt(q) + W@grad(q) = 0")
    f = next(g for g in m.compile((8, 8)).discretize()._ncc_data if g.name == "W")
    values = m.compile((8, 8)).discretize()._as_grid(f, lambda x, z: np.array([1.0, 0.0]))
    assert np.all(values[0] == 1) and np.all(values[1] == 0)


def test_an_array_of_values_without_components_is_refused():
    m = cn.Model(cn.Box(x=PERIODIC, z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(rank=1, W=lambda x, z: [z, 0])
    m.equations("dt(q) - lap(q) + W@grad(q) = 0")
    m.at("walls", q=0)
    plan = m.compile((8, 12)).discretize()
    f = next(g for g in plan._ncc_data if g.name == "W")
    with pytest.raises(InputTypeError, match="2 components are needed"):
        plan._as_grid(f, FieldData(f, np.ones((8, 12)), "grid"))


def test_a_base_state_and_a_wall_velocity():
    def channel():
        m = cn.Model(cn.Box(x=PERIODIC, y=cn.walls(-1, 1)), nu=0.1)
        m.vector("u")
        m.scalar("p")
        m.equations("dt(u) + u@grad(u) + grad(p) - nu*lap(u) = 0", "div(u) = 0")
        return m
    m = channel()
    m.at("walls", u=0)
    with pytest.raises(InputTypeError, match="u"):
        m.linearize(about={"u": lambda y: 1 - y * y}, base_residual="accept").eigenvalues(N=(8, 16), k=1.0)
    rates = [m.linearize(about={"u": base}, base_residual="accept").eigenvalues(N=(8, 16), k=1.0).values
             for base in (lambda y: [1 - y * y, 0], lambda y: np.stack([1 - y * y, 0 * y]))]
    np.testing.assert_array_equal(*rates)
    m = channel()
    m.at("bottom", u=0)
    m.at("top", u=lambda x: np.sin(x))
    with pytest.raises(InputTypeError, match="2 components are needed"):
        m.simulate((8, 16), scheme="RK222", dt=1e-3).run(steps=1)
