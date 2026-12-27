"""The taus on a half line (discretize/galerkin_tau.py): the matrices have the rates of the equation tested on the
functions that meet the conditions, written here without the library; what is warned; which coefficients are polynomials."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

import conatus as cn
from conatus.discretize import discretize
from conatus.errors import BoundaryConditionError, CorrectnessWarning, DiscretizationError
from conatus.ir import (IVP, CartesianCoordinates, ComplexFourier, Domain, Field, Laguerre, RealFourier, VectorField,
                        diff, div, dot, dt, grad, interp, lap, lift, unit_vector)

NU, C, SCALE, MORE = 0.1, 0.5, 0.5, 40


def operators(n):
    """d/dy, y and 1 on n functions L_n(y / s) exp(-y / 2 s), an orthogonal family."""
    k = np.arange(n)
    D = np.triu(-np.ones((n, n)), 1) - 0.5 * np.eye(n)
    X = np.diag(2.0 * k + 1) - np.diag(1.0 * k[1:], 1) - np.diag(1.0 * k[1:], -1)
    return D / SCALE, X * SCALE, np.eye(n)


def oracle(op, conditions, N, mass=None):
    """Rates, and the largest that the operator allows: ``conditions``, coefficients of q, q', q'', q''' at the wall."""
    D, X, one = operators(N + MORE)
    d = [np.ones(N + MORE)]
    for _ in range(3):
        d.append(d[-1] @ D)
    R = np.array([sum(a * v for a, v in zip(r, d, strict=False)) for r in conditions])[:, :N]
    Z = sl.null_space(R / np.abs(R).max(axis=1, keepdims=True))
    A, M = (Z.T @ f(D, X, one)[:N, :N] @ Z for f in (op, mass or (lambda D, X, one: one)))
    return sl.eigvals(A, M), sl.eigvalsh((A + A.T) / 2, (M + M.T) / 2).max()


def rates(plan, group=None):
    g = plan.matrices(group if group is not None else plan.groups[0])
    w = sl.eigvals(-g.L.toarray(), g.M.toarray())
    return w[np.isfinite(w) & (np.abs(w) < 1e10)]


def model(eq, *conditions, x=False, **params):
    m = cn.Model(cn.Box(**({"x": cn.periodic(2 * np.pi)} if x else {}), y=cn.half_line(0.0, scale=SCALE)), **params)
    m.scalar("q")
    if "Z" in eq + " ".join(conditions):
        m.given(Z=lambda y: y)
    m.equations(eq)
    m.at("wall", *conditions)
    return m


FORMS = {
    "- nu*lap(q) - c*Z*dy(q)": lambda D, X, one: NU * D @ D + C * X @ D,
    "- nu*lap(q) + c*Z*dy(q)": lambda D, X, one: NU * D @ D - C * X @ D,
    "- nu*lap(q) - c*dy(q)": lambda D, X, one: NU * D @ D + C * D,
    "- nu*lap(q) + c*Z**2*q": lambda D, X, one: NU * D @ D - C * X @ X,
    "- nu*lap(q) - c*Z**2*dy(q)": lambda D, X, one: NU * D @ D + C * X @ X @ D,
    "- nu*(1 + c*Z)*lap(q)": lambda D, X, one: NU * (one + C * X) @ D @ D,
    "- nu*div((1 + c*Z**2)*grad(q))": lambda D, X, one: NU * D @ (one + C * X @ X) @ D,
}
WALLS = {"q = 0": (1,), "dy(q) = 0": (0, 1), "q - 0.3*dy(q) = 0": (1, -0.3), "(2 + Z)*dy(q) - (1 + Z)*q = 0": (-1, 2)}


def same(found, want, bound, bar=1e-6):
    assert found.size == want.size
    assert found.real.max() < bound + 1e-8 * (1 + abs(bound))
    slow = want[np.argsort(-want.real)][:6]
    assert max(np.abs(found - w).min() / (1 + abs(w)) for w in slow) < bar


@pytest.mark.parametrize("wall", WALLS)
@pytest.mark.parametrize("form", FORMS)
def test_order_two(form, wall):
    for N in (16, 33):
        plan = model(f"dt(q) {form} = 0", wall, nu=NU, c=C).simulate(N, scheme="RK222", dt=1e-3).plan
        same(rates(plan), *oracle(FORMS[form], [WALLS[wall]], N))


def test_order_four_and_a_rate_under_an_operator():
    clamped = [(1,), (0, 1)]
    plan = model("dt(q) + nu*lap(lap(q)) - c*Z*dy(q) = 0", "q = 0", "dy(q) = 0", nu=NU, c=C).simulate(
        20, scheme="RK222", dt=1e-3).plan
    same(rates(plan), *oracle(lambda D, X, one: -NU * D @ D @ D @ D + C * X @ D, clamped, 20))
    plan = model("dt(lap(q)) - nu*lap(lap(q)) - c*Z*dy(lap(q)) = 0", "q = 0", "dy(q) = 0", x=True, nu=NU, c=C).simulate(
        (8, 20), scheme="RK222", dt=1e-3).plan

    def lap1(D, one):
        return D @ D - one
    found, bound = oracle(lambda D, X, one: -(NU * lap1(D, one) + C * X @ D) @ lap1(D, one), clamped, 20,
                          mass=lambda D, X, one: -lap1(D, one))
    k1 = rates(plan, plan.groups[1])                             # cos and sin: each rate twice
    same(k1, np.concatenate([found, found]), bound)


@pytest.mark.parametrize("N", [8, 16, 33])
def test_only_the_condition_has_a_coefficient(N):
    """Constant equations of order two and four: the condition reads its product whole."""
    plan = model("dt(q) + nu*lap(lap(q)) = 0", "q = 0", "(1 + Z**2)*dy(q) = 0", nu=NU).simulate(
        N, scheme="RK222", dt=1e-3).plan
    same(rates(plan), *oracle(lambda D, X, one: -NU * D @ D @ D @ D, [(1,), (0, 1)], N))
    plan = model("dt(q) - nu*lap(q) = 0", "(1 + Z**2)*dy(q) = 0", nu=NU).simulate(N, scheme="RK222", dt=1e-3).plan
    same(rates(plan), *oracle(lambda D, X, one: NU * D @ D, [(0, 1)], N))


def test_a_parameter_through_zero():
    """The choice is read from the equation: no jump of the matrices at c = 0."""
    L = {}
    for c in (0.0, 1e-9):
        plan = model("dt(q) - nu*lap(q) - c*Z*dy(q) = 0", "dy(q) = 0", nu=NU, c=c).simulate(24, scheme="RK222", dt=1e-3).plan
        L[c] = plan.matrices().L.toarray()
    assert np.abs(L[0.0] - L[1e-9]).max() < 1e-6


def problem(terms, lam=0):
    cs = CartesianCoordinates("y")
    y = cs["y"]
    b = Laguerre(y, 16, start=0.0, scale=SCALE, dealias=1)
    D = Domain(cs, [b])
    q, z, t = Field("q", D), Field("z", D), Field("t", D.without(y))
    pb = IVP([q, t])
    pb.add_equation((dt(q) - NU * lap(q) + terms(q, z, y) + lift(t, b, -1, lam=lam), 0))
    pb.add_equation((interp(q, y, 0.0), 0))
    return pb, z


def test_the_column_of_a_tau():
    """Value 0: the sum of the N functions, that is L^(1)_15, two coefficients in L^(2)."""
    pb, _ = problem(lambda q, z, y: 2.0 * diff(q, y))
    column = discretize(pb).matrices().L.toarray()[:16, -1]
    np.testing.assert_array_equal(np.flatnonzero(column), [14, 15])


@pytest.mark.parametrize("a", [0.1, 1.0, 10.0])
def test_a_condition_that_makes_the_solution_grow(a):
    """q + a*dy(q) = 0 has the mode exp(-y/a), of rate nu/a^2: never overestimated."""
    for N in (12, 24, 48):
        plan = model("dt(q) - nu*lap(q) = 0", "q + a*dy(q) = 0", nu=NU, a=a).simulate(N, scheme="RK222", dt=1e-3).plan
        assert rates(plan).real.max() < NU / a**2 * (1 + 1e-9)


def test_wave_equation_with_two_unknowns():
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=SCALE)))
    m.scalar("q")
    m.scalar("p")
    m.equations("dt(q) - p = 0", "dt(p) - lap(q) = 0")
    m.at("wall", "q = 0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        plan = m.simulate(20, scheme="RK222", dt=1e-3).plan
    found = np.sort(rates(plan).imag)
    want = np.sqrt(-np.sort(oracle(lambda D, X, one: D @ D, [(1,)], 20)[0].real)[::-1])
    np.testing.assert_allclose(found[-19:], np.sort(want), rtol=1e-6)
    assert abs(rates(plan).real).max() < 1e-6


@pytest.mark.parametrize("drift, wall", [("- c1*dy(Y*q)", "(1 + Y**2)*dy(q) = 0"), ("- c1*Y*dy(q)", "q = 0")])
def test_an_equation_of_second_order_written_as_two(drift, wall):
    """The tau is in w = lap(q), the rate in the other equation: KeyError before, now the rates of the one equation."""
    found = []
    for equations in ([f"dt(q) - nu*w - c0*dx(q) {drift} = 0", "w - lap(q) = 0"], [f"dt(q) - nu*lap(q) - c0*dx(q) {drift} = 0"]):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.half_line(0.0, scale=0.5)), nu=0.3, c0=-0.015, c1=0.6)
        for name in ("q", "w")[:len(equations)]:
            m.scalar(name)
        m.given(Y=lambda y: y)
        m.equations(*equations)
        m.at("wall", wall)
        plan = m.simulate((8, 16), scheme="SBDF2", dt=1e-3).plan
        found.append([np.sort(rates(plan, g).real)[-10:] for g in plan.groups[1:3]])
    for a, b in zip(*found, strict=True):
        assert np.abs(a - b).max() < 1e-6 * np.abs(b).max()


SPLIT = {
    "laplacian": ["dt(q) - (0.1 + Y**2)*w - 12*dy(q) = 0", "w - lap(q) = 0"],
    "twice": ["dt(q) - (0.1 + Y**2)*w - 12*dy(q) = 0", "2*w - 2*lap(q) = 0"],
    "product": ["dt(q) - w - 12*dy(q) = 0", "w - (0.1 + Y**2)*lap(q) = 0"],
    "whole rate": ["dt(q) - w = 0", "w - (0.1 + Y**2)*lap(q) - 12*dy(q) = 0"],
    "three": ["dt(q) - (0.1 + Y**2)*r - 12*dy(q) = 0", "r - w = 0", "w - lap(q) = 0"],
}


@pytest.mark.parametrize("wall", ["q = 0", "dy(q) = 0", "q - 0.3*dy(q) = 0"])
@pytest.mark.parametrize("form", SPLIT)
def test_a_product_with_the_second_unknown(form, wall):
    """The tau of w = lap(q), multiplied by mu in the rate, had growing modes: 35 at N = 16 with q = 0."""
    found = []
    for equations in (SPLIT[form], ["dt(q) - (0.1 + Y**2)*lap(q) - 12*dy(q) = 0"]):
        m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
        for name in "qwr"[:len(equations)]:
            m.scalar(name)
        m.given(Y=lambda y: y)
        m.equations(*equations)
        m.at("wall", wall)
        found.append(np.sort(rates(m.simulate(16, scheme="RK222", dt=1e-3).plan).real))
    assert found[1][-1] < 0
    np.testing.assert_allclose(*found, rtol=1e-6)


def two_unknowns(form, N=16, mu=lambda z: 0.1 + z * z, p=-12.0):
    """The same in the expert layer, each tau placed by hand in the equation of the second unknown."""
    cs = CartesianCoordinates("y")
    y = cs["y"]
    b = Laguerre(y, N, start=0.0, scale=SCALE, dealias=1)
    D = Domain(cs, [b])
    q, w, z, t1, t2 = Field("q", D), Field("w", D), Field("z", D), Field("t1", D.without(y)), Field("t2", D.without(y))
    a, b1, b2 = mu(z), lift(t1, b, -1), lift(t2, b, -2)
    walls = [interp(a * diff(q, y), y, 0.0) if "no flux" in form else interp(q, y, 0.0)]
    if form.startswith("gradient"):
        rest = dt(q) - p * diff(q, y)
        eqs = [rest - a * diff(w, y), w - diff(q, y) + b1] if "two" in form else [rest - a * diff(diff(q, y), y) + b1]
    elif form.startswith("flux"):
        rest = dt(q) - p * diff(q, y)
        eqs = [rest - diff(w, y), w - a * diff(q, y) + b1] if "two" in form else [rest - diff(a * diff(q, y), y) + b1]
    else:                                                                # w = lap(q), q = dy(q) = 0
        walls.append(interp(diff(q, y), y, 0.0))
        eqs = {"streamfunction, two": [dt(w) - lap(w) + b1, w - lap(q) + b2],
               "streamfunction, two, both taus together": [dt(w) - lap(w), w - lap(q) + b1 + b2],
               "streamfunction": [dt(lap(q)) - lap(lap(q)) + b1 + b2]}[form]
    pb = IVP([q] + [w] * (len(eqs) - 1) + [t1, t2][:len(walls)])
    for e in eqs + walls:
        pb.add_equation((e, 0))
    has = any(z in e.lhs.free_fields() for e in pb.equations)
    return discretize(pb, ncc={z: lambda y: y} if has else None)


@pytest.mark.parametrize("form, one", [("gradient, two", "gradient"), ("flux, two", "flux"),
                                       ("streamfunction, two", "streamfunction"),
                                       ("streamfunction, two, both taus together", "streamfunction")])
def test_a_first_derivative_or_a_vorticity_as_second_unknown(form, one):
    """Rates before: 83 (gradient), 4.1 (flux), 1 (streamfunction), all false."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        plan = two_unknowns(form)
        found, want = (np.sort(rates(p).real) for p in (plan, two_unknowns(one)))
    assert want[-1] < 0
    np.testing.assert_allclose(found, want, rtol=1e-6)
    assert "its taus act in the equation of the rate" in plan.explain()


def test_a_flux_cut_at_the_wall_is_warned():
    """w = mu*dy(q) holds N functions of a longer product: with no flux at the wall, rates +0.45 for -0.04 in one equation."""
    with pytest.warns(CorrectnessWarning, match="Write the two equations as one"):
        two = two_unknowns("flux, two, no flux", N=24, p=-1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        one = two_unknowns("flux, no flux", N=24, p=-1.0)
        constant = two_unknowns("flux, two, no flux", N=24, mu=lambda z: 1.0, p=0.0)
    assert rates(one).real.max() < 0 < rates(two).real.max()
    assert rates(constant).real.max() < 1e-9


@pytest.mark.parametrize("fourier", [RealFourier, ComplexFourier])
@pytest.mark.parametrize("slip", [False, True], ids=["no slip", "free slip"])
def test_incompressible_flow_in_a_shear(slip, fourier):
    """U = y: the energy of a perturbation grows at 1/2 at most, whatever the viscosity."""
    cs = CartesianCoordinates("x", "y")
    x, y = cs["x"], cs["y"]
    for N in (16, 33):
        bx, by = fourier(x, 8, (0, 2 * np.pi), dealias=1), Laguerre(y, N, start=0.0, scale=SCALE, dealias=1)
        D = Domain(cs, [bx, by])
        u, p, Y, t = VectorField("u", D), Field("p", D), Field("Y", Domain(cs, [by])), VectorField("t", D.without(y))
        ex, v = unit_vector(x), dot(u, unit_vector(y))
        pb = IVP([u, p, t])
        pb.add_equation((dt(u) - 0.05 * lap(u) + grad(p) + Y * diff(u, x) + v * ex + lift(t, by, -1), 0))
        pb.add_equation((div(u), 0))
        if slip:
            pb.add_equation((interp(v, y, 0.0), 0))
            pb.add_equation((interp(diff(dot(u, ex), y) + diff(v, x), y, 0.0), 0))
        else:
            pb.add_equation((interp(u, y, 0.0), 0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", CorrectnessWarning)
            plan = discretize(pb, ncc={Y: lambda x, y: y})
        for g in plan.groups[1:3]:
            assert rates(plan, g).real.max() < 0.5


SERIES = {"half line, exp(-y)": (cn.half_line(0.0, scale=0.5), 64, lambda y: 1 + np.exp(-y)),
          "half line, slow": (cn.half_line(0.0, scale=0.5), 32, lambda y: 1 + np.exp(-0.02 * y)),
          "line, exp(-x^2/10)": (cn.line(scale=1.0), 64, lambda y: 1 + np.exp(-0.1 * y**2))}
POLYNOMIALS = {"square": lambda y: 1 + y**2, "sixth": lambda y: 1 + y**6 - 3 * y, "small top": lambda y: 1 + 1e-6 * y**8,
               "zero inside": lambda y: (y - 2)**3, "large constant": lambda y: 1e6 + y**2, "constant": lambda y: 3 + 0 * y}


def diffusion(axis, mu, N):
    m = cn.Model(cn.Box(y=axis))
    m.scalar("q")
    m.given(mu=mu)
    m.equations("dt(q) - div(mu*grad(q)) = 0")
    if hasattr(axis, "start"):
        m.at("wall", "q = 0")
    return m.simulate(N, scheme="RK222", dt=1e-3).plan.matrices()


@pytest.mark.parametrize("name", SERIES)
def test_a_series_is_not_a_polynomial(name):
    axis, N, mu = SERIES[name]
    with pytest.raises(DiscretizationError, match="not a polynomial"):
        diffusion(axis, mu, N)


@pytest.mark.parametrize("axis", ["half line", "line"])
@pytest.mark.parametrize("name", POLYNOMIALS)
def test_polynomials_are_accepted(name, axis):
    for N in (24, 65, 128):
        diffusion(cn.half_line(0.0, scale=0.5) if axis == "half line" else cn.line(scale=1.0), POLYNOMIALS[name], N)


@pytest.mark.parametrize("axis", ["half line", "line"])
@pytest.mark.parametrize("start", [1e3, 1e6, -1e6])
def test_a_polynomial_far_from_zero_is_accepted(start, axis):
    """y - start is right to the rounding of y; 1 + exp(-(y - start)) stays refused there."""
    ax = cn.half_line(start, scale=0.25) if axis == "half line" else cn.line(start, scale=0.5)
    for N in (24, 48):
        diffusion(ax, lambda y: 1 + (y - start), N)
        if start == 1e3:
            diffusion(ax, lambda y: 1 + (y - start)**2, N)
    with pytest.raises(DiscretizationError, match="not a polynomial"):
        diffusion(ax, lambda y: 1 + np.exp(-np.abs(y - start)), 48)


def test_a_chosen_level_is_kept_and_warned():
    pb, z = problem(lambda q, z, y: -C * z * diff(q, y), lam=1)
    with pytest.warns(CorrectnessWarning, match="chooses the level"):
        discretize(pb, ncc={z: lambda y: y})
    pb, z = problem(lambda q, z, y: -C * z * diff(q, y))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        discretize(pb, ncc={z: lambda y: y})


def degenerate(form, N=32, wall="q = 0", **given):
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
    m.scalar("q")
    if "Y" in form:
        given["Y"] = lambda y: y
    m.given(**given)
    m.equations(form)
    m.at("wall", wall)
    return m


@pytest.mark.parametrize("form", ["dt(q) - div(Y*grad(q)) = 0", "dt(q) - Y*lap(q) - 1.5*dy(q) = 0"])
def test_a_value_where_no_value_holds_is_refused(form):
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        degenerate(form).simulate(32, scheme="RK222", dt=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        plan = degenerate(form, wall="dy(q) = 0").simulate(32, scheme="RK222", dt=1e-3).plan
    assert plan._walls_not_read == []
    assert rates(plan).real.max() < 0


@pytest.mark.parametrize("rate, definition", [
    ("dt(q) - Y*w - 1.5*dy(q) = 0", "w - lap(q) = 0"), ("dt(q) - w - 1.5*dy(q) = 0", "2*w - 2*Y*lap(q) = 0"),
    ("dt(q) - w = 0", "w - Y*lap(q) - 1.5*dy(q) = 0")])
def test_the_same_with_a_second_unknown(rate, definition):
    """Refused in one equation and silent in two before: the check reads through the definition of w."""
    def two(p, wall="q = 0"):
        m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
        m.scalar("q")
        m.scalar("w")
        m.given(Y=lambda y: y)
        m.equations(rate.replace("1.5", p), definition.replace("1.5", p))
        m.at("wall", wall)
        return m.simulate(32, scheme="RK222", dt=1e-3)

    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        two("1.5")
    with pytest.warns(CorrectnessWarning, match="falls only like"):
        two("0.6")
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        assert two("(-0.5)").plan._walls_not_read == []


def test_a_diffusion_that_vanishes_like_the_square():
    """The equation gives the value at the wall: said, and nothing grows faster than the bound 3/4."""
    with pytest.warns(CorrectnessWarning, match="the equation itself gives the value"):
        plan = degenerate("dt(q) - Y**2*lap(q) = 0").simulate(32, scheme="RK222", dt=1e-3).plan
    assert rates(plan).real.max() < 0.75


@pytest.mark.parametrize("p", [0.0, 0.2, 0.6, 0.9])
def test_a_value_reached_slowly(p):
    """-y q'' - p q' + q = f, q = y^(1 - p) exp(-y): the size of the error is announced."""
    def f(y):
        return (2 * (1 - p) - y + p + 1) * y**(1 - p) * np.exp(-y)

    m = degenerate(f"-Y*lap(q) - {p}*dy(q) + q = f", f=f)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = m.solve(32)
    y = np.ravel(s.coordinate("y"))
    error = np.abs(np.ravel(s.grid("q")) - y**(1 - p) * np.exp(-y)).max() / 0.4
    said = [x for x in w if "falls only like" in str(x.message)]
    if p == 0:
        assert not said and error < 1e-10
    else:
        assert said and error < 2 * 32**(p - 1)


@pytest.mark.parametrize("form", [["dt(q) - (0.1 + Y**2)*lap(q) + 12*dy(q) = 0"], ["dt(q) - (0.1 + Y**2)*w + 12*dy(q) = 0", "w - lap(q) = 0"],
                                  ["dt(z) - (0.1 + Y**2)*w + 12*dy(q) = 0", "w - lap(q) = 0", "z - q = 0"]])
@pytest.mark.parametrize("wall", ["dy(q) = 0", "q - 0.3*dy(q) = 0"])
def test_a_growing_mode_where_the_value_is_free_is_said(form, wall):
    """No solution grows (maximum principle), the discrete problem does: the warning gives its rate. Silent before."""
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
    for name in ("q", *(n for n in "wz" if any(f"{n} - " in e for e in form))):
        m.scalar(name)
    m.given(Y=lambda y: y)
    m.equations(*form)
    m.at("wall", wall)
    with pytest.warns(CorrectnessWarning, match="no solution grows faster than 0") as said:
        plan = m.simulate(32, scheme="RK222", dt=1e-3).plan
    rate = rates(plan).real.max()
    assert rate > 0.05
    assert any(f"at the rate {rate:.3g}," in str(w.message) for w in said)


@pytest.mark.parametrize("form", ["dt(q) - lap(q) = 0", "dt(q) - lap(q) - 0.5*dy(q) = 0", "dt(q) - div((1 + Y**2)*grad(q)) = 0",
                                  "dt(q) - (1 + Y)*lap(q) - 0.7*q = 0", "dt(q) - lap(q) - 12*dy(q) = 0", "(1 + Y)*dt(q) - lap(q) = 0"])
@pytest.mark.parametrize("wall", ["dy(q) = 0", "q - 0.3*dy(q) = 0"])
def test_nothing_is_said_where_nothing_grows(form, wall):
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        plan = degenerate(form, wall=wall).simulate(32, scheme="RK222", dt=1e-3).plan
    assert plan._walls_not_read == []
    assert rates(plan).real.max() < (0.7 if "0.7" in form else 0) + 1e-9


@pytest.mark.parametrize(("form", "N", "grows"), [
    (["dt(q) - (1 + Y**2)*w = 0", "w - (1 + Y)*lap(q) = 0"], 32, False),
    (["dt(q) - (1 + Y**2)*(1 + Y)*lap(q) = 0"], 32, True),
    (["dt(q) - lap(q) - (1 + Y**2)*w + 12*dy(q) = 0", "w - (1 + Y)*dy(q) = 0"], 64, True),
    (["dt(q) - lap(q) - (1 + Y**2)*(1 + Y)*dy(q) + 12*dy(q) = 0"], 64, False)])
def test_the_growth_said_is_that_of_the_equations_as_written(form, N, grows):
    """A product cut at N functions between two coefficients has other rates than the product itself. Judged on one equation,
    the first said a growth that was not there and the third said nothing."""
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
    for name in "qw"[:len(form)]:
        m.scalar(name)
    m.given(Y=lambda y: y)
    m.equations(*form)
    m.at("wall", "dy(q) = 0")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        plan = m.simulate(N, scheme="RK222", dt=1e-3).plan
    rate, said = rates(plan).real.max(), [str(x.message) for x in w if "grows at the rate" in str(x.message)]
    assert plan._walls_not_read == []
    assert (rate > 1e-3) == grows == bool(said)
    if grows:
        assert f"at the rate {rate:.3g}," in said[0]


def test_a_rate_of_zero_is_not_a_growth():
    """q = y does not change: its rate, 2e-11 by rounding, was said to grow."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*grows at the rate", category=CorrectnessWarning)
        assert degenerate("dt(q) - Y**2*lap(q) = 0").simulate(64, scheme="RK222", dt=1e-3).plan._walls_not_read == []


def test_a_flow_that_grows_away_from_the_wall_is_said_with_its_cause():
    """The value is imposed: the growth is that of the far end. Against the closed form a run is wrong 100 times over at t = 6."""
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=2.0)))
    m.scalar("q")
    m.given(Y=lambda y: y)
    m.equations("dt(q) - lap(q) + Y*dy(q) = 0")
    m.at("wall", "q = 0")
    with pytest.warns(CorrectnessWarning, match="grows at the rate") as said:
        plan = m.simulate(24, scheme="RK222", dt=1e-3).plan
    assert 0.3 < rates(plan).real.max() < 0.5
    text = next(str(w.message) for w in said if "grows at the rate" in str(w.message))
    assert "carries the solution past the last functions" in text and "leaves the value free" not in text


def damped(form, wall="dy(q) = 0"):
    """(largest rate, what is said of it) of a model with damping, N = 32. The matrices hold it on either side of the equation."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        plan = degenerate(form, wall=wall).simulate(32, scheme="RK222", dt=1e-3).plan
    return rates(plan).real.max(), [str(x.message) for x in w if "has a mode that" in str(x.message)]


@pytest.mark.parametrize("form", ["dt(q) - lap(q) + 5*q = 0", "dt(q) - lap(q) - 12*dy(q) + 0.3*q = 0", "dt(q) - lap(q) = -5*q"])
def test_a_damped_model_that_decays_as_it_must_is_silent(form):
    rate, said = damped(form)
    assert rate < -0.29 and not said


@pytest.mark.parametrize("form", ["dt(q) - lap(q) + 12*dy(q) + 5*q = 0", "dt(q) - lap(q) + 12*dy(q) = -5*q"])
def test_a_damped_model_that_decays_too_slowly_is_not_said_to_grow(form):
    """Every solution decays at least at the rate 5, the discrete mode at 4.31: a run is not lost."""
    rate, (said,) = damped(form)
    assert -4.4 < rate < -4.2
    assert f"decays only at the rate {-rate:.3g}, where every solution decays at least at the rate 5." in said
    assert "grows at" not in said and "lost" not in said


def test_a_damped_model_that_grows_is_said_with_the_time_of_its_rate():
    rate, (said,) = damped("dt(q) - lap(q) + 12*dy(q) + 0.3*q = 0")
    assert 0.3 < rate < 0.5
    assert f"grows at the rate {rate:.3g}, where every solution decays at least at the rate 0.3. It becomes ten times larger in a time " in said
    assert f"in a time {np.log(10) / rate:.2g}:" in said


@pytest.mark.parametrize("number", ["integ(q)", "q(y=0)"])
def test_an_integral_or_a_trace_of_the_unknown_is_left_out_and_noted(number):
    """It can stand in an explicit term only: an implicit one is a constant along y, which no half line can hold."""
    form, given = "dt(q) - lap(q) + 12*dy(q)", {"wall": "dy(q) = 0", "F": lambda y: np.exp(-y)}
    plan = degenerate(f"{form} = -explicit(F*{number})", **given).simulate(16, scheme="RK222", dt=1e-3).plan
    assert plan._walls_not_read == [] and "integral or a trace" in plan._growth_not_judged[0]
    with pytest.raises(DiscretizationError, match="a constant along y is not representable"):
        degenerate(f"{form} + F*{number} = 0", **given).simulate(16, scheme="RK222", dt=1e-3)


def test_a_slow_growth_is_said_with_its_time():
    """A slow flow off the wall with the slope given: rate 1.6e-3 at N = 32, seen only in a long run."""
    with pytest.warns(CorrectnessWarning, match="ten times larger in a time") as said:
        plan = degenerate("dt(q) - lap(q) + 0.5*dy(q) = 0", wall="dy(q) = 0").simulate(32, scheme="RK222", dt=1e-3).plan
    rate = rates(plan).real.max()
    assert 1e-3 < rate < 3e-3
    assert any(f"in a time {np.log(10) / rate:.2g}:" in str(w.message) for w in said)


def test_an_elliptic_equation_with_a_source_that_evolves_keeps_its_tau():
    """T = exp(-t - 3 y): the tau of phi went into the equation of T, error 8e-5."""
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
    m.scalar("phi")
    m.scalar("T")
    m.equations("phi - lap(phi) - T = 0", "dt(T) + T = 0")
    m.at("wall", "phi = 0")
    sim = m.simulate(16, scheme="RK222", dt=1e-3).initial(T=lambda y: np.exp(-3 * y), check=False)
    sim.run(steps=1000)
    y = np.ravel(sim.coordinate("y"))
    assert np.abs(np.ravel(sim.grid("T")) - np.exp(-1 - 3 * y)).max() < 2e-7


def test_a_definition_with_a_given_factor_is_warned():
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
    m.scalar("q")
    m.scalar("w")
    m.given(Y=lambda y: y)
    m.equations("dt(q) - (0.1 + Y**2)*w = 0", "(1 + Y)*w - (1 + Y)*lap(q) = 0")
    m.at("wall", "q = 0")
    with pytest.warns(CorrectnessWarning, match="with a given factor") as said:
        m.simulate(16, scheme="RK222", dt=1e-3)
    assert not any("grows at the rate" in str(w.message) for w in said)     # its taus are not those that the check reads
