"""integ() on every geometry, against integrals of polynomials done by hand, and given vectors without theta.

The integral is read as an unknown (w = integ(q)), imposed (integ(q) = 5) and used as a term of an equation: steady,
marched in both halves of the scheme, and in an eigenvalue problem. The references are closed forms, or a collocation
in r written here for the rates."""
import warnings

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

import conatus as cn
import conatus.expert as C
from conatus.discretize import discretize
from conatus.errors import DiscretizationError, InputTypeError

RI, RO, TWO_PI = 0.5, 1.5, 2 * np.pi
ROUND = ("sphere", "shell", "ball")
TUBES = ("pipe", "tube")
GEOMETRIES = ("box", "disk", "annulus", *TUBES, *ROUND)


def domain(geo):
    def f(coord, n=8):
        return C.RealFourier(coord, n, (0, TWO_PI), dealias=1.5)
    if geo == "box":
        s = C.CartesianCoordinates("x", "z")
        return C.Domain(s, [f(s["x"]), C.Chebyshev(s["z"], 12, (RI, RO), dealias=1.5)])
    if geo in ("disk", "annulus", *TUBES):
        s = C.PolarCoordinates("phi", "r") if geo not in TUBES else C.CylindricalCoordinates("phi", "r", "z")
        r = (C.DiskBasis(s["r"], 12, 1.0, dealias=1.5) if geo in ("disk", "pipe")
             else C.AnnulusBasis(s["r"], 12, (RI, RO), dealias=1.5))
        along = [C.ComplexFourier(s["z"], 4, (0, TWO_PI), dealias=1.5)] if geo in TUBES else []
        return C.Domain(s, [f(s["phi"]), r, *along])
    if geo == "sphere":
        s = C.S2Coordinates("phi", "theta")
        return C.Domain(s, [f(s["phi"]), C.SphereBasis(s["theta"], 6, radius=1.5, dealias=1.5)])
    s = C.SphericalCoordinates("phi", "theta", "r")
    r = C.BallBasis(s["r"], 12, 1.0, dealias=1.5) if geo == "ball" else C.ShellBasis(s["r"], 12, (RI, RO), dealias=1.5)
    return C.Domain(s, [f(s["phi"]), C.SphereBasis(s["theta"], 6, dealias=1.5), r])


def moment(geo, p, square):
    """Integral over the domain of s^p, times (c/s)^2 when ``square``: s the distance to the centre (or to the axis;
    z in the box) and c one Cartesian coordinate across it."""
    if geo == "sphere":
        return 4 * np.pi * 1.5 ** (p + 2) / (3 if square else 1)
    a, b = (0.0, 1.0) if geo in ("disk", "pipe", "ball") else (RI, RO)
    dim = {"box": 1, "shell": 3, "ball": 3}.get(geo, 2)
    angles = {1: TWO_PI, 2: np.pi if square else TWO_PI, 3: 4 * np.pi / (3 if square else 1)}[dim]
    return angles * (TWO_PI if geo in TUBES else 1) * (b ** (p + dim) - a ** (p + dim)) / (p + dim)


def field(geo):
    """1 + c^2 + a function whose integral is zero, and 1 + s^2, as data of the library."""
    if geo == "box":
        return (lambda x, z: 1 + z**2 + np.sin(x) * z), (lambda x, z: 1 + z**2)
    if geo == "sphere":
        return (lambda P, th: 1 + (1.5 * np.cos(th)) ** 2 + np.sin(th) * np.cos(P)), None
    if geo in ("shell", "ball"):
        return (lambda P, th, r: 1 + (r * np.cos(th)) ** 2 + r * np.sin(th) * np.cos(P)), (lambda P, th, r: 1 + r**2)
    return (lambda P, r, *z: 1 + (r * np.cos(P)) ** 2 + r * np.sin(P)), (lambda P, r, *z: 1 + r**2)


def solved(equations, unknowns, data, ncc=None):
    pb = C.LBVP(unknowns)
    for eq in equations:
        pb.add_equation(eq)
    return discretize(pb, ncc=ncc or {}).solve(data)


def number(values):
    v = np.real(np.asarray(values)).ravel()
    assert np.ptp(v) <= 1e-9 * abs(v).max()
    return v[0]


@pytest.mark.parametrize("geo", GEOMETRIES)
def test_the_integral_of_a_polynomial(geo):
    D = domain(geo)
    P = C.Domain(D.coordsys, [])
    q, g, w = C.Field("q", D), C.Field("g", D), C.Field("w", P)
    f, a = field(geo)
    sol = solved([(q, g), (w - C.integ(q), 0)], [q, w], {g: f})
    assert number(sol.grid("w")) == pytest.approx(moment(geo, 0, False) + moment(geo, 2, True), rel=1e-11)
    if a is None:
        return
    ca = C.Field("a", C.Domain(D.coordsys, [b for b in D.bases if b.coord.name == ("z" if geo == "box" else "r")]))
    sol = solved([(q, g), (w - C.integ(ca * q), 0)], [q, w], {g: f}, {ca: a})
    want = moment(geo, 0, False) + moment(geo, 2, True) + moment(geo, 2, False) + moment(geo, 4, True)
    assert number(sol.grid("w")) == pytest.approx(want, rel=1e-11)


@pytest.mark.parametrize("geo", GEOMETRIES)
def test_an_imposed_integral(geo):
    """q constant with integ(q) = 5; and the integral of one unknown in the bulk equation of another."""
    D = domain(geo)
    q, w = C.Field("q", D), C.Field("w", C.Domain(D.coordsys, []))
    assert number(solved([(q + w, 0), (C.integ(q), 5)], [q, w], {}).grid("q")) == pytest.approx(5 / moment(geo, 0, False), rel=1e-11)
    q2, g = C.Field("q2", D), C.Field("g", D)
    sol = solved([(q, g), (q2 - C.integ(q), 0)], [q, q2], {g: field(geo)[0]})
    assert number(sol.grid("q2")) == pytest.approx(moment(geo, 0, False) + moment(geo, 2, True), rel=1e-11)


@pytest.mark.parametrize("geo", ["disk", "annulus", "sphere", "shell"])
def test_the_integral_of_what_vanishes_is_zero(geo):
    """The flow is zero: the product has no term left. It ended in KeyError: ()."""
    D = domain(geo)
    q, g, w = C.Field("q", D), C.Field("g", D), C.Field("w", C.Domain(D.coordsys, []))
    V = C.VectorField("V", C.Domain(D.coordsys, [b for b in D.bases if b.coord.name == ("theta" if geo == "sphere" else "r")]))
    n = 3 if geo == "shell" else 2
    sol = solved([(q, g), (w - C.integ(C.dot(V, C.grad(q))), 0)], [q, w], {g: field(geo)[0]},
                 {V: lambda *x: np.zeros((n, *np.broadcast_shapes(*map(np.shape, x))))})
    assert np.abs(sol.grid("w")).max() == 0


# ----------------------------------------------------------------------------------------------
# a term of an equation, as a user writes it: nu*lap(q) + 1 - integ(q) = 0, q = 0 at the walls
# ----------------------------------------------------------------------------------------------

NU = 0.3
BOXES = {"box": (lambda: cn.Box(x=cn.periodic(TWO_PI), z=cn.walls(RI, RO)), (4, 16)), "disk": (lambda: cn.Disk(1.0), (4, 16)),
         "annulus": (lambda: cn.Annulus(RI, RO), (4, 24)), "pipe": (lambda: cn.Pipe(1.0, TWO_PI), (4, 16, 4)),
         "shell": (lambda: cn.Shell(RI, RO), (4, 4, 20)), "ball": (lambda: cn.Ball(1.0), (4, 4, 16))}


def alone(geo):
    """(q0, its integral): nu*lap(q0) = -1, q0 = 0 at the walls."""
    x, w = np.polynomial.legendre.leggauss(40)
    if geo in ("disk", "pipe", "ball"):
        d, a, b = (3 if geo == "ball" else 2), 0.0, 1.0
        f = lambda s: (1 - s**2) / (2 * d * NU)                                      # noqa: E731
    else:
        d, a, b = {"box": 1, "annulus": 2, "shell": 3}[geo], RI, RO
        other = {1: lambda s: s, 2: np.log, 3: lambda s: 1 / s}[d]
        c = np.linalg.solve([[1, other(a)], [1, other(b)]], [a * a / (2 * d * NU), b * b / (2 * d * NU)])
        f = lambda s: -s**2 / (2 * d * NU) + c[0] + c[1] * other(s)                  # noqa: E731
    s = (a + b) / 2 + (b - a) / 2 * x
    angles = {1: TWO_PI, 2: TWO_PI, 3: 2 * TWO_PI}[d] * (TWO_PI if geo == "pipe" else 1)
    return f, angles * (b - a) / 2 * (w * s ** (d - 1) * f(s)).sum()


HOW = {"steady": "nu*lap(q) - integ(q) = -1", "term on the right": "dt(q) = nu*lap(q) + 1 - integ(q)",
       "term on the left": "dt(q) - nu*lap(q) + integ(q) = 1"}


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("geo", BOXES)
def test_a_term_in_the_integral(geo, how):
    f, whole = alone(geo)
    make, N = BOXES[geo]
    m = cn.Model(make(), nu=NU)
    m.scalar("q")
    m.equations(HOW[how])
    m.at("wall" if geo in ("disk", "pipe", "ball") else "walls", q=0)
    if how == "steady":
        q = m.solve(N).grid("q")
    else:
        sim = m.simulate(N, scheme="RK443", dt=0.02)
        sim.run(steps=700)                                                       # slowest rate 1.7: exp(-24)
        q = sim.grid("q")
    axis = 1 if geo in ("box", "disk", "annulus", "pipe") else 2
    q = np.moveaxis(np.real(np.asarray(q)), axis, 0)
    t = np.cos(np.pi * (np.arange(N[axis]) + 0.5) / N[axis])
    if geo in ("disk", "pipe", "ball"):                                          # the nodes, from the model marched for one step
        s = cn.Model(make(), nu=NU)
        s.scalar("q")
        s.equations("dt(q) - nu*lap(q) = 0")
        s.at("wall", q=0)
        nodes = s.simulate(N, scheme="RK443", dt=0.02).coordinate("r")
    else:
        nodes = np.sort((RI + RO) / 2 + (RO - RI) / 2 * t)
    want = f(nodes) / (1 + whole)
    got = q.reshape(len(nodes), -1)
    err = min(np.abs(got - w[:, None]).max() for w in (want, want[::-1]))
    assert err < 1e-8 * want.max()


@pytest.mark.parametrize("how", HOW)
def test_a_term_in_the_integral_on_a_sphere(how):
    """nu*lap(q) - q - integ(q) + 1 + cos(theta) = 0: the mean is 1 / (1 + 4 pi), the rest cos(theta) / (1 + 2 nu)."""
    m = cn.Model(cn.Sphere(1.0), nu=NU)
    m.scalar("q")
    m.given(h=lambda theta: 1 + np.cos(theta))
    m.equations({"steady": "nu*lap(q) - q - integ(q) = -h", "term on the right": "dt(q) = nu*lap(q) - q + h - integ(q)",
                 "term on the left": "dt(q) - nu*lap(q) + q + integ(q) = h"}[how])
    if how == "steady":
        q = m.solve((8, 8)).grid("q")
    else:
        sim = m.simulate((8, 8), scheme="RK443", dt=0.02)
        sim.run(steps=1200)
        q = sim.grid("q")
    x = np.polynomial.legendre.leggauss(np.shape(q)[-1])[0]
    want = 1 / (1 + 4 * np.pi) + x / (1 + 2 * NU)
    assert min(np.abs(q - v).max() for v in (want, want[::-1])) < 1e-9


@pytest.mark.parametrize("geo", ["shell", "ball"])
def test_the_rates_with_an_integral(geo):
    """s q = nu lap(q) - integ(q) at degree 0: with f = r q, s f = nu f'' - r int 4 pi r f dr."""
    a, b, M = (RI, RO, 40) if geo == "shell" else (0.0, 1.0, 40)
    t = np.cos(np.pi * np.arange(M + 1) / M)
    V = np.polynomial.chebyshev.chebvander(t, M)
    slope = np.linalg.solve(V.T, np.polynomial.chebyshev.chebval(t, np.polynomial.chebyshev.chebder(np.eye(M + 1)))).T * 2 / (b - a)
    weight = np.linalg.solve(V.T, [0 if n % 2 else 2 / (1 - n * n) for n in range(M + 1)]) * (b - a) / 2
    r = (a + b) / 2 + (b - a) / 2 * t
    A = (NU * slope @ slope - np.outer(r, 4 * np.pi * r * weight))[1:-1, 1:-1]
    want = np.sort(np.linalg.eigvals(A).real)[::-1][:2]
    m = cn.Model(BOXES[geo][0](), nu=NU)
    m.scalar("q")
    m.eigenvalue("s", growth="real")
    m.equations("s*q = nu*lap(q) - integ(q)")
    m.at("walls" if geo == "shell" else "wall", q=0)
    res = m.eigenvalues(N=(4, 4, 20), m=0, ell=0)
    assert np.sort(res.values.real)[::-1][:2] == pytest.approx(want, rel=1e-7)


# ----------------------------------------------------------------------------------------------
# given vectors and tensors without theta: a component along phi or theta was dropped
# ----------------------------------------------------------------------------------------------

def rotation(W, equation):
    m = cn.Model(cn.Shell(RI, RO), nu=NU)
    m.scalar("q")
    m.given(rank=1, W=W)
    if "s*" in equation:
        m.eigenvalue("s", growth="real")
    m.equations(equation)
    m.at("walls", q=0)
    return m


@pytest.mark.parametrize("vector", [lambda r: np.stack([2 * r, 0 * r, 0 * r]), lambda r: np.stack([0 * r, 1e-3 * r, r])])
def test_a_tangential_component_without_theta_is_refused(vector):
    with pytest.raises(DiscretizationError, match="do not depend on theta"):
        rotation(vector, "s*q = nu*lap(q) - W@grad(q)").eigenvalues(N=(4, 6, 16), m=1)
    with pytest.raises(DiscretizationError, match="do not depend on theta"):
        rotation(vector, "dt(q) - nu*lap(q) = -explicit(W@grad(q))").simulate((8, 6, 16), scheme="RK443", dt=0.01)


def test_the_writing_named_by_the_refusal():
    """A solid rotation of rate 2 adds -2i to the rates of order 1."""
    res = rotation(lambda theta, r: np.stack(np.broadcast_arrays(2 * r * np.sin(theta), 0 * r * theta, 0 * r)),
                   "s*q = nu*lap(q) - W@grad(q)").eigenvalues(N=(4, 6, 16), m=1)
    assert res.values[res.order()[0]].imag == pytest.approx(-2, abs=1e-9)


def poles(W, geo="shell"):
    """What is said about the poles when W is given."""
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        m = cn.Model(cn.Shell(RI, RO) if geo == "shell" else cn.Sphere(1.0), nu=NU)
        m.scalar("q")
        m.given(rank=1, W=W)
        m.equations("dt(q) - nu*lap(q) = -explicit(W@grad(q))")
        if geo == "shell":
            m.at("walls", q=0)
        sim = m.simulate((8, 6, 16) if geo == "shell" else (8, 6), scheme="RK443", dt=0.01)
        sim.run(steps=2)
    return [str(w.message) for w in heard if "at the poles" in str(w.message)]


def test_components_that_are_not_zero_at_the_poles_are_warned_once():
    assert len(poles(lambda theta, r: [r, 0, 0])) == 1
    assert len(poles(lambda theta, r: [0, r * np.cos(theta), 0])) == 1
    assert len(poles(lambda theta: [1 + 0 * theta, 0], "sphere")) == 1
    for regular in (lambda theta, r: [r * np.sin(theta), 0, r], lambda theta, r: [0, -np.sin(theta), np.cos(theta)],
                    lambda phi, theta, r: [-np.sin(phi), np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi)]):
        assert poles(regular) == []
    assert poles(lambda theta: [np.sin(theta), 0], "sphere") == []


def test_regular_vectors_that_are_not_exact_at_the_poles_are_not_warned():
    """Single precision (sin(pi) = -8.7e-8) and a cubic spline of a table that does not hold the poles."""
    t = (np.arange(64) + 0.5) * np.pi / 64
    table = CubicSpline(t, np.sin(t))
    assert abs(table(0.0)) > 1e-8                       # the case is not trivial
    assert poles(lambda theta, r: [r * np.sin(np.asarray(theta, dtype=np.float32)), 0, 0]) == []
    assert poles(lambda theta, r: [r * table(theta), 0, 0]) == []


def test_components_of_different_shapes():
    """[r*sin(theta), 0, 0]: a bare ValueError of NumPy."""
    text = "s*q = nu*lap(q) - W@grad(q)"
    short = rotation(lambda theta, r: [2 * r * np.sin(theta), 0, 0], text).eigenvalues(N=(4, 6, 16), m=1)
    assert short.values[short.order()[0]].imag == pytest.approx(-2, abs=1e-9)


def test_a_tensor_without_theta_is_judged_by_its_components():
    """e_phi e_phi needs theta; e_phi e_phi + e_theta e_theta is the same in every frame."""
    D = domain("shell")
    R = C.Domain(D.coordsys, [b for b in D.bases if b.coord.name == "r"])
    K, w, g = C.TensorField("K", R, 2), C.VectorField("w", D), C.Field("g", D)

    def tensor(both):
        def data(P, th, r):
            out = np.zeros((3, 3, *np.broadcast_shapes(np.shape(P), np.shape(th), np.shape(r))))
            out[0, 0] = r
            out[1, 1] = r * both
            return out
        return data
    pb = [(w, C.dot(K, C.grad(g)))]
    with pytest.raises(DiscretizationError, match="do not depend on theta"):
        solved(pb, [w], {g: field("shell")[0]}, {K: tensor(0)})
    got = solved(pb, [w], {g: lambda P, th, r: r * np.sin(th) * np.cos(P)}, {K: tensor(1)}).grid("w")
    assert np.abs(got[2]).max() < 1e-12
    assert np.abs(got[0]).max() > 0.5


def test_a_radial_flow_in_the_ball():
    """V = r^2 (x, y, z): right on the explicit side from r alone; in the matrices a refusal, not an error of NumPy."""
    D = domain("ball")
    V = C.VectorField("V", C.Domain(D.coordsys, [b for b in D.bases if b.coord.name == "r"]))
    q, g, w = C.Field("q", D), C.Field("g", D), C.Field("w", D)
    data = {V: lambda P, th, r: np.stack(np.broadcast_arrays(0 * P * th * r, 0 * r, r**3))}

    def f(P, th, r):
        return r**2 * np.cos(th) ** 2 + r * np.sin(th) * np.cos(P)

    def flow(P, th, r):                                    # V.grad(f), f = f2 + f1 of degrees 2 and 1 in (x, y, z)
        return r**2 * (2 * r**2 * np.cos(th) ** 2 + r * np.sin(th) * np.cos(P))
    pb = C.LBVP([w])
    pb.add_equation((w, C.dot(V, C.grad(g))))
    plan = discretize(pb, ncc=data)
    grid = np.meshgrid(*plan.space.grids(False), indexing="ij")
    assert np.abs(plan.solve({g: f}).grid("w") - flow(*grid)).max() < 1e-11
    with pytest.raises(DiscretizationError, match="spherically symmetric scalar"):
        solved([(q, g), (w - C.dot(V, C.grad(q)), 0)], [q, w], {g: f}, data)


def test_a_cross_product_on_a_sphere_is_a_typed_refusal():
    u = C.VectorField("u", domain("sphere"))
    with pytest.raises(InputTypeError, match="three components"):
        C.cross(u, u)
