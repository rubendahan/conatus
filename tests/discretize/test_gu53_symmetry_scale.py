"""0.5.3 (7B-8, U53RR-N6; D7): data are inside a symmetry subspace or not whatever the scale
of their equation. The check compared the dropped rows with 1e-12 max(1, max|b|): an equation times
1e6 was refused for the rounding of its transform, and asymmetric data of size 1e-13 were dropped in
silence. Oracle: the closed form of u'' - u = F."""
import warnings

import numpy as np
import pytest

import conatus as cn
import conatus.expert as C
from conatus.errors import CorrectnessWarning, InputTypeError, SymmetryError

PI = np.pi


def solve(c=1.0, a=1.0, bad=0.0, N=32):
    """c (u'' - u) = c F on (0, 1), sine series; F of size a, plus ``bad`` times an even function."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1, basis="sincos")))
    m.scalar("u")
    m.given(F=lambda z: a * (np.sin(PI * z) + 0.3 * np.sin(5 * PI * z) + bad * np.cos(2 * PI * z)))
    m.equations(f"{c!r}*(dz(dz(u)) - u) = {c!r}*F")
    m.at("walls", u=0)
    sol = m.solve(N)
    z = np.ravel(sol.coordinate("z"))
    ue = -np.sin(PI * z) / (PI**2 + 1) - 0.3 * np.sin(5 * PI * z) / (25 * PI**2 + 1)
    return float(np.max(np.abs(np.ravel(sol.grid("u")) / a - ue)) / np.max(np.abs(ue)))


@pytest.mark.parametrize("c", [1e-12, 1e-6, 1.0, 1e6, 1e8, 1e12])
@pytest.mark.parametrize("a", [1e-14, 1.0, 1e12])
def test_symmetric_data_are_accepted_at_any_scale(c, a):
    assert solve(c, a) < 1e-13


SCALES = [(1.0, 1.0), (1e-12, 1.0), (1e12, 1.0), (1.0, 1e-13), (1.0, 1e12)]


@pytest.mark.parametrize("c,a", SCALES)
@pytest.mark.parametrize("bad", [1e-3, 1e-9])
def test_asymmetric_data_are_refused_at_any_scale(c, a, bad):
    with pytest.raises((SymmetryError, InputTypeError)):
        solve(c, a, bad)


def even_problem(c, a, bad, N=24):
    """c (u'' - u) = c a (cos(pi z / 2) + bad sin(pi z)) on (-1, 1), u = 0 at the walls, in the
    declared subspace of even u: relative error against -4 a cos(pi z / 2) / (pi^2 + 4)."""
    cs = C.CartesianCoordinates("z")
    z = cs["z"]
    b = C.Chebyshev(z, N, (-1, 1), dealias=1)
    D = C.Domain(cs, [b])
    u, F, t1, t2 = C.Field("u", D), C.Field("F", D), C.Field("t1", D.without(z)), C.Field("t2", D.without(z))
    pb = C.LBVP([u, t1, t2], symmetry=C.SymmetrySubspace(C.Reflection(z, about=0), u=C.EVEN, F=C.EVEN,
                                                         t1=C.ODD, t2=C.EVEN))
    pb.add_equation((c * (C.lap(u) - u) + C.lift(t1, b, -1) + C.lift(t2, b, -2), c * F))
    pb.add_equation((C.interp(u, z, "left"), 0))
    pb.add_equation((C.interp(u, z, "right"), 0))
    sol = C.discretize(pb).solve({F: lambda Z: a * (np.cos(PI * Z / 2) + bad * np.sin(PI * Z))})
    Z = np.ravel(sol.coordinate("z"))
    ue = -4 * np.cos(PI * Z / 2) / (PI**2 + 4)
    return float(np.max(np.abs(np.ravel(sol.grid("u")) / a - ue)) / np.max(np.abs(ue)))


@pytest.mark.parametrize("c,a", SCALES)
def test_declared_subspace(c, a):
    assert even_problem(c, a, 0.0) < 1e-12
    for bad in (1e-3, 1e-9):
        with pytest.raises(SymmetryError, match="outside the symmetry"):
            even_problem(c, a, bad)


# ---- data that are only rounding: there is no size of their own to judge by
ROUNDING = {"sin^2+cos^2-1": lambda z: np.sin(z)**2 + np.cos(z)**2 - 1,
            "(1+c)-1-c": lambda z: (1 + np.cos(PI * z)) - 1 - np.cos(PI * z),
            "(1e6+c)-1e6-c": lambda z: (1e6 + np.cos(PI * z)) - 1e6 - np.cos(PI * z),
            "1e-17 z": lambda z: 1e-17 * z}


def spectator(g, f=lambda z: np.cos(PI * z), eq="dz(dz(c)) - c = g"):
    """u'' - u = f and an unrelated c'' - c = g on a cosine axis: (relative error of u, |c|)."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1, basis="sincos")))
    m.scalar("u")
    m.scalar("c")
    m.given(f=f, g=g)
    m.equations("dz(dz(u)) - u = f", eq)
    m.at("walls", "dz(u) = 0", "dz(c) = 0")
    sol = m.solve(32)
    ue = -f(np.ravel(sol.coordinate("z"))) / (PI**2 + 1)
    return (float(np.max(np.abs(np.ravel(sol.grid("u")) - ue)) / np.max(np.abs(ue))),
            float(np.max(np.abs(sol.grid("c")))))


@pytest.mark.parametrize("name", list(ROUNDING))
def test_rounding_data_on_a_cosine_axis(name):
    with pytest.warns(CorrectnessWarning, match=r"given g: a part of size \S+e-\d\d without the parity"):
        err, c = spectator(ROUNDING[name])
    assert err < 1e-13 and c < 1e-10


@pytest.mark.parametrize("name", list(ROUNDING))
def test_rounding_heat_source_of_a_stokes_flow(name):
    m = cn.Model(cn.Box(x=cn.periodic(2 * PI), z=cn.walls(0, 1, basis="sincos")))
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.given(Q=lambda x, z: ROUNDING[name](z) + 0 * x)
    m.given(f=lambda x, z: np.stack([np.sin(x) * np.cos(PI * z), 0 * x * z]), rank=1)
    m.equations("u - lap(u) + grad(p) = f", "div(u) = 0", "T - lap(T) = Q")
    m.at("walls", "dz(T) = 0", u=cn.free_slip)
    with pytest.warns(CorrectnessWarning, match="given Q: a part of size"):
        sol = m.solve((8, 16))
    assert np.max(np.abs(sol.grid("T"))) < 1e-10 and np.max(np.abs(sol.grid("u"))) > 1e-2


def two_equations(G, c=1.0, size=1.0):
    """u'' - u = F and v'' - v = G on (-1, 1) in the declared subspace of even u and v; |v|."""
    cs = C.CartesianCoordinates("z")
    z = cs["z"]
    b = C.Chebyshev(z, 24, (-1, 1), dealias=1)
    D = C.Domain(cs, [b])
    u, v, F, g = (C.Field(n, D) for n in ("u", "v", "F", "G"))
    t = [C.Field(f"t{i}", D.without(z)) for i in range(4)]
    pb = C.LBVP([u, v, *t], symmetry=C.SymmetrySubspace(
        C.Reflection(z, about=0), u=C.EVEN, v=C.EVEN, F=C.EVEN, G=C.EVEN, t0=C.ODD, t1=C.EVEN,
        t2=C.ODD, t3=C.EVEN))
    for w, h, a, k in ((u, F, t[0], t[1]), (v, g, t[2], t[3])):
        pb.add_equation((c * (C.lap(w) - w) + C.lift(a, b, -1) + C.lift(k, b, -2), c * h))
        pb.add_equation((C.interp(w, z, "left"), 0))
        pb.add_equation((C.interp(w, z, "right"), 0))
    sol = C.discretize(pb).solve({F: lambda Z: size * np.cos(PI * Z / 2), g: G})
    return float(np.max(np.abs(sol.grid("v"))))


@pytest.mark.parametrize("name", list(ROUNDING))
@pytest.mark.parametrize("c", [1e-12, 1.0, 1e12])
def test_rounding_data_in_a_declared_subspace(name, c):
    with pytest.warns(CorrectnessWarning, match=r"equation \[3\] \(G\): a part of size"):
        assert two_equations(ROUNDING[name], c) < 1e-10


@pytest.mark.parametrize("size", [1e-13, 1.0, 1e13])
@pytest.mark.parametrize("bad", [1e-3, 1e-8, 1e-11])
def test_a_real_asymmetry_is_refused_in_any_unit(size, bad):
    def g(z):
        return size * (np.cos(PI * z / 2) + bad * np.sin(PI * z))
    with pytest.raises(SymmetryError, match="outside the symmetry"):
        two_equations(g, size=size)
    if bad > 1e-10:        # the parity test of a sine/cosine axis: 1e-10 of the field
        with pytest.raises((SymmetryError, InputTypeError)):
            spectator(lambda z: size * (np.cos(PI * z) + bad * np.sin(PI * z)),
                      f=lambda z: size * np.cos(PI * z))


def test_the_limit_is_the_largest_datum():
    """64 eps of the largest datum: 1e-15 beside 1 is dropped, 1e-13 is not, nor 1e-15 beside 1e-2;
    data of rounding size without any other datum are refused."""
    def odd(a):
        return lambda z: a * (np.sin(PI * z) + np.cos(PI * z))
    with pytest.warns(CorrectnessWarning, match="dropped"):
        spectator(odd(1e-15))
    for g, f in ((odd(1e-13), 1.0), (odd(1e-15), 1e-2), (odd(1e-15), 0.0)):
        with pytest.raises(InputTypeError, match="given g has no parity"):
            spectator(g, f=(lambda a: lambda z: a * np.cos(PI * z))(f))


@pytest.mark.parametrize("use", ["f*g", "2*g", "g**2", "dz(dz(g))", "1e6*g"])
def test_every_use_of_a_rounding_field_sees_the_same_field(use):
    """The field is cut once, when it is given: a product, a power and a derivative
    see what a source sees. The answer is that of g = 0; a real asymmetry is refused in every use."""
    eq = f"dz(dz(c)) - c = f + {use}"
    with pytest.warns(CorrectnessWarning, match="given g: a part of size"):
        err, c = spectator(ROUNDING["(1+c)-1-c"], eq=eq)
    assert err < 1e-13 and abs(c - 1 / (PI**2 + 1)) < 1e-8
    with pytest.raises(InputTypeError, match="given g has no parity"):
        spectator(lambda z: 1e-6 * z, eq=eq)


@pytest.mark.parametrize("rhs", ["Q + N", "Q + cos(t)*N", "Q + exp(-t)*N", "Q + N*Q", "Q + lap(N)"])
def test_rounding_field_in_a_time_dependent_problem(rhs):
    def run(n):
        m = cn.Model(cn.Box(x=cn.periodic(2 * PI), z=cn.walls(0, 1, basis="sincos")))
        m.scalar("T")
        m.given(N=lambda x, z: n(z) + 0 * x, Q=lambda x, z: np.cos(PI * z) * (1 + np.cos(x)))
        m.equations("dt(T) - lap(T) = " + rhs)
        m.at("walls", "dz(T) = 0")
        sim = m.simulate((8, 16), scheme="SBDF2", dt=1e-3)
        sim.initial(T=lambda x, z: np.cos(PI * z) * np.cos(x))
        sim.run(steps=5)
        return np.asarray(sim.grid("T"))
    with pytest.warns(CorrectnessWarning, match="given N: a part of size"):
        got = run(ROUNDING["(1+c)-1-c"])
    assert np.max(np.abs(got - run(lambda z: 0 * z))) < 1e-14


def test_exact_data_say_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        assert spectator(lambda z: 0 * z)[1] == 0.0
        spectator(lambda z: 1e-15 * np.cos(PI * z))


def test_initial_data_at_rounding_on_a_sine_axis():
    """A sine series vanishes at the walls: 1e-17 there beside data of size 1 is dropped, 1e-6 is not."""
    def start(v):
        m = cn.Model(cn.Box(z=cn.walls(0, 1, basis="sincos")))
        m.scalar("a")
        m.scalar("b")
        m.equations("dt(a) - dz(dz(a)) = 0", "dt(b) - dz(dz(b)) = 0")
        m.at("walls", "a = 0", "b = 0")
        sim = m.simulate(16, scheme="SBDF2", dt=1e-3)
        sim.initial(a=lambda z: np.sin(PI * z), b=v)
        sim.run(steps=2)
        return float(np.max(np.abs(sim.grid("b"))))
    with pytest.warns(CorrectnessWarning, match="initial b: a part of size"):
        assert start(lambda z: 1e-17 * np.cos(PI * z)) < 1e-15
    with pytest.raises(InputTypeError, match="sine series"):
        start(lambda z: 1e-6 * np.cos(PI * z))
