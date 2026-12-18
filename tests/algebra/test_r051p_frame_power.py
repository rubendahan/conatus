""" (d09): the frame of curl, and nested powers.

(1) A 3D Box with x, y, z declared in an odd order ((x, z, y), (y, x, z), (z, y, x)): curl() had the
opposite sign (it followed the order of declaration) while cross() uses the physical frame
e_x x e_y = e_z, so u.grad(u) = grad(|u|^2/2) - u x curl(u) broke silently (rel 2.9). Now curl is
in the physical frame in every order, in the reference evaluator, the matrix compiler (implicit),
the pseudospectral evaluator (explicit, also the GPU one: same code on cupy) and the sympy
translation of MMS. Oracles: the curl of a closed-form field written by hand, the Lamb identity, and
ez.curl(a) = d_x a_y - d_y a_x written with grad and unit vectors only (no curl, no cross).

(2) power() folded (a**m)**n into a**(m*n) always: (u**2)**0.5 was u instead of |u| and the
quadratic drag (u**2)**0.5*u was u**2 (polynomial). Now the fold is kept only where it is an
identity (n integer; or a real base with m not an even integer). Oracle: numpy |u|.
"""
import itertools

import numpy as np
import pytest
import sympy as sy

import conatus as cn
from conatus.errors import ConatusError, OptionError
from conatus.ir import (CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, VectorField,
                        cross, curl, dot, grad)
from conatus.ir.expr import Constant, power, unit_vector
from conatus.reference import ReferenceEvaluator, evaluate
from conatus.verify.mms import to_sympy

L = 2 * np.pi
ORDERS = ["".join(p) for p in itertools.permutations("xyz")]     # all six orders
ODD = {"xzy", "yxz", "zyx"}

# a closed-form vector field (physical components) and its curl written by hand
A = {"x": lambda x, y, z: np.sin(y) + 0.5 * np.cos(z),
     "y": lambda x, y, z: np.cos(z) + 0.3 * np.sin(x),
     "z": lambda x, y, z: np.sin(x) + 0.2 * np.cos(y)}
CURL = {"x": lambda x, y, z: -0.2 * np.sin(y) + np.sin(z),      # d_y A_z - d_z A_y
        "y": lambda x, y, z: -0.5 * np.sin(z) - np.cos(x),      # d_z A_x - d_x A_z
        "z": lambda x, y, z: 0.3 * np.cos(x) - np.cos(y)}       # d_x A_y - d_y A_x


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(np.max(np.abs(b)), 1e-300))


def _ref_setup(order, N=12):
    cs = CartesianCoordinates(*order)
    D = Domain(cs, [RealFourier(c, N, (0, L), dealias=1) for c in cs.coords])
    ev = ReferenceEvaluator(D)
    shape = (N,) * 3
    g = {c.name: np.broadcast_to(ev.grid(c), shape) for c in cs.coords}
    a = VectorField("a", D)
    data = np.stack([A[o](g["x"], g["y"], g["z"]) for o in order])
    exact = np.stack([CURL[o](g["x"], g["y"], g["z"]) for o in order])
    return cs, a, data, exact


@pytest.mark.parametrize("order", ORDERS)
def test_reference_curl_is_physical_in_every_order(order):
    cs, a, data, exact = _ref_setup(order)
    assert _rel(evaluate(curl(a), {a: data}), exact) < 1e-12


@pytest.mark.parametrize("order", ORDERS)
def test_reference_lamb_identity_and_cross_curl_consistency(order):
    cs, a, data, exact = _ref_setup(order)
    lhs = evaluate(dot(a, grad(a)), {a: data})
    rhs = evaluate(grad(dot(a, a)) / 2 - cross(a, curl(a)), {a: data})
    assert _rel(rhs, lhs) < 1e-12
    ex, ey, ez = (unit_vector(cs[c]) for c in "xyz")
    w_curl = evaluate(dot(ez, curl(a)), {a: data})
    w_hand = evaluate(dot(ex, grad(dot(a, ey))) - dot(ey, grad(dot(a, ex))), {a: data})
    assert _rel(w_curl, w_hand) < 1e-12


@pytest.mark.parametrize("order", ["xyz", "xzy", "zyx"])
def test_mms_sympy_curl_is_physical(order):
    cs = CartesianCoordinates(*order)
    D = Domain(cs, [Chebyshev(c, 6, (-1, 1), dealias=1) for c in cs.coords])
    a = VectorField("a", D)
    X, Y, Z = sy.symbols("x y z", real=True)
    phys = {"x": Y * Z ** 2, "y": X ** 2 * Z, "z": X * Y ** 3}
    out = to_sympy(curl(a), {a: [phys[o] for o in order]})
    hand = {"x": sy.diff(phys["z"], Y) - sy.diff(phys["y"], Z),
            "y": sy.diff(phys["x"], Z) - sy.diff(phys["z"], X),
            "z": sy.diff(phys["y"], X) - sy.diff(phys["x"], Y)}
    for comp, o in zip(out, order, strict=True):
        assert sy.simplify(comp - hand[o]) == 0


def _one_step(order, eqs, rank=1):
    """w after one RK443 step of dt = 1 with a frozen: w = the (constant) right-hand side."""
    m = cn.Model(cn.Box(**{c: cn.periodic(L) for c in order}))
    m.vector("a")
    (m.vector if rank else m.scalar)("w")
    m.equations("dt(a) = 0", eqs)
    s = m.simulate(N=(8, 8, 8), scheme="RK443", dt=1.0)
    # the data function names its arguments (grids passed by name): components in declaration order
    s.initial(a=lambda x, y, z: np.array([A[o](x, y, z) + 0 * (x + y + z) for o in order]))
    s.run(steps=1)
    co = np.meshgrid(*[np.ravel(s.coordinate(c)) for c in order], indexing="ij")
    P = dict(zip(order, co, strict=True))
    return np.asarray(s.grid("w")), P


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("eq", ["dt(w) = explicit(curl(a))", "dt(w) - curl(a) = 0"])
def test_simulation_curl_is_physical(order, eq):
    """Explicit (pseudospectral evaluator) and implicit (matrix compiler) curl."""
    w, P = _one_step(order, eq)
    exact = np.array([CURL[o](P["x"], P["y"], P["z"]) for o in order])
    assert _rel(w, exact) < 1e-10


@pytest.mark.parametrize("order", ["xyz", "xzy", "yxz"])
def test_simulation_lamb_identity(order):
    w1, _ = _one_step(order, "dt(w) = explicit(a@grad(a))")
    w2, _ = _one_step(order, "dt(w) = explicit(grad(a@a)/2 - cross(a, curl(a)))")
    assert _rel(w2, w1) < 1e-10


def _rotational_ivp(order, steps=5):
    """Euler-like IVP in rotational form, dt(u) = u x curl(u) - grad(|u|^2/2) + nu lap(u), started
    from the same physical field: the physical components must not depend on the order."""
    m = cn.Model(cn.Box(**{c: cn.periodic(L) for c in order}), nu=0.05)
    m.vector("u")
    m.equations("dt(u) - nu*lap(u) = explicit(cross(u, curl(u)) - grad(u@u)/2)")
    s = m.simulate(N=(8, 8, 8), scheme="RK443", dt=0.01)
    s.initial(u=lambda x, y, z: np.array([A[o](x, y, z) + 0 * (x + y + z) for o in order]))
    s.run(steps=steps)
    g = np.asarray(s.grid("u"))
    perm = [order.index(c) for c in "xyz"]          # components to (x, y, z), axes to (x, y, z)
    return np.transpose(g[perm], [0] + [1 + i for i in perm])


def test_rotational_form_ivp_is_independent_of_the_order():
    ref = _rotational_ivp("xyz")
    for order in ("zxy", "xzy", "zyx"):
        assert _rel(_rotational_ivp(order), ref) < 1e-10, order


# ---------------------------------------------------------------------------- nested powers

def _field(dtype=np.float64):
    cs = CartesianCoordinates("x")
    D = Domain(cs, [RealFourier(cs["x"], 32, (0, L), dealias=1)])
    return Field("u", D, dtype=dtype), ReferenceEvaluator(D).grid(cs["x"])


def test_nested_powers_fold_only_when_valid():
    u, _ = _field()
    keep = [(u ** 2) ** 0.5, (u ** 2) ** 1.5, (u ** -2) ** -0.5, (u ** 4) ** 0.25]
    for e in keep:
        assert str(e).startswith("("), str(e)          # nested, printed with parentheses
    assert str((u ** 2) ** 0.5) == "(u**2)**0.5"
    # identities: integer outer exponent; real base with m not an even integer
    assert str((u ** 0.5) ** 2) == "u" and str((u ** 2) ** 3) == "u**6"
    assert str((u ** 3) ** (1 / 3)) == "u" and str((1 / u) ** 0.5) == "u**-0.5"
    # the quadratic drag |u| u is not a polynomial (in 0.5.0 it became u**2)
    drag = (u ** 2) ** 0.5 * u
    assert str(drag) != "u**2" and max(drag._degrees(frozenset({u}))) > 2
    # a complex base: principal powers, only an integer outer exponent folds
    uc, _ = _field(np.complex128)
    assert str((uc ** 3) ** (1 / 3)).startswith("(u**3)**")
    assert str((uc ** 0.5) ** 2) == "u"


def test_nested_powers_reference_values():
    u, x = _field()
    v = np.sin(x) + 0.3                                  # changes sign
    assert _rel(evaluate((u ** 2) ** 0.5, {u: v}), np.abs(v)) < 1e-14
    assert _rel(evaluate((u ** 2) ** 0.5 * u, {u: v}), np.abs(v) * v) < 1e-14
    assert _rel(evaluate((u ** 2) ** 1.5, {u: v}), np.abs(v) ** 3) < 1e-14
    assert _rel(evaluate((u ** -2) ** -0.5, {u: v}), np.abs(v)) < 1e-14


@pytest.mark.parametrize("rhs, exact, same", [
    ("(u**2)**0.5", np.abs, "sqrt(u**2)"), ("((u**2)**0.5)*u", lambda v: np.abs(v) * v, "sqrt(u**2)*u"),
    ("(u**2)**(1/2)", np.abs, "sqrt(u**2)"), ("(u**4)**0.25", np.abs, None)])
def test_nested_powers_in_a_simulation(rhs, exact, same):
    """|u| (numpy) up to the aliasing of a non-smooth grid function (0.5.0: rel 1.08, the value of
    u); and the same grid function as sqrt(u**2) to rounding."""
    m = cn.Model(cn.Box(x=cn.periodic(L)))
    m.scalar("u"), m.scalar("w"), m.scalar("r")
    m.equations("dt(u) = 0", f"dt(w) = {rhs}", f"dt(r) = {same or 'u'}")
    s = m.simulate(N=32, scheme="RK443", dt=1.0).initial(u=lambda x: np.sin(x) + 0.3)
    s.run(steps=1)
    x = np.ravel(s.coordinate("x"))
    w, r = np.ravel(s.grid("w")), np.ravel(s.grid("r"))
    assert _rel(w, exact(np.sin(x) + 0.3)) < 5e-2
    if same:
        assert _rel(w, r) < 1e-12


def test_drag_on_the_left_hand_side_is_not_linear():
    """In 0.5.0 dt(w) + (u**2)**0.5 = 0 compiled as the linear dt(w) + u = 0 (w = -u t): now the
    term is non-polynomial, refused on the left-hand side or computed as |u|."""
    m = cn.Model(cn.Box(x=cn.periodic(L)))
    m.scalar("u"), m.scalar("w")
    m.equations("dt(u) = 0", "dt(w) + (u**2)**0.5 = 0")
    try:
        s = m.simulate(N=32, scheme="RK443", dt=1.0).initial(u=lambda x: np.sin(x) + 0.3)
        s.run(steps=1)
    except ConatusError:
        return                                            # an honest refusal
    x = np.ravel(s.coordinate("x"))
    assert _rel(np.ravel(s.grid("w")), -np.abs(np.sin(x) + 0.3)) < 2e-2


def test_negative_constant_to_a_fractional_power_is_refused():
    with pytest.raises(OptionError):
        power(Constant(-8.0), 1 / 3)
    assert power(Constant(-8.0), 2).value == 64.0
    assert power(Constant(-8.0), -1).value == -0.125
    z = power(Constant(complex(-8.0, 1.0)), 0.5).value       # a complex constant: principal root
    assert abs(z - complex(-8.0, 1.0) ** 0.5) < 1e-15
