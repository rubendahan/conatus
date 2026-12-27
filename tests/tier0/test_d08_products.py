"""Tier 0, D0.8: one evaluation of the nonlinear terms, in each geometry.

* ``test_a_resolved_product``: fields that are polynomials of the Cartesian coordinates (times waves). The term
  is computed by hand with SymPy, in Cartesian coordinates, then turned into the components of the geometry.
  The right-hand side of the model that holds the term, at that state, is the one of the same model with the
  result as a given source: no metric, sign or component is wrong.
* ``test_a_product_cut_at_the_resolution``: fields that fill every mode of a box. The product is computed in
  NumPy on a grid four times as fine and cut at the modes of the resolution: the padding leaves nothing folded.
* ``test_no_folding_in_a_full_state``: random coefficients in every mode, any geometry: the default padding
  gives the same right-hand side as four times the modes. The library is compared with itself there."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import sympy as sp
from numpy.polynomial import chebyshev as C

import conatus as cn

#: Set before the first run: difference of two right-hand sides over the largest entry.
BAR, BAR_MAPPED, BAR_FAR = 1e-10, 1e-7, 1e-9
NU = 0.3
x, y, z = X3 = sp.symbols("x y z", real=True)
KP = 2 * sp.pi / 3                                            # wave number along the pipe
Rs = sp.Rational(13, 10)                                      # radius of the sphere

Q3 = 1 + x - 2 * x * y + y**3 / 2
U2 = [y - x**2, x * y + sp.Rational(3, 10), sp.Integer(0)]
U3 = [y * z - x**2, x + 3 * z / 10, x * y - z**2 / 2 + sp.Rational(1, 5)]
QB = 1 + z / 2 - z**2 + (1 - z) * sp.cos(x) + z**3 * sp.sin(2 * x)
UB = [z * sp.sin(x) + 1 - z**2, sp.Integer(0), sp.cos(x) * (1 + z**2) - z * sp.cos(2 * x) / 2]
WB = [sp.sin(x + y) * z + sp.cos(y), (1 - z**2) * sp.cos(x) - z, sp.sin(y) * (z + z**2 / 2) + sp.cos(x - y) / 2]
BELL, DROP = sp.exp(-z**2 / 2), sp.exp(-z)


def tangent(v):
    n = [c / Rs for c in X3]
    along = sum(a * b for a, b in zip(v, n, strict=True))
    return [a - along * b for a, b in zip(v, n, strict=True)]


def polar(g, third=False):
    phi, r = g[:2]
    o = np.zeros(np.broadcast_shapes(*(np.shape(v) for v in g)))
    c, s = np.cos(phi) + o, np.sin(phi) + o
    rows = [(-s, c, o), (c, s, o)] + ([(o, o, o + 1)] if third else [])
    return (r * c, r * s, (g[2] if third else 0) + o), rows


def spherical(g, radius=None):
    phi, theta, r = g if radius is None else (*g, radius)
    o = np.zeros(np.broadcast_shapes(*(np.shape(v) for v in g)))
    cp, sp_, ct, st = np.cos(phi) + o, np.sin(phi) + o, np.cos(theta) + o, np.sin(theta) + o
    rows = [(-sp_, cp, o), (ct * cp, ct * sp_, -st), (st * cp, st * sp_, ct)]
    return (r * st * cp, r * st * sp_, r * ct + o), rows if radius is None else rows[:2]


def flat(names):
    def place(g):
        o = np.zeros(np.broadcast_shapes(*(np.shape(v) for v in g)))
        at = dict(zip(names, g, strict=True))
        return tuple(at.get(c, 0) + o for c in "xyz"), [tuple(o + (c == e) for c in "xyz") for e in names]
    return place


def wavy(x):
    return -1 + 0.06 * np.cos(x)


#: name: (geometry, coordinates, place, resolution, boundaries that take a value, scalar, vector)
SPACES = {
    "box": (lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), "x z", flat("xz"), (24, 24), "walls", QB, UB),
    "box, three dimensions": (lambda: cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)),
                              "x y z", flat("xyz"), (12, 12, 16), "walls", QB + sp.sin(y), WB),
    "box, two intervals": (lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 0.3, 1)), "x z", flat("xz"),
                           (24, (16, 16)), "walls", QB, UB),
    "box, periodic": (lambda: cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), "x y", flat("xy"), (24, 24),
                      None, sp.sin(x + y) + sp.cos(2 * x - y) + 1, [sp.sin(y) + sp.cos(x), sp.sin(x - y), sp.Integer(0)]),
    "line": (lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.line(scale=1.0)), "x z", flat("xz"), (24, 72), None,
             BELL * QB, [BELL * v for v in UB]),
    "half line": (lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.half_line(0.0, scale=0.5)), "x z", flat("xz"), (24, 72),
                  "wall", DROP * QB, [DROP * v for v in UB]),
    "mapped box": (lambda: cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=wavy, top=1.0)), "x z",
                   flat("xz"), (24, 24), "walls", QB, UB),
    "disk": (lambda: cn.Disk(1.2), "phi r", polar, (24, 16), "wall", Q3, U2),
    "annulus": (lambda: cn.Annulus(0.5, 1.5), "phi r", polar, (24, 20), "walls", Q3, U2),
    "pipe": (lambda: cn.Pipe(1.2, length=3.0), "phi r z", lambda g: polar(g, True), (24, 16, 12), "wall",
             Q3 * (1 + sp.cos(KP * z)), [U2[0] * sp.sin(KP * z), U2[1], (x + y**2) * sp.cos(KP * z)]),
    "sphere": (lambda: cn.Sphere(float(Rs)), "phi theta", lambda g: spherical(g, float(Rs)), (24, 12), None,
               1 + x - 2 * x * y + z**2 / 2, tangent([y + z / 2, sp.Rational(3, 10) + x, x - z])),
    "ball": (lambda: cn.Ball(1.2), "phi theta r", spherical, (24, 12, 14), "wall", Q3 + z / 2, U3),
    "shell": (lambda: cn.Shell(0.5, 1.5), "phi theta r", spherical, (24, 12, 20), "walls", Q3 + z / 2, U3),
}


def grad(f):
    return [sp.diff(f, c) for c in X3]


def curl(v):
    return [sp.diff(v[2], y) - sp.diff(v[1], z), sp.diff(v[0], z) - sp.diff(v[2], x), sp.diff(v[1], x) - sp.diff(v[0], y)]


def dot(a, b):
    return sum(p * q for p, q in zip(a, b, strict=True))


def times(f, v):
    return [f * a for a in v]


def carried(u, v):
    return [dot(u, grad(a)) for a in v]


#: The term as given to the library, and by hand. ``surf``: what is tangent to a sphere (nothing elsewhere).
SCALAR = {
    "q*q": lambda q, u, surf: q * q,
    "q**3": lambda q, u, surf: q**3,
    "u@grad(q)": lambda q, u, surf: dot(u, grad(q)),
    "grad(q)@grad(q)": lambda q, u, surf: dot(surf(grad(q)), surf(grad(q))),
    "div(q*u)": lambda q, u, surf: dot(u, surf(grad(q))) + q * sum(surf(grad(a))[i] for i, a in enumerate(u)),
    "u@u": lambda q, u, surf: dot(u, u),
}
VECTOR = {
    "u@grad(u)": lambda q, u, surf: surf(carried(u, u)),
    "q*u": lambda q, u, surf: times(q, u),
    "q*grad(q)": lambda q, u, surf: times(q, surf(grad(q))),
    "cross(curl(u), u)": lambda q, u, surf: [curl(u)[1] * u[2] - curl(u)[2] * u[1],
                                             curl(u)[2] * u[0] - curl(u)[0] * u[2],
                                             curl(u)[0] * u[1] - curl(u)[1] * u[0]],
}
SOLID = ("box, three dimensions", "ball", "shell")                 # a pipe refuses cross() of two unknowns


def terms(name):
    out = [t for t in [*SCALAR, *VECTOR] if t != "cross(curl(u), u)" or name in SOLID]
    return [t for t in out if name not in ("line", "half line") or t != "q**3"]


def function(name, values, vector):
    """The SymPy scalar, or Cartesian vector, as a function of the coordinates of the geometry."""
    place = SPACES[name][2]
    f = [sp.lambdify(X3, v, "numpy") for v in (values if vector else [values])]

    def body(*g):
        at, frame = place(g)
        parts = [np.broadcast_to(p(*at), np.shape(at[0])) for p in f]
        if not vector:
            return parts[0] + 0.0
        return np.array([sum(a * b for a, b in zip(row, parts, strict=True)) for row in frame])
    return named(name, body)


def named(name, body):
    """``body`` with the coordinates of the geometry as its arguments: the library reads their names."""
    return {"x y": lambda x, y: body(x, y), "x z": lambda x, z: body(x, z), "x y z": lambda x, y, z: body(x, y, z),
            "phi r": lambda phi, r: body(phi, r), "phi theta": lambda phi, theta: body(phi, theta),
            "phi r z": lambda phi, r, z: body(phi, r, z),
            "phi theta r": lambda phi, theta, r: body(phi, theta, r)}[SPACES[name][1]]


def model(name, term, source=None):
    geometry, _, _, _, walls, _, _ = SPACES[name]
    m = cn.Model(geometry(), nu=NU)
    m.scalar("q")
    m.vector("u")
    if source is not None:
        m.given("s", source) if term in SCALAR else m.given(rank=1, s=source)
    right = term if source is None else "s"
    m.equations("dt(q) - nu*lap(q) = " + (right if term in SCALAR else "0"),
                "dt(u) - nu*lap(u) = " + (right if term in VECTOR else "0"))
    if walls:
        m.at(walls, q=0, u=0)
    return m


def simulation(m, N, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.simulate(N, scheme="SBDF2", dt=1e-3, **options)


def right_side(sim, X=None):
    if hasattr(sim, "solver"):
        return np.asarray(sim.solver.F(sim.solver.X if X is None else X, 0.0)).copy()
    return np.asarray(sim._F(sim.X if X is None else X, 0.0)).copy()


def coordinates(sim, name):
    g = [np.asarray(sim.coordinate(c)) for c in SPACES[name][1].split()]
    if all(v.ndim == len(g) for v in g):
        return g
    return np.meshgrid(*(v.ravel() for v in g), indexing="ij")


def apart(a, b):
    assert a.shape == b.shape and np.abs(b).max() > 1e-3
    return np.abs(a - b).max() / np.abs(b).max()


def resolved(name, term, by_hand=None, source=None):
    """Difference between the term evaluated by the library and the one written by hand."""
    _, _, _, N, _, q, u = SPACES[name]
    sim = simulation(model(name, term), N)
    fields = {"q": function(name, q, False), "u": function(name, u, True)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.initial(**fields)
    g = coordinates(sim, name)
    for v, f in fields.items():
        assert np.abs(np.asarray(sim.grid(v)) - f(*g)).max() < 1e-9, f"{v} is not on the grid of the library"
    rule = by_hand or (SCALAR | VECTOR)[term]
    exact = rule(q, u, tangent if name == "sphere" else lambda v: v)
    given = simulation(model(name, term, source or function(name, exact, term in VECTOR)), N)
    return apart(right_side(sim), right_side(given))


def bar(name):
    return {"mapped box": BAR_MAPPED, "line": BAR_FAR, "half line": BAR_FAR}.get(name, BAR)


@pytest.mark.parametrize("name, term", [(n, t) for n in SPACES for t in terms(n)])
def test_a_resolved_product(name, term):
    off = resolved(name, term)
    assert off < bar(name), f"{name}, {term}: {off:.1e}"


# --------------------------------------------------------------------------- products that the grid cannot hold
SMALL = {"box": (12, 12), "box, three dimensions": (8, 8, 10), "box, two intervals": (12, (10, 10)),
         "box, periodic": (12, 12), "disk": (12, 10), "annulus": (12, 10), "pipe": (12, 10, 8), "sphere": (12, 6),
         "ball": (12, 6, 8), "shell": (12, 6, 10)}


#: Terms of an annulus that hold 1/r: open fault, the product is projected with the factor 1/r, not a polynomial.
INVERSE_RADIUS = ("u@grad(q)", "grad(q)@grad(q)", "div(q*u)", "u@grad(u)", "q*grad(q)")


def full_pipe(size):
    """Real smooth fields with every wave number and radial degree that the product needs to fold."""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((4, 5, 4, 2, 2))

    def scalar(i):
        def f(phi, r, z):
            return sum(a[i, m, j, k % 2, t] * r**(m + 2 * j) * np.cos(m * phi + 1.3 * t) * np.cos(2 * np.pi * k * z / 3 + t)
                       for m in range(5) for j in range(4) for k in range(size[2] // 2) for t in range(2))
        return f
    q, X, Y, Z = (scalar(i) for i in range(4))
    return {"q": q, "u": lambda phi, r, z: np.array([-X(phi, r, z) * np.sin(phi) + Y(phi, r, z) * np.cos(phi),
                                                     X(phi, r, z) * np.cos(phi) + Y(phi, r, z) * np.sin(phi),
                                                     Z(phi, r, z)])}


def folding(name, term, dealias=None):
    """Difference between the padding asked for (the default one) and four times the modes, random state."""
    one = simulation(model(name, term), SMALL[name], **({} if dealias is None else {"dealias": dealias}))
    fine = simulation(model(name, term), SMALL[name], dealias=4)
    n = one.solver.system.n
    X = np.random.default_rng(5).standard_normal(n).astype(one.solver.system.dtype)
    if name == "pipe":                                  # complex waves along z: random numbers are not a real field
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            one.initial(**full_pipe(SMALL[name]))
        X = np.asarray(one.solver.X).copy()
    return apart(right_side(one, X), right_side(fine, X))


@pytest.mark.parametrize("name, term", [pytest.param(n, t, marks=[pytest.mark.xfail(
    strict=True, reason="annulus products: a product with 1/r is folded at the default padding")]
    if n == "annulus" and t in INVERSE_RADIUS else []) for n in SMALL for t in terms(n)])
def test_no_folding_in_a_full_state(name, term):
    off = folding(name, term)
    assert off < BAR, f"{name}, {term}: {off:.1e}"


class Full:
    """Real function sum of c[k, n] exp(i k x) T_n(z), |k| < Nx / 2, n < Nz, that fills every mode."""

    def __init__(self, c):
        self.c = c

    @classmethod
    def random(cls, Nx, Nz):
        rng = np.random.default_rng(3)
        c = rng.standard_normal((Nx // 2, Nz)) + 1j * rng.standard_normal((Nx // 2, Nz))
        c[0] = c[0].real / 2
        return cls(c)

    def __call__(self, x, z, dx=0, dz=0):
        k = np.arange(len(self.c))
        c = self.c * (1j * k[:, None])**dx
        c = C.chebder(c, dz, axis=1) if dz else c
        waves = np.exp(1j * np.multiply.outer(x, k))
        return 2 * np.einsum("...k,...n,kn->...", waves, C.chebvander(z, c.shape[1] - 1), c).real

    @classmethod
    def cut(cls, f, Nx, Nz):
        """The modes of f that the resolution holds, from a grid four times as fine."""
        x = 2 * np.pi * np.arange(4 * Nx) / (4 * Nx)
        t = (np.arange(4 * Nz) + 0.5) * np.pi / (4 * Nz)
        v = f(*np.meshgrid(x, np.cos(t), indexing="ij"))
        along = np.fft.fft(v, axis=0)[:Nx // 2] / len(x)
        c = 2 * along @ np.cos(np.outer(t, np.arange(Nz))) / len(t)
        c[:, 0] /= 2
        c[0] /= 2
        return cls(c)


BY_VALUES = {"q*q": lambda q, x, z: q(x, z)**2, "q**3": lambda q, x, z: q(x, z)**3,
             "q*dx(q)": lambda q, x, z: q(x, z) * q(x, z, 1), "dz(q)*dz(q)": lambda q, x, z: q(x, z, 0, 1)**2,
             "grad(q)@grad(q)": lambda q, x, z: q(x, z, 1)**2 + q(x, z, 0, 1)**2,
             "q*lap(q)": lambda q, x, z: q(x, z) * (q(x, z, 2) + q(x, z, 0, 2))}


def cut_product(term, **options):
    Nx, Nz = 12, 14

    def scalar(right, **given):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=NU)
        m.scalar("q")
        m.given(**given)
        m.equations("dt(q) - nu*lap(q) = " + right)
        m.at("walls", q=0)
        return m
    q = Full.random(Nx, Nz)
    exact = Full.cut(lambda x, z: BY_VALUES[term](q, x, z), Nx, Nz)
    sim = simulation(scalar(term), (Nx, Nz), **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.initial(q=lambda x, z: q(x, z))
    given = simulation(scalar("s", s=lambda x, z: exact(x, z)), (Nx, Nz))
    return apart(right_side(sim), right_side(given))


@pytest.mark.parametrize("term", list(BY_VALUES))
def test_a_product_cut_at_the_resolution(term):
    off = cut_product(term)
    assert off < BAR, f"{term}: {off:.1e}"


# ------------------------------------------------------------------------------------- faults planted on purpose
def test_a_product_without_padding_is_seen():
    assert cut_product("q*q", dealias=1) > 1e-3
    for name in SMALL:
        assert folding(name, "u@grad(q)", dealias=1) > 1e-3, name


@pytest.mark.parametrize("name", ["disk", "annulus", "sphere", "ball", "shell"])
def test_a_lost_curvature_term_is_seen(name):
    """u.grad(u) computed component by component, as if the unit vectors did not turn."""
    parts, step = function(name, SPACES[name][6], True), 1e-5

    def lengths(g):
        if name == "sphere":
            return float(Rs) * np.sin(g[1]), float(Rs)
        return (g[1], 1) if len(g) == 2 else (g[2] * np.sin(g[1]), g[2], 1)

    def naive(*g):
        total = 0
        for i, (v, length) in enumerate(zip(parts(*g), lengths(g), strict=True)):
            up, down = ([a + e * (j == i) for j, a in enumerate(g)] for e in (step, -step))
            total = total + v / length * (parts(*up) - parts(*down)) / (2 * step)
        return total
    assert resolved(name, "u@grad(u)", source=named(name, naive)) > 1e-3


def test_a_wrong_sign_is_seen():
    assert resolved("shell", "u@grad(q)", lambda q, u, surf: -dot(u, grad(q))) > 1e-3
