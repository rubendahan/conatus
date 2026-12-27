"""Derivatives of a product by a given function, on every curved domain, degree by degree.

Each form is written once and evaluated twice: by the library, in the matrices (``w - form(q, u) = 0``) and
on the explicit side (``w = form(Q, U)``), and by exact algebra on polynomials of the Cartesian coordinates,
where no component is singled out and nothing is divided by r. On the surface of a sphere, where the operators
are not those of the space around it, the two sides of the library are compared with each other. The unknowns have one angular degree (sphere)
or one wavenumber around the axis (disk, pipe) at a time. A fault at one degree cannot hide behind the others:
at l = 0 the gradient of a scalar has no angular component at all, and at l = 1 that of a vector has no
component of spin 2."""
import functools

import numpy as np
import pytest

import conatus.expert as C
from conatus.discretize import discretize
from conatus.discretize.compiler import DiscretizationError


# ----------------------------------------------------------------------------------------------
# exact side: polynomials of (x, y, z), or of (x, y) times exp(i wave z)
# ----------------------------------------------------------------------------------------------

class Poly:
    def __init__(self, terms, wave=0):
        self.terms, self.wave = {k: v for k, v in terms.items() if v}, wave

    def __add__(self, other):
        out = dict(self.terms)
        for k, v in other.terms.items():
            out[k] = out.get(k, 0) + v
        return Poly(out, max(self.wave, other.wave))

    def __mul__(self, other):
        if not isinstance(other, Poly):
            return Poly({k: other * v for k, v in self.terms.items()}, self.wave)
        out = {}
        for k, v in self.terms.items():
            for j, w in other.terms.items():
                e = tuple(a + b for a, b in zip(k, j))
                out[e] = out.get(e, 0) + v * w
        return Poly(out, self.wave + other.wave)

    def d(self, axis):
        out = {k: 1j * self.wave * v for k, v in self.terms.items()} if axis == 2 and self.wave else {}
        for k, v in self.terms.items():
            if k[axis]:
                e = tuple(a - (i == axis) for i, a in enumerate(k))
                out[e] = out.get(e, 0) + k[axis] * v
        return Poly(out, self.wave)

    def __call__(self, x, y, z):
        out = sum((v * x**i * y**j * z**k for (i, j, k), v in self.terms.items()), 0j * (x + y + z))
        return np.real(out * np.exp(1j * self.wave * z)) if self.wave else np.real(out)


ONE = Poly({(0, 0, 0): 1})
XYZ = [Poly({tuple(int(i == j) for i in range(3)): 1}) for j in range(3)]


def _sum(ps):
    return functools.reduce(lambda a, b: a + b, [p.item() if isinstance(p, np.ndarray) and p.ndim == 0 else p for p in ps])


class T:
    """Tensor of Cartesian components, with the index convention of the library: the derivative comes first."""

    def __init__(self, a):
        self.a = a if isinstance(a, np.ndarray) else np.array(a, dtype=object)

    def __mul__(self, other):
        if not isinstance(other, T):
            return self._each(lambda p: p * other)
        f, t = (self, other) if self.a.ndim == 0 else (other, self)
        return t._each(lambda p: p * f.a.item())
    __rmul__ = __mul__

    def __add__(self, other):
        other = other if isinstance(other, T) else T(np.array(ONE * other, dtype=object))
        return T(np.array(self.a + other.a, dtype=object))
    __radd__ = __add__

    def __sub__(self, other):
        return self + -1 * other

    def _each(self, f):
        out = np.empty(self.a.shape, object)
        for i in np.ndindex(self.a.shape):
            out[i] = f(self.a[i])
        return T(out)


class Exact:
    """grad, div, lap, curl and the products, on n Cartesian components."""

    def __init__(self, n):
        self.n = n

    def grad(self, t):
        return T(np.stack([t._each(lambda p, i=i: p.d(i)).a for i in range(self.n)]))

    def div(self, t):
        return T(np.array(_sum([T(np.array(t.a[i], object))._each(lambda p, i=i: p.d(i)).a for i in range(self.n)]), object))

    def lap(self, t):
        return self.div(self.grad(t))

    def outer(self, a, b):
        return T(np.array([[p * q for q in b.a] for p in a.a], dtype=object))

    def dot(self, a, b):
        return T(np.array(_sum([np.array(b.a[i], object) * a.a[i] for i in range(self.n)]), object))

    def cross(self, a, b):
        (x, y, z), (u, v, w) = a.a, b.a
        return T(np.array([y * w + z * v * -1, z * u + x * w * -1, x * v + y * u * -1], dtype=object))

    def curl(self, t):
        g = self.grad(t).a
        return T(np.array([g[1, 2] + g[2, 1] * -1, g[2, 0] + g[0, 2] * -1, g[0, 1] + g[1, 0] * -1], dtype=object))


# ----------------------------------------------------------------------------------------------
# forms: o = the library or the exact side, a = 1 + r^2, V a given vector, q and u the unknowns
# ----------------------------------------------------------------------------------------------

SCALAR = {
    "div(a*grad(q))": lambda o, a, V, q, u: o.div(a * o.grad(q)),
    "lap(q) + div((a-1)*grad(q))": lambda o, a, V, q, u: o.lap(q) + o.div((a - 1) * o.grad(q)),
    "a*lap(q) + dot(grad(a), grad(q))": lambda o, a, V, q, u: a * o.lap(q) + o.dot(o.grad(a), o.grad(q)),
    "lap(a*q)": lambda o, a, V, q, u: o.lap(a * q),
    "div(a*u)": lambda o, a, V, q, u: o.div(a * u),
    "div(V*q)": lambda o, a, V, q, u: o.div(V * q),
    "dot(V, grad(q))": lambda o, a, V, q, u: o.dot(V, o.grad(q)),
}
VECTOR = {
    "grad(a*q)": lambda o, a, V, q, u: o.grad(a * q),
    "grad(div(a*u))": lambda o, a, V, q, u: o.grad(o.div(a * u)),
    "a*lap(u)": lambda o, a, V, q, u: a * o.lap(u),
    "lap(a*u)": lambda o, a, V, q, u: o.lap(a * u),
    "div(a*grad(u))": lambda o, a, V, q, u: o.div(a * o.grad(u)),
    "dot(V, grad(u))": lambda o, a, V, q, u: o.dot(V, o.grad(u)),
    "dot(u, grad(V))": lambda o, a, V, q, u: o.dot(u, o.grad(V)),
    "grad(dot(V, u))": lambda o, a, V, q, u: o.grad(o.dot(V, u)),
    "div(a*grad(grad(q)))": lambda o, a, V, q, u: o.div(a * o.grad(o.grad(q))),
    "div(div(a*grad(grad(u))))": lambda o, a, V, q, u: o.div(o.div(a * o.grad(o.grad(u)))),
    "div(a*grad(V*q))": lambda o, a, V, q, u: o.div(a * o.grad(V * q)),
    "lap(V*q)": lambda o, a, V, q, u: o.lap(V * q),
    "div(outer(V, u))": lambda o, a, V, q, u: o.div(o.outer(V, u)),
    "div(outer(u, V))": lambda o, a, V, q, u: o.div(o.outer(u, V)),
    "curl(a*u)": lambda o, a, V, q, u: o.curl(a * u),
    "curl(a*grad(q))": lambda o, a, V, q, u: o.curl(a * o.grad(q)),
    "curl(a*curl(u))": lambda o, a, V, q, u: o.curl(a * o.curl(u)),
    "curl(V*q)": lambda o, a, V, q, u: o.curl(V * q),
    "curl(cross(V, u))": lambda o, a, V, q, u: o.curl(o.cross(V, u)),
}
FORMS = SCALAR | VECTOR

FLAT = ("disk", "annulus", "sphere")                       # two components: no cross product, another curl
GEOMETRIES = ("ball", "shell", "shell, degrees coupled", "disk", "annulus", "pipe", "sphere")


def refused(geo, form):
    """Refused in the matrices, with a message: in the ball a vector coefficient and a tensor of rank 2; on the
    disk, the annulus and the pipe an outer product; the curl of a cylinder."""
    if geo == "ball":
        return "V" in form or "grad(a)" in form or "a*grad(u)" in form or "grad(grad" in form
    return geo in ("disk", "annulus", "pipe") and "outer" in form or geo == "pipe" and "curl" in form


CASES = [(g, f) for g in GEOMETRIES for f in FORMS if not (g in FLAT and "curl" in f)]
#: the explicit side of the ball has no vector Laplacian
IMPLICIT_ONLY = [("ball", "a*lap(u)"), ("ball", "lap(a*u)")]


# ----------------------------------------------------------------------------------------------
# domains
# ----------------------------------------------------------------------------------------------

def _domain(geo):
    f, two = C.RealFourier, (0, 2 * np.pi)
    if geo in ("disk", "annulus"):
        s = C.PolarCoordinates("phi", "r")
        r = C.DiskBasis(s["r"], 16, 1.0, dealias=1.5) if geo == "disk" else C.AnnulusBasis(s["r"], 16, (0.5, 1.5), dealias=1.5)
        return C.Domain(s, [f(s["phi"], 8, two, dealias=1.5), r])
    if geo == "pipe":
        s = C.CylindricalCoordinates("phi", "r", "z")
        return C.Domain(s, [f(s["phi"], 8, two, dealias=1.5), C.DiskBasis(s["r"], 16, 1.0, dealias=1.5),
                            C.ComplexFourier(s["z"], 4, two, dealias=1.5)])
    if geo == "sphere":
        s = C.S2Coordinates("phi", "theta")
        return C.Domain(s, [f(s["phi"], 12, two, dealias=1.5), C.SphereBasis(s["theta"], 8, radius=1.0, dealias=1.5)])
    s = C.SphericalCoordinates("phi", "theta", "r")
    r = C.BallBasis(s["r"], 16, 1.0, dealias=1.5) if geo == "ball" else C.ShellBasis(s["r"], 16, (0.5, 1.5), dealias=1.5)
    return C.Domain(s, [f(s["phi"], 8, two, dealias=1.5), C.SphereBasis(s["theta"], 5, dealias=1.5), r])


def _round(geo):
    return geo in ("ball", "shell", "shell, degrees coupled", "sphere")


def _cartesian(geo, *g):
    """(x, y, z) and the unit vectors of the frame, in the order of the components."""
    P = g[0]
    if _round(geo):
        th, r = g[1], g[2] if len(g) > 2 else 1.0
        er = (np.sin(th) * np.cos(P), np.sin(th) * np.sin(P), np.cos(th) + 0 * P)
        et = (np.cos(th) * np.cos(P), np.cos(th) * np.sin(P), -np.sin(th) + 0 * P)
        return tuple(r * e for e in er), ((-np.sin(P), np.cos(P), 0 * P), et, er)[:3 if len(g) > 2 else 2]
    r, z = g[1], g[2] if geo == "pipe" else 0 * P
    frame = ((-np.sin(P), np.cos(P), 0 * P), (np.cos(P), np.sin(P), 0 * P))
    return (r * np.cos(P), r * np.sin(P), z + 0 * P), frame + (((0 * P, 0 * P, 1 + 0 * P),) if geo == "pipe" else ())


def _values(geo, t):
    """The tensor (rank 0 or 1) as data of the library: a function of the grids."""
    def data(*g):
        xyz, frame = _cartesian(geo, *g)
        if t.a.ndim == 0:
            return t.a.item()(*xyz)
        c = [p(*xyz) for p in t.a]
        return np.stack(np.broadcast_arrays(*[sum(ci * ei for ci, ei in zip(c, e)) for e in frame]))
    return data


def _exact(geo, degree):
    """(o, a, V, q, u) on the exact side. V is radial in a shell (at degree 0 nothing else is), and turns and
    goes along the axis in the others."""
    x, y, z = XYZ
    n = 2 if geo in ("disk", "annulus") else 3
    o = Exact(n)
    r2 = _sum([p * p for p in ((x, y, z) if _round(geo) else (x, y))])
    s = T(np.array(ONE, object))
    if geo == "sphere":                                      # what is given depends on the latitude
        q = T(np.array({0: ONE, 1: z + x, 2: x * y + y * z}[degree], object))
        u = o.grad(q) + o.cross(T(np.array([x, y, z], object)), o.grad(q))
        return o, s + T(np.array(z * .5, object)), T(np.array([y * -1, x, ONE], object)), q, u
    if _round(geo):
        q = {0: r2 + r2 * r2 * .5, 1: r2 * z + x, 2: x * y * r2 + y * z}[degree] * ONE
        along = T(np.array([x, y, z], object))
        V = T(np.array([r2 * p for p in (x, y, z)], object))
        q = T(np.array(q, object))
        u = o.grad(q) + q * along + o.cross(along, o.grad(q))
    else:
        q = {0: r2 + r2 * r2 * .5, 1: r2 * x + y, 2: x * y * r2 + x * x + y * y * -1}[degree]
        q = T(np.array(Poly(q.terms, 1) if geo == "pipe" else q, object))
        g, p = o.grad(q).a, q.a.item()
        u = T(np.array([g[0] + x * p + g[1] * -1, g[1] + y * p + g[0], *(p + dz for dz in g[2:])], object))
        V = T(np.array([r2 * x + y * -1, r2 * y + x] + [ONE + r2] * (n - 2), object))
    return o, s + T(np.array(r2, object)), V, q, u


@functools.lru_cache(maxsize=2)
def _plan(geo, form, explicit):
    """The discretized problem and the fields that hold the data of q and u (one for the three degrees)."""
    f = FORMS[form]
    _, a, V, _, _ = _exact(geo, 0)
    D = _domain(geo)
    rank = int(form in VECTOR)
    new = [C.Field, C.VectorField]
    # the coefficients depend on r alone (on theta on a sphere): those of a separable operator
    radial = C.Domain(D.coordsys, [b for b in D.bases if b.coord.name == ("theta" if geo == "sphere" else "r")])
    ca, cV = C.Field("a", radial), C.VectorField("V", radial)
    lq, lu, w, we = C.Field("q", D), C.VectorField("u", D), new[rank]("w", D), new[rank]("we", D)
    dq, du = C.Field("dq", D), C.VectorField("du", D)
    unknowns, eqs = [lq, lu, w], [(lq, dq), (lu, du), (w - f(C, ca, cV, lq, lu), 0)]
    ncc = {ca: _values(geo, a), cV: _values(geo, V)}
    if explicit:
        unknowns.append(we)
        eqs.append((we, f(C, ca, cV, dq, du)))
    if geo == "shell, degrees coupled":
        ez = C.VectorField("ez", C.Domain(D.coordsys, [b for b in D.bases if b.coord.name == "theta"]))
        turned = C.VectorField("turned", D)
        unknowns.append(turned)
        eqs.append((turned - C.cross(ez, lu), 0))
        ncc[ez] = lambda P, th, R: np.array([0 * th, -np.sin(th), np.cos(th) + 0 * P])
    pb = C.LBVP(unknowns)
    for eq in eqs:
        pb.add_equation(eq)
    used = {x for lhs, rhs in eqs for e in (lhs, rhs) if not isinstance(e, int) for x in e.free_fields()}
    plan = discretize(pb, ncc={k: v for k, v in ncc.items() if k in used})
    assert getattr(plan, "coupled", False) == (geo in ("shell, degrees coupled", "sphere"))
    return plan, dq, du


def errors(geo, form, degree, explicit=True):
    """Largest relative error of ``form`` in the matrices and on the explicit side, on the grid; on a sphere,
    the difference between the two."""
    f = FORMS[form]
    o, a, V, q, u = _exact(geo, degree)
    plan, dq, du = _plan(geo, form, explicit)
    sol = plan.solve({dq: _values(geo, q), du: _values(geo, u)})
    grid = np.meshgrid(*plan.space.grids(False), indexing="ij")
    true = sol.grid("we") if geo == "sphere" else _values(geo, f(o, a, V, q, u))(*grid)
    size = max(np.abs(true).max(), np.abs(_values(geo, q)(*grid)).max())
    return [np.abs(sol.grid(name) - true).max() / size for name in ("w", "we")[:1 + explicit]]


@pytest.mark.parametrize("degree", [0, 1, 2])
@pytest.mark.parametrize("geo,form", [c for c in CASES if not refused(*c)])
def test_derivative_of_a_product(geo, form, degree):
    # rounding grows by about N^2 with each derivative, N = 16 modes along r, the same on both sides: 1.5e-11 for
    # two derivatives, 4e-9 for three, 1e-6 for four, times 20. A lost term of the frame is 5e-2 or more
    derivatives = 2 + form.count("grad(grad(") + form.count("div(div(")
    bar = max(1e-9, 20 * np.finfo(float).eps * 16.0 ** (2 * derivatives))
    assert max(errors(geo, form, degree, explicit=(geo, form) not in IMPLICIT_ONLY)) < bar


@pytest.mark.parametrize("geo,form", [c for c in CASES if refused(*c)])
def test_what_is_not_implemented_is_refused(geo, form):
    with pytest.raises(DiscretizationError):
        errors(geo, form, 1, explicit=False)
