"""Exact fields of the resolution survey (res54) and their evaluation, NumPy and SciPy only.

``Jet`` carries a function of Cartesian coordinates with its gradient and Hessian, so that the forcing
of ``lap(u) - c u = f`` follows from the product and chain rules, without a symbolic step and without
Conatus. ``refine`` evaluates a computed field on a finer grid: the exact interpolant of the expansion
of each axis through its grid values (polynomial, trigonometric, Hermite or Laguerre).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ive, kve

TWO_PI = 2 * np.pi


# ------------------------------------------------------------------------------------ jets
class Jet:
    def __init__(self, v, g, h):
        self.v, self.g, self.h = v, g, h

    @classmethod
    def coord(cls, X, i):
        d = len(X)
        z, one = np.zeros_like(X[i]), np.ones_like(X[i])
        return cls(X[i], [one if j == i else z for j in range(d)], [[z] * d for _ in range(d)])

    def __add__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.v + o, self.g, self.h)
        d = range(len(self.g))
        return Jet(self.v + o.v, [self.g[i] + o.g[i] for i in d],
                   [[self.h[i][j] + o.h[i][j] for j in d] for i in d])
    __radd__ = __add__

    def __mul__(self, o):
        d = range(len(self.g))
        if not isinstance(o, Jet):
            return Jet(self.v * o, [a * o for a in self.g], [[a * o for a in r] for r in self.h])
        return Jet(self.v * o.v, [self.v * o.g[i] + self.g[i] * o.v for i in d],
                   [[self.v * o.h[i][j] + self.g[i] * o.g[j] + self.g[j] * o.g[i] + self.h[i][j] * o.v
                     for j in d] for i in d])
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return -self + o

    def of(self, f, f1, f2):
        """F(self) from the values of F, F' and F''."""
        d = range(len(self.g))
        return Jet(f, [f1 * self.g[i] for i in d],
                   [[f2 * self.g[i] * self.g[j] + f1 * self.h[i][j] for j in d] for i in d])

    def exp(self):
        e = np.exp(self.v)
        return self.of(e, e, e)

    def cos(self):
        c, s = np.cos(self.v), np.sin(self.v)
        return self.of(c, -s, -c)

    def sin(self):
        c, s = np.cos(self.v), np.sin(self.v)
        return self.of(s, c, -s)

    def tanh(self):
        t = np.tanh(self.v)
        q = 1 - t * t
        return self.of(t, q, -2 * t * q)

    def power(self, a):
        """self**a, for a positive value."""
        s = self.v
        return self.of(s ** a, a * s ** (a - 1), a * (a - 1) * s ** (a - 2))

    def cube(self):
        """|self|**3: its second derivative has a kink, its third a jump."""
        s = np.abs(self.v)
        return self.of(s ** 3, 3 * self.v * s, 6 * s)

    def lap(self):
        return sum(self.h[i][i] for i in range(len(self.g)))

    def lap_unit_sphere(self, X):
        """Laplace-Beltrami operator of the restriction to |x| = 1."""
        d = range(3)
        return (self.lap() - sum(X[i] * X[j] * self.h[i][j] for i in d for j in d)
                - 2 * sum(X[i] * self.g[i] for i in d))


# ------------------------------------------------------------------------------------ geometries
CART1 = ("periodic", "walls", "compound", "sincos", "line", "half", "map_line", "map_half")
CART2 = ("box2d", "mapped")
CURVED = ("disk", "annulus", "sphere", "pipe", "ball", "shell")
NAMES = {"periodic": ("x",), "line": ("x",), "half": ("y",), "map_line": ("y",), "map_half": ("y",),
         "walls": ("z",), "compound": ("z",), "sincos": ("z",), "box2d": ("x", "z"), "mapped": ("x", "z"),
         "disk": ("phi", "r"), "annulus": ("phi", "r"), "sphere": ("phi", "theta"),
         "pipe": ("phi", "r", "z"), "ball": ("phi", "theta", "r"), "shell": ("phi", "theta", "r")}
BUMP = 0.1                       # the mapped box: z from BUMP cos x to 1
SCALE = {"line": 1.0, "half": 0.5}                            # declared scale of the unbounded axes


def cartesian(geom, q):
    """Cartesian coordinates (arrays of one shape) of the points of coordinates ``q``."""
    q = np.broadcast_arrays(*[np.asarray(a, float) for a in q])
    if geom in ("disk", "annulus", "pipe"):
        return [q[1] * np.cos(q[0]), q[1] * np.sin(q[0]), *q[2:]]
    if geom in ("sphere", "ball", "shell"):
        r = q[2] if len(q) == 3 else 1.0
        return [r * np.sin(q[1]) * np.cos(q[0]), r * np.sin(q[1]) * np.sin(q[0]), r * np.cos(q[1])]
    return list(q)


def frame(geom, q):
    """Unit vectors along the coordinates, in Cartesian components: e[coordinate][component]."""
    q = np.broadcast_arrays(*[np.asarray(a, float) for a in q])
    o, one = np.zeros_like(q[0]), np.ones_like(q[0])
    if geom in ("disk", "annulus", "pipe"):
        c, s = np.cos(q[0]), np.sin(q[0])
        e = [[-s, c], [c, s]]
        return e if geom != "pipe" else [e[0] + [o], e[1] + [o], [o, o, one]]
    if geom in ("ball", "shell"):
        c, s, ct, st = np.cos(q[0]), np.sin(q[0]), np.cos(q[1]), np.sin(q[1])
        return [[-s, c, o], [ct * c, ct * s, -st], [st * c, st * s, ct]]
    return [[one if i == j else o for j in range(len(q))] for i in range(len(q))]


# ------------------------------------------------------------------------------------ the fields
def _dot(n, c, d):
    return sum((c[i] * n[i] for i in range(1, d)), c[0] * n[0])


def coordinate_like(geom, p, c):
    """A smooth coordinate that crosses 0 inside the domain."""
    if geom == "periodic":
        return (c[0] - p["x0"]).sin()
    if geom in ("walls", "compound"):
        return c[0] - p["z0"]
    if geom == "sincos":
        return (c[0] * np.pi).cos() - np.cos(np.pi * p["z0"])
    if geom in ("line", "map_line"):
        return c[0] - (p["z0"] - 0.5)
    if geom in ("half", "map_half"):
        return c[0] - (0.5 + p["z0"])
    if geom in CART2:
        return c[1] - 0.1 * c[0].sin() - p["z0"]
    if geom == "pipe":
        return _dot(p["n"], c, 2) + 0.1 * c[2].sin() - (p["z0"] - 0.5)
    return _dot(p["n"], c, len(c)) - (p["z0"] - 0.5)


def distance2(geom, p, c):
    """Squared distance to a point inside the domain (periodic axes: 2 - 2 cos)."""
    if geom in CART1:
        s = coordinate_like(geom, p, c)
        return s * s if geom != "periodic" else 2.0 - 2.0 * (c[0] - p["x0"]).cos()
    if geom in CART2:
        return (c[1] - p["z0"]) * (c[1] - p["z0"]) + 2.0 - 2.0 * (c[0] - p["x0"]).cos()
    rad = {"disk": 0.4, "ball": 0.4, "pipe": 0.4, "sphere": 1.0}.get(geom, 1.5)
    d = 2 if geom in ("disk", "annulus", "pipe") else 3
    out = sum(((c[i] - rad * p["n"][i]) * (c[i] - rad * p["n"][i]) for i in range(1, d)),
              (c[0] - rad * p["n"][0]) * (c[0] - rad * p["n"][0]))
    return out + 2.0 - 2.0 * (c[2] - p["x0"]).cos() if geom == "pipe" else out


def wall_distance(geom, p, c):
    """A smooth coordinate that is 0 on one wall (a pole of the sphere) and positive inside."""
    if geom in ("walls", "compound"):
        return 1.0 - c[0] if p["top"] else c[0]
    if geom == "sincos":
        return 0.5 - 0.5 * (c[0] * np.pi).cos()
    if geom in ("half", "map_half"):
        return c[0]
    if geom in CART2:
        return 1.0 - c[1]
    if geom == "periodic":
        return 1.0 - (c[0] - p["x0"]).cos()
    if geom == "sphere":
        return 1.0 - _dot(p["n"], c, 3)
    d = 2 if geom in ("disk", "annulus", "pipe") else 3
    r2 = sum((c[i] * c[i] for i in range(1, d)), c[0] * c[0])
    return (r2 - 1.0) * 0.5 if geom in ("annulus", "shell") else (1.0 - r2) * 0.5


def wall_factor(geom, c):
    """A smooth function that vanishes on every wall and is of order 1 inside (1 without a wall)."""
    if geom in ("walls", "compound"):
        return 4.0 * c[0] * (1.0 - c[0])
    if geom in ("half", "map_half"):
        return 1.0 - (-c[0]).exp()
    if geom == "box2d":
        return 4.0 * c[1] * (1.0 - c[1])
    if geom == "mapped":
        return 4.0 * (c[1] - BUMP * c[0].cos()) * (1.0 - c[1])
    if geom in ("disk", "annulus", "pipe", "ball", "shell"):
        d = 2 if geom in ("disk", "annulus", "pipe") else 3
        r2 = sum((c[i] * c[i] for i in range(1, d)), c[0] * c[0])
        return (r2 - 1.0) * (4.0 - r2) * 0.5 if geom in ("annulus", "shell") else 1.0 - r2
    return None


def smooth(geom, p, c):
    if geom == "periodic":
        return (p["a"] * (c[0] - p["x0"]).sin()).exp()
    if geom == "sincos":
        return (p["a"] * (c[0] * np.pi).cos()).exp()
    if geom in CART1:
        return (p["b"] * c[0] + p["c"]).cos()
    if geom in CART2:
        return (p["a"] * c[1]).exp() * (1.0 + 0.5 * (c[0] - p["x0"]).cos())
    d = 2 if geom in ("disk", "annulus", "pipe") else 3
    out = (p["a"] * _dot(p["n"], c, d)).exp() * (0.5 * p["b"] * _dot(p["m"], c, d) + p["c"]).cos()
    return out * (1.0 + 0.5 * c[2].cos()) if geom == "pipe" else out


def phase(geom, p, c):
    if geom == "sincos":
        return None
    if geom in CART1 or geom in CART2:
        return p["K"] * c[0] + p["c"]
    return p["K"] * _dot(p["n"], c, 2 if geom in ("disk", "annulus", "pipe") else 3) + p["c"]


def field(geom, kind, p, X, homogeneous=False):
    """The exact field ``kind`` with the drawn numbers ``p`` at the Cartesian points ``X``.
    ``homogeneous``: zero on every wall (the time-dependent and the Stokes problems)."""
    c = [Jet.coord(X, i) for i in range(len(X))]
    d = p["delta"]
    base = smooth(geom, p, c)
    if kind == "smooth":
        u = base
    elif kind == "wall":
        s = wall_distance(geom, p, c) * (1 / d)
        u = (s * (1.0 - s).exp() if homogeneous else (-s).exp()) * (0.7 + 0.3 * base)
    elif kind == "interior":
        u = (coordinate_like(geom, p, c) * (1 / d)).tanh() + 0.3 * base
    elif kind == "spike":
        u = (distance2(geom, p, c) * (-1 / d ** 2)).exp() + 0.3 * base
    elif kind == "algebraic":
        if geom in ("half", "map_half"):
            u = (1.0 + c[0]).power(-p["power"])
        else:
            u = (1.0 + distance2(geom, p, c) * (1 / d ** 2)).power(-1.0) + 0.0 * base
    elif kind == "kink":
        u = coordinate_like(geom, p, c).cube() + 0.3 * base
    elif kind == "osc":
        u = (p["K"] * np.pi * c[0]).sin() if geom == "sincos" else phase(geom, p, c).cos()
    else:
        raise ValueError(kind)
    if geom == "sincos":
        return u if kind == "osc" else u * (c[0] * np.pi).sin()
    if kind != "algebraic":
        if geom in ("line", "map_line"):
            u = u * (c[0] * c[0] * (-0.5 / p["w"] ** 2)).exp()
        if geom in ("half", "map_half"):
            u = u * (c[0] * (-1 / p["w"])).exp()
    if homogeneous and not (kind == "wall" and geom in ("disk", "ball", "pipe", "half")):
        w = wall_factor(geom, c)
        u = u if w is None else u * w
    return u


def laplacian(geom, u, X):
    return u.lap_unit_sphere(X) if geom == "sphere" else u.lap()


def layer(geom, eps, X, form="hartmann"):
    """Solutions without forcing of their own: eps^2 lap(u) - u = -1 (hartmann) or
    eps u'' - u' = -1 (advection), u = 0 on the walls; scaled Bessel functions."""
    if geom in ("walls", "compound"):
        z = X[0]
        if form == "advection":
            q = np.exp(-1 / eps)
            return z - (np.exp((z - 1) / eps) - q) / (1 - q)
        return 1 - (np.exp(-z / eps) + np.exp((z - 1) / eps)) / (1 + np.exp(-1 / eps))
    if geom in ("disk", "pipe"):
        r = np.hypot(X[0], X[1])
        return 1 - ive(0, r / eps) / ive(0, 1 / eps) * np.exp((r - 1) / eps)
    r = np.sqrt(sum(a * a for a in X))
    if geom == "ball":
        s = np.maximum(r, 1e-12) / eps
        ratio = -np.expm1(-2 * s) / s / (-np.expm1(-2 / eps) * eps)
        return 1 - ratio * np.exp((r - 1) / eps)

    def basis(t):                           # decaying from the outer wall, from the inner wall
        if geom == "annulus":
            return ive(0, t / eps) * np.exp((t - 2) / eps), kve(0, t / eps) * np.exp((1 - t) / eps)
        return np.exp((t - 2) / eps) / t, np.exp((1 - t) / eps) / t
    A = np.array([basis(1.0), basis(2.0)])
    a, b = np.linalg.solve(A / A.max(axis=0), [1.0, 1.0]) / A.max(axis=0)
    f, g = basis(r)
    return 1 - a * f - b * g


def bratu(lam, z):
    """u'' + lam e^u = 0, u(0) = u(1) = 0, the lower branch."""
    from scipy.optimize import brentq
    th = brentq(lambda t: t - np.sqrt(2 * lam) * np.cosh(t / 4), 1e-9, 4.79)
    return -2 * np.log(np.cosh((z - 0.5) * th / 2) / np.cosh(th / 4))


def burgers(nu, t, x):
    """Cole-Hopf solution of u_t + u u_x = nu u_xx, u(x, 0) = sin x, by the heat kernel."""
    s = np.linspace(-14, 14, 2801) * np.sqrt(2 * nu * t)
    x = np.asarray(x, float)[..., None]
    e = (np.cos(x - s) - 1) / (2 * nu) - s ** 2 / (4 * nu * t)
    g = np.exp(e - e.max(axis=-1, keepdims=True))
    return ((s / t) * g).sum(-1) / g.sum(-1)


# ------------------------------------------------------------------------------------ finer grid
def bary(nodes, x):
    """Matrix of the polynomial interpolation from ``nodes`` to ``x``."""
    nodes, x = np.asarray(nodes, float).ravel(), np.asarray(x, float).ravel()
    d = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(d, 1.0)
    lw = -np.log(np.abs(d)).sum(axis=1)
    w = np.prod(np.sign(d), axis=1) * np.exp(lw - lw.max())
    e = x[:, None] - nodes[None, :]
    hit = e == 0
    e[hit] = 1.0
    M = w / e
    M /= M.sum(axis=1, keepdims=True)
    rows = hit.any(axis=1)
    M[rows] = hit[rows]
    return M


def trig(nodes, x, length):
    """Matrix of the trigonometric interpolation from N (even) equispaced ``nodes``."""
    n = len(nodes)
    t = TWO_PI * (np.asarray(x)[:, None] - np.asarray(nodes)[None, :]) / length
    t = (t + np.pi) % TWO_PI - np.pi
    hit = np.abs(t) < 1e-13
    t[hit] = 1.0
    M = np.sin(n * t / 2) / (n * np.tan(t / 2))
    M[hit] = 1.0
    return M


def _hermite(n, y):
    out = np.zeros((len(y), n))
    out[:, 0] = np.pi ** -0.25 * np.exp(-y * y / 2)
    if n > 1:
        out[:, 1] = np.sqrt(2) * y * out[:, 0]
    for k in range(2, n):
        out[:, k] = np.sqrt(2 / k) * y * out[:, k - 1] - np.sqrt((k - 1) / k) * out[:, k - 2]
    return out


def _laguerre(n, y):
    out = np.zeros((len(y), n))
    out[:, 0] = np.exp(-y / 2)
    if n > 1:
        out[:, 1] = (1 - y) * out[:, 0]
    for k in range(2, n):
        out[:, k] = ((2 * k - 1 - y) * out[:, k - 1] - (k - 1) * out[:, k - 2]) / k
    return out


def through(functions, nodes, x):
    n = len(nodes)
    V = functions(n, np.asarray(nodes, float))
    return functions(n, np.asarray(x, float)) @ np.linalg.inv(V)


def along(M, a, axis):
    return np.moveaxis(np.tensordot(M, a, axes=(1, axis)), 0, axis)


def _parity(a, nodes, x, sign_part, square, axis):
    """Interpolate along an axis a field whose part ``sign_part`` = (even, odd) under the passage
    through the centre (r) or the pole (theta): even = P(s), odd = root * P(s), s = square(x)."""
    even, odd = sign_part
    root = {"r": lambda t: t, "theta": np.sin}[square]
    s = {"r": lambda t: t * t, "theta": np.cos}[square]
    M = bary(s(nodes), s(x))
    shape = [1] * a.ndim
    shape[axis] = -1
    return along(M, even, axis) + root(x).reshape(shape) * along(M, odd / root(nodes).reshape(shape), axis)


def refine(geom, a, q, fine, pieces=None, xi=None):
    """The scalar ``a`` on the product grid ``q`` (one array per coordinate) at the product grid ``fine``.
    ``pieces``: sizes of the pieces of a compound axis; ``xi``: y -> xi of a mapped axis."""
    a = np.real(np.asarray(a))
    if geom in ("disk", "pipe", "ball"):
        ax = 1 if geom != "ball" else 2
        b = np.roll(a, a.shape[0] // 2, axis=0)
        b = b if geom != "ball" else b[:, ::-1]
        a = _parity(a, q[ax], fine[ax], ((a + b) / 2, (a - b) / 2), "r", ax)
    if geom in ("sphere", "ball", "shell"):
        b = np.roll(a, a.shape[0] // 2, axis=0)
        a = _parity(a, q[1], fine[1], ((a + b) / 2, (a - b) / 2), "theta", 1)
    if geom in CURVED:
        a = along(trig(q[0], fine[0], TWO_PI), a, 0)
        if geom in ("annulus", "shell"):
            ax = a.ndim - 1
            a = along(bary(q[ax], fine[ax]), a, ax)
        return along(trig(q[2], fine[2], TWO_PI), a, 2) if geom == "pipe" else a
    if geom == "box2d":
        return along(bary(q[1], fine[1]), along(trig(q[0], fine[0], TWO_PI), a, 0), 1)
    if geom == "periodic":
        return trig(q[0], fine[0], TWO_PI) @ a
    if geom == "sincos":                          # the doubled period of a boundary-value solution
        return trig(q[0], fine[0], 2.0) @ a
    if geom == "walls":
        return bary(q[0], fine[0]) @ a
    if geom == "compound":
        out, lo = np.empty(len(fine[0])), 0
        for n, below in zip(pieces, (True, False), strict=True):
            sel = (fine[0] <= 0.5) == below
            out[sel] = bary(q[0][lo:lo + n], fine[0][sel]) @ a[lo:lo + n]
            lo += n
        return out
    if geom in ("line", "half"):
        s = SCALE[geom]
        return through(_hermite if geom == "line" else _laguerre, q[0] / s, fine[0] / s) @ a
    return bary(xi(q[0]), xi(fine[0])) @ a


def fine_axis(lo, hi, n, near=()):
    """Equispaced and wall-clustered points of [lo, hi], and points around the centres ``near``."""
    t = 0.5 * (lo + hi) - 0.5 * (hi - lo) * np.cos(np.pi * np.arange(n + 1) / n)
    x = [np.linspace(lo, hi, n + 1), t] + [np.linspace(c - 5 * d, c + 5 * d, 81) for c, d in near]
    x = np.unique(np.concatenate(x))
    return x[(x >= lo) & (x <= hi)]
