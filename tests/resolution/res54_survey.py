"""Survey res54: how often a computed result is wrong without a message, and right with one.

    python res54_survey.py list                         the cases (no Conatus import)
    python res54_survey.py run K OF SECONDS OUT.jsonl   the share K of OF, stopped after SECONDS
    python res54_survey.py table OUT.jsonl ...          the tables
    python res54_survey.py one CASE                     one case, printed in full

Written and committed before any run. Every number of a case comes from a generator seeded by SEED and
the name of the case, so that adding or removing a case changes no other.

What counts
  error     largest error over a grid finer than the computation, against a closed form, over the
            largest distance of the exact unknown from its mean (one figure per unknown; a vector is one
            unknown, a pressure is compared up to a constant; an eigenvalue relative to its modulus).
            Vectors on curved geometries are compared on the grid of the solution.
  warned    a Python warning about accuracy, or a refusal (typed exception, Newton not converged)
  marked    no warning, but explain() withdraws its judgement ("not judged", UNDER-RESOLVED...), or the
            eigenvalue is in res.unresolved or flagged
  silent    neither
Bars, fixed before the run
  WRONG = 1e-2    false "resolved": error above it and not warned. Bar: 0 silent. Counted at 1e-3 too.
  RIGHT = 1e-4    false "not resolved": error below it and warned. Reported, no bar. Counted at 1e-6 too.
  between the two, no verdict is called false.
Counted apart, never removed: unknowns with N <= 20 along an axis, data with a kink or a power law
(known limits), directions said not to be judged.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import math
import os
import re
import signal
import sys
import time
import warnings
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import res54_fields as F                                                    # noqa: E402

SEED = int(os.environ.get("RES54_SEED", 54))        # 54: tuning; the held-out draws use another one
WRONG, WRONG_LOW = 1e-2, 1e-3
RIGHT, RIGHT_LOW = 1e-4, 1e-6
OFFSET = 1e8
CASE_SECONDS = 90
SIZES = {
    "periodic": [16, 32, 64, 128, 256], "walls": [12, 24, 48, 96, 192], "sincos": [12, 24, 48, 96, 192],
    "compound": [(8, 8), (12, 12), (24, 24), (48, 48), (96, 96)], "line": [12, 24, 48, 96, 128],
    "half": [12, 24, 48, 96, 128], "map_line": [16, 32, 48, 64, 96], "map_half": [16, 32, 48, 64, 96],
    "box2d": [(8, 8), (16, 16), (32, 32), (64, 48), (96, 96)],
    "mapped": [(8, 8), (12, 12), (16, 16), (24, 20), (32, 28)],
    "disk": [(8, 8), (16, 12), (32, 24), (48, 32), (96, 64)],
    "annulus": [(8, 8), (16, 12), (32, 24), (48, 32), (96, 64)],
    "sphere": [(8, 6), (16, 10), (32, 18), (64, 34), (96, 50)],
    "pipe": [(8, 6, 8), (12, 10, 12), (16, 12, 16), (24, 16, 24), (32, 24, 32)],
    "ball": [(8, 6, 8), (12, 8, 12), (16, 10, 16), (24, 14, 20), (32, 18, 28)],
    "shell": [(8, 6, 8), (12, 8, 12), (16, 10, 16), (24, 14, 20), (32, 18, 28)]}
KINDS = ("smooth", "wall", "interior", "spike", "algebraic", "kink", "osc", "small", "offset")
LAYERED = ("walls", "compound", "disk", "annulus", "pipe", "ball", "shell")
#: how ordinary a kind of problem is, most ordinary first: the order of the list of silent cases
ORDINARY = ("unforced", "eigen", "decay", "burgers", "bratu", "smooth", "stokes", "wall", "interior", "algebraic",
            "spike", "osc", "small", "offset", "kink")
ACCURACY = ("UnderResolvedWarning", "InitialDataWarning", "ResolutionWarning", "CorrectnessWarning",
            "NCCResolutionWarning", "IllPosedWarning")
WITHDRAWN = re.compile(r"UNDER-RESOLVED|under-resolved at|SLOW DECAY|INPUT DATA NOT RESOLVED|NOT JUDGED|not judged|"
                       r"not run \(|not available for this plan|non-finite|without two estimates|WARNING")
PDE = {"lbvp", "nlbvp", "ivp", "start", "stokes", "stokes_ivp"}


# ------------------------------------------------------------------------------------ the cases
def cases():
    """[(name, geometry, problem, kind, index of N)], the first draws of everything first."""
    rows = []

    def add(draw, geom, problem, kind):
        rows.extend((draw, f"{geom}/{problem}/{kind}/{draw}/{i}", geom, problem, kind, i) for i in range(5))
    for geom in SIZES:
        one = geom in F.CART1
        for kind in KINDS:
            if (kind == "wall" and geom in ("line", "map_line")) or (
                    kind == "offset" and geom in ("sincos", "line", "half", "map_line", "map_half")):
                continue
            for draw in range(4 if one else 2):
                add(draw, geom, "lbvp", kind)
        for kind in ("smooth", "wall", "interior", "spike", "kink"):
            if geom in ("map_line", "map_half") or (kind == "wall" and geom == "line"):
                continue
            for draw in range(2 if one else 1):
                add(draw, geom, "ivp", kind)
                if kind != "kink":
                    add(draw, geom, "start", kind)
    for geom in LAYERED:
        for draw in range(4 if geom in F.CART1 else 2):
            add(draw, geom, "lbvp", "unforced")
    for draw in range(4):
        add(draw, "walls", "lbvp", "unforced-advection")
        add(draw, "walls", "nlbvp", "bratu")
        add(draw, "periodic", "ivp", "burgers")
        for geom in ("walls", "disk", "ball"):
            if draw < 2:
                add(draw, geom, "ivp", "decay")
    for geom in ("walls", "compound"):
        for kind in ("smooth", "wall", "interior", "spike", "algebraic", "kink"):
            for draw in range(3):
                add(draw, geom, "nlbvp", kind)
    for geom in ("box2d", "mapped", "disk", "annulus", "pipe", "ball", "shell"):
        for kind in ("smooth", "wall", "interior"):
            add(0, geom, "stokes", "stokes-" + kind)
            if geom != "mapped":
                add(0, geom, "stokes_ivp", "stokes-" + kind)
    for name in EIGEN:
        for i in range(5):
            for how in ("plain", "drift") if not name.startswith("sincos") else ("plain",):
                rows.append((0, f"{name}/evp/{how}/0/{i}", EIGEN[name][0], "evp", name, i))
    rows.sort(key=lambda r: r[0])                  # stable: the first draws of every family run first
    return [r[1:] for r in rows]


def draw(name, geom, kind):
    """The numbers of a case, the same at its five resolutions."""
    rng = np.random.default_rng([SEED, zlib.crc32(name.rsplit("/", 1)[0].encode())])
    dim = len(F.NAMES[geom])
    lo, hi = (0.1, 2.0) if geom in ("line", "half", "map_line", "map_half") else \
        {1: (2e-3, 0.3), 2: (0.02, 0.5), 3: (0.08, 0.6)}[dim]

    def unit(d):
        v = rng.normal(size=d)
        return (v / np.linalg.norm(v)).tolist()
    nd = 2 if geom in ("disk", "annulus", "pipe") else 3
    p = {"delta": math.exp(rng.uniform(math.log(lo), math.log(hi))), "a": rng.uniform(-1, 1), "b": rng.uniform(1, 4),
         "c": rng.uniform(0, 3), "x0": rng.uniform(0, 6), "z0": rng.uniform(0.2, 0.8), "n": unit(nd), "m": unit(nd),
         "w": rng.uniform(0.7, 2), "top": bool(rng.integers(2)), "power": rng.uniform(0.5, 3), "near": rng.uniform(0.8, 1.25),
         "A": 10.0 ** rng.uniform(2, 12), "coupled": bool(rng.integers(2)), "helm": bool(rng.integers(2)),
         "neumann": bool(rng.integers(2)), "inner": ["wall", "interior", "spike"][rng.integers(3)],
         "eps": math.exp(rng.uniform(math.log(0.002 if dim == 1 else 0.01), math.log(0.1 if dim == 1 else 0.2))),
         "lam": rng.uniform(0.5, 3.4), "nu": [0.05, 0.02, 0.01, 0.005][rng.integers(4)], "mode": int(rng.integers(1, 9)),
         "L": [1.0, 2.0, 4.0][rng.integers(3)], "tanmap": bool(rng.integers(2)), "p_size": 10.0 ** rng.uniform(-1, 2)}
    n = SIZES[geom][2]
    n0 = n if isinstance(n, int) else n[0]
    cut = {"periodic": n0 / 2, "walls": 2 * n0, "compound": 4 * n0, "sincos": n0, "line": math.sqrt(2 * n0), "half": 2.0,
           "map_line": 4.0, "map_half": 4.0, "annulus": n0 / 4, "shell": n0 / 4}.get(geom, n0 / 2)
    k = p["near"] * cut
    p["K"] = float(round(k)) if geom in ("periodic", "sincos", "box2d", "mapped") else k
    if p["inner"] == "wall" and geom in ("line", "map_line"):
        p["inner"] = "interior"
    return p


# ------------------------------------------------------------------------------------ Conatus side
def _arguments(geom, fn):
    """fn(*coordinates) as a callable whose arguments have the names of the coordinates."""
    names = ", ".join(F.NAMES[geom])
    scope = {"fn": fn}
    exec(f"def g({names}):\n    return fn({names})", scope)
    return scope["g"]


def geometry(geom, p):
    import conatus as cn
    P = F.TWO_PI
    return {"periodic": lambda: cn.Box(x=cn.periodic(P)), "walls": lambda: cn.Box(z=cn.walls(0, 1)),
            "compound": lambda: cn.Box(z=cn.walls(0, 0.5, 1)), "sincos": lambda: cn.Box(z=cn.walls(0, 1, basis="sincos")),
            "line": lambda: cn.Box(x=cn.line(scale=F.SCALE["line"])), "half": lambda: cn.Box(y=cn.half_line(scale=F.SCALE["half"])),
            "box2d": lambda: cn.Box(x=cn.periodic(P), z=cn.walls(0, 1)),
            "mapped": lambda: cn.MappedBox(x=cn.periodic(P), z=cn.between(bottom=lambda x: F.BUMP * np.cos(x), top=1.0)),
            "disk": lambda: cn.Disk(1.0), "annulus": lambda: cn.Annulus(1.0, 2.0), "sphere": lambda: cn.Sphere(1.0),
            "pipe": lambda: cn.Pipe(1.0, P), "ball": lambda: cn.Ball(1.0), "shell": lambda: cn.Shell(1.0, 2.0)}[geom]()


def walls_of(geom):
    """[(boundary, {coordinate index: value})]"""
    return {"walls": [("bottom", {0: 0.0}), ("top", {0: 1.0})], "compound": [("bottom", {0: 0.0}), ("top", {0: 1.0})],
            "sincos": [("bottom", {0: 0.0}), ("top", {0: 1.0})], "half": [("wall", {0: 0.0})],
            "box2d": [("bottom", {1: 0.0}), ("top", {1: 1.0})], "mapped": [("bottom", None), ("top", {1: 1.0})],
            "disk": [("wall", {1: 1.0})], "pipe": [("wall", {1: 1.0})], "ball": [("wall", {2: 1.0})],
            "annulus": [("inner", {1: 1.0}), ("outer", {1: 2.0})],
            "shell": [("inner", {2: 1.0}), ("outer", {2: 2.0})]}.get(geom, [])


def size_of(geom, n):
    if geom == "compound":
        return {"z": n}
    return n


class Problem:
    """One model with the exact value of each unknown, built from the numbers of the case."""

    def __init__(self, geom, problem, kind, p):
        self.geom, self.problem, self.kind, self.p = geom, problem, kind, p
        self.exact = {}              # name -> function of the coordinate arrays (vector: (d, ...))
        self.near = []               # centres and widths of thin features of 1-D problems
        self.time = 0.0
        self.steps, self.dt = 0, 0.0
        self.initial = {}
        self.guess = {}

    # one exact scalar: a function of the coordinates returning a Jet
    def jet(self, kind, homogeneous=False, scale=1.0, offset=0.0):
        g, p = self.geom, self.p

        def J(*q):
            X = F.cartesian(g, q)
            return F.field(g, kind, p, X, homogeneous) * scale + offset, X
        return J


def _scalar(P, m, name, J, c, suffix="", source=""):
    """Unknown ``name`` = J with lap(name) - c name (+ source) = f and its wall conditions."""
    g = P.geom
    extra = P.extra if source else None

    def f(*q):
        u, X = J(*q)
        out = F.laplacian(g, u, X) - c * u.v
        return out + extra(*q) if extra else out
    m.given(**{"f" + suffix: _arguments(g, f)})
    P.exact[name] = lambda *q: J(*q)[0].v
    text = f"lap({name})" + (f" - {name}" if c else "") + source + f" = f{suffix}"
    return text, lambda: _walls(P, m, name, J, suffix)


def _on_wall(J, height):
    """x -> J on the wall z = height(x) (one argument: its name is the coordinate the library reads)."""
    def value(x):
        x = np.asarray(x, float)
        return J(x, height(x))[0].v
    return value


def _walls(P, m, name, J, suffix):
    g, p = P.geom, P.p
    for i, (b, where) in enumerate(walls_of(g)):
        d = f"g{i}{suffix}"
        if g == "sincos":
            m.at(b, f"{name} = 0")
        elif g in ("walls", "compound", "half"):
            u = J(np.array([where[0]]))[0]
            flux = p["neumann"] and i == 1 and P.problem in ("lbvp", "nlbvp")
            m.given(**{d: float((u.g[0] if flux else u.v)[0])})
            m.at(b, f"dz({name}) = {d}" if flux else f"{name} = {d}")
        elif g == "box2d":
            m.given(**{d: _on_wall(J, np.zeros_like if where[1] == 0 else np.ones_like)})
            m.at(b, f"{name} = {d}")
        elif g == "mapped":
            m.at(b, **{name: _on_wall(J, np.ones_like if where else lambda x: F.BUMP * np.cos(x))})
        else:
            m.given(**{d: _arguments(g, lambda *q: J(*q)[0].v)})
            m.at(b, f"{name} = {d}")


def build(name, geom, problem, kind, p, n):
    import conatus as cn
    P = Problem(geom, problem, kind, p)
    if geom in ("map_line", "map_half"):
        return P, None
    m = cn.Model(geometry(geom, p), name="survey", **({"eps": p["eps"]} if kind.startswith("unforced") else {}),
                 **({"kap": 1 / p["A"]} if kind == "small" and p["coupled"] else {}),
                 **({"nu": p["nu"]} if kind == "burgers" else {}), **({"lam": p["lam"]} if kind == "bratu" else {}))
    free = geom in ("periodic", "line", "sphere")
    if kind.startswith("stokes"):
        return _stokes(P, m, kind.split("-")[1])
    m.scalar("u")
    if kind.startswith("unforced"):
        form = "advection" if "advection" in kind else "hartmann"
        m.equations("eps*lap(u) - dz(u) = -1" if form == "advection" else "eps*eps*lap(u) - u = -1")
        for b, _ in walls_of(geom):
            m.at(b, "u = 0")
        P.exact["u"] = lambda *q: F.layer(geom, p["eps"], F.cartesian(geom, q), form)
        P.near = [(0.0, p["eps"]), (1.0, p["eps"])]
        return P, m
    if kind == "bratu":
        m.equations("lap(u) + lam*exp(u) = 0")
        m.at("walls", "u = 0")
        P.exact["u"] = lambda z: F.bratu(p["lam"], z)
        P.guess["u"] = lambda z: 0.0 * z
        return P, m
    if kind == "burgers":
        m.equations("dt(u) - nu*lap(u) = -u*dx(u)")
        P.time, P.steps, P.dt = 1.5, 750, 2e-3
        P.exact["u"] = lambda x: F.burgers(p["nu"], P.time, x)
        P.initial["u"] = lambda x: np.sin(x)
        P.near = [(math.pi, 4 * p["nu"])]
        return P, m
    if kind == "decay":
        from scipy.special import jn_zeros
        k = p["mode"]
        rate = float(jn_zeros(0, k)[-1]) if geom == "disk" else k * math.pi

        def shape(*q):
            if geom == "disk":
                from scipy.special import j0
                return j0(rate * q[1]) + 0 * q[0]
            if geom == "ball":
                return np.sinc(k * q[2]) + 0 * q[0] + 0 * q[1]
            return np.sin(rate * q[0])
        m.equations("dt(u) - lap(u) = 0")
        m.at("wall" if geom != "walls" else "walls", "u = 0")
        P.steps, P.dt = 50, 0.02 / rate ** 2
        P.exact["u"] = lambda *q: math.exp(-50 * 0.02) * shape(*q)
        P.initial["u"] = _arguments(geom, shape)
        return P, m
    P.near = [(p["z0"], p["delta"]), (0.0, p["delta"]), (1.0, p["delta"])]
    if problem in ("ivp", "start"):
        J = P.jet(kind, homogeneous=True)
        lap = _arguments(geom, lambda *q: F.laplacian(geom, *J(*q)))
        m.given(f=_arguments(geom, lambda *q: -lap(*q)))
        if problem == "ivp":                       # from rest: u = (1 - exp(-4 t)) U
            m.given(h=_arguments(geom, lambda *q: 4 * J(*q)[0].v + lap(*q)))
            m.equations("dt(u) - lap(u) = f + exp(-4*t)*h")
            P.steps, P.dt = 100, 5e-3
            P.exact["u"] = lambda *q: (1 - math.exp(-4 * 0.5)) * J(*q)[0].v
        else:                                      # started on its steady state
            m.equations("dt(u) - lap(u) = f")
            P.steps, P.dt = 40, 5e-3
            P.exact["u"] = lambda *q: J(*q)[0].v
            P.initial["u"] = _arguments(geom, P.exact["u"])
        for b, _ in walls_of(geom):
            m.at(b, "u = 0")
        return P, m
    if problem == "nlbvp":
        J = P.jet(kind)
        m.given(f=lambda z: J(z)[0].lap() - J(z)[0].v ** 2)
        m.equations("lap(u) - u*u = f")
        P.exact["u"] = lambda z: J(z)[0].v
        P.guess["u"] = lambda z: J(z)[0].v + 0.1 * z * (1 - z)
        _walls(P, m, "u", J, "")
        return P, m
    c = 1 if free or geom in ("half", "sincos") or p["helm"] or p["neumann"] else 0
    if kind == "small":
        m.scalar("w")
        big = P.jet("smooth", scale=p["A"])
        J = P.jet(p["inner"])
        P.extra = lambda *q: big(*q)[0].v / p["A"]
        t1, w1 = _scalar(P, m, "u", J, c, source=" + kap*w" if p["coupled"] else "")
        t2, w2 = _scalar(P, m, "w", big, 1, suffix="w")
        m.equations(t1, t2)
        w1()
        w2()
        return P, m
    if kind == "offset":
        J = P.jet(p["inner"] if p["helm"] else "smooth", offset=OFFSET)
    else:
        J = P.jet(kind)
    text, walls = _scalar(P, m, "u", J, c)
    m.equations(text)
    walls()
    return P, m


# ------------------------------------------------------------------------------------ Stokes
def _stokes(P, m, kind):
    """-lap(u) + grad(p) = f, div(u) = 0, u = 0 on the walls, u = curl of a stream function with a
    double zero on each wall; in time from rest, both multiplied by 1 - exp(-4 t)."""
    import sympy as sp
    g, p = P.geom, P.p
    x, y, z = s = sp.symbols("x y z", real=True)
    flat = g in F.CART2
    var = (x, z) if flat else ((x, y) if g in ("disk", "annulus") else s)
    r2 = x * x + y * y + (z * z if g in ("ball", "shell") else 0)
    if flat:
        W = (z - (F.BUMP * sp.cos(x) if g == "mapped" else 0)) * (1 - z) * 4
        q, dist, along = z - sp.Float(p["z0"]) - sp.sin(x) / 10, 1 - z, 1 + sp.cos(x - p["x0"]) / 2
    else:
        W = (r2 - 1) * (4 - r2) / 2 if g in ("annulus", "shell") else 1 - r2
        nd = 2 if g in ("disk", "annulus", "pipe") else 3
        q = sum(p["n"][i] * s[i] for i in range(nd)) - (p["z0"] - 0.5) + (sp.sin(z) / 10 if g == "pipe" else 0)
        dist, along = (r2 - 1) / 2 if g in ("annulus", "shell") else (1 - r2) / 2, 1 + q / 3
    d = p["delta"]
    base = sp.cos(p["b"] * q / 2 + p["c"]) * along
    shape = {"smooth": base, "wall": base + 2 * sp.exp(-dist / d), "interior": sp.tanh(q / d) + base / 3}
    psi = W ** 2 * shape[kind if kind != "interior" else "smooth"]
    pr = p["p_size"] * shape[kind if kind != "wall" else "smooth"]           # "interior": the pressure only
    if flat:
        U = [sp.diff(psi, z), -sp.diff(psi, x)]
    elif len(var) == 2:
        U = [sp.diff(psi, y), -sp.diff(psi, x)]
    elif g == "pipe":
        U = [sp.Integer(0), sp.diff(psi, z), -sp.diff(psi, y)]
    else:
        U = [sp.diff(psi, y), -sp.diff(psi, x), sp.Integer(0)]
    f = [-sum(sp.diff(a, v, 2) for v in var) + sp.diff(pr, v2) for a, v2 in zip(U, var, strict=True)]
    fu, ff, fp = (sp.lambdify(var, e, "numpy", cse=True) for e in (U, f, pr))

    def vector(fn, *q):
        X, e = F.cartesian(g, q), F.frame(g, q)
        v = [np.broadcast_to(np.asarray(a, float), X[0].shape) for a in fn(*X)]
        return np.stack([sum(e[i][j] * v[j] for j in range(len(v))) for i in range(len(v))])
    m.velocity("u")
    m.pressure("p")
    size = 1.0
    m.given(f=_arguments(g, lambda *q: vector(ff, *q)), rank=1)
    if P.problem == "stokes":
        m.equations("-lap(u) + grad(p) = f", "div(u) = 0")
    else:
        m.given(h=_arguments(g, lambda *q: 4 * vector(fu, *q) - vector(ff, *q)), rank=1)
        m.equations("dt(u) - lap(u) + grad(p) = f + exp(-4*t)*h", "div(u) = 0")
        P.steps, P.dt, size = 100, 5e-3, 1 - math.exp(-2.0)
    for b, _ in walls_of(g):
        m.at(b, u=0)
    P.exact["u"] = lambda *q: size * vector(fu, *q)
    P.exact["p"] = lambda *q: size * np.broadcast_to(np.asarray(fp(*F.cartesian(g, q)), float), np.broadcast(*q).shape)
    return P, m


# ------------------------------------------------------------------------------------ mapped lines (expert layer)
def solve_mapped_line(P, n):
    from conatus.expert import LBVP, CartesianCoordinates, Domain, Field, diff, discretize, interp
    from conatus.ir.maps import MappedChebyshev, RationalMap, TanhMap, TanMap
    g, p, kind = P.geom, P.p, P.kind
    mp = RationalMap(p["L"]) if g == "map_half" else (TanMap if p["tanmap"] else TanhMap)(p["L"])
    P.xi = np.vectorize(mp._xi) if g == "map_half" else mp._xi
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, n, mp, dealias=1)])
    names = ["u", "w"] if kind == "small" else ["u"]
    jets = {"u": P.jet(p["inner"] if kind == "small" else kind), "w": P.jet("smooth", scale=p["A"])}
    fields = {a: (Field(a, D), Field("F" + a, D)) for a in names}
    pb = LBVP([fields[a][0] for a in names])
    couple = kind == "small" and p["coupled"]
    data = {}
    for a in names:
        v, f = fields[a]
        lhs = -diff(diff(v, y), y) + v
        if a == "u" and couple:
            lhs = lhs + (1 / p["A"]) * fields["w"][0]
        pb.add_equation((lhs, f))

        def rhs(t, a=a):
            ok = np.isfinite(t)
            s = np.where(ok, t, 0.0)
            with np.errstate(all="ignore"):
                u = jets[a](s)[0]
                out = u.v - u.lap() + (jets["w"](s)[0].v / p["A"] if a == "u" and couple else 0.0)
            return np.where(ok & np.isfinite(out), out, 0.0)
        data[f] = rhs
        P.exact[a] = lambda t, a=a: jets[a](t)[0].v
    for i, a in enumerate(names):
        v = fields[a][0]
        left = 0.0 if g == "map_line" else float(jets[a](np.array([0.0]))[0].v[0])
        pb.add_bc((interp(v, y, D.bases[0].bounds[0]), left), (interp(v, y, D.bases[0].bounds[1]), 0.0), into=i)
    return discretize(pb).solve(data)


# ------------------------------------------------------------------------------------ eigenvalues
def _heat(k2=0.0):
    return lambda c: -k2 - (np.arange(1, 60) * math.pi) ** 2


def _roots(fn, lo, hi, n):
    """The first n simple zeros of fn on (lo, hi)."""
    from scipy.optimize import brentq
    x = np.linspace(lo, hi, 20001)
    v = fn(x)
    out = [brentq(fn, a, b, xtol=1e-14) for a, b, s, t in zip(x[:-1], x[1:], v[:-1], v[1:], strict=True)
           if np.isfinite(s) and np.isfinite(t) and s * t < 0 and abs(s) + abs(t) < 1e3]
    return np.array(out[:n])


def _bessel(m, kz=0.0):
    from scipy.special import jn_zeros
    return lambda c: -(jn_zeros(m, 30) ** 2 + kz ** 2)


def _annulus(m):
    from scipy.special import jv, yv
    return lambda c: -_roots(lambda k: jv(m, k) * yv(m, 2 * k) - jv(m, 2 * k) * yv(m, k), 0.5, 60, 15) ** 2


def _spherical(ell, shell=False):
    from scipy.special import spherical_jn, spherical_yn
    if shell:
        return lambda c: -_roots(lambda k: (spherical_jn(ell, k) * spherical_yn(ell, 2 * k)
                                            - spherical_jn(ell, 2 * k) * spherical_yn(ell, k)) * k * k, 0.5, 60, 15) ** 2
    return lambda c: -_roots(lambda k: spherical_jn(ell, k), ell + 1.0, 70, 15) ** 2


def _stokes_rates(c):
    even = _roots(lambda q: q * np.sin(q) + math.tanh(1.0) * np.cos(q), 0.1, 60, 15)
    odd = _roots(lambda q: q * np.cos(q) - np.sin(q) / math.tanh(1.0), 0.5, 60, 15)
    return -(1 + np.sort(np.concatenate([even, odd])) ** 2)


def _well(c):
    return lambda x: x * x / c


#: name -> (geometry, equations, conditions, parameter c, given fields, sizes, options, exact rates)
_D = [("walls", "u = 0")]
_1D = [8, 12, 16, 24, 48]
_LAY = [12, 24, 48, 96, 160]
EIGEN = {
    "walls_heat": ("walls", ["s*u = c*lap(u)"], _D, 1.0, {}, _1D, {}, _heat()),
    "compound_heat": ("compound", ["s*u = c*lap(u)"], _D, 1.0, {}, [(6, 6), (8, 8), (12, 12), (16, 16), (24, 24)], {}, _heat()),
    "sincos_heat": ("sincos", ["s*u = c*lap(u)"], _D, 1.0, {}, _1D, {}, _heat()),
    **{f"walls_advection{c}": ("walls", ["s*u = lap(u) - c*dz(u)"], _D, float(c), {}, _LAY, {},
                              lambda c: -c * c / 4 - (np.arange(1, 60) * math.pi) ** 2) for c in (10, 40, 100, 300)},
    **{f"walls_well{i}": ("channel", ["s*u = c*c*lap(u) - V*u"], _D, c, {"V": lambda z: z * z}, _LAY, {},
                          lambda c: -c * (2 * np.arange(60) + 1)) for i, c in enumerate((2e-2, 5e-3, 1e-3))},
    **{f"line_well{i}": ("line", ["s*u = c*lap(u) - V*u"], [], c, {"V": _well(c)}, _LAY, {},
                         lambda c: -(2.0 * np.arange(60) + 1)) for i, c in enumerate((1.0, 0.2, 5.0))},
    "half_well": ("half", ["s*u = c*lap(u) - V*u"], [("wall", "u = 0")], 1.0, {"V": lambda y: y * y}, _LAY, {},
                  lambda c: -(4.0 * np.arange(60) + 3)),
    "box2d_heat": ("box2d", ["s*u = c*lap(u)"], _D, 1.0, {}, [(8, n) for n in _1D], {"k": 1.0}, _heat(1.0)),
    "channel_stokes": ("channel2d", ["s*u = c*lap(u) - grad(p)", "div(u) = 0"], [("walls", "")], 1.0, {},
                       [(8, n) for n in _1D], {"k": 1.0}, _stokes_rates),
    "disk_drum0": ("disk", ["s*u = c*lap(u)"], [("wall", "u = 0")], 1.0, {}, [(8, n) for n in _1D], {"m": 0}, _bessel(0)),
    "disk_drum3": ("disk", ["s*u = c*lap(u)"], [("wall", "u = 0")], 1.0, {}, [(8, n) for n in _1D], {"m": 3}, _bessel(3)),
    "pipe_heat": ("pipe", ["s*u = c*lap(u)"], [("wall", "u = 0")], 1.0, {}, [(8, n, 8) for n in _1D],
                  {"m": 1, "kz": 1.0}, _bessel(1, 1.0)),
    "annulus_drum2": ("annulus", ["s*u = c*lap(u)"], _D, 1.0, {}, [(8, n) for n in _1D], {"m": 2}, _annulus(2)),
    "ball_heat0": ("ball", ["s*u = c*lap(u)"], [("wall", "u = 0")], 1.0, {}, [(8, 6, n) for n in _1D],
                   {"m": 0, "ell": 0}, _heat()),
    "ball_heat2": ("ball", ["s*u = c*lap(u)"], [("wall", "u = 0")], 1.0, {}, [(8, 6, n) for n in _1D],
                   {"m": 1, "ell": 2}, _spherical(2)),
    "shell_heat2": ("shell", ["s*u = c*lap(u)"], _D, 1.0, {}, [(8, 6, n) for n in _1D], {"m": 1, "ell": 2},
                    _spherical(2, True)),
}


def run_eigen(name, how, i):
    """The first six unflagged modes against the exact rates; the three leading exact rates returned?"""
    import conatus as cn
    geom, eqs, conds, c, givens, sizes, kw, exact = EIGEN[name]
    n = sizes[i]
    if geom == "channel":
        geo = cn.Box(z=cn.walls(-1, 1))
    elif geom == "channel2d":
        geo = cn.Box(x=cn.periodic(F.TWO_PI), z=cn.walls(-1, 1))
    else:
        geo = geometry(geom, {})
    m = cn.Model(geo, name="survey", c=c)
    if len(eqs) == 2:
        m.velocity("u")
        m.pressure("p")
    else:
        m.scalar("u")
    m.eigenvalue("s", growth="real")
    if givens:
        m.given(**givens)
    m.equations(*eqs)
    for b, text in conds:
        if text:
            m.at(b, text)
        else:
            m.at(b, u=0)
    kw = dict(kw)
    if how == "drift":
        up = lambda k: 3 * k // 2                                                   # noqa: E731
        kw.update(drift={"z": tuple(up(a) for a in n)} if geom == "compound" else
                  up(n) if isinstance(n, int) else (*n[:1], up(n[1]), *n[2:]) if len(n) == 2 or geom == "pipe"
                  else (*n[:2], up(n[2])), drift_tol=1e-6)
    res = m.eigenvalues({"z": n} if geom == "compound" else n, **kw)
    ref = np.sort(np.asarray(exact(c), float))[::-1]
    vals = np.asarray(res.values)
    flagged, marked = set(res.flagged.tolist()), set(res.unresolved.tolist())
    lead = [int(j) for j in res.order() if int(j) not in flagged][:6]
    out = {}
    for rank, j in enumerate(lead):
        near = ref[np.argmin(np.abs(ref - vals[j]))]
        out[f"s{rank}"] = {"err": float(abs(vals[j] - near) / abs(near)), "mark": j in marked}
    good = [j for j in range(vals.size) if j not in flagged]
    gone = np.asarray(getattr(res, "set_aside", ()), complex)
    for rank in range(3):
        d = min((abs(vals[j] - ref[rank]) for j in good), default=np.inf) / abs(ref[rank])
        said = any(abs(v - ref[rank]) <= 0.5 * abs(ref[rank]) for v in [*vals[list(flagged)], *gone])
        if d > WRONG:
            out[f"missing{rank}"] = {"err": float(min(d, 9e9)), "mark": bool(said)}
    text = res.explain()
    if len(conds) and geom in ("walls", "channel") and how == "plain" and vals.size and lead:
        from conatus.verify import verify
        try:
            pencil = m.parametric(n, over="c")
            mode = pencil.track(vals[lead[0]], res.vectors[:, lead[0]], c=c)
            said = {k.name: k.status for k in verify(pencil, mode).checks}
            tail = said.get("spectral tail", "none")
            # the second check is absent from versions before 0.5.3
            out["verify"] = {"err": out["s0"]["err"], "mark": False,
                             "said": "FAIL" if said.get("eigenvalue conditioning") == "FAIL" else tail}
        except Exception as e:                                      # noqa: BLE001  (no verdict; the eigenvalues keep theirs)
            text += f"\n  verify() not reached: {type(e).__name__}"
    return out, text


# ------------------------------------------------------------------------------------ errors
def fine_grid(P, n):
    g = P.geom
    near = [(c, d) for c, d in P.near if d < 0.1]
    phi = np.linspace(0, F.TWO_PI, 97)[:-1] + 0.01
    if g == "periodic":
        return [F.fine_axis(0, F.TWO_PI, 1600, [(P.p["x0"], min(P.p["delta"], 0.1))] + near)]
    if g in ("walls", "compound", "sincos"):
        return [F.fine_axis(0, 1, 1200, near)]
    if g in ("line", "map_line"):
        return [F.fine_axis(-8, 8, 1200, [(P.p["z0"] - 0.5, P.p["delta"])])]
    if g in ("half", "map_half"):
        return [F.fine_axis(0, 30, 2000, [(0.5 + P.p["z0"], P.p["delta"]), (0.0, P.p["delta"])])]
    if g in F.CART2:
        return [np.linspace(0, F.TWO_PI, 161), F.fine_axis(0, 1, 100)]
    lo, hi = (1, 2) if g in ("annulus", "shell") else (0, 1)
    three = len(F.NAMES[g]) == 3
    r = F.fine_axis(lo, hi, 24 if three else 80)
    theta = np.linspace(0.01, math.pi - 0.01, 40 if three else 121)
    phi = phi if not three else phi[::2]
    return {"disk": [phi, r], "annulus": [phi, r], "sphere": [phi, theta], "pipe": [phi, r, phi],
            "ball": [phi, theta, r], "shell": [phi, theta, r]}[g]


def errors(P, obj, n):
    """{unknown: {"err": relative error, "comp": the same for the worst component of a vector}}"""
    g = P.geom
    names = F.NAMES[g]
    if hasattr(obj, "coordinate"):
        q = [np.real(np.asarray(obj.coordinate(c))) for c in names]
    else:                                                          # a Newton solution
        from types import SimpleNamespace

        from conatus.discretize.plan import LBVPSolution
        q = [np.asarray(LBVPSolution.coordinate(SimpleNamespace(plan=obj.plan), c)) for c in names]
    if g != "mapped":
        q = [a.ravel() for a in q]
    fine = fine_grid(P, n)
    out = {}
    for name, exact in P.exact.items():
        a = np.real(np.asarray(obj.grid(name)))
        vector = P.kind.startswith("stokes") and name == "u"
        if g == "mapped":
            x, z = q[0][:, 0], q[1]
            low = F.BUMP * np.cos(x)[:, None]
            node = (z - low) / (1 - low)                           # the same row on every column
            flow = F.BUMP * np.cos(fine[0])[:, None]
            pts = [np.broadcast_to(fine[0][:, None], (len(fine[0]), len(fine[1]))), flow + (1 - flow) * fine[1][None, :]]
            e = exact(*pts)
            M = F.bary(node[0], fine[1])
            T = F.trig(x, fine[0], F.TWO_PI)
            num = np.stack([F.along(M, F.along(T, b, 0), 1) for b in a]) if vector else F.along(M, F.along(T, a, 0), 1)
        elif vector and g in F.CURVED:
            e, num = exact(*np.meshgrid(*q, indexing="ij")), a
        else:
            e = exact(*np.meshgrid(*fine, indexing="ij"))
            sin_walls = g == "sincos" and P.steps                  # a simulation gives the N + 1 points of [0, 1]
            if sin_walls:
                full = np.concatenate([a, -a[-2:0:-1]])
                num = F.trig(np.arange(len(full)) / (len(a) - 1), fine[0], 2.0) @ full
            elif vector:
                num = np.stack([F.refine(g, b, q, fine) for b in a])
            else:
                num = F.refine(g, a, q, fine, pieces=n if g == "compound" else None, xi=getattr(P, "xi", None))
        with np.errstate(all="ignore"):
            if name == "p":
                num = num - 0.5 * ((num - e).max() + (num - e).min())
            axes = tuple(range(1, e.ndim)) if vector else None
            mean = e.mean(axis=axes, keepdims=True) if vector else e.mean()
            size = np.abs(e - mean).max()
            err = np.abs(num - e).max() / size
            row = {"err": float(err) if np.isfinite(err) else 9e99}
            if vector:
                each = np.abs(num - e).max(axis=axes) / np.maximum(np.abs(e - mean).max(axis=axes), 1e-300)
                row["comp"] = float(np.nan_to_num(each, nan=9e99).max())
        out[name] = row
    return out


# ------------------------------------------------------------------------------------ one row
class _Late(Exception):
    pass


def _alarm(*_):
    raise _Late


def run_case(name, geom, problem, kind, i):
    row = {"case": name, "geom": geom, "problem": problem, "kind": kind, "i": i}
    t0 = time.time()
    text, status = "", ""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(CASE_SECONDS)
    with warnings.catch_warnings(record=True) as W, contextlib.redirect_stdout(open(os.devnull, "w")):
        warnings.simplefilter("always")
        try:
            if problem == "evp":
                row["N"] = str(EIGEN[kind][5][i])
                row["err"], text = run_eigen(kind, name.split("/")[2], i)
            else:
                n = SIZES[geom][i]
                p = draw(name, geom, kind)
                row["N"] = str(n)
                row["p"] = {k: p[k] for k in ("delta", "eps", "A", "K", "nu", "lam", "mode", "power", "inner", "neumann", "helm",
                                              "coupled", "L")}
                P, m = build(name, geom, problem, kind, p, n)
                if m is None:
                    obj = solve_mapped_line(P, n)
                elif problem == "nlbvp":
                    from conatus.expert import NewtonSolver
                    comp = m.compile(size_of(geom, n))
                    obj = NewtonSolver(comp.problem, tol=1e-10, max_iterations=30, ncc=comp.ncc or None).solve(
                        {comp.fields[k]: v for k, v in P.guess.items()}, require_convergence=False)
                    status = "" if obj.converged else "not converged"
                elif P.steps:
                    obj = m.simulate(size_of(geom, n), scheme="RK443", dt=P.dt)
                    if P.initial:
                        obj.initial(**P.initial)
                    obj.run(steps=P.steps)
                else:
                    obj = m.solve(size_of(geom, n))
                text = obj.explain()
                row["err"] = errors(P, obj, n)
        except _Late:
            row["failed"] = "time"
        except Exception as e:                                      # noqa: BLE001  (sorted below)
            typed = type(e).__module__.startswith("conatus") or hasattr(e, "code")
            row["refused" if typed else "failed"] = f"{type(e).__name__}: {str(e)[:300]}"
            if not typed:
                import traceback
                row["trace"] = traceback.format_exc()[-900:]
        finally:
            signal.alarm(0)
    said = {(w.category.__name__, str(w.message)[:220]) for w in W
            if w.category.__module__.startswith("conatus") or issubclass(w.category, UserWarning)}
    row["warned"] = sorted(s for s in said if s[0] in ACCURACY)
    row["other"] = sorted({s[0] for s in said if s[0] not in ACCURACY})
    if status:
        row["status"] = status
    lines = [s.strip() for s in text.splitlines() if "resolution check" in s or "WARNING" in s]
    row["withdrawn"] = bool(WITHDRAWN.search("\n".join(lines)))
    row["vouched"] = "a tail is a necessary sign" in text or "resolution check: resolved" in text
    row["said"] = " | ".join(lines)[:300]
    row["seconds"] = round(time.time() - t0, 2)
    return row


def run_share(k, of, seconds, out):
    t0, todo = time.time(), cases()[k::of]
    with open(out, "w") as fh:
        for j, c in enumerate(todo):
            if time.time() - t0 > seconds:
                print(f"share {k}: stopped by the clock, {len(todo) - j} of {len(todo)} not run", flush=True)
                break
            fh.write(json.dumps(run_case(*c)) + "\n")
            fh.flush()
        else:
            print(f"share {k}: {len(todo)} rows in {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------ the tables
def verdicts(rows):
    """One record per unknown of each row: (row, unknown, error, how), how in warned / marked / silent."""
    for r in rows:
        if "err" not in r:
            continue
        for u, e in r["err"].items():
            loud = bool(r["warned"]) or "status" in r
            if u == "verify":
                yield r, u, e["err"], "warned" if e["said"] != "PASS" else "silent"
            elif r["problem"] == "evp":
                # the warning of an eigenvalue call is about the first mode; the others carry their marks
                first = u in ("s0", "missing0")
                yield r, u, e["err"], "warned" if loud and first else "marked" if e["mark"] or loud else "silent"
            else:
                yield r, u, e["err"], "warned" if loud else "marked" if r["withdrawn"] else "silent"


def _least(n):
    return min(int(a) for a in re.findall(r"\d+", n))


def table(paths):
    rows = []
    for path in paths:
        with open(path) as fh:
            rows += [json.loads(s) for s in fh if s.strip()]
    total = len(cases())
    bad = [r for r in rows if "failed" in r]
    print(f"{len(rows)} rows of {total}; refused {sum('refused' in r for r in rows)}, failed in the survey itself {len(bad)}")
    for r in bad[:0 if not bad else 40]:
        print("  FAILED", r["case"], r["N"], r["failed"][:200].replace("\n", " "))
    V = list(verdicts(rows))
    print("\n-- control of the oracle: smallest error of the smooth cases, by geometry (1e-6 or less wanted)")
    ctl = {}
    for r, _u, e, _how in V:
        if r["kind"] in ("smooth", "stokes-smooth"):
            ctl[r["geom"]] = min(e, ctl.get(r["geom"], 9e99))
    print("   " + "  ".join(f"{g} {e:.0e}" + ("" if e <= 1e-6 else " VOID") for g, e in sorted(ctl.items())))

    def line(label, sel):
        w = [v for v in sel if v[2] > WRONG]
        s = [v for v in w if v[3] == "silent"]
        mk = [v for v in w if v[3] == "marked"]
        mid = [v for v in sel if WRONG_LOW < v[2] <= WRONG]
        ok = [v for v in sel if v[2] < RIGHT]
        al = [v for v in ok if v[3] == "warned"]
        low = [v for v in al if v[2] < RIGHT_LOW]
        big = max(s, key=lambda v: v[2], default=None)
        print(f"{label:34s} {len(sel):5d} | {len(w):5d} {len(s):5d} {len(mk):5d} | {len(mid):4d} "
              f"{sum(v[3] == 'silent' for v in mid):4d} | {len(ok):5d} {len(al):5d} {len(low):4d} | "
              + (f"{big[2]:.1e} {big[0]['case']}:{big[1]} N={big[0]['N']}" if big else "-"))
    print(f"\n{'':34s} {'all':>5s} | {'>1e-2':>5s} {'sil.':>5s} {'mark.':>5s} | {'>1e-3':>4s} {'sil.':>4s} | {'<1e-4':>5s} "
          f"{'warn.':>5s} {'<1e-6':>4s} | largest silent error")
    line("everything", V)
    line("least N > 20", [v for v in V if _least(v[0]["N"]) > 20])
    line("least N <= 20", [v for v in V if _least(v[0]["N"]) <= 20])
    line("without kink and algebraic", [v for v in V if v[0]["kind"] not in ("kink", "algebraic")])
    for title, key in (("geometry", lambda v: v[0]["geom"]), ("problem", lambda v: v[0]["problem"]),
                       ("unknown", lambda v: v[1] if v[0]["problem"] != "evp" else "eigenvalue " + v[1]),
                       ("kind", lambda v: v[0]["kind"]),
                       ("geometry x unknown x kind", lambda v: f"{v[0]['geom']} {v[0]['problem']} {v[1]} {v[0]['kind']}"
                        if v[0]["problem"] != "evp" else f"{v[0]['kind']} {v[1]}")):
        print(f"\n-- by {title}")
        groups = {}
        for v in V:
            groups.setdefault(key(v), []).append(v)
        for k in sorted(groups):
            line(k, groups[k])
    refused = {}
    for r in rows:
        if "refused" in r:
            refused.setdefault((r["geom"], r["problem"], r["kind"], r["refused"][:110].replace("\n", " ")), []).append(r["N"])
    print("\n-- refusals")
    for k, ns in sorted(refused.items()):
        print("  ", *k[:3], ",".join(ns), "|", k[3])

    def rank(v):
        kind = "eigen" if v[0]["problem"] == "evp" else re.split("-", v[0]["kind"])[0]
        return ORDINARY.index(kind)
    print("\n-- silent errors above 1e-2, by kind from the most ordinary, then by size")
    for v in sorted((v for v in V if v[2] > WRONG and v[3] != "warned"), key=lambda v: (v[3] != "silent", rank(v), -v[2])):
        r = v[0]
        print(f"  {v[3]:6s} {v[2]:.1e} {r['case']}:{v[1]} N={r['N']} vouched={r['vouched']} "
              f"{json.dumps({k: x for k, x in r.get('p', {}).items() if k in ('delta', 'eps', 'K', 'mode', 'nu')})} {r['said'][:160]}")
    print("\n-- warned with an error below 1e-6")
    for v in sorted((v for v in V if v[2] < RIGHT_LOW and v[3] == "warned"), key=lambda v: (rank(v), v[2])):
        r = v[0]
        print(f"  {v[2]:.1e} {r['case']}:{v[1]} N={r['N']} " + (r["warned"][0][1][:170] if r["warned"] else r.get("status", "verify")))


def compare(before, after):
    """Per geometry, for solve() and simulate(): wrong (above WRONG), of which without a warning; right
    (below RIGHT), of which warned; the unknowns of the file ``before`` then those of ``after``."""
    kinds = {"solve": ("lbvp", "nlbvp", "stokes"), "simulate": ("ivp", "start", "stokes_ivp")}
    count = {}
    for t, path in enumerate((before, after)):
        with (gzip.open if path.endswith("gz") else open)(path, "rt") as fh:
            for r, _u, e, how in verdicts([json.loads(s) for s in fh if s.strip()]):
                for call, problems in kinds.items():
                    if r["problem"] in problems:
                        c = count.setdefault((call, r["geom"]), [[0] * 5, [0] * 5])[t]
                        for i, x in enumerate((e > WRONG, e > WRONG and how != "warned", e > WRONG and how == "silent",
                                               e < RIGHT, e < RIGHT and how == "warned")):
                            c[i] += x
    head = f"{'wrong':>6s}{'unwarned':>9s}{'(nothing':>9s}{'right':>6s}{'warned':>7s}"
    print(f"{'':20s} |{head} |{head}\n{'':20s} |{'':>14s} said anywhere) before{'':11s}|{'':>14s} said anywhere) after")
    for (call, g), (a, b) in sorted(count.items(), reverse=True):
        print(f"{call:9s}{g:11s} |" + " |".join(f"{c[0]:6d}{c[1]:9d}{c[2]:9d}{c[3]:6d}{c[4]:7d}" for c in (a, b)))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "list"
    if what == "list":
        for c in cases():
            print(*c)
    elif what == "run":
        run_share(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    elif what == "table":
        table(sys.argv[2:])
    elif what == "compare":
        compare(*sys.argv[2:4])
    else:
        c = next(c for c in cases() if c[0] == sys.argv[2])
        print(json.dumps(run_case(*c), indent=1))
