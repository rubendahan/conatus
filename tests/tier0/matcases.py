"""Cases of the check of the assembled matrices: each problem is written twice, as the text given to the
library and by hand for ``matref`` (one Fourier mode, or one degree on a sphere, at a time)."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

import conatus as cn

LX, LY, A, B = 4.0, 3.0, -0.5, 1.3           # box: periods, walls
NU, C1, D1, E1 = 0.3, 0.8, 0.45, 0.6
TIME = 0.4                                    # the right-hand side is read at this time


def mu(z):
    return 1 + 0.5 * z + 0.3 * z**2


def h(z):
    return 0.5 + 0.6 * z                      # derivative of mu


def ee(z):
    return np.exp(0.8 * z)


def f1(x, z):
    a = np.pi / 2 * x
    return 1 + z - 0.8 * z**3 + (0.7 - z**2) * np.cos(a) + (0.4 + 0.9 * z + 0.5 * z**4) * np.sin(a) + z * np.cos(2 * a)


def f2(x, z):
    a = np.pi / 2 * x
    return 0.3 - z**2 + (1.1 * z - 0.2) * np.cos(a) + (0.6 - z**3) * np.sin(a) + 0.4 * np.sin(2 * a)


def low(x):
    return 0.6 + 0.5 * np.cos(np.pi / 2 * x) - 0.3 * np.sin(np.pi / 2 * x)


def high(x):
    return -0.4 + 0.2 * np.cos(np.pi / 2 * x) + 0.7 * np.sin(np.pi * x)


def hat(f, n, period):
    """Amplitude c(z) of the mode n: f(x, z) = sum of Re(c exp(2 pi i n x / period)). The data hold n < 8."""
    x = np.arange(16) * period / 16
    w = (0 if n > 7 else 1 if n == 0 else 2) * np.exp(-2j * np.pi * n * x / period) / 16

    def amplitude(*z):
        if not z:
            return w @ np.broadcast_to(f(x), x.shape)
        z = np.asarray(z[0], float)
        return np.tensordot(w, np.broadcast_to(f(x[:, None], z.ravel()[None]), (16, z.size)), 1).reshape(z.shape)
    return amplitude if f.__code__.co_argcount > 1 else amplitude()


@dataclass
class Case:
    name: str
    model: Callable                            # () -> cn.Model
    write: Callable                            # mode -> function of the pieces (matref.Reference)
    unknowns: list                             # names of the reference
    fields: dict                               # {unknown of the model: [names of its components]}
    across: tuple = (8,)
    modes: tuple = (0, 1, 2)
    axis: tuple = (A, B)
    period: float = LX
    parity: Callable | None = None             # mode -> {name: parity}
    taus: list = field(default_factory=list)   # names in the reference, empty: no discrete comparison
    whole: bool = False                        # products not cut at N in the discrete comparison
    bar: float = 1e-8                          # of the solutions
    rates: bool = True
    slowest: int = 4                           # how many rates are compared
    N: int = 32                                # modes of the library along the axis, continuous comparison
    fine: int = 0                              # modes of the reference (0: the usual number)
    ceiling: float = 1e6                       # growth above it is not read (infinite rates in rounding)

    def wavenumber(self, n):
        """What the label of a group of the solver holds for the mode n."""
        return 2 * np.pi * n / self.period

    def size(self, N):
        return (*self.across, N if len(self.axis) == 2 else (N,) * (len(self.axis) - 1))

    def on_grid(self, values, sim):
        """{unknown: array on the grid} from {mode: function (name, points) -> amplitude}."""
        names = list(sim.compiled.model.geometry.coord_names)
        x, z = (np.ravel(sim.coordinate(c)) for c in names)
        out = {}
        for u, parts in self.fields.items():
            g = np.array([sum((np.exp(2j * np.pi * n * x / self.period)[:, None] * v(p, z)[None]).real
                              for n, v in values.items()) for p in parts])
            out[u] = g if len(parts) > 1 else g[0]
        return out


CASES: dict[str, Case] = {}


def add(name, *a, **k):
    CASES[name] = Case(name, *a, **k)


# ------------------------------------------------------------------------------------------- box, scalars
def box(**more):
    return cn.Box(x=cn.periodic(LX), **more, z=cn.walls(A, B))


def scalars(names, equations, conditions, geometry=box, given=None, **params):
    def model():
        m = cn.Model(geometry(), **params)
        for n in names:
            m.scalar(n)
        text = " ".join([*equations, *(c for _, c in conditions if isinstance(c, str))])
        data = {"f": f1, "g": f2, "low": low, "high": high, **(given or {})}
        m.given(**{n: v for n, v in data.items() if n in words(text)})
        m.equations(*equations)
        for place, c in conditions:
            m.at(place, c) if isinstance(c, str) else m.at(place, **c)
        return m
    return model


def words(text):
    return set(re.findall(r"[A-Za-z_]\w*", text))


def lap(q, k):
    return q.d(2) + -k * k * q


VALUES = [("bottom", "q = low"), ("top", "q = high")]


def second(term, ends=None, data=f1, more=0):
    """One unknown of second order: ``term(q, k)`` is the left side, ``ends(q)`` the two conditions."""
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            (o,) = pieces
            q = o("q")
            left, right = ends(q) if ends else (q.at(A), q.at(B))
            return ([(term(q, k) + o.tau("tau_q1", 1) + o.tau("tau_q2", 2), hat(data, n, LX))],
                    [(left, hat(low, n, LX)), (right, hat(high, n, LX))])
        return rows
    return write


Q = dict(unknowns=["q"], fields={"q": ["q"]}, taus=["tau_q1", "tau_q2"])

add("heat, values", scalars("q", ["dt(q) - nu*lap(q) = f"], VALUES, nu=NU),
    second(lambda q, k: q.dt() - NU * lap(q, k)), **Q)
add("heat, fluxes", scalars("q", ["dt(q) - nu*lap(q) = f"], [("bottom", "dz(q) = low"), ("top", "dz(q) = high")],
                            nu=NU),
    second(lambda q, k: q.dt() - NU * lap(q, k), lambda q: (q.d().at(A), q.d().at(B))), **Q)
add("heat, Robin", scalars("q", ["dt(q) - nu*lap(q) = f"],
                           [("bottom", "q - 0.7*dz(q) = low"), ("top", "2*q + 0.4*dz(q) = high")], nu=NU),
    second(lambda q, k: q.dt() - NU * lap(q, k),
           lambda q: ((q - 0.7 * q.d()).at(A), (2.0 * q + 0.4 * q.d()).at(B))), **Q)
add("heat, slope along the wall", scalars("q", ["dt(q) - nu*lap(q) = f"],
                                          [("bottom", "dz(q) + 0.5*dx(q) = low"), ("top", "q = high")], nu=NU),
    lambda n: second(lambda q, k: q.dt() - NU * lap(q, k),
                     lambda q: ((q.d() + 0.5j * (2 * np.pi * n / LX) * q).at(A), q.at(B)))(n), **Q)
add("transport", scalars("q", ["dt(q) - nu*lap(q) + c*dx(q) - d*dz(q) + e*q = f"], VALUES, nu=NU, c=C1, d=D1, e=E1),
    second(lambda q, k: q.dt() - NU * lap(q, k) + 1j * k * C1 * q - D1 * q.d() + E1 * q), **Q)
add("mixed derivative", scalars("q", ["dt(q) - nu*lap(q) - c*dx(dz(q)) = f"], VALUES, nu=NU, c=0.2),
    second(lambda q, k: q.dt() - NU * lap(q, k) - 0.2j * k * q.d()), **Q)

GIVEN = {"mu": mu, "h": h, "ee": ee}
add("diffusivity, flux form", scalars("q", ["dt(q) - div(mu*grad(q)) = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.dt() - q.d().times(mu).d() + k * k * q.times(mu)), whole=True, **Q)
add("diffusivity, expanded", scalars("q", ["dt(q) - mu*lap(q) - h*dz(q) = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.dt() - lap(q, k).times(mu) - q.d().times(h)), whole=True, **Q)
add("diffusivity, by direction", scalars("q", ["dt(q) - dz(mu*dz(q)) - ee*dx(dx(q)) = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.dt() - q.d().times(mu).d() + k * k * q.times(ee)), whole=True, **Q)
add("weighted time derivative", scalars("q", ["mu*dt(q) - lap(q) + ee*q = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.times(mu).dt() - lap(q, k) + q.times(ee)), **Q)
add("coefficient before a flux", scalars("q", ["dt(q) - ee*div(mu*grad(q)) = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.dt() - (q.d().times(mu).d() - k * k * q.times(mu)).times(ee)), whole=True, **Q)
# a product of two coefficients is cut twice or once, as the library orders it: solutions only
add("product of two coefficients", scalars("q", ["dt(q) - mu*ee*lap(q) = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.dt() - lap(q, k).times(lambda z: mu(z) * ee(z))), **(Q | {"taus": []}))
add("derivative of a coefficient", scalars("q", ["dt(q) - mu*lap(q) - dz(mu)*dz(q) = f"], VALUES, given=GIVEN),
    second(lambda q, k: q.dt() - lap(q, k).times(mu) - q.d().times(h)), whole=True, **Q)


def moving_wall(n):
    def rows(pieces):
        (o,) = pieces
        q, k = o("q"), 2 * np.pi * n / LX
        return ([(q.dt() - NU * lap(q, k) + o.tau("tau_q1", 1) + o.tau("tau_q2", 2), hat(f1, n, LX))],
                [(q.at(A), np.cos(3 * TIME) if n == 0 else 0), (q.at(B), 0)])
    return rows


add("wall value that moves in time", scalars("q", ["dt(q) - nu*lap(q) = f"],
                                             [("bottom", {"q": lambda t: np.cos(3 * t)}), ("top", "q = 0")], nu=NU),
    moving_wall, **Q)


# ------------------------------------------------------------------------- fourth order, systems of scalars
def fourth(term, order, lam):
    """``lam``: the taus multiply the last polynomials of C^(lam) (T for 0)."""
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            (o,) = pieces
            q = o("q")
            taus = sum((o.tau(f"tau_q{j}", j, lam) for j in (1, 2, 3, 4)), o.zero())
            return ([(term(q, k) + taus, hat(f1, n, LX))],
                    [(q.at(A), hat(low, n, LX)), (q.at(B), hat(high, n, LX)),
                     (q.d(order).at(A), 0), (q.d(order).at(B), 0)])
        return rows
    return write


F4 = dict(unknowns=["q"], fields={"q": ["q"]}, taus=[f"tau_q{j}" for j in (1, 2, 3, 4)], bar=1e-6)
for label, eq, term, lam in (
        ("fourth order", "dt(q) + nu*lap(lap(q)) = f", lambda q, k: q.dt() + NU * lap(lap(q, k), k), 0),
        ("streamfunction", "dt(lap(q)) - nu*lap(lap(q)) = f", lambda q, k: lap(q, k).dt() - NU * lap(lap(q, k), k), 2)):
    for kind, order, text in (("clamped", 1, "dz(q) = 0"), ("free", 2, "dz(dz(q)) = 0")):
        add(f"{label}, {kind}", scalars("q", [eq], [*VALUES, ("walls", text)], nu=NU), fourth(term, order, lam), **F4)


def first_order(n):
    def rows(pieces):
        (o,) = pieces
        q, w, k = o("q"), o("w"), 2 * np.pi * n / LX
        return ([(q.dt() - NU * w.d() + NU * k * k * q + o.tau("tau_w1", 1), hat(f1, n, LX)),
                 (w - q.d() + o.tau("tau_q1", 1), None)],
                [(q.at(A), hat(low, n, LX)), (w.at(B), hat(high, n, LX))])
    return rows


add("first-order system", scalars("qw", ["dt(q) - nu*dz(w) - nu*dx(dx(q)) = f", "w - dz(q) = 0"],
                                  [("bottom", "q = low"), ("top", "w = high")], nu=NU),
    first_order, unknowns=["q", "w"], fields={"q": ["q"], "w": ["w"]}, taus=["tau_q1", "tau_w1"])


def coupled(n):
    def rows(pieces):
        (o,) = pieces
        q, w, k = o("q"), o("w"), 2 * np.pi * n / LX
        return ([(q.dt() - NU * lap(q, k) + C1 * w.d() + o.tau("tau_q1", 1) + o.tau("tau_q2", 2), hat(f1, n, LX)),
                 (w.dt() - lap(w, k) - 1j * k * D1 * q + E1 * q.times(mu) + o.tau("tau_w1", 1) + o.tau("tau_w2", 2),
                  hat(f2, n, LX))],
                [(q.at(A), hat(low, n, LX)), (q.at(B), hat(high, n, LX)), (w.d().at(A), 0), (w.at(B), 0)])
    return rows


add("two scalars", scalars("qw", ["dt(q) - nu*lap(q) + c*dz(w) = f", "dt(w) - lap(w) - d*dx(q) + e*mu*q = g"],
                           [*VALUES, ("bottom", "dz(w) = 0"), ("top", "w = 0")], given=GIVEN, nu=NU, c=C1, d=D1, e=E1),
    coupled, unknowns=["q", "w"], fields={"q": ["q"], "w": ["w"]}, taus=["tau_q1", "tau_q2", "tau_w1", "tau_w2"])


# ------------------------------------------------------------------------------------- box, incompressible flow
def flow(momentum, walls, more=(), given=None, temperature=False, **params):
    def model():
        m = cn.Model(box(), **params)
        m.velocity("u")
        m.pressure("p")
        if temperature:
            m.scalar("T")
        m.given(**{**({} if temperature else {"fx": f1, "fz": f2}), **(given or {})})
        m.equations(momentum, *more, "div(u) = 0")
        for place, c in walls:
            m.at(place, c) if isinstance(c, str) else m.at(place, **c)
        return m
    return model


def stokes(viscous, ends, sources=(f1, f2), temperature=False):
    """``viscous(v, k)``: the viscous term of a component; ``ends(ux, uz, n)``: rows of the conditions."""
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            (o,) = pieces
            ux, uz, p = o("ux"), o("uz"), o("p")
            x = ux.dt() - viscous(ux, k) + 1j * k * p + o.tau("tau_u1x", 1) + o.tau("tau_u2x", 2)
            z = uz.dt() - viscous(uz, k) + p.d() + o.tau("tau_u1z", 1) + o.tau("tau_u2z", 2)
            div = 1j * k * ux + uz.d() + o.tau("tau_u2z", 1)
            conditions = ends(ux, uz, n)
            if n == 0:
                div = div + o.constant("tau_p")
                conditions = [*conditions, (p.integral(), 0)]
            if temperature:
                T = o("T")
                heat = T.dt() - NU * lap(T, k) - D1 * uz + o.tau("tau_T1", 1) + o.tau("tau_T2", 2)
                return ([(x, None), (z - C1 * T, None), (heat, hat(f1, n, LX)), (div, None)],
                        [*conditions, (T.at(A), 0), (T.at(B), 0)])
            return [(x, hat(sources[0], n, LX)), (z, hat(sources[1], n, LX)), (div, None)], conditions
        return rows
    return write


def still(ux, uz, n):
    return [(ux.at(A), 0), (uz.at(A), 0), (ux.at(B), 0), (uz.at(B), 0)]


def driven(ux, uz, n):
    return [(ux.at(A), 0), (uz.at(A), 0), (ux.at(B), 0.7 if n == 0 else 0), (uz.at(B), 0)]


def slipping(ux, uz, n):
    return [((ux - 0.2 * ux.d()).at(A), 0), (uz.at(A), 0), (ux.d().at(B), 0), (uz.at(B), 0)]


U = dict(unknowns=["ux", "uz", "p"], fields={"u": ["ux", "uz"], "p": ["p"]},
         taus=["tau_u1x", "tau_u1z", "tau_u2x", "tau_u2z", "tau_p"], bar=1e-7)
FORCE = " = fx*ex + fz*ez"
PLAIN = "dt(u) - nu*lap(u) + grad(p)" + FORCE
add("flow, still walls", flow(PLAIN, [("walls", {"u": 0})], nu=NU), stokes(lambda v, k: NU * lap(v, k), still), **U)
add("flow, driven wall", flow(PLAIN, [("bottom", "u = 0"), ("top", "u = U*ex")], nu=NU, U=0.7),
    stokes(lambda v, k: NU * lap(v, k), driven), **U)
add("flow, slip", flow(PLAIN, [("bottom", {"u": cn.navier_slip(0.2)}), ("top", {"u": cn.free_slip})], nu=NU),
    stokes(lambda v, k: NU * lap(v, k), slipping), **U)
add("flow, viscosity in flux form", flow("dt(u) - div(mu*grad(u)) + grad(p)" + FORCE, [("walls", {"u": 0})],
                                         given={"mu": mu}),
    stokes(lambda v, k: v.d().times(mu).d() - k * k * v.times(mu), still), whole=True, **U)
add("flow, viscosity expanded", flow("dt(u) - mu*lap(u) - h*dz(u) + grad(p)" + FORCE, [("walls", {"u": 0})],
                                     given={"mu": mu, "h": h}),
    stokes(lambda v, k: lap(v, k).times(mu) + v.d().times(h), still), whole=True, **U)
add("convection", flow("dt(u) - nu*lap(u) + grad(p) - a*T*ez = 0", [("walls", {"u": 0, "T": 0})],
                       ["dt(T) - nu*lap(T) - b*u@ez = f"], given={"f": f1}, temperature=True, nu=NU, a=C1, b=D1),
    stokes(lambda v, k: NU * lap(v, k), still, temperature=True),
    **(U | {"unknowns": ["ux", "uz", "p", "T"], "fields": {"u": ["ux", "uz"], "p": ["p"], "T": ["T"]},
            "taus": [*U["taus"], "tau_T1", "tau_T2"]}))


# ------------------------------------------------------------------------------- three dimensions, with rotation
K3 = (2 * np.pi / LX, -2 * np.pi / LY)
G3 = [lambda z: 1 - z**2 + 0.3j * z, lambda z: 0.4 * z - 0.6j, lambda z: 0.2 + z**3 - 0.5j * z**2]


def rotating():
    m = cn.Model(box(y=cn.periodic(LY)), nu=NU, om=1.7)
    m.velocity("u")
    m.pressure("p")

    def wave(g):
        return lambda x, y, z: (g(z) * np.exp(1j * (K3[0] * x + K3[1] * y))).real
    m.given(**{f"f{c}": wave(g) for c, g in zip("xyz", G3, strict=True)})
    m.equations("dt(u) - nu*lap(u) + om*cross(ez, u) + grad(p) = fx*ex + fy*ey + fz*ez", "div(u) = 0")
    m.at("walls", u=0)
    return m


def rotating_rows(n):
    def rows(pieces):
        (o,) = pieces
        ux, uy, uz, p = (o(v) for v in ("ux", "uy", "uz", "p"))
        kx, ky = K3
        k = np.hypot(kx, ky)
        return ([(ux.dt() - NU * lap(ux, k) - 1.7 * uy + 1j * kx * p, G3[0]),
                 (uy.dt() - NU * lap(uy, k) + 1.7 * ux + 1j * ky * p, G3[1]),
                 (uz.dt() - NU * lap(uz, k) + p.d(), G3[2]),
                 (1j * kx * ux + 1j * ky * uy + uz.d(), None)],
                [(v.at(z), 0) for v in (ux, uy, uz) for z in (A, B)])
    return rows


class Oblique(Case):
    def on_grid(self, values, sim):
        x, y, z = (np.ravel(sim.coordinate(c)) for c in "xyz")
        wave = np.exp(1j * (K3[0] * x[:, None] + K3[1] * y[None]))[..., None]
        g = {p: (wave * values[1](p, z)).real for p in self.unknowns}
        return {"u": np.array([g["ux"], g["uy"], g["uz"]]), "p": g["p"]}


CASES["flow, rotating, three dimensions"] = Oblique(
    "flow, rotating, three dimensions", rotating, rotating_rows, ["ux", "uy", "uz", "p"], {}, (8, 8), (1,),
    bar=1e-7, rates=False)


# --------------------------------------------------------------------------- two intervals, sine and cosine axis
MID = 0.4


def two_intervals():
    return cn.Box(x=cn.periodic(LX), z=cn.walls(A, MID, B))


def across(term, order, ends):
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            below, above = (o("q") for o in pieces)
            return ([(term(q, k), hat(f1, n, LX)) for q in (below, above)],
                    [*ends(below, above, n), *((below.d(j).at(MID) - above.d(j).at(MID), 0) for j in range(order))])
        return rows
    return write


def two_values(below, above, n):
    return [(below.at(A), hat(low, n, LX)), (above.at(B), hat(high, n, LX))]


Q2 = dict(unknowns=["q"], fields={"q": ["q"]}, axis=(A, MID, B))
add("two intervals, heat", scalars("q", ["dt(q) - nu*lap(q) + c*dz(q) = f"], VALUES, two_intervals, nu=NU, c=C1),
    across(lambda q, k: q.dt() - NU * lap(q, k) + C1 * q.d(), 2, two_values), **Q2)
add("two intervals, diffusivity", scalars("q", ["dt(q) - div(mu*grad(q)) = f"], VALUES, two_intervals, GIVEN),
    across(lambda q, k: q.dt() - q.d().times(mu).d() + k * k * q.times(mu), 2, two_values), **Q2)
add("two intervals, fourth order",
    scalars("q", ["dt(q) + nu*lap(lap(q)) = f"], [*VALUES, ("walls", "dz(q) = 0")], two_intervals, nu=NU),
    across(lambda q, k: q.dt() + NU * lap(lap(q, k), k), 4,
           lambda below, above, n: [*two_values(below, above, n), (below.d().at(A), 0), (above.d().at(B), 0)]),
    **(Q2 | {"bar": 1e-6}))


def cosines(x, z):
    return 0.5 + np.cos(np.pi * z) * (1 + 0.6 * np.cos(np.pi / 2 * x)) + np.cos(2 * np.pi * z) * np.sin(np.pi / 2 * x)


def insulated(n):
    def rows(pieces):
        (o,) = pieces
        q = o("q")
        return [(q.dt() - NU * lap(q, 2 * np.pi * n / LX), hat(cosines, n, LX))], [(q.d().at(0), 0), (q.d().at(1), 0)]
    return rows


add("cosine axis, heat", scalars("q", ["dt(q) - nu*lap(q) = f"], [("walls", "dz(q) = 0")],
                                 lambda: cn.Box(x=cn.periodic(LX), z=cn.walls(0, 1, basis="sincos")),
                                 {"f": cosines}, nu=NU),
    insulated, ["q"], {"q": ["q"]}, axis=(0, 1), rates=False)


# --------------------------------------------------------------------- disk and annulus (equations times r or r^2)
def smooth(phi, r):
    x, y = r * np.cos(phi), r * np.sin(phi)
    return 0.4 + x - 0.6 * x * y + 0.8 * y**2 - 0.5 * x**2 * y


def force(phi, r):
    """Components (phi, r) of (1 + y - x^2, x y - 0.5 x + 0.2 y^3)."""
    x, y = r * np.cos(phi), r * np.sin(phi)
    X, Y = 1 + y - x**2, x * y - 0.5 * x + 0.2 * y**3
    return np.array([-X * np.sin(phi) + Y * np.cos(phi), X * np.cos(phi) + Y * np.sin(phi)])


def edge(phi, r):
    return 0.3 + 0.8 * np.cos(phi) - 0.5 * np.sin(2 * phi) + 0 * r


def around(r):
    return 1 + 0.5 * r**2


def r1(r):
    return r


def r2(r):
    return r * r


def polar(equations, walls, vector=False, geometry=None, given=None, **params):
    def model():
        m = cn.Model(geometry(), **params)
        if vector:
            m.velocity("u")
            m.pressure("p")
            m.given(rank=1, f=force)
        else:
            m.scalar("q")
            m.given(f=smooth, **(given or {}))
        m.equations(*equations)
        for place, c in walls:
            m.at(place, c) if isinstance(c, str) else m.at(place, **c)
        return m
    return model


def r2_lap(q, m):
    return q.d(2).times(r2) + q.d().times(r1) - m * m * q


def times_r2(f):
    return lambda r: r * r * f(r)


def round_heat(ends, a=None):
    def write(m):
        def rows(pieces):
            (o,) = pieces
            q = o("q")
            if a is None:
                diffusion = NU * r2_lap(q, m)
            else:                                             # r (r a q')' - m^2 a q
                diffusion = q.d().times(lambda r: r * a(r)).d().times(r1) - m * m * q.times(a)
            return [(q.dt().times(r2) - diffusion, times_r2(hat(smooth, m, 2 * np.pi)))], ends(q, m)
        return rows
    return write


def divided_heat(ends, a, slope):
    """The same equation times r^2 / a, with ``slope`` = d log a / dr: no row holds the contrast."""
    def write(m):
        def rows(pieces):
            (o,) = pieces
            q, f = o("q"), hat(smooth, m, 2 * np.pi)
            return ([(q.dt().times(lambda r: r * r / a(r)) - r2_lap(q, m) - q.d().times(lambda r: r * r * slope(r)),
                      lambda r: r * r * f(r) / a(r))], ends(q, m))
        return rows
    return write


def round_flow(ends, disk):
    def write(m):
        def rows(pieces):
            (o,) = pieces
            uf, ur, p = o("uf"), o("ur"), o("p")
            fp = times_r2(hat(lambda phi, r: force(phi, r)[0], m, 2 * np.pi))
            fr = times_r2(hat(lambda phi, r: force(phi, r)[1], m, 2 * np.pi))
            eqs = [(uf.dt().times(r2) - NU * (r2_lap(uf, m) - uf + 2j * m * ur) + 1j * m * p.times(r1), fp),
                   (ur.dt().times(r2) - NU * (r2_lap(ur, m) - ur - 2j * m * uf) + p.d().times(r2), fr),
                   (ur.d().times(r1) + ur + 1j * m * uf, None)]
            mean = [(p.times(r1).integral(0.0 if disk else None), 0)] if m == 0 else []
            return eqs, [*ends(uf, ur), *mean]
        return rows
    return write


def edge_value(m):
    return hat(lambda phi, r: edge(phi, r), m, 2 * np.pi)(np.array(1.0))


def stress(uf, r):
    """r d(u_phi / r)/dr at a wall."""
    return r * uf.d().at(r) - uf.at(r)


ROUND = dict(period=2 * np.pi, modes=(0, 1, 2, 3, 4), across=(12,), bar=1e-7)
QR = dict(unknowns=["q"], fields={"q": ["q"]}, **ROUND)
UR = dict(unknowns=["uf", "ur", "p"], fields={"u": ["uf", "ur"], "p": ["p"]}, **ROUND)
R = 1.2
DISK = dict(axis=(-R, R), parity=lambda m: {"q": m})
FLOW = dict(axis=(-R, R), parity=lambda m: {"uf": m + 1, "ur": m + 1, "p": m})
HEAT = ["dt(q) - nu*lap(q) = f"]
MOMENTUM = ["dt(u) - nu*lap(u) + grad(p) = f", "div(u) = 0"]


def disk():
    return cn.Disk(R)


def ring():
    return cn.Annulus(0.5, 1.5)


def of_r(a):
    """``a`` with the single argument r, as the library wants it."""
    return lambda r: a(r)


add("disk, heat, value", polar(HEAT, [("wall", "q = g")], geometry=disk, given={"g": edge}, nu=NU),
    round_heat(lambda q, m: [(q.at(R), edge_value(m))]), **QR, **DISK)
add("disk, heat, Robin", polar(HEAT, [("wall", "dr(q) + 0.8*q = g")], geometry=disk, given={"g": edge}, nu=NU),
    round_heat(lambda q, m: [((q.d() + 0.8 * q).at(R), edge_value(m))]), **QR, **DISK)
add("disk, diffusivity", polar(["dt(q) - div(a*grad(q)) = f"], [("wall", "q = 0")], geometry=disk,
                               given={"a": lambda r: around(r)}),
    round_heat(lambda q, m: [(q.at(R), 0)], around), **QR, **DISK)
add("disk, flow", polar(MOMENTUM, [("wall", {"u": 0})], True, disk, nu=NU),
    round_flow(lambda uf, ur: [(uf.at(R), 0), (ur.at(R), 0)], True), **UR, **FLOW)
add("disk, flow, free slip", polar(MOMENTUM, [("wall", {"u": cn.free_slip})], True, disk, nu=NU),
    round_flow(lambda uf, ur: [(stress(uf, R), 0), (ur.at(R), 0)], True), **UR, **FLOW)
add("annulus, heat", polar(HEAT, [("inner", "dr(q) - 0.6*q = g"), ("outer", "q = g")], geometry=ring,
                           given={"g": edge}, nu=NU),
    round_heat(lambda q, m: [((q.d() - 0.6 * q).at(0.5), edge_value(m)), (q.at(1.5), edge_value(m))]),
    **QR, axis=(0.5, 1.5))
add("annulus, diffusivity", polar(["dt(q) - div(a*grad(q)) = f"], [("walls", "q = 0")], geometry=ring,
                                  given={"a": lambda r: around(r)}),
    round_heat(lambda q, m: [(q.at(0.5), 0), (q.at(1.5), 0)], around), **QR, axis=(0.5, 1.5))
add("annulus, flow", polar(MOMENTUM, [("walls", {"u": 0})], True, ring, nu=NU),
    round_flow(lambda uf, ur: [(v.at(r), 0) for v in (uf, ur) for r in (0.5, 1.5)], False), **UR, axis=(0.5, 1.5))
add("annulus, flow, free slip outside", polar(MOMENTUM, [("inner", {"u": 0}), ("outer", {"u": cn.free_slip})], True,
                                              ring, nu=NU),
    round_flow(lambda uf, ur: [(uf.at(0.5), 0), (ur.at(0.5), 0), (stress(uf, 1.5), 0), (ur.at(1.5), 0)], False),
    **UR, axis=(0.5, 1.5))


# ------------------------------------------------------------------------------------------- ball and shell
# u = U Y er + V grad Y + W er x grad Y (gradient on the unit sphere), one harmonic Y for each degree
def harmonic(degree, phi, theta):
    """(Y, dY/dtheta, dY/dphi / sin theta)."""
    c, s = np.cos(theta), np.sin(theta)
    if degree == 0:
        return 1 + 0 * (phi + theta), 0 * (phi + theta), 0 * (phi + theta)
    if degree == 1:
        return c + 0 * phi, -s + 0 * phi, 0 * (phi + theta)
    return s * c * np.cos(phi), (c * c - s * s) * np.cos(phi), -c * np.sin(phi)


def radial(degree, name, r):
    """Radial profiles of the forcing, those of a smooth field at the centre."""
    d, low_power = degree, r**max(degree - 1, 0)
    return {"q": r**d * (1 - 0.6 * r * r), "U": low_power * (d + 0.7 * r * r), "V": low_power * (1 - 0.4 * r * r),
            "W": r**d * (0.5 + r * r)}[name]


class Round(Case):
    def wavenumber(self, n):
        return n

    def on_grid(self, values, sim):
        phi, theta, r = (np.ravel(sim.coordinate(c)) for c in ("phi", "theta", "r"))
        return self.assemble({d: (lambda name, v=v: v(name, r).real) for d, v in values.items()}, phi, theta)

    def assemble(self, profiles, phi, theta):
        out = {}
        for d, f in profiles.items():
            Y, Yt, Yp = (v[..., None] for v in harmonic(d, phi[:, None], theta[None]))
            if self.unknowns == ["q"]:
                parts = {"q": Y * f("q")}
            else:
                U, V, W = f("U"), f("V"), f("W")
                parts = {"u": np.array([V * Yp + W * Yt, V * Yt - W * Yp, U * Y])}
                if "P" in self.unknowns:
                    parts["p"] = Y * f("P")
            for name, v in parts.items():
                out[name] = out.get(name, 0) + v
        return out


def spread(names, degrees):
    """The forcing on (phi, theta, r)."""
    def total(phi, theta, r):
        out = 0
        for d in degrees:
            Y, Yt, Yp = harmonic(d, phi, theta)
            if names == "q":
                out = out + Y * radial(d, "q", r)
            else:
                U, V, W = (radial(d, n, r) for n in "UVW")
                out = out + np.array([V * Yp + W * Yt, V * Yt - W * Yp, U * Y])
        return out
    return total


def solid(equations, walls, geometry, degrees, **params):
    def model():
        m = cn.Model(geometry(), **params)
        if "div(u) = 0" in equations:
            m.velocity("u")
            m.pressure("p")
            m.given(rank=1, f=spread("UVW", degrees))
        else:
            m.scalar("q")
            m.given(f=spread("q", degrees))
        m.equations(*equations)
        for place, c in walls:
            m.at(place, c) if isinstance(c, str) else m.at(place, **c)
        return m
    return model


def r2_lap3(q, big):
    return q.d(2).times(r2) + 2.0 * q.d().times(r1) - big * q


def solid_heat(ends):
    def write(d):
        def rows(pieces):
            (o,) = pieces
            q = o("q")
            return [(q.dt().times(r2) - NU * r2_lap3(q, d * (d + 1)), lambda r: r * r * radial(d, "q", r))], ends(q)
        return rows
    return write


def solid_flow(ends):
    def write(d):
        def rows(pieces):
            (o,) = pieces
            u, v, w, p, big = o("U"), o("V"), o("W"), o("P"), d * (d + 1)
            return ([(u.dt().times(r2) - NU * (r2_lap3(u, big + 2) + 2.0 * big * v) + p.d().times(r2),
                      lambda r: r * r * radial(d, "U", r)),
                     (v.dt().times(r2) - NU * (r2_lap3(v, big) + 2.0 * u) + p.times(r1),
                      lambda r: r * r * radial(d, "V", r)),
                     (w.dt().times(r2) - NU * r2_lap3(w, big), lambda r: r * r * radial(d, "W", r)),
                     (u.d().times(r1) + 2.0 * u - big * v, None)], ends(u, v, w))
        return rows
    return write


def add_solid(name, equations, walls, geometry, axis, rows, degrees, ball):
    names = ["U", "V", "W", "P"] if len(equations) == 2 else ["q"]
    parity = (lambda d: {"q": d, "U": d + 1, "V": d + 1, "W": d, "P": d}) if ball else None
    CASES[name] = Round(name, solid(equations, walls, geometry, degrees, nu=NU), rows, names, {}, (8, 6), degrees,
                        axis, parity=parity, bar=1e-7)


add_solid("ball, heat", HEAT, [("wall", "dr(q) + 0.5*q = 0")], lambda: cn.Ball(R), (-R, R),
          solid_heat(lambda q: [((q.d() + 0.5 * q).at(R), 0)]), (0, 1, 2), True)
add_solid("ball, flow", MOMENTUM, [("wall", {"u": 0})], lambda: cn.Ball(R), (-R, R),
          solid_flow(lambda u, v, w: [(x.at(R), 0) for x in (u, v, w)]), (1, 2), True)
add_solid("ball, flow, free slip", MOMENTUM, [("wall", {"u": cn.free_slip})], lambda: cn.Ball(R), (-R, R),
          solid_flow(lambda u, v, w: [(u.at(R), 0), (stress(v, R), 0), (stress(w, R), 0)]), (1, 2), True)
add_solid("shell, heat", HEAT, [("inner", "q = 0"), ("outer", "dr(q) = 0")], lambda: cn.Shell(0.5, 1.5), (0.5, 1.5),
          solid_heat(lambda q: [(q.at(0.5), 0), (q.d().at(1.5), 0)]), (0, 1, 2), False)
add_solid("shell, flow", MOMENTUM, [("walls", {"u": 0})], lambda: cn.Shell(0.5, 1.5), (0.5, 1.5),
          solid_flow(lambda u, v, w: [(x.at(r), 0) for x in (u, v, w) for r in (0.5, 1.5)]), (1, 2), False)
add_solid("shell, flow, free slip outside", MOMENTUM, [("inner", {"u": 0}), ("outer", {"u": cn.free_slip})],
          lambda: cn.Shell(0.5, 1.5), (0.5, 1.5),
          solid_flow(lambda u, v, w: [(x.at(0.5), 0) for x in (u, v, w)]
                     + [(u.at(1.5), 0), (stress(v, 1.5), 0), (stress(w, 1.5), 0)]), (1, 2), False)


# ------------------------------------------------------------------------- pipe: one mode exp(i (m phi + KP z))
LP, MP = 3.0, 1
KP = 2 * np.pi / LP


def pipe_force(r):
    """Amplitudes (phi, r, z) of the mode MP of ``force`` and ``smooth``."""
    parts = [lambda phi, r: force(phi, r)[0], lambda phi, r: force(phi, r)[1], smooth]
    return [hat(f, MP, 2 * np.pi)(r) for f in parts]


def pipe_wave(phi, z):
    return np.exp(1j * (MP * phi + KP * z))


def pipe(vector):
    def model():
        m = cn.Model(cn.Pipe(R, length=LP), nu=NU)
        if vector:
            m.velocity("u")
            m.pressure("p")
            m.given(rank=1, f=lambda phi, r, z: np.array([(a * pipe_wave(phi, z)).real for a in pipe_force(r)]))
            m.equations(*MOMENTUM)
            m.at("wall", u=0)
        else:
            m.scalar("q")
            m.given(f=lambda phi, r, z: (pipe_force(r)[2] * pipe_wave(phi, z)).real)
            m.equations(*HEAT)
            m.at("wall", "dr(q) + 0.5*q = 0")
        return m
    return model


def pipe_heat(m):
    def rows(pieces):
        (o,) = pieces
        q = o("q")
        return ([(q.dt().times(r2) - NU * (r2_lap(q, m) - KP**2 * q.times(r2)), times_r2(lambda r: pipe_force(r)[2]))],
                [((q.d() + 0.5 * q).at(R), 0)])
    return rows


def pipe_flow(m):
    def rows(pieces):
        (o,) = pieces
        uf, ur, uz, p = (o(v) for v in ("uf", "ur", "uz", "p"))

        def rest(v):
            return v.dt().times(r2) + NU * KP**2 * v.times(r2) - NU * r2_lap(v, m)
        return ([(rest(uf) + NU * uf - 2j * m * NU * ur + 1j * m * p.times(r1), times_r2(lambda r: pipe_force(r)[0])),
                 (rest(ur) + NU * ur + 2j * m * NU * uf + p.d().times(r2), times_r2(lambda r: pipe_force(r)[1])),
                 (rest(uz) + 1j * KP * p.times(r2), times_r2(lambda r: pipe_force(r)[2])),
                 (ur.d().times(r1) + ur + 1j * m * uf + 1j * KP * uz.times(r1), None)],
                [(v.at(R), 0) for v in (uf, ur, uz)])
    return rows


class Tube(Case):
    def size(self, N):
        return 12, N, 8

    def on_grid(self, values, sim):
        phi, r, z = (np.ravel(sim.coordinate(c)) for c in ("phi", "r", "z"))
        wave = pipe_wave(phi[:, None, None], z[None, None])
        g = {p: (wave * values[MP](p, r)[None, :, None]).real for p in self.unknowns}
        return {"q": g["q"]} if "q" in g else {"u": np.array([g["uf"], g["ur"], g["uz"]]), "p": g["p"]}


for label, vector, rows_of, names in (("heat", False, pipe_heat, ["q"]), ("flow", True, pipe_flow, ["uf", "ur", "uz", "p"])):
    CASES[f"pipe, {label}"] = Tube(
        f"pipe, {label}", pipe(vector), rows_of, names, {}, modes=(MP,), axis=(-R, R), bar=1e-7, rates=False,
        parity=lambda m: {"q": m, "uf": m + 1, "ur": m + 1, "uz": m, "p": m})


# --------------------------------------------------------------- strong contrasts, at the N of an ordinary run
def strong(contrast):
    """Profiles that vary by the factor ``contrast`` between the walls: a (from NU up), its derivative da, its
    root and derivative, the density w (from 1 down), and g = d log a / dz."""
    g = np.log(contrast) / (B - A)
    return {"a": lambda z: NU * np.exp(g * (z - A)), "da": lambda z: g * NU * np.exp(g * (z - A)),
            "sq": lambda z: np.sqrt(NU) * np.exp(g * (z - A) / 2), "w": lambda z: np.exp(-g * (z - A))}, g


FLUXES = [("bottom", "dz(q) = low"), ("top", "dz(q) = high")]
for contrast in (1e2, 1e3, 1e4):
    given, g = strong(contrast)
    a, da, sq, w = given.values()

    def full(q, k, a=a, da=da):
        return q.dt() - lap(q, k).times(a) - q.d().times(da)

    for label, equation, term in (
            ("flux form", "dt(q) - div(a*grad(q)) = f", full),
            ("expanded", "dt(q) - a*lap(q) - da*dz(q) = f", full),
            ("by direction", "dt(q) - dz(a*dz(q)) - a*dx(dx(q)) = f", full),
            ("derivative of the coefficient", "dt(q) - a*lap(q) - dz(a)*dz(q) = f", full),
            ("product of two", "dt(q) - sq*sq*lap(q) - da*dz(q) = f", full),
            ("before a flux", "dt(q) - sq*div(sq*grad(q)) = f",
             lambda q, k, a=a, da=da: q.dt() - lap(q, k).times(a) - 0.5 * q.d().times(da)),
            ("divided", "w*dt(q) - nu*lap(q) - c*dz(q) = f",
             lambda q, k, w=w, g=g: q.times(w).dt() - NU * lap(q, k) - NU * g * q.d()),
            ("weighted time derivative", "w*dt(q) - nu*lap(q) = f",
             lambda q, k, w=w: q.times(w).dt() - NU * lap(q, k))):
        params = {n: v for n, v in (("nu", NU), ("c", NU * g)) if n in words(equation)}
        for kind, walls, ends in (("values", VALUES, None),
                                  ("fluxes", FLUXES, lambda q: (q.d().at(A), q.d().at(B)))):
            if kind == "values" or label in ("flux form", "expanded"):
                add(f"contrast {contrast:g}, {label}, {kind}", scalars("q", [equation], walls, given=given, **params),
                    second(term, ends), **(Q | {"taus": []}), bar=1e-7, N=48, fine=64, ceiling=2e9)
    add(f"contrast {contrast:g}, flow, flux form",
        flow("dt(u) - div(a*grad(u)) + grad(p)" + FORCE, [("walls", {"u": 0})], given={"a": a}),
        stokes(lambda v, k, a=a: v.d().times(a).d() - k * k * v.times(a), still), **(U | {"taus": []}), N=48, fine=64, ceiling=2e8)
    add(f"contrast {contrast:g}, flow, expanded",
        flow("dt(u) - a*lap(u) - da*dz(u) + grad(p)" + FORCE, [("walls", {"u": 0})], given={"a": a, "da": da}),
        stokes(lambda v, k, a=a, da=da: lap(v, k).times(a) + v.d().times(da), still),
        **(U | {"taus": []}), N=48, fine=64, ceiling=2e8)

    def ramp(r, g=np.log(contrast) / R**2):
        return NU * np.exp(g * r * r)

    def ramp_ring(r, g=np.log(contrast)):
        return NU * np.exp(g * (r - 0.5))

    add(f"contrast {contrast:g}, disk", polar(["dt(q) - div(a*grad(q)) = f"], [("wall", "q = 0")], geometry=disk,
                                              given={"a": of_r(ramp)}),
        divided_heat(lambda q, m: [(q.at(R), 0)], ramp, lambda r, c=np.log(contrast): 2 * c * r / R**2),
        **QR, **DISK, N=48, fine=128)
    add(f"contrast {contrast:g}, annulus", polar(["dt(q) - div(a*grad(q)) = f"], [("walls", "q = 0")], geometry=ring,
                                                 given={"a": of_r(ramp_ring)}),
        divided_heat(lambda q, m: [(q.at(0.5), 0), (q.at(1.5), 0)], ramp_ring,
                     lambda r, c=np.log(contrast): c + 0 * r), **QR, axis=(0.5, 1.5), N=48, fine=64)

# short waves along the walls: the rates of the modes 12 and 24 (no forcing there)
add("flow, short waves", flow(PLAIN, [("walls", {"u": 0})], nu=NU), stokes(lambda v, k: NU * lap(v, k), still),
    **(U | {"taus": []}), across=(64,), modes=(0, 1, 2, 12, 24), fine=96)


# ------------------------------------------------------------------ data that depend on time, richer conditions
def timed(source, ends):
    """Values at TIME: ``source(n)`` a function of z, ``ends(q, n)`` rows of the conditions."""
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            (o,) = pieces
            q = o("q")
            return [(q.dt() - NU * lap(q, k), source(n))], ends(q, n)
        return rows
    return write


def two_sources(n):
    f, g = hat(f1, n, LX), hat(f2, n, LX)
    return lambda z: np.cos(3 * TIME) * f(z) + TIME**2 * g(z)


add("source that moves in time", scalars("q", ["dt(q) - nu*lap(q) = cos(3*t)*f + t**2*g"], VALUES, nu=NU),
    timed(two_sources, lambda q, n: [(q.at(A), hat(low, n, LX)), (q.at(B), hat(high, n, LX))]), **(Q | {"taus": []}))
add("wall data that move in time",
    scalars("q", ["dt(q) - nu*lap(q) = f"],
            [("bottom", "q - 0.7*dz(q) = low*cos(3*t) + 0.2*t"), ("top", "dz(q) = high*sin(2*t)")], nu=NU),
    timed(lambda n: hat(f1, n, LX),
          lambda q, n: [((q - 0.7 * q.d()).at(A), hat(low, n, LX) * np.cos(3 * TIME) + (0.2 * TIME if n == 0 else 0)),
                        (q.d().at(B), hat(high, n, LX) * np.sin(2 * TIME))]), **(Q | {"taus": []}))
add("conditions with a given profile",
    scalars("q", ["dt(q) - nu*lap(q) = f"], [("bottom", "mu*dz(q) - ee*q = low"), ("top", "ee*dz(q) + mu*q = high")],
            given=GIVEN, nu=NU),
    timed(lambda n: hat(f1, n, LX), lambda q, n: [((mu(A) * q.d() - ee(A) * q).at(A), hat(low, n, LX)),
                                                  ((ee(B) * q.d() + mu(B) * q).at(B), hat(high, n, LX))]),
    **(Q | {"taus": []}))


# ----------------------------------------------------------------------------- coupled systems of ordinary use
def shear(z):
    return 1 - z**2


def dshear(z):
    return -2 * z


def stratified(z):
    return -1 + 0.4 * z


def sheared_convection(n):
    k = 2 * np.pi * n / LX

    def rows(pieces):
        (o,) = pieces
        ux, uz, p, T = (o(v) for v in ("ux", "uz", "p", "T"))
        mean = [(p.integral(), 0)] if n == 0 else []

        def carried(v):
            return v.dt() - NU * lap(v, k) + 1j * k * v.times(shear)
        return ([(carried(ux) + uz.times(dshear) + 1j * k * p, None), (carried(uz) + p.d() - C1 * T, None),
                 (carried(T) + uz.times(stratified), hat(f1, n, LX)), (1j * k * ux + uz.d(), None)],
                [*still(ux, uz, n), (T.at(A), hat(low, n, LX)), (T.d().at(B), 0), *mean])
    return rows


def sheared_convection_model():
    m = cn.Model(box(), nu=NU, c=C1)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.given(S=shear, dS=dshear, G=stratified, f=f1, low=low)
    m.equations("dt(u) - nu*lap(u) + S*dx(u) + dS*(u@ez)*ex + grad(p) - c*T*ez = 0",
                "dt(T) - nu*lap(T) + S*dx(T) + G*(u@ez) = f", "div(u) = 0")
    m.at("walls", u=0)
    m.at("bottom", "T = low")
    m.at("top", "dz(T) = 0")
    return m


V4 = dict(unknowns=["ux", "uz", "p", "T"], fields={"u": ["ux", "uz"], "p": ["p"], "T": ["T"]}, bar=1e-7)
add("convection in a shear flow", sheared_convection_model, sheared_convection, **V4)


def full_stress(a, da):
    """div(a (grad u + its transpose)), div(u) = 0."""
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            (o,) = pieces
            ux, uz, p = (o(v) for v in ("ux", "uz", "p"))
            mean = [(p.integral(), 0)] if n == 0 else []

            def rest(v):
                return v.dt() - lap(v, k).times(a) - v.d().times(da)
            return ([(rest(ux) - 1j * k * uz.times(da) + 1j * k * p, hat(f1, n, LX)),
                     (rest(uz) - uz.d().times(da) + p.d(), hat(f2, n, LX)), (1j * k * ux + uz.d(), None)],
                    [*still(ux, uz, n), *mean])
        return rows
    return write


STRESS = "dt(u) - div(a*grad(u)) - da*grad(u@ez) + grad(p)" + FORCE
add("flow, full viscous stress", flow(STRESS, [("walls", {"u": 0})], given={"a": mu, "da": h}), full_stress(mu, h),
    **(U | {"taus": []}))
add("contrast 100, flow, full viscous stress", flow(STRESS, [("walls", {"u": 0})], given={
    n: strong(1e2)[0][n] for n in ("a", "da")}), full_stress(*(strong(1e2)[0][n] for n in ("a", "da"))),
    **(U | {"taus": []}), N=48, fine=64, ceiling=2e8)

ETA, B0 = 0.7, 1.1


def magnetic(conducting):
    def model():
        m = cn.Model(box(), nu=NU, eta=ETA, b0=B0)
        m.velocity("u")
        m.pressure("p")
        m.vector("b")
        m.given(fx=f1, fz=f2)
        m.equations("dt(u) - nu*lap(u) + grad(p) - b0*dz(b)" + FORCE, "div(u) = 0",
                    "dt(b) - eta*lap(b) - b0*dz(u) = 0")
        m.at("walls", u=0, b=cn.free_slip if conducting else 0)          # wall normal b = 0, no tangential current
        return m
    return model


def magnetic_rows(conducting):
    def write(n):
        k = 2 * np.pi * n / LX

        def rows(pieces):
            (o,) = pieces
            ux, uz, p, bx, bz = (o(v) for v in ("ux", "uz", "p", "bx", "bz"))
            mean = [(p.integral(), 0)] if n == 0 else []
            tangent = bx.d() if conducting else bx
            return ([(ux.dt() - NU * lap(ux, k) + 1j * k * p - B0 * bx.d(), hat(f1, n, LX)),
                     (uz.dt() - NU * lap(uz, k) + p.d() - B0 * bz.d(), hat(f2, n, LX)), (1j * k * ux + uz.d(), None),
                     (bx.dt() - ETA * lap(bx, k) - B0 * ux.d(), None),
                     (bz.dt() - ETA * lap(bz, k) - B0 * uz.d(), None)],
                    [*still(ux, uz, n), *((v.at(z), 0) for v in (tangent, bz) for z in (A, B)), *mean])
        return rows
    return write


MHD = dict(unknowns=["ux", "uz", "p", "bx", "bz"], fields={"u": ["ux", "uz"], "p": ["p"], "b": ["bx", "bz"]}, bar=1e-7)
add("magnetic field, conducting walls", magnetic(True), magnetic_rows(True), **MHD)
add("magnetic field, field held at the walls", magnetic(False), magnetic_rows(False), **MHD)


# --------------------------------------------------------------- line and half line: the reference is a long box
def bell(x, z):
    a = np.pi / 2 * x
    return np.exp(-z * z / 2) * (1 + z * np.cos(a) + (0.6 - 0.4 * z * z) * np.sin(a) + 0.5 * z**3 * np.cos(2 * a))


def tail(x, z):
    a = np.pi / 2 * x
    return np.exp(-z) * (1 + 0.5 * z + z * z * np.cos(a) - 0.4 * np.sin(a) + 0.3 * z * np.cos(2 * a))


# ``slowest``: with a flow towards the wall, only the first rates belong to functions that decay faster than any power;
# the next ones converge slowly in N (tests/discretize/test_half_line_taus.py compares all of them at equal N)
FAR = dict(unknowns=["q"], fields={"q": ["q"]}, bar=1e-6, N=96, fine=160)
for label, scale in (("matched", 1.0), ("twice too wide", 2.0), ("twice too narrow", 0.5)):
    def along(scale=scale):
        return cn.Box(x=cn.periodic(LX), z=cn.line(scale=scale))

    def lonely(term):
        def write(n):
            def rows(pieces):
                (o,) = pieces
                q = o("q")
                return [(term(q, 2 * np.pi * n / LX), hat(bell, n, LX))], [(q.at(-14.0), 0), (q.at(14.0), 0)]
            return rows
        return write
    add(f"line, trapped, scale {label}", scalars("q", ["dt(q) - nu*lap(q) + V*q = f"], [], along,
                                                 {"f": bell, "V": lambda z: NU * z**2}, nu=NU),
        lonely(lambda q, k: q.dt() - NU * lap(q, k) + NU * q.times(r2)), axis=(-14.0, 14.0), **FAR)
    add(f"line, strained, scale {label}", scalars("q", ["dt(q) - nu*lap(q) - c*Z*dz(q) = f"], [], along,
                                                  {"f": bell, "Z": lambda z: z}, nu=NU, c=NU),
        lonely(lambda q, k: q.dt() - NU * lap(q, k) - NU * q.d().times(r1)), axis=(-14.0, 14.0), slowest=2, **FAR)
for label, scale in (("matched", 0.25), ("half as wide", 0.125)):
    def beyond(scale=scale):
        return cn.Box(x=cn.periodic(LX), z=cn.half_line(0.0, scale=scale))

    def leaning(term, end):
        def write(n):
            def rows(pieces):
                (o,) = pieces
                q = o("q")
                return ([(term(q, 2 * np.pi * n / LX), hat(tail, n, LX))],
                        [(end(q).at(0.0), hat(low, n, LX)), (q.at(30.0), 0)])
            return rows
        return write
    for kind, condition, end in (("value", "q = low", lambda q: q), ("flux", "dz(q) = low", lambda q: q.d()),
                                 ("Robin", "q - 0.5*dz(q) = low", lambda q: q - 0.5 * q.d())):
        add(f"half line, {kind}, scale {label}",
            scalars("q", ["dt(q) - nu*lap(q) - c*dz(q) = f"], [("wall", condition)], beyond, {"f": tail}, nu=NU, c=C1),
            leaning(lambda q, k: q.dt() - NU * lap(q, k) - C1 * q.d(), end), axis=(0.0, 30.0), rates=False, **FAR)
    for kind, condition, end in (("value", "q = low", lambda q: q), ("flux", "dz(q) = low", lambda q: q.d())):
        add(f"half line, inflow, {kind}, scale {label}",
            scalars("q", ["dt(q) - nu*lap(q) - c*Z*dz(q) = f"], [("wall", condition)], beyond,
                    {"f": tail, "Z": lambda z: z}, nu=NU, c=C1),
            leaning(lambda q, k: q.dt() - NU * lap(q, k) - C1 * q.d().times(r1), end), axis=(0.0, 30.0), slowest=1, **FAR)
    add(f"half line, sloping well, scale {label}",
        scalars("q", ["dt(q) - nu*lap(q) + Z*q = f"], [("wall", "q = low")], beyond, {"f": tail, "Z": lambda z: z},
                nu=NU),
        leaning(lambda q, k: q.dt() - NU * lap(q, k) + q.times(r1), lambda q: q), axis=(0.0, 30.0), **FAR)
