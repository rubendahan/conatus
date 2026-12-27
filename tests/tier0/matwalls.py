"""Linear problems between two walls that are not flat, without any map: what ``cn.MappedBox`` is compared with.

The equations have coefficients that do not depend on x and data that are entire functions, so each Fourier mode
is solved on a flat strip that holds the domain: one particular solution and every solution without data, from
the dense equations of ``matref`` without conditions. Only the conditions, written at points of the walls
z = b(x), couple the modes. The solutions are smooth beyond the walls, which are low and smooth here."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

import conatus as cn
from matcases import C1, D1, LX, NU, f1, f2, h, high, lap, low, mu
from matref import Reference

K0 = 2 * np.pi / LX
MODES = range(-24, 25)


def bottom(x):
    return -0.5 + 0.08 * np.cos(K0 * x) + 0.03 * np.sin(2 * K0 * x)


def top(x):
    return 1.3 + 0.07 * np.sin(K0 * x)


def slope(x):
    """Derivative of ``bottom``."""
    return K0 * (-0.08 * np.sin(K0 * x) + 0.06 * np.cos(2 * K0 * x))


def wave(f, n):
    """Factor of exp(i n K0 x) in f(x, z)."""
    x = np.arange(32) * LX / 32
    w = np.exp(-1j * n * K0 * x) / 32
    return lambda z: np.tensordot(w, np.broadcast_to(f(x[:, None], np.ravel(z)[None]), (32, np.size(z))), 1)


@dataclass
class Walls:
    """``equations(o, k, n)``: list of (Term, function of z or None); ``free``: number of solutions without data of
    each mode; ``conditions``: (wall, [(unknown, order in z, order in x, factor of x)], data of x)."""
    name: str
    model: Callable
    unknowns: list
    fields: dict
    equations: Callable
    free: int
    conditions: list
    walls: tuple = (bottom, top)
    bar: float = 1e-7
    gauge: str | None = None                   # unknown known up to a constant

    def __post_init__(self):
        x = np.linspace(0, LX, 200)
        self.axis = (min(self.walls[0](x)), max(self.walls[1](x)))

    def strip(self, n):
        return Reference(lambda pieces: (self.equations(pieces[0], n * K0, n), []), self.unknowns, self.axis, 80)

    def system(self, s):
        """(matrix and right side of the conditions, {mode: (reference, coefficients of its solutions)})."""
        x = np.arange(128) * LX / 128
        solutions, worst = {}, 0
        for n in MODES:
            ref = self.strips[n]
            A = ref.L + s * ref.M
            r = ref.row_size(A)
            A, b = A / r[:, None], ref.F / r
            U, sv, V = np.linalg.svd(A, full_matrices=False)
            assert sv[-self.free] < 1e-7 * sv[-self.free - 1], (self.name, n, sv[-self.free - 2:])    # the count is right
            keep = slice(0, len(sv) - self.free)
            particular = V[keep].conj().T @ ((U[:, keep].conj().T @ b) / sv[keep])
            worst = max(worst, np.abs(A @ particular - b).max())
            solutions[n] = ref, np.column_stack([V[-self.free:].conj().T, particular])
        rows, sides = [], []
        lines = [*self.conditions, *([(None, [(self.gauge, 0, 0, 1)], 0)] if self.gauge else [])]
        for wall, terms, data in lines:
            at = x if wall is not None else np.zeros(1)
            z = wall(at) if wall is not None else np.full(1, 0.4)
            blocks, side = [], np.broadcast_to(data(at) if callable(data) else data, at.shape) + 0j
            for n in MODES:
                ref, X = solutions[n]
                v = 0
                for name, order, along, factor in terms:
                    c = factor(at) if callable(factor) else factor
                    v = v + (c * (1j * n * K0)**along * np.exp(1j * n * K0 * at))[:, None] * self.values(
                        ref, X, name, z, order)
                blocks.append(v[:, :-1])
                side = side - v[:, -1]
            rows.append(np.hstack(blocks))
            sides.append(side)
        return np.vstack(rows), np.concatenate(sides), solutions, worst

    def values(self, ref, X, name, z, order=0):
        """Values (or derivative along z) of each column of X at the points z."""
        lo, hi = self.axis
        C = X[ref.columns(name)]
        D = np.polynomial.chebyshev.chebder(C, order, axis=0) if order else C
        V = np.polynomial.chebyshev.chebvander((2 * np.ravel(z) - lo - hi) / (hi - lo), len(D) - 1)
        return (V @ D * (2 / (hi - lo))**order).reshape(*np.shape(z), X.shape[1])

    @property
    def strips(self):
        if not hasattr(self, "_strips"):
            self._strips = {n: self.strip(n) for n in MODES}
        return self._strips

    def solve(self, s, x, z):
        """{unknown: values at the points (x[i], z[i, j])}, largest residual of the equations and conditions."""
        A, b, solutions, worst = self.system(s)
        size = np.linalg.norm(A, axis=0)
        c = np.linalg.lstsq(A / size, b, rcond=1e-14)[0] / size
        worst = max(worst, np.abs(A @ c - b).max())
        out = {name: 0 for name in self.unknowns}
        for i, n in enumerate(MODES):
            ref, X = solutions[n]
            mix = X @ np.append(c[i * self.free:(i + 1) * self.free], 1)
            for name in self.unknowns:
                out[name] = out[name] + np.exp(1j * n * K0 * x)[:, None] * self.values(ref, mix[:, None], name, z)[..., 0]
        return {k: v.real for k, v in out.items()}, worst

    def dip(self, w):
        def least(w):
            A = self.system(w)[0]
            return np.linalg.svd(A / np.linalg.norm(A, axis=1)[:, None], compute_uv=False)[-1]
        return least(w) / least(w + 1e-2 * (1 + abs(w)) * np.exp(0.7j))


def native(equations, conditions, unknowns="q", walls=(bottom, top), given=None, **params):
    def model():
        sides = [w if callable(w) else float(w) for w in walls]
        m = cn.Model(cn.MappedBox(x=cn.periodic(LX), z=cn.between(bottom=sides[0], top=sides[1])), **params)
        if unknowns == "q":
            m.scalar("q")
        else:
            m.velocity("u")
            m.pressure("p")
        m.given(**(given or {}))
        m.equations(*equations)
        for place, c in conditions:
            m.at(place, c) if isinstance(c, str) else m.at(place, **c)
        return m
    return model


def one(term):
    return lambda o, k, n: [(term(o("q"), k), wave(f1, n))]


def viscous(o, k, n):
    ux, uz, p = o("ux"), o("uz"), o("p")
    return [(ux.dt() - NU * lap(ux, k) + 1j * k * p, wave(f1, n)), (uz.dt() - NU * lap(uz, k) + p.d(), wave(f2, n)),
            (1j * k * ux + uz.d(), None)]


Q = dict(unknowns=["q"], fields={"q": ["q"]}, free=2)
VALUE = [("q", 0, 0, 1)]
ENDS = [("bottom", "q = low"), ("top", "q = high")]
DATA = {"f": f1, "low": low, "high": high}
HEAT = "dt(q) - nu*lap(q) = f"
FLAT = (bottom, lambda x: 1.3 + 0 * x)
WALLS = {c.name: c for c in (
    Walls("both walls curved, values", native([HEAT], ENDS, given=DATA, nu=NU),
          equations=one(lambda q, k: q.dt() - NU * lap(q, k)),
          conditions=[(bottom, VALUE, low), (top, VALUE, high)], **Q),
    Walls("flat top, values", native([HEAT], ENDS, walls=(bottom, 1.3), given=DATA, nu=NU),
          equations=one(lambda q, k: q.dt() - NU * lap(q, k)),
          conditions=[(bottom, VALUE, low), (FLAT[1], VALUE, high)], walls=FLAT, **Q),
    Walls("both walls curved, flux", native(
        [HEAT], [("bottom", "dz(q) - B*dx(q) = low"), ("top", "q + 0.4*dz(q) = high")], given=DATA | {"B": slope}, nu=NU),
          equations=one(lambda q, k: q.dt() - NU * lap(q, k)),
          conditions=[(bottom, [("q", 1, 0, 1), ("q", 0, 1, lambda x: -slope(x))], low),
                      (top, [("q", 0, 0, 1), ("q", 1, 0, 0.4)], high)], **Q),
    Walls("both walls curved, transport", native(
        ["dt(q) - nu*lap(q) + c*dx(q) - d*dz(q) = f"], ENDS, given=DATA, nu=NU, c=C1, d=D1),
          equations=one(lambda q, k: q.dt() - NU * lap(q, k) + 1j * k * C1 * q - D1 * q.d()),
          conditions=[(bottom, VALUE, low), (top, VALUE, high)], **Q),
    Walls("both walls curved, diffusivity", native(["dt(q) - div(mu*grad(q)) = f"], ENDS, given=DATA | {"mu": mu}),
          equations=one(lambda q, k: q.dt() - q.d().times(mu).d() + k * k * q.times(mu)),
          conditions=[(bottom, VALUE, low), (top, VALUE, high)], **Q),
    Walls("both walls curved, diffusivity expanded", native(
        ["dt(q) - mu*lap(q) - h*dz(q) = f"], ENDS, given=DATA | {"mu": mu, "h": h}),
          equations=one(lambda q, k: q.dt() - q.d().times(mu).d() + k * k * q.times(mu)),
          conditions=[(bottom, VALUE, low), (top, VALUE, high)], **Q),
    Walls("both walls curved, flow", native(
        ["dt(u) - nu*lap(u) + grad(p) = fx*ex + fz*ez", "div(u) = 0"], [("walls", {"u": 0})], "up",
        given={"fx": f1, "fz": f2}, nu=NU),
          unknowns=["ux", "uz", "p"], fields={"u": ["ux", "uz"], "p": ["p"]}, equations=viscous, free=4, gauge="p",
          conditions=[(w, [(u, 0, 0, 1)], 0) for w in (bottom, top) for u in ("ux", "uz")]),
)}
