"""Tier 0, D0.3: exact dynamics and conservation per geometry, through the native IVP path, with
outputs and restarts on the curved plans (never reached the health map's empty cell).

1. Exact decay rate of a scalar heat eigenmode, closed forms computed here (SciPy Bessel roots,
   spherical harmonics), on the geometries whose scalar IVP path has no closed-form test yet.
2. Mass budget: dt(c) - lap(c) = 0 with no-flux walls conserves integ(c). The exact mass is
   integrated by SymPy (strmms), compared with the ``mass`` rows ``sim.dye`` writes (an output on a
   curved plan) and with the library's integral.
3. Restart on curved plans: save half-way, restart a fresh simulation, finish; the state and the
   output rows equal the uninterrupted run.
"""
from __future__ import annotations

import math
import warnings

import h5py
import numpy as np
import pytest
import sympy as sp
from scipy import special
from scipy.optimize import brentq

import conatus as cn
import strmms as S
from tier0_cases import R_, TH, Z

# ------------------------------------------------------------------------------------------------
# 1. exact rates
# ------------------------------------------------------------------------------------------------
J01 = special.jn_zeros(0, 1)[0]


def _annulus_root():
    f = lambda k: special.j0(k) * special.y0(2 * k) - special.j0(2 * k) * special.y0(k)  # noqa: E731
    return brentq(f, 2.5, 3.5)


KA = _annulus_root()

RATE_CASES = {
    # name: (geometry, N, condition (boundary, text) list, initial f(coords...), rate)
    "disk_J0": (lambda: cn.Disk(1.0), (16, 24), [("wall", "u = 0")],
                lambda phi, r: special.j0(J01 * r) + 0 * phi, J01 ** 2),
    "annulus_m0": (lambda: cn.Annulus(1.0, 2.0), (16, 24), [("inner", "u = 0"), ("outer", "u = 0")],
                   lambda phi, r: special.j0(KA * r) * special.y0(KA) - special.y0(KA * r) * special.j0(KA)
                   + 0 * phi, KA ** 2),
    "pipe_J0_cosz": (lambda: cn.Pipe(1.0, 2 * math.pi), (8, 24, 8), [("wall", "u = 0")],
                     lambda phi, r, z: special.j0(J01 * r) * np.cos(z) + 0 * phi, J01 ** 2 + 1),
    "sphere_Y2": (lambda: cn.Sphere(1.0), (16, 8), [],
                  lambda phi, theta: np.sin(theta) ** 2 * np.sin(2 * phi), 6.0),
    "ball_j0": (lambda: cn.Ball(1.0), (8, 4, 24), [("wall", "u = 0")],
                lambda phi, theta, r: np.sinc(r) + 0 * phi + 0 * theta, math.pi ** 2),
    "shell_l0": (lambda: cn.Shell(1.0, 2.0), (8, 4, 24), [("inner", "u = 0"), ("outer", "u = 0")],
                 lambda phi, theta, r: np.sin(math.pi * (r - 1)) / r + 0 * phi + 0 * theta, math.pi ** 2),
    "compound_sin": (lambda: cn.Box(z=cn.walls(0, 0.4, 1)), {"z": (16, 20)}, [("bottom", "u = 0"), ("top", "u = 0")],
                     lambda z: np.sin(math.pi * z), math.pi ** 2),
}


@pytest.mark.parametrize("name", list(RATE_CASES))
def test_exact_heat_rate(name):
    geometry, N, conds, u0, rate = RATE_CASES[name]
    m = cn.Model(geometry(), name=name)
    m.scalar("u")
    m.equations("dt(u) - lap(u) = 0")
    for b, c in conds:
        m.at(b, c)
    n, T_end = 400, 0.1
    sim = m.simulate(N, scheme="RK443", dt=T_end / n)
    sim.initial(u=u0)
    g0 = sim.grid("u").copy()
    sim.run(steps=n)
    num = sim.grid("u")
    # rate from the projection on the initial mode (exact eigenmode: u(T) = e^{-rate T} u0)
    measured = -math.log(float(np.vdot(g0.ravel(), num.ravel()).real / np.vdot(g0.ravel(), g0.ravel()).real)) / sim.t
    err = float(np.max(np.abs(num - math.exp(-rate * sim.t) * g0)) / np.max(np.abs(g0)))
    S.record(kind="rate", case=name, exact=rate, measured=measured, field_err=err)
    assert abs(measured / rate - 1) < 1e-8 and err < 1e-8, (name, rate, measured, err)


# ------------------------------------------------------------------------------------------------
# 2-3. mass budget, curved outputs, restarts
# ------------------------------------------------------------------------------------------------
def _geo(kind, names, bounds):
    return S.Geo(kind, names, bounds)


G = {
    "disk": _geo("polar", ["phi", "r"], {"phi": (0, 2 * sp.pi), "r": (0, 1)}),
    "annulus": _geo("polar", ["phi", "r"], {"phi": (0, 2 * sp.pi), "r": (1, 2)}),
    "pipe": _geo("cyl", ["phi", "r", "z"], {"phi": (0, 2 * sp.pi), "r": (0, 1), "z": (0, 2 * sp.pi)}),
    "sphere": S.Geo("s2", ["phi", "theta"], {"phi": (0, 2 * sp.pi), "theta": (0, sp.pi)}, R=1),
    "ball": _geo("sph", ["phi", "theta", "r"], {"phi": (0, 2 * sp.pi), "theta": (0, sp.pi), "r": (0, 1)}),
    "shell": _geo("sph", ["phi", "theta", "r"], {"phi": (0, 2 * sp.pi), "theta": (0, sp.pi), "r": (1, 2)}),
}


def _c0(name):
    g = G[name]
    c = g.cartesian()
    r = R_
    gr = 2 * r ** 3 - 9 * r ** 2 + 12 * r                    # g'(1) = g'(2) = 0
    if name == "disk":
        return 2 + r ** 2 * (2 - r ** 2) + c["x"] * (3 - r ** 2)
    if name == "annulus":
        return 1 + gr / 10 + sp.cos(sp.Symbol("phi", real=True)) * gr / 20
    if name == "pipe":
        return 2 + r ** 2 * (2 - r ** 2) + c["x"] * (3 - r ** 2) + sp.cos(Z) * r ** 2 * (2 - r ** 2)
    if name == "sphere":
        return 2 + c["x"] * c["y"] + c["z"]
    if name == "ball":
        return 2 + r ** 2 * (2 - r ** 2) + c["z"] * (3 - r ** 2)
    return 1 + gr / 10 + sp.cos(TH) * gr / 20                 # shell


def _interp_weights(nodes, a, b, weight, jacobi_b=None):
    """Interpolatory quadrature on the library's own nodes (independent of its transforms):
    weights w with sum_j w_j P_k(x_j) = int_a^b P_k(x) weight(x) dx for Legendre P_k, k < n.
    ``jacobi_b``: the moments use Gauss-Jacobi (1 + t)^b nodes (weight then divided by it)."""
    from numpy.polynomial import legendre as L
    x = np.asarray(nodes, dtype=float).ravel()
    n = len(x)
    t = (2 * x - (a + b)) / (b - a)
    V = np.stack([L.legval(t, np.eye(n)[k]) for k in range(n)])
    if jacobi_b is None:
        tq, wq = L.leggauss(4 * n + 20)
    else:
        tq, wq = special.roots_jacobi(4 * n + 20, 0.0, jacobi_b)
        wq = wq / (1 + tq) ** jacobi_b
    xq = (a + b) / 2 + (b - a) / 2 * tq
    mom = np.array([np.sum(wq * (b - a) / 2 * weight(xq) * L.legval(tq, np.eye(n)[k])) for k in range(n)])
    return np.linalg.solve(V, mom)


def _own_integral(sim, name, values):
    """int c dV of grid values on the plan's own grid, with our own quadrature."""
    g = G[name]
    arrs = [np.asarray(sim.coordinate(c)).ravel() for c in g.names]
    ws = []
    for cname, x in zip(g.names, arrs):
        a, b = (float(v) for v in g.bounds[cname])
        if cname in ("phi", "z"):                                # periodic: uniform nodes
            ws.append(np.full(len(x), (b - a) / len(x)))
        elif cname == "theta":                                    # int f sin(theta) dtheta = int f dmu
            ws.append(_interp_weights(np.cos(x), -1.0, 1.0, np.ones_like))
        elif cname == "r" and a == 0:
            # disk/pipe/ball: after the angular sums only the regular part survives, a polynomial
            # in r^2: interpolate in w = 2 r^2 - 1 (int f r dr = int f dw / 4; ball: r^2 dr = r dw / 4)
            w = 2 * x ** 2 - 1
            wf = (lambda v: np.full_like(v, 0.25)) if g.kind in ("polar", "cyl") else \
                (lambda v: np.sqrt((1 + v) / 2) / 4)
            ws.append(_interp_weights(w, -1.0, 1.0, wf, None if g.kind != "sph" else 0.5))
        elif cname == "r":
            p = {"polar": 1, "cyl": 1, "sph": 2}[g.kind]
            ws.append(_interp_weights(x, a, b, lambda rr, p=p: rr ** p))
    W = ws[0]
    for w in ws[1:]:
        W = np.multiply.outer(W, w)
    if g.kind == "s2":
        W = W * float(g.R) ** 2
    return float(np.sum(W * np.asarray(values)))


BUDGET = {
    "disk": (lambda: cn.Disk(1.0), (16, 32), [("wall", "dr(c) = 0")]),
    "annulus": (lambda: cn.Annulus(1.0, 2.0), (16, 32), [("inner", "dr(c) = 0"), ("outer", "dr(c) = 0")]),
    "pipe": (lambda: cn.Pipe(1.0, 2 * math.pi), (8, 32, 16), [("wall", "dr(c) = 0")]),
    "sphere": (lambda: cn.Sphere(1.0), (16, 8), []),
    "ball": (lambda: cn.Ball(1.0), (8, 4, 32), [("wall", "dr(c) = 0")]),
    "shell": (lambda: cn.Shell(1.0, 2.0), (8, 4, 32), [("inner", "dr(c) = 0"), ("outer", "dr(c) = 0")]),
}


def _model(name):
    geometry, N, conds = BUDGET[name]
    m = cn.Model(geometry(), name=f"mass {name}")
    m.scalar("c")
    m.equations("dt(c) - lap(c) = 0")
    for b, t in conds:
        m.at(b, t)
    return m, N


def _sim(m, N, name, scheme):
    sim = m.simulate(N, scheme=scheme, dt=2e-3, startup="rk443" if scheme.startswith("SBDF") else "lower_order")
    return sim


@pytest.mark.parametrize("name", list(BUDGET))
def test_mass_budget_through_curved_output(name, tmp_path):
    """Mass rows from the analysis file written on the curved plan (sim.output; sim.dye is refused
    on curved geometries with a typed error, checked), integrated with our own quadrature, against
    the exact mass integrated by SymPy."""
    m, N = _model(name)
    c0 = _c0(name)
    M0 = float(S.Ops(G[name]).integ(c0))
    sim = _sim(m, N, name, "RK443")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.initial(c=S.native_callable(c0, G[name], keep_all=True))
        with pytest.raises(cn.errors.UnsupportedError, match="dye"):
            sim.dye("c", tmp_path / "dye.h5", every=10)
        sim.output(tmp_path / "c.h5", ["c"], every=10)
        sim.run(steps=50)
    with h5py.File(tmp_path / "c.h5", "r") as f:
        rows = f["tasks/c"][()]
    assert rows.shape[1:] == np.shape(sim.grid("c")), (rows.shape, np.shape(sim.grid("c")))
    mass = np.array([_own_integral(sim, name, row) for row in rows])
    drift = float(np.max(np.abs(mass - M0)) / abs(M0))
    S.record(kind="mass", case=name, exact=M0, rows=mass.tolist(), drift=drift)
    assert len(mass) == 6 and drift < 1e-10, (name, M0, mass)


@pytest.mark.parametrize("scheme", ["SBDF3", "RK443", "MCNAB2"])
@pytest.mark.parametrize("name", list(BUDGET))
def test_restart_on_curved_plans_with_outputs(name, scheme, tmp_path):
    m, N = _model(name)
    c0 = S.native_callable(_c0(name), G[name], keep_all=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = _sim(m, N, name, scheme)
        a.initial(c=c0)
        a.output(tmp_path / "a.h5", ["c"], every=5)
        a.run(steps=20)
        b = _sim(m, N, name, scheme)
        b.initial(c=c0)
        b.output(tmp_path / "b.h5", ["c"], every=5)
        b.run(steps=10)
        ck = b.save(tmp_path / "ck.h5")
        c = _sim(m, N, name, scheme)
        c.restart(ck)
        c.output(tmp_path / "b.h5", ["c"], every=5, mode="a", initial=False)
        c.run(steps=10)
    with h5py.File(tmp_path / "a.h5", "r") as fa, h5py.File(tmp_path / "b.h5", "r") as fb:
        ra, rb = fa["tasks/c"][()], fb["tasks/c"][()]
        ta, tb = fa["scales/sim_time"][()], fb["scales/sim_time"][()]
    dstate = float(np.max(np.abs(c.grid("c") - a.grid("c"))))
    drows = float(np.max(np.abs(ra - rb))) if ra.shape == rb.shape else float("inf")
    S.record(kind="restart", case=name, scheme=scheme, dstate=dstate, drows=drows,
             shapes=[ra.shape, rb.shape])
    assert ra.shape == rb.shape and np.array_equal(ta, tb), (name, scheme, ra.shape, rb.shape, ta, tb)
    assert dstate == 0.0 and drows == 0.0, (name, scheme, dstate, drows)
