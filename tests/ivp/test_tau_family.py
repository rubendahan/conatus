"""Taus of fourth-order equations whose time derivative acts on second derivatives: with lifts in the last Chebyshev T
the discrete problem has false growing modes and a run at small dt overflowed (released 0.5.2). Oracles: the closed-form
decay rates of the clamped Stokes problem, of the stress-free one, and the byte equality of the
matrices of every problem that the rule leaves alone."""
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial import legendre as leg
from scipy import linalg as sl
from scipy import special
from scipy.optimize import brentq
from scipy.special import jv, jvp, yv, yvp

import conatus as cn
import conatus.expert as X
from conatus.errors import CorrectnessWarning, OptionError
from conatus.ir import expr as E
from conatus.ir.tau_family import growing_annuli

STOKES = "dt(lap(q)) - nu*lap(lap(q)) = 0"


def _box(complex_=False):
    return cn.Box(x=cn.periodic(2 * np.pi, complex=complex_), z=cn.walls(-1, 1))


def _model(eq=STOKES, wall="dz(q) = 0", complex_=False, nu=1.0):
    m = cn.Model(_box(complex_), nu=nu)
    m.scalar("q")
    m.equations(eq)
    m.at("walls", "q = 0", wall)
    return m


def _slowest_clamped(k):
    """-(k^2 + p^2), p tan p = -k tanh k: the slowest (even) mode of the clamped Stokes problem on (-1, 1)."""
    p = brentq(lambda p: p * np.sin(p) + k * np.tanh(k) * np.cos(p), np.pi / 2, np.pi, xtol=1e-14)
    return -(k * k + p * p), p


def _lifts(problem):
    return [n.lam for eq in problem.equations for n in eq.lhs.walk() if isinstance(n, E.Lift)]


def _plan(m, N=(8, 16)):
    return m.simulate(N, scheme="RK222", dt=1e-3).plan


@pytest.mark.parametrize("N", [24, 32, 48, 64, 96])
@pytest.mark.parametrize("wall, exact", [("dz(q) = 0", _slowest_clamped(1.0)[0]),
                                         ("dz(dz(q)) = 0", -(1 + np.pi ** 2 / 4))])
def test_no_growing_mode_and_the_slowest_rate(N, wall, exact):
    res = _model(wall=wall, complex_=True).linearize(about={"q": 0}).eigenvalues(N, k=1.0)
    w = res.values[np.isfinite(res.values)]
    assert w.real.max() < 0
    assert abs(w[np.argmax(w.real)] - exact) < 1e-7 * abs(exact)


def _rates_with_varying_viscosity(k, mu, M=40):
    """Slowest rates of the clamped Stokes problem with viscosity mu(z), by its symmetric weak form
    s int(q'r' + k^2 q r) = -int(mu ((q'' + k^2 q)(r'' + k^2 r) + 4 k^2 q'r')) on the functions (1 - z^2)^2 P_n."""
    x, w = leg.leggauss(4 * M)
    f = [leg.Legendre.basis(n) * leg.Legendre.fromroots([-1, -1, 1, 1]) for n in range(M)]
    q, q1, q2 = (np.array([g.deriv(j)(x) if j else g(x) for g in f]) for j in (0, 1, 2))
    size = np.sqrt(q1 ** 2 @ w)[:, None]
    q, q1, q2 = q / size, q1 / size, q2 / size
    a = (q2 + k * k * q) * (w * mu(x)) @ (q2 + k * k * q).T + 4 * k * k * (q1 * (w * mu(x))) @ q1.T
    return -sl.eigh(a, q1 * w @ q1.T + k * k * (q * w) @ q.T, eigvals_only=True)


@pytest.mark.parametrize("walls, N", [(cn.walls(-1, 1), (8, 48)), (cn.walls(-1, 0.2, 1), (8, (32, 32)))], ids=["one", "two pieces"])
@pytest.mark.parametrize("contrast", [3.0, 100.0])
def test_varying_viscosity_with_and_without_an_interface(walls, N, contrast):
    def mu(z):
        return np.exp(np.log(contrast) * z / 2)
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=walls))
    m.scalar("q")
    m.given(mu=mu)
    m.define("S(f) = mu*(dz(dz(f)) - dx(dx(f)))")
    m.equations("dt(lap(q)) - dz(dz(S(q))) + dx(dx(S(q))) - 4*dx(dz(mu*dx(dz(q)))) = 0")
    m.at("walls", "q = 0", "dz(q) = 0")
    w = m.linearize(about={"q": 0}).eigenvalues(N, k=1.0).values
    w = w[np.isfinite(w)]
    exact = _rates_with_varying_viscosity(1.0, mu)[:3]
    assert w.real.max() < 0
    assert np.abs(np.sort(w.real)[::-1][:3] - exact).max() < 1e-6 * abs(exact[2])


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2", "CNAB2"])
@pytest.mark.parametrize("dt", [1e-7, 1e-5, 1e-3])
def test_a_mode_decays_at_its_rate_at_every_step(scheme, dt):
    s, p = _slowest_clamped(1.0)

    def mode(x, z):
        return np.cos(x) * (np.cos(p * z) / np.cos(p) - np.cosh(z) / np.cosh(1.0))
    sim = _model().simulate((8, 48), scheme=scheme, dt=dt)
    sim.initial(q=mode, check=False)
    before = np.abs(np.asarray(sim.grid("q"))).max()
    sim.run(steps=200)
    got = np.abs(np.asarray(sim.grid("q"))).max() / before
    # second order in time: |s dt|^2 per unit of s t
    assert abs(got / np.exp(s * 200 * dt) - 1) < 1e-6 + abs(s * 200 * dt) * (s * dt) ** 2


def test_growth_returns_with_T_lifts(monkeypatch):
    """The reproducer: the same run with the taus put back in T grows."""
    monkeypatch.setattr("conatus.model.taus.tau_level", lambda *a, **k: 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = _model().simulate((8, 48), scheme="RK222", dt=1e-6)
        rng = np.random.default_rng(1)
        sim.initial(q=lambda x, z: 1e-3 * rng.standard_normal(np.broadcast(x, z).shape), check=False)
        try:
            sim.run(steps=200)
            grown = np.abs(np.asarray(sim.grid("q"))).max() > 1
        except Exception:
            grown = True
    assert grown


CASES = {                                   # equations -> level of the taus of q
    "dt(lap(q)) - nu*lap(lap(q)) = 0": 2,
    "dt(dz(dz(q))) + nu*lap(lap(q)) = 0": 2,
    "dt(q) + nu*lap(lap(q)) = 0": 0,
    "dt(q) - dt(lap(q)) + nu*lap(lap(q)) = 0": 2,
    "nu*lap(lap(q)) = 1": 0,
}


@pytest.mark.parametrize("eq", CASES)
def test_which_equations(eq):
    m = _model(eq)
    if eq.startswith("nu*"):                # steady: nothing evolves
        problem = m.discretize((8, 16)).problem
    else:
        problem = _plan(m).problem
    assert _lifts(problem) == [CASES[eq]] * 4


def test_the_unknown_that_evolves_is_another_one():
    m = cn.Model(_box(), nu=1.0)
    m.scalar("q")
    m.scalar("w")
    m.equations("dt(w) - nu*lap(lap(q)) = 0", "w - lap(q) = 0")
    m.at("walls", "q = 0", "dz(q) = 0")
    assert set(_lifts(_plan(m).problem)) == {2}


# equations of q and other unknowns; those that need a condition of their own; family of the taus of q
SYSTEMS = [
    (("dt(w) - nu*lap(lap(q)) = 0", "w - lap(q) = 0"), "", 2),
    (("dt(lap(q)) - g = 0", "g - nu*lap(lap(q)) = 0"), "", 2),
    (("dt(w) - g = 0", "w - lap(q) = 0", "g - nu*lap(lap(q)) = 0"), "", 2),
    (("dt(q) - v = 0", "dt(v) + nu*lap(lap(q)) = 0"), "", 1),                       # a beam: v is the rate of q itself
    (("dt(q) - v = 0", "dt(v) + v + nu*lap(lap(q)) = 0"), "", 1),
    (("dt(q) + 2*q - v = 0", "dt(v) + nu*lap(lap(q)) = 0"), "", 1),
    (("dt(q) + 3*dx(q) - v = 0", "dt(v) + nu*lap(lap(q)) = 0"), "", 1),
    (("1e6*(dt(q) - v) = 0", "-7*(dt(v) + nu*lap(lap(q))) = 0"), "", 1),
    (("dt(q) - v = 0", "dt(v) + g = 0", "g - nu*lap(lap(q)) = 0"), "", 1),
    (("dt(q) + g = 0", "g - nu*lap(lap(q)) = 0"), "", 0),                           # what evolves is q
    (("dt(T) - lap(T) - dx(q) = 0", "nu*lap(lap(q)) + dx(T) = 0"), "T", 0),         # q follows T at once
]


@pytest.mark.parametrize("eqs, closed, level", SYSTEMS)
def test_systems_are_read_together(eqs, closed, level):
    m = cn.Model(_box(), nu=1.0)
    for u in ("q", *(u for u in "gvwT" if any(u in e for e in eqs))):
        m.scalar(u)
    m.equations(*eqs)
    m.at("walls", "q = 0", "dz(q) = 0", *(f"{u} = 0" for u in closed))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        problem = _plan(m).problem
    assert {n.lam for e in problem.equations for n in e.lhs.walk()
            if isinstance(n, E.Lift) and str(n.args[0]).startswith("tau_q")} == {level}

# ---- the family is read from the operator, not from the way it is written -------------------------------------------
# name: equations as lists of (coefficient, term), level of the taus of q (and of other unknowns with taus), closed unknowns
FORMS = {
    "streamfunction": ([[(1, "dt(lap(q))"), (-1, "lap(lap(q))")]], 2, ""),
    "wall-normal velocity": ([[(1, "dt(dz(dz(q)))"), (1, "lap(lap(q))")]], 2, ""),
    "streamfunction, second viscosity": ([[(1, "dt(q)"), (-1, "dt(lap(q))"), (1, "lap(lap(q))")]], 2, ""),
    "streamfunction with g": ([[(1, "dt(lap(q))"), (-1, "g")], [(1, "g"), (-1, "lap(lap(q))")]], 2, ""),
    "streamfunction with w": ([[(1, "dt(w)"), (-1, "lap(lap(q))")], [(1, "w"), (-1, "lap(q)")]], 2, ""),
    "streamfunction with w and g": ([[(1, "dt(w)"), (-1, "g")], [(1, "w"), (-1, "lap(q)")], [(1, "g"), (-1, "lap(lap(q))")]], 2, ""),
    "convection": ([[(1, "dt(lap(q))"), (-1, "lap(lap(q))"), (-50, "dx(T)")], [(1, "dt(T)"), (-1, "lap(T)"), (-1, "dx(q)")]], 2, "T"),
    "rotation": ([[(1, "dt(lap(q))"), (-1, "lap(lap(q))"), (20, "dz(T)")], [(1, "dt(T)"), (-1, "lap(T)"), (-20, "dz(q)")]], 2, "T"),
    "order six, two derivatives": ([[(1, "dt(lap(q))"), (1, "lap(lap(lap(q)))")]], 2, ""),
    "order six, four derivatives": ([[(1, "dt(lap(lap(q)))"), (-1, "lap(lap(lap(q)))")]], 2, ""),
    "order eight": ([[(1, "dt(lap(q))"), (-1, "lap(lap(lap(lap(q))))")]], 3, ""),
    "hyperdiffusion": ([[(1, "dt(q)"), (1, "lap(lap(q))")]], 0, ""),
    "hyperdiffusion with g": ([[(1, "dt(q)"), (1, "g")], [(1, "g"), (-1, "lap(lap(q))")]], 0, ""),
    "Swift-Hohenberg": ([[(1, "dt(q)"), (2, "lap(q)"), (1, "lap(lap(q))")]], 0, ""),
    "order six, q evolves": ([[(1, "dt(q)"), (-1, "lap(lap(lap(q)))")]], 0, ""),
    "beam": ([[(1, "dt(q)"), (-1, "v")], [(1, "dt(v)"), (1, "lap(lap(q))")]], 1, ""),
    "damped beam": ([[(1, "dt(q)"), (-1, "v")], [(1, "dt(v)"), (0.5, "v"), (1, "lap(lap(q))")]], 1, ""),
    "beam with a viscous damping": ([[(1, "dt(q)"), (-0.3, "lap(q)"), (-1, "v")], [(1, "dt(v)"), (1, "lap(lap(q))")]], 1, ""),
    "beam with rotary inertia": ([[(1, "dt(q)"), (-1, "dt(lap(q))"), (-1, "v")], [(1, "dt(v)"), (1, "lap(lap(q))")]], 2, ""),
    "beam with g": ([[(1, "dt(q)"), (-1, "v")], [(1, "dt(v)"), (1, "g")], [(1, "g"), (-1, "lap(lap(q))")]], 1, ""),
    "slow convection": ([[(1, "lap(lap(q))"), (50, "dx(T)")], [(1, "dt(T)"), (-1, "lap(T)"), (-1, "dx(q)")]], 0, "T"),
    "hyperdiffusion coupled to T": ([[(1, "dt(q)"), (1, "lap(lap(q))"), (3, "dx(T)")], [(1, "dt(T)"), (-1, "lap(T)"), (-1, "q")]], 0, "T"),
}


def _rewritten(eqs, rng, extra):
    """Another way to write the equations: factors in or out of a bracket, signs, terms cut in two, order of the terms and
    of the equations, terms on the right-hand side, a term named by a new unknown, terms of lower order."""
    eqs, new = [list(e) for e in eqs], []
    for e in eqs:
        for u in dict.fromkeys(c for _, t in e for c in t if c in "qgwvT"):
            if rng.random() < 0.5:
                e.append((round(rng.uniform(-3, 3), 2) or 1.0, str(rng.choice([u, f"U*dx({u})"]))))
        if any("dt(q)" in t or "dt(lap(q))" in t for _, t in e) and rng.random() < 0.3:
            e.append((0.4, "dz(q)"))
        if rng.random() < 0.3:
            i = int(rng.integers(len(e)))
            c, t = e[i]
            e[i:i + 1] = [(0.25 * c, t), (0.75 * c, t)]
    if rng.random() < 0.4:                              # one term becomes an unknown of its own
        e = eqs[int(rng.integers(len(eqs)))]
        i = next((i for i, (_, t) in enumerate(e) if t not in extra and "lap(lap" not in t and "U" not in t and len(t) > 1), None)
        if i is not None:
            c, t = e[i]
            e[i] = (c, "y")
            new = [[(1, "y"), (-1, t)]]
    out = []
    for e in eqs + new:
        e = [e[i] for i in rng.permutation(len(e))]
        f = float(rng.choice([1.0, -1.0, 1e6, 1e-6, -7.0]))
        cut = int(rng.integers(1, len(e) + 1)) if rng.random() < 0.3 else len(e)
        def side(terms, a):
            return " + ".join(f"({a * c!r})*{t}" for c, t in terms) or "0"
        kind = rng.integers(3)
        if kind == 0:
            out.append(f"{side(e[:cut], f)} = {side(e[cut:], -f)}")
        elif kind == 1:
            out.append(f"{f!r}*({side(e[:cut], 1.0)}) = {f!r}*({side(e[cut:], -1.0)})")
        else:
            out.append(f"{f!r}*({side(e[:1], 1.0)}) + ({side(e[1:], 1.0)})*{f!r} = 0")
    return [out[i] for i in rng.permutation(len(out))]


def _levels(eqs, closed, order):
    m = cn.Model(_box())
    if any("U" in e for e in eqs):
        m.given(U=lambda z: 1 - z * z)
    for u in "qgwvTy":
        if any(u in e.replace("dt", "") for e in eqs):
            m.scalar(u)
    m.equations(*eqs)
    m.at("walls", *("dz(" * j + "q" + ")" * j + " = 0" for j in range(order // 2)), *(f"{u} = 0" for u in closed))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        problem = _plan(m, (8, 24)).problem
    return {n.lam for e in problem.equations for n in e.lhs.walk()
            if isinstance(n, E.Lift) and str(n.args[0]).startswith("tau_q")}


@pytest.mark.parametrize("name", FORMS)
def test_the_family_does_not_depend_on_how_the_equations_are_written(name):
    eqs, level, closed = FORMS[name]
    order = 2 * max(t.count("lap") for e in eqs for _, t in e if "dt" not in t)
    rng = np.random.default_rng(list(FORMS).index(name))
    refused = 0
    for n in range(12):
        written = [" + ".join(f"({c})*{t}" for c, t in e) + " = 0" for e in eqs] if n == 0 else _rewritten(eqs, rng, closed)
        try:
            found = _levels(written, closed, order)
        except cn.errors.BoundaryConditionError:        # all the conditions of q and v fall on one equation
            refused += 1
            continue
        assert found == {level}, written
    assert refused < 4


@pytest.mark.parametrize("term, level", [("dt(q)", 0), ("dt(dz(q))", 0), ("dt(dx(q))", 0), ("lap(q)", 0), ("dt(lap(q))", 2),
                                         ("dt(dz(dz(q)))", 2)])
def test_which_terms_of_lower_order_change_the_family(term, level):
    """Only a time derivative of two derivatives of q or more across the walls: it changes what evolves."""
    assert _levels([f"dt(q) + lap(lap(q)) - 0.01*{term} = 0"], "", 4) == {level}


@pytest.mark.parametrize("c", [0.0, 1e-6, 0.01, 1.0, 5.0])
@pytest.mark.parametrize("walls, N", [((-1, 1), 24), ((-1, 1), 48), ((-1, 0.2, 1), 24), ((-1, 0.2, 1), 48)])
@pytest.mark.parametrize("end", [("q = 0", "dz(q) = 0"), ("dz(dz(q)) = 0", "dz(dz(dz(q))) = 0")], ids=["clamped", "free"])
def test_a_beam_with_a_viscous_damping(c, walls, N, end):
    """q_tt - c lap(q_t) + lap(lap(q)) = 0: with taus in T it had growing modes as soon as c > 0, 3e6 at c = 1 and 64 modes. Both rates of
    the slowest mode against the same system between clamped or free ends in a basis of Legendre polynomials that satisfy the conditions."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(*walls)))
    m.scalar("q")
    m.scalar("v")
    m.equations(f"dt(q) - {c!r}*lap(q) - v = 0", "dt(v) + lap(lap(q)) = 0")
    m.at("bottom", *end)
    m.at("top", "q = 0", "dz(q) = 0")
    lin = m.linearize(about={"q": 0, "v": 0})
    plan = lin.discretize(N if len(walls) == 2 else (8, (N, N)), k=1.0)
    A = plan.matrices(lin.group(plan, k=1.0))
    held, w = _held(A.L.toarray(), A.M.toarray())
    growing = held[held.real > 1e-6 * abs(held)]
    assert not growing.size, growing
    exact = _legendre_beam(c, end[0] != "q = 0")
    assert abs(w - exact).min() < 1e-6 * abs(exact)


def _held(L, M):
    """(eigenvalues of s M + L that three scalings of its rows and columns leave where they are, to 1e-3; all of them), rows and columns
    first brought to the same size. The pencil has infinite eigenvalues, which rounding turns into finite ones, others at each scaling."""
    for _ in range(3):
        for axis in (1, 0):
            size = np.sqrt(np.maximum(abs(L).max(axis), abs(M).max(axis)))
            size = size[:, None] if axis == 1 else size
            L, M = L / size, M / size
    rng = np.random.default_rng(0)
    every = held = (lambda w: w[np.isfinite(w)])(sl.eigvals(-L, M))
    for _ in range(3):
        a, b = 2.0 ** rng.uniform(-1, 1, (2, len(L)))
        w = sl.eigvals(-L * a[:, None] * b, M * a[:, None] * b)
        held = held[abs(held[:, None] - w[np.isfinite(w)]).min(1) < 1e-3 * abs(held)]
    return held, every


def _legendre_beam(c, free):
    """Eigenvalue s of smallest size of (s^2 - c s A + A^2) q = 0, A = D^2 - 1: collocation at 60 Gauss points on the combinations of 40
    Legendre polynomials that satisfy the four conditions."""
    n = 40
    P = np.eye(n)
    at = lambda z, j: leg.legval(z, leg.legder(P, j, axis=0) if j else P)
    rows = np.array([at(-1.0, 2 if free else 0), at(-1.0, 3 if free else 1), at(1.0, 0), at(1.0, 1)])
    Z = sl.null_space(rows / abs(rows).max(1)[:, None])
    z, wt = leg.leggauss(60)
    F, D2, D4 = (at(z, j).T @ Z for j in (0, 2, 4))
    G = F.T * wt
    M, A, B = G @ F, G @ (D2 - F), G @ (D4 - 2 * D2 + F)
    O, eye = np.zeros_like(M), np.eye(len(M))
    s = sl.eigvals(np.block([[O, eye], [-B, c * A]]), np.block([[eye, O], [O, M]]))
    return s[np.argmin(abs(s))]


THREE = ("dt(w) - g = 0", "w - lap(q) = 0", "g - lap(lap(q)) = 0")
TWO = ("dt(lap(q)) - g = 0", "g - lap(lap(q)) = 0")


def _split(geometry, eqs, clamped):
    m = cn.Model(geometry)
    for u in ("q", *(u for u in "gw" if any(u in e for e in eqs))):
        m.scalar(u)
    m.equations(*eqs)
    m.at("walls", "q = 0", clamped)
    return m


@pytest.mark.parametrize("eqs", [TWO, THREE], ids=["two", "three equations"])
@pytest.mark.parametrize("where", ["one piece", "two pieces", "wavy walls", "annulus"])
@pytest.mark.parametrize("N", [16, 32])
def test_the_fourth_order_term_in_an_equation_without_time(eqs, where, N):
    """The fourth-order term is the definition of another unknown: the same problem, solved with the same taus."""
    if where == "annulus":
        m, exact, N, k = _split(cn.Annulus(0.5, 1.5), eqs, "dr(q) = 0"), _ring_rate(1, 0.5, 1.5), (8, N), {"m": 1}
    elif where == "wavy walls":            # slowest rate: Galerkin computation in (1 - y^2)^2 P_n(y) exp(imx), 10 x 14 functions
        box = cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: -1 + 0.1 * np.cos(x),
                                                                 top=lambda x: 1 + 0.1 * np.sin(x)))
        m, exact, N, k = _split(box, eqs, "dz(q) = 0"), -8.57896871, (16, N), {}
    else:
        z = cn.walls(-1, 1) if where == "one piece" else cn.walls(-1, 0.2, 1)
        m = _split(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=z), eqs, "dz(q) = 0")
        exact, k = _slowest_clamped(1.0)[0], {"k": 1.0}
        N = N if where == "one piece" else (8, (N, N))
    w = m.linearize(about={u.name: 0 for u in m.unknowns}).eigenvalues(N, **k).values
    w = w[np.isfinite(w)]
    assert w.real.max() < 0
    assert abs(w - exact).min() < 1e-6 * abs(exact)


@pytest.mark.parametrize("eqs", [TWO, THREE], ids=["two", "three equations"])
@pytest.mark.parametrize("scheme, dt", [("RK222", 1e-5), ("SBDF2", 1e-5), ("RK443", 1e-3)])
def test_a_run_of_the_split_equation(eqs, scheme, dt):
    s, p = _slowest_clamped(1.0)

    def mode(x, z):
        return np.cos(x) * (np.cos(p * z) / np.cos(p) - np.cosh(z) / np.cosh(1.0))

    def lap_mode(x, z):
        return -(p * p + 1) * np.cos(x) * np.cos(p * z) / np.cos(p)
    sim = _split(_box(), eqs, "dz(q) = 0").simulate((8, 32), scheme=scheme, dt=dt)
    sim.initial(q=mode, **({"w": lap_mode} if eqs is THREE else {}), check=False)
    before = np.abs(np.asarray(sim.grid("q"))).max()
    sim.run(steps=1000)
    got = np.abs(np.asarray(sim.grid("q"))).max() / before
    assert abs(got / np.exp(s * 1000 * dt) - 1) < 1e-5 + abs(s * 1000 * dt) * (s * dt) ** 2


@pytest.mark.parametrize("walls, N", [((-1, 1), 16), ((-1, 1), 32), ((-1, 0.2, 1), 16), ((-1, 0.2, 1), 24)])
@pytest.mark.parametrize("bottom, root", [(("q = 0", "dz(q) = 0"), 4.730040744862704),
                                          (("dz(dz(q)) = 0", "dz(dz(dz(q))) = 0"), 1.8751040687119611)],
                         ids=["clamped", "free end"])
def test_a_beam_neither_grows_nor_decays(walls, N, bottom, root):
    """Frequencies (root / 2)^2, root of cosh(r) cos(r) = 1 (clamped) or -1 (one free end); length 2."""
    m = cn.Model(cn.Box(z=cn.walls(*walls)))
    m.scalar("q")
    m.scalar("v")
    m.equations("dt(q) - v = 0", "dt(v) + dz(dz(dz(dz(q)))) = 0")
    m.at("bottom", *bottom)
    m.at("top", "q = 0", "dz(q) = 0")
    w = m.linearize(about={"q": 0, "v": 0}).eigenvalues(N if len(walls) == 2 else ((N, N),)).values
    w = w[np.isfinite(w)]
    assert abs(w - 1j * (root / 2) ** 2).min() < 1e-6 * (root / 2) ** 2
    assert np.abs(w.real).max() < 1e-6 * np.abs(w).max()


@pytest.mark.parametrize("walls, damping, N, said", [
    ((-1, 0.2, 1), "0.5*v", 64, True), ((-1, 0.2, 1), "0.5*v", 48, False), ((-1, 0.2, 1), "0*q", 64, False),
    ((-1, -0.9, 1), "0.5*v", 32, True), ((-1, -0.9, 1), "0*q", 32, False), ((-1, -0.9, 1), "0*q", 48, True), ((-1, 1), "0.5*v", 64, False)])
def test_a_beam_in_pieces_is_announced_where_it_keeps_growing_modes(walls, damping, N, said):
    m = cn.Model(cn.Box(z=cn.walls(*walls)))
    m.scalar("q")
    m.scalar("v")
    m.equations("dt(q) - v = 0", f"dt(v) + {damping} + dz(dz(dz(dz(q)))) = 0")
    m.at("walls", "q = 0", "dz(q) = 0")
    assert _said(m, N if len(walls) == 2 else ((N, N),), "a beam equation") == said


@pytest.mark.parametrize("N", [16, 24, 33, 48])
def test_order_eight_takes_the_next_family_and_is_announced(N):
    m = _model("dt(lap(lap(lap(q)))) - lap(lap(lap(lap(q)))) = 0", complex_=True)
    m.at("walls", "dz(dz(q)) = 0", "dz(dz(dz(q))) = 0")
    with pytest.warns(CorrectnessWarning, match="order 8 across the walls"):
        w = m.linearize(about={"q": 0}).eigenvalues(N, k=1.0).values
    assert w[np.isfinite(w)].real.max() < 0


@pytest.mark.parametrize("walls, N, said", [((-1, 1), 16, False), ((-1, 1), 32, False), ((-1, 1), 48, False),
                                            ((-1, 0.2, 1), 16, True), ((-1, 0.2, 1), 32, True)])
def test_order_six_is_announced_in_pieces_and_has_no_growing_mode_in_one(walls, N, said):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(*walls)))
    m.scalar("q")
    m.equations("dt(lap(lap(q))) - lap(lap(lap(q))) = 0")
    m.at("walls", "q = 0", "dz(q) = 0", "dz(dz(q)) = 0")
    lin = m.linearize(about={"q": 0})
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        w = lin.eigenvalues(N if len(walls) == 2 else (8, (N, N)), k=1.0).values
    assert any("order 6 along z" in str(x.message) for x in seen) == said
    if not said:
        assert w[np.isfinite(w)].real.max() < 0


@pytest.mark.parametrize("eqs, cut, N, k", [
    (("2*(dt(q) - v) = 0", "dt(v) + lap(lap(q)) = 0"), -0.19, 24, 1.0),
    (("dt(q) + 0.077*q - v = 0", "dt(v) + 0.077*v + lap(lap(q)) = 0"), -0.072, 32, 1.4),
    (("dt(q) + 0.3*dx(q) - v = 0", "dt(v) + 0.3*dx(v) + lap(lap(q)) = 0"), -0.072, 32, 1.4)], ids=["factor", "term in q", "advected"])
def test_a_beam_in_pieces_hidden_by_a_factor_or_a_term(eqs, cut, N, k):
    """The second one had 18 growing modes, 4105 +- 15397i the first, with taus in C^(2), and no warning."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(-1, cut, 1)))
    m.scalar("q")
    m.scalar("v")
    m.equations(*eqs)
    m.at("walls", "q = 0", "dz(q) = 0")
    w = m.linearize(about={"q": 0, "v": 0}).eigenvalues((8, (N, N)), k=k).values
    w = w[np.isfinite(w) & (abs(w) < 1e8)]                      # beyond: rounding of infinite eigenvalues
    assert w.real.max() < 1e-6 * abs(w).max()


def test_order_six_with_a_thin_piece_is_announced():
    """Five growing modes, 6.5e5 the largest, and a run stopped on NaN without a word."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 2.25), z=cn.walls(-1, -0.691, 1)))
    m.scalar("q")
    m.equations("dt(lap(lap(q))) - lap(lap(lap(q))) = 0")
    m.at("walls", "q = 0", "dz(q) = 0", "dz(dz(q)) = 0")
    assert _said(m, (8, (47, 47)), "order 6 along z")


@pytest.mark.parametrize("cut, N, error, said", [(0.2, 10, 1e-4, True), (0.0, 10, 3e-5, True), (0.2, 16, 0.0, False), (0.0, 16, 0.0, False)])
def test_a_coarse_rate_in_pieces_is_not_silent(cut, N, error, said):
    """The tail of the mode is 1e-11 when the rate is 1.2e-4 off: under the level that suits one interval."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(-1, cut, 1)), nu=1.0)
    m.scalar("q")
    m.equations(STOKES)
    m.at("walls", "q = 0", "dz(q) = 0")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r = m.linearize(about={"q": 0}).eigenvalues((8, (N, N)), k=1.0)
    off = abs(r.values[r.order()[0]] / _slowest_clamped(1.0)[0] - 1)
    assert off > error if said else off < 1e-8
    assert any("selected mode under-resolved" in str(x.message) for x in seen) == said == bool(r.unresolved_note)
    assert (r.order()[0] in r.unresolved) == said
    assert not said or "UNRESOLVED_TAIL_TOL_PIECES" in r.unresolved_note


def test_explain_says_what_was_seen(capsys):
    def text(wall):
        return " ".join(str(_model(wall=wall).explain(full=True)).split()) + capsys.readouterr().out
    assert "can have false growing modes" in text("dz(q) = 0")
    free = text("dz(dz(q)) = 0")
    assert "false growing modes" not in free and "can lose digits at small time steps" in free


@pytest.mark.parametrize("eqs", [("dt(q) - nu*lap(q) = 0",), ("dt(q) + nu*lap(lap(q)) = 0",)])
def test_other_equations_keep_their_matrices(eqs, monkeypatch):
    """Byte equality with the rule switched off."""
    def matrices():
        m = cn.Model(_box(), nu=0.3)
        m.scalar("q")
        m.equations(*eqs)
        m.at("walls", *(("q = 0", "dz(q) = 0") if "lap(lap" in eqs[0] else ("q = 0",)))
        pl = _plan(m)
        return [np.asarray(A.toarray()).tobytes() for g in pl.groups
                for A in (pl.matrices(g).M, pl.matrices(g).L)]
    new = matrices()
    monkeypatch.setattr("conatus.model.taus.tau_level", lambda *a, **k: 0)
    assert matrices() == new


def _expert(lam, by_hand=True):
    cs = X.CartesianCoordinates("x", "z")
    x, z = cs.coords
    bz = X.Chebyshev(z, 16, (-1, 1), dealias=1)
    D = X.Domain(cs, [X.RealFourier(x, 8, (0, 2 * np.pi), dealias=1), bz])
    q = X.Field("q", D)
    t = [X.Field(f"t{i}", D.without(z)) for i in range(4)]
    lhs = X.dt(X.lap(q)) - X.lap(X.lap(q))
    conds = [(X.interp(q, z, s), 0) for s in ("left", "right")]
    conds += [(X.interp(X.diff(q, z), z, s), 0) for s in ("left", "right")]
    if not by_hand:
        pb = X.IVP([q], name="hand")
        pb.add_equation((lhs, 0))
        pb.add_bc(*conds)
        return pb
    pb = X.IVP([q, *t], name="hand")
    pb.add_equation((lhs + sum(X.lift(t[i], bz, -1 - i, lam=lam) for i in range(4)), 0))
    for c in conds:
        pb.add_equation(c)
    return pb


def test_lifts_written_by_hand_are_kept_and_warned():
    with pytest.warns(CorrectnessWarning, match="lam=2"):
        plan = X.discretize(_expert(0))
    assert _lifts(plan.problem) == [0] * 4
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        X.discretize(_expert(2))


def test_add_bc_follows_the_rule():
    pb = _expert(0, by_hand=False)
    assert _lifts(pb) == [2] * 4
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        X.discretize(pb)


def test_a_checkpoint_of_the_earlier_placement_says_what_changed(tmp_path, monkeypatch):
    f = str(tmp_path / "old.h5")
    with monkeypatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp.setattr("conatus.model.taus.tau_level", lambda *a, **k: 0)
        old = _model().simulate((8, 16), scheme="RK222", dt=1e-3)
        old.initial(q=lambda x, z: (1 - z * z) ** 2 * np.cos(x), check=False)
        old.run(steps=2)
        old.save(f)
        q = np.asarray(old.grid("q")).copy()
    new = _model().simulate((8, 16), scheme="RK222", dt=1e-3)
    with pytest.raises(OptionError, match="0.5.3 changed the tau terms"):
        new.restart(f)
    new.restart(f, allow=("equations",))
    assert np.abs(np.asarray(new.grid("q")) - q).max() < 1e-12
    # another change of equation is not blamed on the taus where the rule does not apply
    heat = cn.Model(_box(), nu=1.0)
    heat.scalar("q")
    heat.equations("dt(q) - nu*lap(q) = 0")
    heat.at("walls", q=0)
    with pytest.raises(OptionError) as e:
        heat.simulate((8, 16), scheme="RK222", dt=1e-3).restart(f, allow=("model",))
    assert "0.5.3" not in str(e.value)


# ------------------------------------------------------------------ two circles
def _ring_rate(m, a, b):
    """-k^2 of the slowest mode of dt(lap q) = lap(lap q) with q = dr(q) = 0 on r = a and r = b, wavenumber m:
    q = A J_m(kr) + B Y_m(kr) + C r^m + D r^-m (1 and log r when m = 0)."""
    def det(k):
        rows = []
        for r in (a, b):
            h = (1.0, np.log(r)) if m == 0 else ((r / b) ** m, (a / r) ** m)
            d = (0.0, 1 / r) if m == 0 else (m / r * h[0], -m / r * h[1])
            rows += [[jv(m, k * r), yv(m, k * r), *h], [jvp(m, k * r) * k, yvp(m, k * r) * k, *d]]
        return np.linalg.det(np.array(rows))
    ks = np.linspace(0.5, 12, 400) / (b - a)
    d = [det(k) for k in ks]
    i = next(i for i in range(len(ks) - 1) if d[i] * d[i + 1] < 0)
    return -brentq(det, ks[i], ks[i + 1], xtol=1e-13) ** 2


def _ring(a, b, cylinder=False):
    m = cn.Model(cn.TaylorCouette(a, b, 2.0) if cylinder else cn.Annulus(a, b))
    m.scalar("q")
    m.equations("dt(lap(q)) - lap(lap(q)) = 0")
    m.at("walls", "q = 0", "dr(q) = 0")
    return m


@pytest.mark.parametrize("a, b", [(0.5, 1.5), (0.1, 1.0), (0.02, 1.0), (0.9, 1.0)])
@pytest.mark.parametrize("N", [32, 64, 128])
def test_annulus_no_growing_mode_and_the_slowest_rates(a, b, N):
    plan = _plan(_ring(a, b), (8, N))
    slow = []
    for g in plan.groups:
        A = plan.matrices(g)
        w = sl.eigvals(-A.L.toarray(), A.M.toarray())
        w = w[np.isfinite(w) & (abs(w) < 1e12)]
        assert w.real.max() < 0, (g, w.real.max())
        slow.append(w[np.argmax(w.real)])
    for m in range(1, 4):
        exact = _ring_rate(m, a, b)
        assert abs(slow[m] - exact) < (2e-3 if (a, N) == (0.02, 32) else 1e-5) * abs(exact)


@pytest.mark.parametrize("cylinder", [False, True])
@pytest.mark.parametrize("dt", [1e-6, 1e-5])
def test_annulus_run_decays_at_small_steps(cylinder, dt):
    sim = _ring(0.5, 1.5, cylinder).simulate((8, 48, 4) if cylinder else (8, 48), scheme="RK222", dt=dt)
    if cylinder:
        sim.initial(q=lambda phi, r, z: ((r - 0.5) * (1.5 - r)) ** 2 * (1 + np.cos(phi) + 0 * z), check=False)
    else:
        sim.initial(q=lambda phi, r: ((r - 0.5) * (1.5 - r)) ** 2 * (1 + np.cos(phi)), check=False)
    before = np.abs(np.asarray(sim.grid("q"))).max()
    sim.run(steps=400)
    assert np.abs(np.asarray(sim.grid("q"))).max() < before


def test_annulus_second_order_equations_keep_their_family():
    m = cn.Model(cn.Annulus(0.5, 1.5))
    m.scalar("T")
    m.equations("dt(T) - lap(T) = 0")
    m.at("walls", T=0)
    assert _lifts(_plan(m, (8, 24)).problem) == [2, 2]
    for a in (0.1, 0.5, 0.9):                   # the rows of an equation of order 4 are in C^(4)
        assert _lifts(_plan(_ring(a, 1.0), (8, 24)).problem) == [4] * 4


L3, L4 = "lap(lap(lap(q)))", "lap(lap(lap(lap(q))))"
HIGH = {                                # between two circles: equation -> level of the taus, growing modes announced
    f"dt(lap(lap(q))) - {L3} = 0": (6, False),
    f"dt(q) - {L3} = 0": (2, True), f"dt(lap(q)) + {L3} = 0": (2, True),
    f"dt(q) + {L4} = 0": (2, True), f"dt(lap(q)) - {L4} = 0": (2, True),
    f"dt(lap(lap(q))) + {L4} = 0": (2, True), f"dt({L3}) - {L4} = 0": (2, True),
}


def _high(equation, order=None):
    m = cn.Model(cn.Annulus(0.5, 1.0))
    m.scalar("q")
    m.equations(equation)
    m.at("walls", *("q = 0", "dr(q) = 0", "lap(q) = 0", "dr(lap(q)) = 0")[:(order or (8 if L4 in equation else 6)) // 2])
    return m


@pytest.mark.parametrize("equation", HIGH)
def test_annulus_orders_six_and_eight(equation):
    level, said = HIGH[equation]
    assert set(_lifts(_plan(_high(equation), (8, 24)).problem)) == {level}
    assert _said(_high(equation), (8, 24), "whatever the family of the taus") == said
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _high(equation).linearize(about={"q": 0}).eigenvalues((8, 24), m=1)
    assert any("whatever the family of the taus" in str(w.message) for w in rec) == said


def _system(eqs, a=0.5, inner=("q = 0", "dr(q) = 0"), outer=("q = 0", "dr(q) = 0")):
    m = cn.Model(cn.Annulus(a, 1.0))
    for u in "qgwT":
        if any(re.search(rf"\b{u}\b", e) for e in eqs):
            m.scalar(u)
    m.equations(*eqs)
    m.at("inner", *inner)
    m.at("outer", *outer)
    return m


SPLIT = [                               # dt(q) - lap(lap(lap(q))) = 0, order 6, written with equations of order 4 and 2
    (("dt(q) - lap(lap(g)) = 0", "g - lap(q) = 0"), ("q = 0", "g = 0", "lap(g) = 0")),
    (("dt(q) - lap(g) = 0", "g - lap(lap(q)) = 0"), ("q = 0", "dr(q) = 0", "g = 0")),
    (("3*g - 3*lap(q) = 0", "lap(lap(g)) - dt(q) - 2*g = 0"), ("q = 0", "g = 0", "dr(g) = 0")),
]


@pytest.mark.parametrize("eqs, walls", SPLIT)
def test_order_six_written_as_two_equations_is_announced(eqs, walls):
    """Eliminating q leaves D^4 - s D^-2 on g: what evolves is g integrated twice."""
    m = _system(eqs, inner=walls, outer=walls)
    assert _said(m, (8, 24), "of order 6 between radii")
    assert set(_lifts(_plan(m, (8, 24)).problem)) == {2}


CLOSED = ("q = 0", "dr(q) = 0", "T = 0")
QUIET = {                               # right models: q or psi follows at once, or evolves with a family that is clean
    "slow convection": (("lap(lap(q)) + 50*dphi(T) = 0", "dt(T) - lap(T) - dphi(q) = 0"), CLOSED),
    "slow convection without diffusion": (("lap(lap(q)) + 50*dphi(T) = 0", "dt(T) - dphi(q) = 0"), CLOSED[:2]),
    "slow convection, hyperdiffusion": (("lap(lap(q)) + 50*dphi(T) = 0", "dt(T) + lap(lap(T)) - dphi(q) = 0"), (*CLOSED, "dr(T) = 0")),
    "a passive source": (("lap(lap(q)) - T = 0", "dt(T) - lap(T) = 0"), CLOSED),
    "convection": (("dt(lap(q)) - lap(lap(q)) + 50*dphi(T) = 0", "dt(T) - lap(T) - dphi(q) = 0"), CLOSED),
    "streamfunction with w": (("dt(w) - lap(lap(q)) = 0", "w - lap(q) = 0"), CLOSED[:2]),
    "hyperdiffusion": (("dt(q) + lap(lap(q)) = 0",), CLOSED[:2]),
    "hyperdiffusion, two equations of order 2": (("dt(q) + lap(w) = 0", "w - lap(q) = 0"), ("q = 0", "w = 0")),
    "hyperdiffusion, one equation of order 4": (("dt(q) + w = 0", "w - lap(lap(q)) = 0"), CLOSED[:2]),
    "streamfunction and vorticity": (("dt(w) - lap(w) = 0", "w - lap(q) = 0"), ("q = 0", "w = 0")),
}


@pytest.mark.parametrize("name", QUIET)
def test_right_models_between_two_circles_are_not_warned(name):
    eqs, walls = QUIET[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        _plan(_system(eqs, inner=walls, outer=walls), (8, 24))


@pytest.mark.parametrize("a", [0.05, 0.5])
def test_a_flow_between_two_cylinders_is_not_warned(a):
    """Velocity and pressure, order 2, also at a small ratio of the radii."""
    m = cn.Model(cn.Annulus(a, 1.0), nu=1.0)
    m.vector("u")
    m.scalar("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
    m.at("walls", u=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        _plan(m, (8, 40))


@pytest.mark.parametrize("a, side, hidden, said", [(0.05, "inner", "w - dr(q)", True), (0.05, "inner", "w", True), (0.05, "outer", "w", False),
                                                   (0.3, "inner", "w", False), (0.05, None, None, False)])
def test_a_second_derivative_hidden_in_an_unknown_is_announced(a, side, hidden, said):
    """w = lap(q) as an unknown: the condition on the inner circle shows a first derivative at most. A model refuses it, a problem
    written by hand does not: the condition on dr(q) is replaced in the problem of a clamped model."""
    problem = _plan(_system(("dt(w) - lap(lap(q)) = 0", "w - lap(q) = 0"), a), (8, 40)).problem
    equations = []
    replaced = 0
    for eq in problem.equations:
        traces = [n for n in eq.lhs.walk() if isinstance(n, E.Interpolate)]
        if (side and traces and traces[0].position == {"inner": a, "outer": 1.0}[side]
                and traces[0].args[0].order_in(traces[0].coord) == 1):
            lhs = traces[0].rebuild((next(v for v in problem.variables if v.name == "w"),))
            eq = SimpleNamespace(lhs=lhs if hidden == "w" else lhs - traces[0])
            replaced += 1
        equations.append(eq)
    assert replaced == bool(side)
    assert bool(growing_annuli(SimpleNamespace(equations=equations, variables=problem.variables))) == said


@pytest.mark.parametrize("equation, order", [("lap(lap(q)) = 1", 4), (f"{L3} = 1", 6), (f"{L4} = 1", 8)])
def test_a_steady_solve_between_two_circles_is_not_warned(equation, order):
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        _high(equation, order).solve((8, 24))


def _said(m, N, words):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _plan(m, N)
    return any(words in str(w.message) for w in rec)


@pytest.mark.parametrize("a, N, said", [(0.1, 16, True), (0.1, 24, False), (0.02, 32, True), (0.3, 16, False), (0.7, 9, False)])
def test_annulus_too_few_modes_are_named(a, N, said):
    """At a ratio of 0.1 with 16 modes the slowest rate is 3e-4 off: 0.5.3 said nothing in its first version."""
    assert _said(_ring(a, 1.0), (8, N), "modes along r are few for radii") == said


@pytest.mark.parametrize("a, N, said", [(0.1, 10, False), (0.1, 16, True), (0.5, 16, False), (0.5, 24, True), (0.9, 48, False)])
def test_a_plate_between_two_circles_is_announced(a, N, said):
    m = cn.Model(cn.Annulus(a, 1.0))
    m.scalar("q")
    m.scalar("v")
    m.equations("dt(q) - v = 0", "dt(v) + lap(lap(q)) = 0")
    m.at("walls", "q = 0", "dr(q) = 0")
    assert _said(m, (8, N), "a beam equation") == said


WALL = {"clamped": "dr(q) = 0", "stress-free": "lap(q) - {}*dr(q) = 0", "even": "lap(q) = 0"}


def _hyper_rate(m, a, b, walls=("clamped", "clamped")):
    """-kappa^4, the slowest rate of dt(q) + lap(lap(q)) = 0 between circles where q = 0: q = J, Y (lap q = -kappa^2 q), I, K (+) of
    order m in kappa r."""
    F = (special.jv, special.yv, special.iv, special.kv)
    D = (special.jvp, special.yvp, special.ivp, special.kvp)

    def second(k, r, wall, f, d, sign):
        return (0.0 if wall == "clamped" else sign * k * k * f(m, k * r)) + {"clamped": 1.0, "stress-free": -2 / r, "even": 0.0}[wall] * k * d(m, k * r)

    def det(k):
        M = np.array([[f(m, k * r) for f in F] for r in (a, b)]
                     + [[second(k, r, w, f, d, e) for f, d, e in zip(F, D, (-1, -1, 1, 1), strict=True)] for r, w in zip((a, b), walls, strict=True)])
        return np.linalg.det(M / abs(M).max(0))
    ks = np.linspace(1.0, 12.0, 400) / (b - a)
    v = [det(k) for k in ks]
    i = next(i for i in range(len(v) - 1) if v[i] * v[i + 1] < 0)
    return -brentq(det, ks[i], ks[i + 1], xtol=1e-13) ** 4


def _hyper(a, split=False, walls=("clamped", "clamped")):
    m = cn.Model(cn.Annulus(a, 1.0))
    m.scalar("q")
    if split:
        m.scalar("g")
        m.equations("dt(q) + g = 0", "g - lap(lap(q)) = 0")
    else:
        m.equations("dt(q) + lap(lap(q)) = 0")
    for side, r, wall in zip(("inner", "outer"), (a, 1.0), walls, strict=True):
        m.at(side, "q = 0", WALL[wall].format(repr(2 / r)))
    return m


@pytest.mark.parametrize("split", [False, True], ids=["one equation", "two"])
@pytest.mark.parametrize("walls", [("clamped", "clamped"), ("stress-free", "stress-free"), ("clamped", "stress-free"), ("even", "even")],
                         ids=lambda w: " ".join(w))
@pytest.mark.parametrize("a", [0.1, 0.35, 0.55, 0.75, 0.93])
@pytest.mark.parametrize("N", [24, 48])
def test_hyperdiffusion_between_two_circles_has_no_growing_mode(a, N, walls, split):
    plan = _plan(_hyper(a, split, walls), (8, N))
    for g in plan.groups:
        A = plan.matrices(g)
        held, w = _held(A.L.toarray(), A.M.toarray())
        assert held.real.max() < 0, (g, held.real.max())
        m = abs(int(g.m))
        if m < 4:
            exact = _hyper_rate(m, a, 1.0, walls)
            assert abs(w - exact).min() < (1e-2 if a * N < 3 else 1e-4) * abs(exact)


@pytest.mark.parametrize("a, walls, said", [(0.02, ("stress-free", "clamped"), True), (0.05, ("even", "even"), True), (0.1, ("even", "even"), False),
                                            (0.02, ("clamped", "stress-free"), False)])
def test_a_small_inner_circle_with_a_second_derivative_is_announced(a, walls, said):
    """dt(q) + lap(lap(q)) = 0 keeps growing modes there with every family tried."""
    assert _said(_hyper(a, walls=walls), (8, 32), "prescribed on the inner circle") == said


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2"])
@pytest.mark.parametrize("a, dt", [(0.1, 1e-6), (0.1, 1e-9), (0.2, 1e-6)])
def test_hyperdiffusion_between_two_circles_decays_at_small_steps(a, dt, scheme):
    sim = _hyper(a).simulate((8, 24), scheme=scheme, dt=dt)
    sim.initial(q=lambda phi, r: ((r - a) * (1.0 - r)) ** 2 * (1 + np.cos(phi)), check=False)
    before = np.abs(np.asarray(sim.grid("q"))).max()
    sim.run(steps=3000)
    assert np.abs(np.asarray(sim.grid("q"))).max() < before
