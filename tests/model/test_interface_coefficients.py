"""Interface conditions of a compound interval follow from the values of the coefficient, whatever
its spelling: a given, a user function of a continuous field, ``sign``, ``abs``, powers, quotients.

``dx(K(s)*dx(u)) = 0`` with ``K = 0.1 | 1`` and ``s = x`` gave ``u(0) = 1/2`` with a residual at
rounding and no warning (0.5.2 and before), because only the given fields were looked at.
Oracles: closed forms, a quadrature of ``1/k`` (scipy), and :func:`collocation`, a dense NumPy
Chebyshev collocation per piece with the flux matched explicitly (no Conatus code)."""
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import conatus as cn
from conatus.errors import BoundaryConditionError, DefaultChoiceWarning, OptionError, UnsupportedError

K1, K2 = 0.1, 1.0


def step(lo, hi, at=0.0):
    return lambda x: np.where(x < at, lo, hi)


def cheb(n, a, b):
    """Chebyshev extreme points on [a, b] (ascending) and the first-derivative matrix."""
    j = np.arange(n + 1)
    x = -np.cos(np.pi * j / n)
    c = np.where((j == 0) | (j == n), 2.0, 1.0) * (-1.0) ** j
    dx = x[:, None] - x[None, :]
    D = np.outer(c, 1 / c) / (dx + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    return a + (x + 1) * (b - a) / 2, D * 2 / (b - a)


def collocation(points, ks, c=0.0, r=0.0, f=0.0, left=0.0, right=1.0, n=24):
    """(k u')' - c u' - r u = f with constant k per piece: values at the nodes of every piece, with
    u and k u' matched at each interface. Returns (matrix, right side, nodes, interior rows)."""
    m, P = n + 1, len(ks)
    A, rhs, X = np.zeros((m * P, m * P)), np.zeros(m * P), []
    inner = np.zeros(m * P, bool)
    for p, k in enumerate(ks):
        x, D = cheb(n, points[p], points[p + 1])
        s = slice(p * m, (p + 1) * m)
        A[s, s] = k * D @ D - c * D - r * np.eye(m)
        rhs[s] = f
        inner[p * m + 1:(p + 1) * m - 1] = True
        X.append(x)
    for p in range(P):
        first, last = p * m, (p + 1) * m - 1
        A[last], rhs[last] = 0, 0
        if p < P - 1:
            A[last, last], A[last, last + 1] = 1, -1
        if p > 0:
            A[first], rhs[first] = 0, 0
            for q, sign in ((p - 1, 1), (p, -1)):
                _, D = cheb(n, points[q], points[q + 1])
                A[first, q * m:(q + 1) * m] = sign * ks[q] * D[-1 if q < p else 0]
    A[0], A[0, 0], rhs[0] = 0, 1, left
    A[-1], A[-1, -1], rhs[-1] = 0, 1, right
    return A, rhs, np.concatenate(X), inner


def model(eq, walls=(-1, 0, 1), functions=None, left=0, right=1, params=None, **given):
    m = cn.Model(cn.Box(x=cn.walls(*walls)), name="layers", **(params or {}))
    m.scalar("u")
    m.given(**given)
    for name, fn in (functions or {}).items():
        m.function(name, fn)
    m.equations(eq)
    m.at(f"x={walls[0]}", u=left)
    m.at(f"x={walls[-1]}", u=right)
    return m


def two_layers(x, k1=K1, k2=K2):
    u0 = k2 / (k1 + k2)
    return np.where(x < 0, u0 * (x + 1), 1 + (u0 - 1) * (1 - x))


def error(m, exact, N=(24, 24)):
    sol = m.solve(N)
    return float(np.max(np.abs(sol.grid("u") - exact(sol.coordinate("x"))))), sol


def interface_taus(c):
    return [t.condition for t in c.taus if t.boundary.startswith("interface")]


# ---- one coefficient, many spellings ---------------------------------------------------------------

SPELLINGS = {
    "user function": ("dx(K(s)*dx(u)) = 0", {"K": step(K1, K2)}, {}),
    "quotient": ("dx(dx(u)/K(s)) = 0", {"K": step(1 / K1, 1 / K2)}, {}),
    "sign": ("dx((11 + 9*sign(s))*dx(u)) = 0", {}, {}),
    "abs": ("dx(abs(9 + 11*sign(s))*dx(u)) = 0", {}, {}),
    "power": ("dx(K(s)**2*dx(u)) = 0", {"K": step(K1**0.5, K2**0.5)}, {}),
    "inverse root": ("dx(K(s)**(-0.5)*dx(u)) = 0", {"K": step(K1**-2, K2**-2)}, {}),
    "step and parameters": ("dx((a + (b - a)*H(s))*dx(u)) = 0",
                            {"H": lambda s: np.heaviside(s, 0.5)}, {"a": K1, "b": K2}),
    "exponential": ("dx(exp(a*H(s))*dx(u)) = 0", {"H": step(0, 1)}, {"a": np.log(10)}),
    "two factors": ("dx(P(s)*Q(s)*dx(u)) = 0", {"P": step(0.2, 5), "Q": step(5, 2)}, {}),
    "two terms": ("dx(a*dx(u)) + dx((b - a)*H(s)*dx(u)) = 0", {"H": step(0, 1)},
                  {"a": K1, "b": K2}),
    "constant outside": ("-3*dx(K(s)*dx(u)) = 0", {"K": step(K1, K2)}, {}),
    "function of a derivative": ("dx(K(dx(q))*dx(u)) = 0", {"K": lambda d: np.where(d < 0, K1, K2)},
                                 {}),
    "function of a function": ("dx(K(tanh(s) + s**3)*dx(u)) = 0", {"K": step(K1, K2)}, {}),
}


@pytest.mark.parametrize("name", SPELLINGS)
def test_every_spelling_gives_the_flux_condition(name):
    eq, functions, params = SPELLINGS[name]
    m = model(eq, functions=functions, params=params,
              **({"q": lambda x: np.abs(x)} if "q" in eq else {"s": lambda x: x}))
    err, sol = error(m, two_layers)
    assert err < 1e-12
    assert any("Interface x = 0" in n and "flux" in n for n in m.compile((24, 24)).notes)
    assert "flux" in m.explain(N=(24, 24))


def test_same_answer_as_the_given_spelling():
    """The user function and the given are the same discrete problem: equal to rounding."""
    a = model("dx(k*dx(u)) = 0", k=step(K1, K2)).solve((20, 28))
    b = model("dx(K(s)*dx(u)) = 0", functions={"K": step(K1, K2)}, s=lambda x: x).solve((20, 28))
    assert np.max(np.abs(a.grid("u") - b.grid("u"))) < 1e-14


def test_against_a_collocation_with_explicit_flux_matching():
    """Diffusion, advection, reaction and a source: (k u')' - u' - 2 u = 3 (solution not a
    polynomial), four pieces of which one is thin."""
    pts, ks = (-1, -0.2, -0.19, 0.5, 1), (1.0, 1e-3, 20.0, 0.3)

    def K(x):
        return np.select([x < -0.2, x < -0.19, x < 0.5], ks[:3], ks[3])
    m = model("dx(K(s)*dx(u)) - dx(u) - 2*u = 3", walls=pts, functions={"K": K}, s=lambda x: x)
    sol = m.solve((32, 24, 32, 32))
    A, b, X, _ = collocation(pts, ks, c=1.0, r=2.0, f=3.0, n=30)
    ref, U, x = np.linalg.solve(A, b), sol.grid("u"), sol.coordinate("x")
    for p in range(4):
        i = (x > pts[p]) & (x < pts[p + 1])
        j = slice(31 * p, 31 * (p + 1))
        t = 2 * (X[j] - pts[p]) / (pts[p + 1] - pts[p]) - 1
        c = np.polynomial.chebyshev.chebfit(t, ref[j], 30)
        v = np.polynomial.chebyshev.chebval(2 * (x[i] - pts[p]) / (pts[p + 1] - pts[p]) - 1, c)
        assert np.max(np.abs(v - U[i])) < 1e-9, p


@pytest.mark.parametrize("contrast", [1e-6, 1e-3, 1e3, 1e6])
def test_strong_contrasts(contrast):
    m = model("dx(K(s)*dx(u)) = 0", functions={"K": step(1.0, contrast)}, s=lambda x: x)
    err, _ = error(m, lambda x: two_layers(x, 1.0, contrast))
    assert err < 1e-11


@pytest.mark.parametrize("thin", [1e-3, 1e-6])
def test_thin_resistive_layer(thin):
    """A layer of width h and conductivity h: resistance 1, beside two halves of resistance 1 and
    1 - h."""
    m = model("dx(K(s)*dx(u)) = 0", walls=(-1, 0, thin, 1),
              functions={"K": lambda x: np.where((x > 0) & (x < thin), thin, 1.0)}, s=lambda x: x)
    total = 3 - thin
    err, _ = error(m, lambda x: np.interp(x, [-1, 0, thin, 1], [0, 1 / total, 2 / total, 1]),
                   (16, 16, 16))
    assert err < 1e-9


def test_jump_judged_against_the_size_next_to_the_interface():
    """k = 1 + 1e8 x^8 | 2: the jump is 1e-8 of the largest value and all of the local one, for a
    given and for a function."""
    def k(x):
        return np.where(x < 0, 1 + 1e8 * x**8, 2.0)
    for m in (model("dx(k*dx(u)) = 0", k=k),
              model("dx(K(s)*dx(u)) = 0", functions={"K": k}, s=lambda x: x)):
        assert interface_taus(m.compile((24, 24)))[1].startswith("flux")


def test_smooth_variation_and_a_jump():
    """k = 1 + 100 x^2 | 2: u is proportional to the integral of 1/k (scipy)."""
    def k(x):
        return np.where(x < 0, 1 + 100 * x**2, 2.0)
    a = quad(lambda x: 1 / k(x), -1, 0, epsabs=1e-14, limit=400)[0]
    m = model("dx(K(s)*dx(u)) = 0", functions={"K": k}, s=lambda x: x)
    sol = m.solve((160, 24))
    x, U = sol.coordinate("x"), sol.grid("u")
    assert np.max(np.abs(U[x > 0] - (a + x[x > 0] / 2) / (a + 0.5))) < 1e-10


# ---- fourth order, two dimensions, time, eigenvalues, systems ----------------------------------------

def test_fourth_order_nested_divergence():
    """dx(dx(K u'')) = 1 clamped, against the given spelling (its closed form is tested in
    test_compound_interfaces.py) and the continuity of K u'' and (K u'')'."""
    out = []
    for eq, kw in (("dx(dx(k*dx(dx(u)))) = 1", {"k": step(1.0, 5.0)}),
                   ("dx(dx(K(s)*dx(dx(u)))) = 1", {"s": lambda x: x,
                                                  "functions": {"K": step(1.0, 5.0)}})):
        m = model(eq, right=0, **kw)
        for b in ("x=-1", "x=1"):
            m.at(b, "dx(u) = 0")
        out.append(m.solve((24, 24)).grid("u"))
    assert np.max(np.abs(out[0] - out[1])) < 1e-13


@pytest.mark.parametrize("kinked", ["k*dx(dx(u))", "(1 + abs(s))*dx(dx(u))"])
def test_kinked_stiffness_under_two_derivatives(kinked):
    """dx(dx(k u'')) = 1, k = 1 + |x|: u, u', u'' continuous and u''' jumps. By symmetry k u'' =
    x^2/2 + B with u'(1) = 0 = the integral of u'' over [0, 1]: B = -(1/2) (int x^2/k)/(int 1/k)."""
    if "abs" in kinked:
        m = model(f"dx(dx({kinked})) = 1", right=0, s=lambda x: x)
    else:
        m = model(f"dx(dx({kinked})) = 1", right=0, k=lambda x: 1 + np.abs(x))
    for b in ("x=-1", "x=1"):
        m.at(b, "dx(u) = 0")
    B = -0.5 * (np.log(2) - 0.5) / np.log(2)      # int_0^1 x^2/(1+x) = ln 2 - 1/2

    def u2(x):
        return (x * x / 2 + B) / (1 + x)
    sol = m.solve((32, 32))
    x, U = sol.coordinate("x"), sol.grid("u")
    for i in (3, 20, 40, 60):                      # u(x) = int_|x|^1 (t - |x|) u''(t) dt
        a = abs(x[i])
        assert abs(U[i] - quad(lambda t, a=a: (t - a) * u2(t), a, 1, epsabs=1e-14)[0]) < 1e-11


@pytest.mark.parametrize("eq", ["dx(K(s)*dx(u)) + dy(K(s)*dy(u)) = 0", "div(K(s)*grad(u)) = 0"])
def test_two_dimensions(eq):
    """u = f(x) sin y, f'' = f in each layer, f and k f' continuous."""
    m = cn.Model(cn.Box(y=cn.periodic(2 * np.pi), x=cn.walls(-1, 0, 1)), name="2D")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", step(K1, K2))
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=lambda y: np.sin(y))
    sol = m.solve((8, (20, 20)))
    sh, ch = np.sinh(1), np.cosh(1)
    A = 1 / (sh * ch + K1 / K2 * ch * sh)
    x, y = sol.coordinate("x"), sol.coordinate("y")
    f = np.where(x < 0, A * np.sinh(x + 1), A * sh * np.cosh(x) + K1 / K2 * A * ch * np.sinh(x))
    U = np.squeeze(sol.grid("u"))
    assert np.max(np.abs(U - np.sin(np.ravel(y))[:, None] * np.ravel(f)[None, :])) < 1e-12


S1 = np.arccos(-2 / 3)              # first mode of the rod k = 1 | 4 (test_compound_interfaces.py)


def test_heat_equation():
    m = model("dt(u) - dx(K(s)*dx(u)) = 0", right=0, functions={"K": step(1.0, 4.0)},
              s=lambda x: x)
    sim = m.simulate(N=(24, 24), scheme="RK443", dt=2e-3)

    def phi(x):
        return np.where(x < 0, np.sin(S1 * (x + 1)),
                        2 * np.cos(S1 / 2) * np.sin(S1 * (1 - x) / 2))
    sim.initial(u=phi)
    sim.run(until=0.2)
    assert np.max(np.abs(sim.grid("u") - np.exp(-S1**2 * sim.t) * phi(sim.coordinate("x")))) < 1e-8


def test_eigenvalues():
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="rod")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(z=lambda x: x)
    m.equations("s*u - dx((2.5 + 1.5*sign(z))*dx(u)) = 0")
    m.at("x=-1", u=0)
    m.at("x=1", u=0)
    ev = np.sort(np.real(m.eigenvalues(N=(32, 32)).values))[::-1][:4]
    exact = -np.array([S1, 2 * np.pi - S1, 2 * np.pi, 2 * np.pi + S1]) ** 2
    assert np.max(np.abs(ev - exact) / np.abs(exact)) < 1e-10


@pytest.mark.parametrize("k", ["k", "K(s)"])
def test_system_a_flux_carried_by_another_unknown(k):
    """dx(k u') = 0 and v'' + u'' = 0: u' jumps, so v' + u' is continuous, not v'; v = (x+1)/2 - u."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="system")
    m.scalar("u")
    m.scalar("v")
    if k == "k":
        m.given(k=step(K1, K2))
    else:
        m.given(s=lambda x: x)
        m.function("K", step(K1, K2))
    m.equations(f"dx({k}*dx(u)) = 0", "dx(dx(v)) + dx(dx(u)) = 0")
    m.at("x=-1", u=0, into=0)
    m.at("x=1", u=1, into=0)
    m.at("walls", v=0)
    sol = m.solve((24, 24))
    x = sol.coordinate("x")
    assert np.max(np.abs(sol.grid("u") - two_layers(x))) < 1e-12
    assert np.max(np.abs(sol.grid("v") - ((x + 1) / 2 - two_layers(x)))) < 1e-12


def test_system_with_a_different_coefficient_per_unknown():
    """Each unknown has its own flux; the coupling is of lower order. Oracle: decoupled closed form."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="system")
    m.scalar("u")
    m.scalar("v")
    m.given(s=lambda x: x)
    m.function("K", step(K1, K2))
    m.equations("dx(K(s)*dx(u)) = 0", "dx((3 - 2*sign(s))*dx(v)) = 0")
    m.at("x=-1", u=0, v=0)
    m.at("x=1", u=1, v=1)
    sol = m.solve((24, 24))
    x = sol.coordinate("x")
    assert np.max(np.abs(sol.grid("u") - two_layers(x))) < 1e-12
    assert np.max(np.abs(sol.grid("v") - two_layers(x, 5.0, 1.0))) < 1e-12


def test_cross_diffusion():
    """dx(K1j u_j') = 0, dx(K2j u_j') = 0 with a matrix that jumps: the slopes g below and h above
    satisfy A g = B h and g + h = (1, 2)."""
    A, B = np.array([[1.0, 0.3], [0.2, 2.0]]), np.array([[5.0, -0.4], [1.0, 0.1]])
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="cross diffusion")
    m.scalar("u")
    m.scalar("v")
    m.given(s=lambda x: x)
    for i in range(2):
        for j in range(2):
            m.function(f"K{i}{j}", step(A[i, j], B[i, j]))
    m.equations(*(f"dx(K{i}0(s)*dx(u) + K{i}1(s)*dx(v)) = 0" for i in range(2)))
    m.at("x=-1", u=0, into=0)
    m.at("x=1", u=1, into=0)
    m.at("x=-1", v=0, into=1)
    m.at("x=1", v=2, into=1)
    h = np.linalg.solve(A + B, A @ np.array([1.0, 2.0]))
    g = np.array([1.0, 2.0]) - h
    sol = m.solve((16, 16))
    x = sol.coordinate("x")
    for n, name in enumerate("uv"):
        exact = np.where(x < 0, g[n] * (x + 1), g[n] + h[n] * x)
        assert np.max(np.abs(sol.grid(name) - exact)) < 1e-12


@pytest.mark.parametrize("walls", [(1000.0, 1000.3, 1001.0), (0.0, 0.1 + 0.2, 1.0),
                                   (-3e-9, -1e-9, 4e-9), (-2e8, 1e8, 3e8)])
def test_position_and_unit_of_the_axis(walls):
    a, c, b = walls
    m = cn.Model(cn.Box(x=cn.walls(a, c, b)), name="axis")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", step(K1, K2, c))
    m.equations("dx(K(s)*dx(u)) = 0")
    m.at("bottom", u=0)
    m.at("top", u=1)
    r1, r2 = (c - a) / K1, (b - c) / K2
    err, _ = error(m, lambda x: np.where(x < c, (x - a) / K1, r1 + (x - c) / K2) / (r1 + r2))
    assert err < 1e-9


# ---- continuous coefficients keep the plain rule -------------------------------------------------------

@pytest.mark.parametrize("coefficient, functions", [
    ("(1 + s**2)", {}),
    ("(1 + abs(s))", {}),                                    # a kink, not a jump
    ("(1e12 + s)", {}),                                      # a large constant
    ("(1e-9*(2 + s))", {}),
    ("K(s)", {"K": lambda s: 1 + np.maximum(s, 0)}),
    ("(P(s)*Q(s))", {"P": step(1.0, 10.0), "Q": step(10.0, 1.0)}),     # the jumps cancel
    ("(a*P(s)*Q(s) + b*s**2)", {"P": step(1.0, 10.0), "Q": step(10.0, 1.0)}),
    ("exp(-s**2/2)", {}),
])
def test_continuous_coefficients_keep_the_plain_rule(coefficient, functions):
    params = {"a": 2.0, "b": 2.0} if coefficient.startswith("(a") else {}
    for eq in (f"dx({coefficient}*dx(u)) = 0", f"{coefficient}*dx(dx(u)) = 0"):
        m = model(eq, functions=functions, params=params, s=lambda x: x)
        c = m.compile((24, 24))
        assert interface_taus(c) == ["u continuous", "dx(u) continuous"], eq
        assert not any("Interface" in n for n in c.notes)
    assert any("continuous there" in n for n in c.notes)


def test_parameter_that_switches_the_jump_on():
    """Compiled at a = 0 (no jump), solved at a = 9: K = 1 | 10 with the conditions of the
    compiled problem."""
    m = model("dx((1 + a*H(s))*dx(u)) = 0", functions={"H": step(0.0, 1.0)}, params={"a": 0.0},
              s=lambda x: x)
    c = m.compile((24, 24))
    assert interface_taus(c)[1].startswith("flux")
    assert any("for a = " in n for n in c.notes)
    for a in (0.0, 9.0):
        sol = c.discretize(params={"a": a}).solve()
        assert np.max(np.abs(sol.grid("u") - two_layers(sol.coordinate("x"), 1.0, 1 + a))) < 1e-12


def test_refusal_is_judged_at_the_value_used():
    """Not in divergence form: right at a = 0 (u'' = 1), refused at a = 9."""
    m = model("(1 + a*H(s))*dx(dx(u)) = 1", functions={"H": step(0.0, 1.0)}, params={"a": 0.0},
              s=lambda x: x)
    err, _ = error(m, lambda x: (x + x**2) / 2, (16, 16))
    assert err < 1e-12
    with pytest.raises(BoundaryConditionError, match="highest derivative"):
        m.compile((16, 16), params={"a": 9.0})


@pytest.mark.parametrize("spelling", ["U", "W(s)"])
@pytest.mark.parametrize("n", [100, 128])
def test_smooth_profile_flat_at_the_interface(spelling, n):
    """Orr-Sommerfeld at Re = 1e4, alpha = 1, U = 1 - y^2, interface at the centreline, where
    dy(U) = 0: c = 0.23752649 + 0.00373967 i (Orszag 1971)."""
    m = cn.Model(cn.Box(y=cn.walls(-1, 0, 1)), name="channel", Re=1e4, alpha=1.0)
    m.scalar("v")
    m.eigenvalue("c", growth="imag")
    if spelling == "U":
        m.given(U=lambda y: 1 - y**2)
    else:
        m.given(s=lambda y: y)
        m.function("W", lambda y: 1 - y**2)
    m.define("L2(f) = dy(dy(f)) - alpha**2*f")
    m.equations(f"L2(L2(v))/(1j*alpha*Re) - {spelling}*L2(v) + dy(dy({spelling}))*v + c*L2(v) = 0")
    m.at("walls", v=0)
    m.at("walls", "dy(v) = 0")
    if n == 100:                                  # the refusal came and went with N
        assert len(interface_taus(m.compile((n, n)))) == 4
        return
    ev = np.asarray(m.eigenvalues((n, n)).values)
    assert np.min(np.abs(ev[np.isfinite(ev)] - (0.23752649 + 0.00373967j))) < 2e-8


def _tanh(x0, w):
    return (lambda x: 1 + 0.5 * np.tanh((x - x0) / w),
            lambda x: -np.tanh((x - x0) / w) / np.cosh((x - x0) / w) ** 2 / w**2)


CURVED = {
    "constant": (lambda x: 1 + 0 * x, lambda x: 0 * x, 96),
    "parabola": (lambda x: 1 + x**2, lambda x: 2 + 0 * x, 192),
    "cosine": (np.cos, lambda x: -np.cos(x), 96),
    "far Gaussian": (lambda x: 1 + np.exp(-(((x - 0.6) / 0.1) ** 2) / 2),
                     lambda x: ((((x - 0.6) / 0.1) ** 2 - 1) / 0.01
                                * np.exp(-(((x - 0.6) / 0.1) ** 2) / 2)), 96),
    "large constant": (lambda x: 1e9 + np.sin(x), lambda x: -np.sin(x), 24),
    "layer 0.02": (*_tanh(0.02, 0.02), 256),
    "layer 0.01": (*_tanh(0.003, 0.01), 512),
}


@pytest.mark.parametrize("operator", ["dx(dx({}))", "lap({})"])
@pytest.mark.parametrize("name", CURVED)
def test_second_derivative_of_a_smooth_coefficient(name, operator):
    """u'' + K'' u = f with u = sin(2 x + 0.3): no jump, whatever the size of the rounding."""
    K, Kpp, n = CURVED[name]

    def u(x):
        return np.sin(2 * x + 0.3)
    m = model(f"dx(dx(u)) + {operator.format('k')}*u = f", left=u(-1.0), right=u(1.0),
              k=lambda x: K(x), f=lambda x: (Kpp(x) - 4) * u(x))
    assert interface_taus(m.compile((n, n))) == ["u continuous", "dx(u) continuous"]
    # K'' is lost in the rounding of 1e9; lap(1 + x^2) is refused by the resolution check at every N
    if name != "large constant" and (name, operator) != ("parabola", "lap({})"):
        assert error(m, u, (n, n))[0] < 1e-7


@pytest.mark.parametrize("eq", ["dx(dx(u)) = dx(K(s))", "dx(dx(u)) + dx(K(s))*u = 1",
                                "dt(u) - dx(dx(u)) = explicit(dx(K(s)*u))"])
@pytest.mark.parametrize("at", [1e-12, 1e-9, 1e-7, 1e-5, 1e-4, 9e-4, -1e-9, -1e-5, -9e-4])
def test_jump_between_the_interface_and_the_first_node(eq, at):
    """The first node is at 1.07e-3: the grid sees the jump at the interface, without its mass."""
    m = model(eq, functions={"K": step(1.0, 5.0, at)}, s=lambda x: x)
    with pytest.raises(BoundaryConditionError, match="differentiates K") as e:
        m.compile((24, 24))
    text = " ".join(str(e.value).split())
    if abs(at) >= 1e-7:
        assert "nearer to the interface than the first grid node" in text
        assert abs(float(text.split("at x = ")[1].split(",")[0]) - at) < 1.07e-3 / 32


@pytest.mark.parametrize("K, n", [
    (lambda x: 1 + np.sqrt(np.maximum(x, 0)), 24), (lambda x: np.abs(x) ** 0.3, 24),
    (lambda x: np.tanh(x / 0.02), 256), (lambda x: np.tanh((x - 1e-3) / 0.02), 256),
    (lambda x: np.tanh(x / 0.003), 900), (lambda x: 1 + 1e-3 * np.abs(x), 24)],
    ids=["root", "power 0.3", "layer", "layer beside", "thin layer", "kink"])
def test_function_the_grid_can_follow_is_not_a_jump_beside_the_interface(K, n):
    m = model("dx(dx(u)) = dx(K(s))", functions={"K": K}, s=lambda x: x)
    assert interface_taus(m.compile((n, n))) == ["u continuous", "dx(u) continuous"]


def test_layer_thinner_than_the_first_node_distance_is_a_jump_for_the_grid():
    m = model("dx(dx(u)) = dx(K(s))", functions={"K": lambda x: np.tanh(x / 1e-6)}, s=lambda x: x)
    with pytest.raises(BoundaryConditionError, match="nearer to the interface"):
        m.compile((24, 24))


def test_jump_beside_the_interface_without_a_derivative_is_accepted():
    """K u'' = 1 literally: no mass, the error is of the order of the distance."""
    m = model("K(s)*dx(dx(u)) = 1", functions={"K": step(1.0, 5.0, 1e-5)}, s=lambda x: x)
    assert interface_taus(m.compile((24, 24))) == ["u continuous", "dx(u) continuous"]


def test_two_parameters_that_cancel_at_the_values_used():
    """1 + a*H - b*H at a = b: the other test value differs for each parameter."""
    m = model("dx((1 + a*H(s) - b*H(s))*dx(u)) = 0", functions={"H": step(0.0, 1.0)},
              params={"a": 1.0, "b": 1.0}, s=lambda x: x)
    c = m.compile((16, 16))
    assert interface_taus(c)[1].startswith("flux")
    sol = c.discretize(params={"a": 9.0, "b": 0.0}).solve()
    x = sol.coordinate("x")
    exact = np.where(x < 0, 10 / 11 * (x + 1), 1 - (1 - x) / 11)
    assert np.max(np.abs(sol.grid("u") - exact)) < 1e-12


@pytest.mark.parametrize("K", [lambda x: 1 + np.abs(x), lambda x: 1e9 + np.abs(x),
                               lambda x: 1e-9 * np.abs(x), lambda x: np.exp(-np.abs(x) / 0.05)])
@pytest.mark.parametrize("n", [24, 128])
def test_kink_differentiated_twice_is_refused(K, n):
    """K'' holds a Dirac mass where K has a kink."""
    for eq in ("dx(dx(u)) + dx(dx(K(s)))*u = 1", "dx(dx(u)) + lap(K(s))*u = 1"):
        with pytest.raises(BoundaryConditionError, match="outside a divergence form"):
            model(eq, functions={"K": K}, s=lambda x: x).compile((n, n))


@pytest.mark.parametrize("eq", [
    "dt(u) - ({f} - u) = 0", "dt(u) - {f} + u = 0", "-({f} - u) = 1", "2*({f} - u) = 1",
    "({f} - u)/3 = 1", "dt(u) - 0.5*(({f} - u) + ({f} + dx({k}*u))) = 0"])
@pytest.mark.parametrize("k", ["k", "K(s)"])
def test_parentheses_and_factors_do_not_hide_the_divergence_form(eq, k):
    m = model(eq.format(f=f"dx({k}*dx(u))", k=k), functions={"K": step(1.0, 4.0)}, right=0,
              s=lambda x: x, k=step(1.0, 4.0))
    c = m.compile((16, 16))
    assert interface_taus(c)[0] == "u continuous" and interface_taus(c)[1].startswith("flux")


@pytest.mark.parametrize("k", ["k", "K(s)"])
def test_lower_order_jump_inside_parentheses(k):
    """u'' - k u alone keeps the plain conditions; the parentheses change nothing."""
    m = model(f"dt(u) - (dx(dx(u)) - {k}*u) = 0", functions={"K": step(1.0, 4.0)}, right=0,
              **({"k": step(1.0, 4.0)} if k == "k" else {"s": lambda x: x}))
    assert interface_taus(m.compile((16, 16))) == ["u continuous", "dx(u) continuous"]


def test_factored_divergence_form_reaches_its_closed_form():
    """-((k u')' - 1)/3 = 0, k = 1 | 4: u = x^2/(2 k) + C x/k + D."""
    m = model("-(dx(K(s)*dx(u)) - 1)/3 = 0", functions={"K": step(1.0, 4.0)}, right=0, s=lambda x: x)
    C, D = np.linalg.solve([[-1.0, 1.0], [0.25, 1.0]], [-0.5, -0.125])
    err, _ = error(m, lambda x: (x**2 / 2 + C * x) / np.where(x < 0, 1.0, 4.0) + D)
    assert err < 1e-12


def beam(eq):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="beam")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", step(1.0, 4.0))
    m.eigenvalue("sigma", growth="real")
    m.equations(eq)
    m.at("walls", u=0)
    m.at("walls", "dx(u) = 0")
    return m


def test_eigenvalue_on_a_lower_derivative():
    """sigma u'' = (K u'')'': u'' is bounded, so the two fluxes are those without sigma. Oracle: the
    determinant of the eight conditions on (1, x, cos, sin) of each half."""
    from scipy.optimize import brentq

    m = beam("sigma*dx(dx(u)) - dx(dx(K(s)*dx(dx(u)))) = 0")
    assert interface_taus(m.compile((24, 24))) == [
        "u continuous", "dx(u) continuous", "flux K(s)*dx(dx(u)) continuous",
        "flux dx(K(s)*dx(dx(u))) continuous"]

    def det(w):                                   # sigma = -w^2, u'' = a cos(q x) + b sin(q x)
        rows = []

        def f(q, x, d):
            t = q * x + d * np.pi / 2
            return [float(d == 0), x if d == 0 else float(d == 1), q**d * np.cos(t), q**d * np.sin(t)]
        z = [0.0] * 4
        lo, hi = w, w / 2
        rows += [f(lo, -1.0, d) + z for d in (0, 1)] + [z + f(hi, 1.0, d) for d in (0, 1)]
        for d in range(4):
            k = (1.0, 4.0) if d > 1 else (1.0, 1.0)
            rows.append([k[0] * v for v in f(lo, 0.0, d)] + [-k[1] * v for v in f(hi, 0.0, d)])
        return np.linalg.det(np.array(rows))
    w = np.linspace(1.0, 12.0, 1101)
    d = np.array([det(v) for v in w])
    i = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1]))[0]
    exact = -brentq(det, w[i], w[i + 1], xtol=1e-13) ** 2
    ev = np.asarray(m.eigenvalues((24, 24)).values)
    assert np.min(np.abs(ev[np.isfinite(ev)] - exact)) < 1e-7 * abs(exact)


def test_eigenvalue_inside_the_flux_is_refused():
    with pytest.raises(UnsupportedError, match="eigenvalue or a time derivative"):
        m = model("dt(u) - dx(K(s)*dx(u)) - dx(dx(dt(u))) = 0", functions={"K": step(1.0, 4.0)},
                  right=0, s=lambda x: x)
        m.compile((16, 16))


def test_small_jump_is_readable_in_explain():
    c = model("dx(K(s)*dx(u)) = 0", functions={"K": step(1.0, 1 + 1e-8)}, s=lambda x: x
              ).compile((24, 24))
    assert any("a jump of 1e-08" in n for n in c.notes), c.notes


def test_kinked_function_reaches_its_closed_form():
    m = model("dx((1 + abs(s))*dx(u)) = 0", s=lambda x: x)
    err, _ = error(m, lambda x: 0.5 + np.sign(x) * np.log1p(np.abs(x)) / (2 * np.log(2)))
    assert err < 1e-12


def test_jump_on_a_lower_order_term_only():
    """u'' + c u' = 0, c = 0 | 2: u' continuous."""
    m = model("dx(dx(u)) + K(s)*dx(u) = 0", functions={"K": step(0.0, 2.0)}, s=lambda x: x)
    A = 1 / (1 + (1 - np.exp(-2)) / 2)
    err, _ = error(m, lambda x: np.where(x < 0, A * (x + 1), A + A * (1 - np.exp(-2 * x)) / 2))
    assert err < 1e-12


def test_conservative_advection_by_a_jumping_velocity():
    """dx(dx(u) + c u) = 0, c = 0 | 2: u' + c u is continuous (= C), u' is not."""
    m = model("dx(dx(u)) + dx(K(s)*u) = 0", functions={"K": step(0.0, 2.0)}, s=lambda x: x)
    # u = C (x + 1) below; above u = C/2 + (C - C/2) exp(-2x)
    C = 1 / (0.5 + 0.5 * np.exp(-2))
    err, _ = error(m, lambda x: np.where(x < 0, C * (x + 1), C / 2 + C / 2 * np.exp(-2 * x)))
    assert err < 1e-12


# ---- refusals, unknowns and time -------------------------------------------------------------------------

@pytest.mark.parametrize("eq, words", [
    ("K(s)*dx(dx(u)) = 1", "not in divergence form"),
    ("(11 + 9*sign(s))*dx(dx(u)) = 1", "not in divergence form"),
    ("K(s)*dx(dx(u)) + dx(K(s))*dx(u) = 0", "outside a divergence form"),
    ("dt(u) - K(s)*dx(dx(u)) = 0", "not in divergence form"),
    ("dt(u) - dx(dx(u)) = explicit(K(s)*dx(dx(u)))", "not in divergence form"),
    ("dt(u) - dx(dx(u)) = explicit(dx(K(s)*dx(u)))", "outside a divergence form"),
    ("dt(u) - dx(dx(u)) = dx(sin(t)*K(s)*dx(u))", "outside a divergence form"),
    ("dt(u) - dx(dx(u)) = dx(K(s)*u*dx(u))", "outside a divergence form"),
])
def test_forms_without_a_flux_are_refused(eq, words):
    m = model(eq, functions={"K": step(K1, K2)}, s=lambda x: x)
    with pytest.raises(BoundaryConditionError, match=words) as e:
        m.compile((16, 16))
    assert "x = 0" in str(e.value) and "s" in str(e.value)


@pytest.mark.parametrize("K, accepted", [(step(1.0, 2.0), False), (lambda x: 1 + x * x, True)])
def test_unknown_without_conditions_that_a_coefficient_makes_jump(K, accepted):
    """dt(w) = -K w jumps where K does, so dx(w) in the equation of u carries a Dirac mass."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="system")
    m.scalar("u")
    m.scalar("w")
    m.given(s=lambda x: x)
    m.function("K", K)
    m.equations("dt(u) - dx(dx(u)) = explicit(dx(w))", "dt(w) + K(s)*w = 0")
    m.at("walls", u=0)
    if accepted:
        assert interface_taus(m.compile((16, 16))) == ["u continuous", "dx(u) continuous"]
    else:
        with pytest.raises(BoundaryConditionError, match="w is not continuous there"):
            m.compile((16, 16))


@pytest.mark.parametrize("length", [1, 2, 3, 4])
@pytest.mark.parametrize("K, accepted", [(step(0.0, 4.0), False), (np.cos, True)])
def test_jump_carried_along_a_chain_of_unknowns(length, K, accepted):
    """w1 = K u, w2 = w1, ...: the last one jumps like K u, and its derivative is explicit."""
    names = [f"w{n}" for n in range(1, length + 1)]
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="chain")
    for name in ["u", *names]:
        m.scalar(name)
    m.given(s=lambda x: x)
    m.function("K", lambda x: K(x))
    links = [f"{b} - {a} = 0" for a, b in zip(names, names[1:], strict=False)]
    m.equations(f"dt(u) - dx(dx(u)) = explicit(dx({names[-1]}))", *links[::-1], "w1 - K(s)*u = 0")
    m.at("walls", u=0)
    if accepted:
        assert interface_taus(m.compile((16, 16))) == ["u continuous", "dx(u) continuous"]
    else:
        with pytest.raises(BoundaryConditionError, match=f"{names[-1]} is not continuous there"):
            m.compile((16, 16))


def test_chain_not_differentiated_keeps_the_plain_rule():
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="chain")
    for name in "uvw":
        m.scalar(name)
    m.given(s=lambda x: x)
    m.function("K", step(0.0, 4.0))
    m.equations("dt(u) - dx(dx(u)) = w", "w - v = 0", "v - K(s)*u = 0")
    m.at("walls", u=0)
    assert interface_taus(m.compile((16, 16))) == ["u continuous", "dx(u) continuous"]


@pytest.mark.parametrize("eq, advice", [
    ("dx(dx(u)) = dx(K(s))", "jump of the flux given by the data"),
    ("dt(u) - dx(dx(u)) = dx(K(s)*u*u)", "is not linear in the unknowns"),
    ("dt(u) - dx(dx(u)) = explicit(dx(K(s)*u))", "leave out explicit"),
    ("K(s)*dx(dx(u)) + dx(K(s))*dx(u) = 0", "write the equation in divergence form"),
])
def test_advice_applies_to_the_equation(eq, advice):
    with pytest.raises(BoundaryConditionError) as e:
        model(eq, functions={"K": step(1.0, 4.0)}, s=lambda x: x).compile((16, 16))
    assert advice in " ".join(str(e.value).split())


def test_steep_but_continuous_coefficient_is_not_refused():
    """1 + sqrt(max(x, 0)) under an explicit derivative: no jump, the plain conditions."""
    m = model("dt(u) - dx(dx(u)) = dx(K(s)*u*u)", s=lambda x: x,
              functions={"K": lambda x: 1 + np.sqrt(np.maximum(x, 0))})
    assert interface_taus(m.compile((24, 24))) == ["u continuous", "dx(u) continuous"]


def test_nonlinear_flux_with_a_jump_is_refused():
    m = model("dx(K(s)*(1 + u)*dx(u)) = 0", functions={"K": step(K1, K2)}, s=lambda x: x)
    with pytest.raises(UnsupportedError, match="nonlinear"):
        m.compile((16, 16))


def test_conductivity_depending_on_the_unknown():
    """dx(K(u) u') = 1, K = 1 + u: u + u^2/2 = (x^2 + 1.5 x + 0.5)/2. explain() says that K(u) is taken
    continuous; sign(u) under the derivative is warned."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="nonlinear")
    m.scalar("u")
    m.function("K", lambda u: 1 + u, derivative=np.ones_like)
    m.equations("dx(K(u)*dx(u)) = 1")
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    c = m.compile((24, 24))
    assert any("K(u) depends on the unknowns" in n for n in c.notes)
    from conatus.expert import NewtonSolver
    sol = NewtonSolver(c.problem, tol=1e-10, max_iterations=30, ncc=c.ncc or None).solve(
        {c.fields["u"]: lambda x: (x + 1) / 2})
    from conatus.reference.transforms import grid
    X = grid(c.bases["x"], dealias=False)
    assert np.max(np.abs(sol.grid("u") - (np.sqrt(X**2 + 1.5 * X + 1.5) - 1))) < 1e-9
    m2 = model("dx((2 + sign(u))*dx(u)) = 0")
    with pytest.warns(DefaultChoiceWarning, match="changes sign"):
        m2.compile((16, 16))


def test_function_that_cannot_be_evaluated_near_the_interface():
    table = np.ones(16)
    m = model("dx(K(s)*dx(u)) = 0", functions={"K": lambda v: v * 0 + table}, s=lambda x: x)
    with pytest.raises(OptionError, match="next to the interface x = 0"):
        m.compile((16, 16))


def test_jump_judged_at_each_point_of_the_other_coordinate():
    """k = 1 | 2 near y = pi and 1e12 elsewhere: the jump is 1e-12 of the largest value."""
    m = cn.Model(cn.Box(y=cn.periodic(2 * np.pi), x=cn.walls(-1, 0, 1)), name="2D")
    m.scalar("u")
    m.given(a=lambda x, y: np.where(x < 0, 1.0, 2.0) * (np.cos(y) < -0.99) + 1e12 * (np.cos(y) > 0))
    m.function("K", np.copy)
    m.equations("dx(K(a)*dx(u)) = 0")
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    assert interface_taus(m.compile((8, (12, 12))))[1].startswith("flux")


def test_not_finite_next_to_the_interface_is_refused():
    m = model("dx(K(s)*dx(u)) = 0", functions={"K": lambda x: np.where(np.abs(x) < 1e-3, np.nan, 1)},
              s=lambda x: x)
    with pytest.raises(OptionError, match="next to the interface x = 0"):
        m.compile((16, 16))


def test_nothing_is_evaluated_without_interfaces():
    calls = []

    def K(v):
        calls.append(np.size(v))
        return 1 + v * v
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="one piece")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", K)
    m.equations("dx(K(s)*dx(u)) = 0")
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m.compile(24)
    assert not calls
