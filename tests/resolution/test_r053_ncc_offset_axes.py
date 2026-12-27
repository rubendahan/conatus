"""Non-constant coefficients U0 + f on mapped domains and on unbounded axes (0.5.3).

Same contract as test_r053_ncc_offset.py: a coefficient refused at U0 = 0 is refused at any other U0, or
accepted with a warning; a resolved one is right, never refused.

Before: on a mapped domain the vertical and horizontal tails were relative to the largest coefficient,
constant included (a layer accepted silently from U0 = 1e6); on Hermite and Laguerre axes coefficients
below 1e-10 of the largest one were dropped, so 1e10 + x^2/4 lost its well.

Oracles independent of Conatus: closed-form eigenfunctions of the harmonic oscillator on the line
(-u'' + x^2/4 u = (n + 1/2) u) and on the half line (odd n), a sinc collocation for the anharmonic well,
manufactured solutions on the mapped domain."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import conatus as cn
from conatus.discretize.families import _poly_check
from conatus.errors import DiscretizationError, RankError, UnderResolvedWarning
from conatus.tolerances import OFFSET_ROUNDING

EPS = np.finfo(float).eps


def _shifted(U0, f):
    return lambda x, z: U0 + f(x, z)


def _call(fn, *a):
    """(outcome, value): 'refused', 'warned' or 'silent'."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            v = fn(*a)
        except RankError:                     # a constant of 1e12 makes the pencil singular to rounding
            return "refused", None
        except DiscretizationError as e:
            assert "not resolved" in str(e) or "not a polynomial" in str(e), e
            return "refused", None
    said = any(issubclass(x.category, UnderResolvedWarning) and "cannot be judged" in str(x.message) for x in w)
    return "warned" if said else "silent", v


# ------------------------------------------------------------------ Hermite and Laguerre axes
def _axis(ax):
    return cn.Box(x=cn.line(scale=1.4)) if ax == "line" else cn.Box(x=cn.half_line(scale=0.5))


def _well(ax, V, U0, N=48):
    """Three least stable eigenvalues of lap(u) - V u, computed with the coefficient U0 + V."""
    m = cn.Model(_axis(ax), name="well")
    m.scalar("u")
    m.given(c=lambda x: U0 + V(x))
    m.eigenvalue("s", growth="real")
    m.equations("s*u = lap(u) - c*u")
    if ax == "half":
        m.at("wall", u=0)
    return np.sort(np.real(np.asarray(m.eigenvalues(N=N).values)) + U0)[::-1][:3]


def _degree(ax, V, U0, N):
    """What the plan of lap(u) - (U0 + V) u = exp(-x^2) says of the coefficient."""
    m = cn.Model(_axis(ax), name="degree")
    m.scalar("u")
    m.given(c=lambda x: U0 + V(x), f=lambda x: np.exp(-x ** 2))
    m.equations("lap(u) - c*u = f")
    if ax == "half":
        m.at("wall", u=0)
    return m.solve(N).plan.explain()


def _sinc(V, L=16.0, n=300):
    """Three largest eigenvalues of d2/dx2 - V (sinc collocation, NumPy)."""
    x = np.linspace(-L, L, n)
    d = np.arange(n)[:, None] - np.arange(n)
    D = np.where(d == 0, -np.pi ** 2 / 3, -2.0 * (-1.0) ** d / np.where(d == 0, 1, d) ** 2) / (x[1] - x[0]) ** 2
    return np.sort(sla.eigvalsh(D - np.diag(V(x))))[::-1][:3]


WELLS = {("line", "x^2/4"): (lambda x: x ** 2 / 4, lambda: -np.array([0.5, 1.5, 2.5])),
         ("line", "x^2/4 + x^4/100"): (lambda x: x ** 2 / 4 + x ** 4 / 100,
                                       lambda: _sinc(lambda x: x ** 2 / 4 + x ** 4 / 100)),
         ("half", "x^2/4"): (lambda x: x ** 2 / 4, lambda: -np.array([1.5, 3.5, 5.5]))}


@pytest.mark.parametrize("ax, name", list(WELLS))
def test_polynomial_is_kept_under_a_constant(ax, name):
    V, ref = WELLS[ax, name]
    ref = ref()
    for U0 in (0.0, 1.0, 1e4, 1e6, 1e8, 1e9, 1e10, 1e11):
        said, s = _call(_well, ax, V, U0)
        assert np.abs(s - ref).max() < 1e-8 + 1e3 * EPS * U0, (U0, s)
        assert said == "silent" or U0 > 1e4, (U0, said)


@pytest.mark.parametrize("N", [32, 128, 256])
@pytest.mark.parametrize("ax", ["line", "half"])
def test_rounding_of_a_constant_sets_no_degree(ax, N):
    """The band is that of U0 = 0; at N = 256 the transform of a constant is only right to 75 eps."""
    for V, degree in ((lambda x: x ** 2 / 4, 2), (lambda x: 0 * x, 0)):
        for U0 in (0.0, 1.0, 1e6, 1e9, 1e11):
            if U0 or degree:
                txt = _call(_degree, ax, V, U0, N)[1]
                assert txt is not None and f"polynomial of degree {degree} in x" in txt, (U0, degree, txt)


@pytest.mark.parametrize("ax", ["line", "half"])
def test_non_polynomial_is_refused_or_said_under_a_constant(ax):
    got = {U0: _call(_well, ax, np.tanh, U0)[0]
           for U0 in (0.0, 1e2, 1e6, 1e8, 1e9, 1e10, 1e12, 1e14, 1e15)}
    assert "silent" not in got.values(), got
    assert all(got[U0] == "refused" for U0 in got if U0 <= 1e9), got


@pytest.mark.parametrize("ax", ["line", "half"])
def test_a_variation_lost_in_double_precision_is_said(ax):
    assert _call(_well, ax, lambda x: x ** 2 / 4, 1e16)[0] == "warned"
    for C in (1e16, 1e10, 1.0, 1 / 3):                       # a constant: nothing to say
        assert _call(_well, ax, lambda x: 0 * x, C)[0] == "silent"


def _boundary_value(ax, U0):
    """max error of lap(u) - (U0 + x^2/4) u + U0 u = f, u = exp(-x^2/4) (x exp(-x^2/4) on the half line)."""
    k, e = (0, 0.5) if ax == "line" else (1, 1.5)
    m = cn.Model(_axis(ax), name="bvp", B=U0)
    m.scalar("u")
    m.given(c=lambda x: U0 + x ** 2 / 4, f=lambda x: -e * x ** k * np.exp(-x ** 2 / 4))
    m.equations("lap(u) - c*u + B*u = f")
    if ax == "half":
        m.at("wall", u=0)
    s = m.solve(48)
    x = np.asarray(s.coordinate("x"))
    return np.abs(np.asarray(s.grid("u")) - x ** k * np.exp(-x ** 2 / 4)).max()


def _time_step(ax, U0):
    """max error at t = 0.2 of dt(u) = lap(u) - (U0 + x^2/4) u + U0 u from an eigenfunction."""
    k, e = (0, 0.5) if ax == "line" else (1, 1.5)
    m = cn.Model(_axis(ax), name="ivp", B=U0)
    m.scalar("u")
    m.given(c=lambda x: U0 + x ** 2 / 4)
    m.equations("dt(u) - lap(u) + c*u - B*u = 0")
    if ax == "half":
        m.at("wall", u=0)
    sim = m.simulate(N=48, scheme="CNAB2", dt=1e-3)
    sim.initial(u=lambda x: x ** k * np.exp(-x ** 2 / 4))
    sim.run(until=0.2)
    x = np.asarray(sim.coordinate("x"))
    return np.abs(np.asarray(sim.grid("u")) - np.exp(-e * 0.2) * x ** k * np.exp(-x ** 2 / 4)).max()


@pytest.mark.parametrize("ax", ["line", "half"])
@pytest.mark.parametrize("run", [_boundary_value, _time_step])
def test_boundary_value_and_time_dependent_problems_keep_the_well(run, ax):
    for U0 in (0.0, 1e4, 1e10):
        _, err = _call(run, ax, U0)
        assert err < 1e-6 + 1e3 * EPS * U0, (U0, err)      # 1e10: 2e-3 against 0.1 to 1 without the well


def test_the_rule_by_hand():
    N = 40
    a = np.zeros(N)
    a[[0, 2]] = 1.0, 0.35
    assert _poly_check("c", a, "x") == 2
    a[0] = 1e10                                              # 3.5e-11 of the constant: kept
    assert _poly_check("c", a, "x") == 2
    r = OFFSET_ROUNDING * EPS * 1e10
    a[30] = 0.5 * r                                          # rounding of the constant: not a degree
    with pytest.warns(UnderResolvedWarning, match="cannot be judged"):
        assert _poly_check("c", a, "x") == 2
    a[30] = 2 * r
    with pytest.raises(DiscretizationError, match="not a polynomial"):
        _poly_check("c", a, "x")
    b = np.zeros(N)
    b[0], b[5] = 1e10, 0.5 * r
    assert _poly_check("c", b, "x") == 0                     # equal samples: a constant
    with pytest.warns(UnderResolvedWarning, match="cannot be judged"):
        assert _poly_check("c", b, "x", varies=True) == 0


# ------------------------------------------------------------------ mapped domains
def _mapped(c, N, exact=None, back=0.0, op="c", eps=0.1):
    """lap(u) - op u + back u = f on 0.1 cos(x) < z < 1; f of the solution ``exact`` = (u, lap u), or 1."""
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: eps * np.cos(x), top=1.0)),
                 name="mapped offset", B=back)
    m.scalar("u")
    m.given("c", c)
    u, lap = exact or (lambda x, z: 0.0, lambda x, z: 1.0)
    m.given("f", lambda x, z: lap(x, z) - (c(x, z) - back) * u(x, z) + 0 * x * z)
    m.equations(f"lap(u) - {op}*u + B*u = f")
    m.at("bottom", u=lambda x: u(x, eps * np.cos(x)) + 0 * x)
    m.at("top", u=lambda x: u(x, 1.0) + 0 * x)
    s = m.solve(N)
    return np.abs(s.grid("u") - u(s.coordinate("x"), s.coordinate("z"))).max()


@pytest.mark.parametrize("Nz", [24, 48])
def test_mapped_layer_is_never_accepted_silently(Nz):
    got = {U0: _call(_mapped, _shifted(U0, lambda x, z: np.tanh((z - 0.5) / 0.05)), (32, Nz))[0]
           for U0 in (0.0, 1e2, 1e6, 1e8, 1e10, 1e11)}
    assert "silent" not in got.values(), got
    assert all(got[U0] == "refused" for U0 in got if U0 <= 1e8), got


def test_mapped_horizontal_aliasing_is_never_accepted_silently():
    """exp(3 sin 4x) at Nx = 16 has most of its content at and above the Nyquist wavenumber."""
    def run(U0):
        return _mapped(_shifted(U0, lambda x, z: np.exp(3 * np.sin(4 * x)) + 0 * z), (16, 24), eps=0.01)

    got = {U0: _call(run, U0)[0]
           for U0 in (0.0, 1e4, 1e8, 1e9, 1e10, 1e11)}
    assert set(got.values()) == {"refused"}, got


def test_mapped_resolved_coefficient_is_right_under_a_constant():
    exact = (lambda x, z: np.sin(x) * np.exp(z), lambda x, z: 0 * x * z)
    for U0 in (0.0, 1e2, 1e4, 1e6, 1e8):
        said, err = _call(_mapped, _shifted(U0, lambda x, z: 1 + 0.5 * np.sin(x) * z), (20, 24), exact, U0)
        assert err < 1e-10 + 1e4 * EPS * U0, (U0, err)
        assert said == "silent" or U0 > 1e6, (U0, said)


@pytest.mark.parametrize("op", ["dz(c)", "lap(c)", "dx(c)"])
def test_mapped_derivative_coefficients(op):
    """Derivatives of U0 + z (1 or 0 in closed form, with the rounding of U0 amplified) are not refused, only
    warned once that exceeds 1e-8; those of a layer that N does not resolve are refused, or warned."""
    for U0 in (0.0, 1e2, 1e4, 1e6):
        got = _call(lambda c: _mapped(c, (20, 24), op=op), _shifted(U0, lambda x, z: z + 0 * x))[0]
        assert got == "silent" or got == "warned" and (U0 > 1e2 or op != "dz(c)"), (U0, got)
        got = _call(lambda c: _mapped(c, (32, 24), op=op), _shifted(U0, lambda x, z: np.tanh((z - 0.5) / 0.05)))[0]
        assert got == "refused" or (U0 and got == "warned"), (U0, got)
    # the rounding of 1e10, or that of a linear part of 1e8, amplified, is of the size of the derivative: said
    for c in (_shifted(1e10, lambda x, z: np.cos(x) * z), lambda x, z: 1e8 * z + np.cos(x) * np.exp(z)):
        assert _call(lambda c: _mapped(c, (20, 48), op=op), c)[0] == "warned"
