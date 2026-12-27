"""The off-grid probe of given data sees narrow features, on every path that builds a problem from a
callable, and says the width it cannot see (before: 1031 points per line at most and 2 N + 7 in
practice, a Gaussian of width 1e-4 to 5e-4 passed and an eigenvalue 25.98 came back as -1.467).

Oracles: the closed-form solution of u'' = Gaussian (erf); a delta-limit dispersion relation for
the eigenvalue; the NumPy evaluation of an interpolant by its Vandermonde matrix.
"""
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import erf

import conatus as cn
from conatus import resolution as R
from conatus.errors import UnderResolvedWarning

Z0 = 0.3052
WIDTHS = [3e-3, 1e-3, 5e-4, 1e-4, 3e-5]


def _caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


def _poisson(f, N=64):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="spike")
    m.scalar("u")
    m.given(f=f)
    m.equations("dz(dz(u)) = f")
    m.at("walls", u=0)
    return m.solve(N)


def _spike(w, z0=Z0, mass=1.0):
    return lambda z: mass / (w * np.sqrt(np.pi)) * np.exp(-((z - z0) / w) ** 2)


@pytest.mark.parametrize("w", WIDTHS)
def test_a_narrow_source_is_warned(w):
    sol, msgs = _caught(lambda: _poisson(_spike(w)))
    z = sol.coordinate("z").ravel()

    def P(x):
        return 0.5 * ((x - Z0) * (1 + erf((x - Z0) / w)) + w / np.sqrt(np.pi) * np.exp(-((x - Z0) / w) ** 2))
    exact = P(z) - P(-1.0) - (z + 1) / 2 * (P(1.0) - P(-1.0))
    assert np.max(np.abs(sol.grid("u").ravel() - exact)) > 1e-2          # the answer is wrong
    assert any("input data is not resolved" in s for s in msgs), msgs


@pytest.mark.parametrize("w", WIDTHS)
def test_a_narrow_periodic_datum_is_warned(w):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="spike_x")
    m.scalar("u")
    m.given(f=lambda x: 1 + np.exp(-((x - 1.0052) / w) ** 2))
    m.equations("u - dx(dx(u)) = f")
    _, msgs = _caught(lambda: m.solve(64))
    assert any("input data is not resolved" in s for s in msgs), msgs


@pytest.mark.parametrize("w", [5e-4, 1e-4])
def test_a_narrow_well_is_warned_by_the_eigenvalue_problem(w):
    g, z0 = 10.0, 0.0052
    kap = brentq(lambda k: k * (1 / np.tanh(k * (1 + z0)) + 1 / np.tanh(k * (1 - z0))) - g, 1.0, 20.0)
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="well")
    m.scalar("u")
    m.given(V=lambda z: 1 + _spike(w, z0, g)(z))
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dz(dz(u)) + V*u")
    m.at("walls", u=0)
    res, msgs = _caught(lambda: m.eigenvalues(N=64))
    assert abs(res.values[int(res.order()[0])].real - (1 + kap ** 2)) > 1.0      # aliased: wrong
    assert any("input data is not resolved" in s for s in msgs), msgs
    assert res.unresolved_note


def test_a_narrow_coefficient_is_warned_by_the_time_stepper():
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="well_ivp")
    m.scalar("u")
    m.given(V=lambda z: 1 + _spike(1e-4, 0.0052, 10.0)(z))
    m.equations("dt(u) = dz(dz(u)) + V*u")
    m.at("walls", u=0)
    _, msgs = _caught(lambda: m.simulate(N=64, scheme="SBDF2", dt=1e-3))
    assert any("input data is not resolved" in s for s in msgs), msgs


def test_the_width_not_checked_is_named():
    """A feature the probe cannot see is never covered by a bare "represented"."""
    sol, msgs = _caught(lambda: _poisson(_spike(1e-7)))
    text = sol.explain()
    assert not msgs                                   # invisible to any sample of the callable
    assert "given f along z: a feature narrower than 3.8e-04 can be missed" in text, text


@pytest.mark.parametrize("f", [lambda z: 0 * z, lambda z: 1 + 0 * z, lambda z: np.sin(3 * z),
                               lambda z: 1e6 + np.sin(3 * z), lambda z: 1e12 + np.sin(3 * z),
                               lambda z: 1e-12 * np.sin(3 * z), lambda z: 1e12 * np.sin(3 * z),
                               lambda z: np.vectorize(lambda t: float(np.sin(t)))(z)])
def test_resolved_data_stay_silent(f):
    _, msgs = _caught(lambda: _poisson(f))
    assert not msgs, msgs


@pytest.mark.parametrize("U0", [0.0, 1e6, 1e12])
def test_offset_does_not_hide_the_aliased_mode(U0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="alias")
    m.scalar("u")
    m.given(f=lambda x: U0 + np.sin(65 * x))
    m.equations("u - dx(dx(u)) = f")
    _, msgs = _caught(lambda: m.solve(64))
    assert any("input data is not resolved" in s for s in msgs), msgs


def test_a_callable_that_fails_off_the_grid_is_named():
    unprobed = []
    sol, _ = _caught(lambda: _poisson(lambda z: np.sin(z) if np.size(z) == 64 else 1 / 0))
    R.data_alias_probe(sol.plan, unprobed)
    assert unprobed == ["given f along z: could not be evaluated off the grid (ZeroDivisionError)"]
    assert unprobed[0] in sol.explain()


@pytest.mark.parametrize("n", [5, 8, 33, 64])
def test_line_interpolants_against_vandermonde(n):
    """The transforms of the probe against explicit matrices (NumPy only)."""
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    v = rng.standard_normal((n, 2))
    for t in (-np.cos(np.pi * (np.arange(n) + 0.5) / n), np.polynomial.legendre.leggauss(n)[0]):
        b = SimpleNamespace(bounds=(1.0, 4.0))
        lb = R._LineBasis(b, 2.5 + 1.5 * t)
        c = np.linalg.solve(np.polynomial.chebyshev.chebvander(t, n - 1), v)
        s = lb.positions(300)
        want = np.polynomial.chebyshev.chebvander(s, n - 1) @ c
        assert np.allclose(lb.dense(lb.series(v), 300, True), want, rtol=0, atol=1e-11)
        assert np.allclose(lb.at(lb.series(v), s[:7], True), want[:7], rtol=0, atol=1e-11)
    x = 0.5 + 3.0 * np.arange(n) / n
    lb = R._LineBasis(SimpleNamespace(bounds=(0.5, 3.5), periodic=True), x)
    k = np.arange(-((n - 1) // 2), (n - 1) // 2 + 1)          # the Nyquist mode is not held
    c = np.array([np.exp(-2j * np.pi * k_ * np.arange(n) / n) @ v / n for k_ in k])
    s = lb.positions(300)
    want = (np.exp(2j * np.pi * np.outer(s - 0.5, k) / 3.0) @ c).real
    assert np.allclose(lb.dense(lb.series(v), 300, True), want, rtol=0, atol=1e-12)
    assert np.allclose(lb.at(lb.series(v), s[:7], True), want[:7], rtol=0, atol=1e-12)


@pytest.mark.parametrize("f, exact", [
    (lambda z: np.sqrt(z), lambda z: 4 / 15 * (z ** 2.5 - z)), (lambda z: z ** (1 / 7), lambda z: 49 / 120 * (z ** (15 / 7) - z)),
    (lambda z: 5.0 + np.sqrt(1 - z), lambda z: 2.5 * z * (z - 1) + 4 / 15 * ((1 - z) ** 2.5 - (1 - z)))])
@pytest.mark.parametrize("N", [32, 64])
def test_a_singular_point_at_a_wall_is_warned(f, exact, N):
    """u'' = sqrt(z): the grid misses 1e-2 of the data in the last cell. The solution is right all the same:
    the check judges the data, not what the equations do with them, and errs on this side."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="wall")
    m.scalar("u")
    m.given(f=f)
    m.equations("dz(dz(u)) = f")
    m.at("walls", u=0)
    sol, msgs = _caught(lambda: m.solve(N))
    z = sol.coordinate("z").ravel()
    assert np.abs(sol.grid("u").ravel() - exact(z)).max() < 1e-4 * np.abs(exact(z)).max()
    assert any("input data is not resolved" in s for s in msgs), msgs


@pytest.mark.parametrize("back", [lambda z: 0 * z, lambda z: 1 + 0 * z])
@pytest.mark.parametrize("w", [1e-4, 3e-5, 1e-5])
def test_a_hat_between_two_points_is_warned(w, back):
    """A hat of half-width w centred on a point of the probe: its integral is all it does."""
    t = -np.cos(np.pi * (np.arange(R.SOLVE_DATA_PROBE_POINTS) + 0.5) / R.SOLVE_DATA_PROBE_POINTS)
    z0 = t[np.argmin(np.abs(t - Z0))]
    _, msgs = _caught(lambda: _poisson(lambda z: back(z) + np.maximum(1 - np.abs(z - z0) / w, 0)))
    assert any("input data is not resolved" in s for s in msgs), msgs


def _strip(N, k, a, eq):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="strip", nu=1e-6)
    m.scalar("u")
    m.given(F=lambda x, z: (np.cos(x) + a * np.cos(k * x)) * np.sin(np.pi * z))
    m.equations(eq)
    m.at("walls", u=0)
    return m


@pytest.mark.parametrize("N, k", [(64, 40), (128, 200), (256, 200)])
@pytest.mark.parametrize("a", [0.1, 0.5])
def test_an_oscillation_the_grid_misses_is_warned(N, k, a):
    """nu lap(u) - u = -F: mode k comes back as an aliased mode of the same amplitude. A signed
    integral of the misfit cancels."""
    _, msgs = _caught(lambda: _strip(N, k, a, "nu*lap(u) - u = -F").solve((N, 24)))
    assert any("input data is not resolved" in s for s in msgs), msgs
    _, msgs = _caught(lambda: _strip(N, k, a, "dt(u) = nu*lap(u) + F").simulate(
        (N, 24), scheme="SBDF2", dt=1e-2))
    assert any("input data is not resolved" in s for s in msgs), msgs


def test_a_thin_wall_layer_is_warned():
    """u'' = z + 30 exp(-z / 1e-4), u'(0) = 0: the solution is 2 % off."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="layer")
    m.scalar("u")
    m.given(f=lambda z: z + 30 * np.exp(-z / 1e-4))
    m.equations("dz(dz(u)) = f")
    m.at("bottom", "dz(u) = 0")
    m.at("top", u=0)
    _, msgs = _caught(lambda: m.solve(32))
    assert any("input data is not resolved" in s for s in msgs), msgs


@pytest.mark.parametrize("area, exact", [(10.0, -1189.0), (-10.0, -951.6)])
@pytest.mark.parametrize("w", [1e-4, 1e-5])
def test_a_narrow_coefficient_on_a_large_background_is_warned(w, area, exact):
    """u'' - V u = s u, V = 1e4 z + area * (Gaussian of integral 1 at z = 0.05): the grid sees 1e4 z only,
    s = -1085. ``exact``: finite differences on 4e5 points. The misfit is 4e-3 of V in the mean."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="spike")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(V=lambda z: 1e4 * z + area / w / np.sqrt(np.pi) * np.exp(-((z - 0.05) / w) ** 2))
    m.equations("s*u = dz(dz(u)) - V*u")
    m.at("walls", u=0)
    res, msgs = _caught(lambda: m.eigenvalues(N=64))
    top = res.values[int(res.order()[0])].real
    assert abs(top / exact - 1) > 0.05
    assert any("input data is not resolved" in t for t in msgs), msgs
