"""Components of a vector coefficient on the annulus, the pipe and the shell.

* a component is judged on its own tail: a constant 1e10 in another component does not excuse a
  layer the grid does not resolve;
* a component that is zero to the rounding of the whole coefficient is not judged;
* a small component (1e-7 of another) and a small imaginary part of the spin components act on the
  answer: neither is dropped.

Oracle: the Doppler shift. A solid-body rotation Omega r sin(theta) e_phi added to the advecting
velocity of a scalar shifts every eigenvalue s of exp(s t + i m phi) by exactly -i m Omega.
"""
import functools

import numpy as np
import pytest

import conatus as cn
from conatus.errors import DiscretizationError


def _layer(r, r0):
    return r * (1 + np.tanh((r - r0) / 0.03)) / 2


def _model(geo, W):
    m = cn.Model(geo, name="advected scalar", kappa=1e-1)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given("W", W, rank=1)
    m.equations("s*u + W@grad(u) = kappa*lap(u)")
    if isinstance(geo, cn.Pipe):
        m.at("wall", u=0)
    else:
        m.at("inner", u=0)
        m.at("outer", u=0)
    return m


def _vec(*a):
    return np.stack(np.broadcast_arrays(*a))


@pytest.mark.parametrize("c0", [0.0, 1e10])
def test_pipe_layer_is_judged_beside_a_large_axial_constant(c0):
    def W(phi, r, z):
        o = 0 * (phi + r + z)
        return _vec(_layer(r, 0.5) + o, o, c0 + o)
    with pytest.raises(DiscretizationError, match="not resolved"):
        _model(cn.Pipe(1.0, 2 * np.pi), W).eigenvalues(N=(4, 48, 4), m=1, kz=1.0)


@functools.lru_cache(maxsize=None)
def _annulus(Omega):
    def W(phi, r):
        o = 0 * (phi + r)
        return _vec(Omega * r + o, 1 / r + o)
    res = _model(cn.Annulus(1.0, 2.0), W).eigenvalues(N=(4, 32), m=1)
    return res.values[res.order()[:3]]


@pytest.mark.parametrize("Omega", [1e-3, 1e-7])
def test_annulus_small_rotation_beside_a_radial_flow_shifts_the_spectrum(Omega):
    """W = (1/r) e_r + Omega r e_phi: the rotation is the small imaginary part of the spin
    components of W."""
    assert np.abs(_annulus(Omega) - _annulus(0.0) + 1j * Omega).max() < 1e-3 * Omega


@functools.lru_cache(maxsize=None)
def _pipe(Omega):
    def W(phi, r, z):
        o = 0 * (phi + r + z)
        return _vec(Omega * r + o, o, 1.0 + o)
    res = _model(cn.Pipe(1.0, 2 * np.pi), W).eigenvalues(N=(4, 16, 4), m=1, kz=1.0)
    return res.values[res.order()[:3]]


def test_pipe_small_rotation_beside_an_axial_flow_shifts_the_spectrum():
    assert np.abs(_pipe(1e-7) - _pipe(0.0) + 1e-7j).max() < 1e-10


@functools.lru_cache(maxsize=None)
def _shell(Omega, c=1.0):
    def W(phi, theta, r):
        o = 0 * (phi + theta + r)
        return _vec(Omega * r * np.sin(theta) + o, o, c / r ** 2 + o)
    res = _model(cn.Shell(1.0, 2.0), W).eigenvalues(N=(4, 6, 24), m=1)
    return res.values[res.order()[:3]]


@pytest.mark.parametrize("Omega", [1e-3, 1e-7])
def test_shell_small_rotation_beside_a_radial_flow_shifts_the_spectrum(Omega):
    assert np.abs(_shell(Omega) - _shell(0.5) + 1j * (Omega - 0.5)).max() < 1e-3 * Omega


@functools.lru_cache(maxsize=None)
def _shell_meridional(Omega):
    def W(phi, theta, r):
        o = 0 * (phi + theta + r)
        return _vec(Omega * r * np.sin(theta) + o, np.sin(theta) / r + o, o)
    res = _model(cn.Shell(1.0, 2.0), W).eigenvalues(N=(4, 6, 24), m=1)
    return res.values[res.order()[:6]]


def test_shell_small_rotation_beside_a_meridional_flow_shifts_the_spectrum():
    """W = (sin(theta) / r) e_theta + Omega r sin(theta) e_phi: the rotation is the small imaginary
    part of the spin components of W."""
    # matched to the nearest: the modes come in pairs a +- ib of one growth rate, in either order
    ref = _shell_meridional(0.0)
    for s in _shell_meridional(1e-3)[:2]:
        assert np.abs(ref - (s + 1e-3j)).min() < 1e-9, (s, ref)


def test_shell_gradient_of_a_rotation_has_components_at_rounding():
    """W = r sin(theta) e_phi is e_z x x, so u.grad(W) = e_z x u commutes with the vector Laplacian: its
    eigenvalues are those of nu lap on a scalar plus 0 or +-i. Least stable: -nu pi^2 +- i (l = 0,
    sin(pi (r - 1)) / r on 1 < r < 2). The symmetric components of grad(W) are zero to rounding and
    must not be judged as unresolved coefficients: which of them carry a visible tail depends on the
    grid, so several grids are compiled (no solve)."""
    def W(phi, theta, r):
        o = 0 * (phi + theta + r)
        return _vec(r * np.sin(theta) + o, o, o)
    m = cn.Model(cn.Shell(1.0, 2.0), name="rotation gradient", nu=0.1)
    m.velocity("u")
    m.eigenvalue("s", growth="real")
    m.given("W", W, rank=1)
    m.equations("s*u + u@grad(W) = nu*lap(u)")
    m.at("inner", u=0)
    m.at("outer", u=0)
    for N in ((4, 4, 64), (4, 5, 64), (4, 6, 40), (4, 6, 64)):
        plan = m.discretize(N)
        plan.matrices(plan.group(1))
    res = m.eigenvalues(N=(4, 3, 32), m=1)
    top = res.values[res.order()[0]]
    assert abs(top.real + 0.1 * np.pi ** 2) < 1e-10 and abs(abs(top.imag) - 1) < 1e-10, top


@pytest.mark.parametrize("c0", [0.0, 1e10])
def test_shell_layer_is_judged_beside_a_large_radial_component(c0):
    """V(r) sin(theta) e_phi with a layer that 48 radial points do not resolve, beside c0 e_r."""
    def W(phi, theta, r):
        o = 0 * (phi + theta + r)
        return _vec(_layer(r, 1.5) * np.sin(theta) + o, o, c0 + o)
    with pytest.raises(DiscretizationError, match="not resolved"):
        _model(cn.Shell(1.0, 2.0), W).eigenvalues(N=(4, 6, 48), m=1)
