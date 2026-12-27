"""The clamped streamfunction form dt(lap(s)) - nu lap(lap(s)) = ..., s = dy(s) = 0 at the walls: a
fourth-order operator over a second-order one, with taus in the last Chebyshev T, has two tau modes whose growth is
positive and scales as nu N^4, in stable flows too. The native layer lifts these taus in C^(2) and has none (tests/ivp/
test_tau_family.py); in problems written by hand with T lifts (made here by switching the rule off) they are flagged, ranked last and named; the reported mode is that of
the velocity-pressure form of the same flow (a second-order system without such modes), and true fast
growth is kept: Rayleigh-Benard at Ra = 1e8 (s = 6937), and every eigenvalue moved by exactly a = 1e5
by a term a (lap(s), T)."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning, ResolutionWarning


def _x(k):
    return cn.periodic(2 * np.pi / k, complex=True)


def _channel_psi(Re):
    m = cn.Model(cn.Box(x=_x(1.0), y=cn.walls(-1, 1)), nu=1 / Re)
    m.scalar("s")
    m.given(U=lambda y: 1 - y * y)
    m.equations("dt(lap(s)) - nu*lap(lap(s)) = -U*dx(lap(s)) + dy(dy(U))*dx(s)")
    m.at("walls", "s = 0", "dy(s) = 0")
    return m.linearize(about={"s": 0})


def _channel_velocity(Re):
    m = cn.Model(cn.Box(x=_x(1.0), y=cn.walls(-1, 1)), nu=1 / Re)
    m.velocity("u")
    m.pressure("p")
    m.given(U=lambda y: 1 - y * y)
    m.equations("dt(u) + grad(p) - nu*lap(u) = -U*dx(u) - (u@ey)*dy(U)*ex", "div(u) = 0")
    m.at("walls", u=0)
    return m.linearize(about={"u": 0, "p": 0})


def _benard_psi(Ra, a=0.0):
    m = cn.Model(cn.Box(x=_x(3.117), z=cn.walls(0, 1)), Ra=Ra, a=a)
    m.scalar("s")
    m.scalar("T")
    m.equations("dt(lap(s)) - lap(lap(s)) = Ra*dx(T) + a*lap(s)", "dt(T) - lap(T) = dx(s) + a*T")
    m.at("walls", "s = 0", "dz(s) = 0", "T = 0")
    return m.linearize(about={"s": 0, "T": 0})


def _benard_velocity(Ra):
    m = cn.Model(cn.Box(x=_x(3.117), z=cn.walls(0, 1)), Ra=Ra)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) = Ra*T*ez", "div(u) = 0", "dt(T) - lap(T) = u@ez")
    m.at("walls", u=0, T=0)
    return m.linearize(about={"u": 0, "p": 0, "T": 0})


def _first(lin, N, k, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = lin.eigenvalues(N, k=k, **kw)
    said = [w for w in rec if issubclass(w.category, (CorrectnessWarning, ResolutionWarning))]
    return res, complex(res.values[res.order()[0]]), said


@pytest.mark.parametrize("Re, sizes", [(1e3, (32, 40, 64, 96)), (1e4, (48, 64, 96))])
def test_stable_and_unstable_channel(Re, sizes, monkeypatch):
    exact = _first(_channel_velocity(Re), 128, 1.0)[1]
    if Re == 1e4:                                            # Orszag (1971), s = -i c
        assert abs(exact + 1j * (0.23752649 + 0.00373967j)) < 1e-7
    for N in sizes:                                          # as placed by the native layer
        res, s, said = _first(_channel_psi(Re), N, 1.0)
        assert abs(s - exact) < 1e-6 * abs(exact) and not said
        assert res.values.real.max() < s.real + 1e-3
    monkeypatch.setattr("conatus.model.taus.tau_level", lambda *a, **k: 0)
    lin, top = _channel_psi(Re), []
    for N in sizes:
        res, s, said = _first(lin, N, 1.0)
        assert abs(s - exact) < 1e-6 * abs(exact)
        assert said and all("lam=2" in str(w.message) for w in said)   # the T lifts are warned about, nothing else
        above = np.flatnonzero(res.values.real > s.real + 1e-3)
        assert above.size == 2 and res.spurious[above].all()
        assert res.tails[above].min() > 0.1                  # threshold SPURIOUS_TAIL_TOL = 1e-3
        assert "2 far mode(s) of larger growth, not resolved on this grid" in res.explain()
        top.append(res.values.real.max() / (N ** 4 / Re))
        kept, s, _ = _first(lin, N, 1.0, drift=3 * N // 2, drift_tol=1e-6)
        assert abs(s - exact) < 1e-6 * abs(exact) and kept.values.real.max() == s.real
    assert np.ptp(top) < 0.5 * max(top)                      # the growth of the discretization


@pytest.mark.parametrize("Ra", [1e3, 1707.762, 1e4, 1e6, 1e8])
def test_rayleigh_benard_true_growth_is_kept(Ra):
    exact = _first(_benard_velocity(Ra), 96, 3.117)[1]
    assert np.sign(exact.real) == (-1 if Ra < 1707.7 else 1)
    for N in (32, 48, 64):
        for kw in ({}, {"drift": 3 * N // 2, "drift_tol": 1e-6}):
            _, s, _ = _first(_benard_psi(Ra), N, 3.117, **kw)
            assert abs(s - exact) < 1e-7 * max(abs(exact), 1e-3), (N, kw)


@pytest.mark.parametrize("a", [1e3, 1e5])
def test_a_true_fast_mode_beside_the_tau_modes(a):
    exact = _first(_benard_velocity(1e4), 96, 3.117)[1]
    for N in (24, 32, 64):
        _, s, _ = _first(_benard_psi(1e4, a), N, 3.117)
        assert abs(s - a - exact) < 1e-9 * a
