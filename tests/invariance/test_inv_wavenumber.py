"""``k=`` names the same group of a periodic box in every unit of length."""
from __future__ import annotations

from collections import namedtuple

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ResolutionError
from conatus.solvers.plan_evp import groups_of_k

Item = namedtuple("Item", "k")


@pytest.mark.parametrize("unit", [1.0, 1e-13, 1e-9, 1e13])
def test_the_group_of_a_wavenumber(unit):
    groups = [(Item(unit * n), Item(unit * 0.1 * m)) for n in range(4) for m in range(-3, 4)]

    def found(kx, kz):
        g = groups_of_k(groups, ["x", "z"], {"x": kx * unit, "z": kz * unit})
        return [(round(a.k / unit), round(b.k / unit / 0.1)) for a, b in g]
    assert found(1.0, 0.0) == [(1, 0)] and found(0.0, 0.1) == [(0, 1)] and found(3.0, -0.3) == [(3, -3)]
    assert found(2.0 * (1 + 1e-12), 1e-13) == [(2, 0)]            # digits lost in writing k
    assert found(0.5, 0.0) == found(1e-3, 0.0) == found(-1.0, 0.0) == []


@pytest.mark.parametrize("H", [1.0, 1e-12, 1e-9, 1e12, 1e13])
def test_gain_and_rate_of_a_channel_of_any_height(H):
    """k H = 1, nu = H^2: gain and slowest rate do not depend on H. With an absolute limit of 1e-12, k = 1e-13 took the
    group k = 0 (slowest rate pi^2 / 4, not the rate of k H = 1)."""
    def lin(H):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi * H, complex=True), y=cn.walls(-H, H)), nu=H ** 2)
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) - nu*lap(u) + grad(p) = -(u@grad(u))", "div(u) = 0")
        m.at("walls", u=0)
        return m.linearize(about={"u": 0, "p": 0})

    def gain(H):
        return lin(H).optimal_gain(24, k=1 / H, t0=0.0, T=0.1, steps=10, scheme="RK443").G

    def rate(H):
        r = lin(H).eigenvalues(24, k=1 / H, drift=32, drift_tol=1e-6)
        return complex(np.asarray(r.values)[r.order()[0]])
    assert abs(gain(H) / gain(1.0) - 1) < 1e-7
    assert abs(rate(H) / rate(1.0) - 1) < 1e-7 and abs(rate(1.0) + np.pi ** 2 / 4) > 1
    with pytest.raises(ResolutionError):
        lin(H).eigenvalues((4, 24), k=0.5 / H, drift=(4, 32), drift_tol=1e-6)
