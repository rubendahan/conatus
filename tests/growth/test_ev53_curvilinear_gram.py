"""The methods built on the exact energy Gram refuse a curvilinear geometry with a typed
error (a bare AttributeError: 'PolarPlan' object has no attribute 'layout' before); a box runs."""
import importlib.util
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize import discretize
from conatus.errors import UnsupportedError
from conatus.expert import InnerProduct

NS = cn.problems.native


def _heat(geometry, walls):
    m = cn.Model(geometry)
    m.scalar("T")
    m.equations("dt(T) - lap(T) = -T**2")
    if walls:
        m.at(walls, T=0)
    return m


def _steady(geometry, walls):
    return _heat(geometry, walls).linearize(about={"T": 0})


CURVED = {
    "pipe": (lambda: NS.pipe_evp(k=1.0, Re=100.0), (8, 12, 4), dict(m=1, kz=1.0)),
    "taylor_couette": (lambda: NS.taylor_couette_evp(eta=0.5, mu=0.0, k=3.16, Re=60.0), (4, 24, 4),
                       dict(m=0, kz=3.16)),
    "disk": (lambda: _steady(cn.Disk(1.0), "wall"), (8, 12), dict(m=1, fields=("T",))),
    "annulus": (lambda: _steady(cn.Annulus(1.0, 2.0), "walls"), (8, 12), dict(m=1, fields=("T",))),
    "sphere": (lambda: _steady(cn.Sphere(1.0), None), (8, 8), dict(m=1, fields=("T",))),
    "shell": (lambda: _steady(cn.Shell(1.0, 2.0), "walls"), (8, 8, 12), dict(m=1, ell=1, fields=("T",))),
}
CALLS = {
    "optimal_gain": dict(t0=0.0, T=1.0, steps=20, scheme="RK222"),
    "resolvent": dict(omega=0.1, convention="exp(-i omega t)", n_modes=1),
    "h2_norm": dict(infinite_tol=1e-10),
    "hinf_norm": dict(omegas=[0.0, 0.1], xtol=1e-3, infinite_tol=1e-10),
}
if importlib.util.find_spec("conatus.nonmodal.resolvent") is None:       # not in the published package
    CALLS = {"optimal_gain": CALLS["optimal_gain"]}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("name", CURVED)
def test_curved_geometry_is_a_typed_refusal(name, call):
    make, N, which = CURVED[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(UnsupportedError, match="curvilinear") as e:
            getattr(make(), call)(N, **CALLS[call], **which)
    assert "fix:" in str(e.value) and "cn.Box" in str(e.value)


def test_floquet_on_a_disk_is_a_typed_refusal():
    """Stopped in a bare NotImplementedError: the harmonics of the base need a reference grid."""
    lin = _heat(cn.Disk(1.0), "wall").linearize(
        about={"T": lambda r, t: (1 - r ** 2) * np.cos(2 * np.pi * t)}, period=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(UnsupportedError, match="curvilinear"):
            lin.floquet((8, 12), m=1, fields=("T",), method="hill", Nh=2, targets=[0.0], n_modes=1)


def test_expert_inner_product_refuses_a_pipe():
    r = cn.problems.pipe_evp(N=8, Re=100.0, m=1, k=1.0)
    with pytest.raises(UnsupportedError, match="phi, r, z"):
        InnerProduct(discretize(r.problem, ncc=r.ncc))


def test_mapped_box_is_named_as_mapped():
    """A terrain-following map is Cartesian: the refusal names the map, not curvilinear axes."""
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi),
                               z=cn.between(bottom=lambda x: 0.02 * np.cos(x), top=1.0)))
    m.scalar("T")
    m.equations("lap(T) = 1")
    m.at("bottom", T=0)
    m.at("top", T=0)
    with pytest.raises(UnsupportedError, match=r"mapped coordinates \(x, z\)"):
        InnerProduct(m.solve((24, 12)).plan)


def test_box_control():
    """Heat equation between walls, k = 1: the optimal gain is exp(-2 (1 + pi^2) T)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(0, 1)))
    m.scalar("T")
    m.equations("dt(T) - lap(T) = -T**2")
    m.at("walls", T=0)
    g = m.linearize(about={"T": 0}).optimal_gain(16, k=1.0, fields=("T",), t0=0.0, T=0.1, steps=400,
                                                 scheme="RK443")
    assert g.G == pytest.approx(np.exp(-0.2 * (1 + np.pi ** 2)), rel=1e-6)
