"""A constant carried by an unknown does not hide a violated wall condition at the start, on every geometry.

T = T0 at the walls and data T0 + g with g of order one at the wall: with T0 = 1e10 the violation is 1e-10 of the wall value.
Oracle: the equations are linear and T0 solves them, so the run must be T0 plus the run around 0, with the same message.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InitialDataWarning
from conatus.timestep import algebraic

#: rounding of a run that carries 1e10
ROUNDING = 1e4 * float(np.finfo(float).eps) * 1e10


def _bad_centre(r):
    return r**2


def _bad_ring(r):
    return np.cos(np.pi * (r - 0.5))


def _good_centre(r):
    return 1 - r**2


def _good_ring(r):
    return np.sin(np.pi * (r - 0.5))


#: geometry, resolution, places of the condition, coordinates, data that violate T = 0 at the walls, data that meet it
GEOMETRIES = {
    "disk": (lambda: cn.Disk(1.0), (8, 24), "wall", "phi r", _bad_centre, _good_centre),
    "annulus": (lambda: cn.Annulus(0.5, 1.5), (8, 24), "walls", "phi r", _bad_ring, _good_ring),
    "pipe": (lambda: cn.Pipe(1.0, 2.0), (8, 16, 4), "wall", "phi r z", _bad_centre, _good_centre),
    "taylor-couette": (lambda: cn.TaylorCouette(0.5, 1.5, 2.0), (8, 24, 4), "walls", "phi r z", _bad_ring, _good_ring),
    "ball": (lambda: cn.Ball(1.0), (8, 6, 16), "wall", "phi theta r", _bad_centre, _good_centre),
    "shell": (lambda: cn.Shell(0.5, 1.5), (8, 6, 24), "walls", "phi theta r", _bad_ring, _good_ring),
}


def _of(coordinates, f):
    """f(r) as a callable of the coordinates of the geometry."""
    if coordinates == "phi r":
        return lambda phi, r: f(r) + 0 * phi
    if coordinates == "phi r z":
        return lambda phi, r, z: f(r) + 0 * phi + 0 * z
    return lambda phi, theta, r: f(r) + 0 * phi + 0 * theta


def _messages(caught):
    return sum(issubclass(x.category, InitialDataWarning) for x in caught)


def _run(name, T0, good, scheme="CNAB2", steps=40, size=None):
    """(number of messages about the initial data, T - T0 at the end)."""
    make, n, at, coordinates, bad, meets = GEOMETRIES[name]
    f = meets if good else bad
    m = cn.Model(make(), kappa=0.5)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at(at, T=T0)
    s = m.simulate(size or n, scheme=scheme, dt=2e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(T=_of(coordinates, lambda r: T0 + f(r)))
        s.run(steps=steps)
    return _messages(w), np.asarray(s.grid("T")) - T0


@pytest.mark.parametrize("name", GEOMETRIES)
@pytest.mark.parametrize("scheme", ["CNAB2", "RKGFY"])
def test_a_wall_violation_under_an_offset_is_said_and_damped(name, scheme):
    n0, v0 = _run(name, 0.0, False, scheme)
    n, v = _run(name, 1e10, False, scheme)
    assert n0 == 1 and n == 1
    assert np.abs(v - v0).max() < ROUNDING


@pytest.mark.parametrize("name", GEOMETRIES)
@pytest.mark.parametrize("T0", [0.0, 1e5, 1e10, 1e13])
def test_consistent_data_under_an_offset_are_silent(name, T0):
    assert _run(name, T0, True, steps=2)[0] == 0


@pytest.mark.parametrize("name, size", [("disk", (8, 128)), ("pipe", (8, 96, 4)), ("ball", (8, 6, 64)), ("annulus", (8, 192))])
def test_consistent_data_are_silent_at_high_resolution(name, size):
    """The transforms of a disk or a ball round more with more radial modes."""
    for T0 in (300.0, 1e10):
        assert _run(name, T0, True, steps=1, size=size)[0] == 0


def test_axial_velocity_of_a_pipe():
    """Of a vector, the component along the axis of a cylinder holds a constant."""
    def run(U0):
        m = cn.Model(cn.Pipe(1.0, 2.0), kappa=0.5)
        m.vector("u")
        m.equations("dt(u) - kappa*lap(u) = 0")
        m.at("wall", u=lambda phi, z: np.stack(np.broadcast_arrays(0 * phi, 0 * z, U0 + 0 * phi * z)))
        s = m.simulate((8, 16, 4), scheme="CNAB2", dt=2e-3)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.initial(u=lambda phi, r, z: np.stack(np.broadcast_arrays(0 * phi, 0 * z, U0 + r**2)))
            s.run(steps=40)
        return _messages(w), np.asarray(s.grid("u"))[2] - U0

    (n0, v0), (n, v) = run(0.0), run(1e10)
    assert n0 == 1 and n == 1
    assert np.abs(v - v0).max() < ROUNDING


def test_an_algebraic_unknown_beside_an_offset_is_computed_at_the_start():
    """q = T on a sphere, q given 1 off under T0 = 1e10: the start computes it."""
    m = cn.Model(cn.Sphere(1.0), kappa=0.5)
    m.scalar("T")
    m.scalar("q")
    m.equations("dt(T) - kappa*lap(T) = 0", "q - T = 0")
    s = m.simulate((16, 8), scheme="CNAB2", dt=2e-3)
    s.initial(T=lambda phi, theta: 1e10 + np.cos(theta) + 0 * phi, q=lambda phi, theta: 1e10 + 0 * phi + 0 * theta)
    algebraic.start(s.solver)
    assert np.abs(np.asarray(s.grid("q")) - np.asarray(s.grid("T"))).max() < ROUNDING


def test_a_state_that_is_no_real_field_does_not_stop_the_start():
    """A state bound whole may carry an imaginary part at m = 0, which the first step removes."""
    make, n, at, *_ = GEOMETRIES["disk"]
    m = cn.Model(make(), kappa=0.5)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at(at, T=0)
    s = m.simulate(n, scheme="CNAB2", dt=2e-3).solver
    s.set_state({})
    s.X = np.full(s.system.n, 1 + 1j, dtype=s.system.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.run(1)
    assert np.all(np.isfinite(s.X))
