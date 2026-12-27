"""Cartesian time steppers: a mean that only a coefficient near rounding holds is refused, as on the
disk (tests/ivp/test_gu53_weak_level.py); one held weakly but well enough runs."""
import numpy as np
import pytest

import conatus as cn
from conatus.errors import RankError

GEO = {"interval": (lambda: cn.Box(z=cn.walls(0, 1)), 24, lambda z: np.cos(np.pi * z)),
       "channel": (lambda: cn.Box(x=cn.periodic(2), z=cn.walls(0, 1)), (8, 24),
                   lambda x, z: np.cos(np.pi * z) + 0 * x)}


def run(name, e, c=1.0, scheme="SBDF2"):
    """dt(u) = lap(u) + q u, c (lap(q) - e q) = c cos(pi z), dz(q) = 0: q = -cos(pi z) / (pi^2 + e)."""
    geo, N, S = GEO[name]
    m = cn.Model(geo())
    m.scalar("u")
    m.scalar("q")
    m.given(S=S)
    m.equations("dt(u) - lap(u) = q*u", f"{c!r}*(lap(q) - {e!r}*q) = {c!r}*S")
    m.at("walls", "dz(u) = 0", "dz(q) = 0")
    s = m.simulate(N, scheme=scheme, dt=1e-3)
    s.initial(u=S)
    s.run(steps=4)
    z = np.ravel(s.coordinate("z"))
    return s, float(np.max(np.abs(np.asarray(s.grid("q")) + np.cos(np.pi * z) / (np.pi ** 2 + e)))) * np.pi ** 2


@pytest.mark.parametrize("c", [1.0, 1e9])
@pytest.mark.parametrize("e", [1e-12, 1e-14, 1e-18])
@pytest.mark.parametrize("name", GEO)
def test_level_held_by_rounding_is_refused(name, e, c):
    with pytest.raises(RankError, match="a coefficient of q"):
        run(name, e, c)


@pytest.mark.parametrize("scheme", ["SBDF2", "RK222"])
@pytest.mark.parametrize("name", GEO)
def test_weak_level_that_is_good_enough_runs(name, scheme):
    s, error = run(name, 1e-3, scheme=scheme)
    assert error <= 1e-9
    assert "times less than its others" not in s.explain()
    s, error = run(name, 1e-9, scheme=scheme)
    assert error <= 1e-4


def test_adaptive_step_checks_each_operator_once(monkeypatch):
    from conatus.timestep.system import GlobalSystem
    calls = []
    check = GlobalSystem.check_weak_levels
    monkeypatch.setattr(GlobalSystem, "check_weak_levels", lambda self, a, b: (calls.append((a, b)), check(self, a, b)))
    run("interval", 1.0, scheme="RK222")
    assert len(calls) == len(set(calls)) and calls


# -------------------------------------------------------------------- the check does not depend on the unit of length
def stokes(geometry, length, wrong=0.0):
    """Stokes flow at rest scaled with the unit of length; the pressure mean is held by the gauge alone."""
    channel = geometry == "channel"
    geo = (cn.Box(x=cn.periodic(2 * np.pi * length), z=cn.walls(-length, length)) if channel
           else cn.Annulus(length, 2 * length))
    m = cn.Model(geo, nu=3e-4 * length**2)
    m.velocity("u")
    m.pressure("p")
    m.scalar("q")
    m.given(S=(lambda x, z: np.cos(np.pi * z / length) + 0 * x) if channel else (lambda phi, r: 0 * r + 0 * phi))
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0",
                f"lap(q) - {(wrong or 1.0) / length**2!r}*q = S")
    m.at("walls", u=0)
    m.at("walls", "dz(q) = 0" if channel else "dr(q) = 0")
    s = m.simulate((16, 24), scheme="RK222", dt=0.02)
    if channel:
        s.initial(u=lambda x, z: np.array([-4 * z / length * (1 - (z / length)**2) * np.cos(x / length),
                                           (1 - (z / length)**2)**2 * np.sin(x / length)]))
    else:
        s.initial(u=lambda phi, r: np.array([(r / length - 1) * (2 - r / length) + 0 * phi, 0 * r + 0 * phi]))
    s.run(steps=20)
    return np.asarray(s.grid("u"))


@pytest.mark.parametrize("geometry", ["channel", "annulus"])
def test_check_does_not_depend_on_the_unit_of_length(geometry):
    """The annulus stops between 1e-3 and 1e-6 (condition of the group m = 0), before this check."""
    one = stokes(geometry, 1.0)
    for length in ((1e-9, 1e9) if geometry == "channel" else (1e-3, 1e3)):
        assert np.max(np.abs(stokes(geometry, length) - one)) <= 1e-4 * np.max(np.abs(one)), length


@pytest.mark.parametrize("length", [1e-9, 1.0, 1e9])
def test_level_held_by_rounding_is_refused_in_every_unit(length):
    with pytest.raises(RankError, match="a coefficient of q"):
        stokes("channel", length, wrong=1e-14)
