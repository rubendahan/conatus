"""A value imposed at a curved wall where the drift enters and the diffusion is zero or small: the discrete problem can have modes
that grow although every rate of the equation is negative. None of them is silent, and what the warning advises cures them."""
import re
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

import conatus as cn
from conatus.errors import CorrectnessWarning

RIGHT = 0.01                # of the slowest decay, against twice the modes
PROFILES = {"s": lambda s: s, "s^2": lambda s: s * s, "s^3": lambda s: s**3, "one": lambda s: 0 * s}
#: geometry, size, the wall where the drift enters, the other one, the distance s to the first (twice of it, to first order, on the disk and the ball)
PLACES = {"box": (lambda: cn.Box(z=cn.walls(0, 1)), lambda n: n, "bottom", "top", lambda f: lambda z: f(z)),
          "annulus": (lambda: cn.Annulus(1.0, 2.0), lambda n: (8, n), "inner", "outer", lambda f: lambda phi, r: f(r - 1) + 0 * phi),
          "outer": (lambda: cn.Annulus(1.0, 2.0), lambda n: (8, n), "outer", "inner", lambda f: lambda phi, r: f(2 - r) + 0 * phi),
          "disk": (lambda: cn.Disk(1.0), lambda n: (8, n), "wall", None, lambda f: lambda phi, r: f(1 - r * r) + 0 * phi),
          "shell": (lambda: cn.Shell(1.0, 2.0), lambda n: (4, 4, n), "inner", "outer",
                    lambda f: lambda phi, theta, r: f(r - 1) + 0 * phi + 0 * theta),
          "ball": (lambda: cn.Ball(1.0), lambda n: (4, 4, n), "wall", None, lambda f: lambda r: f(1 - r * r))}


def build(name, N, profile, drift, least=0.0, beside=None):
    """dt(q) = div(mu grad(q)) - drift grad(s).grad(q), mu = least + profile: (largest rate, what the check says). ``beside``: the
    terms of q in the equation of a second unknown w, whose derivative along s then stands in that of q."""
    geometry, size, wall, other, of = PLACES[name]
    m = cn.Model(geometry())
    m.scalar("q")
    m.given(s=of(lambda s: s))
    slope = "(div(s*grad(q)) - s*lap(q))" if name == "ball" else "(grad(s)@grad(q))"     # a ball takes scalar coefficients only
    more = [] if beside is None else [f"dt(w) - lap(w) - {beside} = 0"]
    if more:
        m.scalar("w")
        slope = f"({slope} - {1 / drift!r}*{slope.replace('q', 'w')})"
    if profile == "one":
        m.equations(f"dt(q) - {least!r}*lap(q) + {drift!r}*{slope} = 0", *more)
    else:
        m.given(mu=of(lambda s: least + PROFILES[profile](s)))
        m.equations(f"dt(q) - {'div(mu*grad(q))' if name == 'ball' else 'mu*lap(q) - grad(mu)@grad(q)'} + {drift!r}*{slope} = 0", *more)
    for place in (wall, other) if other else (wall,):
        m.at(place, "q = 0", **({"into": 0} if more else {}))
        if more:
            m.at(place, "w = 0", into=1)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        plan = m.simulate(size(N), scheme="RK222", dt=1e-3).plan
    said = [str(w.message) for w in heard if issubclass(w.category, CorrectnessWarning) and "the drift enters" in str(w.message)]
    rates = []
    for i in plan.groups:
        g = plan.matrices(i)
        L, M = g.L.toarray(), g.M.toarray()
        row = np.maximum(np.abs(L).max(axis=1), np.abs(M).max(axis=1))[:, None]        # or an infinite rate comes out as a finite one
        w = sl.eigvals(-L / row, M / row)
        rates.append(w[np.isfinite(w) & (np.abs(w) < 1e11)].real.max())
    return max(rates), said


@pytest.mark.parametrize(("name", "profile", "drift"), [
    ("annulus", "s^2", 1.0), ("annulus", "s^2", 12.0), ("annulus", "s^3", 1.0), ("annulus", "s", 30.0), ("outer", "s^2", 12.0),
    ("outer", "s", 90.0), ("disk", "s^2", 1.0), ("disk", "s^3", 1.0), ("disk", "s", 30.0), ("shell", "s", 30.0),
    ("ball", "s^2", 1.0), ("ball", "s", 30.0)])
def test_zero_at_the_wall(name, profile, drift):
    rate, said = build(name, 32, profile, drift)
    assert rate < 0 or said, rate
    assert len(said) == 1 and "vanishes" in said[0] and "More modes never cure this" in said[0], said
    assert "Raise N" not in said[0], said
    least = float(re.search(r"a value of at least (\S+) at the wall", said[0])[1])
    rate, said = build(name, 32, profile, drift, least)
    assert rate < 0 and not said, (least, rate, said)


@pytest.mark.parametrize(("name", "profile", "drift", "least"), [
    ("annulus", "s^2", 12.0, 2e-3), ("annulus", "s", 90.0, 1e-2), ("annulus", "one", 10.0, 1e-2), ("outer", "s^2", 12.0, 2e-3),
    ("disk", "s^2", 6.0, 2e-3), ("shell", "s", 90.0, 1e-2), ("ball", "s^2", 6.0, 2e-3), ("ball", "one", 5.0, 1e-2)])
def test_small_at_the_wall(name, profile, drift, least):
    rate, said = build(name, 24, profile, drift, least)
    assert rate < 0 or said, rate
    assert len(said) == 1 and "is small" in said[0] and "never cure" not in said[0], said
    enough = int(re.search(r"Raise N there to at least (\d+)", said[0])[1])
    rate, said = build(name, enough, profile, drift, least)
    assert rate < 0 and not said, (enough, rate, said)


@pytest.mark.parametrize(("name", "profile", "drift", "least"), [
    ("annulus", "s^2", 12.0, 0.0), ("disk", "s^2", 6.0, 0.0), ("shell", "s", 30.0, 0.0), ("annulus", "s^2", 12.0, 2e-3)])
@pytest.mark.parametrize("beside", ["q", "0.5*lap(q)"])
def test_another_unknown_does_not_hide_the_growth(name, profile, drift, least, beside):
    """With lap(q) in the equation of w the drift of q changes, by 0.5 here: read without it, and said."""
    rate, said = build(name, 32, profile, drift, least, beside)
    assert rate > 0 and len(said) == 1, (rate, said)
    assert ("holds w" in said[0]) == ("lap" in beside), said
    rate, said = build(name, 24, "one", 10.0, 1.0, beside)
    assert rate < 0 and not said, (rate, said)


def test_the_limit_has_a_margin_where_another_unknown_changes_the_drift():
    """N^2 d / (b L) = 1.47: no growth without w, growth with it."""
    rate, said = build("disk", 96, "one", 4.73, 1.507e-3)
    assert rate < 0 and not said, (rate, said)
    rate, said = build("disk", 96, "one", 4.73, 1.507e-3, "0.4217*lap(q)")
    assert rate > 0 and len(said) == 1 and "holds w" in said[0], (rate, said)


@pytest.mark.parametrize(("name", "profile", "drift", "least"), [
    ("box", "s^2", 12.0, 0.0), ("box", "s", 30.0, 0.0), ("annulus", "s", 3.0, 0.0), ("shell", "s", 3.0, 0.0), ("disk", "s", 3.0, 0.0),
    ("annulus", "one", 10.0, 1.0), ("outer", "one", 10.0, 1.0), ("disk", "one", 10.0, 1.0), ("shell", "one", 10.0, 1.0),
    ("ball", "s", 3.0, 0.0), ("ball", "one", 10.0, 1.0)])
def test_nothing_is_said_where_the_rate_is_right(name, profile, drift, least):
    (few, said), (many, again) = (build(name, N, profile, drift, least) for N in (24, 48))
    assert not said and not again, said + again
    assert many < 0 and abs(few - many) < RIGHT * abs(many), (few, many)


def test_a_drift_that_leaves_is_not_concerned():
    rate, said = build("annulus", 24, "one", -10.0, 1.0)
    assert rate < 0 and not said
