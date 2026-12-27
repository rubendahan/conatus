"""At a wall where the diffusion of q vanishes, the condition that the refusal names is accepted without a word, nothing
grows with it, and the slowest decay is that of the solution without a condition."""
import re
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

import conatus as cn
from conatus.errors import BoundaryConditionError, CorrectnessWarning

RIGHT = 1e-3                # of the slowest decay, against twice the modes
FIRST = 0.03                # the same for the condition on the first derivative, which converges like 1/N^2
NO_GROWTH = 1e-6            # a rate above this fraction of the slowest decay grows
#: geometry, size, the wall where mu vanishes, the other one, mu in the distance s to the wall
PLACES = {"box": (lambda: cn.Box(z=cn.walls(0, 1)), lambda n: n, "bottom", "top", lambda z: z),
          "wave": (lambda: cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), lambda n: (8, n), "bottom", "top", lambda z: z),
          "annulus": (lambda: cn.Annulus(1.0, 2.0), lambda n: (8, n), "inner", "outer", lambda phi, r: r - 1 + 0 * phi),
          "outer": (lambda: cn.Annulus(1.0, 2.0), lambda n: (8, n), "outer", "inner", lambda phi, r: 2 - r + 0 * phi),
          "disk": (lambda: cn.Disk(1.0), lambda n: (8, n), "wall", None, lambda phi, r: 1 - r * r + 0 * phi),
          "shell": (lambda: cn.Shell(1.0, 2.0), lambda n: (4, 4, n), "inner", "outer", lambda phi, theta, r: r - 1 + 0 * phi + 0 * theta)}


def build(name, N, condition, drift=0.0):
    """dt(q) = div(mu grad(q)) + drift grad(mu).grad(q): positive, it leaves by the wall where mu vanishes."""
    geometry, size, wall, other, mu = PLACES[name]
    m = cn.Model(geometry())
    m.scalar("q")
    m.given(mu=mu)
    m.equations(f"dt(q) - mu*lap(q) - {1.0 + drift}*(grad(mu)@grad(q)) = 0")
    m.at(wall, condition)
    if other:
        m.at(other, "q = 0")
    return m.simulate(size(N), scheme="RK222", dt=1e-3)


def spectrum(g):
    """The finite rates of one group. Each row is divided by its largest entry: without it an infinite rate comes out as a finite one."""
    L, M = g.L.toarray(), g.M.toarray()
    row = np.maximum(np.abs(L).max(axis=1), np.abs(M).max(axis=1))[:, None]
    w = sl.eigvals(-L / row, M / row)
    return w[np.isfinite(w) & (np.abs(w) < 1e11)].real


def rates(sim):
    """The largest rate of every group of waves."""
    return np.array([spectrum(sim.plan.matrices(i)).max() for i in sim.plan.groups])


def advised(name, drift=0.0):
    with pytest.raises(BoundaryConditionError, match="value of q .* cannot be imposed") as heard:
        build(name, 24, "q = 0", drift)
    found = re.search(r"impose (?:a zero second derivative, )?((?:d.\(d.\(q\)\)|lap\(q\)) = 0)", str(heard.value))
    assert found, str(heard.value)
    return found[1]


@pytest.mark.parametrize("drift", [0.0, 12.0])
@pytest.mark.parametrize("name", PLACES)
def test_the_condition_that_the_refusal_names_is_right(name, drift):
    condition = advised(name, drift)
    assert (condition == "lap(q) = 0") == (name not in ("box", "wave"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        few, many = (rates(build(name, N, condition, drift)) for N in ((48, 72) if drift else (24, 48)))
        slope = rates(build(name, 48, "dz(q) = 0" if name in ("box", "wave") else "dr(q) = 0")) if drift == 0 else None
    size = np.abs(many).max()
    assert max(few.max(), many.max()) < NO_GROWTH * size, (few, many)
    assert np.abs(few - many).max() < RIGHT * size, (few, many)
    if slope is not None:
        assert np.abs(slope - many).max() < FIRST * size, (slope, many)


def test_the_same_condition_at_both_walls():
    def model(condition):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)))
        m.scalar("q")
        m.given(mu=lambda z: z * (1 - z))
        m.equations("dt(q) - div(mu*grad(q)) = 0")
        m.at("walls", condition)
        return m.simulate(24, scheme="RK222", dt=1e-3)
    with pytest.raises(BoundaryConditionError, match="write this condition at both"):
        model("q = 0")
    g = model("dz(dz(q)) = 0").plan
    w = np.sort(spectrum(g.matrices(g.groups[0])))[::-1]
    assert np.allclose(w[:4], [0.0, -2.0, -6.0, -12.0], rtol=RIGHT, atol=NO_GROWTH), w[:4]        # -n (n + 1), Legendre polynomials


def test_a_drift_that_enters_asks_for_the_value():
    with pytest.raises(BoundaryConditionError, match="give the value of q at this wall"):
        build("box", 24, "dz(dz(q)) = 0", drift=-41.0)
    with pytest.warns(CorrectnessWarning, match="Give the value at this wall"):
        build("box", 24, "dz(dz(q)) = 0", drift=-3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        assert rates(build("box", 24, "q = 0", drift=-3.0)).max() < 0
