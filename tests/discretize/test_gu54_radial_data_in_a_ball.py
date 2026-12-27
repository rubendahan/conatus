"""Derivatives of data that depend on r alone, in a ball: they stopped with "could not broadcast input array".

Oracles: polynomials and exponentials whose gradient and Laplacian are known, and the same data given as a function
of the three coordinates, which always worked."""
import numpy as np
import pytest

import conatus as cn
from conatus.errors import DiscretizationError

SIZE = (8, 6, 24)


def model(equation, **given):
    m = cn.Model(cn.Ball(1.0), name="ball")
    m.scalar("u")
    m.given(**given)
    m.equations(equation)
    m.at("wall", u=0)
    return m


def test_on_the_right_hand_side():
    """lap(u) = 4 r^2 + 6."""
    sol = model("lap(u) = dot(grad(a), grad(a)) + lap(a)", a=lambda r: r * r).solve(SIZE)
    r = np.asarray(sol.coordinate("r")).reshape(1, 1, -1)
    assert np.max(np.abs(sol.grid("u") - (r**4 / 5 + r**2 - 6 / 5))) < 1e-11


def test_as_a_coefficient_of_the_unknown():
    """lap(a) = (4 r^2 - 6) exp(-r^2), u = (1 - r^2) r cos(theta)."""
    def f(phi, theta, r):
        u = (1 - r * r) * r * np.cos(theta)
        return -10 * r * np.cos(theta) - (4 * r * r - 6) * np.exp(-r * r) * u + 0 * phi
    sol = model("lap(u) - lap(a)*u = f", a=lambda r: np.exp(-r * r), f=f).solve(SIZE)
    r, theta = np.asarray(sol.coordinate("r")).reshape(1, 1, -1), np.asarray(sol.coordinate("theta")).reshape(1, -1, 1)
    assert np.max(np.abs(sol.grid("u") - (1 - r * r) * r * np.cos(theta))) < 1e-10


def test_in_an_explicit_term():
    def run(a):
        sim = model("dt(u) - lap(u) = explicit(dot(grad(a), grad(u)))", a=a).simulate(SIZE, scheme="RK222", dt=1e-3)
        sim.initial(u=lambda phi, theta, r: (1 - r * r) * (1 + r * np.sin(theta) * np.cos(phi)))
        sim.run(steps=20)
        return np.asarray(sim.grid("u"))
    radial, full = run(lambda r: np.exp(-r * r)), run(lambda phi, theta, r: np.exp(-r * r) + 0 * phi * theta)
    assert np.max(np.abs(radial - full)) < 1e-11 * np.max(np.abs(full))


def test_an_implicit_gradient_is_refused_with_the_form_to_write():
    with pytest.raises(DiscretizationError, match=r"div\(rho\*grad\(u\)\)/rho"):
        model("dt(u) - lap(u) - dot(grad(a), grad(u)) = 0", a=lambda r: r * r).simulate(SIZE, scheme="RK222", dt=1e-3)
