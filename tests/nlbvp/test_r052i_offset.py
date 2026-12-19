"""Lot a Newton tolerance judged against a constant offset of the unknowns (mean-free).

* PeriodicNewtonSolver (review r051q2_adv C2): Swift-Hohenberg written for T = T0 + theta,
  r (T - T0) - (1 + d_xx)^2 (T - T0) - (T - T0)^3 = 0. The mode-0 row held r T and r T0, the
  equation's scale was r T0: at T0 = 1e9, tol = 1e-10 the amplitude was 46 % off and "converged"
  after one step; at T0 = 1e3, 5e3 x tol off.
* NewtonSolver (0.5.1 CHANGELOG known limitation; probe round7 7b r05): Bratu U'' + lam e^(U - c) = 0,
  U(+-1) = c, U = u + c. At c = 1e9, tol = 1e-11: "converged" after one step, 2.2e-2 off; at
  c = 1e6: 2.4e-5.

Now the scales are read without the constant part, and where the rounding of the whole terms
exceeds tol x those terms the last Newton step must also be below tol: a reported convergence
means the requested accuracy, and an offset that makes tol unattainable (T0 eps above it) is not
converged, with the reason in the message.

Oracles: A_ODD (odd-subspace Chebyshev solve of the gallery example) for the rolls; the closed form
u = 2 ln(cosh a / cosh(a z)), 2 a^2 / cosh(a)^2 = lam, for Bratu; constants for the controls.
"""
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import conatus as cn
from conatus.errors import NewtonNotConverged
from conatus.expert import NewtonSolver
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, diff
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition

A_ODD = 0.365243301464940
EPS = np.finfo(float).eps


def _sh_offset(T0, tol, damping=1.0, N=64):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, N, (0, 2 * np.pi), dealias=2)])
    T = Field("T", D)
    th = T - Parameter("T0", T0)

    def opl(f):
        return f + diff(diff(f, x), x)
    pb = NLBVP([T])
    pb.add_equation((Parameter("r", 0.1) * th - opl(opl(th)) - th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=damping, max_iterations=40,
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    sol = s.solve({T: lambda X: T0 + 0.7 * np.sqrt(0.4 / 3) * np.cos(X)}, require_convergence=False)
    return sol, abs(sol.harmonic("T", x, 1) - A_ODD) / A_ODD


@pytest.mark.parametrize("T0", [0.0, 1e3, 1e6, 1e9])
@pytest.mark.parametrize("tol", [1e-10, 1e-6])
def test_periodic_converged_means_tol(T0, tol):
    sol, err = _sh_offset(T0, tol)
    if sol.converged:
        assert err <= 10 * tol, (T0, tol, err, sol.explain())
    # what the offset allows (T0 eps beside A = 0.37) must be reached
    if 10 * T0 * EPS / A_ODD <= tol:
        assert sol.converged, sol.explain()
    if T0 == 1e9 and tol == 1e-10:                 # 0.5.1: "converged", 46 % off
        assert not sol.converged
        assert "rounding of the constant part" in sol.explain()


def test_periodic_offset_refusal_is_loud():
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T = Field("T", D)
    th = T - Parameter("T0", 1e9)
    pb = NLBVP([T])
    lin = th + diff(diff(th, x), x)
    pb.add_equation((Parameter("r", 0.1) * th - lin - diff(diff(lin, x), x) - th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=1e-10, damping=1.0, max_iterations=30,
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    with pytest.raises(NewtonNotConverged, match="theta = T - T0"):
        s.solve({T: lambda X: 1e9 + 0.25 * np.cos(X)})


def test_periodic_constant_solution_control():
    """u = 1 (x-dependent coefficient w = 2 + cos x, no symmetry): the offset-free terms vanish;
    converged at rounding, by the step test."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    u, w = Field("u", D), Field("w", D)
    v = u - 1
    pb = NLBVP([u])
    pb.add_equation((diff(diff(u, x), x) - w * v - v * v * v, 0))
    s = PeriodicNewtonSolver(pb, tol=1e-12, damping=1.0, max_iterations=20,
                             ncc={w: lambda X: 2 + np.cos(X)})
    sol = s.solve({u: lambda X: 1 + 0.1 * np.cos(X)})
    assert sol.converged and np.abs(np.asarray(sol.grid("u")) - 1).max() < 1e-13


LAM = 0.5
A_BRATU = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - LAM, 1e-9, 1.1996786)


def _bratu(c, tol):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="bratu", lam=LAM)
    m.scalar("U")
    m.equations(f"dz(dz(U)) + lam*exp(U - {c!r}) = 0")
    m.at("walls", U=c)
    comp = m.compile(32, dealias=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = NewtonSolver(comp.problem, tol=tol, max_iterations=40).solve(
            {comp.fields["U"]: lambda z: c + 0.1 * (1 - z * z)}, require_convergence=False)
    g = np.asarray(sol.grid("U")).ravel() - c
    return sol, g


def _z():
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="g")
    m.scalar("q")
    m.equations("dz(dz(q)) = 2")
    m.at("walls", q=0)
    return m.solve(32, dealias=1).coordinate("z").ravel()


@pytest.mark.parametrize("c", [0.0, 1e3, 1e6, 1e9])
@pytest.mark.parametrize("tol", [1e-11, 1e-14])
def test_newton_converged_means_tol(c, tol):
    sol, g = _bratu(c, tol)
    _, g0 = _bratu(0.0, 1e-14)                                  # same discretization, no offset
    exact = 2 * np.log(np.cosh(A_BRATU) / np.cosh(A_BRATU * _z()))
    assert np.abs(g0 - exact).max() / np.abs(exact).max() < 1e-11   # the oracle itself
    err = np.abs(g - g0).max() / np.abs(g0).max()
    if sol.converged:
        assert err <= 100 * tol + 10 * EPS, (c, tol, err, sol.explain())
    if 10 * c * EPS / 0.25 <= tol:
        assert sol.converged, sol.explain()
    if c == 1e9:                                                 # 0.5.1: "converged", 2 % off
        assert not sol.converged
        assert "rounding of terms that cancel" in sol.explain()   # offset or background


def test_newton_constant_solution_control():
    """U = 1 solves U'' + U^2 - 1 = 0, U(+-1) = 1: no offset-free terms at the solution;
    converged at rounding (the step test)."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="const")
    m.scalar("U")
    m.equations("dz(dz(U)) + U*U - 1 = 0")
    m.at("walls", U=1)
    comp = m.compile(24, dealias=1)
    sol = NewtonSolver(comp.problem, tol=1e-12, max_iterations=20).solve(
        {comp.fields["U"]: lambda z: 1 + 0.1 * (1 - z * z)})
    assert sol.converged and np.abs(np.asarray(sol.grid("U")) - 1).max() < 1e-13
