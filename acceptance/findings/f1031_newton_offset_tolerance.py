"""F1031 (review r051q2_adv C2; 0.5.1 known limitation), silent wrong result: a Newton tolerance judged
against a constant offset of the unknowns. PeriodicNewtonSolver, Swift-Hohenberg for T = T0 + theta at T0 = 1e9, tol 1e-10:
amplitude 46 % off, "converged" after one step. NewtonSolver, Bratu for U = u + c at c = 1e9, tol 1e-11:
2.2e-2 off, "converged" after one step.

Oracle: A = 0.365243301464940 (odd-subspace Chebyshev solve of the gallery example) and the Bratu closed
form u = 2 ln(cosh a / cosh(a z)), 2 a^2 / cosh(a)^2 = 1/2. Pass: a converged result is within 10 tol
(rolls) / 100 tol (Bratu) of the oracle, at every offset; the offsets that leave tol attainable converge."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1031, "Newton: a constant offset of the unknowns does not loosen tol")
from scipy.optimize import brentq  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.expert import NewtonSolver  # noqa: E402
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, diff  # noqa: E402
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition  # noqa: E402

A_ODD = 0.365243301464940
for T0 in (0.0, 1e3, 1e9):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    T = Field("T", Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)]))
    th = T - Parameter("T0", T0)
    lin = th + diff(diff(th, x), x)
    pb = NLBVP([T])
    pb.add_equation((Parameter("r", 0.1) * th - lin - diff(diff(lin, x), x) - th * th * th, 0))
    sol = PeriodicNewtonSolver(pb, tol=1e-10, damping=1.0, max_iterations=40,
                               phase=PhaseCondition(T, x, kind="sin1", equation=0)).solve(
        {T: lambda X, t0=T0: t0 + 0.7 * np.sqrt(0.4 / 3) * np.cos(X)}, require_convergence=False)
    err = abs(sol.harmonic("T", x, 1) - A_ODD) / A_ODD
    check(not sol.converged or err <= 1e-9, f"rolls T0 = {T0:g}: converged, amplitude {err:.1e} off (tol 1e-10)")
    check(sol.converged or T0 > 1e3, f"rolls T0 = {T0:g}: not converged although tol is attainable")

a = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - 0.5, 1e-9, 1.1996786)
mz = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="grid")          # the grid points of N = 32
mz.scalar("q")
mz.equations("dz(dz(q)) = 2")
mz.at("walls", q=0)
Z = mz.solve(32, dealias=1).coordinate("z").ravel()
for c in (0.0, 1e3, 1e9):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="bratu", lam=0.5)
    m.scalar("U")
    m.equations(f"dz(dz(U)) + lam*exp(U - {c!r}) = 0")
    m.at("walls", U=c)
    comp = m.compile(32, dealias=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = NewtonSolver(comp.problem, tol=1e-11, max_iterations=40).solve(
            {comp.fields["U"]: lambda z, c=c: c + 0.1 * (1 - z * z)}, require_convergence=False)
    g = np.asarray(sol.grid("U")).ravel() - c
    exact = 2 * np.log(np.cosh(a) / np.cosh(a * Z))
    err = np.abs(g - exact).max() / np.abs(exact).max()
    check(not sol.converged or err <= 1e-9, f"Bratu c = {c:g}: converged, {err:.1e} off (tol 1e-11)")
    check(sol.converged or c > 1e3, f"Bratu c = {c:g}: not converged although tol is attainable")
passed("a converged Newton result meets tol at offsets 0 to 1e9; unattainable tol is not converged")
