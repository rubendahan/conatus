"""F1114: what the Newton notes say.
(a) Lane-Emden n = 1 (r f'' + 2 f' + R^2 r f = 0, f(0) = 1, f(1) = 0, f'(0) = 0, R unknown), N = 64, tol 1e-14,
and conserved Swift-Hohenberg mean 0.1 at tol 1e-8: converged with the note "an unknown varies by only
4503599627370496 eps of its largest coefficient: judged as a constant", false (f varies by its whole size;
the test read size == full, true for any unknown whose largest coefficient is not the constant one).
Oracle: R = pi (f = sin(pi r) / (pi r)). Pass: converged, R within 1e-12 of pi, no such note.
(b) PeriodicNewtonSolver with an x-dependent background, T = theta + c cos 2x, r theta - (1 + d^2)^2 theta -
theta^3 = 0, N = 64, phase 'sin1' on T: c = 1e6 at tol 1e-6 and c = 1e9 at tol 1e-8 "converged after 1
iteration" with theta 0.46 and 2.9 off, silently (0.5.1 alike). c = 1e4 at tol 1e-6 and c = 1e6 at tol
1e-8 (9.6e-4 off, more than one iteration on every tree) and c = 1e6 at tol 1e-11 (4.7e-6) stay silent:
queued for 0.5.3. The equations cannot be split into theta
and the background in the solver, so the fix is partial: no convergence after a single correction unless the
residual is at rounding, and a note when that guard changed the outcome and the corrections stayed
within a few hundred tol of the size; never on an ordinary re-solve from a nearby guess.
Oracle: the solve at c = 0, tol 1e-12. Pass: each converged solve has theta within 10 tol of the oracle or
carries the background note."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1114, "Newton notes: no false 'constant' note; an x-dependent background is said")
from conatus.ir import (NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, RealFourier, diff,  # noqa: E402
                        integ, interp, lift)
from conatus.solvers import NewtonSolver, PeriodicNewtonSolver, PhaseCondition  # noqa: E402

cs = CartesianCoordinates("r")
r = cs["r"]
b = Chebyshev(r, 64, (0, 1), dealias=1)
D = Domain(cs, [b])
D0 = D.without(r)
f, R, t1, t2, rr = Field("f", D), Field("R", D0), Field("t1", D0), Field("t2", D0), Field("rr", D)
pb = NLBVP([f, R, t1, t2])
pb.add_equation((rr * diff(diff(f, r), r) + 2 * diff(f, r) + R * R * rr * f + lift(t1, b, -1) + lift(t2, b, -2), 0))
pb.add_equation((interp(f, r, 0), 1))
pb.add_equation((interp(f, r, 1), 0))
pb.add_equation((interp(diff(f, r), r, 0), 0))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sol = NewtonSolver(pb, ncc={rr: lambda r: r}, tol=1e-14, damping=1.0, max_iterations=30).solve(
        {f: lambda r: np.cos(np.pi * r / 2), R: lambda r: 3.0 + 0 * r}, require_convergence=False)
eR = abs(float(np.ravel(sol.coeffs["R"])[0]) - np.pi)
bad = [n for n in getattr(sol, "notes", []) if "judged as a constant" in n]
check(sol.converged and eR < 1e-12 and not bad, f"Lane-Emden tol 1e-14: converged={sol.converged}, R error {eR:.1e}, notes {bad}")

cs = CartesianCoordinates("x")
x = cs["x"]
D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
u, tau = Field("u", D), Field("tau", Domain(cs, []))
lin = u + diff(diff(u, x), x)
pb = NLBVP([u, tau])
pb.add_equation((Parameter("r", 0.3) * u - lin - diff(diff(lin, x), x) - u * u * u + tau, 0))
pb.add_equation((integ(u), 0.2 * np.pi))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sol = PeriodicNewtonSolver(pb, tol=1e-8, damping=1.0, max_iterations=40,
                               phase=PhaseCondition(u, x, kind="sin1", equation=0)).solve(
        {u: lambda X: 0.1 + 0.6 * np.cos(X)}, require_convergence=False)
bad = [n for n in getattr(sol, "notes", []) if "judged as a constant" in n]
check(sol.converged and not bad, f"conserved SH mean 0.1, tol 1e-8: converged={sol.converged}, notes {bad}")

AMP = 0.7 * np.sqrt(0.4 / 3)
Xg = np.linspace(0, 2 * np.pi, 64, endpoint=False)


def background(c, tol):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T, w = Field("T", D), Field("w", D)
    th = T - Parameter("c", c) * w
    lth = th + diff(diff(th, x), x)
    pb = NLBVP([T])
    pb.add_equation((Parameter("r", 0.1) * th - lth - diff(diff(lth, x), x) - th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=40,
                             phase=PhaseCondition(T, x, kind="sin1", equation=0), ncc={w: lambda X: np.cos(2 * X)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = s.solve({T: lambda X: c * np.cos(2 * X) + AMP * np.cos(X)}, require_convergence=False)
    return sol, np.asarray(sol.grid("T")).ravel() - c * np.cos(2 * Xg)


_, ref = background(0.0, 1e-12)
for c, tol in ((1e6, 1e-6), (1e9, 1e-8), (1e9, 1e-6)):
    sol, th = background(c, tol)
    err = float(np.abs(th - ref).max() / np.abs(ref).max())
    noted = any("background" in n for n in getattr(sol, "notes", []))
    check(not sol.converged or err <= 10 * tol or noted,
          f"background c = {c:g}, tol {tol:g}: converged={sol.converged} in {len(sol.iterations) - 1}, "
          f"theta error {err:.1e}, noted={noted}")
# no background note on an ordinary re-solve from a nearby guess (review of r052k6)
sol0, _ = background(0.0, 1e-12)
for tol in (1e-6, 1e-8):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T = Field("T", D)
    lth = T + diff(diff(T, x), x)
    pb = NLBVP([T])
    pb.add_equation((Parameter("r", 0.1) * T - lth - diff(diff(lth, x), x) - T * T * T, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=40, phase=PhaseCondition(T, x, kind="sin1", equation=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g0 = np.asarray(sol0.grid("T")).ravel()
        sol = s.solve({T: lambda X, g0=g0: (1 + 1e-5) * np.interp(X, np.linspace(0, 2 * np.pi, g0.size, endpoint=False), g0,
                                                            period=2 * np.pi)},
                      require_convergence=False)
    noted = any("background" in n for n in getattr(sol, "notes", []))
    check(sol.converged and not noted, f"re-solve from a guess 1e-5 off, tol {tol:g}: converged={sol.converged}, background note={noted}")
passed("no false 'constant' note; a converged solve over an x-dependent background is accurate or says why it may not be")
