"""F1113: a phase pinned by a small coefficient.
(a) Swift-Hohenberg r u - (1 + d^2)^2 u - u^3 + a cos(x + 0.4) = 0, r = 0.1, N = 32, a = 1e-5 and 1e-6: the
forcing pins the phase at first order. The 0.5.2 candidate refused it as "fixed only weakly" at the
loosest tolerances (a = 1e-5 at tol 1e-6; a = 1e-6 at tol 1e-6 and 1e-8): its bound took the singular
value alone against max(sqrt eps, sqrt tol), not the phase uncertainty actually reached.
(b) The remedy it recommended, a phase condition, on this non-symmetric operator: the multiplier mu absorbs
the forcing (mu = -1.1e-4 for a = 1e-4) and Newton "converged" at phase 0 instead of -0.4, accepted
because the drift test allowed 1e3 tol x the terms (tol 1e-6). Pre-existing: 0.5.0 (|mu| <= 1e3 tol) and
0.5.1 accept it.
Oracle: the problem is symmetric under x -> -0.8 - x, so its solutions of this branch have phase -0.4
exactly (u = A cos(x + 0.4) + ...). Pass: (a) converged with phase -0.4 within 1e-6 at tol 1e-6 to 1e-12;
(b) refused with the drift; (c) control: the symmetric operator with 'sin1' converges at phase 0. (d) a strongly pinned phase
(a = 1e-3, 1e-2) returned unconverged after 1 to 3 iterations is warned, not refused as weakly pinned,
and the damped solve (0.05, 0.1) at tol 1e-8 converges to -0.4 (the first fix of this lot refused both)."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1113, "PeriodicNewtonSolver: weak pinning judged on the phase uncertainty reached; a pinned operator with a phase condition is refused")
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, ProblemError, RealFourier, diff  # noqa: E402
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition  # noqa: E402

AMP = 0.7 * np.sqrt(0.4 / 3)


def solver(a, tol, phase, damping=1.0, maxit=40):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    u, w = Field("u", D), Field("w", D)
    lin = u + diff(diff(u, x), x)
    pb = NLBVP([u])
    pb.add_equation((Parameter("r", 0.1) * u - lin - diff(diff(lin, x), x) - u * u * u + w, 0))
    return PeriodicNewtonSolver(pb, tol=tol, damping=damping, max_iterations=maxit, ncc={w: lambda X: a * np.cos(X + 0.4)},
                                phase=PhaseCondition(u, x, kind="sin1") if phase else None), u


def phase(sol):
    c = np.asarray(sol.coeffs["u"]).ravel()
    return float(np.arctan2(-c[3], c[2]))


for a in (1e-5, 1e-6):
    for tol in (1e-6, 1e-8, 1e-10, 1e-12):
        s, u = solver(a, tol, False)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
            check(sol.converged and abs(phase(sol) + 0.4) < 1e-6,
                  f"a = {a:g}, tol {tol:g}: converged={sol.converged}, phase {phase(sol):.9f}")
        except ProblemError as e:
            check(False, f"a = {a:g}, tol {tol:g}: refused: {str(e)[:160]}")
for a in (1e-4, 1e-5):
    s, u = solver(a, 1e-6, True)
    try:
        sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)})
        check(False, f"phase condition with a = {a:g}: accepted, phase {phase(sol):.3f}, mu {sol.multipliers}")
    except ProblemError as e:
        check("drift multiplier" in str(e), f"phase condition with a = {a:g}: refused for another reason: {str(e)[:160]}")
# a strongly pinned phase is never refused as weakly pinned (review of r052k6, B2): an unconverged
# return (a few iterations, require_convergence=False) is a warning; a damped solve converges
for a in (1e-3, 1e-2):
    for it in (1, 2, 3):
        s, u = solver(a, 1e-10, False, maxit=it)
        try:
            with warnings.catch_warnings(record=True) as W:
                warnings.simplefilter("always")
                sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
            check(not sol.converged and W, f"a = {a:g}, {it} iteration(s): converged={sol.converged}, {len(W)} warning(s)")
        except ProblemError as e:
            check(False, f"a = {a:g}, {it} iteration(s), unconverged return refused: {str(e)[:160]}")
for d in (0.05, 0.1):
    s, u = solver(1e-3, 1e-8, False, damping=d, maxit=2000)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
        check(sol.converged and abs(phase(sol) + 0.4) < 1e-6, f"a = 1e-3, damping {d}, tol 1e-8: phase {phase(sol):.9f}")
    except ProblemError as e:
        check(False, f"a = 1e-3, damping {d}, tol 1e-8: refused: {str(e)[:160]}")
s, u = solver(0.0, 1e-13, True)
sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)})
check(sol.converged and abs(phase(sol)) < 1e-12, f"control, symmetric with 'sin1': phase {phase(sol):.1e}")
passed("a first-order pinning converges to its phase at every tol; a phase condition on a pinned operator is refused")
