"""F1032 (review r051q2_adv C3), silent wrong result: PeriodicNewtonSolver on Swift-Hohenberg + w u
with w = 0 * cos x and no phase condition. The x-dependent coefficient field suppressed the phase-condition requirement although its data
leave the problem translation invariant; Newton "converged" with the arbitrary phase of the guess (0.3).

Oracle: translation invariance of the operator (w = 0). Pass: without a phase condition the problem is refused
with the reason (inert coefficient); with one, the rolls of amplitude 0.365243301464940 (odd-subspace solve)
in pure-cosine phase; w = 0.1 cos x (a real coefficient) needs no phase condition."""
import numpy as np
from _acceptance import check, passed, start

start(1032, "PeriodicNewtonSolver: an inert x-dependent coefficient does not hide the translation symmetry")
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, ProblemError, RealFourier, diff  # noqa: E402
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition  # noqa: E402


def solver(eps, phase):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    u, w = Field("u", D), Field("w", D)
    lin = u + diff(diff(u, x), x)
    pb = NLBVP([u])
    pb.add_equation((Parameter("r", 0.1) * u - lin - diff(diff(lin, x), x) - u * u * u + w * u, 0))
    return PeriodicNewtonSolver(pb, tol=1e-12, damping=1.0, max_iterations=30, ncc={w: lambda X: eps * np.cos(X)},
                                phase=PhaseCondition(u, x, kind="sin1") if phase else None), u, x


try:
    s, u, x = solver(0.0, False)
    sol = s.solve({u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X + 0.3)}, require_convergence=False)
    check(False, f"w = 0: no refusal; converged = {sol.converged}, phase {np.arctan2(sol.coeffs['u'][3], sol.coeffs['u'][2]):.3f}")
except ProblemError as e:
    check("leave the operator unchanged" in str(e), f"w = 0: refused for another reason: {e}")
s, u, x = solver(0.0, True)
sol = s.solve({u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X + 0.3)})
check(abs(sol.harmonic("u", x, 1) - 0.365243301464940) < 1e-11 and abs(sol.coeffs["u"][3]) < 1e-14,
      f"w = 0 with phase condition: A = {sol.harmonic('u', x, 1)!r}")
s, u, x = solver(0.1, False)
check(s.invariant == [], "w = 0.1 cos x: a phase condition was required")
passed("an inert coefficient leaves the problem invariant (phase condition required); a real one pins it")
