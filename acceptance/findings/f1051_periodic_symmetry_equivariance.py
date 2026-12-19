"""F1051, silent wrong result: PeriodicNewtonSolver on Swift-Hohenberg
without a phase condition "converged" at the arbitrary phase of the guess when (a) the coefficients vary
but enter through a translation-invariant combination, (w^2 + v^2 - 1) u with w = cos x, v = sin x, or
(b) a coefficient w = eps sin x (1e-11 <= eps <= 1e-6) pins the phase only at order eps^2.

Oracle: translation invariance of the operator (a); the pinned phase +-pi/2 of w = 1e-3 sin x and the
eps^2 order of the pinning (b). Pass: (a) refused with the reason, solved with a phase condition (rolls
of amplitude 0.365243301464940, pure cosine); (b) refused at eps = 1e-11, 1e-8, 1e-6 ("fixed only
weakly"), never returned at the guess's phase; w = 1e-3 sin x still pins the phase at +-pi/2."""
import numpy as np
from _acceptance import check, passed, start

start(1051, "PeriodicNewtonSolver: symmetry by equivariance, weakly pinned phase refused")
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, ProblemError, RealFourier, diff  # noqa: E402
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition  # noqa: E402

AMP = 0.7 * np.sqrt(0.4 / 3)


def solver(coef, data, phase):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 2 * np.pi), dealias=2)])
    u = Field("u", D)
    f = {n: Field(n, D) for n in data}
    lin = u + diff(diff(u, x), x)
    pb = NLBVP([u])
    pb.add_equation((Parameter("r", 0.1) * u - lin - diff(diff(lin, x), x) - u * u * u + coef(u, f), 0))
    return PeriodicNewtonSolver(pb, tol=1e-11, damping=1.0, max_iterations=60, ncc={f[n]: d for n, d in data.items()},
                                phase=PhaseCondition(u, x, kind="sin1") if phase else None), u


def phase_of(sol):
    c = np.asarray(sol.coeffs["u"]).ravel()
    return float(np.arctan2(-c[3], c[2]))


S1 = (lambda u, f: (f["w"] * f["w"] + f["v"] * f["v"] - 1) * u, {"w": np.cos, "v": np.sin})
try:
    s, u = solver(*S1, False)
    sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)}, require_convergence=False)
    check(False, f"(w^2 + v^2 - 1) u: no refusal; converged = {sol.converged}, phase {phase_of(sol):.3f}")
except ProblemError as e:
    check("leave the operator unchanged" in str(e), f"(w^2 + v^2 - 1) u: refused for another reason: {e}")
s, u = solver(*S1, True)
sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)})
c = np.asarray(sol.coeffs["u"]).ravel()
check(abs(np.hypot(c[2], c[3]) - 0.365243301464940) < 1e-11 and abs(c[3]) < 1e-14,
      f"(w^2 + v^2 - 1) u with phase condition: A = {np.hypot(c[2], c[3])!r}, sin part {c[3]:.1e}")
for eps in (1e-11, 1e-8, 1e-6):
    for ph0 in (0.3, 1.1):
        s, u = solver(lambda u, f: f["w"] * u, {"w": lambda X, e=eps: e * np.sin(X)}, False)
        try:
            sol = s.solve({u: lambda X, p=ph0: AMP * np.cos(X + p)}, require_convergence=False)
            check(not sol.converged, f"w = {eps:g} sin x: converged at phase {phase_of(sol):+.4f} from {ph0}")
        except ProblemError as e:
            check("fixed only weakly" in str(e), f"w = {eps:g} sin x: refused for another reason: {e}")
for ph0 in (0.3, 1.1):
    s, u = solver(lambda u, f: f["w"] * u, {"w": lambda X: 1e-3 * np.sin(X)}, False)
    sol = s.solve({u: lambda X, p=ph0: AMP * np.cos(X + p)})
    check(sol.converged and abs(abs(phase_of(sol)) - np.pi / 2) < 1e-8, f"w = 1e-3 sin x: phase {phase_of(sol)!r}")
passed("an invariant combination needs a phase condition; a phase pinned at eps^2 is refused; 1e-3 sin x pins it")
