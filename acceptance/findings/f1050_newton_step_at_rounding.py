"""F1050, loud false negative: a Newton solve under a constant offset whose steps
are at the rounding of the stored numbers was reported NOT converged although tol was reachable.
NewtonSolver, Bratu v = U0 + u (lam = 0.3, N = 64): at U0 = 1e3, tol 1e-11, the step oscillated by one unit
in the last place of 1000 (1.1e-13), r052i's test (step + eps |x|) / size stayed above tol, and Newton ran to
max_iterations and raised NewtonNotConverged on a result exact to rounding (residual 4e-16).

Oracle: the closed form u = 2 ln(cosh a / cosh(a x)), 2 a^2 / cosh(a)^2 = lam. Pass, at every offset 1 to
1e12 and tol 1e-8 to 1e-13: a converged result meets tol (3 tol); a tol the offset leaves reachable
(eps U0 / max|u| <= tol / 8) converges; an unreachable one (>= 4 tol) is not converged, stops before
max_iterations and states an accuracy within 10 x of the error.
Review r052i_adv 1a (same lot): a background U = c z + u (Bratu U'' + lam exp(U - c z) = 0, U(+-1) = +-c):
c = 1e9 at tol 1e-11 "converged" 2.4e-5 off, at tol 1e-6 the guess was returned after 0 iterations, 70 % off.
Oracle: the c = 0 solve at tol 1e-14. Pass: never converged at iteration 0, converged within 3 tol."""
import re
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1050, "Newton: a step at the rounding of an offset converges iff tol is reachable")
from scipy.optimize import brentq  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.expert import NewtonSolver, grid  # noqa: E402

EPS = np.finfo(float).eps
MAXIT = 30
a = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - 0.3, 1e-12,
           brentq(lambda a: a * np.tanh(a) - 1.0, 0.5, 2.0, xtol=1e-15), xtol=1e-15)
for U0 in (1.0, 1e3, 1e4, 1e6, 1e9, 1e12):
    for tol in (1e-8, 1e-10, 1e-11, 1e-12, 1e-13):
        m = cn.Model(cn.Box(x=cn.walls(-1, 1)), lam=0.3, U0=U0)
        m.scalar("v")
        m.equations("dx(dx(v)) + lam*exp(v - U0) = 0")
        m.at("walls", v=U0)
        pb = m.compile(64, dealias=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = NewtonSolver(pb.problem, tol=tol, damping=1.0, max_iterations=MAXIT,
                               params={"lam": 0.3, "U0": U0}).solve(
                {pb.fields["v"]: lambda x, c=U0: c + 0 * x}, require_convergence=False)
        ex = 2 * np.log(np.cosh(a) / np.cosh(a * grid(pb.bases["x"], dealias=False)))
        err = float(np.abs(sol.grid("v") - U0 - ex).max() / np.abs(ex).max())
        bound = EPS * U0 / np.abs(ex).max()
        tag = f"U0 = {U0:g}, tol = {tol:g}: converged={sol.converged}, error {err:.1e}"
        check(not sol.converged or err <= 3 * tol + 1e-14, f"{tag} (converged above tol)")
        check(sol.converged or bound > tol / 8, f"{tag} (reachable tol, bound {bound:.1e}, not converged)")
        check(not sol.converged or bound < 4 * tol, f"{tag} (unreachable tol, bound {bound:.1e}, converged)")
        if not sol.converged:
            mm = re.search(r"accuracy reached is ([0-9.e+-]+) x", sol.explain())
            acc = float(mm.group(1)) if mm else None
            check(acc is not None and tol < acc and err <= 10 * acc, f"{tag}: stated accuracy {acc}")
            check(len(sol.iterations) - 1 < MAXIT, f"{tag}: ran to max_iterations")
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, exp, interp, lift  # noqa: E402


def background(c, tol):
    cs = CartesianCoordinates("z")
    z = cs["z"]
    bz = Chebyshev(z, 32, (-1, 1), dealias=1)
    D = Domain(cs, [bz])
    U, Z, t1, t2 = Field("U", D), Field("Z", D), Field("t1", D.without(z)), Field("t2", D.without(z))
    pb = NLBVP([U, t1, t2])
    pb.add_equation((diff(diff(U, z), z) + lift(t1, bz, -1) + lift(t2, bz, -2)
                     + Parameter("lam", 0.5) * exp(U - Parameter("c", c) * Z), 0))
    pb.add_equation((interp(U, z, "left"), -c))
    pb.add_equation((interp(U, z, "right"), c))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = NewtonSolver(pb, tol=tol, max_iterations=MAXIT, ncc={Z: lambda zz: zz}).solve(
            {U: lambda zz: c * zz + 0.1 * (1 - zz * zz)}, require_convergence=False)
    u = np.array(np.asarray(sol.coeffs["U"]), dtype=float).ravel()
    u[1] -= c
    return sol, u


ref = background(0.0, 1e-14)[1]
for c, tol in ((1e3, 1e-11), (1e9, 1e-11), (1e9, 1e-6), (1e12, 1e-6)):
    sol, u = background(c, tol)
    err = float(np.abs(u - ref).max() / np.abs(ref).max())
    tag = f"background c = {c:g}, tol = {tol:g}: converged={sol.converged} in {len(sol.iterations) - 1}, error {err:.1e}"
    check(len(sol.iterations) > 1, f"{tag} (the guess accepted at iteration 0)")
    check(not sol.converged or err <= 3 * tol, f"{tag} (converged above tol)")
passed("Newton under an offset: converged iff tol is above the rounding of the offset, else the accuracy is stated")
