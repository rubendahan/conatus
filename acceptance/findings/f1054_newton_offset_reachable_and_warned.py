"""F1054: Newton under a constant offset written into
the equations (u -> u - c), tol 1e-11, z in (0, 1), N = 24, exact u = exp(z/2) cos 3z + z^2.
(a) lap(u) - u^3 = f with Robin walls, offset 1e3: the error is 3.9e-13 of the variation and the rounding
of the offset 2.2e-13, tol reachable; the 0.5.2 candidate returned NOT converged (its accuracy bound took
the residual over the equation's own terms, 2.8e-11, the rounding of the offset in the residual, which
the solve removes again). (b) lap(u) - u^2 = f with Dirichlet walls, offset 1e6: rounding of the offset
2e-10 of the variation, tol out of reach, NOT converged is right, but with require_convergence=False the
iterate came back with only the result's flag to say so.
Oracle: the exact solution. Pass: (a) converged, error <= 3 tol; (b) not converged, a CorrectnessWarning
stating the accuracy reached, at least a tenth of the error."""
import re
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1054, "Newton under an offset: converged when tol is reachable, warned when the iterate is returned")
import conatus as cn  # noqa: E402
from conatus.errors import CorrectnessWarning  # noqa: E402
from conatus.expert import NewtonSolver, grid  # noqa: E402

TOL = 1e-11


def ex(z):
    return np.exp(z / 2) * np.cos(3 * z) + z ** 2


def ex1(z):
    return np.exp(z / 2) * (0.5 * np.cos(3 * z) - 3 * np.sin(3 * z)) + 2 * z


def ex2(z):
    return np.exp(z / 2) * (0.25 * np.cos(3 * z) - 3 * np.sin(3 * z) - 9 * np.cos(3 * z)) + 2


def solve(power, c, robin):
    """The d05h harness's form: the offset written as a number into the strings (u -> (u - c)), the
    forcing f = u'' - u^power of the exact solution given as data."""
    C = f"{c:.0f}"
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(f=lambda z: ex2(z) - ex(z) ** power)
    prod = "*".join([f"(u - {C})"] * power)                # as the harness writes u*u*u
    m.equations(f"lap(u) - {prod} = f")
    if robin:
        m.at("bottom", f"dz(u - {C}) = {float(ex1(0.0))!r}")
        m.at("top", f"dz(u - {C}) + 2*(u - {C}) = {float(ex1(1.0) + 2 * ex(1.0))!r}")
    else:
        m.at("bottom", f"u - {C} = {float(ex(0.0))!r}")
        m.at("top", f"u - {C} = {float(ex(1.0))!r}")
    pb = m.compile(24)
    nw = NewtonSolver(pb.problem, tol=TOL, max_iterations=30, ncc=pb.ncc or None)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        sol = nw.solve({pb.fields["u"]: lambda z: c + ex(z) + z * (1 - z) / 5}, require_convergence=False)
    z = grid(pb.bases["z"], dealias=False)
    e = ex(z)
    err = float(np.abs(sol.grid("u") - c - e).max() / np.abs(e - e.mean()).max())
    cw = [str(w.message) for w in W if issubclass(w.category, CorrectnessWarning)]
    return sol, err, cw


sol, err, cw = solve(3, 1e3, robin=True)
check(sol.converged and err <= 3 * TOL,
      f"cubic Robin, offset 1e3: converged={sol.converged}, error {err:.1e} (tol {TOL:g} reachable)")
sol, err, cw = solve(2, 1e6, robin=False)
m = re.search(r"Accuracy reached: about ([0-9.e+-]+)", cw[0]) if cw else None
check(not sol.converged and m is not None and float(m.group(1)) >= err / 10,
      f"quadratic Dirichlet, offset 1e6: converged={sol.converged}, error {err:.1e}, "
      f"warning: {cw[0][:160] if cw else None}")
passed("an offset that leaves tol reachable converges; a returned unconverged iterate is warned with "
       "its accuracy")
