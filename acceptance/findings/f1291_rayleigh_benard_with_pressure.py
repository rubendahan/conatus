"""F1291 (finding R52H4-C), a verdict refused for no reason: continue_equilibria on Rayleigh-Benard written
with velocity and pressure reported 31 to 118 ambiguous eigenvalues on every point (the infinite ones that
incompressibility and the wall conditions make), so data["unstable"] was None on the whole branch.

Oracle: the published onset, Ra_c = 1707.762 at k = 3.117 between rigid plates (Reid & Harris 1958). Pass: with the
reflection in x imposed, 0 unstable modes below Ra_c and 1 above, no ambiguous eigenvalue, and one converged branch point
at Ra_c to 1e-4."""
import numpy as np
from _acceptance import check, passed, start

start(1291, "stability along the conduction branch of Rayleigh-Benard with a pressure unknown")
import conatus as cn  # noqa: E402
from conatus.expert import (  # noqa: E402
    EVEN,
    IVP,
    ContinuationSettings,
    Reflection,
    SymmetrySubspace,
    continue_equilibria,
    ir_system,
)

RA_C = 1707.762
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 3.117), z=cn.walls(-0.5, 0.5)), name="RB", Ra=1500.0, Pr=1.0)
m.velocity("u")
m.pressure("p")
m.scalar("T")
m.equations("""
    momentum:   dt(u) + grad(p) - Pr*lap(u) - Pr*Ra*T*ez = - u·grad(u)
    continuity: div(u) = 0
    heat:       dt(T) - lap(T) - u·ez = -u·grad(T)
""")
m.at("bottom", u=0, T=0)
m.at("top", u=0, T=0)
c = m.compile((4, 12), dealias=1.5)
pb = IVP(c.problem.variables, name=c.problem.name, symmetry=SymmetrySubspace(
    Reflection(c.coordsys["x"], about=0), **{v.name: EVEN for v in c.problem.variables}))
for eq in c.problem.equations:
    pb.add_equation(eq)
s = ir_system(pb, ["Ra"])
cfg = ContinuationSettings(ds=50, ds_min=1e-6, ds_max=200, adapt=1.3, fast_iterations=4, tolerance=1e-9,
                           max_newton=12, max_points=40, dp_fd=None)
cv = continue_equilibria(s, np.zeros(s.n), "Ra", cfg, marginal_tol=1e-9, bounds=(1500, 2000))
for p in cv.points:
    Ra, want = float(p.z[-1]), int(p.z[-1] > RA_C)
    check(p.data["unstable"] == want, f"Ra = {Ra:.6g}: unstable {p.data['unstable']}, expected {want}; "
          f"ambiguous eigenvalues {p.data.get('ambiguous')}")
    check(p.data["ambiguous"] == 0, f"Ra = {Ra:.6g}: {p.data['ambiguous']} ambiguous eigenvalues")
kinds = [(e.kind, e.converged, float(e.point.z[-1])) for e in cv.events]
check(len(kinds) == 1 and kinds[0][0] == "branch point" and kinds[0][1], f"events {kinds}")
check(abs(kinds[0][2] / RA_C - 1) < 1e-4, f"onset at {kinds[0][2]:.6f}, published {RA_C}")
passed(f"onset at {kinds[0][2]:.4f}")
