"""F1053: an orbit branch started near a Hopf point never reached its fold of
cycles. The arclength units (each state variable's largest |u| against p_unit) were read once at the start point
(0.5.2 candidate, r052i), so a branch growing from amplitude r0 moved by about r0 per step: from r0 = 1e-4 and
1e-6 no fold in 300 points (0.5.1: 31 points). Not silent (max_points stop), a regression of a working path.

Oracle, closed form: x' = f x - y, y' = x + f y, f = p + 2 r^2 - r^4 (F902's LPC system), fold of cycles at
p = -1. Pass: from r0 = 0.54, 1e-2, 1e-4, 1e-6 (small branch, p0 = -(2 r0^2 - r0^4)), max_points 60, exactly
one converged lpc, at p = -1 to 1e-6."""
import numpy as np
from _acceptance import check, passed, start

start(1053, "orbit arclength units follow a branch growing from a Hopf point (running maximum)")
import conatus.expert as C  # noqa: E402
from conatus.bifurcation import CollocationMesh, PeriodicOrbitProblem, continue_orbits  # noqa: E402

for r0 in (0.54, 1e-2, 1e-4, 1e-6):
    p0 = -(2 * r0 ** 2 - r0 ** 4)
    cfg = C.ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=60)

    def rhs(X, P):
        x, y = X["x"], X["y"]
        r2 = x * x + y * y
        f = P["p"] + 2 * r2 - r2 * r2
        return [f * x - y, x + f * y]
    pb = PeriodicOrbitProblem(C.ir_system(C.ode_problem(["x", "y"], {"p": p0}, rhs), ["p"]), "p",
                              CollocationMesh.uniform(24, 4))
    tau = pb.mesh.times()
    U = np.zeros((tau.size, 2))
    U[:, 0], U[:, 1] = r0 * np.cos(2 * np.pi * tau), r0 * np.sin(2 * np.pi * tau)
    cv = continue_orbits(pb, np.concatenate([U.ravel(), [2 * np.pi, p0]]), cfg,
                         direction=np.concatenate([np.zeros(U.size), [0.0, -1.0]]), bounds={"p": (-1.3, 0.3)})
    lpc = [float(e.point.z[-1]) for e in cv.events_of("lpc") if e.converged]
    check(len(lpc) == 1 and abs(lpc[0] + 1.0) < 1e-6,
          f"r0 = {r0:g}: lpc {lpc} after {len(cv.points)} points ({cv.stop_reason})")
passed("fold of cycles at p = -1 reached from r0 = 0.54 to 1e-6 within 60 points")
