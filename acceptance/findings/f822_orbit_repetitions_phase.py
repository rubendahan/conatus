"""F822 (GPT review of 0.5.0, GP8): the repetition count of a collocation orbit does not depend on
the phase origin or on unequal component scales.

Oracle: the Stuart-Landau limit cycle under (X, Y) -> (X, a Y), one lap, x = cos(theta), y = a
sin(theta), theta = 2 pi t + phi. Its primitive period is its period for every a and phi. With a =
1e-10 and phi = pi/2, 0.5.0 compared u(1/2) with u(0) in the norm of the largest excursion (the x
component): the two points differ only in y, by 2a, and the orbit was reported as two laps.
Controls, k laps of the same cycle (k = 2, 3) for every a and phi, reported as k; a scale per
component also for an origin moved to 1e9. An orbit whose half-period points agree but whose
rest do not (the figure eight x = cos(theta), y = a sin(2 theta), phi = pi/2, through the origin
at t = 0 and 1/2) is one lap. Direct use of PeriodicOrbitProblem._repetitions through floquet_from_collocation (public
data["repetitions"] of continue_orbits uses the same function)."""
import numpy as np
from _acceptance import check, passed, start

start(822, "orbit repetition count independent of phase origin and component scales")
import conatus.bifurcation.orbits as O  # noqa: E402
from conatus.bifurcation import DynamicalSystem  # noqa: E402


def system(a, u0=0.0):
    def f(u, p):
        x, y = u[0] - u0, (u[1] - u0) / a
        q = p["p"] - x * x - y * y
        return np.array([q * x - y, a * (x + q * y)])

    def jac(u, p):
        x, y = u[0] - u0, (u[1] - u0) / a
        q = p["p"] - x * x - y * y
        return np.array([[q - 2 * x * x, (-1 - 2 * x * y) / a], [a * (1 - 2 * x * y), q - 2 * y * y]])

    return DynamicalSystem.from_callables(f, 2, {"p": 1.0}, jac=jac, dfdp=lambda u, p, n: u - u0,
                                          fd_x=1e-4)


runs = 0
for a in (1.0, 1e-3, 1e-10, 1e10):
    for phi in (0.0, np.pi / 2, np.pi / 3, 1.0):
        # an offset 1e9 only where the y excursion is representable on it (a = 1e-3 leaves 1e-3
        # on 1e9, a rounding level of 2e-4 of the excursion: the orbit is not resolved)
        for u0 in ((0.0, 1e9) if a >= 1 else (0.0,)):
            for laps in (1, 2, 3):
                pb = O.PeriodicOrbitProblem(system(a, u0), "p", O.CollocationMesh.uniform(40, 4))
                th = 2 * np.pi * laps * pb.mesh.times() + phi
                U = u0 + np.column_stack([np.cos(th), a * np.sin(th)])
                pb.set_reference(U)
                out = O.floquet_from_collocation(pb, np.r_[U.ravel(), 2 * np.pi * laps, 1.0])
                check(out["repetitions"] == laps, f"a = {a:g}, phi = {phi:.3f}, u0 = {u0:g}, "
                      f"{laps} lap(s): repetitions {out['repetitions']}")
                runs += 1
# half-period points equal, the orbit is not two laps (y = a sin(2 theta) breaks the half shift)
for a in (1.0, 1e-10):
    pb = O.PeriodicOrbitProblem(system(1.0), "p", O.CollocationMesh.uniform(40, 4))
    th = 2 * np.pi * pb.mesh.times() + np.pi / 2
    U = np.column_stack([np.cos(th), a * np.sin(2 * th)])   # u(0) = u(1/2) = 0
    k, _ = pb._repetitions(np.r_[U.ravel(), 2 * np.pi, 1.0], 1e-10)
    check(k == 1, f"figure-eight-like orbit, a = {a:g}: repetitions {k}")
    runs += 1
passed(f"{runs} orbits: repetition count independent of phase origin, component scale and origin")
