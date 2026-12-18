"""GPT review of 0.5.0, GP3 and GP8.

GP3: a cycle event is converged only at the zero of its own critical multiplier factor. Oracle:
exact cycle (cos t, sin t) with a decoupled u-multiplier exp(2 pi eps p) (BPC) or -exp(2 pi eps
p) (PD), critical at p = 0, an unstable spectator (multiplier e^(4.8 pi)) and a slow (1e-10) or
exactly neutral one. 0.5.0 placed the BPC at p = -6.3e-4 (eps = 1e-5, slow spectator) and the PD
at p = 0.0626 (eps = 1e-7), both converged. Control: eps = 1, stable spectator.

GP8: the repetition count of a one-lap orbit does not depend on the phase origin when one
component is 1e-10 times the other (0.5.0: two laps at phase pi/2)."""
import numpy as np
import pytest

import conatus.bifurcation.orbits as O
from conatus.bifurcation import (CollocationMesh, DynamicalSystem, PeriodicOrbitProblem,
                                 continue_orbits, ir_system, ode_problem)
from conatus.continuation import ContinuationSettings


def _curve(kind, eps, spectators):
    names = ["c", "s", "u", "v", "w"] + [f"y{k}" for k in range(len(spectators))]

    def rhs(X, P):
        c, s, u, v = X["c"], X["s"], X["u"], X["v"]
        rr, a, r2 = 0.1 * (1 - c * c - s * s), eps * P["p"], u * u + v * v
        if kind == "bpc":
            f, g = a * u - u ** 3, -0.5 * v
        else:
            f = -.5 * v + .5 * (a - .1) * u + .5 * (a + .1) * (c * u + s * v) - r2 * u
            g = .5 * u + .5 * (a - .1) * v + .5 * (a + .1) * (s * u - c * v) - r2 * v
        return ([-s + c * rr, c + s * rr, f, g, 2.4 * X["w"]]
                + [sg * X[f"y{k}"] for k, sg in enumerate(spectators)])

    system = ir_system(ode_problem(names, {"p": -0.1}, rhs, kind), ["p"])
    mesh = CollocationMesh.uniform(24, 4)
    pb = PeriodicOrbitProblem(system, "p", mesh)
    U = np.zeros((mesh.npts, len(names)))
    t = 2 * np.pi * mesh.times()
    U[:, 0], U[:, 1] = np.cos(t), np.sin(t)
    cfg = ContinuationSettings(ds=.07, ds_min=1e-8, ds_max=.07, tolerance=1e-11, max_points=4,
                               crossing_tol=1e-10, dp_fd=None)
    return continue_orbits(pb, np.r_[U.ravel(), 2 * np.pi, -0.1], cfg)


@pytest.mark.parametrize("kind, eps, spectators", [
    ("bpc", 1e-5, [-1e-10]), ("bpc", 1e-5, [0.0]), ("pd", 1e-7, []), ("pd", 1e-5, [0.0]),
    ("bpc", 1.0, [-1.0]), ("pd", 1.0, [-1.0])])
def test_cycle_event_converged_only_at_its_own_zero(kind, eps, spectators):
    cv = _curve(kind, eps, spectators)
    evs = cv.events_of(kind)
    good = [e for e in evs if e.converged]
    for e in good:
        assert abs(float(e.point.z[-1])) <= 1e-6, e.explain(cv.names)
        f0, f1 = e.data["crossing_factor"]
        assert f0 * f1 <= 0, e.explain(cv.names)
    if eps >= 1e-5:
        assert len(good) == 1, cv.explain()
    else:
        # the critical factor is within the rounding band over |p| < 0.06: its zero is found by
        # following it from the step where the test changed sign, or the event is unresolved
        assert evs, cv.explain()


@pytest.mark.parametrize("a, phi", [(1.0, np.pi / 2), (1e-10, 0.0), (1e-10, np.pi / 2), (1e10, 0.0)])
def test_repetitions_independent_of_phase_and_component_scale(a, phi):
    def f(u, p):
        x, y = u[0], u[1] / a
        q = p["p"] - x * x - y * y
        return np.array([q * x - y, a * (x + q * y)])

    def jac(u, p):
        x, y = u[0], u[1] / a
        q = p["p"] - x * x - y * y
        return np.array([[q - 2 * x * x, (-1 - 2 * x * y) / a], [a * (1 - 2 * x * y), q - 2 * y * y]])

    sys_ = DynamicalSystem.from_callables(f, 2, {"p": 1.0}, jac=jac, dfdp=lambda u, p, n: u, fd_x=1e-4)
    pb = O.PeriodicOrbitProblem(sys_, "p", O.CollocationMesh.uniform(40, 4))
    for laps in (1, 2):
        th = 2 * np.pi * laps * pb.mesh.times() + phi
        U = np.column_stack([np.cos(th), a * np.sin(th)])
        pb.set_reference(U)
        out = O.floquet_from_collocation(pb, np.r_[U.ravel(), 2 * np.pi * laps, 1.0])
        assert out["repetitions"] == laps
