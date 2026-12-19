"""Lot r052k4 (review r052i_adv 4): the arclength units of an orbit curve are a running maximum.

 read the units of the arclength norm (each state variable's largest |u| against p_unit) once
at the start point. Started near a Hopf point at amplitude r0, every step then moved the amplitude
by about r0, so the fold of cycles needed ~1/r0 points: from r0 = 1e-4 or 1e-6 none was reached in
300 points (0.5.1: 31 points). The units now only grow along the curve.

Oracle, closed form (F902's LPC system): x' = f x - y, y' = x + f y, f = p + 2 r^2 - r^4; cycles
r^2 = 1 -+ sqrt(1 + p), subcritical Hopf at p = 0, fold of cycles at p = -1 (r = 1). Start on the
small branch at amplitude r0, p0 = -(2 r0^2 - r0^4), continue towards decreasing p.
"""
import numpy as np
import pytest

import conatus.expert as C
from conatus.bifurcation import CollocationMesh, PeriodicOrbitProblem, continue_orbits


def _curve(r0, max_points=60, k=1.0):
    p0 = -(2 * r0 ** 2 - r0 ** 4)
    cfg = C.ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=max_points)

    def rhs(X, P):
        x, y = X["x"] / k, X["y"] / k
        r2 = x * x + y * y
        f = P["p"] + 2 * r2 - r2 * r2
        return [k * (f * x - y), k * (x + f * y)]
    pb = PeriodicOrbitProblem(C.ir_system(C.ode_problem(["x", "y"], {"p": p0}, rhs), ["p"]), "p",
                              CollocationMesh.uniform(24, 4))
    tau = pb.mesh.times()
    U = np.zeros((tau.size, 2))
    U[:, 0], U[:, 1] = k * r0 * np.cos(2 * np.pi * tau), k * r0 * np.sin(2 * np.pi * tau)
    return continue_orbits(pb, np.concatenate([U.ravel(), [2 * np.pi, p0]]), cfg,
                           direction=np.concatenate([np.zeros(U.size), [0.0, -1.0]]),
                           bounds={"p": (-1.3, 0.3)})


@pytest.mark.parametrize("r0", [0.54, 1e-2, 1e-4, 1e-6])
def test_fold_of_cycles_reached_from_near_the_hopf(r0):
    cv = _curve(r0)
    lpc = [e for e in cv.events_of("lpc") if e.converged]
    assert len(lpc) == 1, (r0, len(cv.points), cv.stop_reason, [float(e.point.z[-1]) for e in cv.events_of("lpc")])
    assert abs(float(lpc[0].point.z[-1]) + 1.0) < 1e-6, float(lpc[0].point.z[-1])
    # 0.5.1: 24 to 31 points (raw units); running units: 24, 34, 44, 53 (log of 1/r0)
    assert len(cv.points) <= 60, len(cv.points)


def test_units_rule_declared():
    assert "never lowered" in "\n".join(_curve(0.54, max_points=3).notes)


@pytest.mark.parametrize("k", [1e-8, 1e6])
def test_running_units_are_scale_free(k):
    """The same start near the Hopf in state units k: the same points (curve in scaled variables)."""
    ref, cv = _curve(1e-4, k=1.0), _curve(1e-4, k=k)
    assert len(cv.points) == len(ref.points)
    pr = np.array([q.z[-1] for q in ref.points])
    pk = np.array([q.z[-1] for q in cv.points])
    assert np.abs(pr - pk).max() < 1e-6
    lpc = [e for e in cv.events_of("lpc") if e.converged]
    assert len(lpc) == 1 and abs(float(lpc[0].point.z[-1]) + 1.0) < 1e-6
