"""Lot (confirmed by r051b2): an orbit branch past a fold of cycles collapsed onto the
equilibrium and kept "converged" points; the collapse guard and the polish contraction test.

Oracle independent of Conatus: the planar system

    x' = e (q x - y),  y' = e (q y + x),  w' = -e w,   q = p + 2 r2 - r2^2,  r2 = (x^2 + y^2) / k^2,

whose periodic orbits are the circles q = 0, r2 = 1 +- sqrt(1 + p) (closed form): a fold of cycles at
p = -1 (r2 = 1), a subcritical Hopf point at p = 0 (r2 -> 0 on the lower branch), no orbit for p < -1,
period 2 pi / e. ``k`` is the unit of the state ('s orbits_units case: k = 1e-8).
"""
import numpy as np
import pytest

import conatus.bifurcation.orbits as O
from conatus.bifurcation import CollocationMesh, PeriodicOrbitProblem, continue_orbits, ir_system, ode_problem
from conatus.bifurcation.driver import ArclengthDriver
from conatus.continuation import ContinuationSettings
from conatus.tolerances import DECLARED


def _problem(k, e=1.0, p0=-0.75):
    def rhs(X, P):
        x, y = X["x"], X["y"]
        r2 = (x * x + y * y) / (k * k)
        q = P["p"] + 2 * r2 - r2 * r2
        return [e * (q * x - y), e * (q * y + x), -e * X["w"]]
    system = ir_system(ode_problem(["x", "y", "w"], {"p": p0}, rhs, "fold of cycles"), ["p"])
    return PeriodicOrbitProblem(system, "p", CollocationMesh.uniform(24, 4))


def _circle(pb, r, k, T, p):
    t = 2 * np.pi * pb.mesh.times()
    U = np.column_stack([r * k * np.cos(t), r * k * np.sin(t), 0 * t])
    return np.r_[U.ravel(), T, p]


def _r2(pb, pt, k):
    U = pb.split(pt.z)[0]
    return float(np.mean(U[:, 0] ** 2 + U[:, 1] ** 2)) / k ** 2


def _on_branch(pb, cv, k):
    """Every point is a circle of the closed form, r2 = 1 +- sqrt(1 + p), with p >= -1."""
    for pt in cv.points:
        p, r2 = pt.z[-1], _r2(pb, pt, k)
        assert p >= -1 - 1e-9, (p, r2)
        # q = 0 read as p = r2^2 - 2 r2 (well conditioned at the fold, unlike r2 = 1 +- sqrt(1 + p))
        assert abs(p - (r2 * r2 - 2 * r2)) <= 1e-8 * max(1.0, r2 * r2), (p, r2)
        assert abs(pt.z[-2] - 2 * np.pi) <= 1e-6


def _settings(**kw):
    base = dict(ds=0.05, ds_min=1e-8, ds_max=0.1, tolerance=1e-11, max_points=20,
                crossing_tol=1e-10, dp_fd=None)
    base.update(kw)
    return ContinuationSettings(**base)


@pytest.mark.parametrize("k", [1e-8, 1e-12, 1e6])
def test_orbits_units_pass_the_fold(k):
    """k = 1e-8: past the fold, wip/r051 kept 15 points at r2 = 0 "converged" down to p = -2.01
    (|mu_triv - 1| = 1); after the collapsed correction was refused but the curve stopped
    at the fold (arclength norm in raw state units: the state, 1e-8, was invisible beside p, so the
    step could not turn). Lot weighs each variable in its own units: the curve turns the fold
    onto the lower branch as at k = 1 (closed form on both sides), at every state unit."""
    pb = _problem(k)
    cv = continue_orbits(pb, _circle(pb, np.sqrt(1.5), k, 2 * np.pi, -0.75), _settings(),
                         direction=np.r_[np.zeros(pb.nu), 0.0, -1.0], bounds={"p": (-2.0, -0.3)})
    _on_branch(pb, cv, k)
    assert all(pt.data["trivial_error"] < 1e-6 for pt in cv.points)
    r2 = [_r2(pb, pt, k) for pt in cv.points]
    assert max(r2) > 1.2 and min(r2) < 0.5, (r2, cv.stop_reason)     # both sides of the fold
    assert any(e.kind == "lpc" and abs(e.point.z[-1] + 1) < 1e-6 for e in cv.events), cv.explain()
    assert not cv.stop_reason.startswith(("ds < ds_min", O.COLLAPSED, O.NOT_AN_ORBIT)), cv.stop_reason
    assert not [e for e in cv.events if e.converged and e.point.z[-1] < -1 - 1e-9]
    assert "own units" in cv.explain()


def test_stop_reason_names_the_refusal_status():
    """ArclengthDriver(accept=): a refused corrected point is a corrector failure (step halved);
    when every step down to ds_min is refused, the stop reason starts with the typed status and no
    refused point is on the curve. Unit circle from (1, 0); points with y > 0.25 are refused."""
    cfg = ContinuationSettings(ds=0.1, ds_min=1e-3, ds_max=0.1, tolerance=1e-10, max_points=50,
                               dp_fd=None)
    tag = O.COLLAPSED
    drv = ArclengthDriver(lambda z: np.array([z[0] ** 2 + z[1] ** 2 - 1.0]),
                          lambda z: np.array([[2 * z[0], 2 * z[1]]]), cfg,
                          accept=lambda pt: (tag, f"{tag}: y = {pt.z[1]:.3f}") if pt.z[1] > 0.25 else None)
    cv = drv.run(np.array([1.0, 0.0]), np.array([0.0, 1.0]), kind="circle", names={"y": 1})
    assert cv.stop_reason.startswith(tag), cv.stop_reason
    assert all(abs(q.z @ q.z - 1) <= 1e-9 and q.z[1] <= 0.25 for q in cv.points)
    assert cv.points[-1].z[1] > 0.25 - 3e-3                  # stopped within 2 ds_min of the refusal
    assert any(w.startswith(tag) for _, w in cv.refused)
    assert "acceptance check" in drv.explain()


def test_reference_units_pass_the_fold():
    """Nearby control, k = 1: the curve turns at the fold onto the lower branch (closed form) and
    leaves through its bound; the guard refuses nothing."""
    k = 1.0
    pb = _problem(k)
    cv = continue_orbits(pb, _circle(pb, np.sqrt(1.5), k, 2 * np.pi, -0.75), _settings(),
                         direction=np.r_[np.zeros(pb.nu), 0.0, -1.0], bounds={"p": (-2.0, -0.3)})
    _on_branch(pb, cv, k)
    assert min(_r2(pb, pt, k) for pt in cv.points) < 0.5           # the lower branch was reached
    assert not cv.stop_reason.startswith((O.COLLAPSED, O.NOT_AN_ORBIT))
    assert not any(why.startswith((O.COLLAPSED, O.NOT_AN_ORBIT)) for _, why in cv.refused)


@pytest.mark.parametrize("k", [1.0, 1e-6])
def test_hopf_born_branch_of_small_amplitude_is_not_stopped(k):
    """The lower branch near the Hopf point p = 0: amplitude sqrt(r2) ~ 7e-3 of the unit at the start
    (p = -1e-4), and the branch is followed towards the Hopf point down to amplitude ~ 0.03 of the
    largest met. The guard is relative to the branch's own amplitude: the curve is not stopped."""
    for p0, direction, bnd in ((-1e-4, -1.0, (-0.2, 0.0)), (-0.04, 1.0, (-0.5, -1e-3))):
        pb = _problem(k, p0=p0)
        r = np.sqrt(1 - np.sqrt(1 + p0))
        cv = continue_orbits(pb, _circle(pb, r, k, 2 * np.pi, p0),
                             _settings(ds=0.005, ds_max=0.02, max_points=100),
                             direction=np.r_[np.zeros(pb.nu), 0.0, direction], bounds={"p": bnd})
        _on_branch(pb, cv, k)
        assert len(cv.points) > 3
        # not stopped: the curve reaches its far end (a step predicted past the Hopf point, where
        # no orbit exists, may be refused and halved: that is the guard at work)
        assert cv.stop_reason.startswith(("p = ", "max_points")), cv.stop_reason
        far = cv.column("p").min() if direction < 0 else cv.column("p").max()
        assert (far < -0.1) if direction < 0 else (far > -0.01), far
        for _, why in cv.refused:
            assert not why.startswith(O.NOT_AN_ORBIT), why


@pytest.mark.parametrize("k", [1e-12, 1.0, 1e12])
def test_guard_is_relative_and_scale_free(k):
    """D7: the amplitude is measured in the state's own units and against the curve's own
    amplitude, so the verdicts are the same at every state unit."""
    pb = _problem(k)
    z0 = _circle(pb, 1.0, k, 2 * np.pi, -0.75)
    g = O._CollapseGuard(pb, z0, 0.1)
    ok = {"multipliers": np.array([1 + 1e-12, 0.002, 0.001]), "trivial_error": 1e-12}
    assert g.check(pb, z0, ok) is None
    # small but genuine: 1e-4 of the curve's amplitude
    assert g.check(pb, _circle(pb, 1e-4, k, 2 * np.pi, -0.75), ok) is None
    # a constant state (the equilibrium; mean kept): collapsed, whatever the multipliers say
    zc = _circle(pb, 0.0, k, 2 * np.pi, -1.01)
    zc[:pb.nu].reshape(-1, 3)[:, 2] = 0.3 * k
    out = g.check(pb, zc, ok)
    assert out is not None and out[0] == O.COLLAPSED and out[1].startswith(O.COLLAPSED)
    # amplitude 1e-9 of the curve's: collapsed (below ORBIT_COLLAPSE_REL = 1e-6)
    assert g.check(pb, _circle(pb, 1e-9, k, 2 * np.pi, -0.75), ok)[0] == O.COLLAPSED


def test_lost_trivial_multiplier_is_not_an_orbit():
    pb = _problem(1.0)
    z0 = _circle(pb, 1.0, 1.0, 2 * np.pi, -0.75)
    g = O._CollapseGuard(pb, z0, 0.1)
    lost = {"multipliers": np.array([0.0017, 0.0017, 0.002]), "trivial_error": 0.998}
    out = g.check(pb, z0, lost)
    assert out is not None and out[0] == O.NOT_AN_ORBIT
    # a multiplier error explained by rounding (|mu|max = 1e17: eps |mu|max ~ 10) is not judged
    rounding = {"multipliers": np.array([1e17, 2.0, 1e-3]), "trivial_error": 0.999}
    assert g.check(pb, z0, rounding) is None


def test_polish_step_must_contract():
    """A polish step longer than the previous Newton step is refused (Newton not contracting),
    whatever the residual drop. Unit circle x^2 + y^2 = 1, residual in closed form."""
    cfg = ContinuationSettings(ds=0.1, ds_min=1e-8, ds_max=0.1, tolerance=1e-6, max_points=3,
                               dp_fd=None)
    drv = ArclengthDriver(lambda z: np.array([z[0] ** 2 + z[1] ** 2 - 1.0]),
                          lambda z: np.array([[2 * z[0], 2 * z[1]]]), cfg, polish=2)
    z_pred, t = np.array([1.01, 0.1]), np.array([0.0, 1.0])
    z = np.array([np.sqrt(1 - 0.01) + 1e-7, 0.1])      # residual 2e-7: meets the tolerance
    h = np.array([z @ z - 1.0])
    N = float(np.sum(t * (z - z_pred)))
    rel = drv._rel(h, z)
    z_taken, rel_taken = drv._polish(z, z_pred, t, np.ones(2), h, N, rel, np.inf)
    assert abs(z_taken @ z_taken - 1) <= 1e-14 and rel_taken < rel
    z_kept, rel_kept = drv._polish(z, z_pred, t, np.ones(2), h, N, rel, 1e-9)   # step ~ 1e-7 > 1e-9
    assert np.array_equal(z_kept, z) and rel_kept == rel
    assert "shorter than the previous Newton step" in drv.explain()


def test_constants_declared():
    assert DECLARED["conatus.bifurcation.orbits.ORBIT_COLLAPSE_REL"].value == O.ORBIT_COLLAPSE_REL
    assert DECLARED["conatus.bifurcation.orbits.TRIVIAL_LOST"].value == O.TRIVIAL_LOST
