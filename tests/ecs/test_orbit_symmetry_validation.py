"""Orbit finders validate the symmetries they use (GP2, GP6, GP7 of the external review of 0.5.0).

Oracles are analytic. System A: r' = r(1 - r^2), theta' = 1 (u, v uniform in x, diffusion
inactive), w' = q f; the limit cycle r = 1 has period 2 pi. Under the declared w -> -w the
fixed subspace is w = 0, kept by the flow only when q = 0. System B: theta' = 1 + e cos(theta) on
r = 1, period 2 pi / sqrt(1 - e^2); R u = -u maps theta to theta + pi, a symmetry only at e = 0.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.ecs import NewtonKrylovHookstep, find_relative_periodic_orbit
from conatus.ecs.shooting import ShootingRPO
from conatus.ecs.subspace import DiagonalSymmetry, DiagonalSymmetryGroup
from conatus.errors import ExperimentalWarning, NewtonNotConverged, SymmetryError


def _system_a(rhs_w: str):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)))
    for name in ("u", "v", "w"):
        m.scalar(name)
    m.equations("dt(u)-dx(dx(u))=-v+u*(1-u*u-v*v)", "dt(v)-dx(dx(v))=u+v*(1-u*u-v*v)",
                f"dt(w)={rhs_w}")
    sim = m.simulate(N=8, scheme="RK443", dt=0.01)
    sim.initial(u=1, v=0, w=0)
    return sim.solver


def _shooting(rhs_w: str):
    s = _system_a(rhs_w)
    g = DiagonalSymmetryGroup(s, [DiagonalSymmetry("flip_w", {}, {"u": 1, "v": 1, "w": -1})])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        return s, ShootingRPO(s, g, shifts=[], nsteps=120, dT_rel=1e-5, cache_stages=True)


NEWTON = dict(tol=1e-10, max_iterations=20)


def test_invalid_declared_symmetry_refused():
    """GP2: w' = 1 leaves w = 0; earlier versions returned 'converged' with a full closure 6.28."""
    with pytest.raises(SymmetryError, match="leaves the fixed subspace|does not commute"):
        _shooting("1")
    with pytest.raises(SymmetryError):          # a weak breaking term, 1e-6, is still seen
        _shooting("1e-6")


def test_valid_symmetry_converges_with_both_residuals():
    """Control: q = 0, the orbit r = 1, T = 2 pi; projected and full residuals both tiny."""
    s, p = _shooting("0")
    z = p.solve(s.X.copy(), 2 * np.pi + 0.05, {}, NewtonKrylovHookstep(**NEWTON))
    assert z.status == "converged" and z.kind == "relative_periodic_orbit"
    assert abs(z.T - 2 * np.pi) < 1e-4                    # RK443 phase error of the discrete map
    assert z.residual < 1e-9 and z.residual_full < 1e-9
    full = np.linalg.norm(p.phi(z.X, z.T) - z.X)          # independent closure
    assert full < 1e-8


def test_full_closure_gate_after_newton():
    """w' = v^8 is invisible on the probes (amplitude 1e-3, and one step from v = 0 adds
    dt^9 / 9) but drifts w by 2 pi x 35/128 = 1.72 over the orbit: the full-closure check refuses."""
    s, p = _shooting("v*v*v*v*v*v*v*v")
    with pytest.raises(NewtonNotConverged, match="full closure"):
        p.solve(s.X.copy(), 2 * np.pi, {}, NewtonKrylovHookstep(**NEWTON))


def test_candidate_is_unverified():
    """GP7: result() of an unsolved candidate (T = 1 on the unit circle) is not an orbit."""
    s, p = _shooting("0")
    c = p.result(s.X.copy(), 1.0, {})
    assert c.status == "unverified" and c.kind == "candidate" and c.newton is None
    # oracle: |e^{i} - 1| = 2 sin(1/2) on the field entries of (u, v)
    assert abs(c.residual - 2 * np.sin(0.5)) < 1e-6
    assert "UNVERIFIED" in c.explain()


def _system_b(e: float):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), e=e)
    for name in ("z", "u", "v"):
        m.scalar(name)
    m.equations("dt(z)=0", "dt(u)-dx(dx(u))=-v*(1+e*u)+u*(1-u*u-v*v)",
                "dt(v)-dx(dx(v))=u*(1+e*u)+v*(1-u*u-v*v)")
    sim = m.simulate(N=8, scheme="RK443", dt=0.01)
    sim.initial(z=0, u=1, v=0)
    return sim


@pytest.mark.parametrize("e, repeated", [(0.0, True), (0.3, False), (1e-6, False)])
def test_primitive_period_reflection_only_when_validated(e, repeated):
    """GP6: at e != 0 the half-period return through R = -I is no symmetry (half-map tangential
    multiplier (1 - e)/(1 + e)); at e = 0 R is one and the orbit is two laps of R tau Phi_{T/2}."""
    sim = _system_b(e)
    T = 2 * np.pi / np.sqrt(1 - e * e)
    sol = find_relative_periodic_orbit(sim, sim.solver.X.copy(), T, 0.0,
                                       NewtonKrylovHookstep(tol=1e-8, max_iterations=20),
                                       steps=3840, reflect=False)
    assert (sol.status == "repeated") is repeated
    assert sol.params.get("primitive_reflect", False) is repeated
    if not repeated:
        assert any("not a symmetry" in n for n in sol.notes)
        assert not any("powers" in n for n in sol.notes)
