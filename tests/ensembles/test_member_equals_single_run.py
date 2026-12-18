"""Each ensemble member equals the single run of the same state and parameters, per scheme.

Health map 09/12 (row "Ensembles and batched runs": untested): the existing tests compare members
with single runs for KS (RK443, RK222, SBDF2, SBDF3) and one RB case with RK443. This file runs every
scheme the ensemble accepts, on a problem with algebraic rows (Rayleigh-Benard 2-D: continuity,
pressure gauge, tau rows, constant boundary rows), in the full space and in a reflection subspace,
for initial-condition and parameter ensembles.

Oracle: an ordinary ``IVPSolver`` built afresh for each member (public calls only: ``X`` set,
``run(n)``), which is a different code path (one vector, the solver's own F, products and solves)
from the batched step. ``rhs="loop"`` must give the same bits; ``rhs="batched"`` the same numbers to
rounding (relative bound below, a few hundred ulps after the stated number of steps).

A scheme the ensemble does not mirror (CN family) and a plan whose step projects its state
(curvilinear m = 0 real projection) must be refused, never stepped differently from a single run.
"""
import numpy as np
import pytest

from conatus.ensembles import Ensemble
from conatus.errors import OptionError, UnsupportedError
from conatus.timestep import IVPSolver
from ivp_cases import ks_1d, rayleigh_benard_2d

#: every scheme Ensemble accepts (SBDF family with both start-ups, IMEX Runge-Kutta)
SCHEMES = [("SBDF1", {}), ("SBDF2", dict(startup="lower_order")), ("SBDF2", dict(startup="rk443")),
           ("SBDF3", dict(startup="rk443")), ("SBDF4", dict(startup="lower_order")),
           ("SBDF4", dict(startup="rk443")),
           ("RK111", {}), ("RK222", {}), ("RK443", {}), ("RKSMR", {}), ("RKGFY", {})]
#: rounding bound of the batched F path (relative, after NSTEPS steps; measured < 1e-14)
BATCHED_REL = 1e-12
NSTEPS = 12


def _single(plan, scheme, dt, kw, X0, nsteps):
    s = IVPSolver(plan, scheme, dt, **kw)
    s.X = np.array(X0, dtype=s.system.dtype)
    s.run(nsteps)
    return np.array(s.X)


def _rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def _rb_states(plan, rng, B):
    """B states near the conduction profile (a perturbation of every unknown: the algebraic ones
    included, so that a step that skips their rows differs from one that does not)."""
    s = IVPSolver(plan, "RK443", 1e-3)
    base = np.array(s.X)
    return base + 1e-2 * rng.standard_normal((B, s.system.n))


@pytest.mark.parametrize("scheme,kw", SCHEMES, ids=[f"{s}-{k.get('startup', '')}" for s, k in SCHEMES])
@pytest.mark.parametrize("symmetric", [False, True], ids=["full", "x-reflection"])
def test_rb_member_equals_single_run(scheme, kw, symmetric, rng):
    plan, _ = rayleigh_benard_2d(8, 10, 3e3, symmetric=symmetric)
    dt = 2e-4
    X0 = _rb_states(plan, rng, 3)
    ref = np.array([_single(plan, scheme, dt, kw, x, NSTEPS) for x in X0])
    s = IVPSolver(plan, scheme, dt, **kw)
    loop = Ensemble(s, 3, rhs="loop")
    loop.set_states(X0)
    loop.run(NSTEPS)
    assert np.array_equal(loop.states(), ref), _rel(loop.states(), ref)
    bat = Ensemble(s, 3, rhs="batched")
    bat.set_states(X0)
    bat.run(NSTEPS)
    assert _rel(bat.states(), ref) < BATCHED_REL
    assert abs(bat.t - NSTEPS * dt) <= 1e-15


@pytest.mark.parametrize("scheme,kw", SCHEMES, ids=[f"{s}-{k.get('startup', '')}" for s, k in SCHEMES])
def test_rb_parameter_ensemble_member_equals_single_run(scheme, kw, rng):
    """Ra in the momentum RHS coupling (L here: Pr Ra T ez is on the left), Pr in L: every member
    with its own factors, against the single run with the same parameters."""
    pars = [(2e3, 1.0), (3e3, 1.0), (3e3, 0.7)]
    plans = [rayleigh_benard_2d(8, 10, Ra, Pr=Pr)[0] for Ra, Pr in pars]
    dt = 2e-4
    X0 = _rb_states(plans[0], rng, len(pars))
    ref = np.array([_single(p, scheme, dt, kw, x, NSTEPS) for p, x in zip(plans, X0, strict=True)])
    solvers = [IVPSolver(p, scheme, dt, **kw) for p in plans]
    for rhs, exact in (("loop", True), ("batched", False)):
        e = Ensemble.from_solvers(solvers, rhs=rhs)
        e.set_states(X0)
        e.run(NSTEPS)
        if exact:
            assert np.array_equal(e.states(), ref), _rel(e.states(), ref)
        else:
            assert _rel(e.states(), ref) < BATCHED_REL


@pytest.mark.parametrize("scheme,kw", SCHEMES, ids=[f"{s}-{k.get('startup', '')}" for s, k in SCHEMES])
def test_ks_member_equals_single_run(scheme, kw, rng):
    plan, _ = ks_1d(N=32, L=22.0)
    dt = 0.01
    s0 = IVPSolver(plan, scheme, dt, **kw)
    X0 = 0.3 * rng.standard_normal((4, s0.system.n))
    ref = np.array([_single(plan, scheme, dt, kw, x, 25) for x in X0])
    for rhs, exact in (("loop", True), ("batched", False)):
        e = Ensemble(s0, 4, rhs=rhs)
        e.set_states(X0)
        e.run(25)
        if exact:
            assert np.array_equal(e.states(), ref), _rel(e.states(), ref)
        else:
            assert _rel(e.states(), ref) < 1e-13


def test_second_run_continues_like_the_single_run(rng):
    """run(5); run(7) equals run(12) for a multistep scheme (the history carries over)."""
    plan, _ = rayleigh_benard_2d(8, 10, 3e3)
    X0 = _rb_states(plan, rng, 2)
    ref = np.array([_single(plan, "SBDF3", 2e-4, dict(startup="rk443"), x, 12) for x in X0])
    e = Ensemble(IVPSolver(plan, "SBDF3", 2e-4, startup="rk443"), 2, rhs="loop")
    e.set_states(X0)
    e.run(5)
    e.run(7)
    assert np.array_equal(e.states(), ref)


@pytest.mark.parametrize("scheme", ["CNAB1", "CNAB2", "MCNAB2", "CNLF2"])
def test_cn_family_refused(scheme):
    plan, _ = rayleigh_benard_2d(8, 10, 3e3)
    with pytest.raises(OptionError, match="CN multistep"):
        Ensemble(IVPSolver(plan, scheme, 2e-4), 2, rhs="loop")


def test_curvilinear_plan_refused_with_a_typed_error(rng):
    """The disk step projects the m = 0 coefficients onto real fields after each solve
    (IVPSolver._solve_state); the ensemble step does not. On 0.5.0 Ensemble raised a bare
    AttributeError from the batched system; it now refuses the plan (UnsupportedError)."""
    import conatus.expert as C
    from conatus.discretize import discretize
    pc = C.PolarCoordinates("phi", "r")
    phi, r = pc["phi"], pc["r"]
    br = C.DiskBasis(r, 10, 1.0, dealias=3 / 2)
    D = C.Domain(pc, [C.RealFourier(phi, 8, (0, 2 * np.pi), dealias=3 / 2), br])
    u, t = C.Field("u", D), C.Field("t", D.without(r))
    pb = C.IVP([u, t])
    pb.add_equation((C.dt(u) - 0.1 * C.lap(u) + C.lift(t, br, -1, lam=2), -u * u))
    pb.add_equation((C.interp(u, r, "right"), 0))
    s = C.IVPSolver(discretize(pb), "RK443", 1e-3)
    for rhs in ("loop", "batched"):
        with pytest.raises(UnsupportedError, match="curvilinear"):
            Ensemble(s, 2, rhs=rhs)
