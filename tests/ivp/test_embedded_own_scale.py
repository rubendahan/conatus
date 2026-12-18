"""EmbeddedError measures every unknown given nonzero on its own scale.

On wip/r051 an unknown whose largest coefficient was below ROUNDING_LEVEL = 1e-13 of the largest
unknown was left out of the estimate: next to a decoupled scalar c = S cos x with S >= 3e12, the
Burgers velocity (max 0.27) was no longer judged, the steps grew 3-6x and its error reached 74-116x
tol, without a warning. Oracle: the Cole-Hopf closed form of u, which does not depend on c.
An unknown exactly zero in the first estimated state is still left out while it stays at
round-off level, and is named (warning and explain()); one that grows from zero is measured.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.expert import EmbeddedError
from conatus.errors import OptionError

NU, A0, A1 = 0.1, 1.0, 0.8


def _exact(x, t):
    E = A1 * np.exp(-NU * t)
    return 2 * NU * E * np.sin(x) / (A0 + E * np.cos(x))


def _run(c_eq, c0, tol=1e-6, T=2.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="burgers", nu=NU)
    m.scalar("u")
    m.scalar("c")
    m.equations("dt(u) - nu*dx(dx(u)) = -u*dx(u)", c_eq)
    sim = m.simulate(N=64, scheme="RK443", dt=1e-3)
    sim.initial(u=lambda x: _exact(x, 0.0), c=c0)
    e = EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < T and n < 5000:
            e.step()
            n += 1
    err = float(np.abs(sim.grid("u") - _exact(np.asarray(sim.coordinate("x")), sim.solver.t)).max())
    return n, err, e, [str(x.message) for x in w if "EmbeddedError" in str(x.message)]


def _cosine(S):
    return lambda x: S * np.cos(x)


def test_velocity_judged_whatever_the_spectator_scale():
    ref = None
    for S in (1.0, 1e12, 1e14):
        n, err, e, ws = _run("dt(c) - nu*dx(dx(c)) = 0", _cosine(S))
        # r051: S = 1e14 gave 14 steps and an error of 4.7e-5 for tol 1e-6
        assert err < 3e-6, (S, n, err)
        assert not e.skipped and not ws, (S, e.skipped, ws)
        ref = n if ref is None else ref
        assert abs(n - ref) <= 2, (S, n, ref)          # same steps: c is scale-invariant


def test_zero_unknown_skipped_and_named():
    n, err, e, ws = _run("dt(c) - nu*dx(dx(c)) = -u*dx(c)", lambda x: 0 * x)
    assert e.skipped == {"c"}
    assert len(ws) == 1 and "'c'" in ws[0]
    assert "left out so far: c" in e.explain()
    assert err < 3e-6, err


@pytest.mark.parametrize("tol", [1e-6])
def test_unknown_growing_from_zero_is_measured(tol):
    n, err, e, ws = _run("dt(c) - nu*dx(dx(c)) = u", lambda x: 0 * x, tol=tol)
    assert not e.skipped and not ws
    assert "none so far" in e.explain()


def _seed_case(seed):
    """Review item 7: u seeded at `seed` and fed only by the round-off of c*1.1 - c - 0.1*c
    (zero in exact arithmetic, ~1e-16 |c| in floats), beside c ~ 1."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="seed", nu=0.1)
    m.scalar("u")
    m.scalar("c")
    m.equations("dt(u) - nu*dx(dx(u)) - 0.05*u = c*1.1 - c - 0.1*c", "dt(c) - nu*dx(dx(c)) = 0")
    sim = m.simulate(N=64, scheme="RK443", dt=1e-2)
    ph = np.random.default_rng(0).uniform(0, 2 * np.pi, 4)
    sim.initial(u=lambda x: seed * sum(np.cos((k + 1) * x + ph[k]) for k in range(4)),
                c=lambda x: 1.0 + 0.5 * np.cos(x))
    return sim


def _seed_run(e, sim, t_end=2.0, nmax=3000):
    n = 0
    while sim.solver.t < t_end and n < nmax:
        e.step()
        n += 1
    return n


def test_seeded_unknown_with_a_declared_scale_runs():
    """A seed of 1e-14 with scales={'u': 1}: measured against 1, the run reaches t = 2 in a
    normal number of steps; without the declaration, a ConvergenceError (if any) names u and
    scales= (the size ratio cannot tell a seed from a genuine small unknown)."""
    from conatus.errors import ConvergenceError
    sim = _seed_case(1e-14)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9, scales={"u": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n = _seed_run(e, sim)
    assert sim.solver.t >= 2.0 and n < 400, (n, sim.solver.t, sim.solver.dt)
    assert "u=1" in e.explain()
    sim = _seed_case(1e-14)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9, dt_min=1e-6)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _seed_run(e, sim)
    except ConvergenceError as err:
        assert "'u'" in str(err) and "scales=" in str(err), str(err)
    with pytest.raises(OptionError):
        EmbeddedError(_seed_case(1e-14).solver, adapt=True, tol=1e-6, safety=0.9,
                      scales={"v": 1.0}).step()
