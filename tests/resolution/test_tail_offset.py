"""Every spectral-tail statement was relative to the largest coefficient, the
mean included, so a constant offset turned an unresolved field into a resolved one (LBVP
statement, run-time check, initial-data check, ``resolution_report``).

Oracle (closed form): nu u'' - u = 1 - U0, u = U0 at z = 0, 1 has u = U0 - 1 + cosh((z - 1/2) /
sqrt(nu)) / cosh(1 / (2 sqrt(nu))): layers of width 1e-5 at nu = 1e-10, which N = 32 cannot hold
(error 0.995 of the layer jump inside the domain, whatever U0). The statement must not change
when a constant is added to the unknown and to its boundary values. Control: a resolved field
(u = U0 + sin(pi z)) stays resolved at every offset."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.ir.tails import envelope_tail, mode_envelope

OFFSETS = (0.0, 1.0, 1e2, 1e4, 1e6, 1e8, 1e10)


def _layer(U0):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="layer", nu=1e-10, U0=U0)
    m.scalar("u")
    m.equations("nu*dz(dz(u)) - u = 1 - U0")
    m.at("walls", u=U0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(N=32)
    return sol, [str(x.message) for x in w]


@pytest.mark.parametrize("U0", OFFSETS)
def test_lbvp_layer_is_under_resolved_at_every_offset(U0):
    sol, msgs = _layer(U0)
    z = np.asarray(sol.coordinate("z")).ravel()
    u = np.asarray(sol.grid("u")).ravel()
    inner = (z > 0.05) & (z < 0.95)
    assert np.max(np.abs(u[inner] - (U0 - 1))) > 0.5          # the oracle: the grid misses it
    text = sol.explain()
    assert "UNDER-RESOLVED" in text, text[:600]
    assert any("under-resolved" in m.lower() for m in msgs), msgs


def _front(T0, N=32, check=True):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="front", kappa=1e-6)
    m.scalar("T")
    m.equations("dt(T) = kappa*dz(dz(T))")
    m.at("bottom", T=T0 + float(np.tanh(-50.0)))
    m.at("top", T=T0 + float(np.tanh(50.0)))
    sim = m.simulate(N=N, scheme="SBDF2", dt=1e-3)
    sim.initial(T=lambda z: T0 + np.tanh((z - 0.5) / 0.01), check=check)
    return sim


@pytest.mark.parametrize("T0", (0.0, 3e2, 1e4, 1e7, 1e10))
def test_initial_data_check_ignores_the_offset(T0):
    # tail of tanh((z - 1/2)/0.01) beyond N = 32 is of order 1e-2 of its variation: refused
    with pytest.raises(cn.errors.ResolutionError):
        _front(T0)


@pytest.mark.parametrize("T0", (0.0, 3e2, 1e4, 1e7))
def test_run_time_check_and_report_ignore_the_offset(T0):
    sim = _front(T0, check=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim.run(steps=20)
    assert any(issubclass(x.category, cn.errors.UnderResolvedWarning) for x in w), \
        [str(x.message) for x in w]
    rep = cn.resolution.resolution_report(sim.plan, sim.solver)
    assert rep.entries[0].verdict == "under-resolved" and not rep.ok


@pytest.mark.parametrize("U0", OFFSETS)
def test_control_resolved_field_stays_resolved(U0):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="smooth", U0=U0)
    m.scalar("u")
    m.given(f=lambda z: -np.pi ** 2 * np.sin(np.pi * z))
    m.equations("dz(dz(u)) = f")
    m.at("walls", u=U0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(N=32)
    assert np.allclose(np.asarray(sol.grid("u")).ravel() - U0,
                       np.sin(np.pi * np.asarray(sol.coordinate("z")).ravel()), atol=1e-9 * max(1, U0))
    assert "UNDER-RESOLVED" not in sol.explain()
    assert not [x for x in w if "under-resolved" in str(x.message).lower()]


def test_envelope_tail_is_offset_invariant_and_zero_for_a_constant():
    # the tail is reported as measured (offset-invariant); the rounding of the mean, 4 eps |c0|,
    # decides only whether it can be judged (conatus.ir.tails.judge_tails)
    from conatus.ir.tails import judge_envelope
    c = np.exp(-0.8 * np.arange(32.0))
    mnum = np.arange(32)
    base = envelope_tail(mode_envelope(c, mnum, 32))
    for off in (1e3, 1e9):
        d = c.copy()
        d[0] += off
        E = mode_envelope(d, mnum, 32)
        assert envelope_tail(E) == pytest.approx(base, rel=1e-12)
        assert judge_envelope(E, 1e-3).judged           # 4 eps 1e9 / 0.45 = 2e-6: judged
    flat = np.zeros(32)
    flat[0] = 5.0
    assert envelope_tail(mode_envelope(flat, mnum, 32)) == 0.0   # a constant: nothing to judge
    flat[1:] = 1e-18          # a variation below the rounding of the mean: cannot be judged
    assert not judge_envelope(mode_envelope(flat, mnum, 32), 1e-3).judged
