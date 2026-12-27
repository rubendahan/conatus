"""Offsets are not scales: EmbeddedError and the start rule with an unknown carrying a constant
(-F3 for the scales of uniform unknowns, review r052j_adv).

F1. EmbeddedError measured an unknown whose variation was below 1e-8 of its largest coefficient
against that whole size, offset included: u = U0 + amp A(t) cos x with U0 / amp >= 1e8 (300 K with a
microkelvin fluctuation, or 1e9 + O(1)) took 12 steps of RK443 to t = 4 for tol = 1e-6, error of A
0.57, no warning (0.5.0 and 0.5.1). Oracle: the closed form of A' = -nu A + cos(w t).
F2. The start rule judged a wall residual against the wall value: T = T0 at the walls, data T0 +
cos(pi x), passed as consistent for T0 >= 1e10 (no InitialDataWarning, no damped start, CNAB2 error
x700). Oracle: the exact sine series of the heat equation.
F3. The row of t0 of an output held psi = 0 for an algebraic unknown that explain() said was
computed at t0. Oracle: the closed form of psi'' = -w.
Each with a second unknown of unit 1e-12 beside the offset one, and offsets from 1e6 to 1e12.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InitialDataWarning
from conatus.expert import EmbeddedError

NU, W, T_END = 0.1, 3.0, 4.0
EPS = np.finfo(float).eps


def _A(t):
    return np.exp(-NU * t) + (NU * np.cos(W * t) + W * np.sin(W * t)
                              - NU * np.exp(-NU * t)) / (NU ** 2 + W ** 2)


def _forced(U0, amp, tol=1e-6, unit=1e-12):
    """u = U0 + amp A(t) cos x and v = unit exp(-nu t) sin x (a second unknown of another unit,
    slower: it does not set the steps, so u's own estimate must)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="forced", nu=NU, amp=amp, w=W, unit=unit)
    m.scalar("u")
    m.scalar("v")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - nu*dx(dx(u)) = amp*f*cos(w*t)", "dt(v) - nu*dx(dx(v)) = 0")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=lambda x: U0 + amp * np.cos(x), v=lambda x: unit * np.sin(x))
    e = EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < T_END and n < 20000:
            e.step()
            n += 1
    x = np.ravel(sim.coordinate("x"))
    a = float(((np.asarray(sim.grid("u")) - U0) * np.cos(x)).mean() * 2) / amp
    b = float((np.asarray(sim.grid("v")) * np.sin(x)).mean() * 2) / unit
    return n, abs(a - _A(sim.solver.t)), abs(b - np.exp(-NU * sim.solver.t)), e, [str(m.message) for m in w if "EmbeddedError" in str(m.message)]


def test_offset_does_not_hide_the_error():
    n0, ea0, eb0, _e0, w0 = _forced(0.0, 1.0)
    assert ea0 < 3e-6 and eb0 < 3e-6 and not w0, (n0, ea0, eb0, w0)
    for U0 in (1e6, 1e8, 1e10, 1e12):
        n, ea, eb, e, ws = _forced(U0, 1.0)
        # the oracle reads A on the grid, where U0 rounds to eps U0: the accuracy it can see
        floor = 4 * EPS * U0 / 2
        assert ea <= 10 * max(1e-6, floor), (U0, n, ea, floor)   # 0.5.1: 0.57 from U0 = 1e9
        assert eb < 3e-6, (U0, n, eb)                            # the unit-1e-12 unknown
        assert np.isfinite(e.last) and e.last > 0, (U0, e.last)  # 0.00e+00
        if U0 == 1e12:      # 4 eps U0 / variation 4.4e-4 above tol for the whole run: said
            assert "u" in e.floored, (U0, n, ws)
        if "u" in e.floored:
            # tol out of reach where the variation is below U0's rounding over tol (main's rule,
            # r052j3): said once, and the error within a few times the accuracy stated
            assert len(ws) == 1 and ea <= 10 * max(1e-6, e.floored["u"]), (U0, n, ea, e.floored, ws)
        else:
            assert abs(n - n0) <= 0.05 * n0 + 2, (U0, n, n0)     # same steps as without U0


def test_kelvin_with_microkelvin_fluctuation():
    """300 K with a fluctuation of 1e-6 K, mean at rest: the fluctuation is measured on its own
    variation (the split of the difference keeps the rounding of 300 K in its uniform
    part, so tol 1e-6 is met, where warned at its floor 3.3e-6)."""
    # (a warning is allowed only as the one of main's rule, r052j3: the variation passing near
    # zero, where 300 K's rounding is above tol x the variation, with its stated accuracy)
    n, ea, _eb, e, ws = _forced(300.0, 1e-6)
    assert ea < 1e-5 and (not ws or (len(ws) == 1 and "u" in e.floored)), (n, ea, ws)   # 0.5.1: 0.57
    n, ea, _eb, e, ws = _forced(300.0, 1e-6, tol=1e-4)
    assert ea < 3e-4 and (not ws or (len(ws) == 1 and "u" in e.floored)), (n, ea, ws)


def test_spatially_constant_unknown_judged_on_its_size():
    """u(t) = 300 + sin(3t)/3, uniform at t0: its scale is its size 300 (decision r052j2 on
    review r052j_adv R1: the change of a step as the scale stalled at turning points). Its
    error is then tol x 300 per step, as up to 0.5.1; scales= cannot lower it, a variable
    without the constant (u - 300) can. The offset hides that error from tol: said once."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="clock", w=W)
    m.scalar("u")
    m.equations("dt(u) = cos(w*t)")
    sim = m.simulate(N=8, scheme="RK443", dt=1e-2)
    sim.initial(u=300.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < 2.0:
            e.step()
            n += 1
    ws = [str(x.message) for x in w if "EmbeddedError" in str(x.message)]
    assert len(ws) == 1 and "spatial mean of unknown 'u' is not held to tol" in ws[0], ws
    err = float(np.abs(np.asarray(sim.grid("u")) - 300 - np.sin(W * sim.solver.t) / W).max())
    assert err < 300 * 1e-5 and n < 200 and e.rejected <= 10, (err, n, e.rejected)
    assert not e.unjudged


def test_constant_unknown_never_rejects():
    """c = 300 exactly, left alone by the equations (but for the rounding of -u dx(c)): judged
    on its size (uniform at t0), never a rejection (review r051 R8)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="burgers", nu=0.1)
    m.scalar("u")
    m.scalar("c")
    m.equations("dt(u) - nu*dx(dx(u)) = -u*dx(u)", "dt(c) - nu*dx(dx(c)) = -u*dx(c)")
    for c0 in (300.0, 1e6):
        sim = m.simulate(N=32, scheme="RK443", dt=1e-3)
        sim.initial(u=lambda x: 0.1 * np.sin(x), c=c0)
        e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
        for _ in range(50):
            e.step()
        assert e.rejected == 0 and e._limit[0] == "u", (c0, e.rejected, e._limit)


def test_first_adaptive_step_from_zero_still_bounded():
    """audit021 n16 / F705: u = t from 0 (constant in x) takes its first step at dt_max."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)))
    m.scalar("u")
    m.equations("dt(u) = 1")
    s = m.simulate(8, scheme="RK443", dt=1.0)
    s.initial(u=0.)
    EmbeddedError(s.solver, adapt=True, tol=1e-8, safety=.9, dt_min=.01, dt_max=.1).step()
    assert s.t == pytest.approx(0.1)


# ------------------------------------------------------------------------- F2: start rule
def _shifted(T0, f):
    """x -> T0 + f(pi x) (T0 bound now, not at the call)."""
    return lambda x: T0 + f(np.pi * x)


def _series(x, t):
    n = np.arange(2, 20000, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-0.5 * n ** 2 * np.pi ** 2 * t)
            * np.sin(n * np.pi * x[None, :])).sum(0)


def _heat(T0, data, scheme="CNAB2", dt=1.25e-3, unit=None):
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=0.5)
    m.scalar("T")
    eqs = ["dt(T) - kappa*lap(T) = 0"]
    if unit is not None:
        m.scalar("S")
        eqs.append("dt(S) - kappa*lap(S) = 0")
    m.equations(*eqs)
    if unit is not None:
        m.at("walls", T=T0, S=0)
    else:
        m.at("walls", T=T0)
    s = m.simulate(N=32, scheme=scheme, dt=dt)
    init = {"T": data}
    if unit is not None:
        init["S"] = lambda x: unit * np.sin(np.pi * x)
    s.initial(**init)
    return s


@pytest.mark.parametrize("scheme", ["CNAB2", "RKGFY"])
def test_offset_wall_violation_is_seen(scheme):
    def run(T0):
        s = _heat(T0, _shifted(T0, np.cos), scheme)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s.run(steps=80)
        n = sum(issubclass(x.category, InitialDataWarning) for x in w)
        e = float(np.abs(np.asarray(s.grid("T")) - T0 - _series(np.ravel(s.coordinate("x")), s.t)).max())
        return n, e, "violates" in s.explain()
    n0, e0, v0 = run(0.0)
    assert n0 == 1 and v0 and e0 < 3e-5, (n0, e0)
    for T0 in (1e6, 1e10, 1e12):
        n, e, v = run(T0)
        assert n == 1 and v, (T0, n, v)                 # 0.5.1: silent from T0 = 1e10
        if T0 <= 1e10:                                  # 0.5.1 at 1e10: 3e-3 (x700 rounding)
            assert e <= 2 * e0 + 100 * EPS * T0, (T0, e, e0)


def test_offset_consistent_data_not_warned_beside_a_small_unknown():
    """No InitialDataWarning at initial() (the tail check of the data, whose offset rounding
    read as an unresolved tail from 1e10 and was refused from 1e14) nor at the start."""
    for T0 in (0.0, 1e6, 1e10, 1e12, 1e14):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s = _heat(T0, _shifted(T0, np.sin), unit=1e-12)
            s.run(steps=2)
        assert not [x for x in w if issubclass(x.category, InitialDataWarning)], (T0, [str(x.message) for x in w])
    # the unit-1e-12 unknown violating its walls is still seen beside T0 = 1e12 (review r051 R2)
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=0.5)
    m.scalar("T")
    m.scalar("S")
    m.equations("dt(T) - kappa*lap(T) = 0", "dt(S) - kappa*lap(S) = 0")
    m.at("walls", T=1e12, S=0)
    s = m.simulate(N=32, scheme="CNAB2", dt=1e-3)
    s.initial(T=lambda x: 1e12 + np.sin(np.pi * x), S=lambda x: 1e-12 * np.cos(np.pi * x))
    with pytest.warns(InitialDataWarning):
        s.run(steps=1)


def _dae(T0, data, rhs="dx(T)", N=32):
    """T with an offset and an algebraic unknown psi'' + rhs = 0 (psi not given)."""
    m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="dae")
    m.scalar("T")
    m.scalar("psi")
    m.equations("dt(T) - dx(dx(T)) = 0", f"dx(dx(psi)) + {rhs} = 0")
    m.at("walls", T=T0, psi=0)
    s = m.simulate(N=N, scheme="CNAB2", dt=1e-3)
    s.initial(T=data)
    return s


def test_offset_correction_judged_without_the_offset():
    """The sibling path (algebraic unknown present): the correction of T on T = T0 + cos(pi x) was
    compared with 1e-10 of T0, so from T0 ~ 1e10 the data passed as consistent (only psi filled)."""
    for T0 in (0.0, 1e10, 1e12):
        s = _dae(T0, _shifted(T0, np.cos))
        with pytest.warns(InitialDataWarning):
            s.run(steps=1)
        assert "violates" in s.explain(), T0


def test_constant_offset_unknown_fills_psi():
    """T = 300 (or 1e10) everywhere with walls at that value: consistent, psi computed, no
    warning (the floor at the offset's rounding, not at 1e-10 of the variation 0)."""
    from conatus.timestep import algebraic
    for T0 in (300.0, 1e10):
        s = _dae(T0, T0, rhs="T")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            algebraic.start(s.solver)
        assert not [x for x in w if issubclass(x.category, InitialDataWarning)], T0
        assert "computed at t0" in s.solver._start_note, s.solver._start_note
        x = np.ravel(s.coordinate("x"))
        psi = np.ravel(np.asarray(s.grid("psi")))
        assert np.abs(psi - T0 * x * (1 - x) / 2).max() < 1e-10 * T0


# ------------------------------------------------------------------------- F3: row of t0
@pytest.mark.parametrize("T0", [0.0, 1e4])
def test_t0_output_row_holds_the_computed_algebraic_unknown(tmp_path, T0):
    """T = T0 + sin(pi x) (consistent), psi'' + dx(T) = 0, psi = 0 at the walls: psi =
    (cos(pi x) - 1 + 2 x) / pi at t0, written in the row of t0 (0.5.1: psi = 0 there)."""
    s = _dae(T0, _shifted(T0, np.sin))
    f = tmp_path / "dae.h5"
    out = s.output(str(f), ["psi"], every=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", InitialDataWarning)
        s.run(steps=2)
    psi = np.asarray(cn.io.read(str(f)).tasks["psi"])
    x = np.ravel(s.coordinate("x"))
    exact = (np.cos(np.pi * x) - 1 + 2 * x) / np.pi
    assert np.abs(np.ravel(psi[0]) - exact).max() < 1e-9 + 1e3 * EPS * T0
    assert "computed at t0" in s.solver.explain()
    assert "were computed at t0 by the start rule" in out.explain()


def test_gauge_row_of_zero_mean_data_is_not_its_own_scale():
    """d03b-O1: integ(psi) = 0 with data of exactly zero mean; the row's only term is the mean
    coefficient, itself rounding (4.8e-16), so the row's scale was its rounding and the start
    warned 'violates the algebraic rows (relative 1.0)'. The floor is the rounding of the row's
    largest coefficient on psi's own size. Control: a mean of 1e-3 is still seen."""
    def run(mean):
        m = cn.Model(cn.Sphere(1.0), name="gauge start")
        m.scalar("psi")
        m.equations("dt(lap(psi)) = curl(psi)@grad(lap(psi))", "integ(psi) = 0")
        sim = m.simulate((32, 16), scheme="RK443", dt=1e-2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sim.initial(psi=lambda phi, theta: np.sin(theta) * np.cos(phi) + np.cos(theta) ** 2 - 1 / 3 + mean)
            sim.run(steps=1)
        return [str(x.message) for x in w if "violates the algebraic rows" in str(x.message)]
    assert not run(0.0)
    assert run(1e-3)
