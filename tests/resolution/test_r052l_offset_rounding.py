"""Spectral tails under a large constant offset (and r052l2).

The rule (conatus.ir.tails.judge_tails): a tail is reported as measured; the rounding of the mean,
OFFSET_ROUNDING x eps x the mode-0 coefficient (conatus.tolerances, 4: measured 0.24 to 0.59 eps C
on any coefficient after a grid round trip), can add to or take from it by up to that rounding
over the variation. Under-resolved when the tail minus that rounding is above the threshold;
resolved when the tail itself is at or below it; otherwise, and whenever the variation is not
above the rounding, not judged (warned at run time, verdict "mean rounding" in resolution_report),
never "resolved".

Before: an offset above 4.5e13 x the variation gave "resolved", tail 0.0 (the variation at or
below the rounding was read as a constant), a tail 0.26 still warned was shown as 3.0e-2 (the
rounding subtracted), and with a rounding of 100 eps a real tail 3e-3 was "not judged" from an
offset 4.5e10 x the variation.

Oracles: closed-form tails of the states r^n on a Chebyshev heat plan (0.8^27 / 0.8 = 3.0e-3,
0.95^27 / 0.95 = 0.26, 0.3^27 / 0.3 = 2.5e-14) and of a disk row 0.85^j, the rounding 4 eps C over
the variation, and the Fourier series 0.75^k (its tail computed here with NumPy)."""
import math
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize.curvilinear_tails import RaggedRows, ragged_tail
from conatus.ir.tails import (OFFSET_ROUNDING, envelope_floor, envelope_tail, judge_envelope,
                              judge_tails, offset_rounding)
from conatus.timestep.run_checks import FINITE_CHECK_EVERY

EPS = float(np.finfo(float).eps)


def test_one_constant_registered():
    from conatus import tolerances
    assert tolerances.OFFSET_ROUNDING == OFFSET_ROUNDING == 4.0
    assert "conatus.tolerances.OFFSET_ROUNDING" in tolerances.DECLARED
    assert offset_rounding(1e12) == pytest.approx(4.0 * EPS * 1e12)


def test_rule_by_hand():
    E = np.array([1e12, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])  # window: last 2 of 10
    floor = 4.0 * EPS * 1e12                                              # 8.9e-4 of the variation
    j = judge_envelope(E, 1e-3)               # 0.01 - 8.9e-4 > 1e-3: under-resolved, tail as measured
    assert j.judged and j.bad and j.tail == 0.01 and j.rounding == pytest.approx(floor)
    j = judge_envelope(E, 1e-2)               # measured tail at the threshold: resolved
    assert j.judged and not j.bad
    j = judge_envelope(E, 9.5e-3)             # the threshold within the rounding: not judged
    assert not j.judged and not j.bad
    E2 = E.copy()
    E2[0] = 1e15                              # rounding 0.89 above the variation 0.5 (2.3 eps C):
    E2[1] = 0.5                               # a constant to rounding, said, not warned
    j = judge_envelope(E2, 1e-3)
    assert not j.judged and j.constant and math.isinf(j.rounding)
    assert envelope_floor(E2) == math.inf
    E2[0] = 1e14                              # rounding 0.089 below the variation: the threshold
    j = judge_envelope(E2, 1e-3)              # within it, not judged and warned
    assert not j.judged and not j.constant
    E2[0] = 1e16                              # the variation 0.5 is 0.23 eps C: a constant to rounding
    j = judge_envelope(E2, 1e-3)
    assert not j.judged and j.constant
    E3 = np.zeros(10)
    E3[0] = 1e12                              # no variation: a constant, judged, tail 0
    assert judge_envelope(E3, 1e-3).judged and envelope_tail(E3) == 0.0


def test_ragged_rows_under_an_offset_above_the_variation():
    H = np.zeros((2, 24))
    H[:, 1:] = np.exp(-0.2 * np.arange(1, 24.0))
    for C, judged in ((0.0, True), (1e12, True), (1e16, False)):
        H[:, 0] = C
        j, short = ragged_tail(H, RaggedRows(1, [24, 20], [0, 8], "|m|"), lambda n: n >= 8, 1e-3)
        assert j is not None and j.judged is judged and not short
        if judged:                            # row 8 (20 coefficients): exp(-0.2 x 18) / exp(-0.2)
            assert j.at == 1 and j.tail == pytest.approx(math.exp(-0.2 * 17)) and j.bad


def _state(r, C, N=30):
    """Run-time check and resolution_report of the state c_n = r^n (+ C on c_0) on the 1-D heat
    plan (Chebyshev N = 30)."""
    from conatus.timestep import IVPSolver
    from tests.resolution.test_resolution import _heat_plan
    plan, u = _heat_plan(N)
    s = IVPSolver(plan, "SBDF1", 1e-3)
    c = r ** np.arange(N)
    c[0] += C
    s.X = s.system.gather_state([c if v is u else np.zeros(sh)
                                 for v, sh in zip(s.system.variables, s.system.var_shapes, strict=True)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s._check_tails()
    msgs = [str(x.message) for x in w if issubclass(x.category, cn.errors.UnderResolvedWarning)]
    e = next(e for e in cn.resolution.resolution_report(plan, s).entries if e.variable == "u")
    return msgs, e, s.explain()


@pytest.mark.parametrize("C", (0.0, 1e6, 1e11, 1e12))
def test_real_tail_warned_with_its_measured_value(C):
    # 0.8^n: tail 3.0e-3; 4 eps C / 0.8 is at most 1.1e-3 here, the tail minus it still above 1e-3
    msgs, e, _ = _state(0.8, C)
    assert any("under-resolved" in m and "tail 3.0e-03" in m for m in msgs), msgs
    assert e.verdict == "under-resolved" and e.tail == pytest.approx(0.8 ** 27 / 0.8, rel=1e-6)


@pytest.mark.parametrize("C", (1e13, 5.3e13, 1e14, 5e14))
def test_offset_hiding_the_tail_is_never_resolved(C):
    # the rounding 4 eps C / 0.8 spans 1e-3 (C = 1e13 to 5e14, below the variation up to
    # 0.8 / (4 eps) = 9e14): not judged, warned, report "mean rounding"; before, from 5.3e13 on:
    # tail 0, resolved
    msgs, e, text = _state(0.8, C)
    assert any("cannot be judged" in m for m in msgs), msgs
    assert e.verdict == "mean rounding" and not e.tail <= 1e-8
    assert "not judged" in e.recommendation() and "resolution check: not judged" in text


@pytest.mark.parametrize("C", (1.2e15, 1e16))
def test_variation_not_above_the_rounding_of_the_mean_is_said_not_warned(C):
    # the variation 0.8 at or below 4 eps C (3 eps C at 1.2e15, 0.36 eps C at 1e16): a constant
    # to rounding, not judged, said by explain(), not warned, never "resolved"
    msgs, e, text = _state(0.8, C)
    assert not msgs and e.verdict == "mean rounding"
    assert "not above the rounding of its mean" in text


def test_rule_band_between_one_and_four_eps_is_a_constant():
    # a field relaxing to a uniform state passes through a variation of 1 to 4 eps of its mean:
    # before, "cannot be judged ... tail 0.0e+00" was warned there
    for k in (1.0, 2.5, 4.0):
        j = judge_tails(0.0, k * EPS, OFFSET_ROUNDING * EPS, 1e-3)
        assert not j.judged and j.constant


@pytest.mark.parametrize(("C", "nl"), ((1.0, 0.0), (1.0, 0.05), (300.0, 0.0)))
def test_run_relaxing_to_a_uniform_state_is_not_warned(C, nl):
    # C + cos 4x + 0.5 sin 7x on a period, D = 0.2 (with or without a Burgers term), N = 64, RK443
    # dt 0.01, 1500 steps (t = 15): the variation decays through the rounding of the mean C; at
    # C = 1 a check landed at t = 11 with it between 1 and 4 eps and warned "cannot be judged"
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="h", D=0.2, a=nl)
    m.scalar("u")
    m.equations("dt(u) - D*dx(dx(u)) = -a*u*dx(u)" if nl else "dt(u) - D*dx(dx(u)) = 0")
    sim = m.simulate(N=64, scheme="RK443", dt=0.01)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim.initial(u=lambda x: C + np.cos(4 * x) + 0.5 * np.sin(7 * x))
        sim.run(steps=1500)
    assert not [str(x.message) for x in w if issubclass(x.category, cn.errors.UnderResolvedWarning)]


_RIPPLES = {"unres": lambda x: np.sin(1e3 * x) + np.sin(371.3 * x),   # not periodic, above N
            "unresP": lambda x: np.sin(41 * x) + np.cos(57 * x)}      # periodic, above N = 32


def _ripple_start(C, r, kind):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="h", k=1e-3)
    m.scalar("u")
    m.equations("dt(u) = k*dx(dx(u))")
    sim = m.simulate(N=32, scheme="SBDF2", dt=1e-3)
    g = _RIPPLES[kind]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim.initial(u=lambda x: C * (1 + r * g(x)))
    return [x for x in w if issubclass(x.category, cn.errors.InitialDataWarning)]


@pytest.mark.parametrize("kind", ("unres", "unresP"))
@pytest.mark.parametrize("r", (1e-15, 2e-15, 8e-15, 1.2e-14))
@pytest.mark.parametrize("C", (1.0, 300.0, -300.0))
def test_start_check_accepts_a_ripple_of_a_few_ulps(C, r, kind):
    # C (1 + r g) on a period, N = 32, g two sines above N: a ripple of at most DATA_ROUNDING = 64
    # eps of the values (r up to 1.2e-14, 54 eps) is a constant to rounding, accepted silently
    # (base and 0.5.1 too); refused as "not periodic" or "aliased" while the floor was 4 eps
    assert not _ripple_start(C, r, kind)


@pytest.mark.parametrize("kind", ("unres", "unresP"))
@pytest.mark.parametrize("r", (4e-14, 1e-13))
def test_start_check_refuses_a_ripple_above_the_rounding(r, kind):
    # 180 and 450 eps of the values: unresolved content above the rounding, refused
    with pytest.raises(cn.errors.ResolutionError):
        _ripple_start(300.0, r, kind)


@pytest.mark.parametrize("C", (0.0, 1.0))
def test_start_check_sees_data_constant_on_the_grid_only(C):
    # C + cos 32x on N = 32 is C on every grid point (variation 0 there) but not between them:
    # the fine-point test must still judge it (refused or warned, as before the floors)
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="h", k=1e-3)
    m.scalar("u")
    m.equations("dt(u) = k*dx(dx(u))")
    sim = m.simulate(N=32, scheme="SBDF2", dt=1e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            sim.initial(u=lambda x: C + np.cos(32 * x))
        except cn.errors.ResolutionError:
            return
    assert [x for x in w if issubclass(x.category, cn.errors.InitialDataWarning)]


def test_large_tail_is_shown_as_measured():
    # 0.95^n: tail 0.26; at C = 1e13 (rounding 9.4e-3 of the variation) it was shown as 3.0e-2
    msgs, e, _ = _state(0.95, 1e13)
    assert any("tail 2.6e-01" in m for m in msgs), msgs
    assert e.verdict == "under-resolved" and e.tail == pytest.approx(0.95 ** 27 / 0.95, rel=1e-6)


def test_resolved_state_under_a_huge_offset_stays_resolved():
    # tail 0.3^27 / 0.3 = 2.5e-14: below every threshold whatever the rounding
    msgs, e, _ = _state(0.3, 1e12)
    assert not msgs and e.verdict == "resolved"


@pytest.mark.parametrize("C", (0.0, 1e11))
def test_fourier_report_keeps_its_verdict(C):
    # 0.75^k, k < 32, N = 64: tail 0.75^28 / 0.75 (window of 4 of 32 mode numbers), above
    # the report's marginal level; at C = 1e11 the rounding 4 eps C / 0.75 = 1.2e-4 is far below it
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="h", D=0.01)
    m.scalar("u")
    m.equations("dt(u) - D*dx(dx(u)) = 0")
    sim = m.simulate(N=64, scheme="RK443", dt=1e-3)
    K = np.arange(1, 32)
    sim.initial(u=lambda x: C + (0.75 ** K[:, None] * np.cos(K[:, None] * x[None, :])).sum(0),
                check=False)
    e = next(e for e in cn.resolution.resolution_report(sim.plan, sim.solver).entries
             if e.variable == "u")
    assert e.verdict == "under-resolved"
    # as measured: the exact tail plus at most the rounding of the mean (4 eps C over 0.75)
    assert e.tail == pytest.approx(0.75 ** 28 / 0.75, rel=1e-6, abs=OFFSET_ROUNDING * EPS * C / 0.75)


def _disk(C=0.0, extra=None, N=48, Np=64):
    """Disk advection-diffusion of c (windup velocity r^3 e_phi); ``extra``: a second unknown b fed
    only by the right-hand side, ("cancel", b0): (c + 1)^2 - c^2 - 2c - 1 (round-off) with b0 the
    amplitude of its initial data."""
    import conatus.expert as X
    from conatus.discretize import discretize
    PC = X.PolarCoordinates("phi", "r")
    P, R = PC["phi"], PC["r"]
    bp = X.RealFourier(P, Np, (0, 2 * np.pi), dealias=3 / 2)
    br = X.DiskBasis(R, N, 1.0, dealias=3 / 2)
    D = X.Domain(PC, [bp, br])
    c, t1 = X.Field("c", D), X.Field("t1", D.without(R))
    U = X.VectorField("U", X.Domain(PC, [br]))
    vs = [c, t1]
    eqs = [(X.dt(c) - 1e-5 * X.lap(c) + X.lift(t1, br, -1, lam=2), -X.dot(U, X.grad(c))),
           (X.interp(c, R, "right"), 0)]
    b = None
    if extra is not None:
        b, tb = X.Field("b", D), X.Field("tb", D.without(R))
        vs += [b, tb]
        eqs += [(X.dt(b) - 1e-5 * X.lap(b) + X.lift(tb, br, -1, lam=2),
                 (c + 1) * (c + 1) - c * c - 2 * c - 1), (X.interp(b, R, "right"), 0)]
    pb = X.IVP(vs)
    for eq in eqs:
        pb.add_equation(eq)
    plan = discretize(pb, ncc={U: lambda p, r: np.array([r ** 3 + 0 * p, 0 * r + 0 * p])})
    return plan, c, b, X


def test_disk_row_under_an_offset_is_not_silent():
    # m = 20 row 0.85^j over its 38 coefficients (own tail 4e-3); C = 1e14 on the mean: the
    # rounding 4 eps C = 0.09 spans the threshold: not judged and warned (before: silent)
    plan, c, _b, X = _disk()
    for C, word in ((0.0, "under-resolved"), (1e14, "cannot be judged")):
        s = X.IVPSolver(plan, "RK443", 0.01)
        S = plan.space
        k = s.system.variables.index(c)
        a = np.zeros(s.system.var_shapes[k])
        mi, m0 = list(S.ms).index(20), list(S.ms).index(0)
        a[mi, :S.ops.size(20)] = 0.85 ** np.arange(S.ops.size(20))
        a[m0, 0] += C
        s.X = s.system.gather_state([a if v is c else np.zeros(sh) for v, sh in
                                     zip(s.system.variables, s.system.var_shapes, strict=True)])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s._check_tails()
        msgs = [str(x.message) for x in w if issubclass(x.category, cn.errors.UnderResolvedWarning)]
        assert any(word in m and "c along r" in m for m in msgs), (C, msgs)


@pytest.mark.parametrize("b0", (0.0, 1e-10))
def test_round_off_unknown_fed_by_its_own_rhs(b0):
    # b: forced only by (c + 1)^2 - c^2 - 2c - 1, zero in exact arithmetic; its size stays at the
    # round-off of those terms (1e-18 beside terms of 1): no warning, a note. Control: b started
    # at 1e-10 with an unresolved pattern (its own field, far above that round-off) is judged
    plan, c, b, X = _disk(extra=True)
    s = X.IVPSolver(plan, "RK443", 0.01)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.set_state({c: lambda P, R: R ** 2 * np.cos(2 * P) * (1 - R ** 2),
                     b: lambda P, R: b0 * R ** 20 * np.cos(20 * P) * np.cos(80 * R ** 2)})
        s.run(50)
    bad = [str(x.message) for x in w if issubclass(x.category, cn.errors.UnderResolvedWarning)
           and "b along" in str(x.message)]
    size = float(np.abs(s.coeffs("b")).max())
    if b0 == 0.0:
        assert size < 1e-15 and not bad, (size, bad)
        assert "round-off, not a field" in s.explain()
    else:
        assert size > 1e-12 and bad, (size, bad)


def test_resolved_control_at_a_moderate_offset_stays_resolved():
    # offset 1e4: rounding 9e-12 of the variation, far below the thresholds
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="smooth", U0=1e4)
    m.scalar("u")
    m.given(f=lambda z: -np.pi ** 2 * np.sin(np.pi * z))
    m.equations("dz(dz(u)) = f")
    m.at("walls", u=1e4)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(N=32)
    assert "below SOLVE_TAIL_TOL" in sol.explain() and "NOT JUDGED" not in sol.explain()
    assert not [x for x in w if issubclass(x.category, cn.errors.UnderResolvedWarning)]


@pytest.mark.parametrize("kind", ("cheb", "four"))
@pytest.mark.parametrize("C", (0.0, 1e12))
def test_start_check_refuses_an_unresolved_front_under_any_offset(kind, C):
    # tanh((z - 1/2)/0.01) at N = 32 is refused at C = 0; under C = 1e12 the start check read its
    # variation (2) as a constant below 1e-12 of the mean and accepted it without a word (0.5.1
    # too); the floors are now the rounding of the mean and of the values (DATA_ROUNDING = 64 eps):
    # the front's lost content at 1e12 is about 180 eps of the values, at 1e13 about 18 (accepted,
    # as base and 0.5.1 did; the run warns it)
    if kind == "cheb":
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="h", k=1e-3)
        m.scalar("u")
        m.equations("dt(u) = k*dz(dz(u))")
        f = lambda z: C + np.tanh((z - 0.5) / 0.01)          # noqa: E731
        m.at("bottom", u=float(f(np.array(0.0))))
        m.at("top", u=float(f(np.array(1.0))))
    else:
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="h", k=1e-3)
        m.scalar("u")
        m.equations("dt(u) = k*dx(dx(u))")
        f = lambda x: C + np.tanh(np.sin(x) / 0.01)          # noqa: E731
    sim = m.simulate(N=32, scheme="SBDF2", dt=1e-3)
    with pytest.raises(cn.errors.ResolutionError):
        sim.initial(u=f)


@pytest.mark.parametrize("C", (0.0, 1e10, 1e12, 1e14))
def test_start_check_accepts_resolved_data_under_any_offset(C):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="h", k=1e-3)
    m.scalar("u")
    m.equations("dt(u) = k*dz(dz(u))")
    m.at("walls", u=C)
    sim = m.simulate(N=32, scheme="SBDF2", dt=1e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim.initial(u=lambda z: C + np.sin(np.pi * z))
    assert not [x for x in w if issubclass(x.category, cn.errors.InitialDataWarning)]


@pytest.mark.parametrize("C", (1e13, 1e14))
def test_front_under_an_offset_the_start_check_cannot_judge_is_warned_by_the_run(C):
    # under C = 1e13 and 1e14 the front's lost content (about 18 and 2 eps of the values) is below
    # the start check's rounding floor: initial() accepts the data; the run-time check, at the first
    # finite-state check, warns it (measured: under-resolved, tail 1.0; never silent, never resolved)
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="h", k=1e-3)
    m.scalar("u")
    m.equations("dt(u) = k*dz(dz(u))")
    f = lambda z: C + np.tanh((z - 0.5) / 0.01)              # noqa: E731
    m.at("bottom", u=float(f(np.array(0.0))))
    m.at("top", u=float(f(np.array(1.0))))
    sim = m.simulate(N=32, scheme="SBDF2", dt=1e-6)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim.initial(u=f)
        sim.run(steps=FINITE_CHECK_EVERY)
    msgs = [str(x.message) for x in w if issubclass(x.category, cn.errors.UnderResolvedWarning)]
    assert any(("cannot be judged" in m_ or "under-resolved" in m_) and "u along z" in m_
               for m_ in msgs), msgs
