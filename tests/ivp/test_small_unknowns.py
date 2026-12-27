"""The run-time resolution check judges every unknown on its own: the size of an unknown that its equation does not hold
says nothing about it. What is round-off (measured on its own equations) is not judged, and explain() names it."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import UnderResolvedWarning

BIG = [1e12, 1e13]


def run(m, init, N, steps=20, dt=1e-3):
    """(run-time resolution warnings, resolution lines of explain())"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = m.simulate(N=N, scheme="SBDF2", dt=dt)
        sim.initial(**init)
        sim.run(steps=steps)
    text = [x for x in sim.explain().splitlines() if "resolution check" in x]
    return [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)
            and ("of the run" in str(x.message) or "the run is" in str(x.message))], text


def front(size=1.0):
    """The front that a converging flow makes in smooth data: thinner than N = 32 holds."""
    return "dt(c) - D*lap(c) = -explicit(w*dz(c))", {"c": lambda z: size * z}


def box(size, other, big, D=2e-5):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="small", D=D)
    m.scalar("c")
    m.given(w=lambda z: np.sin(2 * np.pi * z))
    eq, init = front(size)
    if other:
        m.scalar("T")
        init["T"] = lambda z: big * (1 + 0.1 * z)
    m.equations(eq, *([other] if other else []))
    m.at("bottom", c=0)
    m.at("top", c=size)
    if other:
        m.at("bottom", T=big)
        m.at("top", T=1.1 * big)
    return m, init


@pytest.mark.parametrize("big", BIG)
@pytest.mark.parametrize("other", ["dt(T) - lap(T) = 0", "dt(T) - lap(T) = explicit(c)"], ids=["uncoupled", "fed by c"])
def test_an_unresolved_unknown_is_warned_beside_a_large_one(big, other):
    m, init = box(1.0, other, big)
    warned, text = run(m, init, 32, 600)
    assert any("c along z" in x for x in warned), warned
    assert any("no unknown is checked after this time" in x for x in text), text


def test_ordinary_units():
    """A concentration of 1e-10 beside a temperature of 300 K."""
    m, init = box(1e-10, "dt(T) - lap(T) = 0", 300.0)
    warned, _ = run(m, init, 32, 600)
    assert any("c along z" in x for x in warned), warned


@pytest.mark.parametrize("big", BIG)
def test_too_few_modes_is_said_beside_a_large_unknown(big):
    m, init = box(1.0, "dt(T) - lap(T) = 0", big, D=0.1)
    warned, text = run(m, init, 16)
    assert not warned and any("too few modes" in x and "c along z" in x for x in text), text


@pytest.mark.parametrize("big", BIG)
def test_a_velocity_that_should_be_zero_is_not_judged(big):
    """A layer at rest: the pressure balances the weight of a temperature of size ``big``, and the velocity that the
    projection leaves is the rounding of the two."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="rest")
    m.velocity("u")
    m.scalar("T")
    m.pressure("p")
    m.equations("dt(u) - lap(u) + grad(p) = T*ez", "dt(T) - lap(T) = 0", "div(u) = 0")
    m.at("walls", u=0)
    m.at("bottom", T=big)
    m.at("top", T=0)
    warned, text = run(m, {"T": lambda x, z: big * (1 - z + 0.3 * np.sin(np.pi * z)), "u": lambda x, z: np.zeros((2, *np.broadcast(x, z).shape))},
                       (8, 32))
    assert not any("u along" in x for x in warned), warned
    assert not any("none so far" in x for x in text) or not any("too small" in x for x in text), text


@pytest.mark.parametrize("big", BIG)
def test_an_algebraic_unknown_left_by_two_terms_that_cancel_is_not_judged(big):
    """v = dz(u) - dz(u), one side implicit: zero but for the rounding of u, to which its own equation ties it."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="algebraic")
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) - lap(u) = 0", "v - u = -explicit(u)")
    m.at("walls", u=0)
    warned, text = run(m, {"u": lambda z: big * np.exp(z) * np.sin(np.pi * z)}, 32, dt=1e-14)
    assert not any("v along" in x for x in warned), warned
    assert any("not judged, too small" in x and "v (" in x for x in text), text
    assert not any("none so far" in x for x in text), text


@pytest.mark.parametrize("big", BIG)
def test_what_a_cancelling_right_hand_side_leaves_is_not_judged(big):
    """b is fed by two terms of a much larger field that cancel; q is fed by b: both are rounding, and named."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="fed")
    for q in ("T", "b", "q"):
        m.scalar(q)
    m.given(f=lambda z: np.exp(z), g=lambda z: np.exp(-z))
    m.equations("dt(T) - lap(T) = 0", "dt(b) - 1e-3*lap(b) = explicit(f*g*T) - explicit(T)", "dt(q) - 1e-3*lap(q) = explicit(b)")
    m.at("walls", T=0, b=0, q=0)
    warned, text = run(m, {"T": lambda z: big * np.sin(np.pi * z), "b": lambda z: 0 * z, "q": lambda z: 0 * z}, 32)
    assert not warned, warned
    assert any("not judged, too small" in x and "b (size" in x and "q (size" in x for x in text), text
    assert not any("none so far" in x for x in text), text


def test_a_small_field_that_a_large_one_feeds_is_judged():
    """Fed through the right-hand side by a field 1e13 times larger, but a field and not rounding."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="small_field")
    m.scalar("T")
    m.scalar("b")
    m.given(f=lambda z: 1e-13 * np.tanh((z - 0.5) / 0.004))
    m.equations("dt(T) - lap(T) = 0", "dt(b) - 1e-6*lap(b) = explicit(f*T)")
    m.at("walls", T=0, b=0)
    warned, _ = run(m, {"T": lambda z: 1e13 * np.sin(np.pi * z), "b": lambda z: 0 * z}, 32)
    assert any("b along z" in x for x in warned), warned


def test_the_verdict_does_not_depend_on_the_unit_of_the_pressure():
    """A channel that returns to its parabola: the pressure decays to rounding. Written in units 1e9 times larger or smaller, it gets the
    same words (never a warning), its level being read in the units of the equations."""
    def channel(unit):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="channel", Re=40.0, c=unit)
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) - 1/Re*lap(u) + c*grad(p) = -u@grad(u) + 2/Re*ex", "div(u) = 0")
        m.at("walls", u=0)

        def start(x, z):
            f, df = (1 - z * z) ** 2, -4 * z * (1 - z * z)
            return np.stack([(1 - z * z) * (1 + 0.5 * z) + 0.3 * df * np.sin(x), -0.3 * f * np.cos(x)])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sim = m.simulate(N=(16, 24), scheme="CNAB2", dt=2e-2)
            sim.initial(u=start)
            sim.run(steps=8000)
        said = [str(x.message)[:60] for x in w if issubclass(x.category, UnderResolvedWarning) and "the run" in str(x.message)]
        return said, [re.sub(r"[-+]?\d[\d.]*(e[-+]?\d+)?", "#", x) for x in sim.explain().splitlines() if "resolution check" in x]
    ref = channel(1.0)
    assert not ref[0], ref
    assert channel(1e9) == ref and channel(1e-9) == ref


@pytest.mark.parametrize("k", [1e-13, 1e13])
def test_the_verdict_does_not_depend_on_the_factor_of_an_equation(k):
    """The front of ``front``, its equation written times k: still under-resolved, beside a large unknown or not."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="factor", D=2e-5, k=k)
    m.scalar("c")
    m.given(w=lambda z: np.sin(2 * np.pi * z))
    m.equations("k*dt(c) - k*D*lap(c) = -explicit(k*w*dz(c))")
    m.at("bottom", c=0)
    m.at("top", c=1)
    warned, _ = run(m, {"c": lambda z: z}, 32, 600)
    assert any("c along z" in x for x in warned), warned


def test_velocity_and_pressure_of_a_channel_share_a_unit():
    """The mean mode ties the pressure to the wall-normal velocity alone; the units join the ties of every kind of mode."""
    from conatus.discretize.curvilinear_tails import run_units

    def units(c):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="units", c=c)
        m.velocity("u")
        m.pressure("p")
        m.scalar("T")
        m.equations("dt(u) - lap(u) + c*grad(p) = 0", "div(u) = 0", "dt(T) - lap(T) = 0")
        m.at("walls", u=0, T=0)
        return run_units(m.simulate(N=(16, 24), scheme="SBDF2", dt=1e-2).solver.plan)
    one, big = units(1.0), units(1e9)
    assert {"u", "p"} <= set(one) and "T" not in one and set(big) == set(one) and one.cls["u"] == one.cls["p"]
    assert big["p"] / big["u"] == pytest.approx(1e9 * one["p"] / one["u"], rel=1e-6)


def test_ties_of_different_modes_are_joined():
    """a and b are tied in the modes that vary along x, c and b in those that vary along y: the classes depend neither on N nor on the order of the unknowns."""
    from conatus.discretize.curvilinear_tails import mode_ties, run_units

    def units(N, order):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="ties")
        for n in order:
            m.scalar(n)
        rhs = {"a": "dt(a) - lap(a) + 10*dx(b) = 0", "b": "dt(b) - lap(b) = 0",
               "c": "dt(c) - lap(c) + 10*dy(b) = 0", "d": "dt(d) - lap(d) = 0"}
        m.equations(*(rhs[n] for n in order))
        m.at("walls", **dict.fromkeys(order, 0))
        plan = m.simulate(N=N, scheme="SBDF2", dt=1e-2).solver.plan
        return run_units(plan), mode_ties(plan)[0]
    ref, ties = units((8, 8, 16), "abcd")
    assert {frozenset(t) for _, t in ties} >= {frozenset("ab"), frozenset("bc")}
    assert set(ref) == set("abc") and len(set(ref.cls.values())) == 1
    for N, order in (((16, 8, 16), "abcd"), ((8, 32, 16), "dcba"), ((8, 8, 16), "bdac")):
        got, _ = units(N, order)
        assert got.cls == ref.cls
        assert {n: got[n] / got["b"] for n in got} == pytest.approx({n: ref[n] / ref["b"] for n in ref}, rel=1e-6)


@pytest.mark.parametrize("big", BIG)
def test_a_tie_has_a_direction(big):
    """c stands in the equation of a much larger b, and b is not in the equation of c: the size of b says nothing about c."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="one_way", D=2e-5)
    m.scalar("c")
    m.scalar("b")
    m.given(w=lambda z: np.sin(2 * np.pi * z))
    m.equations("dt(c) - D*lap(c) = -explicit(w*dz(c))", "dt(b) - lap(b) + 0.4*c = 0")
    m.at("bottom", c=0, b=0)
    m.at("top", c=1, b=0)
    warned, text = run(m, {"c": lambda z: z, "b": lambda z: big * np.sin(np.pi * z)}, 32, 600)
    assert any("c along z" in x for x in warned), (warned, text)


def test_what_a_cancelling_term_leaves_is_not_judged_in_a_tied_unknown():
    """a is left by two terms of T that cancel, and c is fed by a through its left-hand side: both are rounding."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="tied")
    for q in ("T", "a", "c"):
        m.scalar(q)
    m.given(f=lambda z: np.exp(z), g=lambda z: np.exp(-z))
    m.equations("dt(T) - 0.01*lap(T) = 0", "dt(a) - 1e-3*lap(a) = explicit(f*g*T) - explicit(T)", "dt(c) - 3e-4*lap(c) + 0.08*a = 0")
    m.at("walls", T=0, a=0, c=0)
    warned, text = run(m, {"T": lambda z: 5e3 * np.sin(3 * np.pi * z), "a": lambda z: 0 * z, "c": lambda z: 0 * z}, 32, 300, 2e-3)
    assert not warned, (warned, text)


@pytest.mark.parametrize("zero", ["S", "T"])
def test_a_component_that_stays_zero_is_not_judged_with_two_implicit_buoyancies(zero):
    """Convection with two components, one of them zero, both buoyancies in the implicit part: the direct solve holds the
    velocity and both components, and leaves rounding of the others in the one that should stay zero."""
    one = "T" if zero == "S" else "S"
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(0, 1)), name="salt", Ra=1e4)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.scalar("S")
    m.equations("dt(u) - lap(u) + grad(p) - Ra*T*ez + Ra*S*ez = -u@grad(u)", "div(u) = 0",
                "dt(T) - lap(T) = -u@grad(T)", "dt(S) - 0.1*lap(S) = -u@grad(S)")
    low, high = (1, 0) if one == "T" else (0, 1)
    m.at("walls", **{"u": 0, zero: 0})
    m.at("bottom", **{one: low})
    m.at("top", **{one: high})
    init = {one: lambda x, z: low + (high - low) * z + 0.05 * np.sin(np.pi * z) * np.cos(np.pi * x),
            zero: lambda x, z: 0 * x * z, "u": lambda x, z: np.zeros((2, *np.broadcast(x, z).shape))}
    warned, text = run(m, init, (24, 32), 300, 1e-4)
    assert not warned, (warned, text)


@pytest.mark.parametrize("scheme", ["SBDF2", "CNAB2", "RK443"])
@pytest.mark.parametrize("k", [1e4, 1e8])
def test_what_the_implicit_solve_leaves_is_not_judged(k, scheme):
    """b is exactly zero and stands in the equation of a with a large coefficient: the row exchanges of the solve of the two
    leave rounding in b. The start-up steps count: with SBDF2 what is left may come from them alone."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="left", k=k)
    m.scalar("a")
    m.scalar("b")
    m.equations("dt(a) - 0.01*lap(a) - k*b = 0", "dt(b) - 0.1*lap(b) = 0")
    m.at("walls", a=0, b=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        sim = m.simulate(N=32, scheme=scheme, dt=1e-3)
        sim.initial(a=lambda z: np.sin(np.pi * z) + 0.5 * np.sin(2 * np.pi * z), b=lambda z: 0 * z)
        sim.run(steps=200)


@pytest.mark.parametrize("k", [1e2, 1e4, 1e6])
def test_a_small_unknown_with_a_large_implicit_coefficient_is_judged(k):
    """c is real and under-resolved, and its size is 1/k: that a holds it with a coefficient k does not make it round-off."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="held", D=2e-5, k=k)
    m.scalar("c")
    m.scalar("a")
    m.given(w=lambda z: np.sin(2 * np.pi * z))
    m.equations("dt(c) - D*lap(c) = -explicit(w*dz(c))", "dt(a) - lap(a) - k*c = 0")
    m.at("bottom", c=0, a=0)
    m.at("top", c=1 / k, a=0)
    warned, text = run(m, {"c": lambda z: z / k, "a": lambda z: np.sin(np.pi * z)}, 32, 600)
    assert any("c along z" in x for x in warned), (warned, text)


def test_the_right_hand_sides_are_read_a_few_times_whatever_the_number_of_unknowns():
    """A chain of unknowns that are all rounding: each term is read once, and once more when what it holds is found to be
    round-off. One search per unknown read them up to nu times (three steps of the run at 24 unknowns)."""
    q = [f"q{i}" for i in range(12)]
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="chain")
    for n in q:
        m.scalar(n)
    m.given(f=lambda z: np.exp(z), g=lambda z: np.exp(-z))
    m.equations("dt(q0) - 0.01*lap(q0) = 0", "dt(q1) - 1e-3*lap(q1) = explicit(f*g*q0) - explicit(q0)",
                *[f"dt({n}) - 1e-3*lap({n}) = explicit({q[i + 1]})" for i, n in enumerate(q[2:])])
    m.at("walls", **dict.fromkeys(q, 0))
    sim = m.simulate(N=64, scheme="SBDF2", dt=1e-3)
    sim.initial(**{n: (lambda z: np.sin(np.pi * z)) if n == "q0" else (lambda z: 0 * z) for n in q})
    sim.run(steps=60)
    solver, calls = sim.solver, []
    inner = solver.evaluator.evaluate
    solver.evaluator.evaluate = lambda *a, **k: calls.append(1) or inner(*a, **k)
    solver._check_tails()
    assert "q11" in solver._tail_noise, solver._tail_noise
    assert len(calls) <= 3 * 12, len(calls)


def test_what_the_implicit_solve_leaves_on_a_mapped_box():
    """The same on a box with a curved wall, whose solves are not those of a flat box."""
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: 0.05 * np.cos(x), top=1.0)), name="left_mapped", k=1e8)
    m.scalar("a")
    m.scalar("b")
    m.equations("dt(a) - 0.01*lap(a) - k*b = 0", "dt(b) - 0.1*lap(b) = 0")
    m.at("walls", a=0, b=0)
    warned, text = run(m, {"a": lambda x, z: np.sin(np.pi * (z - 0.05 * np.cos(x)) / (1 - 0.05 * np.cos(x))), "b": lambda x, z: 0 * x * z}, (16, 24), 200)
    assert not warned, (warned, text)


def test_the_rounding_of_the_implicit_solves_adds_up_over_a_long_run():
    """b is exactly zero and nothing damps it: what the solves leave in it grows as the number of steps.
    The data of a have no curvature at the wall: with one, a true thin layer forms there and is warned."""
    m = cn.Model(cn.Box(y=cn.half_line(scale=1.0)), name="long", k=1e8)
    m.scalar("a")
    m.scalar("b")
    m.equations("dt(a) - 0.01*lap(a) - k*b = 0", "dt(b) - 1e-6*lap(b) = 0")
    m.at("wall", a=0, b=0)
    warned, text = run(m, {"a": lambda y: (y + 4 * y ** 2) / (1 + y) ** 4, "b": lambda y: 0 * y}, 64, 5000)
    assert not any("b along" in x for x in warned), (warned, text)
    assert any("b (size" in x and "5000 steps" in x for x in text), text      # rounding is there, named up to the last check


def test_what_the_implicit_solve_leaves_in_a_group_solved_by_row_pivoting():
    """Units so far apart that the solver moves groups to row pivoting over the whole system: the rounding of one solve is
    measured with the factors in use, those of the moved groups too. S is exactly zero, and what is left in it is named."""
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(0, 1)), name="moved")
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.scalar("S")
    m.equations("dt(u) - lap(u) + 0.001*grad(p) - 1e4*T*ez + 1e6*S*ez = 0", "div(u) = 0", "dt(T) - lap(T) = 0",
                "dt(S) - 0.1*lap(S) = 0")
    m.at("walls", u=0, T=0, S=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = m.simulate(N=(8, 16), scheme="SBDF2", dt=5e-4)
        sim.initial(T=lambda x, z: 0.1 * np.sin(np.pi * z) * (1 + 0.3 * np.cos(np.pi * x)), S=lambda x, z: 0 * x * z,
                    u=lambda x, z: np.zeros((2, *np.broadcast(x, z).shape)))
        sim.run(steps=200)
    probed = [p for f in sim.solver.system._factors.values() for b in f for p in getattr(getattr(b, "batch", b), "probed", [])]
    assert any(p.moved for p in probed)
    assert not any("S along" in str(x.message) for x in w), [str(x.message) for x in w]
    assert "S (size" in sim.solver._tail_noise


@pytest.mark.parametrize("scheme", ["SBDF2", "CNAB2", "RK443"])
@pytest.mark.parametrize("k", [1e4, 1e8])
def test_two_runs_and_a_restarted_run_give_the_same_verdict(tmp_path, k, scheme):
    """The rounding of a solve is measured on fixed data: two runs of one model say the same, word for word, and a run stopped
    at step 100 and restarted from its checkpoint gives the verdict of the run that was not stopped: b is not warned."""
    def new():
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="left", k=k)
        m.scalar("a")
        m.scalar("b")
        m.equations("dt(a) - 0.01*lap(a) - k*b = 0", "dt(b) - 0.1*lap(b) = 0")
        m.at("walls", a=0, b=0)
        return m.simulate(N=32, scheme=scheme, dt=1e-3)

    def verdict(sim):
        return [x for x in sim.explain().splitlines() if "resolution check" in x]

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        runs = [new(), new()]
        for sim in runs:
            sim.initial(a=lambda z: np.sin(np.pi * z), b=lambda z: 0 * z)
            sim.run(steps=100)
        path = runs[0].solver.save_checkpoint(tmp_path / "half")
        for sim in runs:
            sim.run(steps=100)
        again = new()
        again.restart(path)
        again.run(steps=100)
    assert verdict(runs[0]) == verdict(runs[1])
    assert again.solver.iteration == runs[0].solver.iteration == 200
    assert ("b (size" in again.solver._tail_noise) == ("b (size" in runs[0].solver._tail_noise)


def test_a_step_cut_late_does_not_hide_a_real_signal():
    """1000 steps of 1e-2, then 1000 of 1e-5: the rounding is that of 2000 solves, not of the elapsed time over the last step
    (1001000). b, of size 1e-10, is real and gets a front that N = 32 does not hold: warned."""
    dt1, dt2 = 1e-2, 1e-5
    m = cn.Model(cn.Disk(1.0), name="cut", tc=1000 * dt1 + 500 * dt2, w=200 * dt2)
    m.scalar("a")
    m.scalar("b")
    m.given(f=lambda phi, r: 4 * r**2 * (1 - r**2) * np.tanh((r**2 - 0.5) / 0.02) + 0 * phi)
    m.equations("dt(a) - 1e-3*lap(a) - 3.7e4*b = 0", f"dt(b) - 1e-6*lap(b) = {1e-10 / (200 * dt2)!r}*f*exp(-((t - tc)/w)**2)")
    m.at("wall", a=0, b=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = m.simulate(N=(4, 32), scheme="RK443", dt=dt1)
        sim.initial(a=lambda phi, r: 4 * r**2 * (1 - r**4) + 0 * phi, b=lambda phi, r: 0 * phi * r)
        sim.run(steps=1000)
        sim.solver.set_dt(dt2)
        sim.run(steps=1000)
    assert any("b along" in str(x.message) for x in w), ([str(x.message) for x in w], sim.solver._tail_noise)


def test_a_step_that_grows_does_not_make_a_false_warning():
    """3000 steps of 1e-5, then 100 of 1e-2, on the half line: b is exactly zero, and what 3100 solves leave in it is rounding."""
    m = cn.Model(cn.Box(y=cn.half_line(scale=0.5)), name="grow")
    m.scalar("a")
    m.scalar("b")
    m.equations("dt(a) - 1e-3*lap(a) - 2.3e6*b = 0", "dt(b) - 1e-6*lap(b) = 0")
    m.at("wall", a=0, b=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = m.simulate(N=32, scheme="RK443", dt=1e-5)
        sim.initial(a=lambda y: 4 * y * (1 + 2 * y) / (1 + y)**3, b=lambda y: 0 * y)
        sim.run(steps=3000)
        sim.solver.set_dt(1e-2)
        sim.run(steps=100)
    assert not any("b along" in str(x.message) for x in w), [str(x.message) for x in w]


def cut_and_restarted(path, k, cut):
    """100 steps of 1e-3, 200 steps of 1e-3/cut: (run without a stop, run restarted after step 200, warnings of that one).
    b is exactly zero, and the solves of the first step leave rounding in it."""
    def new(dt):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="left", k=k)
        m.scalar("a")
        m.scalar("b")
        m.equations("dt(a) - 0.01*lap(a) - k*b = 0", "dt(b) - 0.1*lap(b) = 0")
        m.at("walls", a=0, b=0)
        return m.simulate(N=32, scheme="RK443", dt=dt)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        whole = new(1e-3)
        whole.initial(a=lambda z: np.sin(np.pi * z) + 0.5 * np.sin(2 * np.pi * z), b=lambda z: 0 * z)
        whole.run(steps=100)
        whole.solver.set_dt(1e-3 / cut)
        whole.run(steps=100)
        saved = whole.solver.save_checkpoint(path / "cut")
        whole.run(steps=100)
    again = new(1e-3 / cut)
    again.restart(saved)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        again.run(steps=100)
    return whole, again, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


@pytest.mark.parametrize("k", [1e4, 1e8])
@pytest.mark.parametrize("cut", [2, 1000])
def test_a_restarted_run_with_a_cut_step_has_the_same_numbers(tmp_path, k, cut):
    """Bit for bit, whatever the resolution check says of them."""
    whole, again, _ = cut_and_restarted(tmp_path, k, cut)
    assert again.solver.iteration == whole.solver.iteration == 300 and again.solver.t == whole.solver.t
    assert np.array_equal(again.solver.X, whole.solver.X)
    for name in ("a", "b"):
        assert np.array_equal(np.asarray(again.grid(name)), np.asarray(whole.grid(name)))


@pytest.mark.parametrize("k", [1e4, 1e8])
def test_a_restarted_run_with_a_cut_step_counts_the_steps_of_the_whole_run(tmp_path, k):
    whole, again, warned = cut_and_restarted(tmp_path, k, 2)
    assert not warned, warned
    for sim in (whole, again):
        assert "b (size" in sim.solver._tail_noise and "300 steps" in sim.solver._tail_noise, sim.solver._tail_noise


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SV53-RESTART: the restarted run no longer holds the factors of "
                   "the first step, whose solves left the rounding, and warns of an unknown that is exactly zero")
@pytest.mark.parametrize("k", [1e4, 1e8])
def test_a_restarted_run_after_a_large_cut_does_not_warn_of_a_zero_unknown(tmp_path, k):
    _, _, warned = cut_and_restarted(tmp_path, k, 1000)
    assert not any("b along" in x for x in warned), warned
