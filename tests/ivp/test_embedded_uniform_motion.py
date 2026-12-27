"""EmbeddedError says when a constant offset hides the error of an unknown's spatial mean.

The uniform part of a step's error is judged against the unknown's mean, so a signal uniform in space
under an offset, 300 + 1e-6 sin t, was held to tol x 300 only: error 4 times the signal in 14 steps,
without a word (up to 0.5.2). The step is unchanged; the loss is said once (CorrectnessWarning,
``mean_held``, explain()). Oracles: closed forms. Controls: the same signals without an offset, runs
whose step another unknown keeps small, starts from rest: silent. Judged
once the mean has turned twice; a motion that never turns is only listed by explain().
"""
from __future__ import annotations

import gc
import json
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning
from conatus.expert import EmbeddedError

TOL = 1e-6


def _run(eqs, C, exact, T, scheme="RK443", dt=1e-3, fluct=0.0, names=("u",), scales=None,
         dt_max=np.inf, **par):
    """(steps, error of the mean over its motion, mean warnings, EmbeddedError)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="uniform", C=C, **par)
    for s in names:
        m.scalar(s)
    m.equations(*eqs)
    sim = m.simulate(N=8, scheme=scheme, dt=dt)
    sim.initial(u=lambda x: exact(0.0) + fluct * np.cos(x), **{s: 0.0 for s in names[1:]})
    e = EmbeddedError(sim.solver, adapt=True, tol=TOL, safety=0.9, scales=scales, dt_max=dt_max)
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < T - 1e-12 and n < 20000:
            e.step()
            n += 1
    t = sim.solver.t
    assert t >= T - 1e-9, (n, t)
    size = float(np.ptp([exact(s) for s in np.linspace(0.0, t, 2001)]))
    err = abs(float(np.mean(np.asarray(sim.grid("u")))) - exact(t)) / size
    ws = [x for x in w if "spatial mean" in str(x.message)]
    assert all(issubclass(x.category, CorrectnessWarning) for x in ws)
    return n, err, ws, e


def _signal(C, q, T=10.0, **k):
    """dt(u) - 0.1 u_xx = q cos t: the mean is C + q sin t."""
    return _run(["dt(u) - 0.1*dx(dx(u)) = q*cos(t)"], C, lambda t: C + q * np.sin(t), T, q=q, **k)


SCHEMES = ("RK443", "RK222", "RKSMR", "RKGFY")


@pytest.mark.parametrize("scheme, C, q", [
    *[(s, 300.0, 1e-6) for s in SCHEMES[:3]], ("RK443", -300.0, 1e-6), ("RK443", 300.0, 1e-3),
    ("RK443", 300.0, 1.0), ("RKSMR", 1.0, 1e-9), ("RK443", 3e-10, 1e-18), ("RK443", 3e14, 1e6)])
def test_a_uniform_signal_under_an_offset_is_said(scheme, C, q):
    n, err, ws, e = _signal(C, q, scheme=scheme)
    assert err > 10 * TOL, (n, err)                      # the loss is real
    assert len(ws) == 1 and "u" in e.mean_held, (n, err, ws)
    assert "spatial mean judged on its offset" in e.explain()


MOVES = "it has not turned twice"


def test_rkgfy_says_it_when_dt_is_bounded_and_only_lists_it_otherwise():
    """300 + 1e-6 sin t. With nothing to bound dt the steps double and skip whole periods: the mean computed
    by RKGFY then grows with dt and does not turn twice. A known miss of the check: listed, not warned."""
    n, err, ws, e = _signal(300.0, 1e-6, scheme="RKGFY", dt_max=2.5)
    assert err > 10 * TOL and len(ws) == 1 and "u" in e.mean_held, (n, err, ws)
    n, err, ws, e = _signal(300.0, 1e-6, scheme="RKGFY")
    assert err > 10 * TOL and not ws and MOVES in e.explain(), (n, err, ws)
    assert "bound the step (dt_max=)" in e.explain()


ROUNDING = "motion of the spatial mean not judged, within the rounding of its offset"


def test_a_loss_within_the_rounding_of_the_offset_is_not_warned_but_listed():
    """The limit of the check: 300 + 1e-9 sin t, a motion below 1e6 eps of the offset, which the check does
    not tell from noise. The loss is real here (more than half the signal)."""
    n, err, ws, e = _signal(300.0, 1e-9)
    assert err > 0.5 and not ws and not e.mean_held, (n, err, ws)
    assert ROUNDING in e.explain()


@pytest.mark.parametrize("error, listed, warned", [(1e-12, True, 0), (1e-11, False, 1)])
def test_a_step_error_within_the_rounding_is_listed_and_one_above_it_is_warned(error, listed, warned):
    """The same limit on the step error, 1e4 eps = 2.2e-12 of the offset (a rounding measured after a
    boundary solve): a motion of 1e-9 under the offset 1, turning twice."""
    e = _signal(0.0, 1e-6)[3]
    e._means, e._peak = {}, {}

    def measured(name, X0, t0, dt, noise):               # the scheme is as wrong as its companion says
        return error, None if error > noise else error / 8
    e._measure = measured
    a, b = np.array([1.0]), np.array([1.0 + 1e-9])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for t, (m0, m1) in enumerate(((a, b), (b, a), (a, b))):          # two turns
            e._mean_now = {"u": (m0, m1, error, 1.0, 2.0 ** -52)}
            e._watch_means(None, float(t), 1.0)
    assert len(w) == warned and (ROUNDING in e.explain()) is listed, [str(x.message) for x in w]


def test_a_measured_error_that_may_be_rounding_must_fall_with_dt():
    """Below 1e4 eps of the offset: three steps or more whose errors, together, are 4 times those of half
    a step."""
    def fed(pairs):
        w = {"true": 0.0, "e": 1.0, "small": []}
        for p in pairs:
            EmbeddedError._add(w, *p)
        return w["true"]
    assert fed([(1e-12, 1.2e-13)] * 2) == 0.0 and fed([(1e-12, 1.2e-13)] * 3) == 1e-12
    assert fed([(1e-12, 9e-13), (3e-13, 1e-12), (2e-12, 4e-13), (1e-12, 1e-12)]) == 0.0
    assert fed([(1e-9, None)]) == 1e-9


@pytest.mark.parametrize("q", [1e-6, 1e-5, 1e-4])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_rounding_of_an_offset_between_walls_is_not_said(scheme, q):
    """300 + q sin t with its wall values imposed and a step small enough for the scheme to be right: what the
    measure sees is the rounding of a boundary solve, amplified; no warning."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="walls", q=q)
    m.scalar("u")
    m.equations("dt(u) - dz(dz(u)) = q*cos(t)")
    m.at("walls", u="300 + q*sin(t)")
    sim = m.simulate(N=32, scheme=scheme, dt=1e-3)
    sim.initial(u=lambda z: 300.0 + 0 * z)
    e = EmbeddedError(sim.solver, adapt=True, tol=TOL, safety=0.9, dt_max=0.01)
    ws = _advance(sim, e, 7.0)
    err = float(np.max(np.abs(np.asarray(sim.grid("u")) - 300.0 - q * np.sin(sim.solver.t))))
    assert err < 100 * TOL * q + 1e-9 and not ws, (err / q, e._means["u"], ws)


def test_a_signal_below_tol_of_the_variation_meets_the_contract_and_is_silent():
    """1 + 1e-9 sin t under a fluctuation of 1e-6: tol is relative to the unknown's variation, so an error
    3e-4 of that signal is within it."""
    n, err, ws, e = _signal(1.0, 1e-9, fluct=1e-6)
    assert err > 10 * TOL and err * 2e-9 < TOL * 2e-6, (n, err)
    assert not ws and not e.mean_held and ROUNDING not in e.explain()


def test_without_the_offset_the_signal_is_held_and_nothing_is_said():
    n, err, ws, e = _signal(0.0, 1e-6)
    assert err < 100 * TOL and not ws and not e.mean_held, (n, err, ws)


def test_a_declared_scale_accepts_it():
    _n, _err, ws, e = _signal(300.0, 1e-6, scales={"u": 300.0})
    assert not ws and not e.mean_held


def test_a_motion_that_never_turns_is_listed_and_not_warned():
    """An exponential growth and a relaxation under an offset: the loss is real, the size of the motion is
    not known; explain() lists them as provisional."""
    for eq, exact, T in (("dt(u) = 0.5*(u - C)", lambda t: 300.0 + 1e-6 * np.exp(0.5 * t), 25.0),
                         ("dt(u) = -(u - C)", lambda t: 300.0 + 1e-6 * np.exp(-t), 20.0)):
        _n, _err, ws, e = _run([eq], 300.0, exact, T)
        assert not ws and not e.mean_held and MOVES in e.explain(), (eq, ws)


def _oscillator(scheme, C, phase, tol=1e-4, dt=1e-3):
    """u = C + cos(t - phase), v = -sin(t - phase): started ``phase`` before a crest."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="oscillator", C=C)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) = v", "dt(v) = -(u - C)")
    sim = m.simulate(N=4, scheme=scheme, dt=dt)
    sim.initial(u=C + float(np.cos(phase)), v=float(np.sin(phase)))
    return sim, EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)


def _advance(sim, e, T):
    """Mean warnings of the steps to time T."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < T:
            e.step()
    return [str(x.message) for x in w if "spatial mean" in str(x.message)]


@pytest.mark.parametrize("C", [0.0, 300.0])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_resolved_oscillator_is_silent_whatever_its_start_phase(scheme, C):
    """Started just before a turning point, the first swing seen is a small part of the motion."""
    for phase in (0.03, 0.1, 0.25, 0.44, 0.64, 1.62, 1.82, 3.0):
        sim, e = _oscillator(scheme, C, phase)
        ws = _advance(sim, e, 10.0)
        err = abs(float(np.mean(np.asarray(sim.grid("u")))) - C - np.cos(sim.solver.t - phase))
        assert err < 10 * 1e-4 and not ws and not e.mean_held, (phase, err, ws)
        assert "judged on its offset" not in e.explain() and MOVES not in e.explain(), phase


def test_the_warning_rests_on_the_error_of_the_scheme_not_on_the_companion():
    """300 + sin t with RKSMR: the companion (first order) differs by 1e-4 of the motion, the scheme is right
    to 1e-6. Silent, and explain() does not list it."""
    n, err, ws, e = _signal(300.0, 1.0, scheme="RKSMR")
    w = e._means["u"]
    assert w["e"] / w["size"] > 10 * TOL and err < TOL, (n, err, w)
    assert not ws and not e.mean_held and MOVES not in e.explain()


def test_the_figure_given_is_the_error_of_a_step():
    """Against the closed form: the increment of each step less that of 1e-3 sin t."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="figure")
    m.scalar("u")
    m.equations("dt(u) = 1e-3*cos(t)")
    sim = m.simulate(N=4, scheme="RK443", dt=1e-3)
    sim.initial(u=300.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=TOL, safety=0.9)
    steps, u0, t0 = [], 300.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while sim.solver.t < 10.0:
            e.step()
            u, t = float(np.mean(np.asarray(sim.grid("u")))), sim.solver.t
            steps.append(abs(u - u0 - 1e-3 * (np.sin(t) - np.sin(t0))))
            u0, t0 = u, t
    said = e.mean_held["u"] * e._means["u"]["size"]
    assert 0.2 * max(steps) < said < 2 * max(steps), (said, max(steps))


# ------------------------------------------------------------------------------- checkpoints
def _cut(tmp_path, make, t_cut, T, old=False):
    """Mean warnings of the unbroken run, and of the second part of the run cut at t_cut; ``old``: the
    checkpoint of a version that did not record the watch."""
    a, ea = make()
    whole = _advance(a, ea, T)
    b, eb = make()
    first = _advance(b, eb, t_cut)
    path = b.save(tmp_path / "cut.npz")
    if old:
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        meta = json.loads(str(data.pop("meta")))
        assert meta.pop("mean_watch")
        np.savez(path, meta=json.dumps(meta), **data)
    c, ec = make(b.solver.dt)
    c.restart(path)
    second = _advance(c, ec, T)
    assert np.array_equal(a.solver.X, c.solver.X)
    return whole, first, second, ea, ec


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_restart_just_before_a_turning_point_is_silent_as_the_unbroken_run(tmp_path, scheme, old):
    whole, first, second, _ea, ec = _cut(tmp_path, lambda dt=1e-3: _oscillator(scheme, 0.0, 0.0, 1e-4, dt),
                                         np.pi - 0.1, 3 * np.pi, old)
    assert not whole and not first and not second and not ec.mean_held


@pytest.mark.parametrize("old", [False, True])
def test_a_loss_is_said_after_a_restart(tmp_path, old):
    """300 + 1e-6 sin t cut after its first turn (t = 4.1): warned at the step of the unbroken run; from an
    older checkpoint after two more turns."""
    def make(dt=1e-3):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="cut", q=1e-6)
        m.scalar("u")
        m.equations("dt(u) = q*cos(t)")
        sim = m.simulate(N=4, scheme="RK443", dt=dt)
        sim.initial(u=300.0)
        return sim, EmbeddedError(sim.solver, adapt=True, tol=TOL, safety=0.9, dt_max=2.5)

    whole, first, second, ea, ec = _cut(tmp_path, make, 4.0, 8.0, old)
    assert len(whole) == 1 and not first
    if old:
        assert not second and MOVES in ec.explain()
        assert len(_advance(SimpleNamespace(solver=ec.solver), ec, 40.0)) == 1
    else:
        assert second == whole and ec.mean_held == ea.mean_held


@pytest.mark.parametrize("scheme", ["RK443", "RK222"])
@pytest.mark.parametrize("dt", [1e-6, 1e-3])
def test_resolved_motion_from_rest_is_silent(scheme, dt):
    """u = 300 + cos t beside v = -sin t, which keeps the step small: from rest, a first-order
    companion differs from the step by as much as u has moved; that is a beginning, not a loss."""
    n, err, ws, e = _run(["dt(u) = v", "dt(v) = -(u - C)"], 300.0, lambda t: 300.0 + np.cos(t),
                         4 * np.pi, scheme=scheme, dt=dt, names=("u", "v"))
    assert err < 1e-4 and not ws, (n, err, ws)


def _clock(scheme="RK443", dt=1e-3):
    """300 + 1e-6 sin t, steps up to 2.5."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="clock")
    m.scalar("u")
    m.equations("dt(u) = 1e-6*cos(t)")
    sim = m.simulate(N=4, scheme=scheme, dt=dt)
    sim.initial(u=300.0)
    return sim


def _controller(sim):
    return EmbeddedError(sim.solver, adapt=True, tol=TOL, safety=0.9, dt_max=2.5)


@pytest.mark.parametrize("T", [0.01, 8.0])               # a few steps; past the warning
def test_a_deleted_simulation_is_freed_at_once(T):
    """Without the garbage collector: the solver holds no reference to its controller, in no cycle."""
    gc.collect()
    gc.disable()
    try:
        sim = _clock()
        e = _controller(sim)
        _advance(sim, e, T)
        solver, controller = weakref.ref(sim.solver), weakref.ref(e)
        del e
        assert controller() is None and solver() is not None
        e = _controller(sim)                             # a second one, that took over the watch
        e.step()
        controller = weakref.ref(e)
        del sim, e
        assert controller() is None and solver() is None
    finally:
        gc.enable()


def test_a_new_controller_takes_over_the_watch():
    """A new EmbeddedError every 3 steps: same states, the loss said at the same step; the one replaced
    keeps its own record."""
    def run(renew):
        sim = _clock()
        e, said, n = _controller(sim), None, 0
        while sim.solver.t < 8.0:
            if renew and n % 3 == 2:
                old, held = e, dict(e._means)
                e = _controller(sim)
                e_copy = {k: dict(w) for k, w in held.items()}
            n += 1
            if _advance(sim, e, sim.solver.t + 1e-12) and said is None:
                said = n
            if renew and n > 2:
                assert all(old._means[k]["e"] == w["e"] for k, w in e_copy.items())
        return said, n, np.asarray(sim.solver.X).tobytes()
    assert run(True) == run(False) and run(False)[0] is not None


def test_a_new_start_forgets_the_motion():
    n, err, ws, e = _signal(300.0, 1e-6)
    assert ws and e._means
    e.solver.set_state({}, t=0.0)
    e.solver.set_dt(1e-3)
    e.step()
    assert all(w["e"] <= 1e-12 and not w["turns"].any() for w in e._means.values()), e._means
    assert not e.mean_held
