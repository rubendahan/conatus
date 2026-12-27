"""A controller made during a run takes the steps of the one made at its start.

An unknown that rounding alone keeps from zero (the constant of the pressure gauge, a velocity at rest)
has a step/companion difference that no dt lowers. A run from its start leaves it out because it starts
at exactly zero; after a restart it was measured, and dt fell by 75 to 1e4. Oracles: the uninterrupted
run, a run at constant small steps, the same run in another unit, a gauge constant in closed form.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning, NumericalError
from conatus.expert import EmbeddedError
from conatus.timestep import algebraic

TOL = 1e-6


def convection(scheme="RK443", dt=1e-4, Ra=1e5, unit=1.0, off=0.0, amp=1e-2):
    """Rayleigh-Benard; temperatures in ``unit`` around ``off``."""
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), name="convection", Ra=Ra, off=off, U=unit)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) = Ra*(T - off)/U*ez - u@grad(u)", "div(u) = 0",
                "dt(T) - lap(T) = -u@grad(T)")
    m.at("bottom", u=0, T=off + 0.5 * unit)
    m.at("top", u=0, T=off - 0.5 * unit)
    s = m.simulate((24, 20), scheme=scheme, dt=dt)
    return s, lambda: s.initial(
        T=lambda x, z: off + unit * (-z + amp * np.cos(np.pi * x) * np.cos(np.pi * z)))


def curved(geometry, dt=1e-3):
    """Convection of an annulus or a shell, hot inside, gravity inwards."""
    a, b = 0.5, 1.5
    flat = geometry == "annulus"
    m = cn.Model((cn.Annulus if flat else cn.Shell)(a, b), name=geometry)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.given(Q=lambda r: r)
    m.equations("dt(T) - 0.01*lap(T) = -u@grad(T)", "dt(u) - 0.01*lap(u) + grad(p) - T*grad(Q) = -u@grad(u)",
                "div(u) = 0")
    m.at("inner", u=0, T=1)
    m.at("outer", u=0, T=0)
    s = m.simulate((12, 16) if flat else (8, 6, 16), scheme="RK443", dt=dt)
    bump = lambda r: 0.4 * (r - a) * (b - r)                                       # noqa: E731
    if flat:
        return s, lambda: s.initial(T=lambda phi, r: np.log(b / r) / np.log(b / a) + bump(r) * np.cos(phi))
    return s, lambda: s.initial(T=lambda phi, theta, r: (1 / r - 1 / b) / (1 / a - 1 / b)
                                + bump(r) * np.cos(theta) + 0 * phi)


def control(sim):
    return EmbeddedError(sim.solver, adapt=True, tol=TOL, safety=0.9)


def steps(e, n):
    """dt after each of n steps."""
    out = []
    for _ in range(n):
        e.step()
        out.append(e.solver.dt)
    return np.array(out)


def begun(build, n, **kw):
    """(simulation, controller) of a run ``n`` steps after its start."""
    s, init = build(**kw)
    init()
    e = control(s)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # tau_p left out, the first steps' layer
        steps(e, n)
    return s, e


def continued(build, s, path, allow=(), **kw):
    """The run of ``s`` continued from a checkpoint by a new simulation."""
    s.save(path)
    r, _ = build(**{**kw, "dt": s.solver.dt})
    r.restart(path, allow=allow)
    return r


CASES = {**{k: (convection, 60, {"scheme": k}) for k in ("RK443", "RK222", "RKSMR", "RKGFY")},
         **{f"offset-{k}": (convection, 60, {"scheme": k, "off": 300.0})
            for k in ("RK443", "RK222", "RKSMR", "RKGFY")},
         "annulus": (curved, 60, {"geometry": "annulus"}),
         "shell": (curved, 60, {"geometry": "shell"})}


@pytest.mark.parametrize("case", CASES)
def test_a_restarted_run_takes_the_steps_of_the_uninterrupted_one(case, tmp_path):
    build, n, kw = CASES[case]
    s, e = begun(build, n, **kw)
    r = continued(build, s, tmp_path / "c.npz", **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CorrectnessWarning)
        a = steps(e, 25)
        new = control(r)
        b = steps(new, 25)
    np.testing.assert_array_equal(b, a)
    assert np.array_equal(np.asarray(r.solver.X), np.asarray(s.solver.X)) and r.solver.t == s.solver.t


def test_the_step_does_not_depend_on_the_unit(tmp_path):
    """Temperatures in units of 1e-9 and of 1e9: the same steps after a restart."""
    out = []
    for unit in (1.0, 1e-9, 1e9):
        s, _ = begun(convection, 60, unit=unit)
        out.append(steps(control(continued(convection, s, tmp_path / "c.npz", unit=unit)), 20))
    np.testing.assert_allclose(out[1], out[0], rtol=1e-3)
    np.testing.assert_allclose(out[2], out[0], rtol=1e-3)


def test_restart_with_a_changed_parameter(tmp_path):
    """Ra doubled at the restart: the flow follows the run at constant small steps, in ordinary steps."""
    s, _ = begun(convection, 60)
    t0, dt0 = s.solver.t, s.solver.dt
    r = continued(convection, s, tmp_path / "c.npz", allow=("Ra",), Ra=2e5)
    b = steps(control(r), 30)
    assert b.min() > 0.1 * dt0, b
    q, _ = convection(Ra=2e5, dt=dt0)
    q.restart(tmp_path / "c.npz", allow=("Ra",))
    q.solver.set_dt((r.solver.t - t0) / 400)
    q.run(steps=400)
    for name in ("u", "T"):
        u, v = np.asarray(r.grid(name)), np.asarray(q.grid(name))
        assert np.abs(u - v).max() < 100 * TOL * np.ptp(v), name


def test_an_unknown_at_its_rounding_does_not_relax_the_others(monkeypatch):
    """The gauge constant kept in the estimate at a rounding level that no dt lowers: it alone is held to what
    it reaches. Its accuracy, of order 1, was given to the whole step: dt grew to 0.5, the velocity to NaN."""
    relative = EmbeddedError._relative

    def with_the_gauge(self, *a):
        err = relative(self, *a)
        self._ratios["tau_p"] = (1.0, 500.0, 2.0)          # (difference / size, / rounding, fall of dt)
        return max(err, 1.0)
    monkeypatch.setattr(EmbeddedError, "_relative", with_the_gauge)
    s, init = convection(off=300.0)
    init()
    s.run(steps=40)
    e = control(s)
    with pytest.warns(CorrectnessWarning, match="tau_p"):
        steps(e, 40)
    assert set(e.floored) == {"tau_p"}
    q, init = convection(off=300.0)
    init()
    q.run(steps=40)
    q.solver.set_dt((s.solver.t - q.solver.t) / 400)
    q.run(steps=400)
    for name in ("u", "T"):
        u, v = np.asarray(s.grid(name)), np.asarray(q.grid(name))
        assert np.abs(u - v).max() < 100 * TOL * np.ptp(v), name


def reference(t, **kw):
    """The run from t = 0 to ``t`` at constant steps, in blocks that double (the layer of the start)."""
    s, init = convection(**kw)
    init()
    for k in range(6, 0, -1):
        s.solver.set_dt((t * 2.0 ** (1 - k) - s.solver.t) / 100)
        s.run(steps=100)
    return s


def close(s, ref, bar, off=0.0):
    for name in ("u", "T"):
        u, v = np.asarray(s.grid(name)), np.asarray(ref.grid(name))
        u = u - off * (name == "T")
        assert np.abs(u - v).max() < bar * np.ptp(v), name


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::conatus.errors.UnderResolvedWarning",
                            "ignore::conatus.errors.CorrectnessWarning")
def test_a_small_perturbation_from_the_start():
    """1e-8 beside a conduction profile: the layer of the start was taken for the rounding of the velocity,
    which stayed at that accuracy (7e-3) once it had grown."""
    s, init = convection(amp=1e-8)
    init()
    e = control(s)
    while s.solver.t < 0.02:
        e.step()
    close(s, reference(s.solver.t, amp=1e-8), 1e-5)


def scaled(s, amp):
    """The flow of a perturbation of amplitude ``amp``, over amp: linear while it is small."""
    T = np.asarray(s.grid("T"))
    return np.asarray(s.grid("u")) / amp, (T - T.mean(axis=0, keepdims=True)) / amp


@pytest.fixture(scope="module")
def linear():
    """The growing flow at t = 0.02 over its amplitude, from 1e-6 at constant small steps."""
    return scaled(reference(0.02, amp=1e-6), 1e-6)


@pytest.mark.parametrize("off, amp, dt", [(300.0, 1e-10, 1e-3), (300.0, 1e-10, 1e-6), (20.0, 1e-11, 1e-4),
                                          (0.0, 1e-9, 1e-3), (0.0, 1e-13, 1e-4), (0.0, 1e-14, 1e-6)])
def test_a_flow_that_grows_from_near_the_rounding(linear, off, amp, dt):
    """100 to 1000 times the rounding of the temperature: the velocity was left out as rounding in silence,
    dt doubled at every step and the flow was 1e-2 off; from 1e-14 and a first step of 1e-6 the run stopped.
    Right to 1e-4, or a warning names the velocity."""
    s, init = convection(off=off, amp=amp, dt=dt)
    init()
    e = control(s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while s.solver.t < 0.02:
            if s.solver.dt > 0.02 - s.solver.t:
                s.solver.set_dt(0.02 - s.solver.t)
            e.step()
    err = max(np.abs(a - b).max() / np.ptp(b) for a, b in zip(scaled(s, amp), linear, strict=True))
    said = [str(x.message) for x in w if issubclass(x.category, CorrectnessWarning)]
    assert err < 1e-4 or any("'u'" in m for m in said), (err, said)
    assert not any("tau_p" in m for m in said), said


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_a_gauge_constant_does_not_reject_steps():
    """Its value is what the solve of a step leaves, exactly 0 in the companion at times: one step in ten was
    rejected for it, five times smaller each time."""
    s, init = convection()
    init()
    e = control(s)
    by = []
    measure = e._attempt

    def attempt():
        err = measure()
        if err > TOL:
            by.append(max(e._ratios, key=lambda n: e._ratios[n][0]))
        return err
    e._attempt = attempt
    steps(e, 120)
    assert by and "tau_p" not in by, by


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::conatus.errors.UnderResolvedWarning",
                            "ignore::conatus.errors.CorrectnessWarning")
@pytest.mark.parametrize("scheme", ["RK443", "RK222", "RKSMR", "RKGFY"])
def test_start_under_a_large_offset(scheme):
    """Temperatures around 300: about as fast from t = 0 as around 0, and the flow of the run around 0
    (the same equations; its constant small steps do not carry the rounding of 300)."""
    s, _ = begun(convection, 80, scheme=scheme, off=300.0)
    r, _ = begun(convection, 80, scheme=scheme)
    assert s.solver.t > 0.1 * r.solver.t, (s.solver.t, r.solver.t)
    close(s, reference(s.solver.t, scheme=scheme), 1e-4, off=300.0)


@pytest.mark.parametrize("amp, moves", [(0.0, False), (1e-9, True), (1e-2, True)])
def test_a_gauge_constant_that_moves_is_measured(amp, moves):
    """div(u) = amp cos(20 t) between walls: no flow has it, the constant of the gauge is amp cos(20 t)."""
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), name="source", amp=amp)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) = 1e3*T*ez", "div(u) = amp*cos(20*t)", "dt(T) - lap(T) = 0")
    m.at("walls", u=0)
    m.at("walls", T=0)
    s = m.simulate((8, 16), scheme="RK443", dt=1e-3)
    s.initial(T=lambda x, z: np.cos(np.pi * x) * np.cos(np.pi * z))
    s.run(steps=5)
    e = control(s)
    left_out = 0
    for _ in range(30):
        e.step()
        left_out += "tau_p" in e.rounding
    k = [v.name for v in s.solver.system.variables].index("tau_p")
    value = float(np.ravel(s.solver.system.scatter(s.solver.X)[k])[0])
    assert abs(abs(value) - amp * abs(np.cos(20 * s.solver.t))) <= 1e-9 * amp + 1e-11
    assert (left_out == 0) == moves, left_out


def decay(dt):
    """u_t = -u^5, u uniform: u = (u0^-4 + 4 t)^(-1/4). From u0 = 10 the stages of a step dt = 1 overflow."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="decay")
    m.scalar("u")
    m.equations("dt(u) - lap(u) = -u**5")
    s = m.simulate(N=8, scheme="RK443", dt=dt)
    s.initial(u=lambda x: 10.0 + 0 * x)
    return s


def test_a_step_that_blew_up_is_taken_again_with_a_smaller_dt():
    """The estimate of a state of NaN was 0: the step was accepted and dt grew."""
    s = decay(1.0)
    e = control(s)
    with np.errstate(all="ignore"):
        for _ in range(20):
            err = e.step()
            assert 0 < err <= TOL and np.isfinite(s.solver.X).all()
    assert e.rejected >= 2 and s.solver.iteration == 20
    want = (10.0 ** -4 + 4 * s.solver.t) ** -0.25
    assert abs(want - 10.0) > 1e-3 and abs(s.grid("u") - want).max() < 1e-5 * want


@pytest.mark.parametrize("adapt", [False, True])
def test_a_state_lost_before_the_step_is_said_as_such(adapt):
    s = decay(1e-7)
    e = control(s) if adapt else EmbeddedError(s.solver)
    e.step()
    s.solver.X[0] = np.nan
    with np.errstate(all="ignore"), pytest.raises(NumericalError, match="EmbeddedError.step"):
        e.step()


@pytest.mark.parametrize("scheme", ["SBDF2", "SBDF3", "SBDF4", "RK443"])
def test_estimate_alone_does_not_depend_on_when_it_is_made(scheme):
    """adapt=False: the estimate of a controller made at step 20 is that of the one made at the start."""
    out = []
    for made in (0, 20):
        s, init = convection(scheme=scheme, dt=5e-5)
        init()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.run(steps=made)
            e = EmbeddedError(s.solver)
            for _ in range(25 - made):
                last = e.step()
        out.append(last)
    assert out[1] == pytest.approx(out[0], rel=1e-6) and out[0] < 1e-2


@pytest.mark.parametrize("where", ["classification", "owner", "grid"])
def test_a_fault_of_the_measure_is_not_hidden(monkeypatch, where):
    """Without the classification the pressure would set dt; without the owners an offset would hide its
    rounding; without the grid values the sizes would be those of the coefficients."""
    s, init = convection()
    init()
    s.run(steps=3)

    def broken(*_a, **_k):
        raise AttributeError("broken")
    e = control(s)
    if where == "owner":
        monkeypatch.setattr(s.solver.system, "gather_state", broken)
    elif where == "grid":
        monkeypatch.setattr(type(s.solver.plan), "to_grid", broken)
    else:
        monkeypatch.setattr(algebraic, "info", broken)
    with pytest.raises(AttributeError, match="broken"):
        e.step()


def test_explain_names_what_is_left_out():
    s, init = convection()
    init()
    s.run(steps=20)
    e = control(s)
    e.step()
    assert "tau_p" in e.rounding and "zero to the rounding of the step" in e.explain()


@pytest.mark.parametrize("offsets, first, advised", [
    ((), "Start from a larger perturbation.", True),
    (("T",), "Subtract the offset: solve for the difference from the constant part of 'T'.", True),
    (("T", "C"), "Subtract the offsets: solve for the differences from the constant parts of 'C', 'T'.", False)])
def test_the_remedies_a_warning_names(offsets, first, advised):
    """The remedy that works comes first. A smaller step is not advised when several unknowns carry an offset:
    the rounding of each adds up over the steps (1.9e-6 off became 2.0e-3 at 400 constant steps)."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="heat")
    m.scalar("T")
    m.equations("dt(T) - lap(T) = 0")
    m.at("walls", T=0)
    e = control(m.simulate(16, scheme="RK443", dt=1e-3))
    e._offsets = set(offsets)
    text = e._remedy()
    assert text.startswith(first), text
    assert ("can make the error larger here" in text) != advised, text
    assert ("which grows with their number" in text) == advised, text
