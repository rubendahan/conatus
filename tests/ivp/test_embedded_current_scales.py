"""EmbeddedError judges each part of an unknown's step error on its current size.

The difference of a step and its companion is split on the grid into its uniform part (midrange, per
component) and the rest; each is judged against the current size of that part of the unknown (the
larger at the start and end of the step), floored at the rounding of an offset. Cases, with what went
wrong before:
R1. A uniform unknown at a turning point, measured on the change of its step (candidate): the run
stalled (oscillator u'' = -u, uniform data, RK222: 40000 steps to t = 0.0042; 0.5.1: 9901 to 4 pi).
R2. A seed on the oscillator or the logistic equation; the logistic equation with a seed of 1e-9 hit
the 40000-step cap at t = 5.3 on 0.5.1 (its mean error was judged on the seed's variation).
R3. Offsets: R0 = 1000 + 1e-6 cos x at tol 1e-8, U0 = 5e7 + cos x at tol 1e-8, walls 1 + 1e-9 sin(pi z).
R4. The start rule with a vector offset (U0 e_x + cos(pi z) e_x, walls U0 e_x, from U0 = 1e10).
. Zero data: the first step was never judged (candidate r052j2: error 0.97 at dt0 = 1; 0.5.1 1.5e-8).
. A drifting mean, or a uniform start, set the scale of the fluctuation (r052j2: error 2.7 and 0.22
of the fluctuation; 0.5.1 1.4e-5 and 7.8e-8).
. A decaying mode held to tol x its peak (r052j2: relative error 0.32 at 1e-6 of the peak; 0.5.1 1e-5).
Oracles: closed forms (cos t, the logistic solution, forced modes, the heat sine series) and a tight
ODE solve for the driven pair of R3.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import InitialDataWarning
from conatus.expert import EmbeddedError

EPS = np.finfo(float).eps
CAP = 40000


def _adaptive(sim, e, t_end, cap=CAP):
    """Steps of ``e`` until t_end (or the cap); (steps, EmbeddedError warnings)."""
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < t_end - 1e-12 and n < cap:
            e.step()
            n += 1
    return n, [str(x.message) for x in w if "EmbeddedError" in str(x.message)]


def _other(ws):
    """The warnings other than 'held only to the rounding of its offset'."""
    return [w for w in ws if "held only to the rounding of its offset" not in w]


def _plus(c, f, a):
    """x -> c + a f(x) (c, a bound now, not at the call)."""
    return lambda x: c + a * f(x)


def _wall_data(amp):
    """z -> 1 + amp sin(pi z) (amp bound now)."""
    return lambda z: 1.0 + amp * np.sin(np.pi * z)


def _mean(sim, name):
    return float(np.mean(np.asarray(sim.grid(name))))


# ------------------------------------------------------------------------- R1, R2: oscillator
def _oscillator(scheme, U0=0.0, seed=0.0):
    """dt(u) = v, dt(v) = -(u - U0) (with a little diffusion): uniform data u = U0 + 1, v = 0;
    the mean of u is U0 + cos t."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="osc", D=0.01, U0=U0)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) - D*dx(dx(u)) - v = 0", "dt(v) - D*dx(dx(v)) + u - U0 = 0")
    sim = m.simulate(N=16, scheme=scheme, dt=1e-3)
    sim.initial(u=lambda x: U0 + 1.0 + seed * np.cos(3 * x), v=0.0)
    return sim


# 0.5.1 step counts (review r052j_adv, pD_cost.py): RK222 9901 (seed 0 and 1e-12), 9879 (U0 = 300);
# RK443 776 (seed 0 and 1e-12), 564 (U0 = 300)
@pytest.mark.parametrize("scheme, U0, seed, n051", [
    ("RK443", 0.0, 0.0, 776), ("RK443", 300.0, 0.0, 564), ("RK443", 0.0, 1e-12, 776),
    ("RK222", 0.0, 0.0, 9901), ("RK222", 0.0, 1e-12, 9901)])
def test_uniform_oscillator_does_not_stall(scheme, U0, seed, n051):
    sim = _oscillator(scheme, U0, seed)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    T = 4 * np.pi
    n, ws = _adaptive(sim, e, T)
    t = sim.solver.t
    assert t >= T - 1e-9, (scheme, U0, seed, n, t, e.rejected)          # t = 0.0042 (RK222)
    assert n <= 1.3 * n051, (scheme, U0, seed, n, n051)                  # x4 to the cap
    err = abs(_mean(sim, "u") - U0 - np.cos(t))
    assert err < 1e-4 * max(1.0, U0), (scheme, U0, seed, err)
    # a seed of 1e-12 under a mean of 1 is held only to the mean's rounding (4 eps / 2e-12 of it
    # above tol = 1e-6): said once, nothing else
    assert not _other(ws), ws
    if seed == 0.0:
        assert not ws, ws


# ------------------------------------------------------------------------- R2: logistic
def _logistic_exact(t, u0=0.01):
    return u0 * np.exp(t) / (1 - u0 + u0 * np.exp(t))


@pytest.mark.parametrize("seed", [0.0, 1e-13, 1e-9])
def test_logistic_with_a_seed(seed):
    """u' = u - u^2 (+ diffusion), u0 = 0.01 + seed cos 3x, RK443 tol 1e-6 to t = 10. 0.5.1: 349
    steps for seeds 0 and 1e-13; the cap of 40000 steps at t ~ 5.5 for 1e-9 (every release: the
    seed's own decaying variation was the scale of its error)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="logistic", D=0.01)
    m.scalar("u")
    m.equations("dt(u) - D*dx(dx(u)) = u - u*u")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=lambda x: 0.01 + seed * np.cos(3 * x))
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n, ws = _adaptive(sim, e, 10.0)
    t = sim.solver.t
    assert t >= 10.0 - 1e-9, (seed, n, t, e.rejected)
    assert abs(_mean(sim, "u") - _logistic_exact(t)) < 1e-5, (seed, _mean(sim, "u"))
    assert not _other(ws), ws                     # at most: the seed held to the mean's rounding
    if seed == 0.0:
        assert not ws and n <= 1.5 * 349, (n, ws)
        return
    # the seed, linear about the mean: s0 exp(0.91 t) / (0.99 + 0.01 e^t)^2
    x = np.ravel(sim.coordinate("x"))
    s_num = float((np.ravel(np.asarray(sim.grid("u"))) * np.cos(3 * x)).mean() * 2)
    s_ex = seed * np.exp(0.91 * t) / (0.99 + 0.01 * np.exp(t)) ** 2
    rel = abs(s_num - s_ex) / s_ex
    tt = np.linspace(0.0, t, 2001)          # the seed's largest size: the stated accuracy's unit
    rpk = abs(s_num - s_ex) / float(np.max(seed * np.exp(0.91 * tt) / (0.99 + 0.01 * np.exp(tt)) ** 2))
    if seed == 1e-13:      # the rounding of the mean is above tol x the seed's largest variation
        assert "u" in e.floored, (n, rel, ws)
    if "u" in e.floored:   # tol out of reach (main's rule, r052j3): said once, the accuracy met
        assert len(ws) == 1 and rpk <= 10 * max(e.floored["u"], 1e-6), (n, rpk, rel, e.floored, ws)
    else:
        assert n <= 1.5 * 349 and rel < 1e-4, (seed, n, rel)


# ------------------------------------------------------------------------- R3: floor
def _driven(R0, amp, tol):
    """rho = R0 + amp B(t) cos x drives wv through G (rho - R0), G amp = 1 (pC_small.py)."""
    from scipy.integrate import solve_ivp
    kap, nuw, wf = 0.1, 0.05, 3.0
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="bq", kap=kap, nuw=nuw, amp=amp,
                 G=1.0 / amp, R0=R0, w=wf)
    m.scalar("rho")
    m.scalar("wv")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(rho) - kap*dx(dx(rho)) = amp*f*cos(w*t)",
                "dt(wv) - nuw*dx(dx(wv)) = -G*(rho - R0)")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(rho=lambda x: R0 + amp * np.cos(x), wv=0.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)
    n, ws = _adaptive(sim, e, 4.0)
    t = sim.solver.t
    r = solve_ivp(lambda s, y: [-kap * y[0] + np.cos(wf * s), -nuw * y[1] - y[0]], (0, t),
                  [1.0, 0.0], rtol=1e-13, atol=1e-15, method="DOP853")
    x = np.ravel(sim.coordinate("x"))
    b = float(((np.ravel(np.asarray(sim.grid("rho"))) - R0) * np.cos(x)).mean() * 2) / amp
    w = float((np.ravel(np.asarray(sim.grid("wv"))) * np.cos(x)).mean() * 2)
    return n, t, abs(b - r.y[0, -1]), abs(w - r.y[1, -1]), e, ws


def test_offset_tol_that_051_meets_is_met():
    """R0 = 1000, amp = 1e-6, tol 1e-8 (0.5.1: 1011 steps, err rho' 2.3e-10, w 1.3e-7:
    ConvergenceError at t = 0), and R0 = 1, amp = 1e-9 (0.5.1: err 1.3e-8 / 6.6e-8)."""
    for R0, amp in ((1000.0, 1e-6), (1.0, 1e-9)):
        n, t, eb, ew, e, ws = _driven(R0, amp, 1e-8)
        assert t >= 4.0 - 1e-9 and n < 3000, (R0, amp, n, t)
        # the oracle reads rho' on the grid, where R0 rounds to eps R0
        assert eb < 1e-6 + 10 * EPS * R0 / amp and ew < 1e-5, (R0, amp, eb, ew)
        assert np.isfinite(e.last) and e.last > 0


def test_offset_d1_meets_tol_1e8():
    """8A d1: u = U0 + A(t) cos x, RK443, tol 1e-8 (error 6.8e-8 at U0 = 1e7, 3.8e-7 at 5e7,
    estimate 0.00e+00 reported; 0.5.1: 6.6e-9, 5.4e-9)."""
    nu, wf = 0.1, 3.0
    for U0 in (1e7, 5e7):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="forced", nu=nu, w=wf)
        m.scalar("u")
        m.given(f=lambda x: np.cos(x))
        m.equations("dt(u) - nu*dx(dx(u)) = f*cos(w*t)")
        sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
        sim.initial(u=_plus(U0, np.cos, 1.0))
        e = EmbeddedError(sim.solver, adapt=True, tol=1e-8, safety=0.9)
        n, ws = _adaptive(sim, e, 4.0)
        t = sim.solver.t
        A = np.exp(-nu * t) + (nu * np.cos(wf * t) + wf * np.sin(wf * t)
                               - nu * np.exp(-nu * t)) / (nu ** 2 + wf ** 2)
        x = np.ravel(sim.coordinate("x"))
        a = float(((np.asarray(sim.grid("u")) - U0) * np.cos(x)).mean() * 2)
        assert abs(a - A) < 3e-8 + 4 * EPS * U0, (U0, n, abs(a - A))
        assert np.isfinite(e.last) and e.last > 0, (U0, e.last)


def test_walls_small_fluctuation_meets_tol_or_says_its_accuracy():
    """u = 1 + amp sin(pi z), walls u = 1, forcing amp sin(pi z) cos 3t, RK443 (pG_round2.py G3):
    never a ConvergenceError at t = 0, never a silent error above tol (0.5.1 at amp = 1e-9: 12
    steps, error 0.57: ConvergenceError at t = 0)."""
    nu, wf = 0.1 / np.pi ** 2, 3.0

    def A(t):
        k = 0.1
        return np.exp(-k * t) + (k * np.cos(wf * t) + wf * np.sin(wf * t)
                                 - k * np.exp(-k * t)) / (k ** 2 + wf ** 2)

    for amp, tol in ((1e-9, 1e-6), (1e-8, 1e-6), (1e-6, 1e-8)):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="fb", nu=nu, amp=amp, w=wf)
        m.scalar("u")
        m.given(f=lambda z: np.sin(np.pi * z))
        m.equations("dt(u) - nu*dz(dz(u)) = amp*f*cos(w*t)")
        m.at("walls", u=1.0)
        sim = m.simulate(N=24, scheme="RK443", dt=1e-3)
        sim.initial(u=_wall_data(amp))
        e = EmbeddedError(sim.solver, adapt=True, tol=tol, safety=0.9)
        n, ws = _adaptive(sim, e, 4.0)
        t = sim.solver.t
        assert t >= 4.0 - 1e-9, (amp, tol, n, t)
        z = np.ravel(sim.coordinate("z"))
        err = float(np.abs(np.ravel(np.asarray(sim.grid("u"))) - 1.0
                           - amp * A(t) * np.sin(np.pi * z)).max()) / amp
        if ws:                       # the accuracy reached is said and the error is near it
            level = max(e.floored.values())
            assert "u" in e.floored and "accuracy reached" in e.explain(), (ws, e.explain())
            assert err < 1e3 * max(level, tol), (amp, tol, err, level)
        else:
            assert err < 1e3 * tol + 10 * EPS / amp, (amp, tol, err)


# ------------------------------------------------------------------------- restart
def test_restart_bit_for_bit_and_old_checkpoint_meta(tmp_path):
    """The estimate depends on the state alone: a restart with a fresh EmbeddedError takes the same
    steps as the uninterrupted run. A checkpoint written by a 0.5.2 development build (meta key
    embedded_scales) loads without a warning, the key ignored."""
    import json

    def sim0(dt=1e-3):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="logistic", D=0.01)
        m.scalar("u")
        m.equations("dt(u) - D*dx(dx(u)) = u - u*u")
        s = m.simulate(N=16, scheme="RK443", dt=dt)
        s.initial(u=lambda x: 0.01 + 1e-9 * np.cos(3 * x))
        return s
    ref = sim0()
    e = EmbeddedError(ref.solver, adapt=True, tol=1e-6, safety=0.9)
    path = os.path.join(tmp_path, "ck.npz")
    while ref.solver.t < 7.0:
        e.step()
    ref.solver.save_checkpoint(path)
    dt_ck = ref.solver.dt
    for _ in range(30):
        e.step()
    for old in (False, True):
        p = path
        if old:                     # the same checkpoint with the meta of a development build
            z = dict(np.load(path, allow_pickle=False))
            meta = json.loads(str(z["meta"]))
            assert "embedded_scales" not in meta
            meta["embedded_scales"] = {"u": {"fl": 1e-7, "moved": 0.9, "size0": 0.01,
                                             "uniform": False, "mid0": [[0.01, 0.0]]}}
            z["meta"] = np.array(json.dumps(meta))
            p = os.path.join(tmp_path, "old.npz")
            np.savez(p, **z)
        b = sim0(dt_ck)             # a restart is built with the checkpoint's dt
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            b.restart(p)
        assert b.solver.dt == dt_ck
        e2 = EmbeddedError(b.solver, adapt=True, tol=1e-6, safety=0.9)
        for _ in range(30):
            e2.step()
        assert b.solver.t == ref.solver.t, old
        assert np.array_equal(np.asarray(b.solver.X), np.asarray(ref.solver.X)), old


# ------------------------------------------------------------------------- zero data
def _cos_amp(sim, name="u", k=1):
    x = np.ravel(sim.coordinate("x"))
    g = np.ravel(np.asarray(sim.grid(name)))
    return float(((g - g.mean()) * np.cos(k * x)).mean() * 2)


@pytest.mark.parametrize("kind, scheme, dt0", [("cosx", "RK443", 1.0), ("cosx", "RK443", 0.3),
                                               ("uniform", "RK443", 1.0), ("cosx", "RK222", 0.3)])
def test_zero_data_first_step_is_judged(kind, scheme, dt0):
    """A fluid at rest forced by f cos(w t), w = 10, tol 1e-6, to t = 3 (candidate r052j2: first step
    accepted with an estimate 0, final error 0.97 at dt0 = 1; 0.5.1: 1.5e-8)."""
    D, w = 0.01, 10.0
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="zs", D=D, w=w)
    m.scalar("u")
    if kind == "cosx":
        m.given(f=lambda x: np.cos(x))
        m.equations("dt(u) - D*dx(dx(u)) = f*cos(w*t)")
    else:
        m.equations("dt(u) - D*dx(dx(u)) = cos(w*t)")
    sim = m.simulate(N=16, scheme=scheme, dt=dt0)
    sim.initial(u=0.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    e.step()
    assert e.rejected > 0 and sim.solver.t < 0.05, (e.rejected, sim.solver.t)   # judged, not taken
    n, ws = _adaptive(sim, e, 3.0)
    t = sim.solver.t
    if kind == "cosx":
        err = abs(_cos_amp(sim) - (D * np.cos(w * t) + w * np.sin(w * t) - D * np.exp(-D * t)) / (D * D + w * w))
    else:
        err = abs(_mean(sim, "u") - np.sin(w * t) / w)
    assert err < 1e-6, (kind, scheme, dt0, n, err)
    assert not ws, ws


# ------------------------------------------------------------------------- mean and fluctuation
def _A(t, nu=0.1, w=3.0):
    return np.exp(-nu * t) + (nu * np.cos(w * t) + w * np.sin(w * t) - nu * np.exp(-nu * t)) / (nu ** 2 + w ** 2)


@pytest.mark.parametrize("U0, q", [(0.0, 1.0), (300.0, 1.0), (300.0, 0.0)])
def test_drifting_mean_does_not_scale_the_fluctuation(U0, q):
    """u_t - nu u_xx = q + amp cos x cos 3t, u0 = U0 + amp cos x, amp = 1e-6, RK443 tol 1e-6 to t = 10:
    the error of the fluctuation relative to amp (candidate r052j2: 2.7 for q = 1; 0.5.1: 1.4e-5 at
    U0 = 0, 1.3 at U0 = 300, the offset)."""
    amp, T = 1e-6, 10.0
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="mm", nu=0.1, w=3.0, q=q, amp=amp)
    m.scalar("u")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - nu*dx(dx(u)) = q + amp*f*cos(w*t)")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=_plus(U0, np.cos, amp))
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n, ws = _adaptive(sim, e, T)
    t = sim.solver.t
    rel = abs(_cos_amp(sim) - amp * _A(t)) / amp
    # the oracle reads the fluctuation on the grid, where the mean rounds to eps |mean|
    assert rel < 1e-4 + 10 * EPS * (U0 + q * t) / amp, (U0, q, n, rel)
    assert abs(_mean(sim, "u") - U0 - q * t) < 1e-6 * max(1.0, U0 + q * t), (U0, q)


@pytest.mark.parametrize("U0, amp", [(1.0, 1e-6), (300.0, 1e-3), (0.0, 1e-3)])
def test_uniform_start_fluctuation_judged_on_itself(U0, amp):
    """u0 = U0 uniform, forcing amp cos x cos 3t grows a fluctuation of size ~amp / 3 (candidate
    r052j2: error 5.5e-3 and 0.22 of it, 18 and 23 steps; 0.5.1: 6.1e-8 and 7.8e-8)."""
    nu, w, T = 0.1, 3.0, 10.0
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="us", nu=nu, w=w, amp=amp)
    m.scalar("u")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - nu*dx(dx(u)) = amp*f*cos(w*t)")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=U0)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n, ws = _adaptive(sim, e, T)
    t = sim.solver.t
    ex = amp * (nu * np.cos(w * t) + w * np.sin(w * t) - nu * np.exp(-nu * t)) / (nu ** 2 + w ** 2)
    rel = abs(_cos_amp(sim) - ex) / (amp / w)
    assert rel < 1e-5 + 10 * EPS * U0 / (amp / w), (U0, amp, n, rel)


def test_uniform_start_under_300_tight_tol_silent():
    """U0 = 300, amp 1e-3, tol 1e-8: the rounding of 300 (2.7e-13) is 4e-10 of the fluctuation's
    largest variation, below tol: no CorrectnessWarning while the fluctuation grows or passes
    through zero (re-review r052j3 B1: head warned with 4.0e-7 for an error of 1.7e-9)."""
    nu, w, amp = 0.1, 3.0, 1e-3
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="us", nu=nu, w=w, amp=amp)
    m.scalar("u")
    m.given(f=lambda x: np.cos(x))
    m.equations("dt(u) - nu*dx(dx(u)) = amp*f*cos(w*t)")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=300.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-8, safety=0.9)
    n, ws = _adaptive(sim, e, 10.0)
    t = sim.solver.t
    ex = amp * (nu * np.cos(w * t) + w * np.sin(w * t) - nu * np.exp(-nu * t)) / (nu ** 2 + w ** 2)
    assert abs(_cos_amp(sim) - ex) / (amp / w) < 1e-6, (n, _cos_amp(sim), ex)
    assert not ws and not e.floored, (ws, e.floored)


@pytest.mark.parametrize("C", [1.0, 300.0, -1e6])
def test_relaxation_to_a_uniform_state_is_silent(C):
    """dt(u) = 0.2 u_xx, u0 = C + cos 4x + 0.5 sin 7x, RK443 tol 1e-6 to t = 60: the variation falls
    through the band of C's rounding to a constant; the decay is judged on its current size, and
    nothing is warned (re-review r052j3 B1: head warned with 0.07 to 0.17; base and 0.5.1 silent)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="du", D=0.2)
    m.scalar("u")
    m.equations("dt(u) - D*dx(dx(u)) = 0")
    sim = m.simulate(N=64, scheme="RK443", dt=1e-2)
    sim.initial(u=lambda x: C + np.cos(4 * x) + 0.5 * np.sin(7 * x))
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n, ws = _adaptive(sim, e, 60.0)
    assert sim.solver.t >= 60.0 - 1e-9, (C, n, sim.solver.t)
    assert not ws and not e.floored, (C, ws, e.floored)
    assert abs(_mean(sim, "u") - C) <= 1e-12 * max(1.0, abs(C)), (C, _mean(sim, "u"))


def test_oscillation_on_offset_1e5_tight_tol_silent():
    """u = C + cos t cos x, v = sin t cos x (dt(u) = -v, dt(v) = u - C), C = 1e5, RK443 tol 1e-8 to
    t = 20: the rounding of C is 4.4e-11 of the largest variation, 230 x below tol, so the zero
    crossings are judged on the current size and nothing is warned (re-review r052j3 B1)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="so", C=1e5)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) = -v", "dt(v) = u - C")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=lambda x: 1e5 + np.cos(x), v=0.0)
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-8, safety=0.9)
    n, ws = _adaptive(sim, e, 20.0)
    t = sim.solver.t
    assert abs(_cos_amp(sim) - np.cos(t)) < 1e-6, (n, _cos_amp(sim), np.cos(t))
    assert not ws and not e.floored, (ws, e.floored)


# ------------------------------------------------------------------------- decay
@pytest.mark.parametrize("scheme", ["RK443", "RK222"])
def test_decaying_mode_held_relative_to_its_current_size(scheme):
    """u' = -u, u0 = cos x (or 300 + cos x): at e^{-t} = 1e-6 the relative error of the mode stays
    near tol (candidate r052j2: 0.32 for RK443; 0.5.1: 1.0e-5)."""
    for U0 in (0.0, 300.0):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="dec", U0=U0)
        m.scalar("u")
        m.equations("dt(u) = -(u - U0)")
        sim = m.simulate(N=16, scheme=scheme, dt=1e-3)
        sim.initial(u=_plus(U0, np.cos, 1.0))
        e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
        T = 4.6 if U0 else 13.8                 # 300 + 1e-6 cos x is at the rounding of 300 by 13.8
        n, ws = _adaptive(sim, e, T)
        t = sim.solver.t
        rel = abs(_cos_amp(sim) - np.exp(-t)) / np.exp(-t)
        assert rel < 1e-4, (scheme, U0, n, rel)


# ------------------------------------------------------------------------- R4: vector start
def _series(z, t, kappa=0.5):
    n = np.arange(2, 20000, 2)[:, None]
    return (4 * n / (np.pi * (n ** 2 - 1)) * np.exp(-kappa * n ** 2 * np.pi ** 2 * t)
            * np.sin(n * np.pi * z[None, :])).sum(0)


def _vector_heat(U0, ns):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="vheat", kappa=0.5)
    if ns:
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) + grad(p) - kappa*lap(u) = -u@grad(u)", "div(u) = 0")
    else:
        m.vector("u")
        m.equations("dt(u) - kappa*lap(u) = 0")
    m.at("walls", u=(U0, 0.0))
    s = m.simulate(N=(8, 32), scheme="CNAB2", dt=1.25e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(u=lambda x, z: np.stack(np.broadcast_arrays(U0 + np.cos(np.pi * z) + 0 * x,
                                                              0 * x + 0 * z)))
        s.run(steps=80)
    g = np.asarray(s.grid("u"))
    z = np.ravel(s.coordinate("z"))
    err = float(np.abs(g[0] - U0 - _series(z, s.t)[None, :]).max())
    return sum(issubclass(x.category, InitialDataWarning) for x in w), err


@pytest.mark.parametrize("ns", [False, True])
def test_vector_offset_wall_violation_is_seen(ns):
    """Wall violation 1 under U0 e_x (U0 = 0, 1e10): warned and damped (0.5.1 and at 1e10:
    no warning, error 2.8e-3, 245 x the U0 = 0 run)."""
    n0, e0 = _vector_heat(0.0, ns)
    assert n0 == 1 and e0 < 1e-4, (n0, e0)
    n, e = _vector_heat(1e10, ns)
    assert n == 1, (ns, n)
    assert e <= 2 * e0 + 100 * EPS * 1e10, (ns, e, e0)
