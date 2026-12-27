"""Optimal gain accuracy.

Until 0.5.2 ``m.linearize(about=U).optimal_gain`` time-stepped the propagator with dt = T/steps and
returned G with no accuracy check. About a steady base a Galilean frame offset c (G exactly invariant)
put i k c dt on the imaginary axis of the implicit stages: plane Couette at c = 100 gave G 51 % low,
Poiseuille 1e-175 for 20.36, no warning. About a time-periodic base the same held without offset.

Now: a steady base uses the propagator of the pencil (conatus.growth.steady_propagator: Pade solves
with M + b h L, the generator is never formed), checked by step h against h/2; a time-dependent base
is time-stepped and G is computed again with 2 x steps. A measured change above GAIN_STEP_TOL is
warned. Oracles: SciPy expm of a 2 x 2 nonnormal generator, closed forms (a scalar periodic
coefficient, lift-up between walls, a fast rotation), the invariance of G under a frame change, and
gains of plane shear flows and of Rayleigh-Benard computed without Conatus in 80-bit arithmetic
(operator and exponential, two resolutions; ORACLE below).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import conatus as cn
from conatus.errors import CorrectnessWarning, OptionError, ResolutionError, ResolutionWarning
from conatus.growth import periodic, steady_propagator

GAIN_STEP_TOL = getattr(periodic, "GAIN_STEP_TOL", 1e-4)     # the rule (absent before)

K = 5.0
A2 = np.array([[-1.0, K], [0.0, -2.0]])          # u' = -u + K v, v' = -2 v (nonnormal)


def _offset_pair(C: float):
    """dt(u) = -(u - C) + K v - u dz(u), dt(v) = -2 v - u dz(v) about u = C, v = 0: the wave k = 1
    obeys y' = (A2 - i C) y, so G(T) = ||expm(A2 T)||^2 for every C (|e^{-i C T}| = 1)."""
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi, complex=True)), C=C, K=K)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) = -(u - C) + K*v - u*dz(u)", "dt(v) = -2*v - u*dz(v)")
    return m.linearize(about={"u": C, "v": 0})


def _gain(lin, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = lin.optimal_gain(8, k=1.0, t0=0.0, fields=("u", "v"), scheme="RK443", **kw)
    return g, [x for x in w if issubclass(x.category, ResolutionWarning)]


def test_steady_gain_control_without_offset():
    """Control (passes before and after): C = 0, 200 steps of RK443 over T = 1."""
    ref = np.linalg.norm(sla.expm(A2), 2) ** 2
    g, _ = _gain(_offset_pair(0.0), T=1.0, steps=200)
    assert abs(g.G - ref) < 1e-6 * ref, (g.G, ref)


@pytest.mark.parametrize("C", [1e2, 1e4, 1e6])
def test_steady_gain_is_exact_under_a_frame_offset(C):
    """0.5.1: C = 100 at dt = 1/200 gave a wrong G with no warning. Now exact to rounding."""
    ref = np.linalg.norm(sla.expm(A2), 2) ** 2
    g, warned = _gain(_offset_pair(C), T=1.0, steps=200)
    assert abs(g.G - ref) < 1e-9 * ref, (C, g.G, ref)
    assert g.method == "exact" and not warned
    text = g.explain()
    assert "A is not formed" in text and "not used for a steady base" in text
    # the seed has unit energy and its response energy G
    F = g.operator.energy_factor()
    assert abs(np.linalg.norm(F @ g.seed) - 1) < 1e-10
    assert abs(np.linalg.norm(F @ g.response) ** 2 / g.G - 1) < 1e-9


@pytest.mark.parametrize("C", [1e6, 1e9, 1e10, 1e11, 1e12])
def test_steady_gain_offset_rounding_is_stated_or_refused(C):
    """A frame offset c is assembled into the operator with entries of size |k c|, so the gain loses
    about 0.3 to 32 eps |k c| T to rounding (Couette T 117: 2.9e-5 at c = 1e9, 1.7e-2 at 1e12).
    FRAME_OFFSET_ROUNDING eps |w| T is in .rounding and explain(); above GAIN_STEP_TOL the gain is
    refused (ResolutionError naming the offset), never returned."""
    ref = np.linalg.norm(sla.expm(A2), 2) ** 2
    bound = periodic.FRAME_OFFSET_ROUNDING * np.finfo(float).eps * C
    if bound <= GAIN_STEP_TOL:
        g, warned = _gain(_offset_pair(C), T=1.0, steps=200)
        err = abs(g.G - ref) / ref
        assert g.method == "exact" and not warned and err <= GAIN_STEP_TOL, (C, g.G, ref)
        assert "FRAME_OFFSET_ROUNDING eps |w| T" in g.explain() and g.rounding >= 0.99 * bound
    else:
        with pytest.raises(ResolutionError, match="frame offset") as e:
            _gain(_offset_pair(C), T=1.0, steps=200)
        assert "uniform translation" in str(e.value.fix), e.value


@pytest.mark.parametrize("N", [256, 384])
def test_steady_gain_stays_exact_at_high_resolution(N):
    """1-D diffusion u' = nu u'' with walls at y = +-1. The exponential of an explicit generator lost
    eps ||B|| T here (up to 1.3e-6 at N 384), and a residual test refused the finer grids. Oracle: the
    slowest Dirichlet mode, G(T) = exp(-2 nu (pi/2)^2 T) (the operator is normal)."""
    nu, T = 0.05, 2.0
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), nu=nu)
    m.scalar("u")
    m.equations("dt(u) - nu*dy(dy(u)) = 0")
    m.at("walls", u=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = m.linearize(about={"u": 0}).optimal_gain(N, k=0.0, t0=0.0, T=T, steps=50,
                                                      scheme="RK443", fields=("u",))
    ref = np.exp(-2 * nu * (np.pi / 2) ** 2 * T)
    assert g.method == "exact", g.explain()
    err = abs(g.G - ref) / ref
    assert err < 1e-10, (N, g.G, ref)
    assert g.rounding < 1e-8 and "Measured: G changes by" in g.explain()
    assert "divergence tau" not in g.explain()          # no divergence here: nothing was changed


def _couette(c, N=24):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 0.5, complex=True), y=cn.walls(-1, 1)),
                 name="Couette", Re=500.0)
    u = m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - lap(u)/Re + grad(p) = -u@grad(u)", "div(u) = 0")
    m.at("bottom", u=(c - 1, 0))
    m.at("top", u=(c + 1, 0))
    return m.linearize(about={u: (lambda y: (y + c, 0 * y))}).optimal_gain(
        N, k=0.5, t0=0.0, T=10.0, steps=100, scheme="RK443")


def test_couette_gain_is_invariant_under_a_frame_offset():
    """Plane Couette moved by c (walls and base): G is exactly the same (frame change)."""
    g0 = _couette(0.0)
    assert g0.method == "exact" and g0.G > 1
    for c in (100.0, 1e4, 1e6):
        g = _couette(c)
        assert abs(g.G / g0.G - 1) < 1e-8, (c, g.G, g0.G)


def _slaved():
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)))
    for nm in ("u", "v", "w", "q"):
        m.scalar(nm)
    m.equations("dt(u) = u", "dt(v) = -v", "dt(w) = q", "w - u = 0")
    return m.linearize(about={n: 0 for n in "uvwq"})


def test_steady_gain_with_a_slaved_field_outside_the_energy():
    """w is evolved, outside the energy, and slaved to u by an algebraic row (q its multiplier):
    the admissible states are w = u and G = e^2 (closed form), exactly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = _slaved().optimal_gain(4, k=0.0, t0=0.0, T=1.0, steps=200, scheme="RK443",
                                   fields=("u", "v"))
    assert abs(g.G - np.exp(2.0)) < 1e-12 * np.exp(2.0), g.G
    assert g.method == "exact"


def test_steady_base_with_an_evolved_tau_is_time_stepped_and_declared():
    """A non-state unknown with a time derivative is outside the steady propagator: the gain is
    time-stepped, checked with 2 x steps, and explain() says why."""
    lin = _slaved()
    op = lin.periodic_operator(4, k=0.0, fields=("u", "v"))
    row = int(np.nonzero(np.any(op.M != 0, axis=1))[0][0])
    op.M[row, op.other_cols[0]] = 1e-30                    # a mass that changes nothing else
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = periodic.operator_gain(op, 0.0, 1.0, 200, "RK443")
    assert g.method == "time stepping" and g.step_change is not None
    assert "a non-state unknown has a time derivative" in g.explain()


def _modulated(T, steps, t0=0.0):
    """x' = (a + b cos 2 pi t) x, y' = -y, c' = 0 (c carries the periodic coefficient):
    G = max(exp(2 (a T + b (sin 2 pi (t0 + T) - sin 2 pi t0) / (2 pi))), 1), closed form."""
    a, b = 0.5, 40.0
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), a=a, b=b)
    m.scalar("x")
    m.scalar("y")
    m.scalar("c")
    m.equations("dt(x) = a*x + b*c*x", "dt(y) = -y", "dt(c) = 0")
    lin = m.linearize(about={"x": 0, "y": 0, "c": lambda z, t: np.cos(2 * np.pi * t) + 0 * z},
                      period=1.0)
    ref = max(np.exp(2 * (a * T + b * (np.sin(2 * np.pi * (t0 + T)) - np.sin(2 * np.pi * t0))
                          / (2 * np.pi))), 1.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = lin.optimal_gain(4, k=0.0, t0=t0, T=T, steps=steps, scheme="RK443", fields=("x", "y", "c"))
    return g, ref, [x for x in w if issubclass(x.category, ResolutionWarning)]


@pytest.mark.parametrize("T,t0", [(0.25, 0.0), (0.3, 0.6)])
def test_periodic_gain_warns_when_the_time_step_is_too_large(T, t0):
    """0.5.1: 10 steps returned a G far from the closed form with no warning. Now any result off
    the closed form by more than 10 GAIN_STEP_TOL is warned, with its measured step change."""
    for steps in (10, 50):
        g, ref, warned = _modulated(T, steps, t0)
        err = abs(g.G - ref) / ref
        if err > 10 * GAIN_STEP_TOL:
            assert warned, (steps, g.G, ref)
            assert g.step_change > GAIN_STEP_TOL and "relative change of G" in g.explain()


def test_periodic_gain_resolved_run_is_right_and_silent():
    g, ref, warned = _modulated(0.25, 3200)
    assert abs(g.G - ref) < 1e-6 * ref and not warned, (g.G, ref, g.step_change)
    assert g.method == "time stepping" and g.step_change <= GAIN_STEP_TOL


# ------------------------------------------------------------- the propagator of the pencil
#: Gains computed without Conatus: Orr-Sommerfeld-Squire / Rayleigh-Benard operator and its exponential
#: in 80-bit arithmetic at two resolutions (relative difference 2e-11 to 6e-8). (flow, T): G
ORACLE = {
    ("couette 1000", 117): 1184.5633390288235, ("couette 1000", 500): 0.1934506863901057,
    ("couette 1000", 3000): 7.055135967283585e-31,
    ("couette 10000", 1170): 118475.93981643915, ("couette 10000", 6000): 1.1769716635923229,
    ("couette 10000", 15000): 3.559538566201422e-11,
    ("poiseuille 2-D", 20): 31.792999360097557, ("poiseuille 2-D", 5000): 5.091214721044628e-07,
    ("poiseuille 3-D", 2000): 0.7840674297344434,
    ("boundary layer", 500): 1594.4454153164966, ("boundary layer", 10000): 82.34227258580431,
    ("tanh", 100): 2.0217698307710884e+16, ("tanh", 1500): 5.949749752224451e+240,
    ("rayleigh-benard", 1): 12.819387076339257, ("rayleigh-benard", 50): 7.493092198726749e-69,
    ("rayleigh-benard", 200): 8.635247648543593e-281,
}
_FLOWS = {      # base flow, walls, (kx, kz), Reynolds
    "couette 1000": (lambda y: y, (-1, 1), (0.035, 1.6), 1000.0),
    "couette 10000": (lambda y: y, (-1, 1), (0.0035, 1.6), 10000.0),
    "poiseuille 2-D": (lambda y: 1 - y * y, (-1, 1), (1.0, None), 5000.0),
    "poiseuille 3-D": (lambda y: 1 - y * y, (-1, 1), (0.0, 2.0), 3000.0),
    "boundary layer": (lambda y: 1 - np.exp(-y), (0, 20), (0.003, 0.6), 2000.0),
    "tanh": (lambda y: np.tanh(y), (-8, 8), (0.4, None), 500.0),
}


def _shear(flow, cc=1.0, ms=1.0, us=1.0, ps=1.0, tu=1.0):
    """Equation factors (cc continuity, ms momentum) and units (us velocity, ps pressure, tu time)."""
    U, walls, (kx, kz), Re = _FLOWS[flow]
    axes = dict(x=cn.periodic(2 * np.pi / (kx or 1.0), complex=True), y=cn.walls(*walls))
    if kz is not None:
        axes["z"] = cn.periodic(2 * np.pi / kz, complex=True)
    m = cn.Model(cn.Box(**axes), name="shear", nu=1 / Re, cc=cc, ms=ms, iu=1 / us, ip=1 / ps, tu=tu)
    m.velocity("u")
    m.pressure("p")
    m.given(U=U)
    m.equations("ms*iu*tu*dt(u) + ms*ip*grad(p) - ms*iu*nu*lap(u) = -ms*iu*U*dx(u) - ms*iu*(u@ey)*dy(U)*ex",
                "cc*iu*div(u) = 0")
    m.at("walls", u=0)
    return m.linearize(about={"u": 0, "p": 0}), (kx if kz is None else (kx, kz)), {}


def _convection(cc=1.0, ms=1.0, us=1.0, ps=1.0, te=1.0, ts=1.0, tu=1.0):
    """Rayleigh-Benard, Ra 1500 (stable); te: factor of the heat equation, ts: unit of temperature.
    The energy is that of the physical fields (weights 1/unit^2)."""
    kx = 3.117
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / kx, complex=True), y=cn.walls(0, 1)), name="RB", Ra=1500.0,
                 cc=cc, ms=ms, te=te, iu=1 / us, ip=1 / ps, it=1 / ts, tu=tu)
    m.velocity("u")
    m.pressure("p")
    m.scalar("th")
    m.equations("ms*iu*tu*dt(u) - ms*iu*lap(u) + ms*ip*grad(p) = ms*it*Ra*th*ey", "cc*iu*div(u) = 0",
                "te*it*tu*dt(th) - te*it*lap(th) = te*iu*u@ey")
    m.at("walls", u=0, th=0)
    return m.linearize(about={"u": 0, "p": 0, "th": 0}), kx, dict(fields={"u": us ** -2.0, "th": ts ** -2.0})


def _measured(problem, N, T):
    """(gain, whether it warned)."""
    lin, k, kw = problem
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = lin.optimal_gain(N, k=k, t0=0.0, T=float(T), steps=20, scheme="RK443", **kw)
    return g, any(issubclass(x.category, (CorrectnessWarning, ResolutionWarning)) for x in w)


@pytest.mark.parametrize("flow,N,T", [
    ("couette 1000", 64, 117), ("couette 1000", 64, 3000), ("couette 10000", 96, 1170),
    ("couette 10000", 96, 6000), ("couette 10000", 96, 15000), ("poiseuille 2-D", 96, 20),
    ("poiseuille 2-D", 96, 5000), ("poiseuille 3-D", 64, 2000), ("boundary layer", 96, 500),
    ("boundary layer", 96, 10000), ("rayleigh-benard", 48, 1), ("rayleigh-benard", 48, 50),
    ("rayleigh-benard", 48, 200), ("tanh", 160, 100), ("tanh", 160, 1500)])
def test_steady_gain_of_flows_against_the_80_bit_oracle(flow, N, T):
    """Review g53 pass 5: gains from 1e240 to 1e-280, slowest eigenvalue condition numbers 1 to 4700.
    Couette Re 10000 at T 15000 (condition number 4700, G decayed to 1e-11) scatters by up to 1.4e-6
    from one grid to another: 1e-5 there."""
    g, warned = _measured(_convection() if flow == "rayleigh-benard" else _shear(flow), N, T)
    ref = ORACLE[flow, T]
    limit = 1e-5 if (flow, T) == ("couette 10000", 15000) else 1e-6
    assert abs(g.G / ref - 1) < limit and not warned, (g.G, ref, g.rounding)


@pytest.mark.slow
@pytest.mark.parametrize("flow,N,T", [("couette 1000", 500, 117), ("couette 1000", 500, 3000),
                                      ("couette 10000", 256, 6000), ("couette 10000", 256, 15000),
                                      ("couette 10000", 400, 6000), ("rayleigh-benard", 400, 50)])
def test_steady_gain_on_fine_grids_against_the_80_bit_oracle(flow, N, T):
    """The rows where the exponential of the explicit generator failed (review g53 pass 5): Couette
    Re 10000 N 256 T 6000 was 6.5e-4 off with no warning, N 400 up to 4.3e-3; Rayleigh-Benard N 400
    T 50 gave 2.1e60 for 7.5e-69; Couette Re 1000 N 500 T 117 warned on a good value."""
    test_steady_gain_of_flows_against_the_80_bit_oracle(flow, N, T)


@pytest.mark.parametrize("scale", [1e-12, 3e-3, 300.0, 1e12])
@pytest.mark.parametrize("what", ["cc", "ms", "us", "ps", "tu"])
def test_steady_gain_does_not_depend_on_scales_and_units(what, scale):
    """Poiseuille with the continuity equation times 300 or momentum times 3e-3 gave G = 4e6 to 1e306
    for 6.79 (until 0.5.2 too). cc, ms: equation factors; us, ps, tu: units of velocity, pressure, time."""
    g, warned = _measured(_shear("poiseuille 2-D", **{what: scale}), 48, 20 * (scale if what == "tu" else 1))
    assert abs(g.G / 31.792999360097557 - 1) < 1e-6 and not warned, (g.G, g.rounding)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
@pytest.mark.parametrize("what", ["cc", "ms", "te", "us", "ps", "ts"])
def test_steady_gain_of_two_fields_does_not_depend_on_scales_and_units(what, scale):
    g, warned = _measured(_convection(**{what: scale}), 32, 1)
    assert abs(g.G / ORACLE["rayleigh-benard", 1] - 1) < 1e-8 and not warned, (g.G, g.rounding)


@pytest.mark.parametrize("N,T", [(48, 20.0), (48, 400.0), (192, 100.0)])
def test_steady_gain_of_lift_up_closed_form(N, T):
    """Non-normal case in closed form: v' = nu v'', u' = nu u'' - S v, both zero at y = +-1. On each
    Dirichlet mode the propagator is e^(-nu q^2 T) [[1, -S T], [0, 1]] (double eigenvalues, one
    eigenvector), so G = e^(-2 nu q^2 T) (2 + a^2 + a sqrt(a^2 + 4))/2 with a = S T, q = pi/2."""
    nu, S = 0.01, 3.0
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), nu=nu, S=S)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) - nu*dy(dy(u)) + S*v = 0", "dt(v) - nu*dy(dy(v)) = 0")
    m.at("walls", u=0, v=0)
    g, warned = _measured((m.linearize(about={"u": 0, "v": 0}), 0.0, dict(fields=("u", "v"))), N, T)
    a = S * T
    ref = np.exp(-2 * nu * (np.pi / 2) ** 2 * T) * (2 + a * a + a * np.sqrt(a * a + 4)) / 2
    assert abs(g.G / ref - 1) < 1e-9 and not warned, (g.G, ref, g.rounding)


@pytest.mark.parametrize("theta", [3.7, 1e5 + 0.4, 1e9])
def test_steady_gain_sees_a_fast_undamped_wave_beside_a_steady_mode(theta):
    """x' = 0 beside the rotation u' = 2 w v, v' = -w u/2 through the angle theta = w T: the propagator
    is [[cos, 2 sin], [-sin/2, cos]]. A step chosen without the wave would damp it and return G = 1."""
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), w=theta)
    for nm in ("x", "u", "v"):
        m.scalar(nm)
    m.equations("dt(x) = 0", "dt(u) = 2*w*v", "dt(v) = -w*u/2")
    g, warned = _measured((m.linearize(about={"x": 0, "u": 0, "v": 0}), 0.0, dict(fields=("x", "u", "v"))), 4, 1.0)
    c, s = np.cos(theta), np.sin(theta)
    ref = np.linalg.norm([[c, 2 * s], [-s / 2, c]], 2) ** 2
    assert ref > 1.5
    # the phase itself is known to eps w T only
    assert abs(g.G / ref - 1) < 1e-9 + 20 * np.finfo(float).eps * theta and not warned, (g.G, ref, g.rounding)


def test_steady_gain_outside_the_floating_point_range_is_refused():
    """dt(u) = +-u over T = 1000: G = e^(+-2000), neither inf nor 0."""
    for sign, power in (("", "868.6"), ("-", "-868.6")):
        m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)))
        m.scalar("u")
        m.equations(f"dt(u) = {sign}u")
        with pytest.raises(ResolutionError, match=power.replace(".", "[.]")):
            _measured((m.linearize(about={"u": 0}), 0.0, dict(fields=("u",))), 4, 1000.0)


def test_steady_gain_change_above_the_accuracy_is_warned_or_refused(monkeypatch):
    """.rounding is the measured change of G between two propagators; above GAIN_STEP_TOL a
    CorrectnessWarning gives it as a measured difference, not a bound; when no digit is common the gain
    is refused. Forced here by thresholds below rounding."""
    flow = _shear("couette 1000")
    monkeypatch.setattr(periodic, "GAIN_STEP_TOL", 1e-15)
    monkeypatch.setattr(periodic, "FRAME_OFFSET_ROUNDING", 0.0)
    g, warned = _measured(flow, 48, 500)
    assert warned and g.method == "exact" and "not a bound" in g.explain() and "warned" in g.explain()
    assert abs(g.G / ORACLE["couette 1000", 500] - 1) < 1e-6
    monkeypatch.setattr(periodic, "NO_DIGIT", 0.0)
    with pytest.raises(ResolutionError, match="no digit"):
        _measured(flow, 48, 500)


def _small(names, *eqs, **par):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), **par)
    for n in names:
        m.scalar(n)
    m.equations(*eqs)
    return m.linearize(about={n: 0 for n in names})


@pytest.mark.parametrize("q", [1e-100, 1e-20, 1e-13, 1e-12, 1e-6, 1.0, 1e6, 1e13, 1e20, 1e100])
def test_steady_gain_with_a_one_way_coupling_of_any_size(q):
    """dt(a) = -a + q b, dt(b) = -2 b (closed form). Both fields are in the energy: q <= 1e-12 and
    q >= 1e13 were refused with "some admissible states carry no energy" (review g53 pass 6)."""
    g, warned = _measured((_small("ab", "dt(a) = -a + q*b", "dt(b) = -2*b", q=q), 0.0,
                           dict(fields=("a", "b"))), 4, 1.0)
    e1, e2 = np.exp(-1.0), np.exp(-2.0)
    ref = np.linalg.norm([[e1, q * (e1 - e2)], [0, e2]], 2) ** 2
    assert abs(g.G / ref - 1) < 1e-11 and g.rounding < 1e-10 and not warned, (g.G, ref, g.rounding)


@pytest.mark.parametrize("q,r", [(1e-13, 1e-13), (1e13, 1e13), (1e13, 1e-13), (1e-13, 1e13), (1e40, 1e40)])
def test_steady_gain_with_a_chain_of_one_way_couplings(q, r):
    """dt(a) = -a + q b, dt(b) = -2 b + r c, dt(c) = -3 c: closed form by divided differences."""
    g, warned = _measured((_small("abc", "dt(a) = -a + q*b", "dt(b) = -2*b + r*c", "dt(c) = -3*c", q=q, r=r),
                           0.0, dict(fields=("a", "b", "c"))), 4, 1.0)
    e = np.exp([-1.0, -2.0, -3.0])
    E = [[e[0], q * (e[0] - e[1]), q * r * (e[0] - 2 * e[1] + e[2]) / 2], [0, e[1], r * (e[1] - e[2])],
         [0, 0, e[2]]]
    ref = np.linalg.norm(E, 2) ** 2
    assert abs(g.G / ref - 1) < 1e-10 and not warned, (g.G, ref, g.rounding)


@pytest.mark.parametrize("N", [32, 128])
@pytest.mark.parametrize("q", [0.0, 1e-9, 1e-4])
def test_steady_gain_of_a_passive_scalar_weakly_forced(q, N):
    """Couette flow carrying a scalar forced by -q v: for q^2 << 1 the gain is that of the scalar
    alone, 0.499756486 (time-stepped value of base/r9.0; review g53 pass 6). Refused for q = 1e-9
    at N 128 and 3e-7 off with a warning at N 32."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), q=q)
    m.velocity("u")
    m.pressure("p")
    m.scalar("c")
    m.given(U=lambda y: y)
    m.equations("dt(u) + grad(p) - lap(u) = -U*dx(u) - (u@ey)*dy(U)*ex", "div(u) = 0",
                "dt(c) - lap(c) = -U*dx(c) - q*(u@ey)")
    m.at("walls", u=0, c=0)
    g, warned = _measured((m.linearize(about={"u": 0, "p": 0, "c": 0}), 1.0,
                           dict(fields={"u": 1.0, "c": 1.0})), N, 0.1)
    assert abs(g.G / 0.499756486 - 1) < 1e-8 and g.rounding < 1e-9 and not warned, (g.G, g.rounding)


@pytest.mark.parametrize("q", [1e-13, 1.0, 1e13])
def test_an_unknown_without_energy_is_still_refused(q):
    """b evolves freely and forces a, but is not in the energy: the gain is unbounded."""
    with pytest.raises(OptionError, match="carry no energy"):
        _measured((_small("ab", "dt(a) = -a + q*b", "dt(b) = -2*b", q=q), 0.0, dict(fields=("a",))),
                  4, 1.0)


def _streamfunction():
    """Poiseuille Re 1000 (stable) as dt(lap(s)) with s = dy(s) = 0: the discrete operator has growing
    modes, rate +1780 at N 40 and growing with N."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), nu=1e-3)
    m.scalar("s")
    m.given(U=lambda y: 1 - y * y)
    m.equations("dt(lap(s)) - nu*lap(lap(s)) = -U*dx(lap(s)) + dy(dy(U))*dx(s)")
    m.at("walls", "s = 0", "dy(s) = 0")
    return m.linearize(about={"s": 0}), 1.0, dict(fields=("s",))


@pytest.mark.usefixtures("taus_in_T")
@pytest.mark.parametrize("N", [12, 24, 40, 64])
def test_overflow_by_spurious_modes_names_the_formulation(N):
    with pytest.raises(ResolutionError, match="spurious growing modes(.|\n)*velocity and vorticity"):
        _measured(_streamfunction(), N, 200.0)


@pytest.mark.parametrize("Ra,k,N", [(1720.0, 3.117, 10), (2000.0, 3.117, 6), (2000.0, 3.117, 8),
                                    (1e6, 31.3699, 16)])
def test_overflow_by_a_true_instability_is_not_called_spurious(Ra, k, N):
    """Rayleigh-Benard above onset (Ra 1707.76), marginal or under-resolved: the comparison with a
    coarser grid, which does not see the instability, called it spurious (review g53)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), y=cn.walls(0, 1)), name="RB", Ra=Ra)
    m.velocity("u")
    m.pressure("p")
    m.scalar("th")
    m.equations("dt(u) - lap(u) + grad(p) = Ra*th*ey", "div(u) = 0", "dt(th) - lap(th) = u@ey")
    m.at("walls", u=0, th=0)
    lin = m.linearize(about={"u": 0, "p": 0, "th": 0})
    with pytest.raises(ResolutionError, match="outside the floating-point") as e:
        _measured((lin, k, dict(fields=("u", "th"))), N, 1e6)
    assert "spurious" not in str(e.value)


@pytest.mark.usefixtures("taus_in_T")
@pytest.mark.parametrize("fails", ["build", "rate"])
def test_overflow_refusal_survives_a_failure_of_the_finer_grid(monkeypatch, fails):
    """The finer grid only completes the message: when its operator cannot be built, or its rate
    cannot be read, the plain refusal is raised, whatever the error was."""
    lin, k, kw = _streamfunction()
    if fails == "build":
        build = type(lin).periodic_operator

        def broken(self, N, **which):
            if N != 24:
                raise MemoryError("finer grid")
            return build(self, N, **which)
        monkeypatch.setattr(type(lin), "periodic_operator", broken)
    else:
        def unreadable(op, T):
            raise np.linalg.LinAlgError("no eigenvalue")
        monkeypatch.setattr(periodic, "_steady_growth_rate", unreadable)
    with pytest.raises(ResolutionError, match="outside the floating-point") as e:
        _measured((lin, k, kw), 24, 200.0)
    assert "spurious" not in str(e.value) and "a shorter T" in str(e.value)


def test_singular_equations_are_refused():
    """Two equations for one evolved unknown and none for the other: no evolution to compute."""
    M, L = np.diag([1.0, 0.0]), np.array([[1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(steady_propagator._SingularPencil):
        steady_propagator.PencilPropagator(M, L, np.array([0, 1]), np.array([], int), np.eye(2),
                                           np.eye(2)).survey(1.0)
