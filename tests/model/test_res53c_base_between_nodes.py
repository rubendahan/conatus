"""A base state is judged between the grid points and between the sampled instants.

dt(u) = lap(u) + u*u about U: d_t = lap(d) + 2 U d, u = 0 on y = -1, 1, x periodic. For U = S(y) the
exponent of exp(i k x) is -k^2 + the leading eigenvalue of d_yy + 2 S; a term cos(2 pi m t) of zero
mean does not change it. Before, a base with a spike between the nodes gave the exponent of the base
without it from floquet, optimal_gain and resolvent, and 5 (1 + cos 4x) was the constant 10.
"""
import importlib.util
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline, PchipInterpolator

import conatus as cn
from conatus.errors import DiscretizationError, InputTypeError, UnderResolvedWarning
from conatus.resolution import BASE_PROBE_PHASES

EXACT_CONSTANT = 10 - 1 - (np.pi / 2) ** 2          # U = 5, k = 1


def _model():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), name="b")
    m.scalar("u")
    m.equations("dt(u) = lap(u) + u*u")
    m.at("walls", u=0)
    return m


def _about(U, **kw):
    return _model().linearize(about={"u": U}, base_residual="accept", **kw)


def _said(f):
    """(result, text of the warnings on the given data)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)
                 and "input data is not resolved" in str(x.message)]


def _leading(res):
    return float(np.real(res.values[res.order()[0]]))


def _log(res):
    return "\n".join(res.log) if hasattr(res, "log") else res.explain()


def spike(y):
    return 5 / 1e-4 / np.sqrt(np.pi) * np.exp(-((y - 0.0523) / 1e-4) ** 2)


def parabola(y):
    return 5 * (1 - y * y)


HILL = dict(method="hill", Nh=4, targets=[5.3], n_modes=1, tol=1e-10, fields=("u",))
GAIN = dict(t0=0.0, T=0.1, steps=40, scheme="RK443", fields=("u",))
PATHS = {
    "eigenvalues": lambda S: _about(lambda y: S(y)).eigenvalues(32, k=1.0),
    "gain": lambda S: _about(lambda y: S(y)).optimal_gain(32, k=1.0, **GAIN),
    "resolvent": lambda S: _about(lambda y: S(y)).resolvent(32, k=1.0, omega=0.0, n_modes=1, fields=("u",),
                                                            convention="exp(-i omega t)"),
    "floquet": lambda S: _about(lambda y, t: S(y) + np.cos(2 * np.pi * t), period=1.0).floquet(24, k=1.0, **HILL),
    "periodic gain": lambda S: _about(lambda y, t: S(y) + np.cos(2 * np.pi * t), period=1.0).optimal_gain(
        32, k=1.0, **GAIN),
}
if importlib.util.find_spec("conatus.nonmodal.resolvent") is None:       # not in the published package
    del PATHS["resolvent"]


@pytest.mark.parametrize("path", list(PATHS))
def test_every_path_judges_the_base_off_the_grid(path):
    out, said = _said(lambda: PATHS[path](lambda y: parabola(y) + spike(y)))
    assert len(said) == 1 and "given u0 along y" in said[0]
    assert "given u0 along y: misfit" in _log(out)
    out, said = _said(lambda: PATHS[path](parabola))
    assert not said and "sampled off the grid" in _log(out) and "represented" in _log(out)


def test_only_the_moving_part_of_the_base_is_unresolved():
    lin = _about(lambda y, t: parabola(y) + spike(y) * np.cos(2 * np.pi * t), period=1.0)
    assert _said(lambda: lin.floquet(24, k=1.0, **HILL))[1]


def test_expert_harmonics_are_judged():
    from conatus.discretize import discretize
    from conatus.floquet.hill_general import hill_from_plan
    from conatus.expert import EVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [Chebyshev(y, 24, (-1, 1), dealias=1)])
    u, U, s = Field("u", D), Field("U", D), Parameter("s", dtype=complex)
    pb = EVP([u], s)
    pb.add_equation((s * u - diff(diff(u, y), y) - U * u, 0))
    pb.add_bc((interp(u, y, -1), 0), (interp(u, y, 1), 0))

    def hill(S):
        return hill_from_plan(lambda ncc: discretize(pb, ncc=ncc), {U: {1: S, -1: S}}, Nh=2, omega=1.0, label="h")
    assert _said(lambda: hill(lambda y: parabola(y) + spike(y)))[1]
    assert not _said(lambda: hill(parabola))[1]


@pytest.mark.parametrize("U, kw", [
    (lambda x, y: 5 * (1 + np.cos(4 * x)) + 0 * y, dict(N=16, k=1.0)),
    (lambda x, y: 5 * (1 + np.cos(16 * x)) + 0 * y, dict(N=(16, 16), k=0.0)),
    (lambda x, y: 10 * np.sin(x) + 0 * y, dict(N=16, k=0.0)),               # N_x = 2: zero at both nodes
    (lambda x, y: 10 * np.sin(2 * x) * (1 - y * y), dict(N=16, k=1.0)),
    (lambda x, y: 5 * (1 + np.cos(x)) + 0 * y, dict(N=16, k=1.0)),          # seen on the grid
    (lambda x, y: 5 + np.exp(-((x - 0.3) / 1e-3) ** 2) + 0 * y, dict(N=16, k=1.0)),       # narrow
    (lambda x, y: 5 + np.sin(2 * x) * np.exp(-((y - 0.9) / 0.02) ** 2), dict(N=64, k=1.0)),    # local in y
])
def test_a_base_varying_along_a_fourier_direction_is_refused(U, kw):
    for run in (lambda: _about(U).eigenvalues(**kw), lambda: _about(U).optimal_gain(**kw, **GAIN)):
        with pytest.raises(DiscretizationError, match="base state u varies along x.*couples wavenumbers") as e:
            run()
        assert "does not depend on x" in str(e.value) and "simulate" in str(e.value)


def _wave(f, K):
    return lambda x, y, t: f(K * x - 2 * np.pi * t) * (1 - y * y)


def test_a_travelling_wave_varies_along_x():
    """The amplitudes |U_m| of cos(x - 2 pi t) are constant along x: about half of these returned a
    gain with every default, and another one when the wave was shifted along x."""
    for wave in (np.cos, np.sin):
        for K, k in ((1, 0.0), (1, 1.0), (4, 1.0)):
            lin = _model().linearize(about={"u": _wave(wave, K)}, period=1.0)
            with pytest.raises(DiscretizationError, match="varies along x"):
                lin.floquet(12, k=k, **HILL)
            with pytest.raises(DiscretizationError, match="varies along x"):
                lin.optimal_gain(12, k=k, **GAIN)


def _boxed(U, walls=True, **kw):
    """The model on a box with a second periodic direction z (and y periodic without walls)."""
    y = cn.walls(-1, 1) if walls else cn.periodic(2 * np.pi)
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=y, z=cn.periodic(2 * np.pi)), name="b3")
    m.scalar("u")
    m.equations("dt(u) = lap(u) + u*u")
    if walls:
        m.at("walls", u=0)
    return m.linearize(about={"u": U}, base_residual="accept", **kw)


CELLS = {
    "sin sin": lambda x, y, z: np.sin(2 * x) * np.sin(2 * z) * (1 - y * y),
    "sin sin T8": lambda x, y, z: np.sin(2 * x) * np.sin(2 * z) * np.cos(8 * np.arccos(y)),   # 0 at the 8 nodes
    "sin(2x) sin(2z) in one corner": lambda x, y, z: np.sin(2 * x) * np.sin(2 * z) * np.exp(-((y - 0.9) / 0.05) ** 2),
    "oblique": lambda x, y, z: np.sin(2 * (x - z)) * np.sin(2 * (x + z)) * (1 - y * y),
}


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("moving", [False, True])
def test_a_cellular_base_hidden_at_the_nodes_of_both_directions(cell, moving):
    """sin 2x sin 2z is zero for every x when z stays on its nodes: G = 2.377, that of 5 (1 - y^2)."""
    f = CELLS[cell]
    if moving:
        lin = _boxed(lambda x, y, z, t: 5 * (1 - y * y) + 5 * f(x, y, z) * np.cos(2 * np.pi * t), period=1.0)
    else:
        lin = _boxed(lambda x, y, z: 5 * (1 - y * y) + 5 * f(x, y, z))
    with pytest.raises(DiscretizationError, match="varies along x, z"):
        lin.optimal_gain(8, k=(1.0, 1.0), **GAIN)


@pytest.mark.parametrize("U", [lambda x, y, z: 5 + np.sin(2 * x) * np.sin(2 * y) * np.sin(2 * z),
                               lambda x, y, z: 5 + np.sin(2 * x) * np.sin(2 * (z - y))])
def test_a_product_of_three_periodic_factors(U):
    with pytest.raises(DiscretizationError, match="varies along x, y, z"):
        _boxed(U, walls=False).optimal_gain((4, 4, 4), k=(1.0, 1.0, 1.0), **GAIN)


def test_a_base_that_vanishes_at_the_probed_instants():
    def U(x, y, t):
        return 5 * np.cos(x) * (1 - y * y) * np.prod([np.sin(np.pi * (t - p)) ** 2 for p in BASE_PROBE_PHASES])
    with pytest.raises(DiscretizationError, match="varies along x"):
        _model().linearize(about={"u": U}, period=1.0).optimal_gain(12, k=1.0, **GAIN)


@pytest.mark.parametrize("bump", [
    lambda y: np.exp(-((y - np.cos(np.pi * 10.5 / 32)) / 2e-3) ** 2),             # on a node of y
    lambda y: np.exp(-(1 - y) / 1e-4)])                                          # a wall layer
def test_a_variation_that_sits_on_a_node_of_the_other_direction(bump):
    with pytest.raises(DiscretizationError, match="varies along x"):
        _about(lambda x, y: 5 * (1 - y * y) + np.sin(2 * x) * bump(y)).optimal_gain(32, k=1.0, **GAIN)


@pytest.mark.parametrize("U", [lambda x, y: 5 + 0 * x * y,
                               lambda x, y: 5 * (np.cos(x) ** 2 + np.sin(x) ** 2) + 0 * y,
                               lambda x, y: 5 + 0 * y])
def test_a_base_constant_to_rounding_stays_constant(U):
    lin = _about(U)
    assert _leading(lin.eigenvalues(16, k=1.0)) == pytest.approx(EXACT_CONSTANT, abs=1e-9)
    assert any("constant along x" in n for n in lin.notes)


def test_a_base_that_holds_a_generator_is_not_called_between_the_nodes(rng):
    lin = _about(lambda x, y: 5 + 0 * x * y + 0 * rng.random())
    assert _leading(lin.eigenvalues(16, k=1.0)) == pytest.approx(EXACT_CONSTANT, abs=1e-9)
    assert any("holds a random generator" in n for n in lin.notes)


@pytest.mark.parametrize("m", [17, 20, 32, 40, 63, 64, 65, 96, 127, 128, 130])
def test_a_fast_harmonic_is_refused_by_name(m):
    lin = _about(lambda y, t: parabola(y) + 3 * np.cos(2 * np.pi * m * t), period=1.0)
    with pytest.raises(InputTypeError, match=rf"harmonic m = {m} of") as e:
        lin.floquet(16, k=1.0, **HILL)
    assert "64 instants" in str(e.value) and f"period = 1/{m}" in str(e.value)


def test_a_fast_harmonic_beside_a_slow_one():
    lin = _about(lambda y, t: parabola(y) * (1 + np.cos(2 * np.pi * t) + 0.05 * np.cos(2 * np.pi * 64 * t)), period=1.0)
    with pytest.raises(InputTypeError, match="harmonic m = 64 of") as e:
        lin.floquet(16, k=1.0, **HILL)
    assert "stop at |m| = 16" in str(e.value)


@pytest.mark.parametrize("ms, named", [((40, 60), 40), ((17, 34, 51), 17), ((64, 128), 64)])
def test_the_slowest_of_several_fast_harmonics_is_named(ms, named):
    lin = _about(lambda y, t: parabola(y) + sum(np.cos(2 * np.pi * m * t) for m in ms), period=1.0)
    with pytest.raises(InputTypeError, match=f"harmonic m = {named} of"):
        lin.floquet(16, k=1.0, **HILL)


def _time_said(lin, *a, **kw):
    """(leading exponent, the warnings on the time harmonics)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = lin.floquet(*a, **kw).leading
    return float(np.real(out)), [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)
                                 and "is not resolved in t" in str(x.message)]


def _oscillator(c):
    """a' = lap a + b, b' = lap b - c(t) a: exponent -k^2 - (pi/2)^2 + that of a'' = -c(t) a."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), name="o")
    for n in "abc":
        m.scalar(n)
    m.equations("dt(a) = lap(a) + b", "dt(b) = lap(b) - c*a", "dt(c) = lap(c)")
    m.at("walls", a=0, b=0, c=0)
    return m.linearize(about={"a": 0, "b": 0, "c": lambda y, t: c(t) + 0 * y}, period=1.0, base_residual="accept")


def _ode_exponent(c):
    def rate(t, Y):
        return np.concatenate([Y[2:], -c(t) * Y[:2]])
    M = solve_ivp(rate, (0, 1), np.eye(2).ravel(), method="DOP853", rtol=1e-12, atol=1e-13, max_step=1 / 128)
    return -1 - (np.pi / 2) ** 2 + float(np.log(np.abs(np.linalg.eigvals(M.y[:, -1].reshape(2, 2))).max()))


def _shaken(m):
    """The exponent of a'' = -c a is 3 for c = -9; a term this large in A / m changes it by 0.5 to 0.9."""
    return lambda t: -9 + 6 * np.pi * m * np.cos(2 * np.pi * m * t + 0.3)


MONODROMY = dict(k=1.0, fields=("a", "b", "c"), method="monodromy", scheme="RK443", n_modes=1)


@pytest.mark.parametrize("m", [1, 2, 3, 5, 8, 12, 16])
def test_every_harmonic_up_to_16_has_its_effect(m):
    exact = _ode_exponent(_shaken(m))
    assert abs(exact - _ode_exponent(lambda t: -9.0)) > 0.4                  # the case depends on it
    got, said = _time_said(_oscillator(_shaken(m)), 12, steps=max(400, 100 * m), **MONODROMY)
    assert got == pytest.approx(exact, abs=1e-3) and not said


def _sum(amplitudes, phases):
    return lambda t: sum(a * np.cos(2 * np.pi * (m + 1) * t + p) for m, (a, p) in enumerate(zip(amplitudes, phases, strict=True)))


WAVES = {
    "cos": _sum([1.0], [0.0]),
    "harmonics 1 and 2": _sum([1.0, 1.0], [0.0, -np.pi / 2]),
    "harmonic 3": _sum([0, 0, 1.0], [0, 0, 0]),
    "1 and 0.3 of 3": _sum([1.0, 0, 0.3], [0, 0, 0]),
    "pulse": _sum([1.0, 0.9, 0.6, 0.4, 0.25, 0.15], [0, 0.4, 0.9, 1.3, 1.8, 2.2]),
    "exp(cos)": lambda t: np.exp(np.cos(2 * np.pi * t) - 1),
    "8 harmonics": _sum([1 / (m + 1) ** 2 for m in range(8)], [0.3 * m for m in range(8)]),
}


def _table(f, phases, kind):
    ts = np.arange(phases + 1) / phases
    v = f(ts)
    v[-1] = v[0]
    if kind == "linear":
        return lambda t: np.interp(t % 1.0, ts, v)
    g = CubicSpline(ts, v, bc_type="periodic") if kind == "cubic" else PchipInterpolator(ts, v)
    return lambda t: float(g(t % 1.0))


@pytest.mark.parametrize("wave", WAVES)
def test_a_table_in_time(wave):
    """A table of 64 phases passes through the instants read: the harmonics are those of the flow, the
    exponent too. Its distance to them between the phases (up to 0.1) is not a reason to refuse it."""
    def of(f):
        return _time_said(_oscillator(lambda t: -9 + 30 * f(t)), 8, steps=400, **MONODROMY)
    ref, said = of(WAVES[wave])
    assert not said
    for phases in (64, 128):
        for kind in ("linear", "pchip", "cubic"):
            got, said = of(_table(WAVES[wave], phases, kind))
            assert got == pytest.approx(ref, abs=1e-6), (phases, kind)
            assert said or kind != "linear", (phases, kind)
            assert not (said and kind == "cubic" and wave == "cos"), (phases, said)


def test_no_accuracy_is_stated_beyond_that_of_the_base():
    """A cubic table of 64 phases, harmonics 1 and 2: silent, but its harmonics are known to 2e-6 only."""
    def c(t):
        return -9 + 4 * np.pi * np.cos(2 * np.pi * t) + 8 * np.pi * np.cos(4 * np.pi * t)
    ts = np.arange(65) / 64
    spline = CubicSpline(ts, c(np.r_[ts[:-1], 0]), bc_type="periodic")
    hill = dict(k=1.0, fields=("a", "b", "c"), method="hill", Nh=10, targets=[-1.0], n_modes=1, tol=1e-10)
    gain = dict(k=1.0, fields=("a", "b", "c"), t0=0.0, T=0.5, steps=400, scheme="RK443")
    for base, known in ((c, False), (lambda t: float(spline(t % 1.0)), True)):
        fl = _oscillator(base).floquet(12, **hill)
        mono = _oscillator(base).floquet(12, steps=400, **MONODROMY)
        g = _oscillator(base).optimal_gain(12, **gain)
        for res in (fl, mono):
            line = res.details.get("estimated error of the leading exponent", "")
            assert bool(line) == known and (line in res.explain())
            assert not known or 4e-6 < float(line.split("(")[1].split()[0]) < 1e-3
        assert ("Estimated relative error of G" in g.explain()) == known


def test_a_weak_fast_harmonic_folded_onto_the_mean_is_warned():
    lin = _about(lambda y, t: parabola(y) * (1 + 1e-3 * np.cos(2 * np.pi * 64 * t)), period=1.0)
    assert len(_time_said(lin, 16, k=1.0, **HILL)[1]) == 1


def test_a_harmonic_in_step_with_both_samplings_is_warned():
    lin = _about(lambda y, t: parabola(y) * (1 + 0.1 * np.cos(2 * np.pi * 64 * 1021 * t)), period=1.0)
    (text,) = _time_said(lin, 16, k=1.0, **HILL)[1]
    assert "differs by more than 0.01" in text


def test_a_base_that_raises_on_the_second_reading_says_one_thing():
    second = {j / 1021 for j in range(1, 1021)}

    def c(t):
        if t in second:
            raise ValueError
        return float(np.interp(t % 1.0, np.arange(65) / 64, np.cos(2 * np.pi * np.arange(65) / 64)))
    (text,) = _time_said(_about(lambda y, t: parabola(y) * (1 + c(t)), period=1.0), 16, k=1.0, **HILL)[1]
    assert "raises ValueError" in text and "they change by" not in text


def test_a_pulse_between_the_instants_is_said():
    """Narrow, it changes the harmonics by 1.8e-3 of the largest: a warning. 30 times as high: refused."""
    def U(y, t, height=1.0):
        return parabola(y) * (1 + height * np.exp(-((np.mod(t, 1.0) - 0.5078) / 1e-3) ** 2))
    assert len(_time_said(_about(lambda y, t: U(y, t), period=1.0), 16, k=1.0, **HILL)[1]) == 1
    with pytest.raises(InputTypeError, match="is not resolved in t"):
        _about(lambda y, t: U(y, t, 30.0), period=1.0).floquet(16, k=1.0, **HILL)


def test_the_proposed_period_gives_the_exponent():
    lin = _about(lambda y, t: parabola(y) + 3 * np.cos(2 * np.pi * 64 * t), period=1 / 64)
    ref = _leading(_about(parabola).eigenvalues(24, k=1.0))
    fl = lin.floquet(24, k=1.0, **{**HILL, "targets": [ref]})
    assert float(np.real(fl.leading)) == pytest.approx(ref, abs=1e-6)
    assert any("other instants" in n for n in lin.notes)
