"""At a wall where the diffusion of q vanishes: a value beside the wall derivative of another unknown, and a condition on
the derivative where the drift leaves the domain."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sl
from scipy.special import jn_zeros
from test_value_at_a_degenerate_wall import FELLER, build, said, silent, slowest

import conatus as cn
from conatus.errors import BoundaryConditionError, CorrectnessWarning, RankError

NO_GROWTH = 1e-6            # a rate above this fraction of the slowest decay grows
SAME_RATE = 0.02           # of the slowest decay at two numbers of modes
STRONG = 0.1               # the same for a drift of 40 to 60, a fast decay in a thin layer


def pair(q_terms, w_equation, N=24, conditions=("q = 0", "w = 0"), mu=lambda z: z):
    """dt(q) = div(s grad(q)) + q_terms on 0 < z < 1, with the equation of w; the warnings on the correctness too."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.scalar("w")
    m.given(s=mu)
    m.equations(f"dt(q) - div(s*grad(q)) - ({q_terms}) = 0", w_equation)
    for place in ("bottom", "top"):
        for i, c in enumerate(conditions):
            m.at(place, c, into=i)          # each condition closes the equation of its unknown
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        sim = m.simulate(N, scheme="RK222", dt=1e-3)
    assert sim.plan._walls_not_read == []
    return sim, [str(h.message) for h in heard if issubclass(h.category, CorrectnessWarning)]


def largest(sim):
    g = sim.plan.matrices(sim.plan.groups[0])
    w = sl.eigvals(-g.L.toarray(), g.M.toarray())
    return w[np.isfinite(w) & (np.abs(w) < 1e12)].real.max()


@pytest.mark.parametrize("q_terms, w_equation", [
    ("3*dz(w)", "dt(w) - lap(w) = 0"),
    ("3*dz(w)", "dt(w) - lap(w) - 3*q = 0"),
    ("3*dz(w)", "dt(w) - lap(w) - 3*dz(q) = 0"),
    ("dz(dz(w))", "dt(w) - lap(w) - q = 0"),
    ("3*dz(w)", "dt(w) - div(s*grad(w)) - 3*q = 0"),
    ("3*dz(w)", "lap(w) - q = 0"),
    ("3*w", "dt(w) - lap(w) - 3*dz(q) = 0")])
def test_a_derivative_of_another_unknown_does_not_hide_the_refusal(q_terms, w_equation):
    conditions = ("q = 0", "w = 0") if "s*grad(w)" not in w_equation else ("q = 0", "dz(w) = 0")
    with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
        pair(q_terms, w_equation, conditions=conditions)


@pytest.mark.parametrize("d, grows", [(1.0, False), (0.6, False), (0.4, True), (-1.0, True)])
def test_a_cross_diffusion_changes_the_drift_and_is_said(d, grows):
    """With dz(w) in one equation and d w'' of q in the other the drift is 1 - d: the value holds up to 1/2. The check does
    not decide, and says so."""
    rates = []
    for N in (16, 32):
        sim, texts = pair("dz(w)", f"dt(w) - lap(w) - ({d})*lap(q) = 0", N)
        assert len(texts) == 1 and "not decided" in texts[0] and "holds w" in texts[0], texts
        rates.append(largest(sim))
    assert (rates[1] > 3 * rates[0] > 0) if grows else max(rates) < 0, rates


def test_the_doubt_says_small_where_the_coefficient_is_not_zero():
    texts = pair("dz(w) + dz(q)", "dt(w) - lap(w) - lap(q) = 0", mu=lambda z: 1e-4 + 0 * z, conditions=("dz(q) = 0", "w = 0"))[1]
    assert len(texts) == 1 and "is small" in texts[0] and "not decided" in texts[0] and "vanishes" not in texts[0], texts


def test_the_other_unknown_changes_nothing_where_the_coefficient_is_not_zero():
    for form in ("dt(w) - lap(w) - 3*dz(q) = 0", "dt(w) - lap(w) - lap(q) = 0"):
        assert pair("dz(w)", form, mu=lambda z: 1 + z)[1] == []


@pytest.mark.parametrize("p", [1.0, 5.0, 10.0 * (1 - 1e-9)])
def test_a_slope_is_silent_and_right_with_a_weak_drift(p):
    """From p = 1/2 on the solution is the one without a condition."""
    a, b = (slowest(silent(lambda s: s, FELLER.format(p=p), "dz(q) = 0", N=N, gap=1.0)) for N in (32, 64))
    assert a[0] < 0 and abs(a[0] / b[0] - 1) < SAME_RATE, (a, b)


@pytest.mark.parametrize("mu, p", [(lambda s: s, 20.0), (lambda s: s, 60.0), (lambda s: s * (1.5 - s), 40.0), (lambda s: s ** 2, 1.0),
                                   (lambda s: s ** 3, 0.3)], ids=["20", "60", "parabola", "square", "cube"])
def test_a_slope_where_a_strong_drift_leaves_is_refused(mu, p):
    form = FELLER.format(p=p)
    with pytest.raises(BoundaryConditionError, match="derivative of q at z = 0 cannot be imposed"):
        build(mu, form, "dz(q) = 0", gap=1.0)
    a, b = (slowest(silent(mu, form, "dz(dz(q)) = 0", N=N, gap=1.0)) for N in (96, 128))        # the way out of the message
    assert a[0] < -NO_GROWTH and abs(a[0] / b[0] - 1) < STRONG, (a, b)


@pytest.mark.parametrize("p", [10.0, 12.0])
def test_a_slope_between_the_two_limits_is_said_from_the_same_ratio_at_every_number_of_modes(p):
    """p = 10 exactly is silent, whatever the rounding; p = 12 decays at N = 16 and grows from N = 64 on."""
    for N in (16, 32, 64, 96):
        sim, texts = said(lambda s: s, FELLER.format(p=p), "dz(q) = 0", N=N, gap=1.0)
        assert len(texts) == (p > 10) and all("carries q out" in t for t in texts), texts
        assert slowest(sim)[0] < 0 or p > 10 and N > 16


def out_of_the_domain(mu, form, N, bottom="dz(q) = 0"):
    """The warnings of a drift that carries q out of the domain."""
    return [t for t in said(mu, form, bottom, N=N, gap=1.0)[1] if "carries q out" in t]


@pytest.mark.parametrize("b, limit", [(1e-9, None), (1e-4, None), (1e-2, 128), (0.1, 48)])
def test_a_weak_drift_out_of_a_double_zero_is_refused_only_where_modes_grow(b, limit):
    """A wall-normal velocity that is zero up to the residual of its solver harms nothing."""
    form = f"dt(q) - div(mu*grad(q)) - {b!r}*dz(q) = 0"
    for N in (16, 32, 64):
        if limit is None or N < limit / 2:
            assert out_of_the_domain(lambda s: s ** 2, form, N) == [] and slowest(silent(
                lambda s: s ** 2, form, "dz(q) = 0", N=N, gap=1.0))[0] < 0
    if limit == 48:
        with pytest.raises(BoundaryConditionError, match="derivative of q at z = 0 cannot be imposed"):
            build(lambda s: s ** 2, form, "dz(q) = 0", N=96, gap=1.0)
    silent(lambda s: s ** 2, f"dt(q) - mu*lap(q) + {b * 1e-5!r}*dz(q) = 0", "dz(dz(q)) = 0", N=32, gap=1.0)      # it enters


@pytest.mark.parametrize("mu, form", [
    (lambda s: 1e-4 + s ** 2, "dt(q) - mu*lap(q) - dz(q) = 0"), (lambda s: 1e-6 + s, "dt(q) - mu*lap(q) - 20*dz(q) = 0"),
    (lambda s: s, "dt(q) - 1e-3*lap(q) - dz(q) = mu")], ids=["square", "line", "constant"])
def test_a_small_coefficient_and_a_drift_that_leaves_are_said_with_the_modes_that_resolve_them(mu, form):
    N = 16
    text, = out_of_the_domain(mu, form, N)
    enough = int(text.split("raise N there to about ")[1].split(",")[0])
    assert enough > N and "is small where" in text
    if enough < 200:
        a, b = (slowest(silent(mu, form, "dz(q) = 0", N=n, gap=1.0))[0] for n in (enough, 3 * enough // 2))
        assert out_of_the_domain(mu, form, enough) == [] and max(a, b) < 0, (enough, a, b)


def test_a_coefficient_of_the_time_derivative_that_is_small_at_the_wall_acts_as_a_zero_one():
    """(d + s) dt(q) = s q'' + 20 q' decays as with d = 0 while the grid does not see d."""
    for d in (0.0, 1e-8, 1e-3):
        form = f"({d!r} + mu)*dt(q) - mu*lap(q) - 20*dz(q) = 0"
        sim = silent(lambda s: s, form, "dz(q) = 0", N=32, gap=1.0)
        assert out_of_the_domain(lambda s: s, form, 32) == [] and slowest(sim)[0] < 0


def test_a_strong_drift_with_the_value_names_the_same_way_out():
    with pytest.raises(BoundaryConditionError, match=r"dz\(dz\(q\)\) = 0"):
        build(lambda s: s, FELLER.format(p=20.0), gap=1.0)
    with pytest.raises(BoundaryConditionError, match=r"dz\(q\) = 0 gives the same solution"):
        build(lambda s: s, FELLER.format(p=2.0), gap=1.0)


def test_a_slope_that_holds_is_not_refused():
    """A drift into the domain; a coefficient that vanishes with that of dt(q) (a radius in 21 dimensions)."""
    silent(lambda s: s, FELLER.format(p=-20.0), "dz(q) = 0", gap=1.0)
    sim, texts = said(lambda s: s, "mu*dt(q) - mu*lap(q) - 20*dz(q) = 0", "dz(q) = 0", gap=1.0)
    assert not texts and slowest(sim)[0] < 0


FACTOR = "mu*dt(q) - mu*lap(q) - ({p!r})*dz(q) = 0"


@pytest.mark.parametrize("p", [-1.7, -2.0, -20.0])
def test_a_slope_that_the_equation_gives_already_is_refused(p):
    """s dt(q) = s q'' + p q' says q' = 0 at s = 0; the drift that enters needs the value."""
    with pytest.raises(BoundaryConditionError, match="q at z = 0 fixes nothing"):
        build(lambda s: s, FACTOR.format(p=p), "dz(q) = 0", gap=1.0)
    assert slowest(silent(lambda s: s, FACTOR.format(p=p), gap=1.0))[0] < 0             # the way out of the message
    with pytest.warns(CorrectnessWarning, match="q at z = 0 vanishes"):
        build(lambda s: s, FACTOR.format(p=p), "q - dz(q) = 0", gap=1.0)


def test_the_same_slope_with_a_weaker_drift_is_said():
    """At p = -1.4 the discrete problem gives the smooth solution at every N: a warning; from p = -1 up, nothing."""
    rates = []
    for N in (24, 48):
        sim, texts = said(lambda s: s, FACTOR.format(p=-1.4), "dz(q) = 0", N=N, gap=1.0)
        assert len(texts) == 1 and "fixes nothing" in texts[0], texts
        rates.append(slowest(sim)[0])
    assert abs(rates[1] / rates[0] - 1) < SAME_RATE, rates
    assert slowest(silent(lambda s: s, FACTOR.format(p=-0.9), "dz(q) = 0", gap=1.0))[0] < 0


def test_the_slope_in_the_steady_problem_is_right():
    """-s q'' - 20 q' = 1 gives (1 - s) / 20: the error falls like 1/N^2, nothing is refused."""
    error = []
    for N in (32, 64):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)))
        m.scalar("q")
        m.given(s=lambda z: z)
        m.equations("-s*lap(q) - 20*dz(q) = 1")
        m.at("bottom", "dz(q) = 0")
        m.at("top", "q = 0")
        q = np.sort(np.ravel(np.asarray(m.solve(N).grid("q"))))
        z = (1 - np.cos(np.pi * (np.arange(N) + 0.5) / N)) / 2
        error.append(np.abs(q - np.sort((1 - z) / 20)).max() * 20)
    assert error[1] < 0.5 * error[0] < 0.01, error


def curved(name, p, condition, N=(8, 24)):
    """dt(q) = mu lap(q) + p times the drift out of the wall at distance mu = 0; q = 0 at the other wall of the annulus."""
    if name == "disk":
        m = cn.Model(cn.Disk(1.0))
        mu, h = lambda phi, r: (1 - r * r) / 2 + 0 * phi, lambda phi, r: -p * r * r / 2 + 0 * phi
        walls = {"wall": condition}
    else:
        m = cn.Model(cn.Annulus(1.0, 2.0))
        mu, h = lambda phi, r: r - 1 + 0 * phi, lambda phi, r: p * r + 0 * phi
        walls = {"inner": condition, "outer": "q = 0"}
    m.scalar("q")
    m.given(mu=mu, h=h)
    m.equations("dt(q) - mu*lap(q) - grad(h)@grad(q) = 0")
    for place, c in walls.items():
        m.at(place, c)
    return m.simulate(N, scheme="RK222", dt=1e-3)


@pytest.mark.parametrize("name", ["annulus", "disk"])
def test_the_slope_on_a_curved_wall(name):
    """The message names no condition that a curved wall does not take (a second radial derivative)."""
    with pytest.raises(BoundaryConditionError, match="derivative of q .* cannot be imposed") as heard:
        curved(name, 25.0, "dr(q) = 0")
    assert "second derivative" not in str(heard.value) and "N^2 d / (b L)" in str(heard.value)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        assert curved(name, 5.0, "dr(q) = 0").plan._walls_not_read == []


def test_the_slope_on_a_mapped_wall():
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: 0 * x, top=lambda x: 1 + 0.1 * np.cos(x))))
    m.scalar("q")
    m.given(mu=lambda x, z: z + 0 * x)
    m.equations("dt(q) - mu*lap(q) - 25*dz(q) = 0")
    m.at("bottom", "dz(q) = 0")
    m.at("top", "q = 0")
    with pytest.raises(BoundaryConditionError, match="derivative of q .* cannot be imposed"):
        m.simulate((16, 16), scheme="RK222", dt=1e-3)


@pytest.mark.parametrize("condition", ["dz(q) = 0", "dz(dz(q)) = 0"])
def test_a_steady_problem_whose_drift_enters_leaves_the_value_free(condition):
    """-s q'' + q' / 2 = 1: 1 and s^(3/2) both solve the equation without a source."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(s=lambda z: z)
    m.equations("-s*lap(q) + 0.5*dz(q) = 1")
    m.at("bottom", condition)
    m.at("top", "q = 0")
    with pytest.warns(CorrectnessWarning, match="leaves free"):
        m.solve(24)


@pytest.mark.parametrize("definition", ["w - s*dz(q) = 0", "s*dz(q) - w = 0", "w - s*dz(q) - 0.3*q = 0",
                                        "2*w - 2*s*dz(q) = 0", "(1 + s)*w - (1 + s)*s*dz(q) = 0"])
def test_a_flux_as_an_unknown_does_not_hide_the_refusal(definition):
    """dt(q) = dz(w) with w = s dz(q) is dt(q) = div(s grad(q))."""
    def model(mu):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)))
        m.scalar("q")
        m.scalar("w")
        m.given(s=mu)
        m.equations("dt(q) - dz(w) = 0", definition)
        m.at("bottom", "q = 0", into=1)
        m.at("top", "w = 0", into=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", CorrectnessWarning)
            return m.simulate(24, scheme="RK222", dt=1e-3)
    with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
        model(lambda z: z)
    assert model(lambda z: 1 + z).plan._walls_not_read == []


SECOND = "dz(dz(q)) = 0"


@pytest.mark.parametrize("mu, equation", [
    (lambda s: s, FACTOR.format(p=-1.0)), (lambda s: s, FACTOR.format(p=-0.3)),
    (lambda s: s ** 2, "dt(q) - mu*lap(q) + dz(q) = 0"), (lambda s: s, "dt(q) - mu*lap(q) + 50*dz(q) = 0")],
    ids=["mass zero", "mass zero, weak", "square", "strong"])
def test_a_second_derivative_alone_is_refused_where_the_drift_enters(mu, equation):
    with pytest.raises(BoundaryConditionError, match="is not enough"):
        build(mu, equation, SECOND, gap=1.0)
    assert slowest(said(mu, equation, gap=1.0)[0])[0] < 0        # the value, the way out of the message


def test_a_second_derivative_alone_is_said_where_nothing_grows_and_the_value_stays_free():
    texts = said(lambda s: s, "dt(q) - mu*lap(q) + dz(q) = 0", SECOND, gap=1.0)[1]
    assert len(texts) == 1 and "is not enough" in texts[0], texts
    assert silent(lambda s: s, "dt(q) - mu*lap(q) - 12*dz(q) = 0", SECOND, gap=1.0) is not None      # it leaves
    assert silent(lambda s: 1 + s, "dt(q) - mu*lap(q) + dz(q) = 0", SECOND, gap=1.0) is not None     # nothing vanishes


def test_a_zero_flux_as_an_unknown_is_silent_and_right():
    """dt(q) = dz(w), w = s dz(q), w = 0 at s = 0 and q = 0 at s = 1: the slowest rate is -(j_01 / 2)^2."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.scalar("w")
    m.given(s=lambda z: z)
    m.equations("dt(q) - dz(w) = 0", "w - s*dz(q) = 0")
    m.at("bottom", "w = 0", into=0)
    m.at("top", "q = 0", into=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        sim = m.simulate(24, scheme="RK222", dt=1e-3)
    np.testing.assert_allclose(largest(sim), -(jn_zeros(0, 1)[0] / 2) ** 2, rtol=1e-8)


@pytest.mark.parametrize("mu, drift, short", [(lambda z: z ** 2, 1.0, None), (lambda z: np.tanh(3 * z) ** 2, 20.0, 24),
                                              (lambda z: z * (1.5 - z), 20.0, None), (lambda z: 1e-5 + z ** 2, 1.0, None)],
                         ids=["square", "tanh", "parabola", "small"])
def test_a_zero_flux_is_no_condition_on_the_slope_at_any_number_of_modes(mu, drift, short):
    """w = mu*dz(q) = 0 at the wall says nothing about dz(q) where mu is zero: its rounding was read as a slope. With 24 modes the
    series of tanh(3 z)^2 is short, and the judgement of the coefficients says so: the fourth rate is 5e-3 off, 1e-5 of itself."""
    for N in range(24, 97, 12):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)))
        m.scalar("q")
        m.scalar("w")
        m.given(s=mu)
        m.equations(f"dt(q) - dz(w) - {drift}*dz(q) = 0", "w - s*dz(q) = 0")
        m.at("bottom", "w = 0", into=0)
        m.at("top", "q = 0", into=1)
        with warnings.catch_warnings(record=True) as heard:
            warnings.simplefilter("always")
            assert largest(m.simulate(N, scheme="RK222", dt=1e-3)) < 0
        texts = [str(h.message) for h in heard if issubclass(h.category, CorrectnessWarning)]
        assert len(texts) == (N == short) and all("the growth rates by about" in t for t in texts), (N, texts)


@pytest.mark.parametrize("equations, conditions", [
    (["dt(q) - s*dz(w) - w = 0", "w - dz(q) = 0"], (("q = 0", 1), ("w = 0", 0))),
    (["dt(q) - s*lap(q) - w = 0", "w - dz(q) = 0"], (("q = 0", 0), ("q = 0", 0))),
    (["dt(q) - s*lap(q) - w = 0", "w - 20*dz(q) = 0"], (("dz(q) = 0", 0), ("q = 0", 0)))], ids=["gradient", "drift", "drift and slope"])
def test_a_gradient_or_a_drift_as_an_unknown_does_not_hide_the_refusal(equations, conditions):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.scalar("w")
    m.given(s=lambda z: z)
    m.equations(*equations)
    for place, (text, into) in zip(("bottom", "top"), conditions, strict=True):
        m.at(place, text, into=into)
    with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
        m.simulate(24, scheme="RK222", dt=1e-3)


def test_a_flux_condition_whose_coefficient_vanishes_is_said():
    """mu*dz(q) = 0 with mu = 0 at the wall is met by every smooth q: the rates are those of rounding times dz(q). The largest is
    80 with sin(s) and -1.35, the right one, with 2 sin(s/2) cos(s/2): the wall is named, then the run is refused."""
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        with pytest.raises(RankError, match="the rounding of a coefficient.* moves q"):
            build(lambda s: np.sin(s), "dt(q) - div(mu*grad(q)) = 0", "mu*dz(q) = 0", gap=1.0)
    texts = [str(h.message) for h in heard if str(h.message).startswith("the diffusion of")]
    assert len(texts) == 1 and "without this coefficient, dz(q) = 0" in texts[0], texts


@pytest.mark.parametrize("N", [48, 64, 96])
def test_a_coefficient_known_to_the_tail_of_its_series_is_judged_too(N):
    """s^3 exp(-3 s) has a slope of rounding at the wall, of either sign: it is no simple zero."""
    with pytest.raises(BoundaryConditionError, match="derivative of q at z = 0 cannot be imposed"):
        build(lambda s: s ** 3 * np.exp(-3 * s) / (1 + 2 * s), "dt(q) - mu*lap(q) - 0.1*dz(q) = 0", "dz(q) = 0", N=N, gap=1.0)


# ----------------------------------------------------------------------------------------------
# an integral or a trace of the unknown is one number for the whole height: it hides nothing of the above
# ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("q_terms, w_equation", [
    ("3*dz(w) + integ(q)", "dt(w) - lap(w) - 3*q = 0"),
    ("3*dz(w)", "dt(w) - lap(w) - integ(dz(dz(q))) = 0"),
    ("3*dz(w)", "dt(w) - lap(w) - s*dz(q)(z=right) = 0"),
    ("3*integ(dz(w))", "dt(w) - lap(w) - lap(q) = 0")])
def test_an_integral_beside_another_unknown_does_not_hide_the_refusal(q_terms, w_equation):
    with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
        pair(q_terms, w_equation)
    assert pair(q_terms, w_equation, mu=lambda z: 1 + z)[1] == []


def test_an_integral_leaves_the_doubt_about_a_cross_diffusion():
    texts = pair("dz(w) - integ(q)", "dt(w) - lap(w) - lap(q) - integ(w) = 0")[1]
    assert len(texts) == 1 and "not decided" in texts[0] and "holds w" in texts[0], texts


def with_flux(definition, conditions=("w = 0", "q = 0"), N=32, q_terms="dz(q) - integ(q)", mu=lambda z: z ** 2):
    """dt(q) = dz(w) + q_terms with the flux w as an unknown: one condition on each, at the bottom and at the top."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.scalar("w")
    m.given(s=mu)
    m.equations(f"dt(q) - dz(w) - ({q_terms}) = 0", f"{definition} = 0")
    for place, c in zip(("bottom", "top"), conditions, strict=True):
        m.at(place, c, into=0 if c[0] == "w" else 1)
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        sim = m.simulate(N, scheme="RK222", dt=1e-3)
    assert sim.plan._walls_not_read == []
    return sim, [str(h.message) for h in heard if "the diffusion of" in str(h.message)]


def test_a_zero_flux_as_an_unknown_beside_an_integral_is_no_slope():
    """Right where its coefficient vanishes: nothing is said, and the slowest rate stays."""
    rates = []
    for N in (32, 48):
        sim, texts = with_flux("w - s*dz(q)", N=N)
        assert texts == []
        rates.append(largest(sim))
    assert max(rates) < 0 and abs(rates[0] / rates[1] - 1) < SAME_RATE, rates


def test_a_flux_that_holds_an_integral_is_read():
    with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
        with_flux("w - s*dz(q) - integ(q)", ("q = 0", "w = 0"), mu=lambda z: z)


def test_a_slope_beside_an_integral():
    with pytest.raises(BoundaryConditionError, match="derivative of q at z = 0 cannot be imposed"):
        build(lambda s: s, "dt(q) - mu*lap(q) - 40*dz(q) + integ(q) = 0", "dz(q) = 0", gap=1.0)


@pytest.mark.parametrize("w_diffusion, decided", [("lap(w)", True), ("div(s*grad(w)) + integ(lap(w), x)", False)])
def test_the_waves_have_their_own_verdict(w_diffusion, decided):
    """The diffusion of q vanishes for the waves only. Their w is smooth with lap(w); with a diffusion that vanishes for them
    too, dz(q) comes back at the order of the drift."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.scalar("q")
    m.scalar("w")
    m.given(s=lambda z: z)
    m.equations("dt(q) - div(s*grad(q)) - integ(lap(q), x) - 3*dz(w) = 0", f"dt(w) - {w_diffusion.replace(' + ', ' - ')} - 3*dz(q) = 0")
    m.at("bottom", "q = 0", into=0)
    m.at("bottom", "dz(w) = 0", into=1)
    m.at("top", "q = 0", into=0)
    m.at("top", "w = 0", into=1)
    if decided:
        with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
            m.simulate((8, 24), scheme="RK222", dt=1e-3)
        return
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        m.simulate((8, 24), scheme="RK222", dt=1e-3)
    texts = [str(h.message) for h in heard if "the diffusion of" in str(h.message)]
    assert len(texts) == 1 and "not decided" in texts[0], texts
