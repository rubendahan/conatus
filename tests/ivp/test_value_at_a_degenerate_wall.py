"""A value imposed at a wall where the diffusion vanishes: refused when the equation cannot hold it, said when the
equation gives the wall value itself or when the grid does not resolve the layer, silent otherwise."""
import re
import sys
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import scipy.linalg as sl
import scipy.optimize as so
import scipy.special as sp

import conatus as cn
from conatus.discretize import conditioning
from conatus.errors import BoundaryConditionError, CorrectnessWarning, RankError

DIV, LAP = "dt(q) - div(mu*grad(q)) = 0", "dt(q) - mu*lap(q) = 0"


def build(mu, form=DIV, bottom="q = 0", top="q = 0", N=24, gap=2.0, unit=1.0, walls=None, options=None, **given):
    """The simulation of ``form`` on 0 < z < gap, ``mu`` a function of s = z / gap."""
    m = cn.Model(cn.Box(z=walls or cn.walls(0, gap)))
    m.scalar("q")
    m.given(mu=lambda z: unit * mu(z / gap), **given)
    m.equations(form)
    m.at("bottom", bottom)
    m.at("top", top)
    return m.simulate(N, scheme="RK222", dt=1e-3, **options or {})


def read(sim):
    """The simulation, whose walls the check could read: silence is then a verdict."""
    assert sim.plan._walls_not_read == []
    return sim


def silent(*args, **kw):
    """The simulation, of whose walls the check says nothing (the rounding of a coefficient is another warning)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "the diffusion of", CorrectnessWarning)
        return read(build(*args, **kw))


@pytest.mark.parametrize("gap, unit", [(2.0, 1.0), (1e-6, 1e-9), (1e5, 1e7)])
def test_refused_where_the_value_cannot_hold(gap, unit):
    """In any unit of length and diffusion, at either wall, with the derivative of the coefficient written out."""
    for mu, form in ((lambda s: s, DIV), (lambda s: 4 * s * (1 - s), DIV), (lambda s: 1 - s, DIV),
                     (lambda s: s, "dt(q) - mu*lap(q) - dz(mu)*dz(q) = 0"),
                     (lambda s: s, "2*dt(q) - dz(3*mu*dz(q)) + q = 0")):
        with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
            build(mu, form, gap=gap, unit=unit)


@pytest.mark.parametrize("N", [16, 257, 512])
def test_rounding_hides_nothing_on_a_fine_grid(N):
    """The zero at the wall is found from the coefficients of the series, whose rounding must not grow with N."""
    for mu in (lambda s: s, lambda s: 4 * s * (1 - s)):
        with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
            build(mu, N=N)
    with pytest.warns(CorrectnessWarning, match="is small but not zero"):
        build(lambda s: 1e-8 + s, N=N)


def test_the_wall_is_named():
    with pytest.raises(BoundaryConditionError, match="q at z = 2 "):
        build(lambda s: 1 - s)
    with pytest.raises(BoundaryConditionError, match="q at z = 0 "):
        build(lambda s: s)


def test_no_slip_and_the_tangential_component():
    """No-slip is refused; a wall the flow only does not cross is not a value of the tangential velocity."""
    def flow(**wall):
        m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(0, 1)))
        m.velocity("u")
        m.pressure("p")
        m.given(mu=lambda z: z)
        m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0")
        m.at("bottom", **wall)
        m.at("top", u=0)
        return m.simulate((8, 24), scheme="RK222", dt=1e-3)
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        flow(u=0)
    flow(u=cn.free_slip)


def slowest(sim):
    """The three largest rates of the discrete problem."""
    g = sim.plan.matrices(sim.plan.groups[0])
    w = sl.eigvals(-g.L.toarray(), g.M.toarray())
    return np.sort(w[np.isfinite(w) & (np.abs(w) < 1e12)].real)[::-1][:3]


def bessel_zero(nu):
    x = np.linspace(1e-3, 8, 4000)
    y = sp.jv(nu, x)
    i = np.nonzero(y[:-1] * y[1:] < 0)[0][0]
    return so.brentq(lambda t: sp.jv(nu, t), x[i], x[i + 1])


def said(*args, **kw):
    """The simulation and what the check of its walls says (the rounding of a coefficient is another warning, and another
    refusal: it is lifted here, see test_the_powers_whose_rates_are_lost_are_refused)."""
    with warnings.catch_warnings(record=True) as heard, mock.patch.object(conditioning, "RUN_REFUSED", np.inf):
        warnings.simplefilter("always")
        sim = read(build(*args, **kw))
    return sim, [str(w.message) for w in heard if issubclass(w.category, CorrectnessWarning)
                 and str(w.message).startswith("the diffusion of")]


ROUGH = {"ncc_tail_tol": 0.9}         # a power that is no integer is refused as not resolved on most grids
FELLER = "dt(q) - mu*lap(q) - ({p!r})*dz(q) = 0"        # s q'' + p q', solutions like 1 and s^(1 - p) at s = 0


@pytest.mark.parametrize("p", [0.5, 0.5 * (1 - 1e-12), 0.5 * (1 + 1e-12), 0.6, 0.75, 0.9])
def test_a_value_that_polynomials_do_not_reach_is_refused(p):
    """The equation holds q = 0 at s = 0, the discrete problem does not: at p = 1/2 it gives the slowest rate -(pi/4)^2
    of the problem without the condition instead of -(pi/2)^2, above it modes that grow."""
    for unit in (1.0, 3e-7, 1e9):
        with pytest.raises(BoundaryConditionError, match="(?s)q at z = 0 cannot be represented here.*2\\*sqrt"):
            build(lambda s: s, FELLER.format(p=p * unit), gap=1.0, unit=unit)
    with pytest.raises(BoundaryConditionError, match="q at z = 1 cannot be represented here"):
        build(lambda s: 1 - s, FELLER.format(p=-p), gap=1.0)
    silent(lambda s: s, FELLER.format(p=p), gap=1.0, bottom="dz(q) = 0")
    with pytest.warns(CorrectnessWarning, match="q at z = 0 vanishes"):
        build(lambda s: s, FELLER.format(p=p), gap=1.0, bottom="q - dz(q) = 0")


def names_power(text, a):
    """The warning of a power, read to 1 % from the grid."""
    found = re.search(r"goes to zero like the power ([0-9.]+) of the distance", text)
    return bool(found) and abs(float(found.group(1)) / a - 1) < 0.011


def test_the_two_problems_at_one_half():
    """z = x^2 / 4 makes q_xx of z q'' + q'/2. dz(q) = 0 at z = 0 gives the smooth problem, rate -(pi/4)^2."""
    w = slowest(silent(lambda s: s, FELLER.format(p=0.5), gap=1.0, bottom="dz(q) = 0", N=32))
    np.testing.assert_allclose(w[0], -(np.pi / 4) ** 2, rtol=1e-6)


@pytest.mark.parametrize("p, N, figure", [(0.1, 24, "0.02"), (0.25, 24, "0.07"), (0.25, 64, "0.02"), (0.45, 64, "0.4"),
                                          (0.48, 64, None), (0.49, 64, None), (0.499, 64, None)])
def test_a_value_that_is_reached_slowly_says_how_wrong(p, N, figure):
    """The slowest rate -(j / 2)^2, j the first zero of J_(1-p): no growing mode, and an error below what is said."""
    sim, texts = said(lambda s: s, FELLER.format(p=p), gap=1.0, N=N)
    assert len(texts) == 1 and "look converged long before" in texts[0], texts
    size = f"of about {figure} times the answer" if figure else "as large as the answer itself"
    assert size in texts[0], texts
    exact = -(bessel_zero(1 - p) / 2) ** 2
    assert abs(slowest(sim)[0] / exact - 1) < (float(figure) if figure else 1.0)


def test_a_complex_equation_says_how_wrong_too():
    """The imaginary part of the drift turns the solution near the wall and does not change its size. It was dropped with a
    ComplexWarning, from a figure that it had multiplied by a cosine."""
    def figure(p):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)))
        m.scalar("q")
        m.given(mu=lambda z: z)
        m.eigenvalue("s", growth="real")
        m.equations(FELLER.format(p=p).replace("dt(q)", "s*q"))
        m.at("walls", q=0)
        with warnings.catch_warnings(record=True) as heard, mock.patch.object(conditioning, "RATE_REFUSED", np.inf):
            warnings.simplefilter("always")
            m.eigenvalues(N=24)
        assert not [w for w in heard if issubclass(w.category, np.exceptions.ComplexWarning)]
        texts = [str(w.message) for w in heard if "look converged long before" in str(w.message)]
        assert len(texts) == 1, texts
        return float(re.search("of about (.*) times the answer", texts[0])[1])
    assert figure(0.1) == 0.02
    assert figure(0.1 + 0.4j) == pytest.approx(0.0116, abs=0.002)       # 4 N^-1.8 / |1 - 2 p|


@pytest.mark.parametrize("p", [-0.01, -0.5, -1.5])
def test_a_drift_into_the_domain_is_silent_and_right(p):
    w = slowest(silent(lambda s: s, FELLER.format(p=p), gap=1.0, N=32))
    np.testing.assert_allclose(w[0], -(bessel_zero(1 - p) / 2) ** 2, rtol=1e-3)


@pytest.mark.parametrize("N", [24, 65, 96, 128])
def test_a_power_of_the_distance_that_is_no_integer(N):
    """div(s^a grad q): modes that grow for a = 0.75 to 1.75, none for 0.5 (slow) and 2.5 (the equation gives the wall
    value itself, as for s^2). mu*lap(q) never grew."""
    for a in (0.75, 1.25, 1.5, 1.75):
        sim, texts = said(lambda s, a=a: s ** a, gap=1.0, N=N, options=ROUGH)
        assert slowest(sim)[0] > 0 or (a, N) == (0.75, 128)     # its growing mode is gone on fine grids
        assert len(texts) == 1 and names_power(texts[0], a), texts
        silent(lambda s, a=a: s ** a, gap=1.0, N=N, bottom="dz(q) = 0", options=ROUGH)
    sim, texts = said(lambda s: s ** 0.5, gap=1.0, N=N, options=ROUGH)
    assert len(texts) == 1 and f"of about {4 / N:.1g} times the answer" in texts[0], texts
    assert abs(slowest(sim)[0] / -(0.75 * bessel_zero(1 / 3)) ** 2 - 1) < 4 / N
    for a in (2.5, 3.5):
        sim, texts = said(lambda s, a=a: s ** a, gap=1.0, N=N, options=ROUGH)
        assert slowest(sim)[0] < 0
        assert len(texts) == 1 and "the equation itself gives the value" in texts[0], texts
    assert slowest(silent(lambda s: s ** 1.5, LAP, gap=1.0, N=N, options=ROUGH))[0] < 0


@pytest.mark.parametrize("a, N", [(1.25, 128), (1.5, 96), (1.5, 128), (1.75, 65), (1.75, 96), (1.75, 128)])
def test_a_power_that_the_grid_accepts_is_warned(a, N):
    """Without any option: growing rates 1 to 900 with nothing said, when the coefficient was read on its own grid."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(r=lambda z: np.abs(z) ** a)
    m.equations("dt(q) - dz(r*dz(q)) = 0")
    m.at("walls", "q = 0")
    # at a = 1.75, N = 65 the coefficients are then refused: the next test
    with pytest.warns(CorrectnessWarning, match="q at z = 0, where") as heard, \
            mock.patch.object(conditioning, "RUN_REFUSED", np.inf):
        sim = read(m.simulate(N, scheme="RK222", dt=1e-3))
    assert any(names_power(str(w.message), a) for w in heard)
    assert slowest(sim)[0] > 0


@pytest.mark.parametrize("a, right", [(0.5, True), (0.75, False), (1.25, False), (1.5, False), (1.75, False)])
def test_the_powers_whose_rates_are_lost_are_refused(a, right):
    """div(s^a grad q), q = 0, 24 modes: the series of s^a is cut where it is not small. The false growing modes (139, 60, 10
    and 0.5 for a = 0.75 to 1.75) are refused; a = 0.5, 2 % off for its own slow convergence, is not, nor any with
    dz(q) = 0 there, at most 6 % off."""
    def run(**kw):
        return build(lambda s: s ** a, gap=1.0, N=24, options=ROUGH, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CorrectnessWarning)
        if right:
            assert abs(slowest(run())[0] / -(0.75 * bessel_zero(1 / 3)) ** 2 - 1) < 0.02
        else:
            with pytest.raises(RankError, match="its series cut at this N, moves q .* and the growth rates by about"):
                run()
        assert -2 < slowest(run(bottom="dz(q) = 0"))[0] < 0


@pytest.mark.parametrize("a", [0.5, 1.5])
def test_a_power_in_the_other_order(a):
    """lap(s^a q), whose two derivatives cost more digits."""
    for N in (24, 128):
        _, texts = said(lambda s: s ** a, "dt(q) - lap(mu*q) = 0", gap=1.0, N=N, options=ROUGH)
        assert len(texts) == 1 and names_power(texts[0], a), texts


def test_a_small_coefficient_with_a_part_of_the_drift():
    """(d + s) q'' + 0.75 q': growing modes when N^2 d is small, warned; (d + s) q'' + 0.4 q': none, silent."""
    form = "dt(q) - mu*lap(q) - {p}*dz(q) = 0"
    sim, texts = said(lambda s: 1e-4 + s, form.format(p=0.75), gap=1.0, N=32)
    assert slowest(sim)[0] > 0 and len(texts) == 1 and "is small but not zero" in texts[0], texts
    assert slowest(silent(lambda s: 1e-4 + s, form.format(p=0.4), gap=1.0, N=32))[0] < 0


def test_a_power_and_its_drift():
    """s^a q'' + c s^(a-1) q': growing modes from c = 1/2 on; none below, where the answer is slow."""
    for a in (0.5, 1.25):
        def run(c, a=a):
            return said(lambda s: s ** a, f"dt(q) - mu*lap(q) - {c}*h*dz(q) = 0", gap=1.0, N=33,
                        options=ROUGH, h=lambda z: z ** (a - 1))
        sim, texts = run(0.75)
        assert slowest(sim)[0] > 0 and len(texts) == 1 and "This is not smooth" in texts[0], texts
        sim, texts = run(0.3)
        assert len(texts) == 1 and "look converged long before" in texts[0], texts
        exact = -((1 - a / 2) * bessel_zero(0.7 / (2 - a))) ** 2
        assert abs(slowest(sim)[0] / exact - 1) < 0.03


def test_a_value_that_holds_is_silent_and_right():
    """dt(q) = s q'' with q = 0 at both ends: rates -j^2 / 4 with j the zeros of J_1 (coefficient zero at the wall)."""
    s = silent(lambda s: s, LAP, gap=1.0, N=32)
    g = s.plan.matrices(s.plan.groups[0])
    w = sl.eigvals(-g.L.toarray(), g.M.toarray())
    w = np.sort(w[np.isfinite(w) & (np.abs(w) < 1e12)].real)[::-1]
    np.testing.assert_allclose(w[:3], -sp.jn_zeros(1, 3) ** 2 / 4, rtol=1e-8)


def test_silent_when_nothing_is_wrong():
    silent(lambda s: s, bottom="dz(q) = 0")                                     # no value at that wall
    silent(lambda s: 1 + s)
    silent(lambda s: 1 + 0 * s)
    silent(lambda s: (s - 0.5) ** 2)                                            # zero inside
    silent(lambda s: s, "dt(q) - lap(q) + dz(mu*q) = 0")                        # not the highest derivative
    silent(lambda s: s, "dt(q) - div(mu*grad(q)) = lap(q)")                     # the rest is explicit
    silent(lambda s: 0.01 + s, N=32)
    silent(lambda s: s, "dt(q) - mu*lap(q) + dz(q) = 0")                        # carried in from this wall


def test_an_equation_that_gives_the_wall_value():
    for form in (DIV, LAP):
        with pytest.warns(CorrectnessWarning, match="the equation itself gives the value"):
            build(lambda s: s ** 2, form)


def test_a_layer_that_is_not_resolved_names_the_modes_to_use():
    """0.001 + s: warned with 16 modes, silent with the number that the warning gives."""
    with pytest.warns(CorrectnessWarning, match="at least 45,"):
        build(lambda s: 1e-3 + s, N=16)
    silent(lambda s: 1e-3 + s, N=45)
    silent(lambda s: 1e-6 + s, LAP, N=16)


@pytest.mark.parametrize("c", [0.01, 10.0])
def test_two_forms_in_one_equation(c):
    """div(mu*grad(q)) + c*lap(mu*q) = (1 + c) mu q'' + (1 + 2 c) mu' q' + ...: judged like its parts."""
    form = f"dt(q) - div(mu*grad(q)) - {c}*lap(mu*q) = 0"
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        build(lambda s: s, form)
    with pytest.warns(CorrectnessWarning, match="q at z = 0 is small but not zero"):
        build(lambda s: 0.3 / 24**2 + s, form, N=24)
    silent(lambda s: 1 + s, form)


@pytest.mark.parametrize("form", ["r*dt(q) - dz(r*dz(q)) = 0", "r*r*dt(q) - r*dz(r*dz(q)) = 0",
                                  "2*r*r*dt(q) - 2*r*dz(r*dz(q)) = 0", "r*r*r*dt(q) - r*r*dz(r*dz(q)) = 0"])
def test_a_factor_on_the_equation_changes_nothing(form):
    """The equation of a cylinder, multiplied by powers of the radius r = s + a: refused at a = 0, a thin layer for a
    small a, silent for a = 1."""
    form = form.replace("r", "mu")
    with pytest.raises(BoundaryConditionError, match="q at z = 0 cannot be imposed"):
        build(lambda s: s, form)
    for a in (1e-3, 1e-6):
        with pytest.warns(CorrectnessWarning, match="q at z = 0 is small but not zero"):
            build(lambda s, a=a: s + a, form, N=16)
    silent(lambda s: s + 1, form)


def test_a_factor_makes_no_false_verdict():
    """The heat equation times a function zero at the wall is the heat equation, and dt(q) = div(r grad(q)) / r - q / r^2
    gives q = 0 at r = 0 by itself."""
    silent(lambda s: s, "mu*dt(q) - mu*lap(q) = 0")
    silent(lambda s: s, "mu*mu*dt(q) - mu*mu*lap(q) = 0")
    silent(lambda s: s, "mu*mu*dt(q) - mu*dz(mu*dz(q)) + q = 0")
    with pytest.warns(CorrectnessWarning, match="the equation itself gives the value"):
        build(lambda s: s, "mu*dt(q) - mu*div(mu*mu*grad(q)) = 0")


@pytest.mark.parametrize("size", ["1e-12", "1e12"])
def test_the_size_of_a_condition_does_not_count(size):
    """A condition times a number is the same condition; one on the derivative alone stays one."""
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        build(lambda s: s, bottom=f"{size}*q = 0")
    with pytest.warns(CorrectnessWarning, match="q at z = 0 vanishes"):
        build(lambda s: s, bottom=f"{size}*q - {size}*dz(q) = 0")
    silent(lambda s: s, bottom=f"{size}*dz(q) = 0")


def with_depth(a, kind="ivp"):
    """The diffusivity a + z with the parameter a."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), a=a)
    m.scalar("q")
    m.given(mu=lambda z: z)
    if kind == "evp":
        m.eigenvalue("sigma", growth="real")
    m.equations(("sigma*q" if kind == "evp" else "dt(q)") + " - div((a + mu)*grad(q)) = 0")
    m.at("bottom", q=0)
    m.at("top", q=0)
    return m


def test_a_parameter_written_later_is_judged():
    """plan.params before the first matrix, and each point of a parametric pencil, every time it is asked for."""
    plan = with_depth(1.0).discretize(24)
    plan.params["a"] = 0.0
    for _ in range(2):
        with pytest.raises(BoundaryConditionError, match="q at z = 0 with a = 0 cannot be imposed"):
            plan.matrices(plan.groups[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        P = with_depth(1.0, "evp").parametric(24, over=("a",), spurious="none")
        P.matrices(a=1.0)
        P.matrices(a=2.0)                       # built from samples of a, a = -1 among them, that are not judged
    for _ in range(2):
        with pytest.raises(BoundaryConditionError, match="q at z = 0 with a = 0 cannot be imposed"):
            P.matrices(a=0.0)
    with pytest.warns(CorrectnessWarning, match="q at z = 0 with a = 0.0001 is small but not zero"):
        P.matrices(a=1e-4)
    P.matrices(a=1.0)


def joined(mu, N=(12, 24)):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        build(mu, walls=cn.walls(0, 0.5, 2.0), N=N)
    return [str(w.message) for w in said if issubclass(w.category, CorrectnessWarning)]


def test_a_joined_interval_is_read_piece_by_piece():
    """0 < z < 0.5 and 0.5 < z < 2 (s = z / 2): the walls refuse, a small coefficient is judged with the length and
    the modes of its own piece, and an interface is read on both sides."""
    for mu, place in ((lambda s: s, 0), (lambda s: 1 - s, 2)):
        with pytest.raises(BoundaryConditionError, match=f"q at z = {place} cannot be imposed"):
            joined(mu)
    assert joined(lambda s: 1 + s) == []
    # d = 2e-3 in the first piece, of length 0.5: N^2 d / L = 0.58 with 12 modes, 2.3 with 24
    assert any("q at z = 0 is small" in t and "at least 23," in t for t in joined(lambda s: 1e-3 + s))
    assert joined(lambda s: 1e-3 + s, N=(24, 24)) == []
    # small at the interface, seen from both pieces
    said = [t for t in joined(lambda s: 1e-7 + (s - 0.25) ** 2) if "at an interface" in t]
    assert len(said) == 2 and all("q at z = 0.5 is small" in t for t in said)


@pytest.mark.parametrize("bottom", ["q - dz(q) = 0", "dz(q) - 3*q = 0", "q + dz(q) = 0"])
def test_a_mixed_condition_warns(bottom):
    """The value and the derivative together: warned where the value alone is refused or warned, never refused."""
    with pytest.warns(CorrectnessWarning, match="q at z = 0 vanishes"):
        build(lambda s: s, bottom=bottom)
    with pytest.warns(CorrectnessWarning, match="q at z = 0 is small but not zero"):
        build(lambda s: 1e-4 + s, bottom=bottom)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        build(lambda s: 1 + s, bottom=bottom)
        build(lambda s: 1e-4 + s, bottom="dz(q) = 0")


def mapped(mu, form=DIV, bottom="q = 0"):
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: 0.1 * np.cos(x), top=lambda x: 1 + 0 * x)))
    m.scalar("q")
    m.given(mu=mu)
    m.equations(form)
    m.at("bottom", bottom)
    m.at("top", q=0)
    return m.simulate((32, 16), scheme="RK222", dt=1e-3)


def test_a_mapped_domain_is_read_along_its_own_height():
    height = lambda x, z: z - 0.1 * np.cos(x)  # noqa: E731
    with pytest.raises(BoundaryConditionError, match="q at the bottom surface cannot be imposed"):
        mapped(height)
    with pytest.warns(CorrectnessWarning, match="q at the bottom surface is small"):
        mapped(lambda x, z: 1e-3 + height(x, z))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        read(mapped(lambda x, z: 1 + height(x, z)))
        read(mapped(height, LAP))
        read(mapped(height, bottom="dz(q) = 0"))


@pytest.mark.parametrize("wave", [0.0, 0.1])
def test_no_slip_on_a_mapped_wall(wave):
    """mu = eps + the distance to the bottom: refused at eps = 0, warned at eps N^2 = 0.3, silent at eps = 1."""
    def flow(eps, N=24):
        m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: wave * np.cos(x), top=lambda x: 1 + 0 * x)))
        m.velocity("u")
        m.pressure("p")
        m.given(mu=lambda x, z: eps + z - wave * np.cos(x))
        m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0")
        m.at("bottom", u=0)
        m.at("top", u=0)
        return m.simulate((32, N), scheme="RK222", dt=1e-3)
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        flow(0.0)
    with pytest.warns(CorrectnessWarning, match="is small but not zero"):
        flow(0.3 / 24**2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        read(flow(1.0))


def test_the_eigenvalue_problem_is_judged_too():
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(mu=lambda z: z)
    m.eigenvalue("s", growth="real")
    m.equations("s*q - div(mu*grad(q)) = 0")
    m.at("walls", q=0)
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        m.eigenvalues(N=24)


def steady(form, N=64, bottom="q = 0"):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(mu=lambda z: z)
    m.equations(form)
    m.at("bottom", bottom)
    m.at("top", q=0)
    return np.ravel(np.asarray(m.solve(N).grid("q")))


def test_the_steady_problem_is_judged_too():
    """-div(s grad q) = 1 has no solution with q(0) = 0 (1 - s is the bounded one); -s q'' = 1 has -s log s."""
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        steady("-div(mu*grad(q)) = 1")
    s = (1 - np.cos(np.pi * (np.arange(64) + 0.5) / 64)) / 2
    q = steady("-mu*lap(q) = 1")
    exact = -s * np.log(s)
    assert min(np.abs(q - exact).max(), np.abs(q[::-1] - exact).max()) < 1e-3


def test_constant_coefficients_cost_nothing(monkeypatch):
    from conatus.discretize import wall_value
    monkeypatch.setattr(wall_value, "wall_coefficients", lambda *a: pytest.fail("evaluated"))
    monkeypatch.setattr(wall_value, "_imposed", lambda *a: pytest.fail("read"))
    silent(lambda s: s, "dt(q) - lap(q) = mu*q")


def test_a_fault_of_the_check_is_not_taken_for_a_coefficient_that_cannot_be_read(monkeypatch):
    """A missing attribute of the evaluator once switched the check off without a word."""
    from conatus.discretize import wall_value

    def broken(*args, **kw):
        raise AttributeError("planted")
    monkeypatch.setattr(wall_value._Points, "evaluate", broken)
    with pytest.raises(AttributeError, match="planted"):
        build(lambda s: 1 + s)


def test_the_way_out_of_the_message_is_right_in_a_steady_problem():
    """dz(q) = 0 at the degenerate wall: -div(s grad q) = 1 gives 1 - s, with an error that falls as 1/N^2."""
    error = []
    for N in (32, 64):
        s = (1 - np.cos(np.pi * (np.arange(N) + 0.5) / N)) / 2
        q = steady("-div(mu*grad(q)) = 1", N, "dz(q) = 0")
        error.append(min(np.abs(q - (1 - s)).max(), np.abs(q[::-1] - (1 - s)).max()))
    assert error[0] < 0.02 and error[1] < 0.35 * error[0], error


sys.path.insert(0, str(Path(__file__).parents[1] / "nlbvp"))


def test_lane_emden_is_not_refused():
    """r f'' + 2 f' + R^2 r f = 0, f(0) = 1, f'(0) = 0, f(1) = 0 with the radius R unknown: R = pi."""
    from nlbvp_cases import lane_emden, newton
    pb, o = lane_emden(1, 32)
    sol = newton(pb, o["rr"]).solve({o["f"]: lambda r: np.cos(np.pi * r / 2), o["R"]: lambda r: 3.0 + 0 * r})
    assert abs(sol.value("R") - np.pi) < 1e-10


def test_berman_flow_is_not_refused():
    """The steady flow between porous walls, an equation of order four whose steps have coefficients that are zero at
    both walls; against scipy's solve_bvp."""
    from test_r052k6_review import _berman, _berman_ref

    from conatus.solvers.nlbvp import NewtonSolver
    pb, f = _berman(40, 10.0)
    sol = NewtonSolver(pb, tol=1e-12, damping=1.0, max_iterations=30, params={"Re": 10.0}).solve(
        {f: lambda y: 1.5 * y - 0.5 * y ** 3})
    second = np.polynomial.chebyshev.chebval(1.0, np.polynomial.chebyshev.chebder(np.ravel(sol.coeffs["f"]).real, 2))
    assert abs(second - _berman_ref(10.0)) < 1e-6


@pytest.mark.parametrize("equation", ["dt(q) + dz(dz(dz(dz(q)))) + mu*dz(dz(dz(q))) = 0", "dt(q) + dz(dz(mu*dz(dz(q)))) = 0"])
def test_a_time_dependent_equation_of_order_four_is_not_judged(equation):
    """The rule is that of an equation of order two."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(mu=lambda z: z)
    m.equations(equation)
    for place in ("bottom", "top"):
        m.at(place, "q = 0")
        m.at(place, "dz(q) = 0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        m.simulate(24, scheme="RK222", dt=1e-3)


def test_all_the_conditions_at_the_degenerate_wall():
    """s q'' + 2 q' + s q = 0 with q(0) = 1 is sin(s) / s: the value chooses the smooth solution, nothing is refused."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(mu=lambda z: z)
    m.equations("mu*dz(dz(q)) + 2*dz(q) + mu*q = 0")
    m.at("bottom", "q = 1")
    m.at("bottom", "dz(q) = 0")
    q = np.sort(np.ravel(np.asarray(m.solve(24).grid("q"))))
    s = (1 - np.cos(np.pi * (np.arange(24) + 0.5) / 24)) / 2
    np.testing.assert_allclose(q, np.sort(np.sinc(s / np.pi)), atol=1e-12)


def both_walls(bottom, top):
    """-div(s (1 - s) grad q) = 1 - 2 s on (0, 1): q = 1/2 - s plus a constant."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(mu=lambda z: z * (1 - z), f=lambda z: 1 - 2 * z)
    m.equations("-div(mu*grad(q)) = f")
    m.at("bottom", bottom)
    m.at("top", top)
    return np.ravel(np.asarray(m.solve(64).grid("q")))


def test_both_walls_degenerate_and_steady():
    """The message says how to fix the level, and what it says is right."""
    with pytest.raises(BoundaryConditionError, match=r"at both walls.*integ\(q\) = 0"):
        both_walls("q = 0", "q = 0")
    s = (1 - np.cos(np.pi * (np.arange(64) + 0.5) / 64)) / 2
    q = both_walls("dz(q) = 0", "integ(q) = 0")
    assert min(np.abs(q - (0.5 - s)).max(), np.abs(q + (0.5 - s)).max()) < 5e-3
