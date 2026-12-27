"""0.5.3, conatus.discretize.conditioning.judge_coefficients: a plan says once when the rounding of a variable
coefficient moves its answer.

rho = exp(-D z): dz(rho)/rho is the number -D and lap(rho)/rho = D^2 - k D / r in a curved geometry; the rounding of
a derivative of rho is that of the largest rho, and 1/rho multiplies it. Oracle: the same run with the closed
form of the ratio."""
import re
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import conatus as cn
from conatus.discretize import conditioning
from conatus.errors import CorrectnessWarning, RankError


def said(f):
    """(what f returns, the texts of the warning)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if issubclass(x.category, CorrectnessWarning)
                 and "the rounding of a coefficient" in str(x.message)]


def scaled(f, unit):
    return lambda z: unit * f(z)


def box(coefficient, rho, N=64, dt=None):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="stratified")
    m.scalar("u")
    m.given(rho=rho, f=lambda z: np.cos(3 * z) + 1)
    m.at("walls", u=0)
    if dt is None:
        m.equations(f"lap(u) - {coefficient}*u = f")
        return np.asarray(m.solve(N).grid("u"))
    m.equations(f"dt(u) - lap(u) + {coefficient}*u = f")
    sim = m.simulate(N, scheme="SBDF2", dt=dt)
    sim.initial(u=0)
    sim.run(steps=200)
    return np.asarray(sim.grid("u"))


def level(geometry, D, ratio, e=1e-3):
    """lap(q) - e lap(rho)/rho q = S with dr(q) = 0: the ratio holds the mean of q."""
    k = 1 if geometry == "annulus" else 2
    m = cn.Model(cn.Annulus(1.0, 2.0) if k == 1 else cn.Shell(1.0, 2.0), name="level")
    m.scalar("u")
    m.scalar("q")

    def exact(r):
        return D * D - k * D / r
    m.given(S=lambda r: r * r - (2.5 if k == 1 else 93 / 35) - e * exact(r))
    if ratio == "c":
        m.given(c=exact)
    else:
        m.given(rho=lambda r: np.exp(-D * (r - 1)))
    m.equations("dt(u) - lap(u) = 0", f"lap(q) - {e!r}*{ratio}*q = S")
    m.at("walls", "u = 0", "dr(q) = 0")
    sim = m.simulate((4, 96) if k == 1 else (4, 4, 96), scheme="SBDF2", dt=1e-3)
    sim.initial(u=0)
    sim.run(steps=4)
    return np.asarray(sim.grid("q"))


@pytest.mark.parametrize("geometry", ["annulus", "shell"])
def test_a_wrong_level_on_a_curved_geometry_is_said(geometry):
    """0.4 and 6e-2 off, without a word in 0.5.2; the shell is 3e-3 off now that its products are formed whole."""
    exact, none = said(lambda: level(geometry, 20, "c"))
    assert not none
    try:
        q, texts = said(lambda: level(geometry, 20, "lap(rho)/rho"))
    except RankError as e:
        assert "the rounding of a coefficient" in str(e) and " moves q " in str(e) and "lap(rho)" in str(e), e
        return
    off = np.max(np.abs(q - exact)) / np.max(np.abs(exact))
    assert off > 1e-3 and len(texts) == 1, (off, texts)
    assert "lap(rho)" in texts[0] and "m.given" in texts[0], texts
    stated = float(re.search(r"by about (\S+) of its size", texts[0])[1])
    assert stated >= off, (stated, off)


@pytest.mark.parametrize("dt", [None, 1e-3])
def test_a_quotient_over_many_decades_is_said_in_a_box(dt):
    """exp(-28 z), 12 decades."""
    u, texts = said(lambda: box("dz(rho)/rho", lambda z: np.exp(-28 * z), dt=dt))
    exact, none = said(lambda: box("rho", lambda z: -28 + 0 * z, dt=dt))
    off = np.max(np.abs(u - exact)) / np.max(np.abs(exact))
    assert off > 1e-6 and not none and len(texts) == 1, (off, texts)
    assert "dz(rho)" in texts[0] and "dz(log(rho))" in texts[0], texts
    assert float(re.search(r"by about (\S+) of its size", texts[0])[1]) >= off, (texts, off)


def test_the_remedies_are_right_and_silent():
    exact = box("rho", lambda z: -28 + 0 * z)
    u, texts = said(lambda: box("dz(log(rho))", lambda z: np.exp(-28 * z)))
    assert not texts and np.max(np.abs(u - exact)) <= 1e-10 * np.max(np.abs(exact))


@pytest.mark.parametrize("unit", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("dt", [None, 1e-5, 1e-1])
def test_an_ordinary_stratification_is_silent(dt, unit):
    """D <= 5: a density ratio up to 148."""
    for D in (1, 3, 5):
        for f in (lambda z, D=D: np.exp(-D * z), lambda z, D=D: (1 + (np.exp(D / 1.5) - 1) * (1 - z))**1.5):
            for coefficient in ("dz(rho)/rho", "lap(rho)/rho"):
                m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="ordinary")
                m.scalar("u")
                m.given(rho=scaled(f, unit), f=lambda z: np.cos(3 * z) + 1)
                m.equations(("" if dt is None else "dt(u) + ") + f"{coefficient}*u - lap(u) = f")
                m.at("walls", u=0)
                _, texts = said(lambda m=m: m.solve(64) if dt is None else m.simulate(64, scheme="SBDF2", dt=dt))
                assert not texts, (D, coefficient, texts)


@pytest.mark.parametrize("geometry", ["box", "annulus", "mapped"])
def test_the_judgement_does_not_call_a_user_function(geometry):
    """K(c) is a random number at each call: judged with the numbers drawn, and one call per solve afterwards."""
    rng, calls = np.random.default_rng(5), []

    def draw(x):
        calls.append(1)
        return 2 + rng.random() + 0 * x
    m = cn.Model({"box": lambda: cn.Box(z=cn.walls(0, 1)), "annulus": lambda: cn.Annulus(1.0, 2.0),
                  "mapped": lambda: cn.MappedBox(x=cn.periodic(6.0), z=cn.between(bottom=0.0, top=1.0))}[geometry](),
                 name="random")
    m.scalar("u")
    m.function("K", draw)
    if geometry == "annulus":
        m.given(c=lambda r: 1 + r * r, f=lambda r: 1 + 0 * r)
    elif geometry == "box":
        m.given(c=lambda z: 1 + z * z, f=lambda z: 1 + 0 * z)
    else:
        m.given(c=lambda x, z: 1 + z * z + 0 * x, f=lambda x, z: 1 + 0 * z * x)
    m.equations("lap(u) - K(c)*u = f")
    for wall in ("bottom", "top") if geometry == "mapped" else ("walls",):
        m.at(wall, u=0)
    plan = m.discretize({"box": 24, "annulus": (4, 24), "mapped": (8, 24)}[geometry])
    _, texts = said(plan.solve)
    assert not texts, texts
    for _ in range(3):
        before = len(calls)
        _, texts = said(plan.solve)
        assert len(calls) == before + 1 and not texts, texts


def test_a_plan_is_judged_once_and_nothing_is_assembled_without_a_variable_coefficient(monkeypatch):
    drawn = []
    real = conditioning.at_rounding_distance
    from conatus.discretize import plan as P
    monkeypatch.setattr(P, "at_rounding_distance", lambda *a: drawn.append(1) or real(*a))
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="once")
    m.scalar("u")
    m.given(rho=lambda z: np.exp(-3 * z), f=lambda z: np.cos(z))
    m.equations("lap(u) - dz(rho)/rho*u = f")
    m.at("walls", u=0)
    plan = m.discretize(32)
    plan.solve()
    plan.solve()
    assert len(drawn) == 1
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="none")
    m.scalar("u")
    m.given(f=lambda z: np.cos(z))
    m.equations("lap(u) - 3*u = f")
    m.at("walls", u=0)
    m.solve(32)
    assert len(drawn) == 1


class TwoGroups:
    """A plan whose first group holds a constant alone; the coefficient of u in the second moves by 1e-5."""
    groups = ("constant", "u")

    class problem:
        equations = ()

    def matrices(self, group, reduced):
        class Group:
            L = M = sp.identity(1 if group == "constant" else 3, format="csr")
            rows = [(0, (), "bulk")] * L.shape[0]
            cols = [("tc", (), "constant", 0)] if group == "constant" else [("u", (), "full", i) for i in range(3)]
        return Group()

    def _at_rounding_distance(self, group, reduced, only=None, tail=False):
        m = self.matrices(group, reduced)
        return [(m.L * (1 + 1e-5), m.M)] if group == "u" else [(m.L, m.M)]

    def _coefficients(self):
        return ["c"]


def test_the_group_judged_holds_an_unknown():
    plan = TwoGroups()
    _, texts = said(lambda: conditioning.judge_coefficients(plan, False))
    assert len(texts) == 1 and "moves u by about 8e-05" in texts[0], texts
    assert not said(lambda: conditioning.judge_coefficients(plan, False))[1]


def test_the_warning_as_an_error_is_raised_each_time():
    """It was raised at the first solve of a plan, and the second ran without a word."""
    plan = TwoGroups()
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        for _ in range(2):
            with pytest.raises(CorrectnessWarning, match="moves u"):
                conditioning.judge_coefficients(plan, False)
