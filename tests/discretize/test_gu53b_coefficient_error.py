"""0.5.3, conatus.discretize.conditioning: the forward error of a nearly singular solve counts the rounding of
its variable coefficients.

lap(u) - dz(rho)/rho u = f with rho = exp(-D z): the coefficient is the number -D. The rounding of dz(rho) is
that of the largest rho, and 1/rho multiplies it: at D = 34, N = 96 the answer was 1.3e-2 off, with a stated
error of 4.6e-7. Oracle: u = sin(3 z)."""
import os
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize import conditioning
from conatus.errors import CorrectnessWarning, RankError
from conatus.expert import LBVP, CartesianCoordinates, Domain, Field, diff, discretize, interp
from conatus.ir.maps import MappedChebyshev, RationalMap


def model(rho, coefficient):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="stratified")
    m.scalar("u")
    m.given(rho=rho, f=lambda z: -(9 + coefficient(z)) * np.sin(3 * z))
    m.equations("lap(u) - dz(rho)/rho*u = f")
    m.at("z=0", u=0)
    m.at("z=1", u=float(np.sin(3.0)))
    return m


def exponential(D):
    return model(lambda z: np.exp(-D * z), lambda z: -D + 0 * z)


def error(sol):
    return float(np.max(np.abs(np.ravel(sol.grid("u")) - np.sin(3 * np.ravel(sol.coordinate("z"))))))


def stated(plan):
    """The forward error of the only group, whatever the rank check says of it."""
    label = plan.matrices().label
    errors = {label: {}}
    plan._solve_rhs(plan._rhs_coeffs(dict(plan._ncc_data)), False, errors)
    return errors[label]["u"]


@pytest.mark.parametrize("D, N", [(30, 64), (30, 128), (32, 64), (34, 96), (34, 128), (30, 32), (32, 32), (34, 32)])
def test_an_answer_that_the_coefficient_moves_is_refused(D, N):
    """1.0e-4 to 1.3e-2 off from N = 64 on. At N = 32 they are 1.6e-3, 5e-2 and 1.6 off: what the series of rho loses by
    stopping there is above rounding, and the stated error was 3 to 50 times too small without it."""
    with pytest.raises(RankError, match="the rounding of a coefficient.* moves u by about") as said:
        exponential(D).solve(N)
    assert "dz(rho)" in str(said.value) and "m.given" in str(said.value), said.value


@pytest.mark.parametrize("N", [32, 48, 128])
def test_an_answer_that_the_coefficient_moves_a_little_is_said(N):
    """D = 28: 5e-6 to 5e-5 off, refused or below the figure of the warning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            off = error(exponential(28).solve(N))
        except RankError:
            assert N == 32
            return
    text = next(str(x.message) for x in w if "the rounding of a coefficient" in str(x.message))
    assert off <= float(re.search(r"by about (\S+) of its size", text)[1]), (off, text)


@pytest.mark.parametrize("N", [32, 64, 128])
def test_the_same_equation_over_nine_decades_is_solved(N):
    assert error(exponential(20).solve(N)) < 1e-7


@pytest.mark.parametrize("D, N", [(10, 64), (15, 128), (20, 64), (25, 64), (28, 48), (30, 128), (32, 64), (34, 96)])
def test_the_stated_error_is_above_the_true_one_and_near_it(D, N):
    """The true error: against the same system with the number -D."""
    plan = exponential(D).discretize(N)
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="number")
    m.scalar("u")
    m.given(f=lambda z: -(9 - D) * np.sin(3 * z))
    m.equations(f"lap(u) + {float(D)!r}*u = f")
    m.at("z=0", u=0)
    m.at("z=1", u=float(np.sin(3.0)))
    exact = m.solve(N).coeffs["u"]
    got = plan._solve_rhs(plan._rhs_coeffs(dict(plan._ncc_data)), False)[0]["u"]
    true, said = float(np.max(np.abs(got - exact))), stated(plan)
    assert true <= said <= 300 * true, (said, true)


@pytest.mark.parametrize("rho, coefficient", [
    (lambda z: 3 + 0 * z, lambda z: 0 * z),
    (lambda z: 1 + z * z, lambda z: 2 * z / (1 + z * z)),
    (lambda z: 1e6 + z * z, lambda z: 2 * z / (1e6 + z * z)),
    (lambda z: 1e-12 * (1 + z), lambda z: 1 / (1 + z)),
], ids=["constant", "parabola", "offset", "small unit"])
def test_an_ordinary_coefficient_adds_nothing(rho, coefficient):
    assert stated(model(rho, coefficient).discretize(128)) < 1e-13


@pytest.mark.parametrize("N", [60, 80, 128])
@pytest.mark.parametrize("constant", [False, True])
def test_a_rational_map_with_a_variable_coefficient_is_still_solved(N, constant):
    """u'' - g u = F on [0, inf), u = 1 / (1 + y): singular values below rounding, answer accurate."""
    cs = CartesianCoordinates("y")
    y = cs["y"]
    dom = Domain(cs, [MappedChebyshev(y, N, RationalMap(2.0), dealias=1)])
    u, F, g = Field("u", dom), Field("F", dom), Field("g", dom)
    pb = LBVP([u])
    pb.add_equation((diff(diff(u, y), y) - g * u, F))
    pb.add_bc((interp(u, y, 0.0), 1.0), interp(u, y, np.inf))

    def value(Y):
        return 0 * Y + 1.0 if constant else 1 / (1 + Y) ** 2
    sol = discretize(pb, ncc={g: value}).solve({F: lambda Y: 2 / (1 + Y) ** 3 - value(Y) / (1 + Y)})
    Y = np.ravel(sol.coordinate("y"))
    assert np.max(np.abs(np.ravel(sol.grid("u")) - 1 / (1 + Y))) < 1e-7


def test_a_level_held_by_a_small_known_coefficient_is_not_warned():
    """u'' + 1e-12 c u = f with <f> = 1 and c = 1 given as data: right to 1e-8, no word."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="level")
    m.scalar("u")
    m.given(c=lambda z: 1 + 0 * z, f=lambda z: np.cos(np.pi * z) + 1)
    m.equations("dz(dz(u)) + 1e-12*c*u = f")
    m.at("walls", "dz(u) = 0")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(64)
    ue = np.cos(np.pi * np.ravel(sol.coordinate("z"))) / (1e-12 - np.pi**2) + 1e12
    assert np.max(np.abs(np.ravel(sol.grid("u")) - ue)) < 1e-8 * 1e12
    assert not any(issubclass(x.category, CorrectnessWarning) for x in w)


C = {"parabola": (lambda z: 1 + z * z, lambda z: 2 * z), "exponential": (lambda z: np.exp(-3 * z), lambda z: -3 * np.exp(-3 * z))}
WEAK = {"mass": ("lap(u) - {e}*c*u", lambda c, dc, u, du, ddu, e: ddu - e * c * u),
        "divergence": ("dz(c*dz(u)) - {e}*u", lambda c, dc, u, du, ddu, e: c * ddu + dc * du - e * u),
        "advection": ("lap(u) + dz(c)/c*dz(u) - {e}*u", lambda c, dc, u, du, ddu, e: ddu + dc / c * du - e * u),
        "product": ("c*lap(u) + dz(c)*dz(c)*dz(u) - {e}*c*u", lambda c, dc, u, du, ddu, e: c * ddu + dc * dc * du - e * c * u)}


def weak(form, profile, e, N):
    """(plan, its error, the warnings of the solve) for Neumann walls and u = cos(pi z) + 1/2: ``e`` alone holds the level."""
    c, dc = C[profile]
    text, value = WEAK[form]

    def f(z):
        return value(c(z), dc(z), np.cos(np.pi * z) + 0.5, -np.pi * np.sin(np.pi * z), -np.pi**2 * np.cos(np.pi * z), e)
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="weak")
    m.scalar("u")
    m.given(c=c, f=f)
    m.equations(text.format(e=repr(e)) + " = f")
    m.at("walls", "dz(u) = 0")
    plan = m.discretize(N)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = plan.solve()
    z = np.ravel(sol.coordinate("z"))
    off = float(np.max(np.abs(np.ravel(sol.grid("u")) - np.cos(np.pi * z) - 0.5)))
    return plan, off, [str(x.message) for x in w if "close to singular" in str(x.message)]


@pytest.mark.parametrize("profile", list(C))
@pytest.mark.parametrize("form", list(WEAK))
@pytest.mark.parametrize("N", [32, 64, 128])
def test_the_stated_error_covers_the_true_one_in_other_forms(form, profile, N, monkeypatch):
    """Judged and accepted without a word at e = 1e-9, said at 1e-12, where every form that divides or differentiates c is refused.
    Solved all the same, these 18 cases are 4.9e-5 to 1.2e-2 off, for figures of 5e-4 to 1e-1: the refusals are right."""
    for e in (1e-9, 1e-12):
        if e == 1e-12 and form != "mass":
            with pytest.raises(RankError, match="the rounding of a coefficient.* moves u"):
                weak(form, profile, e, N)
            monkeypatch.setattr(conditioning, "SOLVE_REFUSED", np.inf)
        plan, off, texts = weak(form, profile, e, N)
        assert off <= stated(plan), (e, off, stated(plan))
        assert e != 1e-12 or texts
        assert texts or off <= 1e-4, (e, off)


def test_a_user_function_is_not_called_again_to_judge():
    """lap(u) - 1e-9 K(c) u = f, K(c) a random number at each call: judged with the numbers drawn, one call per solve."""
    rng, calls = np.random.default_rng(3), []

    def draw(x):
        calls.append(1)
        return 2 + rng.random() + 0 * x
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="random")
    m.scalar("u")
    m.function("K", draw)
    m.given(c=lambda z: 1 + z * z, f=lambda z: np.cos(np.pi * z))
    m.equations("lap(u) - 1e-9*K(c)*u = f")
    m.at("walls", "dz(u) = 0")
    plan = m.discretize(64)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        plan.solve()
        for _ in range(3):
            before = len(calls)
            sol = plan.solve()
            assert len(calls) == before + 1
    z = np.ravel(sol.coordinate("z"))
    u = np.ravel(sol.grid("u"))
    assert not [x for x in w if "close to singular" in str(x.message)]
    assert np.max(np.abs(u - u.mean() + (np.cos(np.pi * z) - np.cos(np.pi * z).mean()) / np.pi**2)) < 1e-6


SAID = """
import sys
sys.path.insert(0, {here!r})
import test_gu53b_coefficient_error as t
print([t.stated(t.exponential(D).discretize(N)).hex() for D, N in ((20, 64), (28, 128))]
      + [t.stated(t.weak(form, "exponential", 1e-9, 128)[0]).hex() for form in t.WEAK])
"""


def test_the_stated_error_is_the_same_at_each_run_and_for_any_number_of_threads():
    said = []
    for threads, seed in (("1", "0"), ("1", "1"), ("4", "2")):
        env = {**os.environ, "PYTHONHASHSEED": seed, **dict.fromkeys(
            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), threads)}
        r = subprocess.run([sys.executable, "-c", SAID.format(here=os.path.dirname(os.path.abspath(__file__)))],
                           env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        said.append(r.stdout.splitlines()[-1])
    assert said[0] == said[1] == said[2], said
