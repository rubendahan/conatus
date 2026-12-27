"""0.5.3 (7E-3, U53RR-N4), conatus.discretize.conditioning.

U53RR-N4: an answer that the rounding of the data moves by O(1) is not returned
in silence. u'' + e u = f with u' = 0 on both walls has mean <f> / e: at e = 1e-17 the mean of the
answer was the rounding of f divided by 1e-17 (7.9 for an exact 0), rank "full", no message.
Oracle: the closed form cos(pi z) / (e - pi^2) + <f> / e.

7E-3: u'' = 2 / (1 + y)^3 on [0, inf), u(0) = 1, u(inf) = 0 on a rational map was refused as rank
deficient from N = 60. Oracle: u = 1 / (1 + y)."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize.equation_scale import equation_of_rows, rank_scalings, unknown_of_cols
from conatus.errors import CorrectnessWarning, RankError
from conatus.expert import LBVP, CartesianCoordinates, Domain, Field, diff, discretize, interp
from conatus.ir.maps import MappedChebyshev, RationalMap

PI = np.pi


def solve(e, mean=0.0, a=1.0, k=1.0, N=64):
    """(largest relative error, conditioning warned, explain()), u in unit a, equation times k."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(f=lambda z: np.cos(PI * z) + mean)
    u = f"(u/{a!r})"
    m.equations(f"{k!r}*(dz(dz({u})) + {e!r}*{u}) = {k!r}*f")
    m.at("walls", "dz(u) = 0")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = m.solve(N)
    z = np.ravel(sol.coordinate("z"))
    ue = np.cos(PI * z) / (e - PI**2) + mean / e
    err = float(np.max(np.abs(np.ravel(sol.grid("u")) / a - ue)) / np.max(np.abs(ue)))
    said = any(issubclass(x.category, CorrectnessWarning) and "close to singular" in str(x.message) for x in w)
    return err, said, sol.explain()


@pytest.mark.parametrize("a,k", [(1.0, 1.0), (1e-12, 1.0), (1e12, 1.0), (1.0, 1e-12), (1.0, 1e12)])
@pytest.mark.parametrize("N", [32, 128])
def test_level_held_by_a_rounding_size_coefficient_is_named(a, k, N):
    err, said, text = solve(1e-17, a=a, k=k, N=N)
    assert said and "conditioning check" in text


@pytest.mark.parametrize("e", [1.0, 1e-4, 1e-8, 1e-11, 1e-13, 1e-15])
@pytest.mark.parametrize("mean", [0.0, 1.0])
def test_wrong_answers_are_said_and_right_ones_are_not(e, mean):
    """Whatever e: an answer more than 1e-4 off is warned; one right to 1e-8 is not."""
    err, said, _ = solve(e, mean)
    assert said if err > 1e-4 else True, err
    assert not said if err < 1e-8 else True, err


def half_line(N, L, a=1.0, k=1.0):
    """k (u / a)'' = k F on the rational map of parameter L: the largest error of u / a."""
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, N, RationalMap(L), dealias=1)])
    u, F = Field("u", D), Field("F", D)
    pb = LBVP([u])
    pb.add_equation((k / a * diff(diff(u, y), y), k * F))
    pb.add_bc((interp(u, y, 0.0), a), interp(u, y, np.inf))
    sol = discretize(pb).solve({F: lambda Y: 2 / (1 + Y)**3})
    Y = np.ravel(sol.coordinate("y"))
    return float(np.max(np.abs(np.ravel(sol.grid("u")) / a - 1 / (1 + Y)))), sol.explain()


@pytest.mark.parametrize("L", [1.0, 2.0])
@pytest.mark.parametrize("N,tol", [(24, 1e-9), (60, 1e-9), (80, 1e-9), (100, 1e-8), (128, 1e-8)])
def test_rational_map_is_solved(N, tol, L):
    err, _ = half_line(N, L)
    assert err < tol


@pytest.mark.parametrize("a,k", [(1e-12, 1.0), (1e12, 1.0), (1.0, 1e-12), (1.0, 1e12)])
def test_rational_map_in_any_unit(a, k):
    err, text = half_line(80, 2.0, a, k)
    assert err < 1e-9 and "conditioning check" in text


@pytest.mark.parametrize("N", [32, 128])
@pytest.mark.parametrize("eq,bot,top", [
    ("dz(dz(u)) = f", "dz(u) = 0", "dz(u) = 0"),                       # no level
    ("0*dz(dz(u)) = f", "u = 0", "u = 0"),                             # an equation times 0
    ("dz(dz(u)) = f", "u = 0", "u(z=0) = 0"),                          # one condition twice
    (f"dz(dz(u)) + {PI**2!r}*u = f", "u = 0", "u = 0"),                # on an eigenvalue
    (f"dz(dz(u)) + {PI**2 * (1 + 1e-12)!r}*u = f", "u = 0", "u = 0"),  # next to one
])
def test_singular_problems_are_refused(eq, bot, top, N):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(f=lambda z: np.sin(PI * z))
    with pytest.raises(cn.errors.ConatusError) as e:
        m.equations(eq)
        m.at("bottom", bot)
        m.at("top", top)
        m.solve(N)
    assert isinstance(e.value, RankError) or eq.startswith("0*")


def test_the_equilibrated_scaling_clears_a_regular_problem():
    """u'' + pi^2 (1 + 1e-9) u = sin(pi z), N = 256: regular, answer right to 1e-6. The row and column
    sweeps and the block scaling read sigma_min / sigma_max below the bound of the rank check; only
    the iterated equilibration reads it above."""
    d = 1e-9
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(f=lambda z: np.sin(PI * z))
    m.equations(f"dz(dz(u)) + {PI**2 * (1 + d)!r}*u = f")
    m.at("walls", u=0)
    plan = m.discretize(256)
    gm = plan.matrices()
    n = gm.L.shape[0]
    deficient = []
    for A, _ in rank_scalings(gm.L.toarray(), equation_of_rows(gm, n), unknown_of_cols(gm, n)):
        s = np.linalg.svd(A, compute_uv=False)
        deficient.append(bool(s[-1] <= s[0] * n * 1e-13))
    assert deficient == [True, True, False]
    assert plan.check()[0].numerical.startswith("full")
    sol = plan.solve()
    z = np.ravel(sol.coordinate("z"))
    ue = np.sin(PI * z) / (PI**2 * d)
    assert np.max(np.abs(np.ravel(sol.grid("u")) - ue)) < 1e-6 * np.max(np.abs(ue))
