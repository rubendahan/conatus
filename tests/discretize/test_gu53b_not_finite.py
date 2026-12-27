"""0.5.3, conatus.discretize.curvilinear_common: a coefficient or a right-hand side that is NaN or infinite is refused
on curved domains. A NaN coefficient counted as zero: disk, lap(u) - log(U) u = f, U = exp(-10 r), 71 % off, silent.

The logarithm of exp(-10 r) is right at every r, but its interpolant on the disk is below 0 near the wall."""
import warnings

import numpy as np
import pytest
from scipy.special import jn_zeros

import conatus as cn
from conatus.errors import DiscretizationError, NumericalError, UnderResolvedWarning

GEOMETRY = {"disk": (lambda: cn.Disk(1.0), (4, 48), 2), "annulus": (lambda: cn.Annulus(1.0, 2.0), (4, 64), 2),
            "ball": (lambda: cn.Ball(1.0), (4, 4, 48), 3), "shell": (lambda: cn.Shell(1.0, 2.0), (4, 4, 64), 3)}


def given(beyond):
    """r, times ``beyond`` where r > 0.7."""
    return lambda r: np.where(r > 0.7, beyond, 1.0) * r


def solve(geometry, coefficient, U, value, source="f"):
    """lap(u) - coefficient u = f with u = 1 - r^2 (disk, ball) or 1 / r + r^2 (annulus, shell); largest error of u."""
    make, N, dim = GEOMETRY[geometry]
    full = geometry in ("disk", "ball")
    exact = (lambda r: 1 - r * r) if full else (lambda r: 1 / r + r * r)
    lap = (lambda r: -2.0 * dim + 0 * r) if full else (lambda r: (3 - dim) / r**3 + 2 * dim)
    m = cn.Model(make(), name="finite", U0=1e9)
    m.scalar("u")
    m.given(U=U, f=lambda r: lap(r) - value(r) * exact(r))
    m.equations(f"lap(u) - ({coefficient})*u = {source}")
    if full:
        m.at("wall", u=0)
    else:
        m.at("inner", u=exact(1.0))
        m.at("outer", u=exact(2.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sol = m.solve(N)
    r = np.asarray(sol.coordinate("r"))
    return float(np.max(np.abs(np.asarray(sol.grid("u")) - exact(r))))


@pytest.mark.parametrize("coefficient", ["log(U)", "sqrt(U)"])
@pytest.mark.parametrize("geometry", ["disk", "ball"])
def test_the_interpolant_of_a_positive_function_below_zero(geometry, coefficient):
    with pytest.raises(DiscretizationError, match=r"coefficient .* is not finite at .*r = 0\.\d+"):
        solve(geometry, coefficient, lambda r: np.exp(-20 * r), lambda r: -20 * r)


@pytest.mark.parametrize("coefficient", ["log(U - U0)", "exp(-20.0)/(U - U0)"])
@pytest.mark.parametrize("geometry", ["annulus", "shell"])
def test_a_difference_rounded_to_zero(geometry, coefficient):
    """1e9 + exp(-20 (r - 1)) is 1e9 near r = 2; on the shell the quotient stays finite, and is not resolved."""
    said = "not resolved" if (geometry, coefficient[0]) == ("shell", "e") else r"is not finite at .*r = [12]\.\d+"
    with pytest.raises(DiscretizationError, match=said):
        solve(geometry, coefficient, lambda r: 1e9 + np.exp(-20 * (r - 1)), lambda r: -20 * (r - 1))


@pytest.mark.parametrize("geometry", list(GEOMETRY))
def test_a_right_hand_side_that_is_not_finite(geometry):
    with pytest.raises(DiscretizationError, match="right-hand side .* is not finite"):
        solve(geometry, "1.0", lambda r: r * r - 1.3**2, lambda r: 1 + 0 * r, source="f + 1e-3*log(U)")


@pytest.mark.parametrize("geometry, where", [("disk", "wall"), ("annulus", "walls"), ("ball", "wall"), ("shell", "walls")])
def test_boundary_and_given_data_that_are_not_finite(geometry, where):
    """u = log(a) at the wall with a = -1; f not a number for r > 0.7 (disk, ball) or everywhere."""
    make, N, _ = GEOMETRY[geometry]
    for source, wall, said in ((1.0, "u = log(a)", "is not finite"), (np.nan, "u = 0", "the data of f have NaN")):
        m = cn.Model(make(), name="finite", a=-1.0)
        m.scalar("u")
        m.given(f=given(source))
        m.equations("lap(u) - u = f")
        m.at(where, wall)
        with warnings.catch_warnings(), pytest.raises(DiscretizationError, match=said):
            warnings.simplefilter("ignore", RuntimeWarning)
            m.solve(N)


@pytest.mark.parametrize("geometry", list(GEOMETRY))
def test_the_same_coefficient_where_it_is_defined(geometry):
    """log(exp(-3 r^2)) = -3 r^2."""
    assert solve(geometry, "log(U)", lambda r: np.exp(-3 * r * r), lambda r: -3 * r * r) < 1e-8


def test_an_eigenvalue_problem():
    """s u = lap(u) - log(U) u on the disk: s = 3 - j_01^2 for U = exp(-3); refused for the logarithm of exp(-20 r)."""
    def largest(U):
        m = cn.Model(cn.Disk(1.0), name="finite")
        m.scalar("u")
        m.eigenvalue("s", growth="real")
        m.given(U=U)
        m.equations("s*u - lap(u) + log(U)*u = 0")
        m.at("wall", u=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.max(np.real(np.asarray(m.eigenvalues((4, 48), m=0).values))))
    assert abs(largest(lambda r: np.exp(-3.0) + 0 * r) - (3 - jn_zeros(0, 1)[0]**2)) < 1e-8
    with pytest.raises(DiscretizationError, match="is not finite at"):
        largest(lambda r: np.exp(-20 * r))


@pytest.mark.parametrize("geometry", list(GEOMETRY))
def test_a_run_whose_unknown_makes_a_term_nan_stops(geometry):
    """dt(u) - lap(u) = log(u), u at rest below zero."""
    make, N, _ = GEOMETRY[geometry]
    m = cn.Model(make(), name="finite")
    m.scalar("u")
    m.equations("dt(u) - lap(u) = log(u)")
    m.at("wall" if geometry in ("disk", "ball") else "walls", u=-1.0)
    with warnings.catch_warnings(), pytest.raises(NumericalError, match="non-finite"):
        warnings.simplefilter("ignore")
        s = m.simulate(N, scheme="SBDF2", dt=1e-3)
        s.initial(u=lambda r: -1 + 0 * r)
        s.run(steps=20)


def test_the_size_in_the_warning_is_not_given_as_a_bound():
    """exp(-26) / rho + exp(U - 1e10), rho = exp(-26 r), on the disk: rho is not resolved, and the rounding of the
    constant beside it hides that; u is further off than the size stated."""
    U = 1e10

    def value(r):
        return np.exp(26 * (r - 1)) + np.exp(np.cos(2 * r))
    m = cn.Model(cn.Disk(1.0), name="finite", U0=U)
    m.scalar("u")
    m.given(rho=lambda r: np.exp(-26 * r), U=lambda r: U + np.cos(2 * r),
            f=lambda r: -4 - value(r) * (1 - r * r))
    m.equations(f"lap(u) - ({float(np.exp(-26.0))!r}/rho + exp(U - U0))*u = f")
    m.at("wall", u=0)
    with pytest.warns(UnderResolvedWarning, match="at least about .* this is not a bound"):
        m.solve((4, 48))
