"""LBVP solve and rank check: what counts as rounding, what counts as singular.

* the residual of an equation is relative to its own terms, its data included; it is excused as
  rounding only when its terms are within a small factor of the noise the solve measured in it
  (|A d|, d the refinement correction), and it is then measured against the reach of its own
  unknowns;
* the noise returned by the solve is in the caller's unknowns;
* a system singular to working precision is refused at any size; one far from singular is accepted
  whatever the scales of its equations and unknowns.

Oracles: residuals set by hand in small systems, the closed-form resonance
k^2 = (pi/2)^2 of u'' + k^2 u on (-1, 1) with u(-1) = u(1) = 0.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from conatus.discretize import discretize
from conatus.discretize.equation_scale import equation_residual, solve_scaled
from conatus.ir import LBVP, CartesianCoordinates, Chebyshev, Domain, Field, interp, lap, lift

EPS = np.finfo(float).eps


class _Labels:
    """Equation of each row, unknown of each column."""

    def __init__(self, eq, var):
        self.rows = [(int(e), (), "") for e in eq]
        self.cols = [(f"v{int(v)}", (), "") for v in var]


def test_residual_counts_the_data_of_an_equation_with_no_term():
    """x_1 = 0 in the equation x_1 = 1: violated by all of its data, residual 1 (not 0 / 0)."""
    x, b = np.array([1.0, 0.0]), np.array([1.0, 1.0])
    assert equation_residual(sp.identity(2, format="csr"), x, b, _Labels([0, 1], [0, 1])) == 1.0


def test_terms_well_above_the_measured_noise_are_judged():
    """Equation 1 holds terms of 1e-12, 1e4 times the noise measured in it, and is violated by all
    of them: residual 1, not 1e-12 (its size against the reach 1 of the unknown)."""
    A = sp.csr_matrix(np.diag([1.0, 1.0]))
    x, b = np.array([1.0, 1e-12]), np.array([1.0, 0.0])
    noise = np.array([0.0, 1e-16])
    assert equation_residual(A, x, b, _Labels([0, 1], [0, 0]), noise) == pytest.approx(1.0)


def test_noise_that_cancels_in_an_equation_excuses_nothing():
    """x_0 - x_1 = 0 with a noise equal on x_0 and x_1: it changes nothing in that equation, so the
    violation 2 d of terms 8 d is read as 1/4, not as rounding of the unknown's reach."""
    d = 1e-14
    A = sp.csr_matrix(np.array([[1.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    x = np.array([5 * d, 3 * d, 1.0])
    b = np.array([0.0, 3 * d, 1.0])
    noise = np.array([d, d, 0.0])
    assert equation_residual(A, x, b, _Labels([0, 1, 1], [0, 0, 0]), noise) == pytest.approx(0.25)


def test_rounding_only_equation_is_measured_on_its_own_unknown():
    """Equation 1 holds only noise of its unknown v1 (size 1e-10): 1e-13 there is 1e-3 of v1. The
    unknown v2 of size 1e12, which does not enter it, must not hide that."""
    A = sp.csr_matrix(np.diag([1.0, 1.0, 1.0]))
    x, b = np.array([1e-10, 1e-13, 1e12]), np.array([1e-10, 0.0, 1e12])
    noise = np.array([0.0, 1e-13, 0.0])
    got = equation_residual(A, x, b, _Labels([0, 1, 2], [1, 1, 2]), noise)
    assert got == pytest.approx(1e-3)


def test_measured_noise_is_in_the_unknowns_of_the_caller():
    """The second unknown is written in a unit that makes it 1e-12: the noise reported for it is at
    the rounding of 1e-12, not of 1."""
    rng = np.random.default_rng(2)
    n = 40
    var = np.repeat([0, 1], n // 2)
    A = rng.standard_normal((n, n)) + n * np.eye(n)
    x = rng.uniform(1.0, 2.0, n)
    A[:, var == 1] *= 1e12
    x[var == 1] *= 1e-12
    noise = []
    got = solve_scaled(sp.csc_matrix(A), A @ x, _Labels(var, var), noise)
    assert np.allclose(got, x, rtol=1e-12, atol=0)
    assert len(noise) == 1 and np.any(noise[0][var == 1] != 0)
    assert np.abs(noise[0][var == 1]).max() < 1e4 * EPS * 1e-12


def _resonance(delta, N, factor=1.0, unit=1.0):
    """Rank report of factor (u'' + k^2 u) = f, u(+-1) = 0, k^2 = (pi/2)^2 (1 + delta), with u
    written as ``unit`` times the unknown."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    u, f = Field("u", D), Field("f", D)
    t1, t2 = Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = LBVP([u, t1, t2])
    k2 = (np.pi / 2) ** 2 * (1 + delta)
    pb.add_equation((factor * unit * (lap(u) + k2 * u) + lift(t1, b, -1) + lift(t2, b, -2), f))
    pb.add_equation((unit * interp(u, x, -1), 0))
    pb.add_equation((unit * interp(u, x, 1), 0))
    return discretize(pb).rank_report()


@pytest.mark.parametrize("N", [16, 128])
@pytest.mark.parametrize("delta", [0.0, 2e-13])
def test_resonance_to_working_precision_is_refused(N, delta):
    """On the eigenvalue, or 2e-13 (relative) from it, the solution is the data's rounding divided
    by delta: no digit is left, and the system is refused at every size."""
    rep = _resonance(delta, N)
    assert not rep.ok and rep.numerical.startswith("deficient (1)"), rep.numerical


@pytest.mark.parametrize("factor, unit", [(1.0, 1.0), (1e12, 1.0), (1.0, 1e12), (1e12, 1e12), (1e12, 1e-12),
                                          (1e-12, 1e12), (1e-12, 1e-12)])
def test_near_resonance_is_accepted_at_every_scale(factor, unit):
    """1e-3 from the eigenvalue the problem is regular, whatever the scale of the equation and the
    unit of the unknown together."""
    rep = _resonance(1e-3, 32, factor, unit)
    assert rep.ok and rep.numerical.startswith("full"), rep.numerical
