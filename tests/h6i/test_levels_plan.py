"""The numerical rank check of a plan does not depend on the factor an equation is written with.

The rank is computed after row and column equilibration: Helmholtz written times 1e8 or 1e-12 is
still full rank (without equilibration the boundary rows, which keep their O(1) size, look like a
null space). Oracle: invariance of the rank under a factor on the equation.
"""
import pytest

from conatus.discretize import discretize
from conatus.ir import LBVP, CartesianCoordinates, Chebyshev, Domain, Field, interp, lap, lift


def _helmholtz(k2, factor=1.0, N=16):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    u, f = Field("u", D), Field("f", D)
    t1, t2 = Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = LBVP([u, t1, t2])
    pb.add_equation((factor * (lap(u) + k2 * u) + lift(t1, b, -1) + lift(t2, b, -2), f))
    pb.add_equation((interp(u, x, -1), 0))
    pb.add_equation((interp(u, x, 1), 0))
    return discretize(pb).rank_report()


@pytest.mark.parametrize("factor", [1.0, 1e8, 1e-8, 1e12, 1e-12])
def test_rank_is_invariant_under_a_factor_on_the_equation(factor):
    rep = _helmholtz(0.0, factor)
    assert rep.numerical.startswith("full"), (factor, rep.numerical)
