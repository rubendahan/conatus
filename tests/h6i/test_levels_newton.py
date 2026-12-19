"""Newton's stop and residual scale.

* "converged" means the last relative residual is within tol, besides the step test: a run whose
  residual passes through (tol, 10 tol] while its steps are already within tol does not stop there
  (since 0.5.2 the accuracy bound, the residual against each equation's own terms, implies it too);
* the scale of an equation includes its data |b|: the relative residual of a zero guess is 1;
* a block whose scale is 0 but whose residual is not, or whose residual or scale is not finite,
  counts as unsolved (inf), never as solved.

Oracle: u'' = 2u^3 on [0, 1], u(0) = 1 (exact u = 1/(1 + x), tests/nlbvp/nlbvp_cases.cubic, which
has u(1) = 1/2), here with u'(1) = -1/4 at the right end. From the guess 1 - x/2 with damping 0.2
every error falls by 0.8 per iteration and the relative residual stays about 3.6 times the relative
full step: when the step first falls within tol the residual is about 3e-10 for tol 1e-10, inside
(tol, 10 tol].
"""
import numpy as np

from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, diff, interp, lift, power
from conatus.reference import transforms as T
from conatus.solvers.nlbvp import NewtonSolver, block_relative_residual
from tests.nlbvp.nlbvp_cases import cubic

TOL = 1e-10


def _cubic_neumann(N):
    """u'' = 2 u^3 on [0, 1], u(0) = 1, u'(1) = -1/4: exact solution u = 1 / (1 + x)."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (0, 1), dealias=1)
    D0 = Domain(cs, [b]).without(x)
    u, t1, t2 = Field("u", Domain(cs, [b])), Field("t1", D0), Field("t2", D0)
    pb = NLBVP([u, t1, t2], name="u'' = 2u^3, Neumann at 1")
    pb.add_equation((diff(diff(u, x), x) + lift(t1, b, -1) + lift(t2, b, -2), 2 * power(u, 3)))
    pb.add_equation((interp(u, x, 0), 1))
    pb.add_equation((interp(diff(u, x), x, 1), -0.25))
    return pb, dict(u=u, basis=b)


def test_converged_means_the_last_residual_is_within_tol():
    pb, o = _cubic_neumann(32)
    sol = NewtonSolver(pb, tol=TOL, damping=0.2, max_iterations=150).solve({o["u"]: lambda x: 1 - x / 2})
    r = [it.rel_residual for it in sol.iterations]
    assert sol.converged, r[-3:]
    assert r[-1] <= TOL, r[-3:]
    assert any(TOL < q <= 10 * TOL for q in r), r          # the band was crossed
    x = T.grid(o["basis"], dealias=False)
    assert np.max(abs(sol.grid("u") - 1 / (1 + x))) < 1e-8


def test_zero_guess_residual_is_relative_to_the_data():
    """Guess u = 0: every term of the boundary rows is the data (u(0) = 1, u(1) = 1/2), so the
    relative residual of iterate 0 is exactly 1 (|F| / (|A||x| + |b|) with x = 0)."""
    pb, o = cubic(16)
    sol = NewtonSolver(pb, tol=TOL, damping=1.0, max_iterations=40).solve(
        {o["u"]: lambda x: 0 * x}, require_convergence=False)
    assert sol.iterations[0].rel_residual == 1.0


def test_block_with_no_scale_and_a_residual_is_not_solved():
    """Inside NewtonSolver |Ax - b| <= |A||x| + |b| row by row, so this case does not arise there;
    for any other caller a block with scale 0 and a residual is unsolved (inf)."""
    assert block_relative_residual({0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.0}) == (np.inf, 0)
    assert block_relative_residual({0: 0.0}, {0: 0.0}) == (0.0, 0)


def test_non_finite_block_residual_is_not_solved():
    """A NaN or inf residual (or scale) counts as inf, never 0 (the periodic Newton reads the same
    function with field rows that are not checked for overflow before it)."""
    assert block_relative_residual({0: np.nan}, {0: 1.0})[0] == np.inf
    assert block_relative_residual({0: 1e-20}, {0: np.inf})[0] == np.inf
