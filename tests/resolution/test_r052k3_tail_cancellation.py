"""Lot r052k3 (review r052i_adv 3): a real unresolved source behind a cancelling right-hand side.

 listed a spectral tail as rounding when it was below 1e3 eps x eta (eta = largest term of the
right-hand side over its value): 1e3 times the rounding. For d'' = A G - A F'' + H, d(+-1) = 0, with
G = F'' in closed form (A G - A F'' cancels to rounding) and H = h tanh((z - 0.3)/0.01) unresolved
at N = 32, eta reaches 6e12 and the under-resolved d (error 3e-2, as without the cancelling pair)
came back without a warning at (h, A) = (1e-4, 1e8) and (1e-6, 1e6); 0.5.1 warned.

Now a tail is listed as rounding only when the field itself is within ``_RHS_NOISE_FACTOR`` of its
measured response to a rounding-size perturbation of the data: the solution here is 1e2-1e3 times
above that response, so it is judged and warned; pure noise (H = 0) is still not judged.

Oracle: d of d'' = H at N = 1024 (no cancelling pair), compared at 2001 points.
"""
import warnings

import numpy as np
import pytest

from conatus.errors import UnderResolvedWarning
from conatus.expert import LBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, discretize, interp, lift

PI = np.pi
F_ = lambda z: np.sin(PI * z) + 0.3 * np.cos(2 * PI * z)            # noqa: E731
F2 = lambda z: -PI ** 2 * np.sin(PI * z) - 1.2 * PI ** 2 * np.cos(2 * PI * z)   # noqa: E731
ZS = np.linspace(-1, 1, 2001)


def _solve(N, A, h, cancel=True):
    cs = CartesianCoordinates("z")
    z = cs["z"]
    bz = Chebyshev(z, N, (-1, 1), dealias=1)
    D = Domain(cs, [bz])
    d, F, G, H = Field("d", D), Field("F", D), Field("G", D), Field("H", D)
    t1, t2 = Field("t1", D.without(z)), Field("t2", D.without(z))
    rhs = Parameter("A", A) * G - Parameter("A", A) * diff(diff(F, z), z) + H if cancel else H
    pb = LBVP([d, t1, t2])
    pb.add_equation((diff(diff(d, z), z) + lift(t1, bz, -1) + lift(t2, bz, -2), rhs))
    pb.add_equation((interp(d, z, "left"), 0))
    pb.add_equation((interp(d, z, "right"), 0))
    data = {H: lambda zz: h * np.tanh((zz - 0.3) / 0.01)}
    if cancel:
        data.update({F: F_, G: F2})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = discretize(pb).solve(data)
    warned = [x for x in w if issubclass(x.category, UnderResolvedWarning) and "under-resolved" in str(x.message)]
    return sol, warned


def _err(sol, ref):
    c = np.asarray(sol.coeffs["d"]).ravel()
    r = np.polynomial.chebyshev.chebval(ZS, np.asarray(ref.coeffs["d"]).ravel())
    return np.abs(np.polynomial.chebyshev.chebval(ZS, c) - r).max() / np.abs(r).max()


@pytest.mark.parametrize("h,A", [(1e-4, 0.0), (1e-4, 1e8), (1e-6, 1e6), (1e-4, 1e6), (1e-2, 1e8)])
def test_unresolved_source_behind_cancellation_is_warned(h, A):
    ref, _ = _solve(1024, 0.0, h, cancel=False)
    sol, warned = _solve(32, A, h, cancel=A > 0)
    err = _err(sol, ref)
    assert err > 1e-2, err                                   # under-resolved: the oracle says so
    assert warned, sol._tails.statement()
    assert any(s.startswith("d along z") for s in sol._tails.bad), sol._tails.statement()
    assert not any(s.startswith("d ") for s in getattr(sol._tails, "rounding", [])), sol._tails.statement()


@pytest.mark.parametrize("A", [1.0, 1e4, 1e8, 1e12])
def test_pure_rounding_noise_is_not_judged(A):
    """H = 0: the right-hand side is the rounding of A G - A F'' and d is its noise."""
    sol, warned = _solve(32, A, 0.0)
    assert not warned and not sol._tails.bad, sol._tails.statement()
    assert any(s.startswith("d along z") for s in getattr(sol._tails, "rounding", [])), sol._tails.statement()


def test_rounding_dominated_source_is_judged_or_listed_with_its_response():
    """(h, A) = (1e-6, 1e8): the rounding of the pair (~1e-4 per coefficient) exceeds h; either
    verdict is defensible, but a listed tail must name the measured response."""
    sol, _ = _solve(32, 1e8, 1e-6)
    for s in getattr(sol._tails, "rounding", []):
        assert "rounding response" in s, s
