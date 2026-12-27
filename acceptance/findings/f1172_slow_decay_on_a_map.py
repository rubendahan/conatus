"""F1172: a solution that decays as a power of y on an infinite axis was called resolved.

u'' = F on (0, inf) with the rational map, u = (1 + y)^-1/2: at N = 32 and 48 the tail is 3e-5 and
8e-6, below the level, and the error 1e-2 and 8e-3, with no warning. The coefficients fall as a
power of the mode number, so what is left out is their sum, about N times the tail. That sum is now
estimated on a mapped axis and warned.

Oracle: the closed form. Control: 1/(1 + y) and exp(-y), which the map resolves, are silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1172, "slow decay on an infinite axis is warned")
from conatus.errors import UnderResolvedWarning  # noqa: E402
from conatus.expert import (  # noqa: E402
    LBVP, CartesianCoordinates, Domain, Field, diff, discretize, grid, interp)
from conatus.ir.maps import MappedChebyshev, RationalMap  # noqa: E402


def solve(N, u, F):
    def at(fn):
        return lambda y: np.where(np.isfinite(y), fn(np.where(np.isfinite(y), y, 0.0)), 0.0)
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, N, RationalMap(2.0), dealias=1)])
    v, f = Field("u", D), Field("F", D)
    pb = LBVP([v])
    pb.add_equation((diff(diff(v, y), y), f))
    pb.add_bc((interp(v, y, 0.0), 1.0), (interp(v, y, np.inf), 0.0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = discretize(pb).solve({f: at(F)})
    Y = np.asarray(grid(D.bases[0], dealias=False)).ravel()
    return (np.abs(sol.grid("u").ravel() - at(u)(Y)).max(),
            any(issubclass(x.category, UnderResolvedWarning) for x in w))


for N in (32, 48):
    err, said = solve(N, lambda y: (1 + y) ** -0.5, lambda y: 0.75 * (1 + y) ** -2.5)
    check(said or err < 1e-3, f"(1 + y)^-1/2 at N = {N}: error {err:.1e}, silent")
for name, u, F in (("1/(1+y)", lambda y: 1 / (1 + y), lambda y: 2 / (1 + y) ** 3),
                   ("exp(-y)", lambda y: np.exp(-y), lambda y: np.exp(-y))):
    e, w = solve(48, u, F)
    check(e < 1e-4 and not w, f"{name}: error {e:.1e}, warned: {w}")
passed(f"error {err:.1e} at N = 48 warned; resolved decays silent")
