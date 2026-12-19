"""F1052, silent wrong result: an under-resolved LBVP solution was not warned
when its right-hand side also held a pair of large terms that cancel. d'' = A G - A F'' + H, d(+-1) = 0, G = F''
in closed form, H = h tanh((z - 0.3)/0.01) at N = 32: at (h, A) = (1e-4, 1e8) and (1e-6, 1e6) the tail of d
was listed as "at the rounding of a right-hand side whose terms cancel" (threshold 1e3 eps x terms/value) and
no UnderResolvedWarning was raised, although d is 3e-2 off, as without the pair (0.5.1 warned).

Oracle: d of d'' = H at N = 1024. Pass: every under-resolved case warns and its tail is judged; the noise of the
pair alone (H = 0) is not judged."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1052, "LBVP: an unresolved source behind cancelling terms is still warned")
from conatus.errors import UnderResolvedWarning  # noqa: E402
from conatus.expert import (LBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff,  # noqa: E402
                            discretize, interp, lift)

PI = np.pi
ZS = np.linspace(-1, 1, 2001)


def solve(N, A, h, cancel=True):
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
        data.update({F: lambda zz: np.sin(PI * zz) + 0.3 * np.cos(2 * PI * zz),
                     G: lambda zz: -PI ** 2 * np.sin(PI * zz) - 1.2 * PI ** 2 * np.cos(2 * PI * zz)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = discretize(pb).solve(data)
    return sol, any(issubclass(x.category, UnderResolvedWarning) and "under-resolved" in str(x.message) for x in w)


for h, A in ((1e-4, 1e8), (1e-6, 1e6), (1e-4, 1e6), (1e-2, 1e8)):
    ref, _ = solve(1024, 0.0, h, cancel=False)
    sol, warned = solve(32, A, h)
    r = np.polynomial.chebyshev.chebval(ZS, np.asarray(ref.coeffs["d"]).ravel())
    err = np.abs(np.polynomial.chebyshev.chebval(ZS, np.asarray(sol.coeffs["d"]).ravel()) - r).max() / np.abs(r).max()
    check(warned and any(s.startswith("d along z") for s in sol._tails.bad),
          f"h = {h:g}, A = {A:g}: d {err:.1e} off, warned={warned}, {sol._tails.statement()}")
for A in (1.0, 1e8):
    sol, warned = solve(32, A, 0.0)
    check(not warned and not sol._tails.bad, f"noise of the pair alone, A = {A:g}: judged ({sol._tails.statement()})")
passed("an under-resolved source behind cancelling terms warns; the noise of the pair alone is not judged")
