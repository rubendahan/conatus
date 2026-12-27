"""F1233: points of a continuous spectrum passed the drift test without a warning.

Inviscid plane Couette flow U = y: (U - c)(v'' - a^2 v) = 0 with v = 0 at the walls has no regular
discrete mode (v'' - a^2 v is invertible); its spectrum is the continuum c in [-1, 1]. The discrete
values are close to the roots of T_(N-2), and c = +-cos(pi/4) is one of them whenever N is divisible
by 4: N = 32 and 48 both have it, so the drift test returned two "converged modes" silently. Fix: a mode
whose eigenfunction is resolved at neither resolution is warned (kept: the values are samples of the
continuum). Since 0.5.3 the product with U - c, which varies between the walls, is used whole: the values are
then near those roots, not on them (7e-6 off at N = 32, 8e-7 at 64), and move with N: with 32 and 48 none is found again
within 1e-6, a refusal ("removed every mode"); with 64 and 128 some are, with the warning. Both answers are right, a warning or this refusal; silence is
the fault. Control: Orr-Sommerfeld at Re = 1e4 (Orszag 1971: 0.23752649 + 0.00373967i) is silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1233, "drift test: a value repeating at two resolutions without a resolved mode is warned")
import conatus as cn  # noqa: E402


def solve(m, *a, **kw):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            res = m.eigenvalues(*a, drift_tol=1e-6, **kw)
        except cn.errors.ResolutionError as e:
            if "the drift test removed every mode" not in str(e):
                raise
            return None, [e]
    return res, [w for w in rec if "Resolution" in w.category.__name__ or "Correctness" in w.category.__name__]


m = cn.Model(cn.Box(y=cn.walls(-1, 1)), alpha=1.0)
m.scalar("v")
m.given(U=lambda y: y + 0 * y)
m.eigenvalue("c", growth="imag")
m.equations("(U - c)*(dy(dy(v)) - alpha**2*v) = 0")
m.at("walls", "v = 0")
for N, N2 in ((32, 48), (64, 128)):
    res, warned = solve(m, N, drift=N2)
    check(bool(warned), f"N = {N}, {N2}: {'' if res is None else np.round(res.values.real, 4)} returned as found again, no warning")
res, warned = solve(cn.problems.native.orr_sommerfeld(Re=1e4, alpha=1.0, flow="poiseuille"), 64, drift=96)
check(res is not None, "control: refused")
err = abs(res.values[res.order()[0]] - (0.23752649 + 0.00373967j))
check(err < 1e-7 and not warned, f"control: c off by {err:.1e}, warned {bool(warned)}")
passed("values of the continuum refused or warned; Orr-Sommerfeld silent")
