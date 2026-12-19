"""F1061: an unknown coupled to the others only on the right-hand side
was judged against their raw size and went unjudged when small.

The run-time resolution check of polar and spherical plans compares the unknowns in their own units,
the column factors of the group pencil (D7). When the unknowns are coupled only on the right-hand
side (or not at all), the pencil holds no relation between their units: the factors were 1.0 for
both, and the floor (an unknown below RUN_TAIL_FLOOR = 1e-12 of the largest is round-off) became a
raw comparison. Annulus, a = scale x a Gaussian ring of width 0.03 (own radial tail 9e-2 at Nr = 24),
b smooth and O(1), forced by (1/scale) d_phi a / r on the right-hand side: warned "a along r" at
scale 1e-10 to 1e10, silent at scale 1e-14 (0.5.2 candidate; the check is new in 0.5.2).
Fix: an unknown that the left-hand side ties to no other has no unit factor and is judged on its own
size (curvilinear_tails.unit_factors, UnitFactors.cls).

Oracle: the tail of a's radial coefficients computed here with NumPy (largest of the last 10 % over
the largest above index 0). Control: a = 0 beside the same b: silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1061, "run-time resolution check: an unknown without a unit from the pencil is judged alone")
import conatus.expert as C  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402

PC = C.PolarCoordinates("phi", "r")
PHI, R = PC["phi"], PC["r"]


def run(scale, amp, N=24):
    br = C.AnnulusBasis(R, N, (0.2, 1.0), dealias=3 / 2)
    D = C.Domain(PC, [C.RealFourier(PHI, 8, (0, 2 * np.pi), dealias=3 / 2), br])
    a, b = C.Field("a", D), C.Field("b", D)
    ta1, ta2, tb1, tb2 = (C.Field(n, D.without(R)) for n in ("ta1", "ta2", "tb1", "tb2"))
    EP = C.VectorField("EP", C.Domain(PC, [br]))
    pb = C.IVP([a, b, ta1, ta2, tb1, tb2])
    pb.add_equation((C.dt(a) - C.lap(a) + C.lift(ta1, br, -1, lam=2) + C.lift(ta2, br, -2, lam=2), 0))
    pb.add_equation((C.dt(b) - C.lap(b) + C.lift(tb1, br, -1, lam=2) + C.lift(tb2, br, -2, lam=2),
                     (1.0 / scale) * C.dot(EP, C.grad(a))))
    for f in (a, b):
        pb.add_equation((C.interp(f, R, "left"), 0))
        pb.add_equation((C.interp(f, R, "right"), 0))
    plan = discretize(pb, ncc={EP: lambda P, Rr: np.array([1 + 0 * Rr + 0 * P, 0 * Rr + 0 * P])})
    s = C.IVPSolver(plan, "RK443", 1e-4)
    s.set_state({a: lambda P, Rr: amp * np.exp(-((Rr - 0.6) / 0.03) ** 2) * (1 + 0.5 * np.cos(P)),
                 b: lambda P, Rr: (Rr - 0.2) * (1 - Rr) * (1 + 0.3 * np.cos(P))})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.run(5)
    ca = np.abs(s.coeffs("a"))
    k = max(2, int(np.ceil(0.1 * N)))
    own = float(ca[..., N - k:].max() / ca[..., 1:].max()) if ca[..., 1:].max() > 0 else 0.0
    return [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)], own


lines = []
for scale in (1e-14, 1.0, 1e10):
    msgs, own = run(scale, scale)
    print(f"  scale {scale:g}: own radial tail of a {own:.1e}; warnings {[m[:100] for m in msgs]}",
          flush=True)
    check(own > 1e-3, f"scale {scale:g}: a is not under-resolved (own tail {own:.1e})")
    check(bool(msgs) and "a along r" in msgs[0], f"scale {scale:g}: a's own tail {own:.1e} without "
          "a warning")
    lines.append(f"{scale:g} warned")
msgs, _ = run(1.0, 0.0)
check(not msgs, f"a = 0 beside a smooth b: warned {msgs}")
passed("scale " + ", ".join(lines) + "; a = 0 silent")
