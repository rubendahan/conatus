"""F1122: an unknown of round-off size, coupled to the others
only through the right-hand side, was warned "under-resolved".

On polar and spherical plans an unknown that the left-hand side ties to no other has no unit
factor and is judged on its own size (it must never be compared with another unknown's raw size).
An unknown made of round-off then warned: on a disk (N = 48) b fed only by
(c + 1)^2 - c^2 - 2c - 1, zero in exact arithmetic, has size 1e-18 and a flat spectrum, and the
run warned "b along phi tail 0.95, b along r tail 0.84". Fix: such an unknown is not judged when
its size is at most the rounding of the terms of its own equation accumulated over the run
(OFFSET_ROUNDING eps x the largest term x the elapsed time), with a note in explain().

Oracle: the exact forcing is zero, so b is round-off; its size is printed beside the rounding level
(terms of size about 1 over t = 0.5). Control: b started at 1e-10 x an unresolved pattern
(r^20 cos 20 phi cos 80 r^2, far above that rounding) is still warned.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1122, "run-time resolution check: a round-off unknown fed by its right-hand side is not judged")
import conatus.expert as X  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402


def run(b0):
    PC = X.PolarCoordinates("phi", "r")
    P, R = PC["phi"], PC["r"]
    bp = X.RealFourier(P, 64, (0, 2 * np.pi), dealias=3 / 2)
    br = X.DiskBasis(R, 48, 1.0, dealias=3 / 2)
    D = X.Domain(PC, [bp, br])
    c, t1, b, tb = (X.Field("c", D), X.Field("t1", D.without(R)), X.Field("b", D),
                    X.Field("tb", D.without(R)))
    U = X.VectorField("U", X.Domain(PC, [br]))
    pb = X.IVP([c, t1, b, tb])
    pb.add_equation((X.dt(c) - 1e-5 * X.lap(c) + X.lift(t1, br, -1, lam=2), -X.dot(U, X.grad(c))))
    pb.add_equation((X.interp(c, R, "right"), 0))
    pb.add_equation((X.dt(b) - 1e-5 * X.lap(b) + X.lift(tb, br, -1, lam=2),
                     (c + 1) * (c + 1) - c * c - 2 * c - 1))
    pb.add_equation((X.interp(b, R, "right"), 0))
    plan = discretize(pb, ncc={U: lambda p, r: np.array([r ** 3 + 0 * p, 0 * r + 0 * p])})
    s = X.IVPSolver(plan, "RK443", 0.01)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.set_state({c: lambda p, r: r ** 2 * np.cos(2 * p) * (1 - r ** 2),
                     b: lambda p, r: b0 * r ** 20 * np.cos(20 * p) * np.cos(80 * r ** 2)})
        s.run(50)
    msgs = [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)
            and "b along" in str(x.message)]
    note = [ln.strip() for ln in s.explain().splitlines() if "round-off, not a field" in ln]
    return float(np.abs(s.coeffs("b")).max()), msgs, note


size, msgs, note = run(0.0)
print(f"  b fed by round-off: size {size:.1e}; warnings {[m[:100] for m in msgs]}; note {note}", flush=True)
check(size < 1e-15, f"b is not round-off here: {size:.1e}")
check(not msgs, f"round-off b warned under-resolved: {msgs}")
check(bool(note), "no explain() note for the round-off unknown")
size1, msgs1, _ = run(1e-10)
print(f"  b started at 1e-10 x an unresolved pattern: size {size1:.1e}; warnings {[m[:100] for m in msgs1]}",
      flush=True)
check(size1 > 1e-12 and bool(msgs1), f"control: b of size {size1:.1e} not warned")
passed(f"round-off b ({size:.1e}) not judged, noted; b of {size1:.1e} warned")
