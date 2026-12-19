"""F1120: an unresolved state under an offset above about
4.5e13 times its variation was "resolved", tail 0.0, with no warning; a large tail still warned
was shown reduced (0.26 as 3.0e-2).

The tails of 0.5.2 judged a direction against the rounding of its mean (OFFSET_ROUNDING x eps x
the mode-0 coefficient). When the variation was at or below that rounding, the field was read as a
constant: tail 0, "resolved", silent, at run time, in resolution_report and for ragged disk rows
alike (a disk m = 20 row under C = 1e14: silent). And a tail still above the threshold was printed
with the rounding subtracted. Fix: the tail is reported as measured, with the rounding beside it;
a variation not above the rounding, or a threshold within it, is "not judged" (warned at run
time, verdict "mean rounding"), never resolved.

Oracle: closed-form tails of c_n = r^n on a Chebyshev heat plan (N = 30): 0.8^27 / 0.8 = 3.0e-3,
0.95^27 / 0.95 = 0.26; a disk m = 20 row 0.85^j over its 38 coefficients (tail 4.7e-3).
Control: a resolved state 0.3^n at C = 1e12 stays resolved and silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1120, "spectral tails: an offset above the variation's rounding is never 'resolved'")
import conatus.expert as X  # noqa: E402
from conatus import resolution as R  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402
from conatus.ir import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, dt, interp,  # noqa: E402
                        lap, lift)
from conatus.timestep import IVPSolver  # noqa: E402

N = 30


def warned(s):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s._check_tails()
    return [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


def state(r, C):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (-1, 1), dealias=1.5)
    D = Domain(cs, [b])
    u, t1, t2 = Field("u", D), Field("t1", D.without(x)), Field("t2", D.without(x))
    pb = IVP([u, t1, t2], name="heat 1D")
    pb.add_equation((dt(u) - lap(u) + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(u, x, "left"), 0))
    pb.add_equation((interp(u, x, "right"), 0))
    plan = discretize(pb)
    s = IVPSolver(plan, "SBDF1", 1e-3)
    c = r ** np.arange(N)
    c[0] += C
    s.X = s.system.gather_state([c if v is u else np.zeros(sh)
                                 for v, sh in zip(s.system.variables, s.system.var_shapes, strict=True)])
    msgs = warned(s)
    e = next(e for e in R.resolution_report(plan, s).entries if e.variable == "u")
    return msgs, e


def disk_row(C):
    PC = X.PolarCoordinates("phi", "r")
    P, Rr = PC["phi"], PC["r"]
    bp = X.RealFourier(P, 64, (0, 2 * np.pi), dealias=3 / 2)
    br = X.DiskBasis(Rr, 48, 1.0, dealias=3 / 2)
    D = X.Domain(PC, [bp, br])
    c, t1 = X.Field("c", D), X.Field("t1", D.without(Rr))
    pb = X.IVP([c, t1])
    pb.add_equation((X.dt(c) - 1e-5 * X.lap(c) + X.lift(t1, br, -1, lam=2), 0))
    pb.add_equation((X.interp(c, Rr, "right"), 0))
    plan = discretize(pb)
    s = X.IVPSolver(plan, "RK443", 0.01)
    S = plan.space
    k = s.system.variables.index(c)
    a = np.zeros(s.system.var_shapes[k])
    a[list(S.ms).index(20), :S.ops.size(20)] = 0.85 ** np.arange(S.ops.size(20))
    a[list(S.ms).index(0), 0] += C
    s.X = s.system.gather_state([a if v is c else np.zeros(sh)
                                 for v, sh in zip(s.system.variables, s.system.var_shapes, strict=True)])
    return warned(s)


out = []
for C in (5.3e13, 5e14):
    msgs, e = state(0.8, C)
    print(f"  0.8^n, C = {C:g}: verdict {e.verdict} tail {e.tail:.1e}; warnings {[m[:90] for m in msgs]}",
          flush=True)
    check(e.verdict != "resolved", f"C = {C:g}: report says resolved for a tail of 3.0e-3")
    check(any("cannot be judged" in m or "under-resolved" in m for m in msgs),
          f"C = {C:g}: no warning for a state of tail 3.0e-3")
    out.append(f"0.8^n at {C:g}: {e.verdict}, warned")
msgs, e = state(0.95, 1e13)
print(f"  0.95^n, C = 1e13: verdict {e.verdict} tail {e.tail:.2e}; warnings {[m[:110] for m in msgs]}",
      flush=True)
check(any("tail 2.6e-01" in m for m in msgs), f"tail 0.26 not shown as measured: {msgs}")
out.append("0.95^n at 1e13 shown 2.6e-01")
msgs = disk_row(1e14)
print(f"  disk m = 20 row, C = 1e14: warnings {[m[:110] for m in msgs]}", flush=True)
check(bool(msgs), "disk row of tail 4.7e-3 under C = 1e14: silent")
out.append("disk row at 1e14 warned")
msgs, e = state(0.3, 1e12)
check(not msgs and e.verdict == "resolved", f"resolved 0.3^n at C = 1e12: {e.verdict}, {msgs}")
out.append("0.3^n at 1e12 resolved, silent")
passed("; ".join(out))
