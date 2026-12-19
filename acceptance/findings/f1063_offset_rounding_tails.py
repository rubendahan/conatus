"""F1063: a constant offset 1e12 times the variation made an
unresolved state "resolved".

The spectral tails are measured against the variation (the largest coefficient above mode 0), but a
variation below VARIATION_FLOOR = 1e-12 of the mean was taken for a constant (tail 0). The d05h
harness found it on ivp/burgers_coarse at offset 1e12 (UnderResolvedWarning gone, kept at 1e9) and
lbvp/disk_layer_coarse (UNDER-RESOLVED gone). Here the same on a state put in an IVP solver of the
1-D heat equation (Chebyshev N = 30): c_n = 0.8^n, whose tail 0.8^27 / 0.8 = 3.0e-3 is above
RUN_TAIL_TOL = 1e-3, plus an offset C on c_0. Before: at C = 1e12 the run-time check said nothing
and resolution_report said "resolved".
Fix: the rounding of the mean, OFFSET_ROUNDING x eps x |c_0| (the r052j start-check rule), is
subtracted from every tail. A raw tail above the threshold that falls below it once that rounding
is subtracted, the rounding itself being above the threshold, is "not judged" (warning, explain(),
verdict "mean rounding"; conatus.ir.tails.judge_envelope); a raw tail below the threshold is a
verdict.

Oracle: the closed-form tail 0.8^27 / 0.8 and the rounding OFFSET_ROUNDING eps C / 0.8 (100 eps in
an earlier 0.5.2 candidate, 2.8e-2 at C = 1e12; 4 eps in 0.5.2, 1.1e-3: the state is then judged under-resolved).
Controls: C = 0 and 1e6 warned "tail 3.0e-03" (judged); a resolved state 0.3^n at C = 1e12 (raw
tail 1e-14, below every threshold) stays resolved and silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1063, "spectral tails under a huge offset: the rounding of the mean, never a free 'resolved'")
from conatus import resolution as R  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402
from conatus.ir import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, dt, interp,  # noqa: E402
                        lap, lift)
from conatus.timestep import IVPSolver  # noqa: E402

N = 30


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
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s._check_tails()
    msgs = [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]
    rep = R.resolution_report(plan, s)
    e = next(e for e in rep.entries if e.variable == "u")
    return msgs, e.verdict, s.explain()


out = []
for C in (0.0, 1e6):
    msgs, v, _ = state(0.8, C)
    print(f"  0.8^n, C = {C:g}: verdict {v}; warnings {[m[:80] for m in msgs]}", flush=True)
    check(any("tail 3.0e-03" in m for m in msgs), f"C = {C:g}: tail 3.0e-3 not warned: {msgs}")
    check(v in ("under-resolved", "marginal"), f"C = {C:g}: report verdict {v}")
    out.append(f"C {C:g} warned, {v}")
msgs, v, text = state(0.8, 1e12)
print(f"  0.8^n, C = 1e12: verdict {v}; warnings {[m[:100] for m in msgs]}", flush=True)
check(bool(msgs), "C = 1e12: the unresolved state passed the run-time check without a word")
check(v != "resolved", f"C = 1e12: resolution_report says {v} for a state of tail 3.0e-3")
check(any("cannot be judged" in m or "under-resolved" in m for m in msgs), f"C = 1e12: {msgs}")
out.append(f"C 1e12 warned, {v}")
msgs, v, _ = state(0.3, 1e12)
print(f"  0.3^n, C = 1e12: verdict {v}; warnings {[m[:80] for m in msgs]}", flush=True)
check(not msgs and v == "resolved", f"resolved state at C = 1e12: {v}, {msgs}")
out.append(f"0.3^n at 1e12 {v}, silent")
passed("; ".join(out))
