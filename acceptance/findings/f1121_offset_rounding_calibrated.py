"""F1121: with the rounding of a mean taken as 100 eps of it, a
real under-resolution was "not judged" from an offset 4.5e10 times the variation.

The spectral tails of 0.5.2 took the rounding of a mean C as 100 eps C. The rounding measured after
a grid round trip is 0.24 to 0.59 eps C on any coefficient (0.03 to 0.10 eps C in the tail window),
so from C = 1e11 an unresolved state 0.8^n (tail 3.0e-3) was "cannot be judged" at run time, and a
Fourier series 0.75^k at C = 1e11 lost its correct "under-resolved" in resolution_report ("mean
rounding"). Fix: one constant, conatus.tolerances.OFFSET_ROUNDING = 4 (the step-error control's
value), shared by the tails and the start check.

Oracle: closed-form tails, 0.8^27 / 0.8 = 3.0e-3 (Chebyshev N = 30) and 0.75^28 / 0.75 = 4.2e-4
(RealFourier N = 64, report window of 4 of 32 mode numbers), against 4 eps C over the variation.
Control: C = 0 gives the same verdicts.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1121, "spectral tails: the rounding of a mean calibrated, real tails judged up to C = 1e12")
import conatus as cn  # noqa: E402
from conatus import resolution as R  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402
from conatus.ir import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, dt, interp,  # noqa: E402
                        lap, lift)
from conatus.timestep import IVPSolver  # noqa: E402

N = 30


def cheb(C):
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
    c = 0.8 ** np.arange(N)
    c[0] += C
    s.X = s.system.gather_state([c if v is u else np.zeros(sh)
                                 for v, sh in zip(s.system.variables, s.system.var_shapes, strict=True)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s._check_tails()
    return [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


def fourier(C):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="h", D=0.01)
    m.scalar("u")
    m.equations("dt(u) - D*dx(dx(u)) = 0")
    sim = m.simulate(N=64, scheme="RK443", dt=1e-3)
    K = np.arange(1, 32)
    sim.initial(u=lambda x: C + (0.75 ** K[:, None] * np.cos(K[:, None] * x[None, :])).sum(0),
                check=False)
    return next(e for e in R.resolution_report(sim.plan, sim.solver).entries if e.variable == "u")


out = []
for C in (0.0, 1e11, 1e12):
    msgs = cheb(C)
    print(f"  0.8^n, C = {C:g}: {[m[:110] for m in msgs]}", flush=True)
    check(any("under-resolved" in m and "tail 3.0e-03" in m for m in msgs),
          f"C = {C:g}: the tail 3.0e-3 is not warned as under-resolved: {msgs}")
    out.append(f"0.8^n at {C:g} under-resolved")
for C in (0.0, 1e11):
    e = fourier(C)
    print(f"  0.75^k, C = {C:g}: verdict {e.verdict}, tail {e.tail:.2e}", flush=True)
    check(e.verdict == "under-resolved", f"Fourier C = {C:g}: verdict {e.verdict}")
    # as measured: the exact tail plus at most the rounding of the mean, 4 eps C / 0.75
    check(abs(e.tail - 0.75 ** 28 / 0.75) <= 1e-9 + 4 * 2.220446049250313e-16 * C / 0.75,
          f"Fourier C = {C:g}: tail {e.tail}")
    out.append(f"0.75^k at {C:g} {e.verdict}")
passed("; ".join(out))
