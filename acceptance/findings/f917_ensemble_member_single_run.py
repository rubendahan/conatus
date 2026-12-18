"""F917 (health map: ensembles untested): every ensemble member equals the single
run of its state and parameters, for every scheme the ensemble accepts.

Problems: a reaction-diffusion equation on Chebyshev with tau rows and inhomogeneous boundary
rows (algebraic rows in every step), u_t - u_xx + lift = -a u^2, u(-1) = 1, u(1) = 0, and KS on
Fourier. Oracle: a fresh IVPSolver per member (X set, run(n)). rhs="loop" gives the same bits,
rhs="batched" the same numbers to rounding. Parameter ensembles: a in the right-hand side.
The CN family is refused (the ensemble does not mirror it).
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(917, "ensemble members equal single runs for every accepted scheme")
from conatus.discretize import discretize  # noqa: E402
from conatus.ensembles import Ensemble  # noqa: E402
from conatus.ir import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter,  # noqa: E402
                        RealFourier, diff, dt, interp, lap, lift)
from conatus.timestep import IVPSolver  # noqa: E402

SCHEMES = [("SBDF1", {}), ("SBDF2", {"startup": "lower_order"}), ("SBDF3", {"startup": "rk443"}),
           ("SBDF4", {"startup": "rk443"}), ("RK111", {}), ("RK222", {}), ("RK443", {}),
           ("RKSMR", {}), ("RKGFY", {})]


def reaction(a):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, 24, (-1, 1), dealias=1.5)
    D = Domain(cs, [b])
    u = Field("u", D)
    t1, t2 = Field("t1", D.without(x)), Field("t2", D.without(x))
    pa = Parameter("a", a)
    pb = IVP([u, t1, t2])
    pb.add_equation((dt(u) - lap(u) + lift(t1, b, -1) + lift(t2, b, -2), -pa * u * u))
    pb.add_equation((interp(u, x, "left"), 1.0))
    pb.add_equation((interp(u, x, "right"), 0.0))
    return discretize(pb)


def ks():
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 32, (0, 22.0), dealias=1.5)])
    u = Field("u", D)
    pb = IVP([u])
    pb.add_equation((dt(u) + lap(u) + lap(lap(u)), -u * diff(u, x)))
    return discretize(pb)


def single(plan, scheme, kw, dt_, x0, n):
    s = IVPSolver(plan, scheme, dt_, **kw)
    s.X = np.array(x0, dtype=s.system.dtype)
    s.run(n)
    return np.array(s.X)


rng = np.random.default_rng(930)
worst = 0.0
for scheme, kw in SCHEMES:
    for name, plans, dt_ in (("reaction", [reaction(a) for a in (0.5, 1.0, 2.0)], 1e-3),
                             ("KS", [ks()], 0.01)):
        n = IVPSolver(plans[0], scheme, dt_, **kw).system.n
        X0 = 0.2 * rng.standard_normal((3, n))
        plist = plans if len(plans) == 3 else plans * 3
        ref = np.array([single(p, scheme, kw, dt_, x, 15) for p, x in zip(plist, X0, strict=True)])
        solvers = [IVPSolver(p, scheme, dt_, **kw) for p in plans]
        for rhs in ("loop", "batched"):
            e = (Ensemble.from_solvers(solvers, rhs=rhs) if len(plans) == 3
                 else Ensemble(solvers[0], 3, rhs=rhs))
            e.set_states(X0)
            e.run(15)
            got = e.states()
            rel = float(np.abs(got - ref).max() / np.abs(ref).max())
            if rhs == "loop":
                check(np.array_equal(got, ref), f"{name} {scheme} loop: not bit-identical ({rel:.1e})")
            else:
                worst = max(worst, rel)
                check(rel < 1e-12, f"{name} {scheme} batched: {rel:.1e}")
for scheme in ("CNAB2", "MCNAB2", "CNLF2"):
    ok, _ = refused(Ensemble, IVPSolver(reaction(1.0), scheme, 1e-3), 2, rhs="loop")
    check(ok, f"{scheme}: ensemble accepted a CN multistep solver")
passed(f"9 schemes x 2 problems: loop bit-identical, batched within {worst:.1e}; CN family refused")
