"""F1182: directions of 8 to 20 modes were left out of the run-time resolution check.

A cap exp(-(theta / 0.1)^2) on 20 degrees of the sphere is 8 % off its values, and J_0(j_8 r) on 16 radial
coefficients of the disk 1e-3 off; both runs were silent (explain() alone said "not judged"). They are
now judged on their last two modes. Oracles: the cap; exp(-j^2 t) J_0(j r). Control: a resolved mode on
N = 16 Chebyshev coefficients stays silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.special import j0, jn_zeros

start(1182, "the run-time check judges directions of 8 to 20 modes")
import conatus as cn  # noqa: E402
import conatus.expert as C  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402


def said(fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    return sum(issubclass(x.category, UnderResolvedWarning) for x in w)


def cap(L):
    s2 = C.S2Coordinates("phi", "theta")
    D = C.Domain(s2, [C.RealFourier(s2["phi"], 4, (0, 2 * np.pi), dealias=1.5), C.SphereBasis(s2["theta"], L, dealias=1.5)])
    u = C.Field("u", D)
    pb = C.IVP([u])
    pb.add_equation((C.dt(u) - 1e-6 * C.lap(u), 0))
    plan = discretize(pb)
    s = C.IVPSolver(plan, "RK443", 1e-3)

    def f(P, Th):
        return np.exp(-(Th / 0.1) ** 2) + 0 * P
    s.set_state({u: f})
    n = said(lambda: s.run(2))
    P, Th = np.meshgrid(*plan.space.grids(False), indexing="ij")
    return float(np.abs(s.grid("u") - f(P, Th)).max()), n


def bessel(N):
    pc = C.PolarCoordinates("phi", "r")
    br = C.DiskBasis(pc["r"], N, 1.0, dealias=1.5)
    D = C.Domain(pc, [C.RealFourier(pc["phi"], 4, (0, 2 * np.pi), dealias=1.5), br])
    u, tu = C.Field("u", D), C.Field("tu", D.without(pc["r"]))
    pb = C.IVP([u, tu])
    pb.add_equation((C.dt(u) - C.lap(u) + C.lift(tu, br, -1, lam=2), 0))
    pb.add_equation((C.interp(u, pc["r"], "right"), 0))
    plan = discretize(pb)
    j = jn_zeros(0, 8)[-1]
    s = C.IVPSolver(plan, "RK443", 2e-6)
    s.set_state({u: lambda P, R: j0(j * R) + 0 * P})
    n = said(lambda: s.run(10))
    P, R = np.meshgrid(*plan.space.grids(False), indexing="ij")
    return float(np.abs(s.grid("u") - np.exp(-j * j * 2e-5) * j0(j * R)).max()), n


def heat():
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat", k=1.0)
    m.scalar("T")
    m.equations("dt(T) - k*lap(T) = 0")
    m.at("walls", T=0)
    s = m.simulate(N=16, scheme="RK443", dt=1e-3)
    s.initial(T=lambda z: np.cos(np.pi * z / 2))
    n = said(lambda: s.run(steps=100))
    z = np.ravel(s.coordinate("z"))
    return float(np.abs(np.ravel(s.grid("T")) - np.exp(-np.pi ** 2 / 4 * s.t) * np.cos(np.pi * z / 2)).max()), n


ec, nc = cap(20)
check(ec < 1e-3 or nc >= 1, f"cap on 20 degrees: error {ec:.1e}, no UnderResolvedWarning")
eb, nb = bessel(16)
check(eb < 1e-4 or nb >= 1, f"J_0(j_8 r) on 16 radial coefficients: error {eb:.1e}, no UnderResolvedWarning")
eh, nh = heat()
check(eh < 1e-6 and nh == 0, f"control, heat on N = 16: error {eh:.1e}, {nh} warning(s)")
passed(f"cap {ec:.1e} warned; Bessel {eb:.1e} warned; heat N 16 {eh:.1e} silent")
