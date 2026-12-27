"""F1194 (7E-3): Poisson on a rational map of the half line refused as rank deficient.

u'' = 2 / (1 + y)^3, u(0) = 1, u(inf) = 0: the singular values fall below rounding (N = 60 and
above) although the answer is accurate. Oracle: u = 1 / (1 + y). Control: a missing gauge is
still refused.
"""
from _acceptance import check, passed, start

start(1194, "rank verdict on a rationally mapped axis")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.expert import LBVP, CartesianCoordinates, Domain, Field, diff, discretize, interp  # noqa: E402
from conatus.ir.maps import MappedChebyshev, RationalMap  # noqa: E402

worst = 0.0
for L in (1.0, 2.0):
    for N in (60, 80, 100, 128):
        cs = CartesianCoordinates("y")
        y = cs["y"]
        D = Domain(cs, [MappedChebyshev(y, N, RationalMap(L), dealias=1)])
        u, F = Field("u", D), Field("F", D)
        pb = LBVP([u])
        pb.add_equation((diff(diff(u, y), y), F))
        pb.add_bc((interp(u, y, 0.0), 1.0), interp(u, y, np.inf))
        try:
            sol = discretize(pb).solve({F: lambda Y: 2 / (1 + Y)**3})
        except Exception as err:  # noqa: BLE001 -- the refusal is the finding
            check(False, f"L = {L:g}, N = {N}: {type(err).__name__}")
        Y = np.ravel(sol.coordinate("y"))
        e = float(np.max(np.abs(np.ravel(sol.grid("u")) - 1 / (1 + Y))))
        check(e < (1e-9 if N < 100 else 1e-8), f"L = {L:g}, N = {N}: error {e:.1e}")
        worst = max(worst, e)
m = cn.Model(cn.Box(z=cn.walls(0, 1)))
m.scalar("u")
m.given(f=lambda z: np.cos(np.pi * z))
try:
    m.equations("dz(dz(u)) = f")
    m.at("walls", "dz(u) = 0")
    m.solve(64)
    refused = "solved"
except Exception as err:  # noqa: BLE001
    refused = type(err).__name__
check(refused != "solved", "pure Neumann problem without a gauge: solved")
passed(f"N = 60 to 128, error at most {worst:.0e}; missing gauge refused ({refused})")
