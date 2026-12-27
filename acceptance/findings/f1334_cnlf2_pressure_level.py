"""F1334, a run that stops: any flow with a pressure stepped by CNLF2. The value written for the pressure and
the taus after a step is an extrapolation of step means; on the combinations that a boundary condition, a gauge or a tau
row fixes by itself (integ(p) = 0) it multiplied rounding by 1.19 per step, and the run stopped after a few thousand steps.

Oracle: the closed-form decaying Stokes mode between no-slip walls with its pressure, plus the hydrostatic pressure
sin(pi z)/pi of a force cos(pi z) ez. Pass: CNLF2 and MCNAB2 reach step 8000 with velocity and pressure within 1e-3 of it."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.optimize import brentq

start(1334, "CNLF2 with a pressure over 8000 steps")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
NU, DT = 0.01, 1e-2
P = brentq(lambda p: p * np.sin(p) + np.tanh(1.0) * np.cos(p), np.pi / 2, np.pi, xtol=1e-15)
RATE = -NU * (1 + P * P)


def velocity(x, z):
    g = np.cos(P * z) / np.cos(P) - np.cosh(z) / np.cosh(1.0)
    dg = -P * np.sin(P * z) / np.cos(P) - np.sinh(z) / np.cosh(1.0)
    return np.array([dg * np.cos(x), g * np.sin(x)])


out = []
for scheme in ("CNLF2", "MCNAB2"):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=NU)
    m.velocity("u")
    m.pressure("p")
    m.given(G=lambda z: np.cos(np.pi * z))
    m.equations("dt(u) - nu*lap(u) + grad(p) = G*ez", "div(u) = 0")
    m.at("walls", u=0)
    s = m.simulate((8, 24), scheme=scheme, dt=DT)
    s.initial(u=velocity, check=False)
    X, Z = np.meshgrid(np.asarray(s.coordinate("x")), np.asarray(s.coordinate("z")), indexing="ij")
    for n in range(1, 9):
        try:
            s.run(steps=1000)
        except (FloatingPointError, cn.errors.ConatusError) as e:  # the fault itself
            check(False, f"{scheme} stopped at step {s.solver.iteration} ({type(e).__name__})")
        a = np.exp(RATE * s.t)
        eu = float(np.abs(np.asarray(s.grid("u")) - a * velocity(X, Z)).max())
        p = a * RATE * np.sinh(Z) / np.cosh(1.0) * np.sin(X) + np.sin(np.pi * Z) / np.pi
        ep = float(np.abs(np.asarray(s.grid("p")) - p).max())
        check(eu < 1e-3 and ep < 1e-3, f"{scheme} step {1000 * n}: velocity off by {eu:.1e}, pressure by {ep:.1e}")
    out.append(f"{scheme} velocity {eu:.0e}, pressure {ep:.0e}")
passed("; ".join(out))
