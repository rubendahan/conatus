"""F1270: a channel flow in metres and seconds grew without bound and stopped on NaN.

Water, 10 cm, 2 cm/s, N = 32: the divergence tau had coefficient 1 in any unit and its feedback was not
damped by viscosity. Oracle: the same run without dimensions.
"""
import warnings

from _acceptance import check, passed, start

start(1270, "channel flow in SI units")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")


def run(L, U, nu):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi * L), y=cn.walls(-L, L)), nu=nu, G=2 * nu * U / L ** 2)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u) + G*ex", "div(u) = 0")
    m.at("walls", u=0)
    s = m.simulate((8, 32), scheme="RK222", dt=0.02 * L / U)

    def ic(x, y):
        X, Y, q = x / L, y / L, 1 - (y / L) ** 2
        return np.array([U * (q - 1e-2 * 4 * Y * q * np.cos(X)), U * 1e-2 * q * q * np.sin(X)])
    s.initial(u=ic)
    s.run(steps=600)
    return np.asarray(s.grid("u")) / U


ref = run(1.0, 1.0, 1e-3)
wave = float(np.max(np.abs(ref - ref.mean(axis=1, keepdims=True))))
try:
    e = float(np.max(np.abs(run(0.05, 0.02, 1e-6) - ref))) / wave
except Exception as err:  # noqa: BLE001 -- NaN is the finding
    check(False, type(err).__name__)
check(e < 1e-4, f"error {e:.1e} of the perturbation at t = 12 U/L")
passed(f"error {e:.1e} of the perturbation at t = 12 U/L")
