"""F1271: an ordinary channel flow without dimensions blew up on a fine horizontal grid.

Poiseuille flow, Re = 3000, 200 Fourier modes and 64 Chebyshev modes: high wavenumbers grew and the run
stopped on NaN near t = 2. Oracle: linear theory, high modes of 1e-8 stay small.
"""
import warnings

from _acceptance import check, passed, start

start(1271, "channel flow with a fine horizontal grid")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
Re, Nx = 3000.0, 200
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), nu=1 / Re, G=2 / Re)
m.velocity("u")
m.pressure("p")
m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u) + G*ex", "div(u) = 0")
m.at("walls", u=0)
s = m.simulate((Nx, 64), scheme="RK222", dt=2e-3)


def ic(x, y):
    q, ks = 1 - y * y, (25, 50, 75, 98)
    A = 1e-3 * np.cos(x) + 1e-8 * sum(np.cos(k * x) for k in ks)
    B = -1e-3 * np.sin(x) - 1e-8 * sum(k * np.sin(k * x) for k in ks)
    return np.array([q - 4 * y * q * A, -q * q * B])


def high():
    return float(np.max(np.abs(np.fft.rfft(np.asarray(s.grid("u"))[1], axis=0))[Nx // 6:])) / Nx


s.initial(u=ic)
h0 = high()
try:
    s.run(steps=1000)
except Exception as err:  # noqa: BLE001 -- NaN is the finding
    check(False, type(err).__name__)
h = high()
check(h <= h0, f"modes above k = 33: {h0:.1e} at t = 0, {h:.1e} at t = 2")
passed(f"modes above k = 33: {h0:.1e} at t = 0, {h:.1e} at t = 2")
