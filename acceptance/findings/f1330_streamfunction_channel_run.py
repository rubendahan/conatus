"""F1330, silent wrong result then overflow: plane Poiseuille in streamfunction form. The taus of
dt(lap(q)) - nu*lap(lap(q)) = ... went into the last Chebyshev modes, which gives one false growing mode per wavenumber
and parity (rate up to nu N^4): 0.5.2 overflows at Re 1e3, N 64, dt 5e-3, and returns wrong finite values before that.

Oracle: the same flow in velocity-pressure form (second-order equations, without such modes), same N, scheme, step and
start. Pass: the wall-normal velocity agrees to 1e-4 at t = 0.5 with RK222, SBDF2 and CNAB2."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1330, "streamfunction form of a channel flow: a run equals the velocity-pressure form")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
Re, N, DT = 1e3, 64, 5e-3
box = cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1))


def dx(a):
    k = np.fft.rfftfreq(a.shape[0], 1 / a.shape[0])[:, None]
    return np.fft.irfft(1j * k * np.fft.rfft(a, axis=0), a.shape[0], axis=0)


def streamfunction(scheme):
    m = cn.Model(box, nu=1 / Re)
    m.scalar("q")
    m.given(U=lambda z: 1 - z * z)
    m.equations("dt(lap(q)) - nu*lap(lap(q)) = -U*dx(lap(q)) + dz(dz(U))*dx(q) - dz(q)*dx(lap(q)) + dx(q)*dz(lap(q))")
    m.at("walls", "q = 0", "dz(q) = 0")
    s = m.simulate((16, N), scheme=scheme, dt=DT)
    s.initial(q=lambda x, z: 1e-3 * (1 - z * z) ** 2 * np.cos(x), check=False)
    s.run(steps=100)
    return -dx(np.asarray(s.grid("q")))


def velocity(scheme):
    m = cn.Model(box, nu=1 / Re)
    m.velocity("u")
    m.pressure("p")
    m.given(U=lambda z: 1 - z * z)
    m.equations("dt(u) - nu*lap(u) + grad(p) = -U*dx(u) - (u@ez)*dz(U)*ex - u@grad(u)", "div(u) = 0")
    m.at("walls", u=0)
    s = m.simulate((16, N), scheme=scheme, dt=DT)
    s.initial(u=lambda x, z: np.array([-4e-3 * z * (1 - z * z) * np.cos(x), 1e-3 * (1 - z * z) ** 2 * np.sin(x)]), check=False)
    s.run(steps=100)
    return np.asarray(s.grid("u"))[1]


err = {}
for scheme in ("RK222", "SBDF2", "CNAB2"):
    ref = velocity(scheme)
    try:
        got = streamfunction(scheme)
        err[scheme] = float(np.abs(got - ref).max() / np.abs(ref).max())
    except (FloatingPointError, cn.errors.ConatusError) as e:  # an overflow is the fault itself
        check(False, f"{scheme}: the streamfunction run stopped ({type(e).__name__})")
    check(err[scheme] < 1e-4, f"{scheme}: relative difference {err[scheme]:.1e} with the velocity-pressure form")
passed("differences " + ", ".join(f"{k} {v:.0e}" for k, v in err.items()))
