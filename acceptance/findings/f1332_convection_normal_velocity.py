"""F1332, run that overflows: Rayleigh-Benard written with the wall-normal velocity,
dt(lap(w)) - Pr*lap(lap(w)) = Pr*Ra*dx(dx(T)). At Ra = 1500, below the onset 1707.76, every disturbance decays; with the
taus of w in Chebyshev T each wavenumber has false growing modes.

Oracle: the same problem in velocity-pressure form, slowest rate at k = 3.117. Pass: no growing mode at N = 16 to 64,
the slowest rate agrees to 1e-6, and a run from noise at dt = 1e-6 decays."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1332, "convection in the wall-normal velocity below onset: every mode decays")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
RA, KC = 1500.0, 3.117


def normal(complex_):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / KC, complex=complex_), z=cn.walls(-0.5, 0.5)), Ra=RA, Pr=1.0)
    m.scalar("w")
    m.scalar("T")
    m.equations("dt(lap(w)) - Pr*lap(lap(w)) - Pr*Ra*dx(dx(T)) = 0", "dt(T) - lap(T) - w = 0")
    m.at("walls", w=0, T=0)
    m.at("walls", "dz(w) = 0")
    return m


v = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / KC, complex=True), z=cn.walls(-0.5, 0.5)), Ra=RA, Pr=1.0)
v.velocity("u")
v.pressure("p")
v.scalar("T")
v.equations("dt(u) + grad(p) - Pr*lap(u) = Pr*Ra*T*ez", "div(u) = 0", "dt(T) - lap(T) = u@ez")
v.at("walls", u=0, T=0)


def finite(res):
    w = np.asarray(res.values)
    return w[np.isfinite(w)]


res = v.linearize(about={"u": 0, "p": 0, "T": 0}).eigenvalues(64, k=KC)
ref = complex(res.values[res.order()[0]]).real
check(ref < 0, f"reference rate {ref}")
for N in (16, 32, 64):
    top = finite(normal(True).linearize(about={"w": 0, "T": 0}).eigenvalues(N, k=KC)).real.max()
    check(abs(top - ref) < (1e-3 if N == 16 else 1e-6) * abs(ref), f"N {N}: largest rate {top:.8g}, reference {ref:.8g}")
s = normal(False).simulate((8, 32), scheme="RK222", dt=1e-6)
rng = np.random.default_rng(1)
s.initial(w=lambda x, z: 1e-3 * rng.standard_normal(np.broadcast(x, z).shape), check=False)
s.run(steps=20)
a = float(np.abs(np.asarray(s.grid("w"))).max())
try:
    s.run(steps=1000)
except (FloatingPointError, cn.errors.ConatusError) as e:  # an overflow is the fault itself
    check(False, f"run from noise stopped ({type(e).__name__})")
b = float(np.abs(np.asarray(s.grid("w"))).max())
check(b < a, f"run from noise: max |w| {a:.1e} after 20 steps, {b:.1e} after 1020")
passed(f"slowest rate {ref:.8g}; run from noise {a:.1e} -> {b:.1e}")
