"""F892 (hunt 6B of 0.5.0, 2026-11-11, B3): data at exactly the Nyquist wavenumber of a periodic axis.
The off-grid data probe interpolated the grid values with the Nyquist mode kept as a cosine, so
cos(8x) at N_x = 16 had zero misfit; the Fourier basis does not hold k = N/2 and the solve dropped
it: (cos x + cos 8x) sin(pi z) gave an error of 13 % of max |u| with no warning, and an IVP forced
by it ran without a word. Oracle: lap(u) = sum_k cos(k x) sin(pi z), u = 0 at z = 0, 1 gives
u = -sum_k cos(k x) sin(pi z) / (k^2 + pi^2). Controls: cos x + cos 7x (held by the basis) is
solved to rounding without the data warning; cos x + cos 9x (the aliased class F10) is flagged.
"""
from _acceptance import check, passed, start
start(892, "data at the Nyquist wavenumber of a periodic axis is flagged")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402


def data_warned(w):
    return any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message) for x in w)


def lbvp(ks):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
        m.scalar("u")
        m.given(f=lambda x, z: sum(np.cos(k * x) for k in ks) * np.sin(np.pi * z))
        m.equations("lap(u) = f")
        m.at("walls", u=0)
        s = m.solve((16, 24))
    X, Z = np.meshgrid(s.coordinate("x"), s.coordinate("z"), indexing="ij")
    ex = sum(-np.cos(k * X) * np.sin(np.pi * Z) / (k ** 2 + np.pi ** 2) for k in ks)
    err = float(np.abs(s.grid("u") - ex).max() / np.abs(ex).max())
    return err, data_warned(w), "INPUT DATA NOT RESOLVED" in s.explain()


for ks in ((1, 8), (8,)):
    err, warned, told = lbvp(ks)
    check(warned and told, f"lap(u) = f with modes {ks} at N_x = 16: error {err:.1e}, data warning "
          f"{warned}, explain() names it {told}")
err, warned, told = lbvp((1, 7))
check(err < 1e-12 and not warned, f"control cos x + cos 7x: error {err:.1e}, data warning {warned}")
err, warned, told = lbvp((1, 9))
check(warned and told, f"control cos x + cos 9x: data warning {warned}, explain() {told}")

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(f=lambda x, z: (np.cos(x) + np.cos(8 * x)) * np.sin(np.pi * z))
    m.equations("dt(u) - lap(u) = f")
    m.at("walls", u=0)
    sim = m.simulate(N=(16, 24), scheme="SBDF1", dt=1e-3)
    sim.run(steps=2)
check(data_warned(w), "IVP forced by (cos x + cos 8x) sin(pi z) at N_x = 16: no data warning")
passed("Nyquist data flagged in solve() and in the IVP; cos 7x control clean, cos 9x flagged")
