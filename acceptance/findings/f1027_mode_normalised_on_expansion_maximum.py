"""F1027 (r052h, hunt 7C, 7C-1): res.mode(i) was normalised by max |q| on the GRID.

The module docstring promised modes "comparable point by point" across resolutions, but the grid
maximum misses the maximum of the expansion by the sampling error of the grid: the same converged
first heat mode at N and N + 1 differed by 5.3e-3 (N = 24), 7.4e-4 (64), 1.9e-4 (128), only ~1/N^2,
while the eigenvalue and the mode agree to 1e-15 after a common rescaling (0.5.0 and 0.5.1; a
docstring correction on wip/r052 withdrew the promise). Fix: the maximum of the expansion, found
between the grid points by Newton on |q|^2 (walls included).
Oracle: the closed forms cos(pi z / 2) (Dirichlet, maximum 1 at z = 0) and sin(pi (z + 1) / 4)
(Neumann top, maximum 1 at the wall z = 1, off every Gauss grid). Control: two resolutions agree.
"""
import numpy as np
from _acceptance import check, passed, start

start(1027, "mode normalisation on the maximum of the expansion, not the grid")
import conatus as cn  # noqa: E402


def mode(N, neumann=False):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T = dz(dz(T))")
    if neumann:
        m.at("bottom", T=0)
        m.at("top", "dz(T) = 0")
        target = -(np.pi / 4) ** 2
    else:
        m.at("walls", T=0)
        target = -(np.pi / 2) ** 2
    r = m.eigenvalues(N=N)
    return r.mode(int(np.argmin(np.abs(r.values - target))))


z = np.linspace(-1, 1, 401)
for N in (24, 25, 64, 65, 128):
    v = np.asarray(mode(N).at("T", z=z)).ravel()
    err = float(np.abs(v - np.cos(np.pi * z / 2)).max())
    check(err < 1e-10, f"Dirichlet, N = {N}: normalised mode vs cos(pi z/2): {err:.1e}")
for N in (24, 32):
    v = np.asarray(mode(N, neumann=True).at("T", z=z)).ravel()
    err = float(np.abs(v - np.sin(np.pi * (z + 1) / 4)).max())
    check(err < 1e-10, f"Neumann top, N = {N}: normalised mode vs sin(pi (z+1)/4): {err:.1e}")
a, b = (np.asarray(mode(n).at("T", z=z)).ravel() for n in (24, 25))
check(float(np.abs(a - b).max()) < 1e-12, f"N = 24 vs 25: {float(np.abs(a - b).max()):.1e}")
passed()
