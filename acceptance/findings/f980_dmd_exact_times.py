"""F980 (hunt 6C, C11): exact DMD used neither times= nor tol/max_nfev, silently.
Oracle: the closed form x(t) = 2 Re(v e^{omega t}), omega = -0.1 +- 2i (rank-2 linear system)."""
from _acceptance import check, passed, refused, start

start(980, "exact DMD refuses or uses times, tol and max_nfev")
import numpy as np  # noqa: E402

from conatus.datadriven import DataInnerProduct, dmd  # noqa: E402

OMEGA = -0.1 + 2j
V = np.array([1.0 + 0.5j, 0.3 - 1.0j])
ip = DataInnerProduct.euclidean(2)


def x(t):
    return 2 * (V[:, None] * np.exp(OMEGA * np.asarray(t))[None, :]).real


def err(d):
    return max(float(np.min(np.abs(d.omega - w))) for w in (OMEGA, OMEGA.conjugate()))


j = np.arange(40.0)
t_bad = 0.1 * j + 0.04 * np.sin(j)
ok, _ = refused(dmd, x(t_bad), dt=0.1, rank=2, inner_product=ip, times=t_bad)
check(ok, "non-uniform times accepted by exact DMD (0.5.0: omega 1.8e-2 off, no note)")
for kw in (dict(tol=1e-10), dict(max_nfev=50)):
    ok, _ = refused(dmd, x(0.1 * j), dt=0.1, rank=2, inner_product=ip, **kw)
    check(ok, f"exact DMD accepted {kw} and ignored it")
worst = 0.0
for origin in (0.0, 10.0, 1e3):
    t = origin + 0.1 * j
    d = dmd(x(t), dt=0.1, rank=2, inner_product=ip, times=t)
    rec = float(np.abs(d.reconstruct(t) - x(t)).max() / np.abs(x(t)).max())
    check(err(d) < 1e-12 and rec < 1e-9, f"origin {origin}: omega error {err(d)}, reconstruction {rec}")
    worst = max(worst, rec)
d = dmd(x(t_bad), dt=0.1, rank=2, inner_product=ip, method="optimized", times=t_bad, tol=1e-12,
        max_nfev=500)
check(err(d) < 1e-9, f"control: optimized DMD with non-uniform times, omega error {err(d)}")
passed(f"refusals typed; shifted uniform times reconstruct to {worst:.1e}")
