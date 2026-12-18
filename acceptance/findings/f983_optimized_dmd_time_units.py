"""F983 (GPT numerical review of 0.5.0, GL13): optimized DMD depended on the unit of time with SciPy
>= 1.17 (rate -0.853+0.091i for -1 at a unit 1e12, status 3, misfit 0.045).
Oracle: q(t) = exp(-t); log(q(t)/q(0))/t = -1 at every sample, -1/s after t' = s t."""
from _acceptance import check, passed, start

start(983, "optimized DMD rate under a change of time unit")
import numpy as np  # noqa: E402
import scipy  # noqa: E402

from conatus.datadriven import DataInnerProduct, dmd  # noqa: E402

t = np.array([0., .07, .18, .32, .5, .73, 1.])
q = np.exp(-t)[None, :]
check(np.allclose(np.log(q[0, 1:] / q[0, 0]) / t[1:], -1, atol=1e-12), "oracle")
worst = 0.0
for unit in (1e-12, 1e-6, 1., 1e3, 1e6, 1e9, 1e12):
    for origin in (0., 10.):
        d = dmd(q, dt=t[-1] / 6 * unit, rank=1, inner_product=DataInnerProduct.euclidean(1),
                method="optimized", times=(t + origin) * unit, tol=1e-12, max_nfev=1000)
        e = abs(d.omega[0] * unit + 1)
        check(e < 1e-8 and d.misfit < 1e-10, f"unit {unit:g}, origin {origin}: rate "
              f"{d.omega[0] * unit} (exact -1), misfit {d.misfit:.3g}, SciPy {scipy.__version__}")
        worst = max(worst, e)
passed(f"largest rate error {worst:.1e} over 14 clocks, SciPy {scipy.__version__}")
