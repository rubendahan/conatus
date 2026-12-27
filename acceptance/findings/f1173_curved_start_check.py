"""F1173: initial data the disk basis cannot hold started the run without a word.

A blob of width 0.2 on a disk of radius 2 at N = (32, 16) starts 3 % off its own values: the
check of callable initial data covered boxes only. It now compares the data with their projection
between the grid points on every curved geometry and warns.

Oracle: the analytic data on the grid of the run. Control: a low-degree polynomial is silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1173, "initial data a curved basis cannot hold are warned")
import conatus as cn  # noqa: E402


def begin(f):
    m = cn.Model(cn.Disk(2.0), name="blob", k=0.1)
    m.scalar("u")
    m.equations("dt(u) = k*lap(u)")
    m.at("wall", u=0)
    s = m.simulate(N=(32, 16), scheme="SBDF1", dt=1e-9)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.initial(u=f)
    phi, r = np.asarray(s.coordinate("phi")).reshape(-1, 1), np.asarray(s.coordinate("r")).reshape(1, -1)
    return (np.abs(s.grid("u") - f(phi, r)).max(),
            any(x.category.__name__ == "InitialDataWarning" for x in w))


err, said = begin(lambda phi, r: (1 - (r / 2) ** 2) * np.exp(
    -((r * np.cos(phi) - 0.3) ** 2 + (r * np.sin(phi)) ** 2) / 0.05))
check(err > 1e-3, f"the case no longer shows the defect ({err:.1e})")
check(said, f"start {err:.1e} off, silent")
e, w = begin(lambda phi, r: (1 - (r / 2) ** 2) * (1 + r * np.cos(phi) / 2))
check(e < 1e-10 and not w, f"resolved data: {e:.1e}, warned: {w}")
passed(f"start {err:.1e} off is warned")
