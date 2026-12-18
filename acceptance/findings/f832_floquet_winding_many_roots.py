"""F832 (GP5 of the external review of 0.5.0): the circular Hill winding returned 0 with 16 roots
well inside (n_points = 8: every half step turned the phase by 2 pi at constant modulus). Also the
class: the rectangular contour.count with clusters of up to 65 roots. Oracle: the roots are given
(det = prod (mu - a_j)). Pass: every count is the number of roots inside, or a typed refusal;
none exceeds the degree.
"""
import numpy as np
from _acceptance import check, passed, start

start(832, "Floquet winding and contour count with many interior roots: right or refused")
from conatus.contour import box, count  # noqa: E402
from conatus.errors import ConvergenceError  # noqa: E402
from conatus.floquet.hill_general import hill_from_blocks  # noqa: E402

refused = total = 0
for m in (1, 2, 7, 16, 33, 65):
    for spread in (0.0, 0.1):
        for points in (8, 16):
            a = np.linspace(-spread, spread, m)
            H = hill_from_blocks(np.eye(m), -np.diag(a), {}, Nh=0, omega=1.0, label="t", note="")
            total += 1
            try:
                w = H.winding(0.0, 0.3, points)
            except ConvergenceError:
                refused += 1
                continue
            check(w == m, f"m={m}, spread={spread}, n_points={points}: winding {w}, oracle {m}")
    for ip in (4, 16):
        a = np.r_[0.02 * np.exp(2j * np.pi * np.arange(m) / m), 5.0, -3.0]
        total += 1
        try:
            r = count((-np.diag(a), np.eye(a.size)), box(re=(-0.3, 0.3), im=(-0.3, 0.3)),
                      initial_points=ip)
        except ConvergenceError:
            refused += 1
            continue
        check(r.count == m, f"box, m={m}, initial_points={ip}: count {r.count}, oracle {m}")
passed(f"{total} counts: none wrong, {refused} refused")
