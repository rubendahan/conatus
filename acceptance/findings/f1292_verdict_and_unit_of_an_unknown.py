"""F1292 (finding R52H4-B): the split of the eigenvalues of (J, M) into finite, infinite and ambiguous depended
on the unit of an unknown: with a block at infinity, exact or perturbed by 1e-12 or 1e-8, beside a slow rate, multiplying
the columns of one unknown by 1e-6 or 1e6 changed how many roots were returned and the range of the unstable count.

Oracle: exact invariance (a change of unit of an unknown changes no eigenvalue). Pass: one verdict for every unit of
every unknown and of time."""
import inspect

import numpy as np
from _acceptance import check, passed, start

start(1292, "the verdict on the spectrum of (J, M) does not depend on the unit of an unknown")
from conatus.bifurcation.equilibria import pencil_spectrum  # noqa: E402

rows, cols = np.zeros(8, int), np.r_[np.zeros(6, int), 1, 2]
known = inspect.signature(pencil_spectrum).parameters
kw = {k: v for k, v in (("row_groups", rows), ("col_groups", cols)) if k in known}


def verdict(J, M):
    s = pencil_spectrum(J, M, **kw)
    count = s.count_range(0.0) if hasattr(s, "count_range") else int(np.sum(s.values.real > 0))
    return s.values.size, s.ambiguous, s.infinite, count


n = 0
for d in (0.0, 1e-12, 1e-8):
    J, M = np.zeros((8, 8)), np.zeros((8, 8))
    J[:6, :6], M[:6, :6] = -np.diag([1e-12, 1.0, 2.0, 3.0, 4.0, 5.0]), np.eye(6)
    J[6:, 6:] = np.eye(2)
    M[6, 7], M[6, 6], M[7, 7] = 1.0, d, d
    ref = verdict(J, M)
    for time in (1e-6, 1.0, 1e6):
        for unknown in range(3):
            for f in (1e-6, 1e6):
                e = np.where(cols == unknown, f, 1.0)
                got = verdict(time * J * e, M * e)
                check(got == ref, f"d = {d:g}, unknown {unknown} times {f:g}, time times {time:g}: "
                      f"(returned, ambiguous, infinite, count) = {got}, {ref} in the first units")
                n += 1
passed(f"{n} changes of unit, one verdict each")
