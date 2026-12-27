"""F1290 (finding R52H4-S1), silent wrong result: in pencil_spectrum(J, M), the spectrum behind every
stability verdict of the bifurcation tools, one row of M at rounding level (1e-16 to 1e-13) beside a slow rate of 1e-12
and seven ordinary ones gave a settled eigenvalue 1/M, 1e13 to 1e16, and an exact count of 1 unstable root.

Oracle: diagonal pencils, whose rates are their entries. Pass: the eight rates are returned, and the root of the noise
row is marked ambiguous, so that the count is the range (0, 1). Control: a fast rate that is genuine (mass 1, or a mass
of 1/rate) is in the result or in the ambiguous values, and the count never excludes it."""
import inspect

import numpy as np
from _acceptance import check, passed, start

start(1290, "a rounding-noise row of M beside a slow rate is not a settled eigenvalue")
from conatus.bifurcation.equilibria import pencil_spectrum  # noqa: E402

grouped = "row_groups" in inspect.signature(pencil_spectrum).parameters


def spectrum(d, m):
    kw = {"row_groups": np.zeros(d.size, int)} if grouped else {}
    return pencil_spectrum(np.diag(d), np.diag(m), **kw)


def count(s):
    if hasattr(s, "count_range"):
        return s.count_range(0.0)
    return (int(np.sum(s.values.real > 0)),) * 2


rates = np.r_[-1e-12, -np.arange(30.0, 100.0, 10.0)]
for mass in (1e-16, 1e-15, 1e-14, 1e-13):
    s = spectrum(np.r_[rates, 1.0], np.r_[np.ones(8), mass])
    check(count(s) == (0, 1), f"noise row M = {mass:g}: count {count(s)} for a root that may be infinite; "
          f"fastest value returned {np.abs(s.values).max():.3g}, ambiguous {s.ambiguous}")
    slow = np.sort(np.asarray(s.values).real[np.abs(s.values) < 1e3])
    check(slow.size == 8 and np.allclose(slow, np.sort(rates), rtol=1e-10), f"M = {mass:g}: the eight rates are {slow}")
for rate in (1e9, 1e10, 1e11, 1e12, -1e9, -1e12):
    for mass in (1.0, 1 / abs(rate)):
        s = spectrum(np.r_[rates, rate * mass], np.r_[np.ones(8), mass])
        found = np.r_[s.values, s.ambiguous_values]
        lo, hi = count(s)
        check(np.min(np.abs(found / rate - 1)) < 1e-10, f"genuine rate {rate:g} (M = {mass:g}) is in no list: {found}")
        check(lo <= int(rate > 0) <= hi, f"genuine rate {rate:g} (M = {mass:g}): count ({lo}, {hi})")
passed("noise rows ambiguous, genuine fast rates kept")
