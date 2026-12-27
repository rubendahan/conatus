"""F1360: a well-conditioned problem whose variable coefficient is lost to rounding was wrong without a word.

lap(q) - 1e-3 lap(rho)/rho q = S on an annulus, dr(q) = 0, rho = exp(-20 (r - 1)): the rounding of
lap(rho), that of the largest rho, is multiplied by 1/rho, and the mean of q was 0.4 of its size off.
Affected: 0.5.2 and earlier. Oracle: the same run with the closed form 400 - 20/r.
Refused since 0.5.3 (a run whose coefficients move it by more than 0.1). The rounding, which changes with the number of
BLAS threads, decides which guard speaks first at D = 20: the rounding of lap(rho) or the unresolved tail of 1/rho.
Control: exp(-3 (r - 1)) is right and silent.
Code: conatus/discretize/conditioning.py.
"""
from _acceptance import check, passed, start

start(1360, "rounding of a variable coefficient")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import DiscretizationError, RankError  # noqa: E402


def run(D, given_ratio):
    def ratio(r):
        return D * D - D / r
    m = cn.Model(cn.Annulus(1.0, 2.0))
    m.scalar("u")
    m.scalar("q")
    m.given(S=lambda r: r * r - 2.5 - 1e-3 * ratio(r))
    if given_ratio:
        m.given(c=ratio)
    else:
        m.given(rho=lambda r: np.exp(-D * (r - 1)))
    m.equations("dt(u) - lap(u) = 0", f"lap(q) - 1e-3*{'c' if given_ratio else 'lap(rho)/rho'}*q = S")
    m.at("walls", "u = 0", "dr(q) = 0")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = m.simulate((4, 96), scheme="SBDF2", dt=1e-3)
        sim.initial(u=0)
        sim.run(steps=4)
    said = any("rounding of a coefficient" in str(x.message) for x in w)
    return np.asarray(sim.grid("q")), said


try:
    run(20, False)
    check(False, "D = 20: not refused")
except RankError as e:
    check("rounding of a coefficient" in str(e) and "lap(rho)" in str(e), "D = 20: refused, the coefficient named")
except DiscretizationError as e:
    check("not resolved on this grid" in str(e) and "rho**-1" in str(e), "D = 20: refused, the coefficient named")
check(not run(20, True)[1], "D = 20: silent with the ratio given as data")
for D, wrong in ((12, True), (3, False)):
    (q, said), (exact, control) = run(D, False), run(D, True)
    off = float(np.max(np.abs(q - exact)) / np.max(np.abs(exact)))
    check(not control, f"D = {D}: silent with the ratio given as data")
    check(said if wrong else (not said and off < 1e-8), f"D = {D}: {off:.0e} off, {'said' if said else 'silent'}")
passed("the lost ratio is refused at D = 20 and named at D = 12, the controls are silent")
