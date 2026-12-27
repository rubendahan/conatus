"""F1161 (review g53), silent wrong result: the steady optimal gain under a frame offset c lost G to rounding with no
word. Before the correction the time-stepped G was 0 or 1e-74 for every c >= 1e3 (Couette Re 1000, (0.035, 1.6), T 117,
1170 steps of RK443); the exact propagator loses about 5 to 30 eps |k c| T (9.6e-4 at c = 1e11, 1.7e-2
at 1e12), silently.

Oracle: an independent Orr-Sommerfeld-Squire matrix exponential (NumPy/SciPy, hunt 9A): G(117) = 1184.563339,
unchanged by a frame change. Pass: every offset 1e9 to 1e12 is within GAIN_STEP_TOL = 1e-4 of the oracle, warned, or refused naming the offset
(ResolutionError: the rounding of operator entries of size |k c| exceeds GAIN_STEP_TOL); G = 0 is never accepted."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1161, "steady gain under a large frame offset: within 1e-4 or warned")
import conatus as cn  # noqa: E402



def profile(c):
    """U = y + c as a function of y only (its argument names are coordinates)."""
    return lambda y: (y + c, 0 * y, 0 * y)


n = 0
for c in (1e9, 1e10, 1e11, 1e12):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 0.035, complex=True), y=cn.walls(-1, 1),
                        z=cn.periodic(2 * np.pi / 1.6, complex=True)), name="Couette", Re=1000.0)
    u = m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - lap(u)/Re + grad(p) = -u@grad(u)", "div(u) = 0")
    m.at("bottom", u=(c - 1, 0, 0))
    m.at("top", u=(c + 1, 0, 0))
    lin = m.linearize(about={u: profile(c)})
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            g = lin.optimal_gain(48, k=(0.035, 1.6), t0=0.0, T=117.0, steps=1170, scheme="RK443")
    except cn.errors.ResolutionError as exc:
        print(f"  Couette c = {c:g}: refused, {str(exc)[:110]}")
        check("frame offset" in str(exc), f"Couette c = {c:g}: refused without naming the frame offset")
        n += 1
        continue
    warned = any(issubclass(x.category, (cn.errors.CorrectnessWarning, cn.errors.ResolutionWarning)) for x in w)
    err = abs(g.G - 1184.563339) / 1184.563339
    print(f"  Couette c = {c:g}: G = {g.G:.10g}, relative error {err:.1e}, warned {warned}")
    check(g.G > 0 and (err <= 1e-4 or warned), f"Couette c = {c:g}: G = {g.G:.6g} for 1184.563339 ({err:.1e}), no warning")
    n += 1
passed(f"{n} Couette offsets 1e9 to 1e12: within 1e-4 of the oracle, warned, or refused naming the offset")
