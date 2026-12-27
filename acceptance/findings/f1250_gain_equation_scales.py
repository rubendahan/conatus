"""F1250 (finding of its review), silent wrong result: m.linearize(about=U).optimal_gain about a steady base
depended on the factor an equation was multiplied by. Plane Poiseuille Re 1000, alpha 1, T 10, N 32: the continuity
equation times 300 to 3e3, or the momentum equation times 3e-3 to 1e-3, gave G = 4e6 to 1e306 for 6.79 with no warning,
and times 1e4 a bare ValueError.

Oracle: exact invariance (an equation times a number is the same equation) and the value G = 6.7878451 of an independent
Orr-Sommerfeld discretisation with SciPy's matrix exponential. Pass: every factor gives it to 1e-5, or is warned, or is a
typed refusal."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1250, "steady optimal gain: independent of the scale of an equation")
import conatus as cn  # noqa: E402

n = 0
for cc, ms in ((1.0, 1.0), (1e-12, 1.0), (300.0, 1.0), (3e3, 1.0), (1e4, 1.0), (1e12, 1.0),
               (1.0, 3e-3), (1.0, 1e-3), (1.0, 1e-12), (1.0, 1e12)):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), name="chan", nu=1e-3, cc=cc, ms=ms)
    m.velocity("u")
    m.pressure("p")
    m.given(U=lambda y: 1 - y * y)
    m.equations("ms*dt(u) + ms*grad(p) - ms*nu*lap(u) = -ms*U*dx(u) - ms*(u@ey)*dy(U)*ex", "cc*div(u) = 0")
    m.at("walls", u=0)
    lin = m.linearize(about={"u": 0, "p": 0})
    label = f"continuity x {cc:g}, momentum x {ms:g}"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            G = lin.optimal_gain(32, k=1.0, t0=0.0, T=10.0, steps=400, scheme="RK443").G
        except Exception as exc:  # noqa: BLE001
            typed = isinstance(exc, cn.errors.ConatusError)
            print(f"  {label}: {type(exc).__name__}: {str(exc)[:100]}")
            check(typed, f"{label}: untyped {type(exc).__name__}")
            n += 1
            continue
    warned = any(issubclass(x.category, (cn.errors.CorrectnessWarning, cn.errors.ResolutionWarning)) for x in w)
    err = abs(G / 6.7878451 - 1)
    print(f"  {label}: G = {G:.8g}, relative error {err:.1e}, warned {warned}")
    check(err < 1e-5 or warned, f"{label}: G = {G:.6g} for 6.7878451, no warning")
    n += 1
passed(f"{n} equation factors: the same gain, warned or refused")
