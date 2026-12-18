"""F834 (hunt 6K SW5, SW6 on 0.5.0). SW5: Floquet by monodromy printed residual 0 beside a
multiplier of 2.9e7 for e^0.5 (x' = (0.5 + 40 cos 2 pi t) x, closed form e^0.5; RK443, 8 steps).
Pass: every run whose leading multiplier is off by more than 1e-3 warns (ResolutionWarning), and
reports a residual above 1e-3 when the returned value is wrong (not when the mode is missing);
the resolved run (4096 steps) is within 1e-5 and does not warn.
SW6: CertifiedRoot.certify certified a study changing by a factor 3 at mu = 1e-9 (absolute floor
1). Pass: provisional at every |mu| from 1 to 1e-12; a study converged to 1e-9 certifies.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(834, "monodromy reports its time-step error; certify is relative below |mu| = 1")
import conatus as cn  # noqa: E402
from conatus.errors import ResolutionWarning  # noqa: E402
from conatus.floquet import CertifiedRoot  # noqa: E402

for steps in (8, 16, 32, 64, 256, 4096):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), a=0.5, b=40.0)
    for nm in ("x", "y", "c"):
        m.scalar(nm)
    m.equations("dt(x) = a*x + b*c*x", "dt(y) = -y", "dt(c) = 0")
    lin = m.linearize(about={"x": 0, "y": 0, "c": lambda z, t: np.cos(2 * np.pi * t) + 0 * z},
                      period=1.0)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        fl = lin.floquet(4, k=0.0, fields=("x", "y"), method="monodromy", steps=steps,
                         scheme="RK443", n_modes=2)
    warned = any(issubclass(w.category, ResolutionWarning) for w in wl)
    lead = float(np.abs(np.asarray(fl.multipliers)).max())
    err = abs(lead - np.exp(0.5)) / np.exp(0.5)
    print(f"steps={steps}: leading {lead:.6g}, error {err:.1e}, max residual "
          f"{max(fl.residuals):.1e}, warned {warned}")
    if err > 1e-3:
        check(warned, f"steps={steps}: error {err:.1e} without a warning")
        if abs(lead - 1) > 1e-3:          # the returned value is the x mode, wrong: its residual
            check(max(fl.residuals) > 1e-3, f"steps={steps}: residual {max(fl.residuals):.1e} "
                  f"beside an error {err:.1e}")
    if steps == 4096:
        check(err < 1e-5 and not warned, f"resolved run: error {err:.1e}, warned {warned}")
for mu in (1.0, 1e-3, 1e-6, 1e-9, 1e-12):
    r = CertifiedRoot(mu=mu, residual=0.0, iterations=1, params={},
                      convergence={"N=16": 3 * mu, "N=32": mu})
    check(r.certify(residual_tol=1e-10, convergence_tol=1e-6).status == "provisional",
          f"mu={mu:g}: a study changing by 3x certified")
    ok = CertifiedRoot(mu=mu, residual=0.0, iterations=1, params={},
                       convergence={"N=16": mu * (1 + 1e-9), "N=32": mu})
    check(ok.certify(residual_tol=1e-10, convergence_tol=1e-6).status == "certified",
          f"mu={mu:g}: a converged study not certified: {ok.reasons}")
passed("under-resolved monodromy runs warn with a residual above 1e-3; certify relative at "
       "|mu| = 1 .. 1e-12")
