"""F1091 (hunt 9A R1), silent wrong result: optimal_gain about a time-periodic base returned the
time-stepped G with no measure of its time-step error (a periodic boundary layer at 401 steps per period gave G
11 % low; explain() only advised "a convergence study").

Oracle (closed form): x' = (a + b cos 2 pi t) x, y' = -y (c' = 0 carries the coefficient), energy x^2 + y^2 +
c^2: G(t0, T) = max(exp(2 (a T + b (sin 2 pi (t0 + T) - sin 2 pi t0) / (2 pi))), 1), a = 0.5, b = 40.
Pass: every result off the closed form by more than 1e-3 is warned (ResolutionWarning), and a resolved run
(3200 steps) gives the closed form to 1e-5 without a warning."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1091, "optimal gain about a periodic base: the time-step error is measured and warned")
import conatus as cn  # noqa: E402

a, b = 0.5, 40.0
m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), a=a, b=b)
m.scalar("x")
m.scalar("y")
m.scalar("c")
m.equations("dt(x) = a*x + b*c*x", "dt(y) = -y", "dt(c) = 0")
lin = m.linearize(about={"x": 0, "y": 0, "c": lambda z, t: np.cos(2 * np.pi * t) + 0 * z}, period=1.0)
bad = 0
for T, t0 in ((0.25, 0.0), (0.3, 0.6), (1.0, 0.0)):
    ref = max(np.exp(2 * (a * T + b * (np.sin(2 * np.pi * (t0 + T)) - np.sin(2 * np.pi * t0)) / (2 * np.pi))), 1.0)
    for steps in (10, 50, 3200):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            G = lin.optimal_gain(4, k=0.0, t0=t0, T=T, steps=steps, scheme="RK443", fields=("x", "y", "c")).G
        warned = any(issubclass(x.category, cn.errors.ResolutionWarning) for x in w)
        err = abs(G - ref) / ref
        print(f"  T = {T}, t0 = {t0}, {steps} steps: G = {G:.8g} (closed form {ref:.8g}), error {err:.1e}, warned {warned}")
        check(err <= 1e-3 or warned, f"T = {T}, t0 = {t0}, {steps} steps: error {err:.1e}, no warning")
        bad += err > 1e-3
        if steps == 3200:
            check(err < 1e-5 and not warned, f"T = {T}, t0 = {t0}, resolved run: error {err:.1e}, warned {warned}")
check(bad > 0, "no unresolved run among the coarse ones: the check was not exercised")
passed(f"{bad} unresolved periodic gains warned; resolved runs equal the closed form")
