"""F835 (hunt 6N on 0.5.0, 09/12/2026): Floquet-Hill on a nonnormal triangular periodic chain
x' = (diag(d_j + 0.3 cos/sin 2 pi t) + K N) x, d = (0.5, 0.25, -0.25, -0.5), N the superdiagonal
shift. Closed form: the exponents are d_j (the periodic parts integrate to 0), so the leading one is
0.5 for every K and every order of the variables. 0.5.0 (Nh = 12, targets [0.6], tol 1e-12)
returned 0.50150 - 0.0061i at K = 1e4 and 0.54203 at K = 1e5 with residuals 1e-10, no warning.
Pass: for K = 1 .. 1e6 and three variable orders, the Floquet-Hill leading exponent is 0.5 within
1e-8, or a ResolutionWarning is raised; method='monodromy' (control) gives e^0.5 within 1e-5.
N4: a target exactly on an exponent (0, -0.25) returns that exponent or a typed error, never a raw
ArpackError (0.5.0: ArpackError -9999).
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(835, "Floquet-Hill leading exponent of a nonnormal chain at any coupling and order")
import conatus as cn  # noqa: E402
from conatus.errors import ResolutionWarning  # noqa: E402

d = (0.5, 0.25, -0.25, -0.5)


def build(K, order):
    names = [f"x{j}" for j in range(1, 5)]
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), w=2 * np.pi, K=K)
    for nm in ["a", "b"] + (order or names):
        m.scalar(nm)
    eqs = ["dt(a)=-w*b", "dt(b)=w*a"]
    for j in range(4):
        osc = ["0.3*a", "0.3*b", "-0.3*a", "-0.3*b"][j]
        eqs.append(f"dt(x{j + 1})=({d[j]!r}+{osc})*x{j + 1}" + (f" + K*x{j + 2}" if j < 3 else ""))
    m.equations(*eqs)
    about = {"a": lambda z, t: np.cos(2 * np.pi * t) + 0 * z,
             "b": lambda z, t: np.sin(2 * np.pi * t) + 0 * z}
    about.update({nm: 0 for nm in names})
    return m.linearize(about=about, period=1.0), ("a", "b", *(order or names))


n = 0
for K in (1.0, 1e3, 1e4, 1e5, 1e6):
    for order in (None, ["x4", "x2", "x3", "x1"], ["x3", "x1", "x4", "x2"]):
        lin, fields = build(K, order)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            fl = lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6, Nh=12,
                             targets=[0.6])
        warned = any(issubclass(w.category, ResolutionWarning) for w in wl)
        err = abs(fl.leading - 0.5)
        check(err < 1e-8 or warned,
              f"K={K:g} order={order}: leading {fl.leading:.10g} (exact 0.5), error {err:.1e}, "
              f"no warning")
        n += 1
# N4: a target exactly on an exponent (0 for the oscillator, -0.25 = d_3) raised a raw ArpackError
for tgt in (0.0, -0.25):
    lin, fields = build(1.0, None)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fl = lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6, Nh=12,
                             targets=[tgt])
        check(np.min(np.abs(fl.mu - tgt)) < 1e-8, f"target {tgt}: exponent {tgt} not returned: {fl.mu}")
    except Exception as e:  # noqa: BLE001
        check(isinstance(e, cn.errors.ConatusError), f"target {tgt}: untyped {type(e).__name__}: {e}")
lin, fields = build(1e4, None)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fm = lin.floquet(4, k=0.0, fields=fields, method="monodromy", steps=400, scheme="RK443",
                     n_modes=6)
check(abs(abs(fm.multipliers[0]) - np.exp(0.5)) < 1e-5 * np.exp(0.5),
      f"control: monodromy leading multiplier {fm.multipliers[0]} (exact e^0.5)")
passed(f"{n} Hill runs right or warned; monodromy control e^0.5")
