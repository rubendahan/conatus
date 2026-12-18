"""F833 (hunt 6A A3, A4 on 0.5.0; same defect as GP1): lin.optimal_gain under equivalent forms of
the algebraic rows. A3: u' = u, v' = -v, energy u^2 + v^2, T = 1, with auxiliary unknowns p, q
defined by full-row-rank rows: G = e^2 (closed form); 0.5.0 gave 0.135335 or refused. A4: two
index-2 pairs u' = u + p, v' = -v - p, u - v = 0, energy weights 1 and 100: G = 1 (closed form) for
any factor 1e-12 .. 1e12 on either constraint row; 0.5.0 gave 25.5025 below 1e-10 and above 1e11.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(833, "optimal gain: equivalent auxiliary and constraint rows give the same gain")
import conatus as cn  # noqa: E402


def gain(names, eqs, fields):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)))
    for nm in names:
        m.scalar(nm)
    m.equations(*eqs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = m.linearize(about={n: 0 for n in names})
        return lin.optimal_gain(4, k=0.0, t0=0.0, T=1.0, steps=200, scheme="RK443",
                                fields=fields).G


n = 0
for aux in (("u+p=0", "2*u+q=0"), ("u+p+q=0", "2*u+q=0"), ("u+v+p+q=0", "u-v+q=0"),
            ("3*u+p-2*q=0", "u+p+q=0"), ("u+1e12*p+q=0", "2*u+1e-12*q=0")):
    G = gain(["u", "v", "p", "q"], ["dt(u) = u", "dt(v) = -v", *aux], ("u", "v"))
    check(abs(G - np.exp(2)) < 1e-6 * np.exp(2), f"{aux}: G = {G:.6f}, oracle e^2 = 7.389056")
    n += 1
for cc in (1e-12, 1e-11, 1e-10, 1e-9, 1.0, 1e9, 1e11, 1e12):
    for c1, c2 in ((cc, 1.0), (1.0, cc)):
        eqs = ["dt(u) = u + p", "dt(v) = -v - p", f"{c1!r}*(u - v) = 0",
               "dt(u2) = u2 + p2", "dt(v2) = -v2 - p2", f"{c2!r}*(u2 - v2) = 0"]
        G = gain(["u", "v", "p", "u2", "v2", "p2"], eqs, {"u": 1.0, "v": 100.0, "u2": 1.0, "v2": 100.0})
        check(abs(G - 1) < 1e-8, f"constraint rows x ({c1:g}, {c2:g}): G = {G:.6f}, oracle 1")
        n += 1
passed(f"{n} formulations: G = e^2 with auxiliary rows, G = 1 with scaled constraint rows")
