"""F1241: a jumping coefficient, written as a function, outside a divergence form is refused.

K(s)*dx(dx(u)) + dx(K(s))*dx(u) = 0 is dx(K u') = 0 expanded by hand (u(0) = 10/11 for K = 0.1 | 1):
dx(K(s)) is a Dirac mass that each piece drops, and the solve returned u(0) = 1/2 with a residual at
rounding. K(s)*dx(dx(u)) = 1 does not say which flux is continuous. Both were refused for a given
and solved for a function. A continuous K(s) in the same forms is solved.
"""
import warnings

from _acceptance import check, passed, start

start(1241, "compound interval: forms without a flux are refused for functions too")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import BoundaryConditionError  # noqa: E402

warnings.simplefilter("ignore")


def model(eq, fn):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="layers")
    m.scalar("u")
    m.given(s=lambda x: x)
    m.function("K", fn)
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    return m


bad = []
for eq in ("K(s)*dx(dx(u)) + dx(K(s))*dx(u) = 0", "K(s)*dx(dx(u)) = 1",
           "dt(u) - dx(dx(u)) = explicit(dx(K(s)*dx(u)))"):
    try:
        model(eq, lambda x: np.where(x < 0, 0.1, 1.0)).compile((24, 24))
        bad.append(f"{eq}: accepted")
    except BoundaryConditionError as e:
        if "x = 0" not in str(e) or "K(s)" not in str(e):
            bad.append(f"{eq}: the refusal does not name K(s) and the interface: {e}")
# continuous with a kink: K = 1 + |x|, u = 1/2 + sign(x) ln(1 + |x|)/(2 ln 2) for dx(K u') = 0
sol = model("dx(K(s)*dx(u)) = 0", lambda x: 1 + np.abs(x)).solve((24, 24))
x = sol.coordinate("x")
err = float(np.max(np.abs(sol.grid("u") - 0.5 - np.sign(x) * np.log1p(np.abs(x)) / np.log(4))))
if not err < 1e-12:
    bad.append(f"continuous K: error {err:.2e}")
# K u'' = 1 with K = 1 + x^2: u'' = 1/K, u = x atan x - ln(1 + x^2)/2 + linear
sol = model("K(s)*dx(dx(u)) = 1", lambda x: 1 + x * x).solve((40, 40))
x = sol.coordinate("x")


def part(z):
    return z * np.arctan(z) - np.log1p(z * z) / 2


err = float(np.max(np.abs(sol.grid("u") - (part(x) - part(1.0) + (x + 1) / 2))))
if not err < 1e-11:
    bad.append(f"continuous K outside a divergence: error {err:.2e}")
check(not bad, "; ".join(bad))
passed("three forms refused, two continuous controls solved")
