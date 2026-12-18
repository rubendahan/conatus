"""F816 (GPT numerical review of 0.5.0, GL16): an unrelated large equation cannot make a wrong
polynomial degree pass, and explain() does not call a sampled check exact.

Oracle: x' = x, y' = -y + x⁴ has the exact manifold y = x⁴/5; G is quartic, so degree = 3 must be
refused. The decoupled z' = -K z (GL16) or the third equation multiplied by s on both sides (GL16b,
the same vector field) must change nothing. 0.5.0 accepted K >= 1e6 and s = 1e6 and returned y = 0
with invariance defect 1, 'homological equations exact'. Control: x' = x, y' = -y + x³ (exact y =
x³/4) is accepted for every K and s, with the closed-form point.
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(816, "unstable_manifold: degree check per equation, unchanged by a scaled equation")
from conatus.bifurcation import DynamicalSystem, ir_system, ode_problem  # noqa: E402
from conatus.manifolds import unstable_manifold  # noqa: E402

KW = dict(order=4, degree=3, eigvec_scale=1.0, unstable_tol=1e-9)
for power, ref in ((4, None), (3, 0.25)):
    for K in (1.0, 1e6, 1e8):
        pb = ode_problem(["x", "y", "z"], {"K": K},
                         lambda q, p, power=power: [q["x"], -q["y"] + q["x"] ** power, -p["K"] * q["z"]])
        no, man = refused(unstable_manifold, ir_system(pb, ["K"]), np.zeros(3), **KW)
        where = f"x^{power}, K = {K:g}"
        if ref is None:
            if not no:
                check(False, f"{where}: accepted (point {man([1.0])}, defect {man.defect([1.0]):.2e})")
            continue
        if no:
            check(False, f"{where}: an exact cubic field was refused")
        x = man([0.5])
        check(abs(x[1] - ref * x[0] ** 3) < 1e-13 and abs(x[2]) < 1e-13, f"{where}: point {x}")
        check("sampled" in man.explain() and "exact for a polynomial" not in man.explain(),
              f"{where}: explain wording:\n{man.explain()}")


def scaled(power, s):
    k = float(power)
    return DynamicalSystem(
        3, params={}, origin="scaled equation",
        G=lambda q, p: np.array([q[0], -q[1] + q[0] ** power, -s * q[2]]),
        J=lambda q, p: np.array([[1.0, 0, 0], [k * q[0] ** (power - 1), -1.0, 0], [0, 0, -s]]),
        Gp=lambda *a: np.zeros(3), JF_dir=None,
        B=lambda q, u, v, p: np.array([0.0, k * (k - 1) * q[0] ** (power - 2) * u[0] * v[0], 0.0]),
        C=lambda q, u, v, w, p: np.array([0.0, k * (k - 1) * (k - 2) * q[0] ** (power - 3)
                                          * u[0] * v[0] * w[0], 0.0]),
        M=np.diag([1.0, 1.0, s]))


for s in (1.0, 1e6, 1e8, 1e-6):
    no, man = refused(unstable_manifold, scaled(4, s), np.zeros(3), **KW)
    check(no, f"GL16b quartic, row scale {s:g}: accepted (point {None if no else man([1.0])})")
    no, man = refused(unstable_manifold, scaled(3, s), np.zeros(3), **KW)
    if no:
        check(False, f"GL16b cubic, row scale {s:g}: refused")
    x = man([0.5])
    check(abs(x[1] - x[0] ** 3 / 4) < 1e-13, f"GL16b cubic, row scale {s:g}: point {x}")
    check(man.defect([0.5]) < 1e-12, f"GL16b cubic, row scale {s:g}: defect {man.defect([0.5]):.2e}")
passed("quartic refused for K, s up to 1e8; cubic accepted with y = x^3/4 for every K, s")
