"""F1041 (r052h2, review r052h_adv 4a): continue_equilibria missed the Hopf point of the normal form
a' = p a - b - a r^2, b' = a + p b - b r^2 beside a spectator z' = -z of mass 1e-16 (M = diag(1, 1,
1e-16)), at every time unit (0.5.2 candidate wip/r052 02555b14; 0.5.1 found it). The spectator
-1e16 is an ambiguous root (M numerically singular); its value entered max|λ| of the rounding band
of the Hopf test (66.6), and the factor 2p = +-0.04 never left the band. Fix: the band is that of
the settled roots; an ambiguous root enters with its own band.
Oracle: the Hopf point is p = 0 (eigenvalues p +- i), whatever the decoupled spectator.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1041, "Hopf beside a small-mass spectator, every time unit")
from conatus.bifurcation import continue_equilibria  # noqa: E402
from conatus.bifurcation.system import DynamicalSystem  # noqa: E402
from conatus.expert import ContinuationSettings  # noqa: E402

K = 1e16
for c in (1e-12, 1.0, 1e12):
    def G(q, p, c=c):
        a, b, z = q
        r2 = a * a + b * b
        return c * np.array([p["p"] * a - b - a * r2, a + p["p"] * b - b * r2, -z])

    def J(q, p, c=c):
        a, b, _ = q
        pp = p["p"]
        return c * np.array([[pp - 3 * a * a - b * b, -1 - 2 * a * b, 0.0],
                             [1 - 2 * a * b, pp - a * a - 3 * b * b, 0.0], [0.0, 0.0, -1.0]])

    def Gp(q, p, name, order=1, c=c):
        return c * np.array([q[0], q[1], 0.0]) if order == 1 else np.zeros(3)

    def B(q, u, v, p, c=c):
        a, b = q[0], q[1]
        g = np.zeros(3, dtype=np.result_type(u, v, float))
        g[0] = -(6 * a * u[0] * v[0] + 2 * a * u[1] * v[1] + 2 * b * (u[0] * v[1] + u[1] * v[0]))
        g[1] = -(6 * b * u[1] * v[1] + 2 * b * u[0] * v[0] + 2 * a * (u[0] * v[1] + u[1] * v[0]))
        return c * g

    def C(q, u, v, w, p, c=c):
        g = np.zeros(3, dtype=np.result_type(u, v, w, float))
        g[0] = -(6 * u[0] * v[0] * w[0] + 2 * (u[0] * v[1] * w[1] + u[1] * v[0] * w[1] + u[1] * v[1] * w[0]))
        g[1] = -(6 * u[1] * v[1] * w[1] + 2 * (u[1] * v[0] * w[0] + u[0] * v[1] * w[0] + u[0] * v[0] * w[1]))
        return c * g

    ds = DynamicalSystem(3, params={"p": -0.5}, origin="hopf", G=G, J=J, Gp=Gp, JF_dir=None, B=B, C=C,
                         M=np.diag([1.0, 1.0, 1.0 / K]))
    cfg = ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = continue_equilibria(ds, np.zeros(3), "p", cfg, marginal_tol=1e-9 * c, bounds=(-0.5, 1.5))
    hopf = [e for e in cv.events if e.kind == "hopf" and e.converged]
    check(len(hopf) == 1 and abs(hopf[0].point.z[-1]) <= 1e-8,
          f"c = {c:g}: events {[(e.kind, e.converged, float(e.point.z[-1])) for e in cv.events]}")
passed()
