"""F819 (cleanliness audit finding 3, E767 sibling): poincare_crossings and scan_connection find
two roots inside one sampling interval, or say they may have missed them.

Oracles: (1) the circle (cos t, sin t) sampled every h with its exact dense output crosses y = L at
asin L and π − asin L; with (h, L) = (0.5, 0.999) and (1, 0.99) both fall in one interval on each of
two turns (0.5.0: 0 of 4 crossings, no word). (2) the projection (q − 0.45)(q − 0.55) on the grid
0, 0.3, 0.6, 0.9 has both roots inside [0.3, 0.6] (0.5.0: no bracket). Required: the 4 crossings at
the closed-form times to 1e-12 and both brackets, roots to 1e-12; or a CorrectnessWarning.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(819, "poincare_crossings, scan_connection: two roots in one interval found or reported")
from conatus.bifurcation import DynamicalSystem  # noqa: E402
from conatus.errors import CorrectnessWarning  # noqa: E402
from conatus.manifolds import (ODEIntegrator, PoincareSection, Trajectory, find_connection,  # noqa: E402
                               poincare_crossings, scan_connection)

for h, L in ((0.5, 0.999), (1.0, 0.99)):
    t = np.arange(0.0, 4 * np.pi + h / 2, h)
    tr = Trajectory(t, np.column_stack([np.cos(t), np.sin(t)]), "exact circle",
                    lambda i, tt: np.array([np.cos(tt), np.sin(tt)]))
    a = np.arcsin(L)
    exact = sorted([a, np.pi - a, a + 2 * np.pi, 3 * np.pi - a])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cr = poincare_crossings(tr, PoincareSection(lambda x, L=L: float(x[1] - L), direction=0,
                                                    name="y = L"), xtol=1e-14)
    warned = any(issubclass(w.category, CorrectnessWarning) for w in caught)
    good = len(cr.t) == 4 and np.allclose(cr.t, exact, rtol=0, atol=1e-12)
    check(good or warned, f"h = {h}, L = {L}: crossings {cr.t}, closed form {exact}, warned {warned}")

still = DynamicalSystem.from_callables(lambda x, p: np.zeros(1), 1, {}, jac=lambda x, p: np.zeros((1, 1)),
                                       fd_x=1e-4, fd_p=1e-6, name="still")
integ = ODEIntegrator(still, method="DOP853", rtol=1e-12, atol=1e-14)


def setup(q):
    return dict(x0=np.array([1.0 + (q[0] - 0.45) * (q[0] - 0.55)]), integrator=integ,
                x_plus=np.ones(1), Psi=np.eye(1), M=np.eye(1), start_defect=0.0)


with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    br = scan_connection(setup, [0.0, 0.3, 0.6, 0.9], 1.0)
warned = any(issubclass(w.category, CorrectnessWarning) for w in caught)
roots = [find_connection(setup, 1.0, bracket=b, xtol=1e-14).unknowns[0] for b in br]
check((len(roots) == 2 and np.allclose(roots, [0.45, 0.55], rtol=0, atol=1e-12)) or warned,
      f"scan_connection brackets {br}, roots {roots}, warned {warned}")
passed("4 crossings at the closed-form times for both samplings; both connection roots")
