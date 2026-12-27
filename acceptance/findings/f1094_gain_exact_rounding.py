"""F1094 (review g53), regression of cost (on the g53 branch, never released): the exact steady optimal gain refused
clean bases from N = 500 because its consistency test, ||K X - R|| / ||R|| <= 1e-8, grows with the condition number
of the spectral derivatives (Couette 3-D Re 1000 N 500: 1.3e-8), and then time-stepped at steps and 2 x steps after
the failed attempt (1.7 to 2.8 x the former time, the same G). 1-D diffusion reproduces it at N 384 (5.7e-8).

Oracle: 1-D diffusion with walls, G(T) = exp(-2 nu (pi/2)^2 T) (normal operator, closed form). Pass: at N 384 and
512 the gain is within 1e-5 of the closed form (the propagator by solves with the equations is within 1e-9) and the exact propagator was not refused on this clean input (no
fallback stated in explain(); a version without the exact path passes by its single time integration)."""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1094, "exact steady gain: not refused at high resolution on clean input")
import conatus as cn  # noqa: E402

n = 0
for N in (384, 512):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1)), nu=0.05)
    m.scalar("u")
    m.equations("dt(u) - nu*dy(dy(u)) = 0")
    m.at("walls", u=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = m.linearize(about={"u": 0}).optimal_gain(N, k=0.0, t0=0.0, T=2.0, steps=50, scheme="RK443",
                                                      fields=("u",))
    ref = np.exp(-2 * 0.05 * (np.pi / 2) ** 2 * 2.0)
    err = abs(g.G - ref) / ref
    refused = "exact propagator was not used" in getattr(g, "accuracy", "")
    print(f"  diffusion N = {N}: G = {g.G:.12g}, relative error {err:.1e}, method "
          f"{getattr(g, 'method', 'time stepping (no exact path)')}, exact path refused {refused}")
    check(not refused and err < 1e-5, f"diffusion N = {N}: exact path refused {refused}, error {err:.1e}")
    n += 1
passed(f"{n} cases: the clean high-resolution steady gain is not refused, within 1e-5")
