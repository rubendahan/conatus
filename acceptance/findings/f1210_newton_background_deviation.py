"""F1210: periodic Newton with T = theta + c cos 2x in an equation written for theta alone.

"Converged" was judged on T: theta was 1e-3 off at (c = 1e4, tol 1e-6) and (c = 1e6, tol 1e-8), order 1 off at
c = 1e9, and at c = 1e12 the guess came back after 0 iterations, all without a warning. Anchor: theta solved alone,
a NumPy cosine Galerkin Newton. A solve out of reach may refuse, stop unconverged or warn, never be silent."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.optimize import root

from conatus.errors import ConatusError, CorrectnessWarning
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, diff
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition

start(1210, "a converged Newton solve over a background resolves the deviation")
AMP = 0.7 * np.sqrt(0.4 / 3)
X = np.linspace(0, 2 * np.pi, 64, endpoint=False)
ks = np.arange(1, 32, 2)
C = np.cos(np.outer(ks, 2 * np.pi * np.arange(256) / 256))
a0 = np.zeros(ks.size)
a0[0] = AMP
amps = root(lambda a: (0.1 - (1 - ks ** 2) ** 2) * a - 2 / 256 * (C @ ((a @ C) ** 3)), a0, tol=1e-15).x
ref = amps @ np.cos(np.outer(ks, X))

for c, tol, must in ((0.0, 1e-8, True), (1e4, 1e-6, True), (1e6, 1e-8, True), (1e6, 1e-6, True), (1e7, 1e-6, True),
                     (1e8, 1e-11, False), (1e9, 1e-8, False), (1e12, 1e-8, False)):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)])
    T, w = Field("T", D), Field("w", D)
    th = T - Parameter("c", c) * w
    lth = th + diff(diff(th, x), x)
    pb = NLBVP([T])
    pb.add_equation((Parameter("r", 0.1) * th - lth - diff(diff(lth, x), x) - th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, max_iterations=40, ncc={w: lambda X: np.cos(2 * X)},
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            sol = s.solve({T: lambda X, c=c: c * np.cos(2 * X) + AMP * np.cos(X)}, require_convergence=False)
        except ConatusError as exc:
            check(not must, f"c = {c:g}, tol {tol:g} refused: {type(exc).__name__}")
            continue
    err = float(np.abs(np.asarray(sol.grid("T")).ravel() - c * np.cos(2 * X) - ref).max() / np.abs(ref).max())
    warned = any(issubclass(q.category, CorrectnessWarning) for q in W)
    if must:
        check(sol.converged and err <= 10 * tol, f"c = {c:g}, tol {tol:g}: converged={sol.converged}, theta error {err:.1e}")
    else:
        check(warned or (sol.converged and err <= 10 * tol),
              f"c = {c:g}, tol {tol:g}: converged={sol.converged}, warned={warned}, theta error {err:.1e}")
passed("theta within 10 tol wherever converged without a warning, c = 0 to 1e12")
