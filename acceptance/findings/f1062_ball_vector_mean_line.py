"""F1062: the ball's vector line that holds a constant was not a mean line.

The energy tail of an eigenvector on a curvilinear plan is mean-free: the first coefficient of a
line that is the constant function along it is left out of the denominator, so that a large mean does
not hide an unresolved variation. On the ball only the scalar line l = 0 was marked; a vector stores
its regularity components rho^k Q_n(2 r^2 - 1) with k = l - 1, l + 1, l, and the k = l - 1 line at
l = 1 is constant in r too (it holds the constant vectors e_x, e_y, e_z). Mean 1e6, variation 1,
top coefficient 1e-2 on that line: energy tail 1e-16 (0.5.2 candidate; the check is new in 0.5.2),
1e-4 when marked. Fix: the mean lines are those with k = l + spin = 0, from the radial functions of
the basis.

Oracle: the coefficients of the constant vectors e_x, e_y, e_z and of the constant scalar 1, projected
by the plan: the lines that hold them are exactly the marked lines; the hand-computed ratio
1e-4 / (1 + 1e-4).
"""
import numpy as np
from _acceptance import check, passed, start

start(1062, "ball: the vector line that holds a constant is a mean line of the energy tail")
import conatus.expert as C  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.discretize.curvilinear_tails import _radial_mean, eigen_layout  # noqa: E402
from conatus.discretize.sphere_eval import comps  # noqa: E402
from conatus.ir.tails import energy_tails  # noqa: E402

SC = C.SphericalCoordinates("phi", "theta", "r")
r = SC["r"]
br = C.BallBasis(r, 12, 1.0, dealias=1)
D = C.Domain(SC, [C.RealFourier(SC["phi"], 8, (0, 2 * np.pi), dealias=1),
                  C.SphereBasis(SC["theta"], 5, dealias=1), br])
u, tu = C.VectorField("u", D), C.VectorField("tu", D.without(r))
pb = C.IVP([u, tu])
pb.add_equation((C.dt(u) - C.lap(u) + C.lift(tu, br, -1, lam=2), 0))
pb.add_equation((C.interp(u, r, "right"), 0))
plan = discretize(pb)

held, marked = set(), set()
for vec in ((lambda P, T, Rr: np.array(np.broadcast_arrays(0 * P, -np.sin(T), np.cos(T) + 0 * Rr))),
            (lambda P, T, Rr: np.array(np.broadcast_arrays(-np.sin(P), np.cos(T) * np.cos(P),
                                                           np.sin(T) * np.cos(P) + 0 * Rr)))):
    coef = plan.coeffs_from_data(u, vec)
    for g in plan.groups:
        for comp in comps(1, plan.space.nc):
            idx, _ = plan.flat_index(u.domain, 1, comp, g)
            o = 0
            for ell, n in plan.obj_layout(u.domain, comp, g):
                line = np.abs(coef.ravel()[idx[o:o + n]])
                o += n
                if _radial_mean(plan, g, comp, 1, ell):
                    marked.add((g.m, ell, comp))
                if line.size and line.max() > 1e-8:
                    check(line[1:].max() < 1e-12 * line[0], f"constant vector: line {(g.m, ell, comp)}"
                          " is not constant in r")
                    held.add((g.m, ell, comp))
print(f"  lines holding e_x, e_y, e_z: {sorted(held)}; marked: {sorted(marked)}", flush=True)
check(held == marked, f"marked mean lines {sorted(marked)} != lines of the constants {sorted(held)}")

g = plan.group(0, 1)
lay, _ = eigen_layout(plan, g, False)
e = [i for i, (name, _x, _p) in enumerate(lay) if name == "u"][0]
row = lay[e][1][int(np.flatnonzero(lay.mean_rows[e])[0])] if lay.mean_rows[e].any() else lay[e][1][0]
V = np.zeros((plan.matrices(g, False).L.shape[1], 1))
V[row[0]], V[row[1]], V[row[-1]] = 1e6, 1.0, 1e-2
t = float(energy_tails(lay, V)[0])
print(f"  energy tail of mean 1e6 + variation 1 + top 1e-2: {t:.3e}", flush=True)
check(abs(t / (1e-4 / (1 + 1e-4)) - 1) < 1e-10, f"energy tail {t:.3e}, expected 1e-4 / (1 + 1e-4)")
passed(f"mean lines = lines of the constant vectors {sorted(held)}; energy tail {t:.3e}")
