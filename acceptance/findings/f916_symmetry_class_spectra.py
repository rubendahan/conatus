"""F916 (health map: symmetry subspaces untested): each reflection class holds the
full spectrum restricted to that class.

-u'' = lam u, u(+-1) = 0 on Chebyshev: lam_n = (n pi/2)^2, cos modes (n odd) even, sin modes odd.
Orr-Sommerfeld (plane Poiseuille, Re = 1e4, alpha = 1): Orszag's (1971) c = 0.23752649 +
0.00373967i in the class where v is even, the odd class stable. The classes together give the
full spectrum (one-to-one assignment, SciPy), and every full eigenvector has the grid parity of
the class it is assigned to.
"""
import numpy as np
from _acceptance import check, passed, start

start(916, "symmetry classes: full spectrum restricted to each class, Laplacian and Orr-Sommerfeld")
from scipy.optimize import linear_sum_assignment  # noqa: E402

from conatus.discretize import discretize  # noqa: E402
from conatus.ir import (EVEN, EVP, ODD, CartesianCoordinates, Chebyshev, Domain, Field,  # noqa: E402
                        Parameter, Reflection, SymmetrySubspace, diff, interp, lift)
from conatus.solvers import eigenvalues  # noqa: E402

ORSZAG = 0.23752649 + 0.00373967j


def problem(N, parity, os_re=None):
    cs = CartesianCoordinates("y")
    y = cs["y"]
    b = Chebyshev(y, N, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    v = Field("v", D)
    ntau = 4 if os_re else 2
    taus = [Field(f"t{i}", D.without(y)) for i in range(1, ntau + 1)]
    G = None
    if parity:
        p = EVEN if parity > 0 else ODD
        par = {f"t{i}": (-p if i % 2 else p) for i in range(1, ntau + 1)}
        extra = {"U": EVEN, "Upp": EVEN} if os_re else {}
        G = SymmetrySubspace(Reflection(y, about=0), v=p, **par, **extra)
    lift_ = sum(lift(t, b, -(i + 1)) for i, t in enumerate(taus))
    if os_re:
        U, Upp = Field("U", D), Field("Upp", D)
        c = Parameter("c", dtype=complex)

        def L2(f):
            return diff(diff(f, y), y) - f
        pb = EVP([v] + taus, eigenvalue=c, symmetry=G)
        pb.add_equation(((1 / (1j * os_re)) * L2(L2(v)) - U * L2(v) + Upp * v + c * L2(v) + lift_, 0))
        for side in ("left", "right"):
            pb.add_equation((interp(v, y, side), 0))
            pb.add_equation((interp(diff(v, y), y, side), 0))
        return discretize(pb, ncc={U: lambda Y: 1 - Y ** 2, Upp: lambda Y: -2 + 0 * Y})
    lam = Parameter("lam")
    pb = EVP([v] + taus, eigenvalue=lam, symmetry=G)
    pb.add_equation((lam * v + diff(diff(v, y), y) + lift_, 0))
    pb.add_equation((interp(v, y, "left"), 0))
    pb.add_equation((interp(v, y, "right"), 0))
    return discretize(pb)


def parity(res, i):
    m = res.mode(i)
    g = np.asarray(m.grid("v"))
    n = np.abs(g).max()
    return 1 if np.abs(g[::-1] - g).max() < 1e-7 * n else -1 if np.abs(g[::-1] + g).max() < 1e-7 * n else 0


def classes(N, os_re, window, rtol):
    full = eigenvalues(problem(N, 0, os_re), spurious="none")
    cls = {p: eigenvalues(problem(N, p, os_re), spurious="none") for p in (1, -1)}
    fv = full.values
    sel = np.flatnonzero(np.isfinite(fv) & window(fv))
    cand = [(p, v) for p, r in cls.items() for v in r.values if np.isfinite(v)]
    cv = np.array([v for _, v in cand])
    check(int(np.count_nonzero(window(cv))) == sel.size, f"counts {np.count_nonzero(window(cv))} vs {sel.size}")
    cost = np.abs(fv[sel][:, None] - cv[None, :])
    rows, cols = linear_sum_assignment(cost)
    d = (cost[rows, cols] / np.maximum(1, np.abs(fv[sel][rows]))).max()
    check(d < rtol, f"assignment distance {d:.2e}")
    for i, j in zip(rows, cols, strict=True):
        check(parity(full, int(sel[i])) == cand[j][0], f"parity of full mode {fv[sel[i]]:.6g}")
    return cls, sel.size


exact = (np.arange(1, 21) * np.pi / 2) ** 2
cls, n = classes(48, None, lambda v: np.abs(v) < exact[-1] + 1.0, 1e-10)
check(n == 20, f"{n} Laplacian eigenvalues in the window")
for k, lam in enumerate(exact, start=1):
    p = 1 if k % 2 else -1
    check(np.abs(cls[p].values - lam).min() < 1e-9 * lam, f"lam_{k} not in class {p}")
cls, n = classes(80, 1e4, lambda v: (np.abs(v) < 1.2) & (v.imag > -0.6), 1e-7)
ev = cls[1].values[np.abs(cls[1].values) < 2]
check(abs(ev[np.argmax(ev.imag)] - ORSZAG) < 1e-8, f"TS mode {ev[np.argmax(ev.imag)]}")
odd = cls[-1].values[np.abs(cls[-1].values) < 2]
check(np.all(odd.imag < 0), "odd class not stable")
passed(f"Laplacian 20 modes and Orr-Sommerfeld {n} modes: classes = full restricted, Orszag's c")
