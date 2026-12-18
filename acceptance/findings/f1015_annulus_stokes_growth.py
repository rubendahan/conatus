"""F1015 (0.5.1): native annulus no-slip Stokes has no growing mode at any m.

cn.Annulus(0.5, 1.5), dt(u) - nu lap(u) + grad(p) = 0, div(u) = 0, u = 0 on both walls,
nu = 1e-3, N = (Nphi, Nr) = (256, 32). Up to 0.5.0 the native recipe (divergence tau
dot(rvec, lift(tau_2, lam=1)) in continuity) gave the implicit operator Re sigma > 0 in every group m above about
Nr / 4.5 and runs blew up without a message (6e-5 -> 4e4 in 10 RK222 steps at (256, 64)).
Correct behaviour: max Re sigma < 0 in every group m = 0..127, the least-damped eigenvalue per
m against the oracle, and m = 0 against the Bessel root (-nu k1^2, J1(k ri) Y1(k ro) =
J1(k ro) Y1(k ri), A&S 9.5.27). A refusal is a failure (the problem is ordinary).
Oracle (independent): the Stokes operator is negative; its least-damped eigenvalue of group m is
computed from the streamfunction form sigma lap_m f = nu lap_m^2 f, f = f' = 0 at both walls, by
Chebyshev collocation (N = 64). Code: conatus/model/taus.py (_place_taus, annulus recipe).
"""
import numpy as np
import scipy.linalg as sla
from _acceptance import check, passed, start

start(1015, "annulus no-slip Stokes: no growing mode, least-damped eigenvalue per m vs oracle")
import conatus as cn  # noqa: E402

RI, RO, NU, N = 0.5, 1.5, 1e-3, (256, 32)


def cheb(n):
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2, np.ones(n - 1), 2]) * (-1) ** np.arange(n + 1)
    X = np.tile(x, (n + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(n + 1))
    return D - np.diag(D.sum(1)), x


def oracle(m, n=64):
    D, t = cheb(n)
    h = (RO - RI) / 2
    r = RI + h * (t + 1)
    D1 = D / h
    L = D1 @ D1 + np.diag(1 / r) @ D1 - np.diag(m ** 2 / r ** 2)
    A, B, eye = NU * L @ L, L.copy(), np.eye(n + 1)
    for row, bc in ((0, eye[0]), (n, eye[n]), (1, D1[0]), (n - 1, D1[n])):
        A[row], B[row] = bc, 0
    w = sla.eigvals(A, B)
    return float(np.max(w[np.isfinite(w) & (np.abs(w) < 1e8)].real))


mdl = cn.Model(cn.Annulus(RI, RO), name="annulus Stokes", nu=NU)
mdl.velocity("u")
mdl.pressure("p")
mdl.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
mdl.at("walls", u=0)
plan = mdl.simulate(N=N, scheme="RK222", dt=1e-2).plan
worst, scale = {}, {}
for g in plan.groups:
    gm = plan.matrices(g)
    L, M = gm.L.toarray(), gm.M.toarray()
    w, V = sla.eig(-L, M)
    # finite only when the eigenvector is not in the null space of M to rounding (the infinite
    # eigenvalues of the singular M can come out of QZ near 1e12 with either sign at thin gaps)
    mv = np.linalg.norm(M @ V, axis=0) / (np.linalg.norm(M) * np.linalg.norm(V, axis=0))
    w = w[np.isfinite(w) & (mv > 100 * M.shape[0] * np.finfo(float).eps)]
    worst[int(g.m)] = float(np.max(w.real))
    scale[int(g.m)] = float(np.linalg.norm(L) / np.linalg.norm(M))   # operator scale
# growth relative to the operator scale (a zero mode is computed at rounding, never exactly 0)
bad = {m: f"{v:.3g}" for m, v in worst.items() if v > 1e-12 * scale[m]}
print(f"  max Re sigma per m: {max(worst.values()):.4g}; growing groups: {len(bad)} {dict(list(bad.items())[:8]) or ''}")
check(not bad, f"growing modes of the implicit Stokes operator in {len(bad)} groups: {dict(list(bad.items())[:8])}")
from scipy.optimize import brentq  # noqa: E402
from scipy.special import j1, y1  # noqa: E402
f = lambda k: j1(k * RI) * y1(k * RO) - j1(k * RO) * y1(k * RI)  # noqa: E731
ks = np.linspace(0.5, 6, 2000)
i0 = int(np.nonzero(np.sign(f(ks[:-1])) != np.sign(f(ks[1:])))[0][0])
ref0 = -NU * brentq(f, ks[i0], ks[i0 + 1], xtol=1e-14) ** 2
print(f"  m =   0: conatus {worst[0]:.10f}, Bessel {ref0:.10f}")
check(abs(worst[0] - ref0) <= 1e-8 * abs(ref0), f"m = 0: {worst[0]} vs Bessel {ref0}")
for m in (1, 5, 10, 15, 40, 100, 127):
    ref = oracle(m)
    print(f"  m = {m:3d}: conatus {worst[m]:.10f}, oracle {ref:.10f}")
    check(abs(worst[m] - ref) <= 1e-6 * abs(ref), f"m = {m}: {worst[m]} vs oracle {ref}")
passed("every group decays; least-damped eigenvalues match the collocation oracle")
