"""F1101: Taylor-Couette at solid-body rotation and on the Rayleigh line was
refused ("NCC grad(U0)[0, 0]: not resolved").

At mu = 1 (U0 = A r e_phi) the component u_r / r of grad(U0) is zero, at mu = eta^2 (U0 = B / r e_phi)
V' + V / r = 2 A is zero: the component holds the rounding of the others (1e-14) and its tail,
measured against its own size, was of order 1. Both routes refused.
Fix: a component no larger than the rounding level of the whole coefficient is zero, not judged
(annulus, disk, shell and ball plans); every other component keeps its own reference, so a constant
in one component never excuses a layer in another.

Oracle: an independent Chebyshev collocation of the same linear problem (NumPy, below).
Control: an under-resolved coefficient (mu = 0 at N = 6) is still refused, and a pipe coefficient
lap(W) with a large e_z offset and an unresolved e_phi layer is refused (c = 1e6, 1e8; Nr 32 .. 96).
"""
import warnings

import numpy as np
import scipy.linalg as sla
from _acceptance import check, passed, refused, start

start(1101, "Taylor-Couette at mu = 1 and mu = eta^2: solved, not refused on a zero NCC component")
import conatus as cn  # noqa: E402
from conatus.expert import discretize  # noqa: E402
from conatus.solvers.plan_evp import eigenvalues  # noqa: E402


def cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


def oracle(N, Re, eta, mu, m, k):
    ri, ro = eta / (1 - eta), 1 / (1 - eta)
    A_ = (mu - eta ** 2) / (1 - eta ** 2) / ri
    B_ = ri * (1 - mu) / (1 - eta ** 2)
    D, x = cheb(N)
    r = ri + (x + 1) / 2 * (ro - ri)
    D = D * 2 / (ro - ri)
    n = N + 1
    I, Z = np.eye(n), np.zeros((n, n))
    R1, R2 = np.diag(1 / r), np.diag(1 / r ** 2)
    Vr = np.diag((A_ * r + B_ / r) / r)
    Lap = D @ D + R1 @ D - m * m * R2 - k * k * I
    nu = 1 / Re
    Am = np.block([
        [-1j * m * Vr + nu * (Lap - R2), 2 * Vr - 2j * m * nu * R2, Z, -D],
        [-2 * A_ * I + 2j * m * nu * R2, -1j * m * Vr + nu * (Lap - R2), Z, -1j * m * R1],
        [Z, Z, -1j * m * Vr + nu * Lap, -1j * k * I],
        [D + R1, 1j * m * R1, 1j * k * I, Z]]).astype(complex)
    Bm = np.block([[I, Z, Z, Z], [Z, I, Z, Z], [Z, Z, I, Z], [Z, Z, Z, Z]]).astype(complex)
    for blk in range(3):
        for i in (blk * n, blk * n + n - 1):
            Am[i, :], Bm[i, :] = 0, 0
            Am[i, i] = 1
    s = sla.eigvals(Am, Bm)
    return s[np.isfinite(s) & (np.abs(s) < 1e6)]


out = []
for eta, mu, N in ((0.5, 1.0, 24), (0.7, 1.0, 24), (0.5, 0.25, 24)):
    m, k, Re = 0, 3.16, 100.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = cn.problems.taylor_couette_evp(N=N, Re=Re, eta=eta, mu=mu, m=m, k=k)
            plan = discretize(r.problem, ncc=r.ncc)
            res = eigenvalues(plan, plan.group(m, k))
    except Exception as e:  # noqa: BLE001 -- the finding is a refusal: report it as the failure
        check(False, f"eta {eta}, mu {mu}, N {N}: {type(e).__name__}: {str(e)[:200]}")
        raise
    ref = oracle(40, Re, eta, mu, m, k)
    top = res.values[res.order()[:4]]
    d = max(min(np.min(np.abs(ref - s)), np.min(np.abs(ref - np.conj(s)))) for s in top)
    print(f"  eta {eta}, mu {mu}, N {N}: headline {top[0]:.12f}, top 4 vs oracle {d:.1e}", flush=True)
    check(d < 1e-8, f"eta {eta}, mu {mu}: top 4 off the oracle by {d:.1e}")
    out.append(f"mu {mu} ok")
r = cn.problems.taylor_couette_evp(N=6, Re=100.0, eta=0.5, mu=0.0, m=0, k=3.16)


def coarse():
    plan = discretize(r.problem, ncc=r.ncc)
    return eigenvalues(plan, plan.group(0, 3.16))


was_refused, _ = refused(coarse)
check(was_refused, "mu = 0 at N = 6 (unresolved B / r) is no longer refused")


# control (review B1/B3): an offset in one component, here under a derivative, never excuses a
# layer in another. lap(W), W = c (1 - r^2) e_z + r (1 + tanh((r - 1/2)/0.03))/2 e_phi: the e_phi
# layer is unresolved at Nr <= 96 and must be refused whatever c (accepted at c = 1e8 with errors
# of 7.7 when the rounding level carried a factor n^4)
def pipe_lap(c, Nr):
    m = cn.Model(cn.Pipe(1.0, 2 * np.pi), name="pipe_lap", kappa=1e-2)
    m.scalar("u")
    m.eigenvalue("s", growth="real")

    def W(phi, r, z):
        z0 = 0 * (phi + r + z)
        return np.stack(np.broadcast_arrays(r * (1 + np.tanh((r - 0.5) / 0.03)) / 2 + z0, z0,
                                            c * (1 - r * r) + z0))
    m.given("W", W, rank=1)
    m.equations("s*u + lap(W)@grad(u) = kappa*lap(u)")
    m.at("wall", u=0)
    return m.eigenvalues(N=(8, Nr, 4), m=1, kz=1.0)


for c in (1e6, 1e8):
    for Nr in (32, 64, 96):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            was_refused, _ = refused(pipe_lap, c, Nr)
        check(was_refused, f"pipe lap(W), c = {c:.0e}, Nr = {Nr}: unresolved e_phi layer accepted")
passed("; ".join(out) + "; N 6 still refused; offset under lap never hides the layer")
