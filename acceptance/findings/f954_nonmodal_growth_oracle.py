"""F954 (0.5.1): G(t) equals the exponential of an independent discretization, short and long t.
Oracle written here without conatus: plane Poiseuille U = 1 - y^2, kx = 0, kz = 2.044, Re = 1000,
stream function psi (v = i kz psi, w = -psi', clamped) and u (Dirichlet) in Shen's Legendre bases,
weak forms by Gauss-Legendre, generator in energy-orthonormal coordinates, G(t) = ||expm(t A)||_2^2.
Published value: G_max = 196 at t = 76 (Reddy & Henningson 1993, JFM 252, 209,
doi:10.1017/s0022112093003738; Butler & Farrell 1992, Phys. Fluids A 4, 1637, doi:10.1063/1.858386;
bibliographic data checked on Crossref 2026-12-09; the number is the one recorded in
tests/nonmodal/test_nonmodal_published.py, whose header says the PDFs are still to be re-read; the
independent oracle above does not depend on it). At t = 1e-4 the
0.5.0 tau generator gave G above the Reynolds-Orr bound exp(max|U'| t).
"""
from _acceptance import check, passed, start
start(954, "transient growth against an independent Galerkin exponential")
import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
from numpy.polynomial import legendre as L  # noqa: E402
from conatus.nonmodal import Y, energy_growth, max_growth, parallel_shear_flow, state_space  # noqa: E402


def shen(N, clamped, y):
    out = []
    for j in range(N):
        c = np.zeros(j + 5)
        if clamped:
            c[j], c[j + 2], c[j + 4] = 1, -2 * (2 * j + 5) / (2 * j + 7), (2 * j + 3) / (2 * j + 7)
        else:
            c[j], c[j + 2] = 1, -1
        out.append([L.legval(y, c), L.legval(y, L.legder(c, 1)), L.legval(y, L.legder(c, 2))])
    return np.array(out)


def oracle_generator(N, kz, dU, Re):
    y, wq = L.leggauss(2 * N + 40)
    P, C = shen(N, True, y), shen(N, False, y)
    ip = lambda a, b: (a * wq) @ b.T  # noqa: E731
    k2 = kz * kz
    Kp = ip(P[:, 1], P[:, 1]) + k2 * ip(P[:, 0], P[:, 0])
    Sp = ip(P[:, 2], P[:, 2]) + 2 * k2 * ip(P[:, 1], P[:, 1]) + k2 * k2 * ip(P[:, 0], P[:, 0])
    Mu = ip(C[:, 0], C[:, 0])
    Su = ip(C[:, 1], C[:, 1]) + k2 * Mu
    lift = np.zeros((2 * N, 2 * N), complex)
    lift[N:, :N] = -1j * kz * ip(C[:, 0], dU(y) * P[:, 0])
    F = np.linalg.cholesky(sla.block_diag(Kp, Mu)).conj().T
    Fi = np.linalg.inv(F)
    return Fi.conj().T @ (-sla.block_diag(Sp, Su) / Re + lift) @ Fi


Re, kz = 1000.0, 2.044
A = oracle_generator(60, kz, lambda y: -2 * y, Re)
for N in (40, 56):
    ss = state_space(parallel_shear_flow(1 - Y ** 2, kx=0.0, kz=kz, Re=Re, walls="no-slip").discretize(N))
    for t in (1e-4, 1e-2, 1.0, 10.0, 76.0, 200.0):
        go = float(np.linalg.norm(sla.expm(t * A), 2) ** 2)
        g = energy_growth(ss, t)
        check(abs(g / go - 1) < 1e-8, f"N={N} t={t:g}: G = {g:.12g}, oracle {go:.12g}")
    check(energy_growth(ss, 1e-4) <= np.exp(2 * 1e-4), f"N={N}: G(1e-4) above the Reynolds-Orr bound")
g, t = max_growth(ss, (50, 110), xtol=1e-6, n_scan=40)
check(abs(g - 196) <= 0.5 and abs(t - 76) <= 1.0, f"G_max = {g:.4f} at t = {t:.3f} (printed 196 at 76)")
passed(f"G(t) = oracle to 1e-8 from t = 1e-4 to 200; G_max = {g:.3f} at t = {t:.2f}")
