"""F1010 (hunt 7G of 0.5.0, 2026-12-17, P1/P1b/P2): a constant mean hid
what three checks measure.
(1) Off-grid data probe: u - u'' = f with f = U0 + sin(65 x) on 64 Fourier points (on the grid
    sin(65 x) == sin x, the solution is 0.5 off) and f = U0 + T64 on 32 Chebyshev points (T64 == -1
    on the grid) were warned for U0 <= 1e2 only; at U0 = 1 the Chebyshev data is zero on the grid
    and was never sampled. Contract: warned for U0 = 0, 1, 1e3, 1e8.
(2) NCC tail: s u + i k U u = kappa (u'' - k^2 u), U = U0 + tanh(z / 0.05), N = 32 is refused at
    U0 = 0 and was accepted for U0 >= 1e8. Contract: refused at U0 = 1e8.
(3) Drift test: Couette U = U0 + z, kappa = 1e-2, N = 32 against 48, drift_tol = 1e-6. Oracle:
    the exact shift s(U0) = s(0) - i k U0, reference N = 96. Contract: every mode kept at U0 = 1e5
    and 1e8 is within 1e-4 of the reference (a model computation: the former ratio kept 17 modes at
    1e5, up to 0.3 % off, and 31 at 1e8, up to 7 % off).
(4) Hunt 7B r03: u'' = G + B, G a Gaussian of width 2e-3 between the 32 nodes: warned alone, silent
    (error 0.21) beside any second callable B, which made G "small on the grid". Contract: warned.
Controls: resolved data and coefficients with a mean of 1e8 are neither warned nor refused.
"""
from _acceptance import check, passed, start
start(1010, "a constant mean does not hide aliased data, an unresolved NCC or a drifting mode")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import DiscretizationError, ResolutionError, UnderResolvedWarning  # noqa: E402


def warned(box, f, eq, N, walls=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = cn.Model(box)
        m.scalar("u")
        m.given(f=f)
        m.equations(eq)
        if walls is not None:
            m.at("walls", u=walls)
        m.solve(N=N)
    return any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message) for x in w)


def fourier_data(U0):
    return lambda x: U0 + np.sin(65 * x)


def cheb_data(U0):
    return lambda z: U0 + np.cos(64 * np.arccos(np.clip(z, -1, 1)))


silent = [f"{name} U0={U0:g}" for U0 in (0.0, 1.0, 1e3, 1e8) for name, ok in (
    ("Fourier sin(65x)", warned(cn.Box(x=cn.periodic(2 * np.pi)), fourier_data(U0),
                                "u - dx(dx(u)) = f", 64)),
    ("Chebyshev T64", warned(cn.Box(z=cn.walls(-1, 1)), cheb_data(U0), "u - dz(dz(u)) = f", 32,
                             walls=U0))) if not ok]
check(not silent, "aliased data not warned: " + ", ".join(silent))
check(not warned(cn.Box(x=cn.periodic(2 * np.pi)), lambda x: 1e8 + np.sin(x), "u - dx(dx(u)) = f", 64),
      "control 1e8 + sin(x) at N = 64 warned (false alarm)")


def spike(z):          # unit-mass Gaussian of width 2e-3 at z = 0.31, between the 32 nodes
    return np.exp(-((z - 0.31) / 2e-3) ** 2) / (2e-3 * np.sqrt(np.pi))


with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="spike")
    m.scalar("u")
    m.given(G=spike, B=lambda z: 1e-3 + 0 * z)
    m.equations("dz(dz(u)) = G + B")
    m.at("walls", u=0)
    m.solve(32)
check(any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message) for x in w),
      "hunt 7B r03: narrow source between the nodes beside a second datum B = 1e-3 not warned")


def model(U, kappa):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="shift", kappa=kappa, k=1.0)
    m.scalar("u")
    m.given(U=U)
    m.eigenvalue("s", growth="real")
    m.equations("s*u + 1j*k*U*u = kappa*(dz(dz(u)) - k**2*u)")
    m.at("walls", u=0)
    return m


try:
    model(lambda z: 1e8 + np.tanh(z / 0.05), 1e-2).eigenvalues(N=32)
    refused = False
except DiscretizationError:
    refused = True
check(refused, "U = 1e8 + tanh(z / 0.05) at N = 32 accepted (refused without the mean)")
model(lambda z: 1e8 + np.tanh(z / 0.5), 1e-2).eigenvalues(N=32)      # control: resolved, accepted


def couette(U0):
    return lambda z: U0 + z


ref = np.asarray(model(lambda z: z, 1e-2).eigenvalues(N=96).values)
worst = {}
for U0 in (1e5, 1e8):
    try:
        kept = np.asarray(model(couette(U0), 1e-2)
                          .eigenvalues(N=32, drift=48, drift_tol=1e-6).values) + 1j * U0
    except ResolutionError:      # every mode removed: refused loudly, nothing wrong kept
        kept = np.array([])
    errs = [float(np.min(np.abs(ref - s)) / max(abs(s), 1e-2)) for s in kept]
    worst[U0] = (len(errs), max(errs, default=0.0))
    check(all(e <= 1e-4 for e in errs), f"Couette U0 = {U0:g}: {sum(e > 1e-4 for e in errs)} of "
          f"{len(errs)} kept modes off by up to {max(errs, default=0):.1e} relative")
check(worst[1e5][0] > 0, "Couette U0 = 1e5: the drift test kept no mode")
passed("aliased data warned at U0 = 0..1e8 and beside a second datum; unresolved NCC refused at 1e8; "
       + "; ".join(f"U0 = {u:g}: {n} modes kept, worst {e:.1e}" for u, (n, e) in worst.items())
       + "; controls clean")
