"""F893 (hunt 6B of 0.5.0, 2026-11-11, B2): callable data aliased along phi on curved geometries.
The off-grid data probe existed only for the Cartesian plan: on the Disk, Annulus, Sphere, Shell
and Ball, data of azimuthal wavenumber m = 12, 19..29, 36 at N_phi = 16 (folded by the 24-point
data grid onto m' <= 5) gave wrong solutions (relative error 1 to 180) with "largest spectral tail
below SOLVE_TAIL_TOL" and no warning. Contract: every case is right to 1e-3 or warned.
Oracles (closed forms; h = r^m sin(theta)^m cos(m phi) is harmonic):
disk u = r^m (1 - r^2) cos(m phi), lap u = -(4m + 4) r^m cos(m phi);
annulus 1 < r < 2 and shell 1 < r < 2, u = g(r) Y with g = (r - 1)(2 - r);
sphere lap(u) - u = f with u = sin(theta)^m cos(m phi), f = -(m(m + 1) + 1) u;
ball u = (1 - r^2) h, lap u = -(4m + 6) h.
"""
from _acceptance import check, passed, start
start(893, "callable data aliased along phi on curved geometries is warned")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402


def g(r):
    return (r - 1) * (2 - r)


def lap_g(r, m, dim):      # radial part of lap(g(r) Y) with Y of degree m (dim 2: cos(m phi))
    g1, g2 = 3 - 2 * r, -2.0
    return g2 + (dim - 1) * g1 / r - (m * m if dim == 2 else m * (m + 1)) * g(r) / r ** 2


CASES = {
    "disk": (lambda: cn.Disk(1.0), (16, 32), ("phi", "r"), "wall", "lap(u) = f",
             lambda m: (lambda phi, r: -(4 * m + 4) * r ** m * np.cos(m * phi)),
             lambda m, P, R: R ** m * (1 - R ** 2) * np.cos(m * P)),
    "annulus": (lambda: cn.Annulus(1.0, 2.0), (16, 32), ("phi", "r"), "walls", "lap(u) = f",
                lambda m: (lambda phi, r: lap_g(r, m, 2) * np.cos(m * phi)),
                lambda m, P, R: g(R) * np.cos(m * P)),
    "sphere": (lambda: cn.Sphere(1.0), (16, 48), ("phi", "theta"), None, "lap(u) - u = f",
               lambda m: (lambda phi, theta: -(m * (m + 1) + 1) * np.sin(theta) ** m * np.cos(m * phi)),
               lambda m, P, T: np.sin(T) ** m * np.cos(m * P)),
    "shell": (lambda: cn.Shell(1.0, 2.0), (16, 48, 16), ("phi", "theta", "r"), "walls", "lap(u) = f",
              lambda m: (lambda phi, theta, r: lap_g(r, m, 3) * np.sin(theta) ** m * np.cos(m * phi)),
              lambda m, P, T, R: g(R) * np.sin(T) ** m * np.cos(m * P)),
    "ball": (lambda: cn.Ball(1.0), (16, 48, 24), ("phi", "theta", "r"), "wall", "lap(u) = f",
             lambda m: (lambda phi, theta, r: -(4 * m + 6) * (r * np.sin(theta)) ** m * np.cos(m * phi)),
             lambda m, P, T, R: (1 - R ** 2) * (R * np.sin(T)) ** m * np.cos(m * P)),
}
silent = []
count = 0
for name, (geo, N, names, wall, eq, f_of, u_of) in CASES.items():
    for m in (3, 12, 21, 26, 36):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mod = cn.Model(geo())
            mod.scalar("u")
            mod.given(f=f_of(m))
            mod.equations(eq)
            if wall:
                mod.at(wall, u=0)
            sol = mod.solve(N)
        grids = np.meshgrid(*[np.asarray(sol.coordinate(n)).ravel() for n in names], indexing="ij")
        ex = u_of(m, *grids)
        err = float(np.abs(sol.grid("u") - ex).max() / np.abs(ex).max())
        warned = any(issubclass(x.category, UnderResolvedWarning) for x in w)
        count += 1
        if m == 3:
            check(err < 1e-6 and not warned, f"{name}, m = 3 control: error {err:.1e}, warned {warned}")
        elif not (err < 1e-3 or warned):
            silent.append(f"{name} m={m} (error {err:.1e})")
check(not silent, "wrong and not warned: " + ", ".join(silent))

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    mod = cn.Model(cn.Disk(1.0))
    mod.scalar("T")
    mod.given(f=lambda phi, r: 88 * r ** 21 * np.cos(21 * phi))
    mod.equations("dt(T) - lap(T) = f")
    mod.at("wall", T=0)
    sim = mod.simulate(N=(16, 32), scheme="SBDF2", dt=1e-2)
    sim.run(steps=2)
check(any(issubclass(x.category, UnderResolvedWarning) for x in w),
      "disk IVP forced by r^21 cos(21 phi) at N_phi = 16: no data warning")
passed(f"{count} curved LBVP cases right or warned; aliased IVP forcing on the disk warned")
