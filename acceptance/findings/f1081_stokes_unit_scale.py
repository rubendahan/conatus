"""F1081: Stokes in a channel with u or p in another unit,
or with the momentum equation written times 1e-12.

-lap(u) + grad(p) = f, div(u) = 0 on [0, 2 pi) x [0, 1], u = (sin x e^z, -cos x e^z),
p = cos x sin 2z + z sin 2x (lap u = 0, f = grad p, mean of p zero). With u or p in unit 1e12 or
1e-12 the pressure was not recognised (BoundaryConditionError "p is declared as a pressure but does
not have the structure of one" / "no constraint equation pairs with it"; 0.5.0, 0.5.1). With the
momentum equation times 1e-12 the pressure lost 7 digits (3.9e-7 of its variation against 6.6e-16)
with no warning: the LU pivoted on the O(1) rows. Fix: numeric factors read out of the operators,
rows and columns scaled by (equation, unknown) block before the LU, and the rank check read on the
matrix equilibrated to convergence. Fine resolutions N=(8, 128..256) with the momentum times 1e12
or 1e-12 too: an intermediate fix refused them as rank deficient (its sigma_min/sigma_max fell as
1/k). Oracle: the closed form.
"""
from _acceptance import check, passed, start

start(1081, "Stokes channel: units of u and p and the scale of the momentum equation")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

E = np.e


def vec(a, b):
    return np.stack(np.broadcast_arrays(a, b))


def solve(au=1.0, ap=1.0, k=1.0, N=(16, 24)):
    su = "u" if au == 1 else f"(u/{au!r})"
    sp_ = "p" if ap == 1 else f"(p/{ap!r})"
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(f=lambda x, z: vec(-np.sin(x) * np.sin(2 * z) + 2 * np.cos(2 * x) * z,
                               2 * np.cos(x) * np.cos(2 * z) + np.sin(2 * x)), rank=1)
    m.given(gb=lambda x: vec(np.sin(x), -np.cos(x)), rank=1)
    m.given(gt=lambda x: vec(E * np.sin(x), -E * np.cos(x)), rank=1)
    mom = f"-lap({su}) + grad({sp_}) = f"
    if k != 1:
        mom = f"{k!r}*(-lap({su}) + grad({sp_})) = {k!r}*(f)"
    m.equations(mom, f"div({su}) = 0")
    m.at("bottom", f"{su} = gb")
    m.at("top", f"{su} = gt")
    sol = m.solve(N)
    X, Z = np.meshgrid(np.ravel(sol.coordinate("x")), np.ravel(sol.coordinate("z")), indexing="ij")
    u = np.asarray(sol.grid("u")) / au
    p = np.asarray(sol.grid("p")) / ap
    ue = vec(np.sin(X) * np.exp(Z), -np.cos(X) * np.exp(Z))
    pe = np.cos(X) * np.sin(2 * Z) + Z * np.sin(2 * X)
    return float(np.abs(u - ue).max() / E), float(np.abs(p - pe).max() / np.ptp(pe))


out = []
for name, kw in [("base", {}), ("u in 1e12", {"au": 1e12}), ("u in 1e-12", {"au": 1e-12}),
                 ("p in 1e12", {"ap": 1e12}), ("p in 1e-12", {"ap": 1e-12}),
                 ("momentum x1e-12", {"k": 1e-12}), ("momentum x1e12", {"k": 1e12}),
                 ("momentum x1e12, N=(8,128)", {"k": 1e12, "N": (8, 128)}),
                 ("momentum x1e12, N=(8,256)", {"k": 1e12, "N": (8, 256)}),
                 ("momentum x1e-12, N=(8,256)", {"k": 1e-12, "N": (8, 256)}),
                 ("u in 1e-12, N=(8,256)", {"au": 1e-12, "N": (8, 256)})]:
    eu, ep = solve(**kw)
    check(eu < 1e-12 and ep < 1e-12, f"{name}: error u {eu:.1e}, p {ep:.1e} (relative)")
    out.append(f"{name} {max(eu, ep):.0e}")
passed("; ".join(out))
