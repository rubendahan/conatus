"""F1232: no warning for an unresolved layer smaller than 1e-5 of the constant it stands beside.

s u = nu u'' - u + v with u -+ beta u' = 0, s v = v'' with v' = 0: the neutral mode is v = 1,
u = 1 - J cosh(z/d)/cosh(1/d), d = sqrt(nu) = 1e-5 (closed form). At N = 64 the layer is not held and
u is wrong by many times J over the whole domain. The spectral tail compares energies over the whole
unknown, constant included, so it warned at J = 1e-4 and not at J = 1e-8. Fix: the mode reported first
is also judged on its variation alone. Control: d = 0.1, the same J, resolved: silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1232, "eigenvalues(): an unresolved variation beside a constant is warned")
import conatus as cn  # noqa: E402


def solve(nu, beta, N):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), nu=nu, beta=beta)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = nu*dz(dz(u)) - u + v", "s*v = dz(dz(v))")
    m.at("bottom", "u - beta*dz(u) = 0")
    m.at("top", "u + beta*dz(u) = 0")
    m.at("walls", "dz(v) = 0")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = m.eigenvalues(N)
    q, d = res.mode(int(res.order()[0])), np.sqrt(nu)
    z, u = np.ravel(q.coordinate("z")), np.ravel(q["u"]) / np.ravel(q["v"]).mean()
    J, a = 1 / (1 + beta / d * np.tanh(1 / d)), np.abs(z)
    exact = 1 - J * np.exp((a - 1) / d) * (1 + np.exp(-2 * a / d)) / (1 + np.exp(-2 / d))
    return float(np.abs(u - exact).max() / J), [w for w in rec if "Resolution" in w.category.__name__]


seen = []
for J in (1e-4, 1e-8, 1e-10):
    err, warned = solve(1e-10, 1e-5 / J, 64)
    check(err > 1, f"J = {J:g}: the layer is held here (error {err:.2g} J): not the case described")
    check(bool(warned), f"J = {J:g}: u is wrong by {err:.0f} times the layer, no warning")
    seen.append(err)
for J in (1e-2, 1e-8, 1e-10):
    err, warned = solve(1e-2, 0.1 / J, 64)
    check(err < 1e-3 and not warned, f"control J = {J:g}: resolved (error {err:.1e} J), warned {bool(warned)}")
passed(f"unresolved layers (errors {min(seen):.0f} to {max(seen):.0f} J) warned, resolved ones silent")
