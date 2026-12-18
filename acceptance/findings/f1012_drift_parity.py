"""F1012 (r051s, hunt 6K SW1): a drift resolution one mode finer on a wall axis is refused.

Oracle: s u = u'' on (-1, 1), u = 0 at the walls: s_n = -(n pi / 2)^2. With N = 64 and drift 65
the even and odd modes are resolved by different polynomial spaces at the two resolutions and the
drift test kept 15 modes wrong by up to 92 %. N + 2 keeps only modes within 1e-5 of the oracle.
"""
import numpy as np
from _acceptance import check, passed, start

start(1012, "drift N+1 on a bounded axis refused; drift N+2 keeps right modes only")
import conatus as cn  # noqa: E402


def heat():
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dz(dz(u))")
    m.at("walls", u=0)
    return m


for N in (32, 64):
    try:
        heat().eigenvalues(N, drift=N + 1, drift_tol=1e-6)
        check(False, f"N = {N}, drift {N + 1}: not refused")
    except cn.errors.ResolutionError:
        pass
    res = heat().eigenvalues(N, drift=N + 2, drift_tol=1e-6)
    exact = -(np.arange(1, 2 * N) * np.pi / 2) ** 2
    bad = [v for v in res.values if np.min(np.abs(exact - v.real)) > 1e-5 * abs(v)]
    check(len(res.values) > 5 and not bad, f"N = {N}, drift {N + 2}: {len(bad)} kept modes wrong")
passed("N+1 refused, every mode kept at N+2 within 1e-5 of -(n pi/2)^2")
