"""F1013 (r051s, GPT review of 0.5.0, GL6): sensitivity of a multiple eigenvalue.

Oracle: the pencil s x = (I + p B) x with B = [[1, 2], [2, -1]], B^2 = 5 I: eigenvalues
1 +- sqrt(5) p, slopes +-sqrt(5) at p = 0. The derivative of the Rayleigh quotient of an arbitrary
member of the double eigenspace returned +-1 (the diagonal of B).
"""
import numpy as np
from _acceptance import check, passed, start

start(1013, "branch slopes of a double eigenvalue are the eigenvalues of the projected derivative")
import conatus as cn  # noqa: E402

m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), p=1.0)
m.scalar("u")
m.scalar("v")
m.eigenvalue("s", growth="real")
m.equations("s*u=(1+p)*u+2*p*v", "s*v=2*p*u+(1-p)*v")
P = m.parametric(8, over=("p",))
r = P.solve(p=0.0, left=True)
for i in range(2):
    mode = P.track(r.values[i], r.vectors[:, i], p=0.0)
    sl = np.sort(P.branch_slopes(mode, "p").real)
    check(np.allclose(sl, [-np.sqrt(5), np.sqrt(5)], atol=1e-10), f"slopes {sl}, oracle +-sqrt(5)")
    try:
        v = P.sensitivity(mode, "p").real
        check(min(abs(v - np.sqrt(5)), abs(v + np.sqrt(5))) < 1e-10, f"sensitivity {v}")
    except cn.errors.SpectralError:
        pass                                    # refused for a member off the branches: allowed
passed("slopes +-sqrt(5); the sensitivity of a mixed member is refused, never +-1")
