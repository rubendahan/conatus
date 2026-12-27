"""F1411: a given vector whose component along phi or theta depends on r alone was taken as zero in a shell.

s q = nu lap(q) - W.grad(q). Such a field has no value at the poles, so it is refused, with the writing to use. Oracle:
the solid rotation W = 2 r sin(theta) e_phi, written with theta, adds -2i to the rates of order 1.
"""
import numpy as np
from _acceptance import check, is_refusal, passed, start

start(1411, "a given vector without theta in a shell")
import conatus as cn  # noqa: E402


def rate(W, **group):
    m = cn.Model(cn.Shell(0.5, 1.5), nu=0.3)
    m.scalar("q")
    m.eigenvalue("s", growth="real")
    m.given(rank=1, W=W)
    m.equations("s*q = nu*lap(q) - W@grad(q)")
    m.at("walls", q=0)
    res = m.eigenvalues(N=(4, 6, 16), m=1, **group)
    return res.values[res.order()[0]]


try:
    s = rate(lambda r: np.stack([2 * r, 0 * r, 0 * r]), ell=1)
except Exception as exc:  # noqa: BLE001
    check(is_refusal(exc) and "theta" in str(exc), f"not a clear refusal: {type(exc).__name__}: {exc}")
else:
    check(False, f"accepted, and the flow is lost: s = {s:.6f}, imaginary part -2 expected")
s = rate(lambda theta, r: np.stack(np.broadcast_arrays(2 * r * np.sin(theta), 0 * r * theta, 0 * r)))
check(abs(s.imag + 2) < 1e-8, f"solid rotation: s = {s:.6f}, imaginary part -2 expected")
passed(f"refused; with theta, imaginary part {s.imag:.9f}")
