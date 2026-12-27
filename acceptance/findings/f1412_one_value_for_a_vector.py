"""F1412: one value given for a vector was copied into each of its components, on every domain.

s q = nu lap(q) - W.grad(q) in a shell, W = r sin(theta) for the three components. It is refused, with the writing to use;
zeros are accepted. Oracle: the list, a solid rotation of rate 1 along phi, adds -i to the rates of order 1.
"""
import numpy as np
from _acceptance import check, is_refusal, passed, start

start(1412, "one value given for a vector")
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


for value in (lambda theta, r: r * np.sin(theta), 2.0, lambda theta, r: [r * np.sin(theta), 0]):
    try:
        s = rate(value)
    except Exception as exc:  # noqa: BLE001
        check(is_refusal(exc) and "3 components are needed" in str(exc), f"not a clear refusal: {type(exc).__name__}: {exc}")
    else:
        check(False, f"accepted: s = {s:.6f}")
s = rate(lambda theta, r: [r * np.sin(theta), 0, 0])
check(abs(s.imag + 1) < 1e-8, f"solid rotation: s = {s:.6f}, imaginary part -1 expected")
check(abs(rate(lambda r: 0 * r, ell=1).imag) < 1e-10, "a zero vector turns the solution")
passed(f"refused; with the list, imaginary part {s.imag:.9f}")
