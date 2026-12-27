"""F1390: runs and solves on the line, compound walls and a mapped box were wrong without a warning.

The resolution check read Chebyshev, Legendre and Fourier directions of a plain box only. Elsewhere explain()
said "not judged" and nothing was warned: heat spreading from a Gaussian of width 0.1 on the line, N = 48,
was 35 % off; steady wall layers of width 0.003 on two pieces of 12 points were wrong by more than their size.
Now each of them warns UnderResolvedWarning. Oracles: closed forms, read at the points of the solver.
Controls, right and silent: the same problems when resolved, and the oscillator lap(u) - y^2 u, whose potential
has no Hermite series but whose eigenvalues -(2k + 1) are right.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1390, "the resolution check covers the line, compound walls and mapped boxes")
import conatus as cn  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402

P = 2 * np.pi


def watched(call):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = call()
    return out, sum(issubclass(x.category, UnderResolvedWarning) for x in w)


def error(sol, name, exact):
    x, u = np.real(np.asarray(sol.coordinate(name))), np.real(np.asarray(sol.grid("u")))
    e = exact(x if x.ndim == u.ndim else np.broadcast_to(x.ravel(), u.shape))
    return float(np.abs(u - e).max() / np.abs(e - e.mean()).max())


def heat(N, d):
    """dt(u) = lap(u) on the line from exp(-x^2 / (2 d^2)) to t = 0.05."""
    m = cn.Model(cn.Box(x=cn.line(scale=1.0)), name="heat")
    m.scalar("u")
    m.equations("dt(u) - lap(u) = 0")
    s = m.simulate(N, scheme="RK443", dt=5e-4)
    s.initial(u=lambda x: np.exp(-x * x / (2 * d * d)))
    s.run(steps=100)
    v = d * d + 0.1
    return error(s, "x", lambda x: np.sqrt(d * d / v) * np.exp(-x * x / (2 * v)))


def poisson(N, d):
    """lap(u) - u = f on the line, u = exp(-x^2 / (2 d^2))."""
    m = cn.Model(cn.Box(x=cn.line(scale=1.0)), name="screened")
    m.scalar("u")
    m.given(f=lambda x: (x * x / d ** 4 - 1 / d ** 2 - 1) * np.exp(-x * x / (2 * d * d)))
    m.equations("lap(u) - u = f")
    return error(m.solve(N), "x", lambda x: np.exp(-x * x / (2 * d * d)))


def layers(geometry, N, eps):
    """dt(u) = eps lap(u) - u + 1 from rest to t = 20, u = 0 on both walls."""
    m = cn.Model(geometry, name="layers", eps=eps)
    m.scalar("u")
    m.equations("dt(u) - eps*lap(u) + u = 1")
    m.at("bottom", "u = 0")
    m.at("top", "u = 0")
    s = m.simulate(N, scheme="RK443", dt=0.05)
    s.run(steps=400)
    w = np.sqrt(eps)
    return error(s, "z", lambda z: 1 - (np.exp(-z / w) + np.exp((z - 1) / w)) / (1 + np.exp(-1 / w)))


def oscillator():
    m = cn.Model(cn.Box(y=cn.line(scale=1.0)), name="oscillator")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(V=lambda y: y * y)
    m.equations("s*u = lap(u) - V*u")
    s = np.sort(np.real(np.asarray(m.eigenvalues(48).values)))[::-1]
    return float(np.abs(s[:4] + [1, 3, 5, 7]).max())


pieces = cn.Box(z=cn.walls(0, 0.5, 1))
mapped = cn.MappedBox(x=cn.periodic(P), z=cn.between(bottom=lambda x: 0.0 * x, top=1.0))
wrong = {"heat on the line, N = 48": lambda: heat(48, 0.1), "solve on the line, N = 24": lambda: poisson(24, 0.1),
         "layers on 12 + 12 points": lambda: layers(pieces, {"z": (12, 12)}, 1e-5),
         "layers on a mapped box, N = 24": lambda: layers(mapped, (8, 24), 1e-5)}
right = {"heat, width 1, N = 96": lambda: heat(96, 1.0), "layers of 0.1 on 24 + 24 points":
         lambda: layers(pieces, {"z": (24, 24)}, 1e-2), "oscillator, N = 48": oscillator}
text = []
for label, call in wrong.items():
    err, said = watched(call)
    check(err > 1e-2, f"{label}: the case is not under-resolved (error {err:.1e})")
    check(said >= 1, f"{label}: error {err:.1e}, no UnderResolvedWarning")
    text.append(f"{err:.0e}")
for label, call in right.items():
    err, said = watched(call)
    check(err < 1e-6, f"{label}: error {err:.1e}")
    check(said == 0, f"{label}: error {err:.1e}, {said} UnderResolvedWarning")
passed(f"errors {', '.join(text)}: all warned; {len(right)} resolved controls silent")
