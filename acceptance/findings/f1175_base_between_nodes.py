"""F1175: a base state was read at the grid points only.

dt(u) = lap(u) + u*u about U, u = 0 on y = -1, 1, x periodic: d_t = lap(d) + 2 U d. Released 0.5.2
(c1270223), all with no message and base_residual="accept": U = 5 (1 - y^2) + a spike of width 1e-3
between the nodes gave the exponent 5.33 for 33.58 from floquet and optimal_gain, and the resolvent
gain 0.279 for 0.304 (N = 64, k = 1); U = 5 (1 + cos 4x), taken for the constant 10 on the 4 points the
library chose along x, gave s = 16.53 for 9.78. With every default, the travelling wave 3 cos(x - 2 pi t)
gave G = 1.876 and 3 sin(x - 2 pi t), the same flow shifted, 0.424, and the cell
5 (1 - y^2)(1 + sin 2x sin 2z cos 2 pi t) the gain 2.377 of the parabola. Now the first is warned, the others refused.

Oracle: finite differences of d_yy + 2 U (2e5 points); the leading eigenvalue of the Fourier matrix of
d_xx + 2 U on the family k + 4 Z. Control: the smooth and the constant base are right and silent.
"""
import importlib.util
import warnings

import numpy as np
from _acceptance import check, passed, start
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh_tridiagonal

start(1175, "a base state is judged between the nodes")
import conatus as cn  # noqa: E402
from conatus.errors import ConatusError, UnderResolvedWarning  # noqa: E402


def smooth(y):
    return 5 * (1 - y * y)


def spiked(y):
    return smooth(y) + 5 / 1e-3 / np.sqrt(np.pi) * np.exp(-((y - 0.0523) / 1e-3) ** 2)


def finite_differences(S, n=200000):
    """(leading s, resolvent gain at omega = 0) of d_yy - 1 + 2 S."""
    y, h = np.linspace(-1, 1, n + 1)[1:-1], 2 / n
    w = 1 - (S(y - h / 4) + S(y + h / 4) + 2 * S(y)) / 2
    e = eigh_tridiagonal(2 / h ** 2 + w, -np.ones(n - 2) / h ** 2, select="i", select_range=(0, 7))[0]
    return -e[0], 1 / np.abs(e).min()


def model():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), name="b")
    m.scalar("u")
    m.equations("dt(u) = lap(u) + u*u")
    m.at("walls", u=0)
    return m


def caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, any(issubclass(x.category, UnderResolvedWarning) and "input data" in str(x.message) for x in w)


def still(S):
    return lambda y: S(y)


def moved(S):
    return lambda y, t: S(y) + np.cos(2 * np.pi * t)


def modulated(f):
    return lambda y, t: smooth(y) * (1 + f(t))


def about(U, **kw):
    return model().linearize(about={"u": U}, base_residual="accept", **kw)


def travelling(wave):
    return model().linearize(about={"u": lambda x, y, t: 3 * wave(x - 2 * np.pi * t) + 0 * y}, period=1.0)


def run_all(S, s):
    """{path: (value, warned)} of the exponent, the gain as a rate and the resolvent gain."""
    steady, moving = about(still(S)), about(moved(S), period=1.0)
    one = dict(k=1.0, fields=("u",))
    fl, a = caught(lambda: moving.floquet(64, method="hill", Nh=8, targets=[s], n_modes=1, tol=1e-10, **one))
    g, b = caught(lambda: steady.optimal_gain(64, t0=0.0, T=0.1, steps=100, scheme="RK443", **one))
    out = {"floquet": (float(np.real(fl.leading)), a), "optimal_gain": (float(np.log(g.G)) / 0.2, b)}
    if importlib.util.find_spec("conatus.nonmodal.resolvent") is not None:       # not in the published package
        r, c = caught(lambda: steady.resolvent(64, omega=0.0, convention="exp(-i omega t)", n_modes=1, **one))
        out["resolvent"] = (float(np.ravel(r.gains)[0]), c)
    return out


for S, narrow in ((smooth, False), (spiked, True)):
    s, gain = finite_differences(S)
    for path, (got, said) in run_all(S, s).items():
        exact = gain if path == "resolvent" else s
        wrong = abs(got - exact) > 1e-3 * abs(exact)
        check(said == narrow, f"{path}: {got:.4g} for {exact:.4g}, warned: {said}")
        check(narrow or not wrong, f"{path}: {got:.6g} for {exact:.6g} with a smooth base")

k = 1 + 4 * np.arange(-100, 101)
H = np.diag(10.0 - k ** 2) + 5 * (np.eye(201, k=1) + np.eye(201, k=-1))
exact = np.linalg.eigvalsh(H)[-1] - (np.pi / 2) ** 2
try:
    res = about(lambda x, y: 5 * (1 + np.cos(4 * x)) + 0 * y).eigenvalues(16, k=1.0)
    check(False, f"5 (1 + cos 4x): s = {res.values[res.order()[0]].real:.3f} for {exact:.3f}, no message")
except ConatusError as e:
    check("varies along x" in str(e), f"5 (1 + cos 4x): {str(e)[:200]}")
res = about(lambda x, y: 5 * (np.cos(x) ** 2 + np.sin(x) ** 2) + 0 * y).eigenvalues(16, k=1.0)
check(abs(res.values[res.order()[0]].real - (9 - (np.pi / 2) ** 2)) < 1e-8, "a base constant to rounding")
# a travelling wave couples the wavenumbers, whether it is written with a cosine or a sine
for name, wave in (("cos", np.cos), ("sin", np.sin)):
    lin = travelling(wave)
    try:
        G = lin.optimal_gain(12, k=0.0, t0=0.0, T=0.1, steps=20, scheme="RK222", fields=("u",)).G
        check(False, f"3 {name}(x - 2 pi t): G = {G:.4g}, no message")
    except ConatusError as e:
        check("varies along x" in str(e), f"3 {name}(x - 2 pi t): {str(e)[:200]}")
# a cell hidden at the nodes of both periodic directions
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1), z=cn.periodic(2 * np.pi)), name="cell")
m.scalar("u")
m.equations("dt(u) = lap(u) + u*u")
m.at("walls", u=0)
cell = m.linearize(about={"u": lambda x, y, z, t: 5 * (1 - y * y) * (
    1 + np.sin(2 * x) * np.sin(2 * z) * np.cos(2 * np.pi * t))}, period=1.0)
try:
    G = cell.optimal_gain(8, k=(1.0, 1.0), t0=0.0, T=0.1, steps=20, scheme="RK443", fields=("u",)).G
    check(False, f"cell sin 2x sin 2z: G = {G:.4g}, no message")
except ConatusError as e:
    check("varies along x, z" in str(e), f"cell sin 2x sin 2z: {str(e)[:200]}")
# a base tabulated at 64 phases (periodic cubic spline) is the flow itself, with no message
ts = np.arange(65) / 64
table = CubicSpline(ts, np.cos(2 * np.pi * np.r_[ts[:-1], 0]), bc_type="periodic")
got = {}
for name, wave in (("closed form", lambda t: np.cos(2 * np.pi * t)), ("table", lambda t: table(t % 1.0))):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got[name] = about(modulated(wave), period=1.0).floquet(
            32, k=1.0, method="hill", Nh=8, targets=[5.4], n_modes=1, tol=1e-10, fields=("u",)).leading.real
    check(not any(issubclass(x.category, UnderResolvedWarning) for x in w), f"{name}: warned")
check(abs(got["table"] - got["closed form"]) < 1e-8, f"table of 64 phases: {got}")
passed("spike warned on floquet, optimal_gain and resolvent; a base varying along x and a travelling wave refused, a table in time accepted")
