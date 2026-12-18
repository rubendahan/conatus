"""F894 (hunt 6B of 0.5.0, 2026-11-11, b08 sibling of B1): constant data on the axes whose
first coefficient is not the constant 1.
On a line (Hermite functions) or a half line (Laguerre functions) a constant is not representable:
the functions decay at infinity. In 0.5.0 a constant source was projected onto them and solved
without a word: u'' - u = -1 on the line gave 0.53 instead of the bounded solution 1, the half
line 1.4 % off 1 - exp(-x), "resolution: not judged". In an IVP the time-stepper wrote a constant
at the first coefficient, i.e. a Gaussian forcing on the line. On a compound interval the same
first-coefficient rule put the constant in the first piece only.
Contract: a constant along a Hermite or Laguerre axis is refused (DiscretizationError, as a
constant tau or gauge already was), in solve() and in the time-stepper; on a compound interval a
constant source in an IVP is T_0 in every piece. Oracles (closed forms): u'' - u = -3 exp(-2x),
u(0) = 0 on the half line gives exp(-x) - exp(-2x) (decaying control); dt(u) = u'' + 1 on
walls(0, 0.3, 1), u = 0 at the walls, tends to x (1 - x) / 2, reached to 1e-10 at t = 3.
"""
from _acceptance import check, is_refusal, passed, start
start(894, "constant data on Hermite, Laguerre and compound axes")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import DiscretizationError  # noqa: E402

warnings.simplefilter("ignore")


def refused(fn):
    try:
        fn()
    except DiscretizationError as e:
        return is_refusal(e) and "not representable" in str(e)
    return False


def line_lbvp(axis, rhs):
    def go():
        m = cn.Model(cn.Box(x=axis()), q=1.0)
        m.scalar("u")
        m.equations(f"dx(dx(u)) - u = {rhs}")
        if axis is not LINE:
            m.at("bottom", u=0)
        m.solve(48)
    return go


def line_ivp(axis, rhs):
    def go():
        m = cn.Model(cn.Box(x=axis()), q=1.0)
        m.scalar("u")
        m.equations(f"dt(u) - dx(dx(u)) + u = {rhs}")
        if axis is not LINE:
            m.at("bottom", u=0)
        sim = m.simulate(N=48, scheme="SBDF1", dt=1e-3)
        sim.run(steps=2)
    return go


def LINE():
    return cn.line(0, scale=1.0)


def HALF():
    return cn.half_line(0, scale=1.0)


for name, axis in (("line", LINE), ("half line", HALF)):
    for rhs in ("-1", "-q", "1 - u*u"):
        if rhs != "1 - u*u":
            check(refused(line_lbvp(axis, rhs)), f"{name}: u'' - u = {rhs} in solve() not refused")
        check(refused(line_ivp(axis, rhs.replace("-1", "1"))),
              f"{name}: IVP with the constant source '{rhs}' not refused")

# control: decaying data on the half line, solved as before
m = cn.Model(cn.Box(x=cn.half_line(0, scale=1.0)))
m.scalar("u")
m.given(f=lambda x: -3 * np.exp(-2 * x))
m.equations("dx(dx(u)) - u = f")
m.at("bottom", u=0)
s = m.solve(48)
x = np.asarray(s.coordinate("x")).ravel()
err = float(np.abs(np.asarray(s.grid("u")).ravel() - (np.exp(-x) - np.exp(-2 * x))).max())
check(err < 1e-9, f"control, half line with decaying data: error {err:.1e}")

# compound interval: a constant source in the IVP is the constant on every piece
for form in ("1", "q", "f"):
    m = cn.Model(cn.Box(x=cn.walls(0, 0.3, 1)), q=1.0)
    m.scalar("u")
    if form == "f":
        m.given(f=1.0)
    m.equations(f"dt(u) - dx(dx(u)) = {form}")
    m.at("walls", u=0)
    sim = m.simulate(N=((16, 16),), scheme="SBDF2", dt=1e-2)
    sim.run(steps=300)
    x = np.asarray(sim.coordinate("x")).ravel()
    u = np.asarray(sim.grid("u")).ravel()
    ex = x * (1 - x) / 2
    err = float(np.abs(u - ex).max() / np.abs(ex).max())
    check(err < 1e-8, f"compound walls(0, 0.3, 1), dt(u) = u'' + {form}: steady error {err:.1e}")
passed("constants refused on Hermite and Laguerre axes (solve and IVP); compound IVP constant "
       "on every piece; decaying control unchanged")
