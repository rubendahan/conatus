"""F1350: an adaptive run continued from a checkpoint lost its time step.

EmbeddedError(adapt=True) leaves out an unknown that is exactly zero at the start of a run and stays at
rounding, such as the constant of the pressure gauge (tau_p). A controller made during a run, after a
restart, found it at 1e-13 and held that rounding to tol, which no dt can do: dt fell by orders of
magnitude, then its accuracy, of order 1, was given to the whole step and the velocity was no longer
controlled. Now an unknown that is zero to the rounding of the step, measured, does not set dt. Oracle:
the uninterrupted run, whose steps the restarted one must take. From t = 0 too: a perturbation of 1e-8
(the layer of the start was taken for rounding, and that accuracy kept), temperatures around 300 with
the four schemes, temperatures in units of 1e9; oracles: constant small steps, and the steps of the
plain run. Control: a gauge constant that moves (the source amp cos(20 t) in div(u)) is still judged.
"""
import tempfile
import warnings
from pathlib import Path

import numpy as np
from _acceptance import check, passed, start

start(1350, "EmbeddedError: a restarted adaptive run takes the steps of the uninterrupted one")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402

warnings.simplefilter("ignore")


def convection(dt, scheme="RK443", off=0.0, unit=1.0):
    m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), name="convection", Ra=1e5, off=off,
                 U=unit)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) = Ra*(T - off)/U*ez - u@grad(u)", "div(u) = 0",
                "dt(T) - lap(T) = -u@grad(T)")
    m.at("bottom", u=0, T=off + 0.5*unit)
    m.at("top", u=0, T=off - 0.5*unit)
    return m.simulate((24, 20), scheme=scheme, dt=dt)


def begin(amp=1e-2, scheme="RK443", off=0.0, unit=1.0):
    s = convection(1e-4, scheme, off, unit)
    s.initial(T=lambda x, z: off + unit * (-z + amp * np.cos(np.pi * x) * np.cos(np.pi * z)))
    return s


def error(s, off=0.0, **kw):
    """Largest error of u and T over their variation, against constant steps in blocks that double, around
    0 (the same equations as around ``off``, without the rounding of it)."""
    q, t = begin(**kw), s.solver.t
    for k in range(6, 0, -1):
        q.solver.set_dt((t * 2.0 ** (1 - k) - q.solver.t) / 100)
        q.run(steps=100)
    f = [(np.asarray(s.grid(n)) - off * (n == "T"), np.asarray(q.grid(n))) for n in ("u", "T")]
    return max(np.abs(a - b).max() / np.ptp(b) for a, b in f)


def steps(e, n):
    out = []
    for _ in range(n):
        e.step()
        out.append(e.solver.dt)
    return np.array(out)


def control(s):
    return EmbeddedError(s.solver, adapt=True, tol=1e-6, safety=0.9)


s = begin()
e = control(s)
steps(e, 60)
with tempfile.TemporaryDirectory() as d:
    s.save(Path(d) / "c.npz")
    r = convection(s.solver.dt)
    r.restart(Path(d) / "c.npz")
a, b = steps(e, 20), steps(control(r), 20)
check(np.all(np.abs(b - a) <= 1e-3 * a),
      f"20 steps after the restart dt = {b[-1]:.2e}, {a[-1]:.2e} without the stop")

s = begin(amp=1e-8)
e = control(s)
while s.solver.t < 0.02:
    e.step()
err = error(s, amp=1e-8)
check(err < 1e-5, f"a perturbation of 1e-8 from t = 0: error {err:.1e} at t = 0.02")

for scheme in ("RK443", "RK222", "RKSMR", "RKGFY"):
    s = begin(scheme=scheme, off=300.0)
    steps(control(s), 80)
    err = error(s, scheme=scheme, off=300.0)
    check(err < 1e-4, f"{scheme} from t = 0 around 300: error {err:.1e} at t = {s.solver.t:.1e}")

s, r = begin(), begin(unit=1e9)
a9, b9 = steps(control(s), 60), steps(control(r), 60)
check(np.all(np.abs(b9 - a9) <= 1e-3 * a9), f"units of 1e9: dt {b9[-1]:.2e}, {a9[-1]:.2e} in units of 1")

m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), name="source")
m.velocity("u")
m.pressure("p")
m.equations("dt(u) + grad(p) - lap(u) = 0", "div(u) = 1e-9*cos(20*t)")
m.at("walls", u=0)
c = m.simulate((8, 16), scheme="RK443", dt=1e-3)
c.run(steps=5)
e = control(c)
steps(e, 5)
check("tau_p" not in getattr(e, "rounding", {}), "a gauge constant of 1e-9 that moves was taken for rounding")
passed(f"dt {b[-1]:.3e} after the restart, {a[-1]:.3e} without the stop")
