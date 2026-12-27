"""F1180: an offset hid the step error of a signal uniform in space, without a word.

EmbeddedError(adapt=True) judges the uniform part of a step's error against the unknown's mean. For
u_t - 0.1 u_xx = q cos t with u0 = 300 + a cos x, q = 1e-6 and tol = 1e-6 was thus held to 3e-4: with
a = 0 the signal q sin t came out wrong by 4 times its size in 14 steps, silent, on 0.5.0, 0.5.1 and
0.5.2 (with a = 1e-6 too on 0.5.0 and 0.5.1; 3e-4 of it on 0.5.2). Now a CorrectnessWarning says that
the spatial mean is not held to tol of its motion (the step is the same). Oracle: the closed form
q sin t. Control: the same signal without the offset is held to tol, silent. Limit: a loss within the
rounding of the offset (C = 300, q = 1e-9) is not warned; explain() lists it.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1180, "EmbeddedError: an offset does not hide the error of a uniform signal without a warning")
import conatus as cn  # noqa: E402
from conatus.expert import EmbeddedError  # noqa: E402


def run(C, q, a):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="ms", q=q)
    m.scalar("u")
    m.equations("dt(u) - 0.1*dx(dx(u)) = q*cos(t)")
    sim = m.simulate(N=16, scheme="RK443", dt=1e-3)
    sim.initial(u=lambda x: C + a * np.cos(x))
    e = EmbeddedError(sim.solver, adapt=True, tol=1e-6, safety=0.9)
    n = 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        while sim.solver.t < 10.0 - 1e-12 and n < 40000:
            e.step()
            n += 1
    err = abs(float(np.mean(np.asarray(sim.grid("u")))) - C - q * np.sin(sim.solver.t)) / q
    return n, err, [str(x.message) for x in w if "EmbeddedError" in str(x.message)], e.explain()


out = []
for C, q, a in ((0.0, 1e-6, 1e-6), (300.0, 1e-6, 0.0), (300.0, 1e-6, 1e-6), (300.0, 1e-3, 1e-6)):
    n, err, ws, _text = run(C, q, a)
    check(err < 1e-4 or len(ws) == 1,
          f"C = {C:g}, q = {q:g}, a = {a:g}: error {err:.1e} of the signal in {n} steps, silent")
    if C == 0.0:
        check(err < 1e-4 and not ws, f"control C = 0: error {err:.1e}, warnings {ws}")
    out.append(f"C {C:g} q {q:g}: {n} steps, {err:.0e}, {'warned' if ws else 'silent'}")
n, err, ws, text = run(300.0, 1e-9, 0.0)
check(err < 1e-4 or ws or "within the rounding of its offset" in text,
      f"C = 300, q = 1e-9: error {err:.1e} of the signal, neither warned nor listed by explain()")
out.append(f"C 300 q 1e-09: {err:.0e}, listed by explain()")
passed("; ".join(out))
