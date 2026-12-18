"""F966 (hunt 7I, round 7): ``sim.run(until=T)`` ends at T when a callback changes dt.

A callback calling ``sim.solver.set_dt`` (the CFL loop of Dedalus scripts) at iteration 10 of a
``run(until=1.0, callback=cb, every=1)`` started with dt = 0.01. Correct behaviour: with a new dt
that divides the time left (0.005, 0.02), the run ends at t = 1 with the state of t = 1; with one
that does not (0.0123), a typed refusal (``conatus.errors.ConatusError``) or an end at t = 1.
Oracle (closed form): the heat equation on a periodic x Chebyshev box,
T = cos x cos(pi z / 2) e^{-r1 t} + sin 2x sin(pi z) e^{-r2 t} / 2. Up to 0.5.0 the step count was
fixed at the start: halving dt ended the run at t = 0.55, doubling it at 1.90, 0.0123 at 1.207,
without a message. Code: ``conatus/model/run.py`` (``Simulation.run``, ``_run_chunked``) and
``conatus/timestep/run_checks.py`` (``steps_to``, ``check_landed``).
"""
import warnings

import numpy as np
from _acceptance import check, passed, refused, start

start(966, "run(until=T) ends at T when a callback changes dt")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
KAPPA = 0.1
R1, R2 = KAPPA * (1 + (np.pi / 2) ** 2), KAPPA * (4 + np.pi ** 2)


def exact(x, z, t):
    return (np.cos(x) * np.cos(np.pi * z / 2) * np.exp(-R1 * t)
            + 0.5 * np.sin(2 * x) * np.sin(np.pi * z) * np.exp(-R2 * t))


def heat():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="f966", kappa=KAPPA)
    m.scalar("T")
    m.equations("dt(T) - kappa*lap(T) = 0")
    m.at("walls", T=0)
    sim = m.simulate(N=(8, 16), scheme="RK443", dt=0.01)
    sim.initial(T=lambda x, z: exact(x, z, 0.0))
    return sim


lines = []
for new in (0.005, 0.02, 0.0123):
    sim = heat()

    def cb(s, new=new):
        if s.iteration == 10:
            s.solver.set_dt(new)

    no, _ = refused(sim.run, until=1.0, callback=cb, every=1)
    x, z = sim.coordinate("x")[:, None], sim.coordinate("z")[None, :]
    e = float(np.abs(sim.grid("T") - exact(x, z, 1.0)).max())
    print(f"  dt -> {new}: {'refused' if no else 'returned'}, t = {sim.t!r}, iteration "
          f"{sim.iteration}, error vs the state of t = 1: {e:.1e}")
    if no:
        check(new == 0.0123, f"dt -> {new} divides the time left (0.9) but the run was refused")
        lines.append(f"{new}: refused")
        continue
    check(abs(sim.t - 1.0) <= 1e-12, f"dt -> {new}: run(until=1.0) returned at t = {sim.t!r} "
                                     "without a message")
    check(e < 1e-6, f"dt -> {new}: t = 1 but the state differs from the one of t = 1 by {e:.1e}")
    lines.append(f"{new}: t = 1")
passed("; ".join(lines))
