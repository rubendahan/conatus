"""F997 (GPT numerical review of 0.5.0, GL2): a restarted FlowMap and its derivatives use one schedule.

A checkpoint restart that discards the multistep history (allowed change of a parameter in the
explicit right-hand side) sets the solver's history origin to the restart iteration. FlowMap ran
its map from iteration 0 without resetting that origin, so every step of the map ran the RK443
start-up while jvp and vjp (their own schedule) ran it only on the first steps: on u' = -u, five
SBDF3 steps at dt = 0.5 gave map 0.0820 and jvp = vjp = 0.0881 (derivative error 7.4 %), with
explain() claiming an exact discrete tangent.

Oracle (independent of Conatus): the RK443 stability factor R(h) on y' = -y from eliminating its
four implicit stages, R(h) = -8 (h^3 - 6h - 6) / (3 (h + 2)^4), two half steps per start-up step,
then the BDF3 recurrence; and a central finite difference of the map itself. Every Fourier mode
solves the same scalar equation, so the map, its jvp and its vjp are the same scalar multiple.
Control: a fresh solver (no restart). Siblings: SBDF1-4, CNAB1, CNAB2, MCNAB2, CNLF2 must have
map = jvp = vjp = FD and map(restarted) = map(fresh); restore=True must put back the history
origin of the restart.
"""
import tempfile
import warnings
from pathlib import Path

import numpy as np
from _acceptance import check, passed, start

start(997, "restarted FlowMap: map, jvp and vjp use the same start-up")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")


def R(h):
    return -8 * (h ** 3 - 6 * h - 6) / (3 * (h + 2) ** 4)


def sbdf3_reference(dt, steps):
    r = R(dt / 2) ** 2
    y = [1.0, r, r * r]
    for _ in range(2, steps):
        y.append((3 * y[-1] - 1.5 * y[-2] + y[-3] / 3) / (11 / 6 + dt))
    return y[-1]


def simulation(a, scheme="SBDF3"):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), a=a)
    m.scalar("u")
    m.equations("dt(u) + u = explicit(a*u)")
    return m.simulate(N=8, scheme=scheme, dt=0.5, startup="rk443", startup_substeps=2)


def factors(sim, x):
    fm = sim.flowmap(2.5)
    i = int(np.argmax(np.abs(x)))
    val = fm(x)[i] / x[i]
    jvp = fm.jvp(x, x)[i] / x[i]
    vjp = fm.vjp(x, x)[i] / x[i]
    h = 1e-4
    fd = ((fm((1 + h) * x) - fm((1 - h) * x)) / (2 * h))[i] / x[i]
    return float(val), float(jvp), float(vjp), float(fd), fm


def restarted(tmp, scheme):
    old = simulation(0.1, scheme)
    old.initial(u=1.0).run(steps=10)
    path = old.save(Path(tmp) / f"state_{scheme}.npz")
    sim = simulation(0.0, scheme)
    sim.restart(path, allow=("a",))
    return sim


expected = sbdf3_reference(0.5, 5)
rows = []
with tempfile.TemporaryDirectory() as tmp:
    sim = restarted(tmp, "SBDF3")
    origin = sim.solver._history_origin
    check(origin == 10, f"the restart discarded the history at iteration 10 (origin {origin})")
    x = np.array(sim.solver.X, copy=True)
    val, jvp, vjp, fd, fm = factors(sim, x)
    check(abs(val - expected) < 2e-14, f"SBDF3 restarted map {val:.15f} = oracle {expected:.15f}")
    check(abs(jvp - val) < 2e-14 and abs(vjp - val) < 2e-14,
          f"SBDF3 restarted jvp {jvp:.15f} vjp {vjp:.15f} = map")
    check(abs(fd - val) < 1e-9, f"SBDF3 restarted FD {fd:.15f} = map")
    check(sim.solver._history_origin == origin and sim.solver.iteration == 10,
          f"restore=True put back the history origin ({sim.solver._history_origin}) and iteration")
    fresh = simulation(0.0)
    fresh.initial(u=1.0)
    fval = factors(fresh, x)[0]
    check(abs(fval - expected) < 2e-14, f"SBDF3 fresh control map {fval:.15f}")
    rows.append(f"SBDF3 {val:.12f}")
    for scheme in ("SBDF1", "SBDF2", "SBDF4", "CNAB1", "CNAB2", "MCNAB2", "CNLF2"):
        sim = restarted(tmp, scheme)
        x = np.array(sim.solver.X, copy=True)
        val, jvp, vjp, fd, _ = factors(sim, x)
        fresh = simulation(0.0, scheme)
        fresh.initial(u=1.0)
        fval = factors(fresh, x)[0]
        rel = abs(jvp - fd) / abs(fd)
        check(abs(val - fval) < 1e-14 * max(1.0, abs(fval)),
              f"{scheme}: restarted map {val:.15f} = fresh map {fval:.15f}")
        check(abs(jvp - val) < 1e-13 and abs(vjp - val) < 1e-13 and rel < 1e-8,
              f"{scheme}: map {val:.15f} jvp {jvp:.15f} vjp {vjp:.15f} FD rel {rel:.2e}")
        rows.append(f"{scheme} {val:.12f}")
passed("map = jvp = vjp = FD after a restart; " + ", ".join(rows))
