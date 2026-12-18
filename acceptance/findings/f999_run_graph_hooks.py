"""F999 (GPU hunt of 0.5.0, G13): ``sim.solver.run_graph`` never skips what is attached to the steps.

A simulation with tracer particles, an output file and checkpoints advances 10 steps with
``sim.run``, then asks for 10 replayed steps with ``sim.solver.run_graph(10)``, then 10 or 20 more
with ``sim.run`` (30 in all). Correct behaviour, either of:
- a typed refusal (``conatus.errors.ConatusError``) that names the attached hooks and leaves t,
  the iteration and the state untouched (0.5.1), after which ``sim.run`` takes the 20 steps; or
- the replayed steps call the hooks (a later version).
Oracle (closed form): u = (1, 0) on a doubly periodic box is a steady Navier-Stokes solution, so a
tracer that starts at x0 is at x0 + t; the output holds one row every 5 steps from t = 0, and the
newest checkpoint is that of the last iteration. Up to 0.5.0 the graph steps advanced t with the
tracers left behind (0.1 here, 0.3 for 30 graph steps on an L40S) and no row or checkpoint, without
a message. The failure is shown on a CUDA device; on a CPU-only node ``run_graph`` was refused for
its backend only, and this script then checks that the refusal names the hooks. Code:
``conatus/timestep/integrator.py`` (``IVPSolver.run_graph``) and ``conatus/model/run.py``.
"""
import os

import numpy as np
from _acceptance import check, describe, is_refusal, need, passed, start

start(999, "run_graph refuses (or honours) outputs, particles and checkpoints")
import conatus as cn  # noqa: E402
from conatus.runtime import cuda  # noqa: E402

need("h5py")
backend = "cuda" if cuda.available() else "cpu"
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), name="uniform", nu=0.05)
m.velocity("u")
m.pressure("p")
m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
sim = m.simulate(N=(16, 16), scheme="RK443", dt=0.01, backend=backend)
sim.initial(u=lambda x, y: (1 + 0 * x * y, 0 * x * y))
X0 = np.array([[0.5, 1.0], [2.0, 3.0]])
pt = sim.particles(X0, path="tracers.h5", every=5, velocity="u", mode="w")
sim.output("fields.h5", tasks=["u"], every=5, mode="w")
sim.checkpoints("ck", every=10)

sim.run(steps=10)


def host(a):
    """A NumPy copy of a state (CuPy arrays come back from the device)."""
    return a.get() if hasattr(a, "get") else np.array(a, copy=True)


t, it, X = sim.t, sim.iteration, host(sim.solver.X)
try:
    sim.solver.run_graph(10)
    refusal = None
except Exception as exc:  # noqa: BLE001 -- classified below
    check(is_refusal(exc), f"crash instead of a refusal: {describe(exc)}")
    refusal = exc
if refusal is not None:
    msg = str(refusal)
    print(f"  {backend}: refused: {describe(refusal)}")
    missing = [h for h in ("sim.particles(", "sim.output(", "sim.checkpoints(") if h not in msg]
    check(not missing, f"{backend}: the refusal does not name the attached hooks {missing}: "
                       f"{describe(refusal)}")
    check("sim.run" in msg, f"the refusal does not point to sim.run: {describe(refusal)}")
    check(sim.t == t and sim.iteration == it and np.array_equal(host(sim.solver.X), X),
          f"refused but moved: t {t} -> {sim.t}, iteration {it} -> {sim.iteration}")
    sim.run(steps=20)
else:
    print(f"  {backend}: run_graph(10) accepted with hooks attached; checking that it honoured them")
    sim.run(steps=10)

check(sim.iteration == 30, f"iteration {sim.iteration}, expected 30")
pos = np.asarray(pt.positions(unwrapped=True))
err = float(np.abs(pos[:, 0] - X0[:, 0] - sim.t).max())
check(err < 1e-10, f"{backend}: tracer x - (x0 + t) = {err:.3e} at t = {sim.t:.2f} "
                   "(the replayed steps did not move the tracers)")
rows = np.asarray(cn.io.read("fields.h5").sim_time)
want = 0.05 * np.arange(7)
check(rows.shape == want.shape and np.allclose(rows, want, atol=1e-12),
      f"{backend}: output rows at t = {np.round(rows, 3).tolist()}, expected 0, 0.05, ..., 0.3")
last = cn.io.latest("ck")
check(last is not None and last.name == "checkpoint_000000030.h5",
      f"{backend}: newest checkpoint {last and last.name}, expected iteration 30 "
      f"(kept: {sorted(os.listdir('ck')) if os.path.isdir('ck') else []})")
passed(f"{backend}: " + ("refused, naming the hooks, nothing moved" if refusal is not None
                         else "hooks honoured by the replayed steps")
       + f"; tracer error {err:.1e}, 7 output rows, checkpoint 30")
