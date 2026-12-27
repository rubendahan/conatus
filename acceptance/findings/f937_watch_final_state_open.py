"""F937 (watch final state): with the watch left open, each run() stores the final state.

Before 0.5.1 only unwatch() stored the final sample: with the watch open, the last stored statistic
was that of an earlier, throttled time. Oracle: the simulation's own state read after each run
(max of the grid with NumPy, t and iteration); the stored records are parsed here from the spool.
"""
import json
import time
from pathlib import Path

import numpy as np
from _acceptance import check, passed, start

start(937, "a watched run() stores its final state with the watch open")
import conatus as cn  # noqa: E402

box = cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1.0, 1.0))
m = cn.Model(box, name="heat", kappa=0.1)
m.scalar("T")
m.equations("dt(T) - kappa*lap(T) = 0")
m.at("walls", T=0)
sim = m.simulate((16, 24), scheme="RK443", dt=1e-3)
sim.initial(T=lambda x, z: (1.5 + np.sin(x)) * np.cos(np.pi * z / 2))
spool = Path("spool").absolute()
sim.watch("f937", stats={"max T": lambda s: float(np.max(s.grid("T")))}, poll=1, every_s=30.0,
          scalars_every_s=30.0, spool=spool)


def stored():
    p = spool / "f937.jsonl"
    # complete lines only, as the telemetry reader does: the sink may be appending the last line
    text = p.read_text() if p.exists() else ""
    rows = [json.loads(x) for x in text[:text.rfind("\n") + 1].splitlines() if x.strip()]
    return [r for r in rows if r.get("kind") == "scalars" and "max T" in r]


for steps in (40, 25):
    sim.run(steps=steps)
    it, truth = int(sim.iteration), float(np.max(np.asarray(sim.grid("T"))))
    end, row = time.monotonic() + 20, None
    while row is None and time.monotonic() < end:
        row = next((r for r in stored() if r["iteration"] == it), None)
        time.sleep(0.05)
    check(row is not None, f"no statistic stored at iteration {it} with the watch open")
    check(abs(row["max T"] - truth) <= 1e-14 * abs(truth), f"stored {row['max T']} != {truth}")
sim.unwatch()
passed("final state of each run stored and equal to the simulation's")
