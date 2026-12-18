"""F939 (size-zero systems): the core's banded solver and IMEX integrator refuse a system of size zero.

Oracle: a size-1 system solved by hand (4 x = 2 gives 0.5, exact in binary). Size zero must raise a
ValueError when built and write nothing to the process's stdout (fd 1, read back here).
"""
import os
import sys
import tempfile

import numpy as np
from _acceptance import check, passed, start

start(939, "size-zero systems are refused by the core")
from conatus.runtime import _core as core  # noqa: E402

Z, E, D0 = np.zeros(1, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0)
builds = {"BorderedBandedD": lambda: core.BorderedBandedD(0, Z, E, D0, [])}
if hasattr(core, "ImexD"):
    builds["ImexD"] = lambda: core.ImexD(0, Z, E, D0, Z, E, D0, [], "RK222", 0.1)
for name, build in builds.items():
    out, saved = tempfile.TemporaryFile(), os.dup(1)
    sys.stdout.flush()
    os.dup2(out.fileno(), 1)
    try:
        try:
            build()
            raised = False
        except ValueError:
            raised = True
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
    out.seek(0)
    check(raised, f"{name} of size 0 was built")
    check(out.read() == b"", f"{name} of size 0 wrote to stdout")
s = core.BorderedBandedD(1, np.array([0, 1], dtype=np.int32), np.array([0], dtype=np.int32),
                         np.array([4.0]), [])
check(np.asarray(s.solve(np.array([[2.0]]))).ravel()[0] == 0.5, "control: size 1 does not give 0.5")
passed(f"{', '.join(builds)}: size zero refused; size 1 exact")
