"""F913 (health map: reproduce): reproduce() no longer judges its own result alone.

reproduce() compared the recorded output with the new one through the same code that stores and
reloads outputs. It now also compares digests (dtype, shape, sha256 of the bytes) read straight
from the stored files. Oracle: the stored bytes read here with h5py and numpy.load, against values
computed here with NumPy. Fault injection: the comparison of loaded values forced to answer
"identical" while one stored bit differs; the report must still say DIFFERENT.
"""
import warnings
from pathlib import Path

import numpy as np
from _acceptance import check, passed, start

start(913, "reproduce() confirms bit-for-bit identity by a second comparison of the stored files")
import h5py  # noqa: E402

import conatus.runs as R  # noqa: E402
import conatus.runs.integrations as I  # noqa: E402


def produce(n: int, scale: float):
    x = np.linspace(0.0, 1.0, n)
    return {"y": np.sin(scale * x), "z": np.exp(1j * scale * x), "i": np.arange(n, dtype=np.int32),
            "s": np.float32(scale) / np.float32(3), "py": scale / 7}


root = Path("registry").resolve()        # the registry in the working directory (no CN_RUNS)
R.track("f913", root=root)(produce)(7, 1.5)
run = R.find(name="f913", root=root)[0]
with h5py.File(run.path / "data.h5", "r") as h5:
    g = h5["fields"]["y"]
    stored = g[sorted(g.keys(), key=int)[-1]][()]
check(stored.tobytes() == np.sin(1.5 * np.linspace(0, 1, 7)).tobytes(), "stored bytes differ from NumPy")
rep = run.reproduce(fn=produce)
check(rep.identical and rep.details["independent check"].count("identical") == 2,
      f"control: {rep.explain()}")
with h5py.File(run.path / "data.h5", "r+") as h5:
    g = h5["fields"]["y"]
    d = g[sorted(g.keys(), key=int)[-1]]
    a = d[()].copy()
    a.view(np.uint8)[2] ^= 1
    d[...] = a
real_same = I._same
I._same = lambda a, b: (True, 0.0)            # the first comparison made blind
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rep = run.reproduce(fn=produce, record=False)
finally:
    I._same = real_same
check(not rep.identical, "a changed stored bit was reported identical")
check("DIFFERENT in /y" in rep.details["independent check"], rep.details["independent check"])
check(any("disagree" in str(x.message) for x in w), "no warning that the comparisons disagree")
rep = run.reproduce(fn=produce, record=False)
check(not rep.identical and rep.max_abs_diff > 0, f"both comparisons: {rep.explain()}")
passed("identical confirmed from the files; a flipped stored bit reported by the digests alone")
