"""F1341: a right problem was refused: a mapped channel whose walls carry the same wave (a metric term zero up to
rounding was called under-resolved).

Oracle: the slowest decay of the flat channel, which a wave of 0.05 moves by a few per cent at most.
"""
import warnings

from _acceptance import check, passed, start

start(1341, "parallel wavy walls")
import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")


m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi),
                          z=cn.between(bottom=lambda x: 0.05 * np.cos(x), top=lambda x: 2 + 0.05 * np.cos(x))))
m.scalar("q")
m.equations("dt(q) - lap(q) = 0")
m.at("bottom", q=0)
m.at("top", q=0)
try:
    s = m.simulate((16, 24), scheme="RK222", dt=1e-3)
except Exception as e:  # noqa: BLE001 -- the refusal is the finding
    check(False, f"{type(e).__name__}: {str(e)[:120]}")
s.initial(q=lambda x, z: np.sin(np.pi * (z - 0.05 * np.cos(x)) / 2))
s.run(steps=100)
top = float(np.abs(np.asarray(s.grid("q"))).max())
check(0.7 < top < 0.85, f"largest value {top} at t = 0.1")          # flat channel: exp(-(pi/2)^2 0.1) = 0.781
passed(f"mapped channel built and stepped; largest value {top:.3f} at t = 0.1")
