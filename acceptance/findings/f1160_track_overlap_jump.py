"""F1160 (review g53), silent wrong result (local method, no note): ParametricEVP.track over a large parameter step
converged to another branch while its bordered Newton contracted from the start, so the contraction rule of lot
g53 left the note empty. Orr-Sommerfeld Re = 1e4, N = 64, from 0.936352-0.063252i at alpha = 1: track(alpha=1.8)
gave 0.92962657-0.06689333i.

Oracle: a power series in y summed with 90 digits, no matrix (_orr_sommerfeld_series.py, even and odd modes apart): at alpha = 1.8 the two branches
end at 0.95252684556726-0.04671478485331i (even) and 0.97365960391160-0.02608695516606i (odd); the even one has an odd
neighbour, 0.95259014202129-0.04682962156414i, 1.3e-4 away. The reference of the first version, 0.95252581-0.04669294i,
was the eigenvalue at N = 64 itself, 2.2e-5 from the exact one with taus in T (7.1e-6 with taus in C^(2)): the mode needs N = 72
for 1e-6, hence N = 80 here (1e-10 with C^(2), 6e-10 with T).
Pass: a tracked value off its branch is warned (CorrectnessWarning) and noted; on the branch it agrees to 1e-6 without a warning."""
import warnings

import numpy as np
from _acceptance import check, passed, start
from _orr_sommerfeld_series import REFERENCES

start(1160, "ParametricEVP.track: a contracting branch jump is warned")
import conatus as cn  # noqa: E402

m = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="Orr-Sommerfeld", Re=1e4, alpha=1.0)
m.scalar("v")
m.given(U=lambda y: 1 - y**2)
m.eigenvalue("c", growth="imag")
m.define("L2(f) = dy(dy(f)) - alpha**2*f")
m.equations("L2(L2(v))/(1j*alpha*Re) - U*L2(v) + dy(dy(U))*v + c*L2(v) = 0")
m.at("walls", "v = 0", "dy(v) = 0")
P = m.parametric(N=80, over=("Re", "alpha"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    r = P.solve(Re=1e4, alpha=1.0)
vals = np.asarray(r.values)
for start_value, ref in ((0.936352 - 0.063252j, REFERENCES[1e4, 1.8, "even"]),
                         (0.964631 - 0.035167j, REFERENCES[1e4, 1.8, "odd, second branch"])):
    i = int(np.argmin(np.abs(vals - start_value)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tm = P.track(vals[i], r.vectors[:, i], Re=1e4, alpha=1.8)
    warned = any(issubclass(x.category, cn.errors.CorrectnessWarning) for x in w)
    d = abs(tm.sigma - ref)
    print(f"  {start_value:.6f}, alpha 1 -> 1.8: {tm.sigma:.8f}, branch {ref:.8f}, |d| {d:.1e}, warned {warned}, "
          f"note {tm.note[:90]!r}")
    if d > 1e-4:
        check(warned and "branch" in tm.note, f"{start_value:.6f}: another branch ({tm.sigma:.6f}), no warning")
    else:
        check(d < 1e-6 and not warned, f"{start_value:.6f}: on the branch but warned or off by {d:.1e}")
passed("track: the contracting jump to another branch is warned, the step along the branch is silent")
