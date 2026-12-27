"""F1092 (hunt 9A R4), silent wrong result (local method, no note): ParametricEVP.track over a large
parameter step converged to another branch with an empty note. Orr-Sommerfeld Re = 1e4, N = 64, from the least
stable mode at alpha = 0.5: track(alpha=1.5) gave 0.36105-0.09307i.

Oracle: an independent clamped Orr-Sommerfeld discretisation (NumPy/SciPy, hunt 9A) followed in steps of 0.002
from the same mode: the branch ends at 0.25059281-0.03281320i (alpha 1.5), 0.22608901+0.00401932i (0.9),
0.12883339-0.05628333i (0.3). Pass: a tracked value off the branch is warned (CorrectnessWarning) and noted;
the steps that follow the branch agree to 1e-7 without a warning."""
import warnings

from _acceptance import check, passed, start

start(1092, "ParametricEVP.track: a branch jump is warned")
import conatus as cn  # noqa: E402

m = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="Orr-Sommerfeld", Re=1e4, alpha=1.0)
m.scalar("v")
m.given(U=lambda y: 1 - y**2)
m.eigenvalue("c", growth="imag")
m.define("L2(f) = dy(dy(f)) - alpha**2*f")
m.equations("L2(L2(v))/(1j*alpha*Re) - U*L2(v) + dy(dy(U))*v + c*L2(v) = 0")
m.at("walls", "v = 0", "dy(v) = 0")
P = m.parametric(N=64, over=("Re", "alpha"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mode = P.least_stable(Re=1e4, alpha=0.5)
for end, ref in ((1.5, 0.25059281 - 0.03281320j), (0.9, 0.22608901 + 0.00401932j), (0.3, 0.12883339 - 0.05628333j)):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tm = P.track(mode.sigma, mode.x, Re=1e4, alpha=end)
    warned = any(issubclass(x.category, cn.errors.CorrectnessWarning) for x in w)
    d = abs(tm.sigma - ref)
    print(f"  alpha 0.5 -> {end}: {tm.sigma:.8f}, branch {ref:.8f}, |d| {d:.1e}, warned {warned}, note {tm.note[:90]!r}")
    if d > 1e-6:
        check(warned and "branch" in tm.note, f"alpha 0.5 -> {end}: another branch ({tm.sigma:.6f}), no warning")
    else:
        check(not warned, f"alpha 0.5 -> {end}: on the branch but warned")
passed("track: the jump to another branch is warned, the steps along the branch are silent")
