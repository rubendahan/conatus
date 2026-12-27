"""F1100: the expert pipe EVP reported an infinite eigenvalue as the least
stable mode at N >= 40.

`problems.pipe_evp` + `discretize` + `eigenvalues` (the route of tutorial t08, which uses N = 32),
Re = 1000, (m, k) = (1, 1). At N = 40..80 `res.order()[0]` was 1e8..1e13 with a positive real part
(N = 48: 4.26e11 + 2.5e11i, residual 6e-15), counted finite; the warnings said "ill-conditioned"
and "under-resolved", not "infinite". The pencil has n - rank(M) Jordan blocks of size 2 at
infinity (the pressure is the multiplier of div u = 0, the tau of u = 0 at the wall): twice as many
infinite eigenvalues as the split counted. The second eigenvalue of a block, moved by rounding to
|beta| / |alpha| ~ sqrt(eps), was kept whenever QZ did not deflate it.
Fix: the number of size-2 blocks, d - rank(W^H L N) on the null spaces of M, is counted and that
many more pairs are removed (smallest |beta| / |alpha| first) when a gap of JORDAN_GAP separates
them from the other pairs, named in the log and in `infinite_ambiguous` (without the gap they are
kept and marked ambiguous).

Oracle: Meseguer & Trefethen (2003), J. Comput. Phys. 186, 178, Table 1 (centre mode, conjugated
for exp(s t)). Control: N = 24 and 32 unchanged; the native route at N = 48.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1100, "expert pipe EVP: no infinite eigenvalue reported as the least stable mode at large N")
import conatus as cn  # noqa: E402
from conatus.expert import discretize  # noqa: E402
from conatus.solvers.plan_evp import eigenvalues  # noqa: E402

MT_CENTRE = -0.0708640053 - 0.8467498288j
out = []
for N in (24, 32, 40, 48, 56, 64, 80):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cn.problems.pipe_evp(N=N, Re=1000.0, m=1, k=1.0)
        plan = discretize(r.problem, ncc=r.ncc)
        res = eigenvalues(plan, plan.group(1, 1.0))
    h = res.values[int(res.order()[0])]
    big = np.abs(res.values).max()
    print(f"  N = {N}: headline {h:.10f}, max |s| {big:.2e}, finite {res.values.size}, "
          f"infinite {res.n_infinite}", flush=True)
    check(abs(h - MT_CENTRE) < 1e-9, f"N = {N}: headline {h} is not the centre mode {MT_CENTRE}")
    check(big < 1e6, f"N = {N}: an eigenvalue of modulus {big:.2e} is returned as finite")
    out.append(f"N {N} ok")
lin = cn.problems.native.pipe_evp(k=1.0, Re=1000.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    nat = lin.eigenvalues((8, 48, 4), m=1, kz=1.0)
h = nat.values[int(nat.order()[0])]
check(abs(h - MT_CENTRE) < 1e-9, f"native N = 48: {h}")
passed("; ".join(out) + "; native N 48 ok")
