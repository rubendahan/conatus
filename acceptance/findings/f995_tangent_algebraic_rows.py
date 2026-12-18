"""F995 (hunt 6G G3): the tangent map of a stable state is contracting with every scheme.

Rayleigh-Benard conduction at Ra = 1000 (below 1707.76): every perturbation decays; the leading
rate of the linear operator is -6.0389 at k = pi (eigenvalue problem, the oracle). Power
iteration of fm.jvp over T = 0.1 must give that rate with RK443, RKSMR, MCNAB2 and SBDF2, and
sim.lyapunov with RK443 and RKSMR negative exponents. Under the trapezoidal schemes (CNAB2,
CNLF2, RKGFY) the step map itself has an undamped mode in the tau unknown tau_u2, tied to the
divergence equation (before: also in p and the other taus, removed by the multipliers' step
mean): the dominant multiplier is 1 with no weight in u, p, T; explain() of the map says so and
sim.lyapunov refuses these schemes on this problem (before: RKGFY exponents +0.024, +0.027,
earlier +1.96: false neutrality or chaos of a stable state).
"""
import warnings

import numpy as np
from _acceptance import check, describe, is_refusal, passed, start

start(995, "tangent and Lyapunov of a stable state, every scheme")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")


def make(scheme):
    m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=1000.0, Pr=1.0)
    s = m.simulate(N=(16, 16), scheme=scheme, dt=2e-3)
    s.initial(T=lambda x, z: -z + 0 * x)
    return s


rates, conf = {}, {}
for sch in ("RK443", "RKSMR", "MCNAB2", "SBDF2", "RKGFY", "CNAB2", "CNLF2"):
    s = make(sch)
    X0 = np.array(s.solver.X, copy=True)
    v = np.random.default_rng(0).normal(size=X0.shape)
    v /= np.linalg.norm(v)
    fm = s.flowmap(0.1)
    for _ in range(30):
        w = np.asarray(fm.jvp(X0, v))
        n = np.linalg.norm(w)
        v = w / n
    rates[sch] = float(np.log(n) / 0.1)
    if sch in ("RKGFY", "CNAB2", "CNLF2"):
        host = getattr(s.solver.system, "host", s.solver.system)
        cols = np.asarray(host.cols_obj)
        names = [x.name for x in host.variables]
        phys = max(float(np.linalg.norm(v[cols == names.index(nm)])) for nm in ("u", "p", "T"))
        conf[sch] = phys
        check(abs(n - 1) < 1e-6 and phys < 1e-9,
              f"{sch}: neutral mode {n:.8f} confined to the taus (weight in u, p, T {phys:.1e})")
        check("undamped mode" in s.flowmap(0.1).explain(), f"{sch}: explain() of the map names the mode")
    else:
        check(abs(rates[sch] + 6.0389) < 0.02, f"{sch}: leading rate {rates[sch]:+.4f} (oracle -6.0389)")
exps = {}
for sch in ("RK443", "RKSMR"):
    res = make(sch).lyapunov(2, transient=0.02, align=0.2, T=1.0, reortho_every=10,
                             inner="euclidean", n_blocks=5, seed=0)
    exps[sch] = np.asarray(res.exponents)
    check(np.all(exps[sch] < -1), f"{sch} Lyapunov exponents {exps[sch]} of a stable state")
try:
    make("RKGFY").lyapunov(2, transient=0.02, align=0.2, T=1.0, reortho_every=10,
                           inner="euclidean", n_blocks=5, seed=0)
    check(False, "RKGFY Lyapunov on a problem with the undamped tau mode was not refused")
except Exception as exc:  # noqa: BLE001 -- the refusal is checked by its message
    check(is_refusal(exc) and "undamped mode" in str(exc), f"RKGFY Lyapunov: {describe(exc)}")
passed("rates " + ", ".join(f"{k} {v:+.3f}" for k, v in rates.items())
       + "; neutral tau mode confined (" + ", ".join(f"{k} {v:.0e}" for k, v in conf.items())
       + "); exponents " + ", ".join(f"{k} {np.round(v, 2)}" for k, v in exps.items())
       + "; RKGFY Lyapunov refused")
