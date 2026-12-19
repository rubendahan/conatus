"""F1021 (r052g): the start judged consistency on the scale of the largest unknown.

algebraic.start() took the 'algebraic unknowns computed at t0' path when the correction of the
unknowns with a time derivative was below 1e-10 of the largest of them ALL. A quench T0 = 1
(walls T = 0) beside a decoupled c held at S by its walls, in a model with one algebraic unknown
(psi'' + c = 0), passed as consistent once S >= 1e10: no InitialDataWarning, explain() silent, no
damped start; CNAB2 and RKGFY then had error 2.5e-3 at order 0.3 (1.8e-5 at order 2 for S <= 1e6),
SBDF2 the right numbers without the warning (probe r052g p1 on 0.5.1, job 173688). Fix: the rows
are judged again, each on its own scale, with psi filled and the other unknowns as given.
Oracle: the exact sine series of the heat equation; control: consistent data (T0 = cos(pi z/2)),
psi computed at t0 equal to its closed form S (1 - z^2) / 2, no warning.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1021, "start: every row judged on its own scale beside an algebraic unknown")
import conatus as cn  # noqa: E402
from conatus.errors import InitialDataWarning  # noqa: E402


def exact(z, t, n_max=4001):
    n = np.arange(1, n_max, 2)[:, None]
    return (4 / (n * np.pi) * (-1) ** ((n - 1) // 2) * np.cos(n * np.pi * z / 2)
            * np.exp(-(n * np.pi / 2) ** 2 * t)).sum(0)


def sim(S, T0, scheme, dt):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="quench", kappa=1.0)
    m.scalar("T")
    m.scalar("c")
    m.scalar("psi")
    m.equations("dt(T) - kappa*dz(dz(T)) = 0", "dt(c) - kappa*dz(dz(c)) = 0", "dz(dz(psi)) + c = 0")
    m.at("walls", T=0, c=S, psi=0)
    s = m.simulate(N=64, scheme=scheme, dt=dt)
    s.initial(T=T0, c=lambda z: S + 0 * z)
    return s


def run(S, scheme, dt, t_end=0.05):
    s = sim(S, lambda z: 1 + 0 * z, scheme, dt)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.run(steps=int(round(t_end / dt)))
    n = len([x for x in w if issubclass(x.category, InitialDataWarning)])
    z = np.ravel(s.coordinate("z"))
    inner = np.abs(z) < 0.9
    e = float(np.max(np.abs(np.ravel(np.real(np.asarray(s.grid("T")))) - exact(z, s.t))[inner]))
    return e, n, ("violates" in s.explain())


out = []
for scheme in ("CNAB2", "RKGFY", "SBDF2"):
    ref = None
    for S in (1.0, 1e10, 1e16):
        r = [run(S, scheme, dt) for dt in (1e-3, 5e-4)]
        e, o = r[1][0], float(np.log2(r[0][0] / r[1][0]))
        ref = e if ref is None else ref
        check(all(x[1] == 1 and x[2] for x in r), f"{scheme} S={S:.0e}: warnings {[x[1] for x in r]}, "
              f"explain violates {[x[2] for x in r]}")
        check(o > 1.8 and e <= 1.5 * ref, f"{scheme} S={S:.0e}: error {e:.2e} (S=1: {ref:.2e}), order {o:.2f}")
        out.append(f"{scheme} S={S:.0e} {e:.1e}/{o:.2f}")

from conatus.timestep import algebraic  # noqa: E402

for S in (1.0, 1e16):                               # control: consistent data, psi not given
    s = sim(S, lambda z: np.cos(np.pi * z / 2), "CNAB2", 1e-3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        algebraic.start(s.solver)
    z = np.ravel(s.coordinate("z"))
    d = float(np.max(np.abs(np.ravel(np.real(np.asarray(s.grid("psi")))) - S * (1 - z ** 2) / 2))) / S
    check(not [x for x in w if issubclass(x.category, InitialDataWarning)]
          and "computed at t0" in s.solver._start_note and d < 1e-10,
          f"control S={S:.0e}: warnings {len(w)}, note {s.solver._start_note[:60]!r}, psi rel. error {d:.1e}")
passed("quench beside c = S and psi: warned, damped, order 2 for every S (" + "; ".join(out)
       + "); consistent data: psi computed at t0, no warning")
