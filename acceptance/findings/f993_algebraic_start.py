"""F993 (hunt 6G G2, 6D D1): unknowns without a time derivative at the start.

QG split dt(q) = J(psi, q), lap(psi) - F psi - q = 0 on the torus, started from q alone: psi is
computed from q at t0 (before: psi = 0 in F(X0), every scheme first order: RK443 4.95e-3,
2.48e-3, 1.24e-3). Oracle: the step-0 psi of an own FFT inversion of the Helmholtz operator, and
self-convergence against an RK443 run at dt = 1.25e-3 started with that psi given. An initial
state that violates a boundary condition (T0 = 1, T = 0 at the walls) is kept as given (r051c2;
r051c's dt-dependent projection cost the order, hunt 7A), the wall value is 0 after the first
step, and an InitialDataWarning says what is done (CNAB2: a first step of RK443 substeps).
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(993, "algebraic unknowns computed at t0; inconsistent start kept and warned")
import conatus as cn  # noqa: E402
from conatus.errors import InitialDataWarning  # noqa: E402

L, Fr = 2 * np.pi, 2.0


def psi0(X, Y):
    rng = np.random.default_rng(1)
    p = np.zeros_like(X)
    for kx in range(4):
        for ky in range(-3, 4):
            if kx == 0 and ky <= 0:
                continue
            p += rng.normal() / (kx * kx + ky * ky) * np.cos(kx * X + ky * Y + rng.uniform(0, 2 * np.pi))
    return 0.3 * p


def helm(P):
    k = np.fft.fftfreq(P.shape[0], 1.0 / P.shape[0])
    KX, KY = np.meshgrid(k, k, indexing="ij")
    return np.real(np.fft.ifft2(-(KX ** 2 + KY ** 2 + Fr) * np.fft.fft2(P)))


def run(scheme, dt, give, T=0.5):
    m = cn.Model(cn.Box(x=cn.periodic(L), y=cn.periodic(L)), name="QG", F=Fr)
    m.scalar("q")
    m.scalar("psi")
    m.equations("dt(q) = -dx(psi)*dy(q) + dy(psi)*dx(q)", "lap(psi) - F*psi - q = 0")
    s = m.simulate(N=(24, 24), scheme=scheme, dt=dt)
    X, Y = np.meshgrid(s.coordinate("x"), s.coordinate("y"), indexing="ij")
    P = psi0(X, Y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if give:
            s.initial(q=helm(P), psi=P, layout="ij")
        else:
            s.initial(q=helm(P), layout="ij")
        s.run(steps=1)
        if not give and dt == 1e-2:
            check(s.explain().find("computed at t0") >= 0, "explain() does not say psi was computed")
        s.run(until=T)
    return s.grid("q").copy()


qref = run("RK443", 1.25e-3, True)
res = {}
for sch, p in (("RK443", 2.7), ("RK222", 1.8), ("SBDF2", 1.8), ("MCNAB2", 1.8), ("RKSMR", 1.8)):
    e = [float(np.max(np.abs(run(sch, dt, False) - qref))) for dt in (1e-2, 5e-3)]
    o = float(np.log2(e[0] / e[1]))
    res[sch] = o
    check(o > p, f"{sch}, psi not given: errors {e}, order {o:.2f} (expected about {p + 0.2:.0f})")

m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="quench", kappa=0.5)
m.scalar("T")
m.equations("dt(T) - kappa*lap(T) = 0")
m.at("walls", T=0)
s = m.simulate(N=32, scheme="CNAB2", dt=1e-4)
s.initial(T=lambda x: 1 + 0 * x)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    s.run(steps=1)
ws = [x for x in w if issubclass(x.category, InitialDataWarning)]
check(len(ws) == 1 and "violates" in str(ws[0].message) and "kept as given, not projected" in str(ws[0].message)
      and "RK443 substeps" in str(ws[0].message), f"quench: warnings {[str(x.message)[:80] for x in w]}")
check(abs(float(np.real(s.evaluate("T(x=0)")))) < 1e-12, "quench: wall value after one step")
from conatus.timestep import algebraic  # noqa: E402

# the start alone (r051c2): the given state is kept, bit for bit (r051c projected it with the first
# step's operator, a layer of width sqrt(dt) that cost every scheme its order, hunt 7A)
for sch in ("CNAB2", "SBDF2", "RK443"):
    s = m.simulate(N=48, scheme=sch, dt=1e-2)
    s.initial(T=lambda x: 1 + 0 * x)
    X0 = s.solver.X.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        algebraic.start(s.solver)                # the start at t0 alone, no step
    check(s.solver.t == 0.0 and np.array_equal(s.solver.X, X0), f"{sch}: state at t0 kept as given")
    check(bool(s.solver.__dict__.get("_start_damp")) == (sch == "CNAB2"),
          f"{sch}: damped first step only for the undamped schemes")
passed("psi computed at t0: orders " + ", ".join(f"{k} {v:.2f}" for k, v in res.items())
       + "; quench kept as given, warned once, wall value 0 after one step")
