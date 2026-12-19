"""F1025: polar and spherical plans had no resolution check.

Attribution: the Dedalus scripts in this file adapt passages of the official Dedalus 3.0.5 examples
(Dedalus, GPL-3.0, https://github.com/DedalusProject/dedalus), as test inputs only; not shipped.

solvers/spurious.py returned "spectral-tail test not available for this plan" for every polar and
spherical plan, and the time steppers' run-time tail check skipped them ("resolution check: not
available for this plan"), so an under-resolved eigenvalue or state came back without a word:

* F3, the rotating-shell onset EVP of the Dedalus examples (stress-free, E = 1e-5, Ra = 2.1029e7,
  Pr = 1, Ri/Ro = 0.35, m = 13, Nphi = 28, 10 modes near 963.765): at Nr = 32 the critical
  eigenvalue is 963.6778700 - 0.0279177i, a growth rate 7.4 times the converged one, returned
  without a warning. The converged value is 963.76946983 - 0.00375733i: Conatus at (Nr, Ntheta) =
  (96, 96), (96, 128) and (128, 96) agree to 1.5e-9 in the growth rate. At the script's own Ntheta = 64 the mode is 963.7720369 -
  0.0014426i at every Nr from 96 to 160, in Conatus and in Dedalus alike: the
  angular truncation leaves the growth rate 2.6 times too small. The new check warns there too
  (energy tail 3.2e-7 along l), and is silent at Ntheta = 96;
* F4, the disk libration IVP of the Dedalus examples at the official Ekman number (Nphi = 16,
  20 SBDF2 steps of dt = 1e-3) from the D0.1 harness initial condition u_r = 1e-3 (1 - r^2)
  cos(phi), which is not smooth at the origin: at Nr = 32 the velocity is 11 % off its Nr = 256
  value, again without a warning. From the smooth start u = 1e-3 (1 - r^2) e_x it is 0.44 % off
  at Nr = 32 (review d01_f3f4) and 2e-6 at Nr = 64.

Contract (same as the Cartesian checks): an EVP measures the energy tail of every mode along the
radial index and, in a spherical group holding several degrees, along l (mean-free, unknowns in
their own units); the mode reported first above UNRESOLVED_TAIL_TOL raises a ResolutionWarning and
fills unresolved_note. A time stepper measures the envelope tail of each unknown along |m|, r, l at
the finite-state check and at the end of each run; above RUN_TAIL_TOL one UnderResolvedWarning and
an explain() line. A tail is a necessary sign of convergence, not a proof.

Pass: F3 warns at (Nr, Ntheta) = (32, 64) and (64, 64) and is silent at (96, 96), where the critical
eigenvalue is the converged one to 1e-9 (growth rate to 1e-3); F4 warns at Nr = 32 from both starts
(11 % and 0.4 % off, measured here against Nr = 192 and Nr = 96) and is silent from the smooth
start at Nr = 64 (measured error below 1e-4).
"""
import os
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1025, "polar and spherical plans: resolution check of eigenvectors and time-stepper states")
import conatus.expert as C  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import ResolutionWarning, UnderResolvedWarning  # noqa: E402
from conatus.model.conditions import curved_wall_tensors  # noqa: E402
from conatus.solvers import eigenvalues  # noqa: E402
from conatus.tolerances import UNRESOLVED_TAIL_TOL  # noqa: E402

CONVERGED = 963.7694698265 - 0.0037573268j       # (Nr, Ntheta) = (96, 128), (128, 96): this lot
TARGET = 963.765


def shell_evp(Nr, Np=28, Nt=64, E=1e-5, Ra=2.1029e7, Pr=1.0, Ri=0.35, Ro=1.0, m=13):
    """The rotating-shell onset problem of the Dedalus example, first-order form, stress-free."""
    sc = C.SphericalCoordinates("phi", "theta", "r")
    r = sc["r"]
    br = C.ShellBasis(r, Nr, (Ri, Ro), dealias=1)
    th = C.SphereBasis(sc["theta"], Nt, dealias=1)
    D = C.Domain(sc, [C.ComplexFourier(sc["phi"], Np, (0, 2 * np.pi), dealias=1), th, br])
    om = C.Parameter("om", dtype=complex)
    u, p, T = (C.VectorField("u", D, dtype=complex), C.Field("p", D, dtype=complex),
               C.Field("T", D, dtype=complex))
    Dw = D.without(r)
    tu1, tu2 = C.VectorField("tau_u1", Dw, dtype=complex), C.VectorField("tau_u2", Dw, dtype=complex)
    tT1, tT2 = C.Field("tau_T1", Dw, dtype=complex), C.Field("tau_T2", Dw, dtype=complex)
    tp = C.Field("tau_p", C.Domain(sc, []), dtype=complex)
    rv, ez = C.VectorField("rvec", C.Domain(sc, [br])), C.VectorField("ez", C.Domain(sc, [th, br]))
    pt, k, _ = curved_wall_tensors("spherical")
    Pt, K = C.TensorField("Pt_wall", Dw, 2), C.TensorField("K_wall", Dw, 2)
    Lu1, LT1 = C.lift(tu1, br, -1, lam=1), C.lift(tT1, br, -1, lam=1)
    grad_u = C.grad(u) + C.outer(rv, Lu1)
    grad_T = C.grad(T) + rv * LT1
    pb = C.EVP([p, u, T, tu1, tu2, tT1, tT2, tp], eigenvalue=om)
    pb.add_equation((C.div(u) + C.dot(rv, Lu1) + tp, 0))
    pb.add_equation((-1j * om * u + (1 / E) * C.cross(ez, u) + C.grad(p) - Ra * T * rv
                     - C.div(grad_u) + C.lift(tu2, br, -1, lam=1), 0))
    pb.add_equation((Pr * (-1j * om * T) - C.dot(rv, u) - C.div(grad_T) + C.lift(tT2, br, -1, lam=1), 0))
    pb.add_equation((C.integ(p), 0))
    for R_, side in ((Ri, "left"), (Ro, "right")):
        pb.add_equation((C.interp(R_ * C.dot(Pt, C.diff(u, r)) + C.dot(K, u), r, side), 0))
    pb.add_equation((C.interp(T, r, "left"), 0))
    pb.add_equation((C.interp(T, r, "right"), 0))
    z = lambda P, Th, R: 0 * R + 0 * P * Th          # noqa: E731
    ncc = {rv: lambda P, Th, R: np.array([z(P, Th, R), z(P, Th, R), R + z(P, Th, R)]),
           ez: lambda P, Th, R: np.array([z(P, Th, R), -np.sin(Th) + z(P, Th, R),
                                          np.cos(Th) + z(P, Th, R)]),
           Pt: pt, K: k}
    plan = discretize(pb, ncc=ncc)
    g = next(gg for gg in plan.groups if gg.m == m)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = eigenvalues(plan, g, method="shift-invert", target=TARGET, n_modes=10)
    msgs = [str(x.message) for x in w if issubclass(x.category, ResolutionWarning)]
    i = int(np.argmin(np.abs(res.values - TARGET)))
    return res, msgs, i


for Nr, Nt in ((32, 64), (64, 64), (96, 96)):
    res, msgs, i = shell_evp(Nr, Nt=Nt)
    crit = complex(res.values[i])
    first = int(res.order()[0])
    g_err = abs(crit.imag / CONVERGED.imag - 1)
    where = f"F3 (Nr, Ntheta) = ({Nr}, {Nt})"
    check(res.tails is not None, f"{where}: no tail measured ({res.spurious_note}); critical {crit}")
    print(f"  {where}: critical {crit:.10f} (growth error {g_err:.1e}), tail {res.tails[i]:.1e}; "
          f"order()[0] = {res.values[first]:.10f}, tail {res.tails[first]:.1e}; warnings {len(msgs)}",
          flush=True)
    if Nt == 64:
        check(g_err > 0.5, f"{where}: the growth rate should be far off (error {g_err:.1e})")
        check(res.tails[i] > UNRESOLVED_TAIL_TOL and bool(msgs) and "under-resolved" in
              res.unresolved_note, f"{where}: unresolved critical mode not warned (tail "
              f"{res.tails[i]:.1e}, note {res.unresolved_note!r})")
    else:
        check(not msgs and not res.unresolved_note,
              f"{where}: resolved case warned: {msgs[:1]} {res.unresolved_note!r}")
        check(abs(crit - CONVERGED) < 1e-9 * abs(CONVERGED) and g_err < 1e-3,
              f"{where}: critical {crit} is not the converged {CONVERGED}")

LIBRATION = """import numpy as np
import dedalus.public as d3
from scipy.special import jv
Nphi, Nr = 16, NR
Ekman = 1 / 2 / 20**2
Ro = 40
dealias = 3/2
stop_sim_time = 0.02
timestepper = d3.SBDF2
timestep = 1e-3
dtype = np.float64
coords = d3.PolarCoordinates('phi', 'r')
dist = d3.Distributor(coords, dtype=dtype)
disk = d3.DiskBasis(coords, shape=(Nphi, Nr), radius=1, dealias=dealias, dtype=dtype)
edge = disk.edge
u = dist.VectorField(coords, name='u', bases=disk)
p = dist.Field(name='p', bases=disk)
tau_u = dist.VectorField(coords, name='tau_u', bases=edge)
tau_p = dist.Field(name='tau_p')
phi, r = dist.local_grids(disk)
nu = Ekman
lift = lambda A: d3.Lift(A, disk, -1)
u0_real = dist.VectorField(coords, bases=disk)
u0_imag = dist.VectorField(coords, bases=disk)
u0_real['g'][0] = Ro * np.real(jv(1, (1-1j)*r/np.sqrt(2*Ekman)) / jv(1, (1-1j)/np.sqrt(2*Ekman)))
u0_imag['g'][0] = Ro * np.imag(jv(1, (1-1j)*r/np.sqrt(2*Ekman)) / jv(1, (1-1j)/np.sqrt(2*Ekman)))
t = dist.Field()
u0 = np.cos(t) * u0_real - np.sin(t) * u0_imag
problem = d3.IVP([p, u, tau_u, tau_p], time=t, namespace=locals())
problem.add_equation("div(u) + tau_p = 0")
problem.add_equation("dt(u) - nu*lap(u) + grad(p) + lift(tau_u) = - u@grad(u0) - u0@grad(u)")
problem.add_equation("u(r=1) = 0")
problem.add_equation("integ(p) = 0")
solver = problem.build_solver(timestepper)
solver.stop_sim_time = stop_sim_time
INITIAL
while solver.proceed:
    solver.step(timestep)
"""
HARNESS = "u['g'][1] = 1e-3*(1 - r**2)*np.cos(phi)"
SMOOTH = "u['g'][0] = -1e-3*(1 - r**2)*np.sin(phi)\nu['g'][1] = 1e-3*(1 - r**2)*np.cos(phi)"


def libration(Nr, initial):
    from conatus.translate import from_dedalus
    path = os.path.abspath(f"libration_{Nr}.py")
    with open(path, "w") as fh:
        fh.write(LIBRATION.replace("NR", str(Nr)).replace("INITIAL", initial))
    tr = from_dedalus(path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = tr.ivp_solver(startup="lower_order", allow_incomplete=True)
        s.run(tr.steps())
    msgs = [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]
    return s, msgs


def u_at(s, radii):
    """Spin components u_-, u_+ of every stored m at fixed radii, each solution evaluated exactly
    in its own radial basis (DiskOps.point_row): solutions of different Nr at common points."""
    from conatus.discretize.polar_eval import spin_k
    c, ops = s.coeffs("u"), s.plan.space.ops
    out = np.zeros((c.shape[0], len(s.plan.space.ms), len(radii)), dtype=complex)
    for comp in range(c.shape[0]):
        for mi, m in enumerate(s.plan.space.ms):
            n = ops.size(int(m))
            k = int(m) + spin_k((comp,))
            for j, r0 in enumerate(radii):
                out[comp, mi, j] = ops.point_row(k, 0, 0, float(r0), 0, n) @ c[comp, mi, :n]
    return out


ladder, warned = {}, {}
for Nr, initial, tag in ((32, HARNESS, "harness"), (192, HARNESS, "harness"),
                         (32, SMOOTH, "smooth"), (64, SMOOTH, "smooth"), (96, SMOOTH, "smooth")):
    s, msgs = libration(Nr, initial)
    ex = s.explain()
    ladder[(tag, Nr)], warned[(tag, Nr)] = s, bool(msgs)
    from conatus.resolution import solution_tails
    worst = solution_tails(s.plan, {"u": s.coeffs("u")}).worst
    print(f"  F4 {tag} Nr = {Nr}: t = {s.t:.4f}, largest envelope tail of u {worst}; "
          f"UnderResolvedWarning {len(msgs)}: {msgs[0][:120] if msgs else ''}", flush=True)
    check("not available for this plan" not in ex, f"F4 {tag} Nr = {Nr}: explain() still says "
          "the check is not available")
    check(not msgs or "under-resolved at t =" in ex, f"F4 {tag} Nr = {Nr}: warned, explain() silent")

# the size of the error behind each verdict, at 60 radii (as D0.1), against the finest run
radii = np.concatenate([np.linspace(0.02, 0.9, 30), 1 - np.logspace(-3, -1, 30)[::-1]])
for tag, Nr, ref, loud in (("harness", 32, 192, True), ("smooth", 32, 96, True), ("smooth", 64, 96, False)):
    lo, hi = u_at(ladder[(tag, Nr)], radii), u_at(ladder[(tag, ref)], radii)
    err = float(np.abs(lo - hi).max() / np.abs(hi).max())
    print(f"  F4 {tag} Nr = {Nr} against Nr = {ref} at 60 radii: {err:.1e}; warned: {warned[(tag, Nr)]}",
          flush=True)
    if loud:
        check(warned[(tag, Nr)] and err > 1e-3, f"F4 {tag} Nr = {Nr}: error {err:.1e}, warned "
              f"{warned[(tag, Nr)]} (expected a warning on an error above 1e-3)")
    else:
        check(not warned[(tag, Nr)] and err < 1e-4, f"F4 {tag} Nr = {Nr}: error {err:.1e}, warned "
              f"{warned[(tag, Nr)]} (expected silence on an error below 1e-4)")
passed("F3 warned at (Nr, Ntheta) = (32, 64), (64, 64), silent at (96, 96) on the converged value; "
       "F4 warned at Nr = 32 (both starts), silent from the smooth start at Nr = 64")
