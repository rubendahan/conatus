"""F1060: ragged radial rows of the disk and the ball were never measured.

A disk row of wavenumber m holds N - |m|//2 radial coefficients and a ball row of degree l holds
N - l//2 (DiskOps.size, BallOps.size); the rest of the full coefficient array is zero padding. The
run-time resolution check (new in the 0.5.2 candidate) and conatus.resolution.solution_tails (0.5.0,
0.5.1) measured one window at the top of the full radial axis, which is padding for every row with
|m|//2 (disk) or l//2 (ball) at least ceil(0.1 N): such a row was never measured, whatever it held.

A pattern c0 = r^20 cos(20 phi) (1 - r^2) on the disk (r^16 sin^16(theta) cos(16 phi) (1 - r^2) on
the ball), resolved and regular, is wound up by the differential rotation u_phi = r^3 (kappa = 1e-5,
RK443, dt = 0.01): its radial wavenumber grows like 2 m r t, in that row only. Disk (Nphi, Nr) =
(64, 48) at t = 6: 57 % off its Nr = 160 value, no warning, explain() "none so far", solution_tails
worst tail 2e-15 "along phi". Ball (Nphi, L, Nr) = (48, 23, 40) at t = 4.5: 5.2e-2 off its Nr = 120
value, no warning. Fix: each row is measured over its own length (curvilinear_tails.ragged_tail).

Oracle: the same run at Nr = 160 (disk) / 120 (ball), compared at 60 radii with each run's own
radial point rows (same angular truncation). Pass: the unresolved runs warn (run time) and
solution_tails flags them along r; the resolved controls (disk Nr = 64 at t = 4, error 4e-8; ball
Nr = 56 at t = 3, error 1e-7) stay silent.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1060, "ragged radial rows of the disk and the ball: each row measured over its own length")
import conatus.expert as C  # noqa: E402
from conatus.discretize import discretize  # noqa: E402
from conatus.errors import UnderResolvedWarning  # noqa: E402
from conatus.resolution import SOLVE_TAIL_TOL, solution_tails  # noqa: E402

PC = C.PolarCoordinates("phi", "r")
SC = C.SphericalCoordinates("phi", "theta", "r")


def windup(N, geom, steps):
    """The wind-up run; returns (plan, solver, [run-time warning messages])."""
    if geom == "disk":
        phi, r = PC["phi"], PC["r"]
        br = C.DiskBasis(r, N, 1.0, dealias=3 / 2)
        D = C.Domain(PC, [C.RealFourier(phi, 64, (0, 2 * np.pi), dealias=3 / 2), br])
        U = C.VectorField("U", C.Domain(PC, [br]))
        ncc = {U: lambda P, Rr: np.array([Rr ** 3 + 0 * P, 0 * Rr + 0 * P])}
        f = lambda P, Rr: Rr ** 20 * np.cos(20 * P) * (1 - Rr ** 2)  # noqa: E731
    else:
        r = SC["r"]
        br = C.BallBasis(r, N, 1.0, dealias=3 / 2)
        bt = C.SphereBasis(SC["theta"], 24, dealias=3 / 2)
        D = C.Domain(SC, [C.RealFourier(SC["phi"], 48, (0, 2 * np.pi), dealias=3 / 2), bt, br])
        U = C.VectorField("U", C.Domain(SC, [bt, br]))
        ncc = {U: lambda P, T, Rr: np.array([Rr ** 3 * np.sin(T) + 0 * P, 0 * T * Rr + 0 * P,
                                             0 * T * Rr + 0 * P])}
        f = lambda P, T, Rr: (Rr * np.sin(T)) ** 16 * np.cos(16 * P) * (1 - Rr ** 2)  # noqa: E731
    c, tau = C.Field("c", D), C.Field("tau", D.without(r))
    pb = C.IVP([c, tau])
    pb.add_equation((C.dt(c) - 1e-5 * C.lap(c) + C.lift(tau, br, -1, lam=2), -C.dot(U, C.grad(c))))
    pb.add_equation((C.interp(c, r, "right"), 0))
    plan = discretize(pb, ncc=ncc)
    s = C.IVPSolver(plan, "RK443", 0.01)
    s.set_state({c: f})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s.run(steps)
    return plan, s, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


def profile(plan, s, radii, geom):
    """Values of the wound row (m = 20 on the disk; m = 16, every l on the ball) at the radii."""
    S, co = plan.space, s.coeffs("c")
    m = 20 if geom == "disk" else 16
    mi = list(S.ms).index(m)
    if geom == "disk":
        n = S.ops.size(m)
        return np.array([S.ops.point_row(m, 0, 0, float(x), 0, n) @ co[mi, :n] for x in radii])
    out = []
    for ell in range(m, S.L + 1):
        n = S.ops.size(ell)
        out.append([S.ops.point_row(ell, 0, float(x), 0, n) @ co[mi, ell, :n] for x in radii])
    return np.array(out)


results = []
for geom, lo, steps_lo, ref, resolved, steps_ok in (("disk", 48, 600, 160, 64, 400),
                                                     ("ball", 40, 450, 120, 56, 300)):
    radii = np.linspace(0.05, 0.99, 60)
    p_lo, s_lo, w_lo = windup(lo, geom, steps_lo)
    p_ref, s_ref, _ = windup(ref, geom, steps_lo)
    err = float(np.abs(profile(p_lo, s_lo, radii, geom) - profile(p_ref, s_ref, radii, geom)).max()
                / np.abs(profile(p_ref, s_ref, radii, geom)).max())
    worst = solution_tails(p_lo, {"c": s_lo.coeffs("c")}).worst
    print(f"  {geom} Nr = {lo}, t = {s_lo.t:g}: error {err:.1e} against Nr = {ref}; warnings "
          f"{[m[:110] for m in w_lo]}; solution_tails worst {worst}", flush=True)
    check(err > 1e-2, f"{geom} Nr = {lo}: error {err:.1e}, the case is not under-resolved")
    check(bool(w_lo) and "c along r" in w_lo[0], f"{geom} Nr = {lo}: error {err:.1e} without a "
          "run-time warning along r")
    check(worst is not None and "along r" in worst[0] and worst[1] > SOLVE_TAIL_TOL,
          f"{geom} Nr = {lo}: solution_tails worst {worst} (error {err:.1e})")
    p_ok, s_ok, w_ok = windup(resolved, geom, steps_ok)
    p_r2, s_r2, _ = windup(ref, geom, steps_ok)
    e_ok = float(np.abs(profile(p_ok, s_ok, radii, geom) - profile(p_r2, s_r2, radii, geom)).max()
                 / np.abs(profile(p_r2, s_r2, radii, geom)).max())
    print(f"  {geom} Nr = {resolved}, t = {s_ok.t:g}: error {e_ok:.1e}; warnings {len(w_ok)}",
          flush=True)
    check(e_ok < 1e-5 and not w_ok, f"{geom} Nr = {resolved}: error {e_ok:.1e}, warnings "
          f"{[m[:110] for m in w_ok]} (expected a resolved, silent control)")
    results.append(f"{geom} Nr {lo} err {err:.1e} warned, Nr {resolved} err {e_ok:.1e} silent")
passed("; ".join(results))
