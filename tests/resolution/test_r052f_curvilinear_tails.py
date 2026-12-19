"""Resolution check of polar and spherical plans (findings F3/F4).

Before an eigenvalue or a time-stepper state on a disk, annulus, shell or ball came back with
no resolution check ("spectral-tail test not available for this plan"): the official rotating-shell
onset EVP at Nr = 32 returned a growth rate 18 times off, the disk libration IVP at Nr = 32 a
velocity 11 % off, without a word (packaging/acceptance/findings/f1025_curvilinear_tails.py).

Oracles independent of Conatus: Dirichlet Laplacian eigenvalues of the disk, j_{m,k}^2 (zeros of
J_m, scipy.special.jn_zeros; Abramowitz & Stegun Table 9.5); of the shell at l = 0,
(k pi / (Ro - Ri))^2 with eigenfunction sin(k pi (r - Ri) / (Ro - Ri)) / r (closed form); heat
decay exp(-j^2 t) J_0(j r) on the disk (scipy.special.j0); a spherical cap exp(-(theta/w)^2) on S2
compared with its own values on the grid (NumPy).
"""
import warnings

import numpy as np
import pytest
from scipy.special import j0, jn_zeros

import conatus.expert as C
from conatus.discretize import discretize
from conatus.errors import ResolutionWarning, UnderResolvedWarning
from conatus.tolerances import UNRESOLVED_TAIL_TOL

PC = C.PolarCoordinates("phi", "r")
PHI, R = PC["phi"], PC["r"]


def _caught(fn, cls):
    """(result, [messages of warnings of class cls]) of fn()."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in w if issubclass(x.category, cls)]


# ------------------------------------------------------------------------------------ EVP, disk

def _disk_plan(N, scale=None):
    bp = C.ComplexFourier(PHI, 4, (0, 2 * np.pi), dealias=1)
    br = C.DiskBasis(R, N, 1.0, dealias=1)
    D = C.Domain(PC, [bp, br])
    u, t1 = C.Field("u", D, dtype=complex), C.Field("t1", D.without(R), dtype=complex)
    lam = C.Parameter("lam")
    vs = [u, t1]
    if scale is not None:                     # a spectator v = scale lap(u) (D7: units)
        v = C.Field("v", D, dtype=complex)
        vs.append(v)
    pb = C.EVP(vs, eigenvalue=lam)
    pb.add_equation((C.lap(u) + lam * u + C.lift(t1, br, -1, lam=2), 0))
    pb.add_equation((C.interp(u, R, "right"), 0))
    if scale is not None:
        pb.add_equation((v - scale * C.lap(u), 0))
    return discretize(pb)


def _disk_mode(N, k, scale=None):
    plan = _disk_plan(N, scale)
    target = jn_zeros(0, k)[-1] ** 2
    res, msgs = _caught(lambda: C.eigenvalues(plan, plan.group(0), method="shift-invert",
                                              target=target, n_modes=1), ResolutionWarning)
    return res, msgs, abs(res.values[0] / target - 1)


def test_disk_unresolved_selected_mode_warns():
    res, msgs, err = _disk_mode(12, 10)
    assert err > 1e-4                         # the 10th Bessel mode at N = 12: not converged
    assert res.tails is not None and res.tails[0] > UNRESOLVED_TAIL_TOL
    assert msgs and "under-resolved" in msgs[0] and "radial" in msgs[0]
    assert "under-resolved" in res.unresolved_note and "radial" in res.spurious_note


def test_disk_resolved_selected_mode_is_silent():
    for N, k in ((64, 10), (12, 1)):          # same mode resolved; the first mode at N = 12
        res, msgs, err = _disk_mode(N, k)
        assert err < 1e-10, (N, k, err)
        assert res.tails[0] < UNRESOLVED_TAIL_TOL and not msgs and not res.unresolved_note


def test_disk_tails_do_not_depend_on_units():
    """D7: a spectator unknown v = c lap(u) (a larger tail than u's) is judged in its own units:
    c = 1e-12 .. 1e12 gives the same tail (in raw units v at c = 1e-12 fell below
    SPURIOUS_SIGNIFICANT and its tail was dropped)."""
    ref = _disk_mode(16, 6, scale=1.0)[0].tails[0]
    assert ref > _disk_mode(16, 6)[0].tails[0]          # v's tail is the one measured
    for c in (1e-12, 1e12):
        t = _disk_mode(16, 6, scale=c)[0].tails[0]
        assert t == pytest.approx(ref, rel=1e-6), (c, t, ref)


def test_disk_dense_spectrum_flags_the_unresolved_top_and_keeps_the_low_modes():
    plan = _disk_plan(24)
    res = C.eigenvalues(plan, plan.group(0))
    exact = jn_zeros(0, 3) ** 2
    for e in exact:                           # the three lowest modes: resolved, not flagged
        i = int(np.argmin(np.abs(res.values - e)))
        assert abs(res.values[i] / e - 1) < 1e-10 and not res.spurious[i]
    assert res.spurious.any()                 # the top of the spectrum (tau / unresolved modes)


# ----------------------------------------------------------------------------------- EVP, shell

def _shell_mode(N, k, Ri=0.5, Ro=1.5):
    sc = C.SphericalCoordinates("phi", "theta", "r")
    r = sc["r"]
    br = C.ShellBasis(r, N, (Ri, Ro), dealias=1)
    D = C.Domain(sc, [C.ComplexFourier(sc["phi"], 4, (0, 2 * np.pi), dealias=1),
                      C.SphereBasis(sc["theta"], 3, dealias=1), br])
    u = C.Field("u", D, dtype=complex)
    t1, t2 = (C.Field(f"t{i}", D.without(r), dtype=complex) for i in (1, 2))
    lam = C.Parameter("lam")
    pb = C.EVP([u, t1, t2], eigenvalue=lam)
    pb.add_equation((C.lap(u) + lam * u + C.lift(t1, br, -1, lam=2) + C.lift(t2, br, -2, lam=2), 0))
    pb.add_equation((C.interp(u, r, "left"), 0))
    pb.add_equation((C.interp(u, r, "right"), 0))
    plan = discretize(pb)
    target = (k * np.pi / (Ro - Ri)) ** 2      # l = 0: sin(k pi (r - Ri) / (Ro - Ri)) / r
    res, msgs = _caught(lambda: C.eigenvalues(plan, plan.group(0, 0), method="shift-invert",
                                              target=target, n_modes=1), ResolutionWarning)
    return res, msgs, abs(res.values[0] / target - 1)


def test_shell_radial_check_warns_when_unresolved_and_not_when_resolved():
    res, msgs, err = _shell_mode(16, 12)
    assert err > 1e-4 and res.tails[0] > UNRESOLVED_TAIL_TOL and msgs
    res, msgs, err = _shell_mode(64, 12)
    assert err < 1e-10 and res.tails[0] < UNRESOLVED_TAIL_TOL and not msgs


# --------------------------------------------------------------------- mean-free energy ratio

def test_curvilinear_energy_ratio_is_mean_free():
    """A constant along the line (first coefficient) does not hide an unresolved variation;
    hand-computed ratio."""
    from conatus.discretize.curvilinear_tails import CurvilinearLayout
    from conatus.ir.tails import energy_tails
    lay = CurvilinearLayout([("u", np.arange(10)[None, :], [(0, 10)])])
    lay.mean_rows = [np.array([True])]
    v = np.zeros((10, 1))
    v[0], v[1], v[9] = 1e6, 1.0, 1e-2                    # mean 1e6, variation 1, top 1e-2
    t = float(energy_tails(lay, v)[0])
    assert t == pytest.approx(1e-4 / (1 + 1e-4), rel=1e-12)
    lay.mean_rows = [np.array([False])]                  # the mean counted: hidden (1e-16)
    assert float(energy_tails(lay, v)[0]) < 1e-15
    v[1], v[9] = 0.0, 0.0                                # a constant: nothing to judge
    v[5] = 1e-13
    lay.mean_rows = [np.array([True])]
    assert float(energy_tails(lay, v)[0]) == 0.0


# ------------------------------------------------------------------------------------ IVP, disk

def _disk_heat(N, k, steps=10, dt=2e-6):
    bp = C.RealFourier(PHI, 4, (0, 2 * np.pi), dealias=3 / 2)
    br = C.DiskBasis(R, N, 1.0, dealias=3 / 2)
    D = C.Domain(PC, [bp, br])
    u, t1 = C.Field("u", D), C.Field("t1", D.without(R))
    pb = C.IVP([u, t1])
    pb.add_equation((C.dt(u) - C.lap(u) + C.lift(t1, br, -1, lam=2), 0))
    pb.add_equation((C.interp(u, R, "right"), 0))
    plan = discretize(pb)
    j = jn_zeros(0, k)[-1]
    s = C.IVPSolver(plan, "RK443", dt)
    s.set_state({u: lambda P, Rr: j0(j * Rr) + 0 * P})
    _, msgs = _caught(lambda: s.run(steps), UnderResolvedWarning)
    P, Rr = np.meshgrid(*plan.space.grids(False), indexing="ij")
    err = np.abs(s.grid("u") - np.exp(-j * j * steps * dt) * j0(j * Rr)).max()
    return s, msgs, err


def test_disk_ivp_unresolved_state_warns_and_explain_says_it():
    """(N <= 20 radial coefficients: a window of two, not judged, as a Chebyshev axis.)"""
    s, msgs, err = _disk_heat(24, 15)          # J_0(46.3 r) on 24 radial coefficients
    assert err > 1e-3 and msgs and "along r" in msgs[0]
    assert "resolution check: under-resolved at t =" in s.explain()
    assert "not available for this plan" not in s.explain()


def test_disk_ivp_resolved_state_is_silent():
    s, msgs, err = _disk_heat(96, 15)
    assert err < 1e-6 and not msgs
    assert "(none so far)" in s.explain() and "not available for this plan" not in s.explain()


# ----------------------------------------------------------------------- IVP, S2 degree l

def _s2_cap(L, w=0.1):
    s2 = C.S2Coordinates("phi", "theta")
    D = C.Domain(s2, [C.RealFourier(s2["phi"], 4, (0, 2 * np.pi), dealias=3 / 2),
                      C.SphereBasis(s2["theta"], L, dealias=3 / 2)])
    u = C.Field("u", D)
    pb = C.IVP([u])
    pb.add_equation((C.dt(u) - 1e-6 * C.lap(u), 0))
    plan = discretize(pb)
    s = C.IVPSolver(plan, "RK443", 1e-3)
    f = lambda P, Th: np.exp(-(Th / w) ** 2) + 0 * P     # noqa: E731
    s.set_state({u: f})
    _, msgs = _caught(lambda: s.run(2), UnderResolvedWarning)
    P, Th = np.meshgrid(*plan.space.grids(False), indexing="ij")
    return msgs, np.abs(s.grid("u") - f(P, Th)).max()


def test_s2_ivp_degree_tail():
    """(A window of fewer than RUN_TAIL_MIN_MODES = 3 degrees, L < 21, is not judged: stated.)"""
    msgs, misfit = _s2_cap(24)                # a cap of width 0.1 on 24 degrees: not represented
    assert misfit > 1e-2 and msgs and "along theta" in msgs[0]
    msgs, misfit = _s2_cap(96)
    assert misfit < 1e-6 and not msgs
