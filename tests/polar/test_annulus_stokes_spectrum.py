"""Native annulus incompressible flow: no growing mode of the implicit operator.

Up to 0.5.0 the native recipe of ``cn.Annulus`` added to continuity the divergence tau
dot(rvec, lift(tau_2, lam=1)) (for the group m = 0). For no-slip Stokes, dt(u) - nu lap(u) + grad(p) = 0,
div(u) = 0, the generalised eigenvalues sigma of M dX/dt = -L X then had Re sigma > 0 in every
group m above about N_r / 4.5 (53.6 at (32, 32), 4.6e3 at (256, 64)): the run blew up without
any message (6e-5 -> 4e4 in 10 RK222 steps). Diffusion of a scalar was, and is, clean. Without
that tau every group m >= 1 matches the Stokes spectrum (the expert form below), m = 0 is
singular (at m = 0 the top continuity row is empty). The tau is now kept in the group m = 0
(k_z = 0) only, as its average over the Fourier coordinates. Checked at (256, 32) and (256, 64),
where the lam (1, 2) split still grew for m >= 26 and m >= 90.

Oracle (independent of Conatus): the Stokes operator is self-adjoint and negative, and for
u = curl(psi e_z), psi = f(r) e^{i m phi}, its eigenvalues solve sigma lap_m f = nu lap_m^2 f,
f = f' = 0 at both walls; solved here by Chebyshev collocation (Trefethen's cheb, the four
boundary rows replace rows 0, 1, N-1, N), converged to 1e-9 at N = 64 vs 96.
"""
import numpy as np
import pytest
import scipy.linalg as sla

import conatus as cn

RI, RO, NU = 0.5, 1.5, 1e-3


def _cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    return D - np.diag(D.sum(1)), x


def oracle_top(m, N=64):
    """Least-damped Stokes eigenvalue of group m (streamfunction, collocation)."""
    D, t = _cheb(N)
    h = (RO - RI) / 2
    r = RI + h * (t + 1)
    D1 = D / h
    Lm = D1 @ D1 + np.diag(1 / r) @ D1 - np.diag(m ** 2 / r ** 2)
    A, B = NU * Lm @ Lm, Lm.copy()
    eye = np.eye(N + 1)
    for row, bc in ((0, eye[0]), (N, eye[N]), (1, D1[0]), (N - 1, D1[N])):
        A[row], B[row] = bc, 0
    w = sla.eigvals(A, B)
    w = w[np.isfinite(w) & (np.abs(w) < 1e8)]          # the boundary rows: infinite eigenvalues
    return float(np.max(w.real))


def bessel_k1():
    """First root k of J1(k ri) Y1(k ro) - J1(k ro) Y1(k ri) = 0 (A&S 9.5.27): the slowest
    m = 0 (azimuthal velocity) Stokes mode decays at -nu k^2."""
    from scipy.optimize import brentq
    from scipy.special import j1, y1
    f = lambda k: j1(k * RI) * y1(k * RO) - j1(k * RO) * y1(k * RI)   # noqa: E731
    ks = np.linspace(0.5, 6, 2000)
    i = int(np.nonzero(np.sign(f(ks[:-1])) != np.sign(f(ks[1:])))[0][0])
    return brentq(f, ks[i], ks[i + 1], xtol=1e-14)


def native_stokes(N, wall=0):
    m = cn.Model(cn.Annulus(RI, RO), name="annulus Stokes", nu=NU)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("walls", u=wall)
    return m.simulate(N=N, scheme="RK222", dt=1e-2)


#: a mode grows when Re sigma exceeds this fraction of the operator scale ||L|| / ||M|| (the
#: free-slip rigid rotation is a zero mode computed at rounding: an absolute 1e-8 is not scale-free)
GROW_REL = 1e-12


def finite_eigs(L, M):
    """(finite eigenvalues of -L x = sigma M x, operator scale ||L||_F / ||M||_F). A pair is finite
    only when its eigenvector is not in the null space of M to rounding, ||M v|| > 100 n eps ||M|| ||v||:
    at thin gaps (ri / ro >= 0.9) the infinite eigenvalues of the singular M come out of QZ as
    finite values near 1e12 with either sign, and were counted as growing groups (review r051an_adv)."""
    L, M = np.asarray(L), np.asarray(M)
    w, V = sla.eig(-L, M)
    nM = np.linalg.norm(M)
    mv = np.linalg.norm(M @ V, axis=0) / (nM * np.linalg.norm(V, axis=0))
    keep = np.isfinite(w) & (mv > 100 * M.shape[0] * np.finfo(float).eps)
    return w[keep], float(np.linalg.norm(L) / nM)


def group_spectra(plan, ms=None, scales=None):
    """{m: finite eigenvalues of the group}; ``scales`` (a dict) receives each group's operator scale."""
    out = {}
    for g in plan.groups:
        if ms is not None and int(g.m) not in ms:
            continue
        gm = plan.matrices(g)
        out[int(g.m)], sc = finite_eigs(gm.L.toarray(), gm.M.toarray())
        if scales is not None:
            scales[int(g.m)] = sc
    return out


@pytest.mark.parametrize("wall", ["no-slip", "free-slip"])
@pytest.mark.parametrize("Nr", [32, 64])
def test_native_annulus_flow_stable_at_every_m(wall, Nr):
    """No growing mode in any group m = 0..127, and (no-slip) the least-damped eigenvalue per m
    against the collocation oracle."""
    sim = native_stokes((256, Nr), 0 if wall == "no-slip" else cn.free_slip)
    scales: dict = {}
    spec = group_spectra(sim.plan, scales=scales)
    worst = {m: float(np.max(w.real)) for m, w in spec.items()}
    bad = {m: v for m, v in worst.items() if v > GROW_REL * scales[m]}
    assert not bad, f"growing modes of the implicit operator ({wall}, Nr = {Nr}): {bad}"
    if wall == "no-slip":
        ref0 = -NU * bessel_k1() ** 2
        assert abs(worst[0] - ref0) <= 1e-8 * abs(ref0), (worst[0], ref0)
        for m in (1, 5, 10, 15, 40, 100, 127):
            ref = oracle_top(m)
            assert abs(worst[m] - ref) <= 1e-6 * abs(ref), (m, worst[m], ref)


def test_taylor_couette_cylinder_stokes_stable():
    """Same recipe on cn.TaylorCouette (phi, r, z): every group (m, k_z) decays. At k_z = 0 the
    in-plane flow is the annulus' (the oracle's eigenvalue is in the group's spectrum) and u_z
    is a decoupled scalar (its slowest decay, -nu k^2 with J_m(k ri) Y_m(k ro) = J_m(k ro) Y_m(k ri),
    may be the least damped: m = 1 gives the m = 0 in-plane value, -nu k1^2)."""
    m = cn.Model(cn.TaylorCouette(RI, RO, length=2.0), name="cylinder Stokes", nu=NU)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("walls", u=0)
    plan = m.simulate(N=(64, 32, 4), scheme="RK222", dt=1e-2).plan
    worst, spec, scale = {}, {}, {}
    for g in plan.groups:
        gm = plan.matrices(g)
        w, sc = finite_eigs(gm.L.toarray(), gm.M.toarray())
        worst[(int(g.m), float(g.kz))] = float(np.max(w.real))
        spec[(int(g.m), float(g.kz))] = w
        scale[(int(g.m), float(g.kz))] = sc
    bad = {k: v for k, v in worst.items() if v > GROW_REL * scale[k]}
    assert not bad, f"growing modes on the cylinder: {bad}"
    assert abs(worst[(1, 0.0)] + NU * bessel_k1() ** 2) <= 1e-8 * NU * bessel_k1() ** 2
    for mm in (1, 10, 31):
        ref = oracle_top(mm)
        gap = float(np.min(np.abs(spec[(mm, 0.0)] - ref)))
        assert gap <= 1e-6 * abs(ref), (mm, gap, ref)


def test_expert_form_without_divergence_tau_matches_oracle_for_m_ge_1():
    """Hand-written form with no divergence tau (D0.1's stable expert form): every group m >= 1
    decays at the oracle's rate (m = 0 is singular in this form: not used)."""
    import conatus.expert as C
    from conatus.discretize import discretize
    pc = C.PolarCoordinates("phi", "r")
    phi, r = pc["phi"], pc["r"]
    br = C.AnnulusBasis(r, 32, (RI, RO), dealias=3 / 2)
    D = C.Domain(pc, [C.RealFourier(phi, 256, (0, 2 * np.pi), dealias=3 / 2), br])
    u, p = C.VectorField("u", D), C.Field("p", D)
    t1, t2 = C.VectorField("t1", D.without(r)), C.VectorField("t2", D.without(r))
    tp = C.Field("tp", C.Domain(pc, []))
    nu = C.Parameter("nu", NU)
    pb = C.IVP([u, p, t1, t2, tp], name="annulus Stokes (expert)")
    pb.add_equation((C.dt(u) - nu * C.lap(u) + C.grad(p) + C.lift(t1, br, -1, lam=2)
                     + C.lift(t2, br, -2, lam=2), 0))
    pb.add_equation((C.div(u) + tp, 0))
    pb.add_equation((C.interp(u, r, "left"), 0))
    pb.add_equation((C.interp(u, r, "right"), 0))
    pb.add_equation((C.integ(p), 0))
    ms = (1, 5, 10, 15, 40, 100, 127)
    spec = group_spectra(discretize(pb), ms)
    for m in ms:
        top = float(np.max(spec[m].real))
        ref = oracle_top(m)
        assert abs(top - ref) <= 1e-6 * abs(ref), (m, top, ref)


def test_scalar_diffusion_control():
    """Nearby control: the scalar Dirichlet recipe of the annulus is stable and still accepted."""
    m = cn.Model(cn.Annulus(RI, RO), name="annulus diffusion", kappa=NU)
    m.scalar("b")
    m.equations("dt(b) - kappa*lap(b) = 0")
    m.at("walls", b=0)
    spec = group_spectra(m.simulate(N=(32, 32), scheme="RK222", dt=1e-2).plan)
    assert max(float(np.max(w.real)) for w in spec.values()) < 0


def test_axisymmetric_native_stokes_accepted_and_exact():
    """m = 0 only (Nphi = 2): the divergence tau is kept there. Oracle: the azimuthal velocity decays at -nu k^2 with k the first root of the
    Bessel cross product J1(k ri) Y1(k ro) - J1(k ro) Y1(k ri) = 0 (A&S 9.5.27)."""
    k1 = bessel_k1()
    spec = group_spectra(native_stokes((2, 32)).plan)
    assert set(spec) == {0}
    top = float(np.max(spec[0].real))
    assert abs(top + NU * k1 ** 2) <= 1e-8 * NU * k1 ** 2, (top, -NU * k1 ** 2)
