"""Resolution check of polar and spherical plans.

C1: the radial rows of the disk (N - |m|//2 coefficients per m) and of the ball (N - l//2 per l)
end before the full array does; the run-time check and ``solution_tails`` measured one window at the
top of the full array, which is zero padding for the rows of large m or l: an unresolved row there
was never seen (disk state 57 % off its converged value, worst tail reported 2e-15). Each row is now
measured over its own length.
C3: an unknown coupled to the others only on the right-hand side gets no unit from the pencil; it
was compared with the others in raw size and went unjudged at amplitude 1e-14. It is now judged on
its own size.
C4: the ball's vector regularity line l - 1 at l = 1 is constant in r (it holds a constant vector);
it was not marked as a mean line, so a large constant hid an unresolved variation of that line.

Oracles independent of the check: the exact function on the grid (a radial oscillation cos(k r^2)
on a single m or (m, l) row), the coefficients of projected data (row lengths, constant vectors
e_x, e_y, e_z), a hand-computed energy ratio.
"""
import warnings

import numpy as np
import pytest

import conatus.expert as C
from conatus.discretize import discretize
from conatus.discretize.curvilinear_tails import (_radial_mean, eigen_layout, radial_rows,
                                                  unit_factors)
from conatus.errors import UnderResolvedWarning
from conatus.resolution import SOLVE_TAIL_TOL, solution_tails

PC = C.PolarCoordinates("phi", "r")
PHI, R = PC["phi"], PC["r"]
SC = C.SphericalCoordinates("phi", "theta", "r")


def _caught(fn, cls=UnderResolvedWarning):
    """(result, [messages of warnings of class cls]) of fn()."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in w if issubclass(x.category, cls)]


def _heat(D, br, rcoord, c, tau):
    pb = C.IVP([c, tau])
    pb.add_equation((C.dt(c) - 1e-6 * C.lap(c) + C.lift(tau, br, -1, lam=2), 0))
    pb.add_equation((C.interp(c, rcoord, "right"), 0))
    return discretize(pb)


# --------------------------------------------------------------------------- C1, disk and ball

def _disk_state(N, m=20, k=80.0, Np=64):
    """r^m cos(m phi) (1 - r^2) cos(k r^2): a single row m, a radial oscillation that its
    N - m//2 coefficients do not resolve at N = 48 (about k/2 are needed) and do at N = 96."""
    br = C.DiskBasis(R, N, 1.0, dealias=3 / 2)
    D = C.Domain(PC, [C.RealFourier(PHI, Np, (0, 2 * np.pi), dealias=3 / 2), br])
    plan = _heat(D, br, R, C.Field("c", D), C.Field("t1", D.without(R)))
    s = C.IVPSolver(plan, "RK443", 1e-6)
    f = lambda P, Rr: Rr ** m * np.cos(m * P) * (1 - Rr ** 2) * np.cos(k * Rr ** 2)  # noqa: E731
    s.set_state({plan.variables[0]: f})
    _, msgs = _caught(lambda: s.run(1))
    P, Rr = np.meshgrid(*plan.space.grids(False), indexing="ij")
    exact = f(P, Rr)
    return s, msgs, float(np.abs(s.grid("c") - exact).max() / np.abs(exact).max())


def _ball_state(N, m=16, k=70.0, L=23, Np=48):
    """(r sin(theta))^m cos(m phi) (1 - r^2) cos(k r^2): the single row (m, l = m) of N - m//2
    radial coefficients, unresolved at N = 40, resolved at N = 96."""
    r = SC["r"]
    br = C.BallBasis(r, N, 1.0, dealias=3 / 2)
    D = C.Domain(SC, [C.RealFourier(SC["phi"], Np, (0, 2 * np.pi), dealias=3 / 2),
                      C.SphereBasis(SC["theta"], L + 1, dealias=3 / 2), br])
    plan = _heat(D, br, r, C.Field("c", D), C.Field("tau", D.without(r)))
    s = C.IVPSolver(plan, "RK443", 1e-6)
    f = lambda P, T, Rr: ((Rr * np.sin(T)) ** m * np.cos(m * P) * (1 - Rr ** 2)  # noqa: E731
                          * np.cos(k * Rr ** 2))
    s.set_state({plan.variables[0]: f})
    _, msgs = _caught(lambda: s.run(1))
    P, T, Rr = np.meshgrid(*plan.space.grids(False), indexing="ij")
    exact = f(P, T, Rr)
    return s, msgs, float(np.abs(s.grid("c") - exact).max() / np.abs(exact).max())


@pytest.mark.parametrize("geom", ["disk", "ball"])
def test_ragged_row_unresolved_warns_resolved_silent(geom):
    lo, hi, key = (48, 96, "|m| = 20") if geom == "disk" else (40, 96, "l = 16")
    state = _disk_state if geom == "disk" else _ball_state
    s, msgs, misfit = state(lo)
    c = np.abs(s.coeffs("c"))
    window = max(2, int(np.ceil(0.1 * c.shape[-1])))
    assert c[..., -window:].max() < 1e-12 * c.max()  # the top of the full array: padding there
    assert misfit > 1e-3, misfit                  # disk 8e-3, ball larger (round 1b)
    assert msgs and "c along r" in msgs[0] and key in msgs[0], msgs
    assert "under-resolved at t =" in s.explain()
    worst = solution_tails(s.plan, {"c": s.coeffs("c")}).worst
    assert worst is not None and "along r" in worst[0] and worst[1] > SOLVE_TAIL_TOL, worst
    s, msgs, misfit = state(hi)
    assert misfit < 1e-6 and not msgs, (misfit, msgs)
    worst = solution_tails(s.plan, {"c": s.coeffs("c")}).worst
    assert worst[1] < SOLVE_TAIL_TOL, worst


def test_ragged_warning_points_away_from_resolution_report():
    """resolution_report refuses polar and spherical plans: the warning does not send the user
    there, and it says the tail is an indicator, not an error bound."""
    _, msgs, _ = _disk_state(48)
    assert "resolution_report(sim.plan" not in msgs[0] and "larger N" in msgs[0]
    assert "not an error bound" in msgs[0]


def _disk_poisson(N, m=20, k=80.0, Np=64):
    """lap(u) = r^m cos(m phi) cos(k r^2), u(1) = 0: the direct solve (LBVP), a single row m."""
    br = C.DiskBasis(R, N, 1.0, dealias=1)
    D = C.Domain(PC, [C.RealFourier(PHI, Np, (0, 2 * np.pi), dealias=1), br])
    u, f, t1 = C.Field("u", D), C.Field("f", D), C.Field("t1", D.without(R))
    pb = C.LBVP([u, t1])
    pb.add_equation((C.lap(u) + C.lift(t1, br, -1, lam=2), f))
    pb.add_equation((C.interp(u, R, "right"), 0))
    plan = discretize(pb)
    sol, msgs = _caught(lambda: plan.solve({f: lambda P, Rr: Rr ** m * np.cos(m * P) * np.cos(k * Rr ** 2)}))
    S = plan.space
    mi, n = list(S.ms).index(m), S.ops.size(m)
    radii = np.linspace(0.3, 0.99, 40)
    prof = np.array([S.ops.point_row(m, 0, 0, float(x), 0, n) @ sol.coeffs["u"][mi, :n] for x in radii])
    return msgs, prof


def test_ragged_row_direct_solve_warns():
    """The direct-solve statement (solution_tails, 0.2.3 to 0.5.1: one window over the full
    array) on the disk: unresolved m = 20 row warned at N = 48, silent at N = 96."""
    lo, p_lo = _disk_poisson(48)
    hi, p_hi = _disk_poisson(96)
    err = float(np.abs(p_lo - p_hi).max() / np.abs(p_hi).max())
    assert err > 1e-4 and lo and any("along r" in x for x in lo), (err, lo)   # 7.9e-4 (round 2)
    assert not hi, hi


def _projected(geom, N=12, rank=0):
    """Coefficients of generic smooth data (every m, every l) and the plan."""
    if geom in ("disk", "annulus"):
        br = (C.DiskBasis(R, N, 1.0, dealias=1) if geom == "disk" else C.AnnulusBasis(R, N, (0.3, 1.0), dealias=1))
        D = C.Domain(PC, [C.RealFourier(PHI, 16, (0, 2 * np.pi), dealias=1), br])
        v = C.VectorField("u", D) if rank else C.Field("u", D)
        pb = C.IVP([v])
        pb.add_equation((C.dt(v), 0))
        plan = discretize(pb)
        g = lambda P, Rr: np.exp(Rr * np.cos(P) + 0.6 * Rr * np.sin(P))  # noqa: E731
        f = (lambda P, Rr: np.array([g(P, Rr), 0.5 * g(P, Rr) * Rr])) if rank else g
    else:
        r = SC["r"]
        br = C.BallBasis(r, N, 1.0, dealias=1) if geom == "ball" else C.ShellBasis(r, N, (0.5, 1.0), dealias=1)
        D = C.Domain(SC, [C.RealFourier(SC["phi"], 16, (0, 2 * np.pi), dealias=1),
                          C.SphereBasis(SC["theta"], 8, dealias=1), br])
        v = C.VectorField("u", D) if rank else C.Field("u", D)
        pb = C.IVP([v])
        pb.add_equation((C.dt(v), 0))
        plan = discretize(pb)
        g = lambda P, T, Rr: np.exp(Rr * (np.sin(T) * np.cos(P) + 0.6 * np.sin(T) * np.sin(P)  # noqa: E731
                                          + 0.3 * np.cos(T)))
        f = ((lambda P, T, Rr: np.array([g(P, T, Rr), 0.5 * g(P, T, Rr) * Rr, 0.2 * g(P, T, Rr)]))
             if rank else g)
    return plan, plan.coeffs_from_data(v, f)


@pytest.mark.parametrize("geom", ["disk", "annulus", "ball", "shell"])
@pytest.mark.parametrize("rank", [0, 1])
def test_radial_row_lengths_are_those_of_the_data(geom, rank):
    """radial_rows gives each row's length as the basis stores data: coefficients beyond it are
    exactly zero, the last one within it is not; no rows on the annulus and the shell."""
    plan, c = _projected(geom, rank=rank)
    rows = radial_rows(plan, rank, c.shape)
    if geom in ("annulus", "shell"):
        assert rows is None
        assert np.abs(c[..., -1]).max() > 0
        return
    assert rows is not None and rows.label == ("|m|" if geom == "disk" else "l")
    a = np.moveaxis(np.abs(c), (rows.axis, c.ndim - 1), (0, 1))
    for i, n in enumerate(rows.lengths):
        row = a[i].reshape(a.shape[1], -1)
        if not row.max() > 0:
            continue                                   # l < |m| only, or an absent component
        assert row[n:].max(initial=0.0) == 0.0, (rows.keys[i], n)
        assert row[n - 1].max() > 0.0, (rows.keys[i], n)


# ---------------------------------------------------------------------------------- C3, units

def _units_run(scale, coupling, ring=True, N=24, steps=5):
    """Review a = scale x an unresolved ring, b smooth and O(1); coupling 'rhs'
    ((1/scale) d_phi a / r drives b on the right-hand side), 'lhs' (-(1/scale) a in b's
    equation) or 'none'."""
    br = C.AnnulusBasis(R, N, (0.2, 1.0), dealias=3 / 2)
    D = C.Domain(PC, [C.RealFourier(PHI, 8, (0, 2 * np.pi), dealias=3 / 2), br])
    a, b = C.Field("a", D), C.Field("b", D)
    ta1, ta2, tb1, tb2 = (C.Field(n, D.without(R)) for n in ("ta1", "ta2", "tb1", "tb2"))
    EP = C.VectorField("EP", C.Domain(PC, [br]))
    K = 1.0 / scale
    pb = C.IVP([a, b, ta1, ta2, tb1, tb2])
    pb.add_equation((C.dt(a) - C.lap(a) + C.lift(ta1, br, -1, lam=2) + C.lift(ta2, br, -2, lam=2), 0))
    lhs_b = C.dt(b) - C.lap(b) + C.lift(tb1, br, -1, lam=2) + C.lift(tb2, br, -2, lam=2)
    if coupling == "rhs":
        pb.add_equation((lhs_b, K * C.dot(EP, C.grad(a))))
    elif coupling == "lhs":
        pb.add_equation((lhs_b - K * a, 0))
    else:
        pb.add_equation((lhs_b, 0))
    for f in (a, b):
        pb.add_equation((C.interp(f, R, "left"), 0))
        pb.add_equation((C.interp(f, R, "right"), 0))
    ncc = {EP: lambda P, Rr: np.array([1 + 0 * Rr + 0 * P, 0 * Rr + 0 * P])} if coupling == "rhs" \
        else None
    plan = discretize(pb, ncc=ncc) if ncc else discretize(pb)
    s = C.IVPSolver(plan, "RK443", 1e-4)
    amp = scale if ring else 0.0
    s.set_state({a: lambda P, Rr: amp * np.exp(-((Rr - 0.6) / 0.03) ** 2) * (1 + 0.5 * np.cos(P)),
                 b: lambda P, Rr: (Rr - 0.2) * (1 - Rr) * (1 + 0.3 * np.cos(P))})
    _, msgs = _caught(lambda: s.run(steps))
    return plan, s, msgs


@pytest.mark.parametrize("scale", [1e-14, 1.0, 1e10])
def test_rhs_coupled_unknown_judged_on_its_own_size(scale):
    plan, s, msgs = _units_run(scale, "rhs")
    uf = unit_factors(plan)
    assert "a" not in uf and "b" not in uf            # the pencil gives them no unit
    assert msgs and "a along r" in msgs[0], (scale, msgs)


def test_lhs_coupled_unknowns_share_a_unit_class():
    plan, s, msgs = _units_run(1e-6, "lhs")
    uf = unit_factors(plan)
    assert "a" in uf and "b" in uf and uf.cls["a"] == uf.cls["b"]
    assert msgs and "a along r" in msgs[0], msgs


def test_zero_unknown_beside_a_smooth_one_is_silent():
    _, s, msgs = _units_run(1.0, "none", ring=False)
    text = s.explain()                  # four modes along phi are not judged, so never "none so far"
    assert not msgs and "under-resolved" not in text and "(fewer than 8 modes): b along phi (N = 4)" in text


# ------------------------------------------------------------------------- C4, ball mean lines

def _ball_vector_plan(N=12, L=4):
    r = SC["r"]
    br = C.BallBasis(r, N, 1.0, dealias=1)
    D = C.Domain(SC, [C.RealFourier(SC["phi"], 8, (0, 2 * np.pi), dealias=1),
                      C.SphereBasis(SC["theta"], L + 1, dealias=1), br])
    u, tu = C.VectorField("u", D), C.VectorField("tu", D.without(r))
    c, tc = C.Field("c", D), C.Field("tc", D.without(r))
    pb = C.IVP([u, tu, c, tc])
    pb.add_equation((C.dt(u) - C.lap(u) + C.lift(tu, br, -1, lam=2), 0))
    pb.add_equation((C.interp(u, r, "right"), 0))
    pb.add_equation((C.dt(c) - C.lap(c) + C.lift(tc, br, -1, lam=2), 0))
    pb.add_equation((C.interp(c, r, "right"), 0))
    return discretize(pb)


def _lines(plan, v, coef):
    """{(m, l, comp): radial coefficients} of every line of unknown v."""
    from conatus.discretize.sphere_eval import comps
    out = {}
    for g in plan.groups:
        for comp in comps(v.rank, plan.space.nc):
            idx, _ = plan.flat_index(v.domain, v.rank, comp, g)
            o = 0
            for ell, n in plan.obj_layout(v.domain, comp, g):
                out[(g, ell, comp)] = coef.ravel()[idx[o:o + n]]
                o += n
    return out


def test_ball_mean_lines_are_the_constant_lines():
    """The lines marked as means are exactly those that hold the constants: e_x, e_y, e_z for the
    vector (the l - 1 line at l = 1), 1 for the scalar (l = 0)."""
    plan = _ball_vector_plan()
    u, c = plan.variables[0], plan.variables[2]
    const = set()
    for vec in ((lambda P, T, Rr: np.array(np.broadcast_arrays(0 * P, -np.sin(T), np.cos(T) + 0 * Rr))),
                (lambda P, T, Rr: np.array(np.broadcast_arrays(-np.sin(P), np.cos(T) * np.cos(P),
                                                               np.sin(T) * np.cos(P) + 0 * Rr))),
                (lambda P, T, Rr: np.array(np.broadcast_arrays(np.cos(P), np.cos(T) * np.sin(P),
                                                               np.sin(T) * np.sin(P) + 0 * Rr)))):
        for key, line in _lines(plan, u, plan.coeffs_from_data(u, vec)).items():
            a = np.abs(line)
            if a.size and a.max() > 1e-8:
                assert a[1:].max() < 1e-12 * a[0], key     # a constant: first coefficient only
                const.add(key)
    for key, line in _lines(plan, c, plan.coeffs_from_data(c, lambda P, T, Rr: 1 + 0 * P * T * Rr)).items():
        if line.size and np.abs(line).max() > 1e-8:
            const.add(key)
    marked = {(g, ell, comp) for (g, ell, comp) in
              list(_lines(plan, u, np.zeros(plan.coeff_shape(u.domain, 1)))) +
              list(_lines(plan, c, np.zeros(plan.coeff_shape(c.domain, 0))))
              if _radial_mean(plan, g, comp, len(comp), ell)}
    assert marked == const and len(const) == 3, (marked, const)   # m = 0, 1 at l = 1; l = 0


def test_ball_vector_mean_does_not_hide_a_variation():
    """Review on the l - 1 line of group (m, l) = (0, 1), mean 1e6, variation 1, top
    1e-2: energy ratio 1e-4 / (1 + 1e-4) (1e-16 before, the mean in the denominator)."""
    from conatus.ir.tails import energy_tails
    plan = _ball_vector_plan()
    g = plan.group(0, 1)
    lay, _ = eigen_layout(plan, g, False)
    e = [i for i, (name, _idx, _p) in enumerate(lay) if name == "u" and lay.mean_rows[i].any()]
    assert len(e) == 1
    idx, mean = lay[e[0]][1], lay.mean_rows[e[0]]
    assert int(mean.sum()) == 1
    row = idx[int(np.flatnonzero(mean)[0])]
    V = np.zeros((plan.matrices(g, False).L.shape[1], 1))
    V[row[0]], V[row[1]], V[row[-1]] = 1e6, 1.0, 1e-2
    assert float(energy_tails(lay, V)[0]) == pytest.approx(1e-4 / (1 + 1e-4), rel=1e-10)
