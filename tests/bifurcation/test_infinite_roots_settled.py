"""Which roots of (J, M) are infinite: by the structure of the pencil, or by rounding.

Three rules of ``pencil_spectrum``. (1) A row of M at rounding level gives no finite eigenvalue,
even when a slow row of its equation is left out of the eigenvalue unit. (2) The constraints of an
incompressible flow give infinite roots by structure: they are settled, and the count of unstable
roots is a number. (3) The verdict does not depend on the unit of an unknown.

Oracles: diagonal pencils (their rates are their entries); a saddle-point pencil projected on the
null space of its constraint; for Rayleigh-Benard the published threshold Ra_c = 1707.762 at
k = 3.117 and a Chebyshev collocation of the velocity-only form written here in NumPy.
"""
import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import conatus as cn
from conatus.bifurcation.equilibria import generalized_eigenvalues, pencil_spectrum
from conatus.errors import CorrectnessWarning
from conatus.expert import (EVEN, IVP, ContinuationSettings, Reflection, SymmetrySubspace,
                            continue_equilibria, ir_system)

K_C, RA_C = 3.117, 1707.762


def _with_noise_row(slow, fast, mass, sign=-1.0):
    """One equation with a slow rate, seven fast ones and a row whose mass is ``mass``."""
    rates = np.r_[slow, fast * np.arange(30.0, 100.0, 10.0)]
    return -rates, np.diag(np.r_[-rates, sign]), np.diag(np.r_[np.ones(rates.size), mass])


@pytest.mark.parametrize("mass", [1e-17, 1e-16, 1e-15, 1e-14, 1e-13])
@pytest.mark.parametrize("fast", [1.0, 1e3])
@pytest.mark.parametrize("slow", [1e-16, 1e-12, 1e-10])
@pytest.mark.parametrize("own", [False, True])
def test_noise_row_of_the_mass_beside_a_slow_row_is_never_a_settled_root(slow, fast, mass, own):
    exact, J, M = _with_noise_row(slow, fast, mass, sign=1.0)       # the noise root is +1/mass
    n = J.shape[0]
    groups = np.r_[np.zeros(n - 1, int), int(own)]
    for c, d in ((1.0, 1.0), (1e-12, 1.0), (1.0, 1e12), (1e6, 1e-6)):
        s = pencil_spectrum(c * J, d * M, row_groups=groups)
        settled = np.asarray(s.values)[~s.values_ambiguous] * d / c
        assert settled.size == n - 1, (settled, s.note)
        assert np.allclose(np.sort(settled.real), np.sort(exact), rtol=1e-10, atol=1e-12 * fast)
        assert s.ambiguous == 1
        assert s.count_range(0.0) == (0, 1)
        with pytest.warns(CorrectnessWarning, match="infinite"):
            generalized_eigenvalues(c * J, d * M, row_groups=groups)


@pytest.mark.parametrize("slow", [1e-13, 1e-14, 1e-15, 1e-16, 1e-17])
@pytest.mark.parametrize("fast", [1e3, 1e8])
def test_an_ordinary_pair_is_not_announced_as_infinite(slow, fast):
    """M = I (an ODE at a zero-Hopf point: rates 0, +-i and a fast stable one): no row of M is
    noise, and no warning says that a root of the result may be infinite."""
    J = np.zeros((4, 4))
    J[0, 0], J[1, 2], J[2, 1], J[3, 3] = slow, -1.0, 1.0, -fast
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        generalized_eigenvalues(J, np.eye(4), row_groups=np.arange(4))
    assert not [w for w in W if "may be infinite" in str(w.message)]


@pytest.mark.parametrize("r", [1e-16, 1e-14, 1e-12, 1e-10, 1e-3])
@pytest.mark.parametrize("beside", ["alone", "heat", "ode"])
def test_critical_rate_through_zero_leaves_the_other_roots_settled(r, beside):
    """Control: rates r - (1 - k^2)^2, M = I, alone or beside another equation: every root finite."""
    k = np.arange(17.0)
    d, g = r - (1 - k ** 2) ** 2, np.zeros(17, int)
    if beside == "heat":
        d, g = np.r_[d, -0.1 - k ** 2], np.r_[g, np.ones(17, int)]
    elif beside == "ode":
        d, g = np.r_[d, -1.0], np.r_[g, 1]
    s = pencil_spectrum(np.diag(d), np.eye(d.size), row_groups=g)
    assert (s.ambiguous, s.infinite, s.values.size) == (0, 0, d.size), s.note


@pytest.mark.parametrize("rate", [1e9, 1e10, 1e11, 1e12, -1e9, -1e12])
@pytest.mark.parametrize("ordinary", [0, 7])
@pytest.mark.parametrize("small_mass", [False, True])
def test_a_genuine_fast_rate_beside_a_slow_row_never_disappears(rate, ordinary, small_mass):
    """A slow rate -1e-12 and a real rate up to 1e12, as a stiff term (M = 1) or as a small mass
    1/|rate|, alone or among ordinary rows: the rate is in the result or in the removed ambiguous
    values, and the count is exact or a range that holds the truth."""
    d = np.r_[-1e-12, -np.arange(30.0, 100.0, 10.0)[:ordinary], rate]
    m = np.ones(d.size)
    if small_mass:
        d[-1], m[-1] = np.sign(rate), 1 / abs(rate)
    s = pencil_spectrum(np.diag(d), np.diag(m), row_groups=np.zeros(d.size, int))
    found = np.r_[s.values, s.ambiguous_values]
    assert np.min(np.abs(found / rate - 1)) < 1e-10, (found, s.note)
    lo, hi = s.count_range(0.0)
    assert lo <= int(rate > 0) <= hi
    if lo == hi == 0:
        assert rate < 0
    if ordinary and not small_mass:
        assert s.ambiguous == 0 and s.values.size == d.size      # M of the size of its equation: settled


@pytest.mark.parametrize("log10_rate, log10_mass, ambiguous", [
    (11.8, -9, 1), (8.8, -9, 0),          # the rate, one decade and more on each side of 60 / UNIT_FLOOR
    (12.0, -9, 1), (12.0, -7, 0),         # the mass, one decade on each side of UNIT_FLOOR
])
def test_both_sides_of_the_threshold(log10_rate, log10_mass, ambiguous):
    rate, mass = 10.0 ** log10_rate, 10.0 ** log10_mass
    d, m = np.r_[-1e-12, -np.arange(30.0, 100.0, 10.0), rate * mass], np.r_[np.ones(8), mass]
    s = pencil_spectrum(np.diag(d), np.diag(m), row_groups=np.zeros(9, int))
    assert s.ambiguous == ambiguous, s.note
    assert s.count_range(0.0) == ((0, 1) if ambiguous else (1, 1))


def _saddle(rng, n=9, m=3):
    A = np.diag(np.r_[0.4, -np.arange(1.0, n)])
    G = rng.standard_normal((n, m))
    J = np.block([[A, -G], [G.T, np.zeros((m, m))]])
    M = np.zeros_like(J)
    M[:n, :n] = np.eye(n)
    Z = sla.null_space(G.T)
    return J, M, np.repeat([0, 1], [n, m]), np.linalg.eigvals(Z.T @ A @ Z)


def test_roots_of_a_constraint_are_infinite_by_structure():
    """n velocities, m constraints and their m multipliers: 2 m infinite roots, none ambiguous."""
    J, M, g, exact = _saddle(np.random.default_rng(3))
    s = pencil_spectrum(J, M, row_groups=g, col_groups=g)
    assert (s.values.size, s.infinite, s.ambiguous) == (6, 6, 0), s.note
    assert "structure of the equations" in s.note and "ambiguous" not in s.note
    assert np.allclose(np.sort(s.values.real), np.sort(exact.real), atol=1e-8)
    assert s.count_range(0.0) == (int(np.sum(exact.real > 0)),) * 2


def _masses(rng, m, order=2):
    """Masses on springs with m linear constraints on the positions, H^T x = 0: Jordan chains of size
    3 at infinity (4 for a third-order law). Exact finite roots on the null space of H^T."""
    n = int(rng.integers(m + 1, m + 9))
    laws = [-np.diag(rng.uniform(1, 50, n) * rng.choice([1, 1, -0.3], n)) - rng.standard_normal((n, n))]
    laws += [-np.diag(rng.uniform(0.02, 1, n)) for _ in range(order - 1)]
    H = rng.standard_normal((n, m))
    Z = sla.null_space(H.T)

    def first_order(blocks):
        r = blocks[0].shape[0]
        A = np.eye(order * r, k=r)
        A[-r:] = np.hstack(blocks)
        return A

    J = np.zeros((order * n + m,) * 2)
    J[:order * n, :order * n] = first_order(laws)
    J[(order - 1) * n:order * n, order * n:], J[order * n:, :n] = -H, H.T
    M = np.diag(np.r_[np.ones(order * n), np.zeros(m)])
    exact = np.linalg.eigvals(first_order([Z.T @ B @ Z for B in laws]))
    return J, M, np.r_[np.repeat(np.arange(order), n), np.full(m, order)], exact


@pytest.mark.parametrize("m", [1, 2, 3, 4, 6])
def test_a_constraint_on_a_position_never_gives_a_settled_count(m):
    """H^T x = 0 with x' = v and v' = ... - H lambda: three infinite roots per constraint, two of them
    counted. The third ones come back near 1e6 to 1e9 with either sign: the count is a range, it holds
    the exact number, and the note says that the number of infinite roots is not established."""
    for seed in range(60):
        J, M, g, exact = _masses(np.random.default_rng(300000 + seed), m)
        truth = int(np.sum(exact.real > 1e-9))
        for kw in ({}, dict(row_groups=g, col_groups=g)):
            s = pencil_spectrum(J, M, **kw)
            lo, hi = s.count_range(1e-9)
            assert s.chains_open and "not established" in s.note, (seed, s.note)
            assert lo <= truth <= hi and lo < hi, (seed, lo, hi, truth, s.note)
            settled = np.asarray(s.values)[~s.values_ambiguous]
            assert np.abs(settled).max() < 10 * np.abs(exact).max(), (seed, settled)


@pytest.mark.parametrize("scale", [1e-8, 1e-3, 1.0, 1e3, 1e8])
def test_the_end_of_a_chain_does_not_depend_on_the_size_of_a_constraint(scale):
    """G^T u = 0 with one constraint, or one multiplier, or one equation in another unit: settled
    all the same; the masses under constraint: never."""
    J, M, g, exact = _saddle(np.random.default_rng(3))
    Jp, Mp, gp, _ = _masses(np.random.default_rng(300001), 2)
    for A, B, h, open_ in ((J, M, g, False), (Jp, Mp, gp, True)):
        for i in (0, A.shape[0] - 1):
            e = np.ones(A.shape[0])
            e[i] = scale
            for A2, B2 in ((A * e[:, None], B * e[:, None]), (A * e, B * e)):
                h2 = np.where(e == 1.0, h, h.max() + 1) if scale != 1.0 else h
                s = pencil_spectrum(A2, B2, row_groups=h2, col_groups=h2)
                assert s.chains_open == open_, (i, s.note)
                assert open_ or s.count_range(1e-9) == (int(np.sum(exact.real > 1e-9)),) * 2, s.note


def test_a_constraint_close_to_one_on_a_position_is_not_settled():
    """u' = A u - G p, H^T u = 0 with H^T G nearly singular (size d): settled when d is clear of
    rounding, otherwise a range that holds the exact number."""
    rng = np.random.default_rng(5)
    for d in 10.0 ** np.arange(-12.0, 0.0):
        for _ in range(12):
            n, m = 8, 2
            A = np.diag(-rng.uniform(1, 100, n) * rng.choice([1, 1, -0.3], n))
            H = rng.standard_normal((n, m))
            Q = np.linalg.qr(H)[0]
            G = rng.standard_normal((n, m))
            G = G - Q @ (Q.T @ G) + d * H
            Zh, Zg = sla.null_space(H.T), sla.null_space(G.T)
            exact = sla.eigvals(Zg.T @ A @ Zh, Zg.T @ Zh)
            J, M = np.zeros((n + m,) * 2), np.diag(np.r_[np.ones(n), np.zeros(m)])
            J[:n, :n], J[:n, n:], J[n:, :n] = A, -G, H.T
            g = np.repeat([0, 1], [n, m])
            s = pencil_spectrum(J, M, row_groups=g, col_groups=g)
            lo, hi = s.count_range(1e-9)
            truth = int(np.sum(exact.real > 1e-9))
            assert lo <= truth <= hi, (d, lo, hi, truth, s.note)
            assert d > 1e-6 or s.chains_open, (d, s.note)
            assert d < 1e-3 or lo == hi, (d, lo, hi, s.note)


def test_noise_beside_a_constraint_stays_ambiguous():
    """The structure settles its own roots only: a noise row of M in the same pencil is reported."""
    J, M, g, exact = _saddle(np.random.default_rng(3))
    n = J.shape[0]
    J2, M2 = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))
    J2[:n, :n], M2[:n, :n], J2[n, n], M2[n, n] = J, M, 1.0, 1e-17
    s = pencil_spectrum(J2, M2, row_groups=np.r_[g, 0], col_groups=np.r_[g, 0])
    assert s.ambiguous >= 1
    lo, hi = s.count_range(0.0)
    assert lo <= int(np.sum(exact.real > 0)) < hi


@pytest.mark.parametrize("eps", [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_a_penalised_constraint_has_finite_fast_roots_not_structural_ones(eps, sign):
    """G^T u + sign eps p = 0: p = -sign G^T u / eps, so u' = (A + sign G G^T / eps) u has m roots
    near sign |G|^2 / eps, finite: growing for sign = 1. They are never settled as infinite."""
    J, M, g, _ = _saddle(np.random.default_rng(3))
    n, m = 9, 3
    J[n:, n:] = sign * eps * np.eye(m)
    G = J[n:, :n].T
    fast = sign * np.linalg.eigvalsh(G.T @ G) / eps
    _, _, _, slow = _saddle(np.random.default_rng(3))            # the others, to O(eps)
    s = pencil_spectrum(J, M, row_groups=g, col_groups=g)
    settled_infinite = s.infinite - s.ambiguous_removed.size
    assert settled_infinite <= m, s.note                          # the m multipliers only
    lo, hi = s.count_range(1e-9)
    truth = int(np.sum(slow.real > 0)) + (m if sign > 0 else 0)
    assert lo <= truth <= hi, (lo, hi, truth, s.note)
    if eps >= 1e-8:
        found = np.r_[s.values, s.ambiguous_values]
        for f in fast:
            assert np.min(np.abs(found / f - 1)) < 1e-2


@pytest.mark.parametrize("small", [1e-8, 1e-10])
def test_a_constraint_known_to_a_small_coefficient_only_is_not_settled(small):
    """One constraint of three holds its own multiplier with a small coefficient: it has a finite
    root near 1/small, and the number of blocks at infinity is not clear."""
    J, M, g, _ = _saddle(np.random.default_rng(3))
    J[9, 9] = small
    G, A = J[9:, :9].T, J[:9, :9]
    Z = sla.null_space(G[:, 1:].T)                           # the two constraints left
    truth = int(np.sum(np.linalg.eigvals(Z.T @ (A + np.outer(G[:, 0], G[:, 0]) / small) @ Z).real > 1e-9))
    s = pencil_spectrum(J, M, row_groups=g, col_groups=g)
    lo, hi = s.count_range(1e-9)
    assert lo <= truth <= hi, (lo, hi, truth, s.note)
    assert s.infinite - s.ambiguous_removed.size <= 5        # 3 multipliers and 2 second roots


@pytest.mark.parametrize("d", [0.0, 1e-12, 1e-8])
def test_verdict_does_not_depend_on_the_unit_of_an_unknown(d):
    """A block at infinity, exact or perturbed to 1/d, beside a slow row; three unknowns."""
    J, M = np.zeros((8, 8)), np.zeros((8, 8))
    J[:6, :6], M[:6, :6] = -np.diag([1e-12, 1.0, 2.0, 3.0, 4.0, 5.0]), np.eye(6)
    J[6:, 6:] = np.eye(2)
    M[6, 7], M[6, 6], M[7, 7] = 1.0, d, d
    rows, cols = np.zeros(8, int), np.r_[np.zeros(6, int), 1, 2]

    def verdict(A, B):
        s = pencil_spectrum(A, B, row_groups=rows, col_groups=cols)
        return s.values.size, s.ambiguous, s.infinite, s.count_range(0.0)

    ref = verdict(J, M)
    for time in (1e-6, 1.0, 1e6):
        for unknown in range(3):
            for f in (1e-6, 1e6):
                e = np.where(cols == unknown, f, 1.0)
                assert verdict(time * J * e, M * e) == ref, (time, unknown, f)


# ------------------------------------------------------------------ Rayleigh-Benard with pressure

def _rayleigh_benard(even):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / K_C), z=cn.walls(-0.5, 0.5)), name="RB", Ra=1500.0, Pr=1.0)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("""
        momentum:   dt(u) + grad(p) - Pr*lap(u) - Pr*Ra*T*ez = - u·grad(u)
        continuity: div(u) = 0
        heat:       dt(T) - lap(T) - u·ez = -u·grad(T)
    """)
    m.at("bottom", u=0, T=0)
    m.at("top", u=0, T=0)
    c = m.compile((4, 12), dealias=1.5)
    if not even:
        return ir_system(c.problem, ["Ra"])
    pb = IVP(c.problem.variables, name=c.problem.name,
             symmetry=SymmetrySubspace(Reflection(c.coordsys["x"], about=0),
                                       **{v.name: EVEN for v in c.problem.variables}))
    for eq in c.problem.equations:
        pb.add_equation(eq)
    return ir_system(pb, ["Ra"])


def _collocation(Ra, k=K_C, N=32):
    """Leading growth rates of the velocity-only form (Pr = 1): s (D2 - k2) w = (D2 - k2)^2 w -
    Ra k2 T, s T = (D2 - k2) T + w, w = Dw = T = 0 at the plates; NumPy only."""
    j = np.arange(N + 1)
    x = np.cos(np.pi * j / N)
    c = np.r_[2, np.ones(N - 1), 2] * (-1.0) ** j
    D = np.outer(c, 1 / c) / (x[:, None] - x[None] + np.eye(N + 1))
    D = 2 * (D - np.diag(D.sum(1)))
    one, zero = np.eye(N + 1), np.zeros((N + 1, N + 1))
    lap = D @ D - k * k * one
    J = np.block([[lap @ lap, -Ra * k * k * one], [one, lap]])
    M = np.block([[lap, zero], [zero, one]])
    n = N + 1
    for row, cond in ((0, one[0]), (N, one[N]), (1, D[0]), (N - 1, D[N])):
        J[row], M[row] = 0, 0
        J[row, :n] = cond
    for row in (n, n + N):
        J[row], M[row] = 0, 0
        J[row, row] = 1
    a, b = sla.eigvals(J, M, homogeneous_eigvals=True)
    ok = np.abs(b) > 1e-9 * np.abs(a)
    return np.sort((a[ok] / b[ok]).real)[::-1]


@pytest.fixture(scope="module")
def full():
    return _rayleigh_benard(even=False)


@pytest.mark.parametrize("Ra", [1500.0, 1700.0, 1715.0, 2500.0])
def test_rayleigh_benard_with_pressure_has_a_settled_spectrum(full, Ra):
    s = full
    J = np.asarray(s.J(np.zeros(s.n), {"Ra": Ra}))
    M = np.asarray(s.M.toarray() if hasattr(s.M, "toarray") else s.M)
    spec = pencil_spectrum(J, M, row_groups=s.row_groups, col_groups=s.col_groups)
    top = _collocation(Ra)[0]
    assert spec.ambiguous == 0, spec.note
    # the cell mode, twice: its phase in x is free
    assert spec.count_range(1e-9) == ((2, 2) if Ra > RA_C else (0, 0))
    assert np.allclose(spec.values[:2], top, atol=1e-4 * max(1.0, abs(top)))


def test_rayleigh_benard_verdict_does_not_depend_on_units():
    """Every equation and every unknown of the system in turn multiplied by 1e-6 and 1e6, with the
    time unit: one verdict per Ra. (Without the units of the unknowns some of them changed it.)"""
    s = _rayleigh_benard(even=True)
    M = np.asarray(s.M.toarray() if hasattr(s.M, "toarray") else s.M)
    rows, cols = s.row_groups, s.col_groups
    for Ra, unstable in ((1500.0, 0), (1800.0, 1)):
        J = np.asarray(s.J(np.zeros(s.n), {"Ra": Ra}))

        def verdict(A, B):
            v = pencil_spectrum(A, B, row_groups=rows, col_groups=cols)
            return v.values.size, v.ambiguous, v.infinite, v.count_range(0.0)

        ref = verdict(J, M)
        assert ref[1] == 0 and ref[3] == (unstable, unstable)
        for time in (1e-6, 1e6):
            for f in (1e-6, 1e6):
                for j in np.unique(cols):
                    e = np.where(cols == j, f, 1.0)
                    assert verdict(time * J * e, M * e) == ref, ("unknown", j, f, time)
                for i in np.unique(rows):
                    e = np.where(rows == i, f, 1.0)[:, None]
                    assert verdict(time * J * e, M * e) == ref, ("equation", i, f, time)


def test_continuation_finds_the_onset_of_rayleigh_benard_with_pressure():
    s = _rayleigh_benard(even=True)
    cfg = ContinuationSettings(ds=50, ds_min=1e-6, ds_max=200, adapt=1.3, fast_iterations=4,
                               tolerance=1e-9, max_newton=12, max_points=40, dp_fd=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cv = continue_equilibria(s, np.zeros(s.n), "Ra", cfg, marginal_tol=1e-9, bounds=(1500, 2000))
    assert [e.kind for e in cv.events] == ["branch point"]
    assert cv.events[0].converged and abs(cv.events[0].point.z[-1] / RA_C - 1) < 1e-4
    for p in cv.points:
        assert p.data["ambiguous"] == 0
        assert p.data["unstable"] == int(p.z[-1] > RA_C)


def test_onset_of_the_full_cell_is_one_double_crossing_found_at_little_cost(full):
    """Without the reflection the cell mode crosses twice (its phase is free): no test of simple
    crossings changes sign, the count does, and the crossing is reported at Ra_c as a double one."""
    s = full
    cfg = ContinuationSettings(ds=50, ds_min=1e-6, ds_max=200, adapt=1.3, fast_iterations=4,
                               tolerance=1e-9, max_newton=12, max_points=40, dp_fd=None)
    calls = []
    jac = s._J
    s._J = lambda *a: calls.append(0) or jac(*a)
    try:
        cv = continue_equilibria(s, np.zeros(s.n), "Ra", cfg, marginal_tol=1e-9, bounds=(1650, 1750),
                                 par={"Ra": 1660.0})
    finally:
        s._J = jac
    near = [e for e in cv.events if e.kind == "unresolved crossing"]
    assert len(near) == 1 and near[0].data["count"] == (0, 2), cv.events
    assert abs(near[0].point.z[-1] / RA_C - 1) < 1e-4
    assert {p.data["unstable"] for p in cv.points} == {0, 2}
    assert len(calls) < 600, len(calls)
