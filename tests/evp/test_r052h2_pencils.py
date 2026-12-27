"""Lot r052h2 (0.5.2): the review r052h_adv items 2 and 4b.

- 4b: with M nonsingular as given (M = I) no root of (J, M) is removed as ambiguous; where roots
  stay ambiguous (M numerically singular) a count over the spectrum is a range, and
  generalized_eigenvalues warns. Oracle: the diagonal entries of J (M = I).
- 2a/2b/2e: the Newton refinement of solve_dense never merges two eigenvalues (a refined value
  that leaves its basin is rejected and the QZ value kept with its residual), the log names the
  pairs left above REFINE_RESIDUAL, and a real pencil refines in complex arithmetic. Oracle: the
  diagonal factors of L = -D V, M = E V (V mixes the columns only).
"""
import warnings

import numpy as np
import pytest

from conatus.bifurcation.equilibria import generalized_eigenvalues, pencil_spectrum
from conatus.errors import CorrectnessWarning
from conatus.expert import solve_dense

_ComplexWarning = getattr(np, "exceptions", np).ComplexWarning


def _zero2(q, u, v, p):
    return np.zeros(2, dtype=np.result_type(u, v, float))


def _zero3(q, u, v, w, p):
    return np.zeros(2, dtype=np.result_type(u, v, w, float))


# ------------------------------------------------------------------ 4b: never a plain wrong count
@pytest.mark.parametrize("t", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("slow,fast", [(-2e-2, 1e8), (-2e-9, 1e8), (-2e-9, -1e8), (-2e-6, 1e12),
                                       (-2e-9, 1e12), (-1e-12, 1e8), (-1e-12, -1e12)])
def test_identity_mass_fast_root_is_kept_or_flagged_with_a_range(t, slow, fast):
    """Review r052h_adv 4b: J = diag(-2e-9, 1e8), M = I gave values [-2e-9], unstable count 0 for
    the exact 1, and generalized_eigenvalues returned [-2e-9] with no flag. With the rows
    equilibrated in the unit of the slowest rate, the row of M beside the fast rate is 2e-17 of
    its row of J: the same pencil as J = diag(-1, 1), M = diag(1, 2e-17) (equation-scale
    invariance, F603, F733), so the root is ambiguous. It is then never silent: its value is in
    ambiguous_values (exact to 1e-12), count_range contains the exact count, and
    generalized_eigenvalues warns. Within 1/(n eps) (slow -2e-2) every root is kept, exact."""
    J = t * np.diag([slow, fast])
    s = pencil_spectrum(J, np.eye(2))
    exact = t * np.array([slow, fast])
    n_unst = int(fast > 0)
    lo, hi = s.count_range(0.0)
    assert lo <= n_unst <= hi, (lo, hi, s.note)
    assert np.min(np.abs(s.values - exact[0])) <= 1e-12 * abs(exact[0])
    if abs(fast / slow) * 2 * np.finfo(float).eps < 1:
        assert s.values.size == 2 and s.ambiguous == 0 and lo == hi, s.note
        assert np.min(np.abs(s.values - exact[1])) <= 1e-12 * abs(exact[1])
        return
    allv = np.concatenate([s.values, s.ambiguous_values])
    assert np.min(np.abs(allv - exact[1])) <= 1e-12 * abs(exact[1]), (allv, exact)
    if s.values.size < 2:
        with pytest.warns(CorrectnessWarning, match="left out"):
            ge = generalized_eigenvalues(J, np.eye(2))
        assert ge.size == s.values.size


def test_singular_mass_ambiguous_root_gives_a_range_and_a_warning():
    """M = diag(1, 1e-17) beside J = diag(-1, 1): M is numerically singular as given, the root
    1e17 cannot be told from an infinite one. It is removed, its value kept in ambiguous_values,
    the unstable count is the range (0, 1), and generalized_eigenvalues says so."""
    J, M = np.diag([-1.0, 1.0]), np.diag([1.0, 1e-17])
    s = pencil_spectrum(J, M)
    assert s.values.size == 1 and s.ambiguous_removed.size == 1
    assert np.allclose(s.ambiguous_values, [1e17], rtol=1e-12, atol=0)
    assert s.count_range(0.0) == (0, 1)
    with pytest.warns(CorrectnessWarning, match="left out"):
        ge = generalized_eigenvalues(J, M)
    assert np.allclose(ge, [-1.0], rtol=1e-14, atol=0)
    # a stable ambiguous root does not open the range
    s2 = pencil_spectrum(np.diag([-1.0, -1.0]), M)
    assert s2.count_range(0.0) == (0, 0)


def test_identity_mass_continuation_count_is_never_a_wrong_number():
    """continue_equilibria data: the unstable spectator 1e8 beside the fold rate -2 x (x = 1e-9 at
    the start): data['unstable'] is the exact 1 where the root is settled, else None with a range
    that contains 1 (review r052h_adv 4b, D2: 0 was reported)."""
    from conatus.bifurcation import continue_equilibria
    from conatus.bifurcation.system import DynamicalSystem
    from conatus.expert import ContinuationSettings
    K = 1e8

    def G(q, p):
        return np.array([p["p"] - q[0] ** 2, K * q[1]])

    def J(q, p):
        return np.array([[-2 * q[0], 0.0], [0.0, K]])

    def Gp(q, p, name, order=1):
        return np.array([1.0 if order == 1 else 0.0, 0.0])

    ds = DynamicalSystem(2, params={"p": 1e-18}, origin="fold+spectator", G=G, J=J, Gp=Gp,
                         JF_dir=None, B=_zero2, C=_zero3, M=np.eye(2))
    cfg = ContinuationSettings(ds=1e-3, ds_min=1e-12, ds_max=1e-2, tolerance=1e-12, max_points=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = continue_equilibria(ds, np.array([1e-9, 0.0]), "p", cfg, marginal_tol=1e-20,
                                 bounds=(-1.0, 1.0), tests=())
    assert cv.points[0].data["unstable"] is None and cv.points[0].data["unstable_range"] == (0, 1)
    for pt in cv.points:
        lo, hi = pt.data["unstable_range"]
        assert lo <= 1 + int(pt.z[0] < 0) <= hi, (pt.z, pt.data)
        assert pt.data["unstable"] in (None, 1 + int(pt.z[0] < 0))


def test_ambiguous_unstable_root_makes_the_continuation_count_a_range():
    """M numerically singular as given (spectator z with mass 1e-17, unstable rate): the count
    of unstable roots is not a plain number on the points; data['unstable'] is None and
    data['unstable_range'] = (0, 1) on the stable side of the fold."""
    from conatus.bifurcation import continue_equilibria
    from conatus.bifurcation.system import DynamicalSystem
    from conatus.expert import ContinuationSettings

    def G(q, p):
        return np.array([p["p"] - q[0] ** 2, q[1]])

    def J(q, p):
        return np.array([[-2 * q[0], 0.0], [0.0, 1.0]])

    def Gp(q, p, name, order=1):
        return np.array([1.0 if order == 1 else 0.0, 0.0])

    ds = DynamicalSystem(2, params={"p": 1.0}, origin="fold+ambiguous", G=G, J=J, Gp=Gp,
                         JF_dir=None, B=_zero2, C=_zero3, M=np.diag([1.0, 1e-17]))
    cfg = ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=6)
    with pytest.warns(CorrectnessWarning, match="unstable_range"):
        cv = continue_equilibria(ds, np.array([1.0, 0.0]), "p", cfg, marginal_tol=1e-9,
                                 bounds=(0.5, 1.5), tests=())
    for pt in cv.points:
        assert pt.data["unstable"] is None and pt.data["unstable_range"] == (0, 1), pt.data
        assert pt.data["crossing_count"] is None


# ------------------------------------------------------------------ 2a: refinement in a cluster
def _cluster(d, t):
    rng = np.random.default_rng(3)
    V = np.eye(5) + 0.2 * rng.standard_normal((5, 5))
    dd = np.array([1.0, 2.0, 1e5, 1e5 * (1 + d), 1e5 * (1 + 2 * d)])
    mm = np.array([1.0, 1.0, 1e-8, 1e-8, 1e-8])
    return t * (-np.diag(dd) @ V), np.diag(mm) @ V, dd / mm


@pytest.mark.parametrize("t", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("d", [1e-3, 1e-6, 1e-9])
def test_refinement_never_merges_two_eigenvalues(d, t):
    """Review r052h_adv 2a: d = 1e-9 at t = 1e-12 gave two pairs on 1 + 2e-9 (residuals 9e-15,
    4e-13) and lost 1 + 1e-9, logged as refined. Now either three values each nearest a different
    exact one, or the pairs left unrefined are named in the log with residuals above
    REFINE_RESIDUAL (the QZ values, honestly reported)."""
    from conatus.solvers.evp import REFINE_RESIDUAL
    L, M, ex = _cluster(d, t)
    r = solve_dense(L, M)
    order = np.argsort(r.values.real)
    w, res = r.values[order].real / t, r.residuals[order]
    assert w.size == 5
    fast, fres = w[2:], res[2:]
    near = [int(np.argmin(np.abs(ex[2:] - f))) for f in fast]
    distinct = len(set(near)) == 3 and np.all(np.diff(np.sort(fast)) > 0)
    if not distinct:
        assert any("rejected" in s or "not refined" in s for s in r.log), r.log
        assert fres.max() > REFINE_RESIDUAL, (fast, fres)
    # a pair reported converged (residual at rounding level) is the exact eigenvalue it is
    # nearest, never a copy of another's
    for f, rr, k in zip(fast, fres, near, strict=True):
        if rr < 1e-13:
            assert abs(f - ex[2 + k]) <= 0.25 * d * 1e13, (f, ex[2:], rr)
    if d == 1e-3:
        assert distinct and np.max(np.abs(np.sort(fast) - ex[2:]) / ex[2:]) < 1e-12


def test_refinement_reports_the_pairs_beyond_refine_max():
    """Review r052h_adv 2e: 20 fast modes, 4 left at residual up to 8.8e-5 while the log said
    'after 6.2e-17'. The log now names the pairs not refined and their worst residual."""
    from conatus.solvers.evp import REFINE_MAX, REFINE_RESIDUAL
    rng = np.random.default_rng(3)
    n = 24
    V = np.eye(n) + 0.1 * rng.standard_normal((n, n))
    dd = np.concatenate([[1.0, 2.0, 3.0, 4.0], 1e5 * (1 + np.arange(20) / 10)])
    mm = np.concatenate([np.ones(4), 1e-8 * np.ones(20)])
    r = solve_dense(-np.diag(dd) @ V, np.diag(mm) @ V)
    left = r.residuals[r.residuals > REFINE_RESIDUAL]
    if left.size:
        line = [s for s in r.log if "not refined" in s or "rejected" in s]
        assert line, r.log
        assert f"REFINE_MAX = {REFINE_MAX}" in " ".join(line) or "rejected" in " ".join(line)
        assert f"{left.max():.1e}" in " ".join(r.log), (left.max(), r.log)


@pytest.mark.parametrize("complex_pair", [False, True])
def test_refinement_of_a_real_pencil_keeps_complex_vectors(complex_pair):
    """Lot k0 note: refining a pair of a real pencil assigned a complex vector into the real array
    of QZ vectors (ComplexWarning, imaginary part dropped). Refinement runs in complex arithmetic:
    a fast complex pair 1e13 (1 +- i) of a real pencil, and real fast pairs, keep their digits and
    raise no ComplexWarning."""
    rng = np.random.default_rng(5)
    V = np.eye(4) + 0.2 * rng.standard_normal((4, 4))
    D = np.diag([1.0, 2.0, 1e5, 1e5])
    if complex_pair:
        D[2, 3], D[3, 2] = -1e5, 1e5
        exact = np.array([1.0, 2.0, 1e13 * (1 + 1j), 1e13 * (1 - 1j)])
    else:
        D[3, 3] = 3e5
        exact = np.array([1.0, 2.0, 1e13, 3e13])
    E = np.diag([1.0, 1.0, 1e-8, 1e-8])
    for t in (1.0, 1e12):
        with warnings.catch_warnings():
            warnings.simplefilter("error", _ComplexWarning)
            r = solve_dense(t * (-D @ V), E @ V)
        w = r.values / t
        assert w.size == 4
        for e in exact:
            assert np.min(np.abs(w - e)) <= 1e-12 * abs(e), (w, e, r.log)
        assert r.residuals.max() < 1e-12
        x = r.vectors
        assert np.max(np.abs((t * (-D @ V)) @ x + (E @ V) @ x * r.values[None, :])) \
            <= 1e-10 * np.abs(r.values).max() * np.abs(x).max()


def test_refinement_keeps_spurious_orr_sommerfeld_pairs_in_their_basin(monkeypatch):
    """Review r052h_adv 2b: Orr-Sommerfeld Poiseuille Re 1e4, N = 300: the spurious pair
    827523.79i (QZ) was refined onto its neighbour 816455.21i. No refined value moves more than
    half the distance from its QZ value to the nearest other QZ eigenvalue."""
    import conatus as cn
    import conatus._kernels.pencil as E   # the module that reads the constant
    m = cn.problems.native.orr_sommerfeld(Re=1e4, alpha=1.0, flow="poiseuille")
    r = m.eigenvalues(N=300)
    monkeypatch.setattr(E, "REFINE_RESIDUAL", np.inf)
    r0 = m.eigenvalues(N=300)
    assert r.values.size == r0.values.size
    for i in np.flatnonzero(r.values != r0.values):
        gap = np.delete(np.abs(r0.values - r0.values[i]), i).min()
        assert abs(r.values[i] - r0.values[i]) <= 0.5 * gap, (i, r0.values[i], r.values[i])
