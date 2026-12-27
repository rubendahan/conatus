"""EVPResult.infinite_ambiguous and values_ambiguous of the dense eigenvalue solves.

The infinite eigenvalues that constraints make (incompressibility, wall conditions) are settled; a
root whose mass is at rounding level beside a slow rate is ambiguous, never a settled eigenvalue.
Oracles: diagonal pencils; the published onset of Rayleigh-Benard, Ra_c = 1707.762 at k = 3.117.
"""
import warnings

import numpy as np
import pytest

from conatus.errors import CorrectnessWarning
from conatus.solvers.evp import drift_filter, solve_dense
from conatus.solvers.plan_evp import _check_ambiguous_headline
from conatus.solvers.spurious import check_drift_modes


@pytest.mark.parametrize("mass", [1e-16, 1e-15, 1e-14, 1e-13])
@pytest.mark.parametrize("slow", [1e-16, 1e-12])
def test_solve_dense_never_settles_the_root_of_a_noise_row(slow, mass):
    rates = np.r_[-slow, -np.arange(30.0, 100.0, 10.0)]
    g = np.zeros(9, int)
    for c, d in ((1.0, 1.0), (1e-12, 1.0), (1.0, 1e12)):
        r = solve_dense(-c * np.diag(np.r_[rates, 1.0]), d * np.diag(np.r_[np.ones(8), mass]), groups=(g, g))
        kept = np.zeros(r.values.size, bool) if r.values_ambiguous is None else np.asarray(r.values_ambiguous)
        settled = np.sort(r.values[~kept].real) * d / c
        assert np.allclose(settled, np.sort(rates), rtol=1e-10), r.log
        assert kept.sum() + r.infinite_ambiguous.size == 1, r.log


def _diagonal(rates, mass):
    g = np.zeros(len(rates) + 1, int)
    return solve_dense(-np.diag(np.r_[rates, 1.0]), np.diag(np.r_[np.ones(len(rates)), mass]), groups=(g, g))


def test_an_ambiguous_root_and_a_mode_in_doubt_do_not_hide_each_other():
    """Two coarse modes at -30, one finer eigenvalue there (the other is at -35), and a root
    1 / 1e-13 of a noise row at both resolutions: each mark is on its own modes, and explain() says
    both."""
    lo = _diagonal([-1e-12, -30.0, -30.0, -40.0, -50.0, -60.0, -70.0], 1e-13)
    hi = _diagonal([-1e-12, -30.0, -35.0, -40.0, -50.0, -60.0, -70.0], 1e-13)
    res = drift_filter(lo, hi, 1e-6)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        check_drift_modes(res, hi, None, 1e-6, complete=True)
        _check_ambiguous_headline(res)
    assert res.values.size == 8, res.log
    assert np.array_equal(np.asarray(res.values_ambiguous), np.abs(res.values) > 1e12)
    assert np.array_equal(res.drift_unconfirmed, np.abs(res.values + 30) < 1e-9)
    text = [str(w.message) for w in W if issubclass(w.category, CorrectnessWarning)]
    assert any("in doubt" in s for s in text) and any("undetermined" in s for s in text), text
    said = res.explain()
    assert res.drift_note in said and "undetermined" in said
    kept = res.select(res.order(), "ranked")                     # the marks follow the modes
    assert np.array_equal(np.asarray(kept.values_ambiguous), np.abs(kept.values) > 1e12)
    assert np.array_equal(kept.drift_unconfirmed, np.abs(kept.values + 30) < 1e-9)


def test_a_removed_ambiguous_root_is_still_listed_after_the_drift_test():
    lo = _diagonal([-1e-12, -30.0, -30.0, -40.0, -50.0, -60.0, -70.0], 1e-16)
    hi = _diagonal([-1e-12, -30.0, -35.0, -40.0, -50.0, -60.0, -70.0], 1e-16)
    res = drift_filter(lo, hi, 1e-6)
    with pytest.warns(CorrectnessWarning, match="in doubt"):
        check_drift_modes(res, hi, None, 1e-6, complete=True)
    assert res.values.size == 7 and res.infinite_ambiguous.size == 1, res.log
    assert abs(res.infinite_ambiguous[0] / 1e16 - 1) < 1e-6
    assert res.drift_unconfirmed.sum() == 2


@pytest.mark.parametrize("m", [1, 3, 6])
def test_no_settled_eigenvalue_comes_from_a_constraint_on_a_position(m):
    """x' = v, v' = -K x - C v - H lambda, H^T x = 0: the third infinite root of each constraint comes
    back as a large number of either sign, always marked; the exact spectrum is that on the null space
    of H^T."""
    for seed in range(40):
        rng = np.random.default_rng(400000 + seed)
        n = int(rng.integers(m + 1, m + 9))
        K = np.diag(rng.uniform(1, 50, n) * rng.choice([1, 1, -0.3], n)) + rng.standard_normal((n, n))
        C, H = np.diag(rng.uniform(0.02, 1, n)), rng.standard_normal((n, m))
        Z = np.linalg.svd(H.T)[2][m:].T
        r = n - m
        exact = np.linalg.eigvals(np.block([[np.zeros((r, r)), np.eye(r)], [-Z.T @ K @ Z, -Z.T @ C @ Z]]))
        J = np.zeros((2 * n + m,) * 2)
        J[:n, n:2 * n], J[n:2 * n, :n], J[n:2 * n, n:2 * n] = np.eye(n), -K, -C
        J[n:2 * n, 2 * n:], J[2 * n:, :n] = -H, H.T
        g = np.repeat([0, 1, 2], [n, n, m])
        res = solve_dense(-J, np.diag(np.r_[np.ones(2 * n), np.zeros(m)]), groups=(g, g))
        marked = np.zeros(res.values.size, bool) if res.values_ambiguous is None else np.asarray(res.values_ambiguous)
        settled = res.values[~marked]
        assert np.abs(settled).max() < 10 * np.abs(exact).max(), (seed, settled, res.log)
        for v in exact:
            assert np.min(np.abs(settled - v)) < 1e-5 * max(1.0, abs(v)), (seed, v, res.log)


@pytest.mark.parametrize("N", [24, 48])
def test_rayleigh_benard_has_no_ambiguous_infinite_eigenvalue(N):
    from conatus.problems import native
    for Ra, sign in ((1700.0, -1), (1715.0, 1)):
        res = native.rayleigh_benard_evp(Ra=Ra, k=3.117, Pr=1.0).eigenvalues(N, k=3.117)
        assert res.infinite_ambiguous.size == 0, res.log
        assert np.sign(res.values[res.order()[0]].real) == sign
        res = native.rayleigh_benard_evp(Ra=Ra, k=3.117, Pr=1.0).eigenvalues(N, k=3.117, drift=3 * N // 2,
                                                                             drift_tol=1e-6)
        assert res.infinite_ambiguous.size == 0 and res.values_ambiguous is None, res.log
        assert not res.drift_unconfirmed.any() and res.accuracy_note == "", res.explain()
        assert np.sign(res.values[res.order()[0]].real) == sign
