"""The spurious-mode and set-aside levels, and the accuracy estimate of a zero eigenvalue.

* a mode whose energy tail is above 1e-3 is flagged spurious (one at 2.8e-3 is);
* a mode set aside that is more unstable than the reported one by 1e-4 is said, with a warning;
* an exact zero eigenvalue computed to rounding is not called ill-conditioned (its accuracy is
  relative to the spectral floor, not to |s| alone).

Oracles: the closed-form energy tail of r^n; a synthetic spectrum; a pencil with an exact zero
eigenvalue (Q diag(0, 1, 2, 3) Q^T, Q orthogonal).
"""
import math
import warnings

import numpy as np

from conatus.errors import CorrectnessWarning
from conatus.solvers import spurious
from conatus.solvers.evp import EVPResult, solve_dense


def _energy_tail(n, r):
    k = max(2, math.ceil(0.1 * n))
    return r ** (2 * (n - k)) * (1 - r ** (2 * k)) / (1 - r ** (2 * n))


def test_mode_with_a_tail_above_1e_3_is_flagged():
    n = 20
    t87, t50 = _energy_tail(n, 0.87), _energy_tail(n, 0.5)
    assert 1e-3 < t87 < 1e-2 and t50 < 1e-3
    V = np.stack([0.87 ** np.arange(n), 0.5 ** np.arange(n)], axis=1)
    res = EVPResult(np.array([-1.0, -2.0], complex), V, np.zeros(2), "synthetic")
    spurious.flag(res, [("u", np.arange(n).reshape(1, n), [(0, n)])], "note")
    np.testing.assert_allclose(res.tails, [t87, t50], rtol=1e-12)
    assert res.spurious.tolist() == [True, False]


def test_set_aside_mode_more_unstable_by_1e_4_is_said():
    res = EVPResult(np.array([-1.0, -4.0, -9.0], complex), None, np.zeros(3), "synthetic")
    res.set_aside = np.array([-1.0 + 1e-4], complex)
    res.spurious = None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        spurious.check_set_aside(res)
    assert res.set_aside_note, "a removed mode more unstable than the reported one was not said"
    assert any(issubclass(x.category, CorrectnessWarning) for x in w)


def test_zero_eigenvalue_is_not_called_ill_conditioned():
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    L = Q @ np.diag([0.0, 1.0, 2.0, 3.0]) @ Q.T          # L + s I: s = 0, -1, -2, -3
    M = np.eye(4)
    res = solve_dense(L, M)
    i = int(res.order()[0])
    assert abs(res.values[i]) < 1e-12                    # the zero mode is reported first
    spurious.check_conditioning(res, L, M)
    assert res.accuracy_note == "", res.accuracy_note
