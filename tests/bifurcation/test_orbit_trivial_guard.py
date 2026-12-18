"""Lot r051b2 (merge regression x f820): the orbit corrector polish and the guard on an
unidentifiable trivial Floquet multiplier.

Oracles independent of Conatus: synthetic multiplier sets whose trivial multiplier and critical
multiplier are known by construction (the guard), and the unit circle x^2 + y^2 = 1, whose
residual is computed here in closed form (the polish).
"""
from types import SimpleNamespace

import numpy as np
import pytest

import conatus.bifurcation.orbits as O
from conatus.bifurcation.driver import POLISH_DROP, ArclengthDriver
from conatus.continuation import ContinuationSettings
from conatus.tolerances import DECLARED


def _pt(mu):
    mu = np.asarray(mu, dtype=complex)
    return SimpleNamespace(data={"multipliers": mu, "trivial_confusion": O._trivial_confusion(mu)})


def _ev(a, b):
    return SimpleNamespace(data={"step_ends": (_pt(a), _pt(b))})


SLOW = 1 - 6.28e-10          # f820's slow spectator, multiplier exp(-2 pi 1e-10)
STABLE = np.exp(-2 * np.pi)


def test_confusion_radius():
    # trivial at 1e-15, spectator at 6.28e-10: separated by far more than TRIVIAL_SEPARATION
    assert O._trivial_confusion(np.array([1 + 1e-15, SLOW, STABLE])) == 0.0
    # trivial at 1.74e-10 ('s scaled corrector), spectator at 6.28e-10: not separable
    r = O._trivial_confusion(np.array([1 + 1.74e-10, SLOW, STABLE]))
    # (1 + 1.74e-10) - 1 is 1.74e-10 to the rounding of 1, not exactly
    assert r == pytest.approx(O.TRIVIAL_SEPARATION * 1.74e-10, rel=1e-6, abs=0) and r > 6.28e-10
    # an exactly neutral mode and the trivial multiplier, both at rounding: no confusion
    assert O._trivial_confusion(np.array([1 + 4e-15, 1 - 2e-15, STABLE])) == 0.0
    assert O._trivial_confusion(np.array([1.0])) == 0.0


def test_false_bpc_from_the_trivial_error_is_unresolved():
    # f820 head, LPC slow spectator, step (5, 6): the trivial error 1.74e-10 then 6.1e-9 passes the
    # spectator; the fold multiplier stays above 1 (13.4 -> 137): no multiplier crosses +1
    why = O._trivial_unidentified(_ev([13.4, 1 + 1.74e-10, SLOW, STABLE],
                                      [137.0, SLOW, 1 + 6.1e-9, STABLE]))
    assert why is not None and why.startswith("trivial multiplier not identified")


def test_genuine_bpc_beside_a_confused_pair_is_resolved():
    # the critical multiplier crosses +1 (1 - 1e-6 -> 1 + 1e-6) far outside the confusion radius
    assert O._trivial_unidentified(_ev([1 - 1e-6, 1 + 1.74e-10, SLOW, STABLE],
                                       [1 + 1e-6, SLOW, 1 + 6.1e-9, STABLE])) is None


def test_crossing_inside_the_radius_is_unresolved():
    # the only crossing multiplier is inside the confusion radius at one end: it cannot be told
    # from the trivial one there
    why = O._trivial_unidentified(_ev([1 - 1e-9, 1 + 2e-10, STABLE],
                                      [1 + 1e-6, 1 + 1e-15, STABLE]))
    assert why is not None


def test_identified_trivial_leaves_the_event_alone():
    assert O._trivial_unidentified(_ev([1 - 1e-6, 1 + 1e-15, SLOW, STABLE],
                                       [1 + 1e-6, 1 - 1e-15, SLOW, STABLE])) is None
    assert O._trivial_unidentified(SimpleNamespace(data={})) is None


def test_constants_declared():
    assert DECLARED["conatus.bifurcation.orbits.TRIVIAL_SEPARATION"].value == O.TRIVIAL_SEPARATION
    assert DECLARED["conatus.bifurcation.driver.POLISH_DROP"].value == POLISH_DROP


def _circle_driver(polish):
    cfg = ContinuationSettings(ds=0.1, ds_min=1e-8, ds_max=0.1, tolerance=1e-6, max_points=3,
                               dp_fd=None)
    return ArclengthDriver(lambda z: np.array([z[0] ** 2 + z[1] ** 2 - 1.0]),
                           lambda z: np.array([[2 * z[0], 2 * z[1]]]), cfg, polish=polish)


def test_polish_restores_rounding_without_counting_iterations():
    z_pred, t = np.array([1.01, 0.1]), np.array([0.0, 1.0])
    z0, _, k0 = _circle_driver(0).correct(z_pred, t)
    z2, rel2, k2 = _circle_driver(2).correct(z_pred, t)
    r0, r2 = abs(z0 @ z0 - 1), abs(z2 @ z2 - 1)     # closed-form residual of the circle
    assert 1e-12 < r0 <= 1e-6                          # the scaled criterion alone stops here
    assert r2 <= 1e-14 and rel2 <= 1e-14               # polish reaches rounding
    assert k2 == k0                                    # step adaptation sees the same count
    assert abs(z2[1] - z_pred[1]) <= 1e-15             # still on the arclength hyperplane
    assert "polish" in _circle_driver(2).explain()
