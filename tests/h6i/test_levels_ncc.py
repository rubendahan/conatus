"""NCC truncation levels of conatus.discretize.ultraspherical._ncc_coeffs: no coefficient is
accepted or truncated silently.

* the rounding test reads the last three coefficients: a tail 1e-3 at a[-3] followed by two zeros
  is not rounding, it is refused;
* a tail 5x its declared rounding floor is judged (refused); at the floor it is rounding, said;
* the cutoff is relative to the variation, max |a[1:]|: U = 1e8 + variation keeps its variation;
* the reported tail is relative to the variation: a tail of 1e-9 is reported as 1e-9;
* the rounding of the mean is OFFSET_ROUNDING eps |a_0|: a real tail 1e-7 beside a mean of 1e8 is
  refused; beside a mean of 1e9 it is within that rounding, accepted with a warning.

Oracle: the definitions in the docstring of _ncc_coeffs (NCC_TAIL_TOL = 1e-8), on synthetic
coefficient arrays whose tails are set by hand.
"""
import numpy as np
import pytest

from conatus.discretize.ultraspherical import _ncc_coeffs
from conatus.errors import DiscretizationError, UnderResolvedWarning


def test_rounding_window_is_three_coefficients():
    a = np.array([0.3, 1.0, 0.5, 0.1, 1e-3, 0.0, 0.0])
    with pytest.raises(DiscretizationError, match="not resolved"):
        _ncc_coeffs(a, "U", None, floor=1e-12)


def test_tail_above_the_rounding_floor_is_judged():
    a = np.array([0.3, 1.0, 0.5, 0.1, 5e-8, 5e-8, 5e-8])
    with pytest.raises(DiscretizationError, match="not resolved"):
        _ncc_coeffs(a, "U", None, floor=1e-8)
    _, rep = _ncc_coeffs(a, "U", None, floor=1e-7)          # at the floor: rounding, said
    assert rep.rounding == 1e-7


def test_cutoff_is_relative_to_the_variation():
    a = np.array([1e8, 1.0, 0.1, 1e-3, 1e-10, 1e-10, 1e-10])
    kept, rep = _ncc_coeffs(a, "U", 1e-4)
    assert kept.size == 4 and rep.n_coeffs == 4, kept
    assert rep.dropped_max == pytest.approx(1e-10)


def test_reported_tail_is_relative_to_the_variation():
    a = np.array([1e8, 1.0, 0.1, 1e-9, 1e-9, 1e-9])
    _, rep = _ncc_coeffs(a, "U", None)
    assert rep.tail == pytest.approx(1e-9, rel=1e-12)


def test_rounding_of_the_mean_is_eps_times_the_mean():
    """Mean C: its rounding is OFFSET_ROUNDING eps C (0.5.3; 1e3 eps C before, silent). Mean 100, 8.9e-14,
    and mean 1e8, 8.9e-8: a tail 1e-7 of the variation is above it and above NCC_TAIL_TOL: refused.
    Mean 1e9: 8.9e-7, the tail is within it: accepted with a warning."""
    for mean in (100.0, 1e8):
        a = np.array([mean, 1.0, 0.5, 0.1, 1e-7, 1e-7, 1e-7])
        with pytest.raises(DiscretizationError, match="not resolved"):
            _ncc_coeffs(a, "U", None)
    b = np.array([1e9, 1.0, 0.5, 0.1, 1e-7, 1e-7, 1e-7])
    with pytest.warns(UnderResolvedWarning, match="cannot be judged"):
        _, rep = _ncc_coeffs(b, "U", None)
    assert rep.rounding > 0 and rep.hidden
