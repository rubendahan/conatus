"""Levels of conatus.discretize.families (Hermite and Laguerre axes).

* the degree of a polynomial coefficient on an unbounded axis counts a part of relative size 1e-6
  (the level is 1e-10): 1 + x/2 + 1e-6 He_2(x) is degree 2, its quadratic part is not dropped;
* a Hermite grid whose nodes reach beyond the underflow extent 37 (exp(-y^2/2) below the smallest
  normal double) is refused: 600 points (|y| <= 34.6) are accepted, 1000 (|y| up to 44.7) are not.

Oracles: the definition in _poly_check; the largest Gauss-Hermite node ~ sqrt(2M + 1).
"""
import numpy as np
import pytest

from conatus.discretize.families import _hermite_nodes, _poly_check
from conatus.errors import ResolutionError


def test_small_polynomial_part_sets_the_degree():
    a = np.array([1.0, 0.5, 1e-6, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert _poly_check("c", a, "x") == 2


def test_hermite_grid_beyond_the_underflow_extent_is_refused():
    _hermite_nodes(600)
    with pytest.raises(ResolutionError, match="underflows"):
        _hermite_nodes(1000)
