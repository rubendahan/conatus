"""The run-time resolution check of the time steppers, and the metric check of coordinate maps.

* an under-resolved unknown is judged and named whatever its size relative to the largest unknown,
  down to the round-off floor 1e-12 (1e-6 and 1e-10 of the other unknown are judged);
* a coordinate map whose metric is not resolved by its Chebyshev expansion is refused (the
  built-in maps have smooth metrics: reachable through a user subclass).

Oracles: geometric coefficients c_n = r^n (closed-form envelope tail); the Chebyshev coefficients
of 1 + |xi| decay like 1/k^2 and never fall to the metric tail level on 32 terms.
"""
import warnings

import numpy as np
import pytest

from conatus.discretize import discretize
from conatus.errors import ResolutionError
from conatus.ir import IVP, CartesianCoordinates, Chebyshev, Domain, Field, dt, interp, lap, lift
from conatus.ir.maps import CoordinateMap
from conatus.timestep import IVPSolver


def _two_heat_plan(N):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    b = Chebyshev(x, N, (-1, 1), dealias=1.5)
    D = Domain(cs, [b])
    D0 = D.without(x)
    u, v = Field("u", D), Field("v", D)
    taus = [Field(f"t{i}", D0) for i in range(4)]
    pb = IVP([u, v, *taus], name="two heat")
    pb.add_equation((dt(u) - lap(u) + lift(taus[0], b, -1) + lift(taus[1], b, -2), 0))
    pb.add_equation((dt(v) - lap(v) + lift(taus[2], b, -1) + lift(taus[3], b, -2), 0))
    pb.add_equation((interp(u, x, "left"), 0))
    pb.add_equation((interp(u, x, "right"), 0))
    pb.add_equation((interp(v, x, "left"), 0))
    pb.add_equation((interp(v, x, "right"), 0))
    return discretize(pb), u, v


@pytest.mark.parametrize("size", [1.0, 1e-6, 1e-10])
def test_run_time_check_judges_a_small_unknown(size):
    """u = 0.3^n (resolved), v = size x 0.8^n on N = 30: v's tail 0.8^27 / 0.8 = 3.0e-3 is above
    the run-time level 1e-3 whatever its size above the 1e-12 round-off floor: v is named."""
    N = 30
    plan, u, v = _two_heat_plan(N)
    s = IVPSolver(plan, "SBDF1", 1e-3)
    parts = [0.3 ** np.arange(N) if w is u else size * 0.8 ** np.arange(N) if w is v else np.zeros(sh)
             for w, sh in zip(s.system.variables, s.system.var_shapes, strict=True)]
    s.X = s.system.gather_state(parts)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        s._check_tails()
    note = getattr(s, "_tail_note", "") or ""
    assert "v along x" in note and f"tail {0.8 ** 27 / 0.8:.1e}" in note, note
    assert "u along x" not in note


class _Kink(CoordinateMap):
    """y = L xi with a metric 1 + |xi| that is not smooth at 0 (a user map with a kink)."""

    def metric(self, xi):
        return 1.0 + np.abs(np.asarray(xi, float))


def test_unresolved_metric_is_refused():
    with pytest.raises(ResolutionError, match="not resolved"):
        _Kink(1.0).metric_coeffs(32)
