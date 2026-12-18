"""continue_equilibria from a start point with a state component that is zero up to rounding (hunt
7G).

wip/r051 ('s per-row scale) took |x0_j| as the unit of component j with no rounding guard: a
decoupled w = 1e-23 beside x = 1 became its own unit and the start was refused ("starting point is
not converged: |H|/scale = 8.33e+06"; 8.3 at 1e-17, 0.16 at 1.8e-16), and a pitchfork start
x = 1e-20 at p = -1 was refused by 0.33. 0.5.0 accepted all of them. The units now come from
driver.state_units (D7: a zero state takes the step scale ds_max).

Oracles, closed form: x' = p - x^2 has a fold at p = 0 (x = 0); x' = p x - x^3 has a branch point
at p = 0 (x = 0). r(x) = (x + 0.1)^2 - x^2 - 0.2 x - 0.01 is 0 in exact arithmetic and 1.75e-16 in
floating point at x = 1. Control: a start that is off by its own size (w0 = 1e-3, 1e-12 with r = 0)
is still refused."""
import numpy as np
import pytest

from conatus.bifurcation import continue_equilibria, ir_system, ode_problem
from conatus.errors import ConvergenceError
import conatus.expert as X


def _r(x):
    return (x + 0.1) * (x + 0.1) - x * x - 0.2 * x - 0.01


def _cfg():
    return X.ContinuationSettings(ds=0.05, ds_min=1e-8, ds_max=0.2, tolerance=1e-10, max_points=80)


def _fold(r=_r):
    pb = ode_problem(["x", "w"], {"p": 1.0},
                     lambda V, P: [P["p"] - V["x"] * V["x"], -V["w"] + r(V["x"])], "fold+w")
    return ir_system(pb, ["p"])


def _events_at_zero(cv, kind):
    got = [e for e in cv.events_of(kind) if e.converged]
    assert got, f"no converged {kind}: {[(e.kind, e.converged) for e in cv.events]}"
    return [abs(float(e.point.z[-1])) for e in got]


@pytest.mark.parametrize("w0", [0.0, 1e-23, 1e-17, _r(1.0)])
def test_fold_from_a_component_at_rounding_level(w0):
    cv = continue_equilibria(_fold(), np.array([1.0, w0]), "p", _cfg(), direction=-1,
                             marginal_tol=1e-9, bounds=(-0.5, 2.0))
    assert max(_events_at_zero(cv, "fold")) <= 1e-8


@pytest.mark.parametrize("x0", [0.0, 1e-20, 1e-30])
def test_branch_point_from_a_state_at_rounding_level(x0):
    pb = ode_problem(["x", "y"], {"p": -1.0},
                     lambda V, P: [P["p"] * V["x"] - V["x"] ** 3, -V["y"]], "pitch")
    cv = continue_equilibria(ir_system(pb, ["p"]), np.array([x0, 0.0]), "p", _cfg(), direction=1,
                             marginal_tol=1e-9, bounds=(-1.5, 1.0))
    assert max(_events_at_zero(cv, "branch point")) <= 1e-8


@pytest.mark.parametrize("w0", [1e-3, 1e-12])
def test_start_off_by_its_own_size_is_still_refused(w0):
    # control: w' = -w with w0 above rounding level of x = 1 is a genuine, unconverged state
    with pytest.raises(ConvergenceError, match="starting point is not converged"):
        continue_equilibria(_fold(lambda x: 0.0 * x), np.array([1.0, w0]), "p", _cfg(),
                            direction=-1, marginal_tol=1e-9, bounds=(-0.5, 2.0))


@pytest.mark.parametrize("P0, k", [(1e10, 1e-6), (1e14, 1.0), (1e6, 1e-12), (1.0, 1e-6)])
def test_small_genuine_state_beside_a_large_parameter_is_corrected(P0, k):
    # x' = p - P0 (x / k)^2: x = k sqrt(p / P0). The state is at rounding level of p but is the
    # solution: units ds_max there accepted Euler-predicted points (error 4.2e-3, 0 iterations)
    cfg = X.ContinuationSettings(ds=0.02 * P0, ds_min=1e-8 * P0, ds_max=0.1 * P0, tolerance=1e-10,
                                 max_points=200)
    pb = ode_problem(["x"], {"p": P0}, lambda V, P: [P["p"] - P0 * (V["x"] / k) ** 2], "fold")
    cv = continue_equilibria(ir_system(pb, ["p"]), np.array([k]), "p", cfg, marginal_tol=1e-30,
                             bounds=(0.5 * P0, 6.0 * P0))
    p = cv.column("p")
    x = np.array([q.z[0] for q in cv.points])
    assert p.max() > 5 * P0
    assert np.abs(x / (k * np.sqrt(p / P0)) - 1).max() <= 1e-8
