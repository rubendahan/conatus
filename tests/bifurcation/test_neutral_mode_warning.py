"""A curve whose Jacobian is singular at every point (a free phase, a conserved quantity) is announced.

There the sign of the zero eigenvalue is rounding, and converged events come where nothing crosses
(0.5.2: branch points at 1.489 and 2.151 for one at 1.5). The two remedies of the message are run too.
Oracle: x^2 + y^2 = p is a circle of equilibria, z crosses at p = 1.5.
"""
import warnings

import numpy as np
import pytest

import conatus.expert as C
from conatus.bifurcation import continue_equilibria
from conatus.bifurcation.system import DynamicalSystem

TEXT = "an eigenvalue stays zero on the whole curve"


def _run(names, rhs, start, p0, unit=1.0):
    return _follow(C.ir_system(C.ode_problem(names, {"p": p0}, rhs), ["p"]), start, unit)


def _follow(system, start, unit=1.0, tolerance=1e-10, ds=0.1, bounds=(0.2, 2.5), max_points=60):
    cfg = C.ContinuationSettings(ds=ds, ds_min=1e-9, ds_max=ds, tolerance=tolerance, max_points=max_points)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        curve = continue_equilibria(system, np.asarray(start, float), "p", cfg, marginal_tol=1e-9 * unit,
                                    bounds=bounds)
    return curve, sum(TEXT in str(w.message) for w in seen)


def _circle(pull, unit=1.0):
    p0, a = 0.5, 0.7
    x0, y0 = np.sqrt(p0) * np.cos(a), np.sqrt(p0) * np.sin(a)

    def rhs(X, P):
        x, y, z, p = X["x"], X["y"], X["z"], P["p"]
        g, phase = p - x * x - y * y, pull * (x0 * y - y0 * x) / p0
        return [unit * (g * x + phase * y), unit * (g * y - phase * x), unit * ((p - 1.5) * z - z ** 3)]
    return _run(["x", "y", "z"], rhs, [x0, y0, 0.0], p0, unit)


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
def test_a_circle_of_equilibria_is_announced_once_in_every_time_unit(unit):
    assert _circle(0.0, unit)[1] == 1


def test_a_term_that_brings_the_phase_back_gives_the_one_event():
    curve, said = _circle(1.0)
    assert said == 0
    assert [(e.kind, e.converged) for e in curve.events] == [("branch point", True)]
    assert abs(float(curve.events[0].point.z[-1]) - 1.5) < 1e-8


def test_the_line_without_the_phase_gives_the_one_event():
    curve, said = _run(["x", "z"], lambda X, P: [(P["p"] - X["x"] * X["x"]) * X["x"],
                                                 (P["p"] - 1.5) * X["z"] - X["z"] ** 3], [np.sqrt(0.5), 0.0], 0.5)
    assert said == 0
    assert [(e.kind, e.converged) for e in curve.events] == [("branch point", True)]
    assert abs(float(curve.events[0].point.z[-1]) - 1.5) < 1e-8


def test_a_conserved_quantity_is_announced():
    """x' = -p x + y, y' = p x - y: x + y is kept."""
    assert _run(["x", "y"], lambda X, P: [X["y"] - P["p"] * X["x"], P["p"] * X["x"] - X["y"]],
                [1.0, 0.5], 0.5)[1] == 1


@pytest.mark.parametrize("slow, fast", [(1e-10, 1.0), (1e-10, 1e12), (1e-3, 1e8)])
def test_a_slow_rate_is_not_a_neutral_one(slow, fast):
    """A decoupled rate 1e-10 beside 1e12 is known to its digits."""
    assert _run(["x", "y", "z"], lambda X, P: [(P["p"] - 1.5) * X["x"] - X["x"] ** 3, -slow * X["y"],
                                               -fast * X["z"]], [0.0, 0.0, 0.0], 0.5)[1] == 0


def _ring(jacobian=True):
    """x^2 + y^2 = p and a mode z that feels the radius, as plain functions."""
    def f(u, P):
        x, y, z = u
        g = P["p"] - x * x - y * y
        return np.array([g * x, g * y, (P["p"] - 1.5 - 0.7 * g) * z - z ** 3])

    def jac(u, P):
        x, y, z = u
        g = P["p"] - x * x - y * y
        return np.array([[g - 2 * x * x, -2 * x * y, 0], [-2 * x * y, g - 2 * y * y, 0],
                         [1.4 * x * z, 1.4 * y * z, P["p"] - 1.5 - 0.7 * g - 3 * z * z]])
    return DynamicalSystem.from_callables(f, 3, {"p": 0.5}, jac=jac if jacobian else None, fd_x=1e-5, fd_p=1e-6)


@pytest.mark.parametrize("angle", [0.7, 0.0, 1e-9, np.pi / 2])
@pytest.mark.parametrize("tolerance", [1e-10, 1e-8, 1e-6])
def test_the_tolerance_of_the_curve_and_a_phase_on_an_axis_do_not_hide_it(tolerance, angle):
    """The points are known to the tolerance only; on an axis a row of the Jacobian is rounding."""
    start = np.sqrt(0.5) * np.array([np.cos(angle), np.sin(angle), 0.0])
    assert _follow(_ring(), start, tolerance=tolerance)[1] == 1


def test_the_check_adds_no_warning_of_its_own(monkeypatch):
    """The factorization of a singular Jacobian must not reach the user as a message of SciPy."""
    from conatus.bifurcation import _neutral, equilibria
    inside, real = [], _neutral.always_neutral

    def watched(*args):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            said = real(*args)
        inside.append((said, [str(w.message) for w in seen]))
        return said
    monkeypatch.setattr(equilibria, "always_neutral", watched)
    _follow(_ring(), [np.sqrt(0.5), 0.0, 0.0])
    _run(["x", "w"], lambda X, P: [(P["p"] - 1.5) * X["x"] - X["x"] ** 3, 0 * X["w"]], [0.0, 0.3], 0.5)
    assert inside == [(True, []), (True, [])]


def test_a_jacobian_by_finite_differences_is_enough():
    assert _follow(_ring(jacobian=False), np.sqrt(0.5) * np.array([np.cos(0.7), np.sin(0.7), 0.0]))[1] == 1


@pytest.mark.parametrize("tolerance", [1e-10, 1e-8])
def test_a_clamped_beam_on_a_fine_grid_is_not_announced(tolerance):
    """300 points: the slowest rate is 500, the fastest 1.3e11. The slowest is known to 1e-4."""
    n = 300
    A = 6 * np.eye(n) - 4 * (np.eye(n, k=1) + np.eye(n, k=-1)) + np.eye(n, k=2) + np.eye(n, k=-2)
    A[0, 0] = A[-1, -1] = 7
    A *= -(n + 1.0) ** 4
    D = (np.eye(n, k=1) + np.eye(n, k=-1) - 2 * np.eye(n)) * (n + 1.0) ** 2
    beam = DynamicalSystem.from_callables(
        lambda u, P: A @ u - P["p"] * (D @ u) + 100 - u ** 3, n, {"p": 1.0},
        jac=lambda u, P: A - P["p"] * D - np.diag(3 * u ** 2), dfdp=lambda u, P, name: -D @ u, fd_x=1e-5)
    u = np.zeros(n)
    for _ in range(6):
        u = u - np.linalg.solve(beam.J(u), beam.G(u))
    curve, said = _follow(beam, u, tolerance=tolerance, ds=5.0, bounds=(0.0, 80.0), max_points=4)
    assert len(curve.points) >= 3 and said == 0


@pytest.mark.parametrize("seed", range(3))
def test_dense_rates_from_1_to_1e10_are_not_announced(seed):
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((5, 5)) + 2 * np.eye(5)
    W = np.linalg.inv(V)
    A, c, w = V @ np.diag([-1.0, -30.0, -1e4, -1e7, -1e10]) @ W, V[:, 0], W[0]
    system = DynamicalSystem.from_callables(
        lambda u, P: A @ u + c * (P["p"] * (w @ u) - (w @ u) ** 3 + 0.2), 5, {"p": 0.0},
        jac=lambda u, P: A + np.outer(c, w) * (P["p"] - 3 * (w @ u) ** 2),
        dfdp=lambda u, P, name: c * (w @ u), fd_x=1e-5)
    u = np.zeros(5)
    for _ in range(30):
        u = u - np.linalg.solve(system.J(u), system.G(u))
    assert _follow(system, u, tolerance=1e-8, bounds=(-1.0, 2.5))[1] == 0


@pytest.mark.parametrize("n", [60, 300])
def test_the_measure_does_not_depend_on_the_units(n):
    """One unit per grid value of a clamped beam: Ruiz's sweeps alone went from 5e7 eps to 60 eps at n = 300."""
    from conatus.bifurcation._neutral import _smallest_singular, _unit_scales
    A = 6 * np.eye(n) - 4 * (np.eye(n, k=1) + np.eye(n, k=-1)) + np.eye(n, k=2) + np.eye(n, k=-2)
    A[0, 0] = A[-1, -1] = 7
    seen = []
    for seed in range(4):
        unit = 10.0 ** np.random.default_rng(seed).uniform(-6, 6, n) if seed else np.ones(n)
        J = A * unit / unit[:, None]
        r, c = _unit_scales(np.abs(J))
        B = J * r[:, None] * c
        seen.append(_smallest_singular(B, 6)[0][0])
        assert abs(seen[-1] / np.linalg.svd(B, compute_uv=False)[-1] - 1) < 1e-4
    assert np.ptp(seen) < 1e-3 * seen[0]
