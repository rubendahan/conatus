"""Known factors of the explicit terms on a line and a half line: their values, not a series on functions that decay.

Before: explicit(Z*dy(q)) with Z = y was wrong by up to 10 % after 1000 steps, without a word (tests/longrun has the runs).
Oracle: closed forms of the products, with q in the space of the axis."""
import itertools
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ConatusError, DiscretizationError, UnderResolvedWarning

N = 48
AXES = {"line": (cn.line(scale=1.0), lambda y: np.exp(-y**2 / 2), lambda y: -y * np.exp(-y**2 / 2)),
        "half line": (cn.half_line(0.0, scale=0.5), lambda y: np.exp(-y), lambda y: -np.exp(-y))}


def run(axis, equation, Z, f_backend="evaluator"):
    m = cn.Model(cn.Box(y=axis), c=0.5)
    m.scalar("q")
    m.given(Z=Z)
    m.equations(equation)
    if hasattr(axis, "start"):
        m.at("wall", "dy(q) = 0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.simulate(N, scheme="RK222", dt=1e-3, f_backend=f_backend)


def numbers(axis, term, explicit="explicit({})"):
    """explicit(term) with Z = y and W = exp(-y^2), those of the two that it holds."""
    m = cn.Model(cn.Box(y=axis))
    m.scalar("q")
    m.given(**{k: f for k, f in {"Z": lambda y: y, "W": lambda y: np.exp(-y**2)}.items() if k in term})
    m.equations(f"dt(q) - lap(q) = {explicit.format(term)}")
    if hasattr(axis, "start"):
        m.at("wall", "dy(q) = 0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.simulate(N, scheme="RK222", dt=1e-3)


TERMS = {"Z*dy(q)": lambda Z, q, d: Z * d, "(Z - c)*dy(q)": lambda Z, q, d: (Z - 0.5) * d,
         "(Z + q)*q": lambda Z, q, d: (Z + q) * q, "Z**2*q": lambda Z, q, d: Z**2 * q,
         "exp(-Z**2)*q": lambda Z, q, d: np.exp(-Z**2) * q, "Z*q*exp(q)": lambda Z, q, d: Z * q * np.exp(q),
         "cos(2*(Z + q))*q": lambda Z, q, d: np.cos(2 * (Z + q)) * q,
         "q/(1 + Z**2)": lambda Z, q, d: q / (1 + Z**2)}
FACTORS = {"y": lambda y: y, "layer": lambda y: 1 + np.exp(-y**2), "tanh": lambda y: np.tanh(y), "constant": lambda y: 2 + 0 * y, "decays": lambda y: np.exp(-y**2),
           "slow": lambda y: 1 / (1 + y**2)}


@pytest.mark.parametrize("term", TERMS)
@pytest.mark.parametrize("name", FACTORS)
@pytest.mark.parametrize("axis", AXES)
def test_the_product_is_that_of_the_functions(axis, name, term):
    ax, q, d = AXES[axis]
    Z = FACTORS[name]
    sim = run(ax, f"dt(q) - lap(q) = explicit({term})", Z)
    sim.initial(q=q, check=False)
    y = np.ravel(sim.coordinate("y"))
    got, right = np.ravel(np.asarray(sim.evaluate(term))), TERMS[term](Z(y), q(y), d(y))
    # the product alone is expanded: a few digits where its poles are near the axis, rounding for a polynomial
    bar = 1e-10 if name in ("y", "constant") and term in ("Z*dy(q)", "(Z - c)*dy(q)", "Z**2*q") else 3e-3
    assert np.abs(got - right).max() < bar


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("term", ["Z*exp(q)", "dy(Z)*q", "exp(q) + Z*q", "exp(q + t) + Z*q", "sin(t)*Z*exp(q)"])
def test_what_is_held_by_a_series_and_does_not_decay_is_refused(axis, term):
    with pytest.raises(DiscretizationError, match="not represent"):
        run(AXES[axis][0], f"dt(q) - lap(q) = explicit({term})", lambda y: y)


@pytest.mark.parametrize("explicit", ["explicit({})", "{}"])
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("term", ["cos(Z)", "tanh(Z)", "Z", "Z + q*q", "W + cos(Z) + q*q", "-2*(Z + q*q)"])
def test_a_source_that_does_not_decay_is_refused(axis, term, explicit):
    """cos(Z) was 3 % (half line) and 23 % (line) wrong, without a word."""
    with pytest.raises(DiscretizationError, match="not represent"):
        numbers(AXES[axis][0], term, explicit)


@pytest.mark.parametrize("term", ["{}*W", "-({}*W - q*q)"])
@pytest.mark.parametrize("axis", AXES)
def test_a_rough_source_is_a_warning(axis, term):
    """A random forcing, as an array: exact at the points of the grid, as in 0.5.2."""
    from conatus.discretize import discretize
    from conatus.reference.evaluate import FieldData
    from conatus.timestep import IVPSolver
    m = cn.Model(cn.Box(y=AXES[axis][0]))
    m.scalar("q")
    m.given(W=lambda y: np.exp(-y**2))
    m.equations(f"dt(q) = {term.format(2.0)}")
    problem = m.simulate(N, scheme="RK222", dt=1e-2).solver.plan.problem
    W = next(f for eq in problem.equations for f in eq.rhs.free_fields() if f.name == "W")
    forcing = np.random.default_rng(3).standard_normal(N)
    with pytest.warns(UnderResolvedWarning, match="between the points"):
        s = IVPSolver(discretize(problem, ncc={W: FieldData(W, forcing)}), "RK222", 1e-3)
    s.set_state({})
    s.run(steps=1)
    sign = 1 if term == "{}*W" else -1                          # q*q is of order dt^3 here
    assert np.abs(np.ravel(s.grid("q")) - sign * 2.0 * 1e-3 * forcing).max() < 1e-7


@pytest.mark.parametrize("axis", AXES)
def test_a_rough_function_that_decays_is_a_warning(axis):
    m = cn.Model(cn.Box(y=AXES[axis][0]))
    m.scalar("q")
    m.given(F=lambda y: np.exp(-0.5 * y**2) * np.sign(np.sin(40 * y)))
    m.equations("dt(q) = F")
    with pytest.warns(UnderResolvedWarning, match="between the points"):
        sim = m.simulate(N, scheme="RK222", dt=1e-2)
    sim.run(steps=10)
    y = np.ravel(sim.coordinate("y"))
    assert np.abs(np.ravel(sim.grid("q")) - 0.1 * np.exp(-0.5 * y**2) * np.sign(np.sin(40 * y))).max() < 1e-10


def pulse(axis):
    """dt(q) = exp(-(y - 2 - t)^2), from rest."""
    m = cn.Model(cn.Box(y=AXES[axis][0]))
    m.scalar("q")
    m.given(Z=lambda y: y)
    m.equations("dt(q) = exp(-(Z - 2 - t)**2)")
    return m.simulate(64, scheme="RK443", dt=0.05).initial(q=lambda y: 0 * y, check=False)


@pytest.mark.filterwarnings("ignore::conatus.errors.UnderResolvedWarning")
@pytest.mark.parametrize("axis", AXES)
def test_a_source_that_moves_is_judged_over_the_run(axis):
    """Right up to t = 1, though the pulse leaves the line near t = 8; the run that takes it there is refused."""
    from math import erf
    sim = pulse(axis)
    sim.run(until=1.0)
    y = np.ravel(sim.coordinate("y"))
    exact = np.array([np.sqrt(np.pi) / 2 * (erf(v - 2) - erf(v - 3)) for v in y])
    assert np.abs(np.ravel(sim.grid("q")) - exact).max() < 1e-5
    if axis == "line":
        with pytest.raises(DiscretizationError, match="shorter run"):
            sim.run(until=20.0)
        assert sim.t == pytest.approx(1.0)


def test_a_source_that_moves_is_judged_during_single_steps():
    """Read every 100 steps: a small tail at t = 5 (about 3e-7), then the pulse is outside the points at t = 10 and 15."""
    sim = pulse("line")
    with pytest.warns(UnderResolvedWarning, match="under-resolved along y") as said:
        for _ in range(301):
            sim.solver.step()
    tails = [float(str(w.message).split("relative tail ")[1].split()[0]) for w in said if "in an explicit term" in str(w.message)]
    assert len(tails) == 2 and tails[0] < 1e-5 and tails[1] > 1e-2, tails


@pytest.mark.parametrize("axis", AXES)
def test_a_source_is_judged_whole(axis):
    """The two terms do not decay, their difference does."""
    sim = numbers(AXES[axis][0], "tanh(Z + 1) - tanh(Z) + q*q")
    sim.initial(q=AXES[axis][1], check=False)
    y = np.ravel(sim.coordinate("y"))
    right = np.tanh(y + 1) - np.tanh(y) + AXES[axis][1](y)**2
    assert np.abs(np.ravel(np.asarray(sim.evaluate("tanh(Z + 1) - tanh(Z) + q*q"))) - right).max() < 3e-3


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("term", ["Z*q(y=0)", "Z*integ(q)", "Z*(1 + q(y=0))*q(y=0)", "-0.5*Z*q(y=0)**2", "Z*(W + q(y=0) - integ(q))",
                                  "Z*(1e9*W + q(y=0))", "Z*(q + q(y=0))", "dy(Z*q(y=0))*q", "Z*exp(q(y=0))", "exp(Z*q(y=0))", "exp(-Z*q(y=0))", "(Z*q(y=0) + q)*W"])
def test_a_factor_times_a_number_of_the_unknown_must_decay(axis, term):
    """Such a product does not decay with q: Z*q(y=0) was 31 % (line) and 54 % (half line) wrong, without a word."""
    with pytest.raises(DiscretizationError, match="not represent"):
        numbers(AXES[axis][0], term)


@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("term", ["W*q(y=0)", "W*integ(q)", "Z*W*q(y=0)", "Z*q*q(y=0)", "Z*integ(q)*dy(q)", "(Z + q(y=0))*q"])
def test_a_product_that_decays_is_right_with_a_number_of_the_unknown(axis, term):
    ax, q, d = AXES[axis]
    sim = numbers(ax, term)
    sim.initial(q=q, check=False)
    y = np.ravel(sim.coordinate("y"))
    at, total = 1.0, np.sqrt(2 * np.pi) if axis == "line" else 1.0
    Z, W = y, np.exp(-y**2)
    right = {"W*q(y=0)": W * at, "W*integ(q)": W * total, "Z*W*q(y=0)": Z * W * at, "Z*q*q(y=0)": Z * q(y) * at,
             "Z*integ(q)*dy(q)": Z * total * d(y), "(Z + q(y=0))*q": (Z + at) * q(y)}[term]
    assert np.abs(np.ravel(np.asarray(sim.evaluate(term))) - right).max() < 3e-3 * np.abs(right).max()


@pytest.mark.parametrize("sign", ["", "-"])
@pytest.mark.parametrize("axis, term", [("line", "exp(-Z**2)*exp({}Z**2*q(y=0))"), ("half line", "exp(-Z)*exp({}Z*q(y=0))")])
def test_a_number_of_the_unknown_is_judged_with_both_signs(axis, term, sign):
    """It decays or grows with the sign and the size of q(y=0), which are not known when the solver is built."""
    with pytest.raises(DiscretizationError, match="of both signs"):
        numbers(AXES[axis][0], term.format(sign))


@pytest.mark.parametrize("K", ["1", "1e9", "1e14"])
@pytest.mark.parametrize("axis", AXES)
def test_the_rounding_of_a_large_constant_is_not_a_tail(axis, K):
    m = cn.Model(cn.Box(y=AXES[axis][0]))
    m.scalar("q")
    m.given(G=AXES[axis][1])                                     # one function of the axis: no tail
    m.equations(f"dt(q) - lap(q) = explicit(({K} + q(y=0))*G)")
    if axis == "half line":
        m.at("wall", "dy(q) = 0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        m.simulate(N, scheme="RK222", dt=1e-3)


@pytest.mark.parametrize("axis", AXES)
def test_a_wall_value_that_depends_on_the_other_axis(axis):
    """q(y=0) is a function of x: W*q(y=0) decays along y, Z*q(y=0) does not."""
    def build(term):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=AXES[axis][0]))
        m.scalar("q")
        m.given(**({"Z": lambda y: y} if "Z" in term else {"W": lambda y: np.exp(-y**2)}))
        m.equations(f"dt(q) - lap(q) = explicit({term})")
        if axis == "half line":
            m.at("wall", "dy(q) = 0")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return m.simulate((16, N), scheme="RK222", dt=1e-3)
    build("W*q(y=0)")
    with pytest.raises(DiscretizationError, match="not represented along the unbounded axis y"):
        build("Z*q(y=0)")


@pytest.mark.parametrize("axis", AXES)
def test_the_adjoint_holds_every_factor_by_its_series(axis):
    from conatus.adjoint.rhs_transpose import LinearizedRHS
    ax = AXES[axis][0]
    with pytest.raises(ConatusError, match="a factor that decays"):
        LinearizedRHS(run(ax, "dt(q) - lap(q) = explicit(Z*q)", lambda y: y).solver)
    LinearizedRHS(run(ax, "dt(q) - lap(q) = explicit(Z*q)", lambda y: np.exp(-y**2)).solver)


def turning(axis, scheme="RK222", dt=1e-2, Z=lambda y: y, a=1.3, w=3.0):
    """dt(q) + 0.2 q = cos(a Z + w t) q: two parameters and the time in one factor."""
    m = cn.Model(cn.Box(y=AXES[axis][0]), a=a, w=w)
    m.scalar("q")
    m.given(Z=Z)
    m.equations("dt(q) + 0.2*q = explicit(cos(a*Z + w*t)*q)")
    return m.simulate(64, scheme=scheme, dt=dt).initial(q=AXES[axis][1], check=False)


@pytest.mark.parametrize("scheme, order", [("RK222", 2), ("RK443", 3), ("SBDF2", 2), ("CNAB2", 2)])
@pytest.mark.parametrize("axis", AXES)
def test_the_time_in_a_factor_is_that_of_each_stage(axis, scheme, order):
    """The values of the factor were kept from the first call: 38 to 55 % wrong at t = 1. A time read at the wrong stage
    would show in the order, read between the runs: the error of the 64 modes, the same in all of them, is 2.6e-6 on the half
    line and hides that of RK443."""
    runs = []
    for steps in (40, 80, 160):
        sim = turning(axis, scheme, 1.0 / steps)
        sim.run(steps=steps)
        y = np.ravel(sim.coordinate("y"))
        exact = AXES[axis][1](y) * np.exp(-0.2 + (np.sin(1.3 * y + 3.0) - np.sin(1.3 * y)) / 3.0)
        runs.append(np.ravel(sim.grid("q")))
    assert np.abs(runs[-1] - exact).max() < 1e-3
    changes = [np.abs(b - a).max() for a, b in itertools.pairwise(runs)]
    assert np.log2(changes[0] / changes[1]) > order - 0.3, changes


@pytest.mark.parametrize("axis", AXES)
def test_a_live_solver_reads_its_parameters_and_keeps_its_data(axis):
    size = [1.0]

    def Z(y):
        return size[0] * y

    solver = turning(axis, Z=Z).solver
    first = solver.F(solver.X, 0.3).copy()
    assert np.abs(solver.F(solver.X, 0.4) - first).max() > 1e-3
    solver.plan.params["a"] = 0.4
    changed = solver.F(solver.X, 0.3).copy()
    fresh = turning(axis, a=0.4).solver
    assert np.abs(changed - fresh.F(fresh.X, 0.3)).max() < 1e-13 < np.abs(changed - first).max()
    assert "read when this solver was built" in solver.explain(full=True)
    size[0] = 2.0                                  # as its matrices, the solver keeps the function it was built with
    solver.plan.params["a"] = 1.3
    assert np.abs(solver.F(solver.X, 0.3) - first).max() < 1e-13
    new = turning(axis, Z=Z).solver
    assert np.abs(new.F(new.X, 0.3) - first).max() > 1e-3


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("axis", AXES)
def test_the_judgement_of_a_factor_with_the_time_knows_no_unit(axis, unit):
    """Times are written in ``unit`` seconds. sin(pi*t) is zero at every whole t, exp(-t) small at a late one."""
    def build(term):
        m = cn.Model(cn.Box(y=AXES[axis][0]), w=np.pi / unit, r=1 / unit)
        m.scalar("q")
        m.given(Z=lambda y: np.exp(-y**2 / 2))
        m.equations(f"dt(q) + r*q = explicit(r*({term}))")
        return m.simulate(64, scheme="RK222", dt=0.5 * unit)

    for term in ("sin(w*t)*exp(q) + Z*q", "exp(-r*t)*exp(q) + Z*q", "exp(q + r*t) + Z*q", "exp(q*cos(w*t)) + Z*q"):
        with pytest.raises(DiscretizationError, match="not represent"):
            build(term)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnderResolvedWarning)
        build("sin(w*t)*Z*exp(q) + exp(r*t)*Z*q")            # overflows at the late times: skipped there, right before


def test_a_parameter_without_a_value_is_refused():
    from conatus.discretize.explicit_factors import parameter_values
    from conatus.errors import ParameterError
    from conatus.ir import Parameter
    a, b = Parameter("a", 2.0), Parameter("b")
    assert parameter_values(a * b, {"b": 1.5}) == (("a", "2.0"), ("b", "1.5"))
    with pytest.raises(ParameterError, match="no value for parameter b"):
        parameter_values(a * b, {"a": 1.0})


def fine(term, Z, N):
    m = cn.Model(cn.Box(y=cn.half_line(0.0, scale=0.5)))
    m.scalar("q")
    m.given(Z=Z)
    m.equations(f"dt(q) - lap(q) - Z*dy(q) = explicit({term})" if term else "dt(q) - lap(q) - Z*dy(q) = 0")
    m.at("wall", "dy(q) = 0")
    return m.simulate(N, scheme="RK222", dt=1e-3).initial(q=lambda y: np.exp(-y**2), check=False)


def test_a_given_function_is_read_on_the_grid_of_the_products_only_when_a_product_needs_it():
    """N = 256: the 384 points of the products are beyond double precision; the implicit term never uses them."""
    fine("", lambda y: y, 256).run(steps=2)

    def table(y):                                  # the 32 points end at 55.9, the 48 of the products near 87
        if np.max(y) > 60:
            raise ValueError("outside the table")
        return y

    fine("", table, 32).run(steps=2)
    with pytest.raises(DiscretizationError, match="the grid of the products along y"):
        fine("Z*q", lambda y: y, 256)
