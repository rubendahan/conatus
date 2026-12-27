"""The coefficient of the divergence tau follows the value of the viscosity, however it is written, at the
values of the parameters and with the data that the plan uses, on a mapped domain too."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize.divergence_tau import DIVERGENCE_TAU_LIMIT
from conatus.errors import CorrectnessWarning
from conatus.expert import FieldData, IVPSolver, discretize

N = (64, 24)
RA, PR = 1e8, 0.7
FREE_FALL = (PR / RA) ** 0.5            # viscosity in free-fall units


def alphas(problem):
    return sorted(r.ratio()[0] for r in problem.divergence_taus.values())


def by_hand(visc, half=1.0, Nz=24, b=1.0):
    return b * half ** 3 / (visc * Nz ** 3 * DIVERGENCE_TAU_LIMIT)


def channel(visc, given=None, functions=None, thermal=False, **par):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), **par)
    m.velocity("u")
    m.pressure("p")
    for name, f in (functions or {}).items():
        m.function(name, f)
    if given:
        m.given(**given)
    if thermal:
        m.scalar("T")
        m.equations(f"dt(u) - {visc}*lap(u) + grad(p) - T*ez = -u@grad(u)", "div(u) = 0",
                    "dt(T) - 1/sqrt(Ra*Pr)*lap(T) = -u@grad(T)")
        m.at("bottom", u=0, T=1)
        m.at("top", u=0, T=0)
    else:
        m.equations(f"dt(u) - {visc}*lap(u) + grad(p) = 0", "div(u) = 0")
        m.at("walls", u=0)
    return m


# the factor of lap(u) as written, its parameters, its value
WRITTEN = {
    "sqrt(Pr/Ra)": (dict(Pr=PR, Ra=RA), FREE_FALL),
    "(Pr/Ra)**0.5": (dict(Pr=PR, Ra=RA), FREE_FALL),
    "sqrt(Pr)/sqrt(Ra)": (dict(Pr=PR, Ra=RA), FREE_FALL),
    "Pr**0.5*Ra**-0.5": (dict(Pr=PR, Ra=RA), FREE_FALL),
    "1/Re": (dict(Re=1e4), 1e-4),
    "Ra**-0.5": (dict(Ra=RA), 1e-4),
    "exp(-s)": (dict(s=9.0), np.exp(-9.0)),
    "(a + b)": (dict(a=1e-4, b=2e-4), 3e-4),
    "2*nu*(1 - b**2)": (dict(nu=1e-4, b=0.5), 1.5e-4),
}


@pytest.mark.parametrize("visc", WRITTEN)
def test_any_function_of_the_parameters_is_read(visc):
    par, value = WRITTEN[visc]
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        got = channel(visc, **par).compile(N).problem
    assert alphas(got) == pytest.approx([by_hand(value)], rel=1e-12)
    assert alphas(got) == pytest.approx(alphas(channel("nu", nu=value).compile(N).problem), rel=1e-12)
    assert len(got.plain_divergence_tau) == 1          # the equations hold it


# with given fields; the smallest value on the grid and the walls, by hand
FIELDS = {
    "nu*rho": (dict(rho=lambda z: 2 + z), 1e-4),
    "nu/rho": (dict(rho=lambda z: 2 + z), 1e-4 / 3),
    "nu*sqrt(rho)": (dict(rho=lambda z: 5 + 4 * z), 1e-4),
    "nu*exp(rho)": (dict(rho=lambda z: z), 1e-4 * np.exp(-1.0)),
    "nu*(rho + 1)": (dict(rho=lambda z: 2 + z), 2e-4),
}


@pytest.mark.parametrize("visc", FIELDS)
def test_functions_of_given_fields_are_read(visc):
    given, smallest = FIELDS[visc]
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        got = channel(visc, given=given, nu=1e-4).compile(N).problem
    assert alphas(got) == pytest.approx([by_hand(smallest)], rel=1e-9)


def test_user_function_is_read():
    got = channel("nu*K(rho)", given={"rho": lambda z: 2 + z}, functions={"K": lambda r: r ** 2}, nu=1e-4)
    assert alphas(got.compile(N).problem) == pytest.approx([by_hand(1e-4)], rel=1e-9)


def test_explicit_part_is_subtracted():
    """lap(u) implicit, all but sqrt(Pr/Ra) of it taken back on the right."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), Pr=PR, Ra=RA)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - lap(u) = -explicit((1 - sqrt(Pr/Ra))*lap(u))", "div(u) = 0")
    m.at("walls", u=0)
    assert alphas(m.compile(N).problem) == pytest.approx([by_hand(FREE_FALL)], rel=1e-6)


def test_convection_in_free_fall_units_follows_its_parameters():
    """The parameters of ``simulate`` give the coefficient of the literal number, whatever the values before."""
    m = channel("sqrt(Pr/Ra)", thermal=True, Pr=PR, Ra=1.0)
    assert not m.compile(N).problem.plain_divergence_tau
    for Ra in (RA, 1e6, RA):
        s = m.simulate(N, scheme="RK222", dt=1e-3, Ra=Ra)
        literal = channel(repr((PR / Ra) ** 0.5), thermal=True, Pr=PR, Ra=Ra).compile(N).problem
        assert alphas(s.plan.problem) == pytest.approx(alphas(literal), rel=1e-12), Ra
        assert len(s.plan.problem.plain_divergence_tau) == 1
    s = m.simulate(N, scheme="RK222", dt=1e-3, Ra=1.0)
    assert not s.plan.problem.plain_divergence_tau


def test_write_to_the_parameters_of_a_plan_is_said():
    plan = discretize(channel("1/Re", Re=1.0).compile(N).problem)
    with pytest.warns(CorrectnessWarning, match="plan.params"):
        plan.params["Re"] = 1e5


def top(z0, h, visc, terrain, N=(32, 24)):
    x = cn.periodic(2 * np.pi)
    if terrain:
        geo = cn.MappedBox(x=x, z=cn.between(bottom=lambda x: z0 + 0.1 * h * np.cos(x), top=z0 + h))
    else:
        geo = cn.Box(x=x, z=cn.walls(z0, z0 + h))
    m = cn.Model(geo, nu=1e-3)
    m.velocity("u")
    m.pressure("p")
    m.given(mu=visc)
    m.equations("dt(u) - nu*mu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("top", u=0)
    m.at("bottom", u=0)
    return alphas(m.compile(N).problem)[0]


@pytest.mark.parametrize("z0, h", [(0.0, 1.0), (0.0, 20.0), (5.0, 2.0)])
def test_mapped_domain_uses_the_physical_gap_and_height(z0, h):
    """The largest gap is 1.1 h, and the viscosity is smallest at the bottom of its deepest point."""
    def mu(z):
        return 1 + (z - z0) / h
    assert top(z0, h, mu, False) == pytest.approx(by_hand(1e-3, h / 2), rel=1e-9)
    assert top(z0, h, mu, True) == pytest.approx(by_hand(0.9e-3, 1.1 * h / 2), rel=1e-9)


@pytest.mark.parametrize("form", ["function", "grid values", "coefficients"])
def test_new_data_of_a_given_field(form):
    """discretize(problem, ncc=new) has the coefficient of the new viscosity."""
    from conatus.reference.transforms import forward, grid
    comp = channel("mu", given={"mu": lambda z: 1 + 0.1 * z}).compile(N)
    mu, basis = next(iter(comp.ncc)), next(iter(comp.problem.divergence_taus.values())).basis
    assert not comp.problem.plain_divergence_tau
    z = grid(basis, dealias=False)
    on_grid = 1e-3 * (2 + z)[None, :]                 # mu depends on z only
    data = {"function": lambda x, z: 1e-3 * (2 + z), "grid values": FieldData(mu, on_grid),
            "coefficients": FieldData(mu, forward(on_grid, basis, axis=1, dealias=False), "coeff")}[form]
    plan = discretize(comp.problem, ncc={mu: data})
    assert alphas(plan.problem) == pytest.approx([by_hand(1e-3)], rel=1e-9)
    assert len(plan.problem.plain_divergence_tau) == 1
    assert alphas(comp.problem) == pytest.approx([by_hand(0.9)], rel=1e-9)      # the compiled one is as before


def test_viscosity_function_that_changes_after_the_plan():
    """The time stepper built after the change has the coefficient of the new value."""
    held = {"nu": 1.0}
    comp = channel("mu", given={"mu": lambda z: held["nu"] * (2 + z)}).compile(N)
    plan = comp.discretize()
    assert not plan.problem.plain_divergence_tau
    held["nu"] = 1e-4
    s = IVPSolver(plan, scheme="RK222", dt=1e-3)
    assert alphas(s.plan.problem) == pytest.approx([by_hand(1e-4)], rel=1e-9)
    assert len(s.plan.problem.plain_divergence_tau) == 1
    held["nu"] = 1.0
    assert not IVPSolver(plan, scheme="RK222", dt=1e-3).plan.problem.plain_divergence_tau


def test_parameter_without_a_value_waits_for_it():
    """Nothing is said at the compilation; the plan that has the value has the coefficient."""
    from conatus.ir import Parameter
    comp = channel("1/Re", Re=1.0).compile(N)
    rule = next(iter(comp.problem.divergence_taus.values()))
    p = next(q for q in rule.momentum[0].free_parameters() if q.name == "Re")
    late = Parameter("Re", None)          # as an expert problem declares it
    rule.momentum = tuple(e.substitute({p: late}) for e in rule.momentum)
    rule._last = ()
    assert "has no number (Re)" in rule.ratio()[2] and rule.fault() == ""
    assert KEEPS in rule.fault(late=True)     # a plan that still has no value
    assert rule.at({"Re": 1e4}).ratio()[0] == pytest.approx(by_hand(1e-4), rel=1e-12)


# ------------------------------------------------ the total viscosity counts, implicit and explicit together
def test_total_viscosity_counts():
    """100 nu implicit, 99 nu taken back on the right: as a number, and with a given field."""
    for back, given in (("99*nu*lap(u)", None), ("div(nu*q*grad(u))", {"q": lambda z: 99 + 0 * z})):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=1e-4)
        m.velocity("u")
        m.pressure("p")
        if given:
            m.given(**given)
        m.equations(f"dt(u) - 100*nu*lap(u) + grad(p) = -{back}", "div(u) = 0")
        m.at("walls", u=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", CorrectnessWarning)
            assert alphas(m.compile(N).problem) == pytest.approx([by_hand(1e-4)], rel=1e-9)


def ramp(right, implicit, b=1.0, unknown=None, Nz=24, **par):
    """dt(u) + grad(p) - implicit*lap(u) = right, with a scalar T kept at its profile when it is used."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), **par)
    m.velocity("u")
    m.pressure("p")
    eqs = [f"dt(u) - {implicit}*lap(u) + grad(p) = {right}", f"{b!r}*div(u) = 0"]
    if unknown:
        m.scalar("T")
        m.equations(*eqs, "dt(T) - 0.01*lap(T) = 0")
        m.at("bottom", u=0, T=unknown[0])
        m.at("top", u=0, T=unknown[1])
    else:
        m.equations(*eqs)
        m.at("walls", u=0)
    return m


# explicit part without a number: (right side, implicit part, a hundred times the smallest viscosity counted, ends of
# T, parameters); the total falls to 1/100, 1/30 and 1/100 of the implicit one. In the last two the sum is read term
# by term, and -nu alone takes back all of the implicit part: a hundredth of it is kept, then the same margin
RAMPS = {
    "in time": ("-0.99*nu*tanh(5*t)*lap(u)", "nu", 3e-2, None, dict(nu=3e-2)),
    "a function of T": ("div(nu*(exp(-g*T) - 1)*grad(u))", "nu", 3e-3, (0, 1), dict(nu=3e-3, g=np.log(30.0))),
    "implicit too large": ("div(nu*(T - 100)*grad(u))", "100*nu", 1e-1, (1, 1), dict(nu=1e-3)),
    "a sum with T": ("nu*(1/(1 + 99*T) - 1)*lap(u)", "nu", 3e-4, (1, 1), dict(nu=3e-2)),
    "a sum in time": ("nu*(1/(1 + 99*tanh(5*t)) - 1)*lap(u)", "nu", 3e-4, None, dict(nu=3e-2)),
}


@pytest.mark.filterwarnings("ignore::conatus.errors.UnderResolvedWarning")
@pytest.mark.parametrize("name", RAMPS)
def test_explicit_part_without_a_number(name):
    """It is said, with the limit that holds, and noise decays down to a hundredth of the implicit viscosity."""
    right, implicit, value, ends, par = RAMPS[name]
    m = ramp(right, implicit, unknown=ends, **par)
    with pytest.warns(CorrectnessWarning, match="explicit and has no number") as w:
        s = m.simulate((32, 24), scheme="RK222", dt=0.01)
    (rule,) = s.plan.problem.divergence_taus.values()
    assert rule.ratio()[0] == pytest.approx(by_hand(value / 100), rel=1e-9)
    assert rule.holds() <= value / 100 * (1 + 1e-12)
    assert "no number for the explicit" in " ".join(s.compiled.gauge)
    text = next(str(x.message) for x in w if "no number" in str(x.message))
    # the factor of the message: with it, x is 2.5 at the total viscosity V
    f = float(text.split("f at most ")[1].split()[0])
    assert f == pytest.approx(24 ** 3 * DIVERGENCE_TAU_LIMIT / 16.0 ** 2, rel=1e-2)
    noise = np.random.default_rng(1)
    start = {"u": lambda x, z: 1e-3 * noise.standard_normal((2,) + np.broadcast_shapes(np.shape(x), np.shape(z)))}
    if ends:
        start["T"] = lambda x, z: (ends[0] + ends[1]) / 2 + (ends[1] - ends[0]) / 2 * z
    s.initial(**start, check=False)
    size = []
    for _ in range(4):
        s.run(steps=300)
        size.append(float(np.abs(np.asarray(s.grid("u"))).max()))
    assert size == sorted(size, reverse=True), size


def test_plan_with_other_values_says_its_own_limit():
    """Compiled at nu = 1e-3, then a plan at 0.3: the limit that holds is another one."""
    with pytest.warns(CorrectnessWarning, match="has no number"):
        problem = ramp("div(nu*(T - 1)*grad(u))", "nu", unknown=(0.5, 0.5), nu=1e-3).compile((32, 24)).problem
    with pytest.warns(CorrectnessWarning, match="has no number") as w:
        plan = discretize(problem, params={"nu": 0.3})
    (rule,) = plan.problem.divergence_taus.values()
    assert f"down to {rule.holds():.3g}." in str(w[0].message)
    with warnings.catch_warnings():             # its own values: said once, by compile()
        warnings.simplefilter("error", CorrectnessWarning)
        discretize(problem)


def test_factor_of_the_message_moves_the_limit():
    """Total viscosity down to 1/1000 of the implicit one: with the factor of the message the limit is there."""
    seen = []
    for V in (None, 3e-5):
        b = 1.0 if V is None else V * 24 ** 3 * DIVERGENCE_TAU_LIMIT / 16.0 ** 2
        with pytest.warns(CorrectnessWarning, match="has no number"):
            comp = ramp("-0.999*nu*tanh(5*t)*lap(u)", "nu", b=b, nu=3e-2).compile((32, 24))
        (rule,) = comp.problem.divergence_taus.values()
        seen.append(rule.holds())
    assert seen[0] > 1e-4 and seen[1] == pytest.approx(3e-5, rel=1e-9)


# --------------------------------------------- every coefficient 1 without a computed x ends in a warning
KEEPS = "divergence tau keeps coefficient 1"


@pytest.mark.parametrize("N", [(8, 32), (64, 24)])
@pytest.mark.parametrize("name, visc, given, par", [
    ("the derivative of a field", "dz(q)", {"q": lambda z: 1e-3 * z}, {}),
    ("a function that has no value", "log(nu - 1)", None, dict(nu=1e-3)),
    ("data that raise", "mu", {"mu": lambda z: 1 / 0}, {}),
])
def test_coefficient_not_computed_is_said_on_every_grid(name, visc, given, par, N):
    comp = None
    with pytest.warns(CorrectnessWarning, match=KEEPS):
        comp = channel(visc, given=given, **par).compile(N)
    assert not comp.problem.plain_divergence_tau


def test_value_without_viscosity_is_said_by_the_plan():
    """Nothing to say at the declared value; a plan at a value without a number, or at zero, says it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        problem = channel("sqrt(nu)", nu=1.0).compile(N).problem
    for value in (0.0, -1.0):
        with pytest.warns(CorrectnessWarning, match=KEEPS):
            discretize(problem, params={"nu": value})


@pytest.mark.parametrize("axis, at, Nz", [(cn.half_line(scale=0.5), "wall", 24), (cn.walls(-1, 0, 1), "walls", (12, 12))],
                         ids=["half line", "compound interval"])
def test_other_intervals_are_refused(axis, at, Nz):
    """No coefficient is derived there, and the native layer has no recipe for the pressure either."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=axis), nu=1e-2)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at(at, u=0)
    with pytest.raises(cn.errors.UnsupportedError, match="incompressible flow"):
        m.compile((16, Nz))


@pytest.mark.parametrize("visc", ["", "- nu*lap(u)"])
def test_model_without_viscosity_is_refused(visc):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=0.0)
    m.velocity("u")
    m.pressure("p")
    m.equations(f"dt(u) + grad(p) {visc} = 0", "div(u) = 0")
    m.at("walls", u=0)
    with pytest.raises(cn.errors.BoundaryConditionError):
        m.compile(N)


def test_scan_through_a_value_without_viscosity_is_said():
    """A parametric pencil and a fitted system keep their matrices: they say it at such a value."""
    from conatus.discretize.divergence_tau import warn_if_outside
    base = {"u": lambda x, z: np.array([1 - z ** 2, 0 * z]), "p": 0}
    P = channel("nu", nu=1e-2).linearize(about=base, base_residual="accept").parametric(over=("nu",), N=(16, 24), k=1.0)
    with pytest.warns(CorrectnessWarning, match=KEEPS):
        P.matrices(nu=0.0)
    rules = channel("sqrt(nu)", nu=1.0).compile(N).problem.divergence_taus
    with pytest.warns(CorrectnessWarning, match=KEEPS):
        assert warn_if_outside(rules, {"nu": -1.0}, "here")


def test_divergence_that_is_not_found_is_said():
    import copy
    rule = copy.copy(next(iter(channel("nu", nu=1e-2).compile(N).problem.divergence_taus.values())))
    rule.continuity, rule._last = rule.momentum[1], ()          # no velocity in it
    assert "factor of div(u)" in rule.fault()
