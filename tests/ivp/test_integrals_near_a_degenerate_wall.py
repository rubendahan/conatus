"""Equations and conditions that hold an integral or a trace of the unknown: right values, and a right verdict on the
values imposed at the walls.

The check of the walls stopped with "AttributeError: 'types.SimpleNamespace' object has no attribute 'has'". An integral
over the height is one number: it must not hide a diffusion that vanishes at the wall. The reference for the values is
a collocation written here."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

import conatus as cn
import conatus.expert as C
from conatus.discretize import discretize
from conatus.errors import BoundaryConditionError, CorrectnessWarning, DiscretizationError

M = 40                                                                          # the collocation, on 0 < z < 1
t = np.cos(np.pi * np.arange(M + 1) / M)
z = (1 + t) / 2
V = np.polynomial.chebyshev.chebvander(t, M)
D = 2 * np.linalg.solve(V.T, np.polynomial.chebyshev.chebval(t, np.polynomial.chebyshev.chebder(np.eye(M + 1)))).T
W = np.linalg.solve(V.T, [0 if n % 2 else 2 / (1 - n * n) for n in range(M + 1)]) / 2


def fa(z):
    return 1 + 0.5 * z**2


def fb(z):
    return 2 + np.cos(3 * z)


A, B = np.diag(fa(z)), np.diag(fb(z))
#: the forms, and minus their operator: dt(q) = OP q
FORMS = {"dz(a*dz(q))/a + b*integ(b*dz(a*q))": np.diag(1 / fa(z)) @ D @ A @ D + np.outer(fb(z), W @ B @ D @ A),
         "dz(a*dz(q)) + integ(dz(b*dz(q)))": D @ A @ D + np.outer(np.ones(M + 1), W @ D @ B @ D),
         "a*lap(q) - b*integ(a)*integ(q)": A @ D @ D - (W @ fa(z)) * np.outer(fb(z), W)}


def closed(op, bottom=None):
    """(matrix, mass) with q = 0 at the walls, or the row ``bottom`` at z = 0."""
    op, mass = op.copy(), np.eye(M + 1)
    op[[0, -1]] = np.eye(M + 1)[[0, -1]] if bottom is None else [np.eye(M + 1)[0], bottom]
    mass[[0, -1]] = 0
    return op, mass


def rates(op, bottom=None):
    w = sl.eig(*closed(op, bottom), right=False)
    return np.sort(w[np.isfinite(w) & (np.abs(w) < 1e10)].real)[::-1][:3]


def answer(op, at, bottom=None):
    """The solution of 0 = OP q + 1 at the heights ``at``."""
    rhs = -np.ones(M + 1)
    rhs[[0, -1]] = 0
    c = np.linalg.solve(V, np.linalg.solve(closed(op, bottom)[0], rhs))
    return np.polynomial.chebyshev.chebval(2 * at - 1, c)


def heights(N):
    return (1 - np.cos(np.pi * (np.arange(N) + 0.5) / N)) / 2


def model(equation, bottom="q = 0", **given):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(**(given or {"a": fa, "b": fb}))
    if "s*" in equation:
        m.eigenvalue("s", growth="real")
    m.equations(equation)
    m.at("bottom", bottom)
    m.at("top", "q = 0")
    return m


@pytest.mark.parametrize("form", FORMS)
def test_the_rates(form):
    res = model(f"s*q - ({form}) = 0").eigenvalues(N=32)
    assert np.sort(res.values.real)[::-1][:3] == pytest.approx(rates(FORMS[form]), rel=1e-7)


@pytest.mark.parametrize("form", FORMS)
def test_the_steady_answer(form):
    q = np.ravel(model(f"-({form}) = 1").solve(32).grid("q"))
    want = answer(FORMS[form], heights(32))
    assert min(np.abs(q - v).max() for v in (want, want[::-1])) < 1e-9 * np.abs(want).max()


@pytest.mark.parametrize("side", ["implicit", "explicit"])
@pytest.mark.parametrize("form", FORMS)
def test_the_march(form, side):
    """To the steady answer, with the integral in either half of the scheme."""
    assert rates(FORMS[form])[0] < -4                                           # exp(-4*8) at the end
    first, last = form.replace(" - ", " + -").split(" + ")
    text = f"dt(q) - {first} - ({last}) = 1" if side == "implicit" else f"dt(q) - {first} = 1 + explicit({last})"
    sim = model(text).simulate(32, scheme="RK443", dt=2e-3)
    sim.run(steps=4000)
    assert sim.plan._walls_not_read == []
    q, want = np.ravel(sim.grid("q")), answer(FORMS[form], heights(32))
    assert min(np.abs(q - v).max() for v in (want, want[::-1])) < 1e-8 * np.abs(want).max()


def test_a_condition_with_an_integral():
    """a*dz(b*q) + integ(a*q) = 0 at the bottom."""
    op, row = D @ A @ D, fa(0) * (D @ B)[-1] + W @ A
    bottom = "a*dz(b*q) + integ(a*q) = 0"
    res = model("s*q - dz(a*dz(q)) = 0", bottom).eigenvalues(N=32)
    assert np.sort(res.values.real)[::-1][:3] == pytest.approx(rates(op, row), rel=1e-7)
    q, want = np.ravel(model("-dz(a*dz(q)) = 1", bottom).solve(32).grid("q")), answer(op, heights(32), row)
    assert min(np.abs(q - v).max() for v in (want, want[::-1])) < 1e-9 * np.abs(want).max()


def expert(build, kind, ncc):
    """The problem s*q - build(...) = 0 (or dt(q), or steady) of the expert layer, with q = 0 at both walls."""
    cs = C.CartesianCoordinates("z")
    basis = C.ChebyshevT(cs["z"], 32, bounds=(0, 1), dealias=1)
    line, point = C.Domain(cs, [basis]), C.Domain(cs, [])
    q, a, b = C.Field("q", line), C.Field("a", line), C.Field("b", line)
    t1, t2 = C.Field("t1", point), C.Field("t2", point)
    s = C.Parameter("s", dtype=complex)
    op = build(q, a, b, cs["z"]) - C.lift(t1, basis, -1) - C.lift(t2, basis, -2)
    if kind == "EVP":
        pb = C.EVP([q, t1, t2], eigenvalue=s)
        pb.add_equation((s * q - op, 0))
    else:
        pb = C.IVP([q, t1, t2]) if kind == "IVP" else C.LBVP([q, t1, t2])
        pb.add_equation((C.dt(q) - op if kind == "IVP" else -op, 0 if kind == "IVP" else 1))
    for side in ("left", "right"):
        pb.add_equation((C.interp(q, cs["z"], side), 0))
    return discretize(pb, ncc={f: d for f, d in ((a, ncc[0]), (b, ncc[1])) if any(f in e.lhs.free_fields() for e in pb.equations)})


def reported(q, a, b, z):
    return C.diff(a * C.diff(q, z), z) / a + b * C.integ(b * C.diff(a * q, z))


@pytest.mark.parametrize("kind", ["IVP", "EVP", "LBVP"])
def test_the_expert_layer(kind):
    plan = expert(reported, kind, (fa, fb))
    assert plan._walls_not_read == []
    if kind == "LBVP":
        q, want = np.ravel(plan.solve({}).grid("q")), answer(FORMS["dz(a*dz(q))/a + b*integ(b*dz(a*q))"], heights(32))
        assert min(np.abs(q - v).max() for v in (want, want[::-1])) < 1e-9 * np.abs(want).max()


# ----------------------------------------------------------------------------------------------
# the verdict: with an integral or a trace beside it, a diffusion that vanishes at the wall is still seen
# ----------------------------------------------------------------------------------------------

HIDING = ["b*integ(b*dz(mu*q))", "integ(dz(b*dz(q)))", "b*integ(q)", "b*dz(q)(z=right)", "integ(q)*integ(b)"]


@pytest.mark.parametrize("extra", HIDING)
def test_a_degenerate_wall_is_refused(extra):
    given = {"mu": lambda z: z, "b": fb}
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        model(f"s*q - div(mu*grad(q)) - {extra} = 0", **given).eigenvalues(N=24)
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        model(f"-div(mu*grad(q)) - {extra} = 1", **given).solve(24)
    for text in (f"dt(q) - div(mu*grad(q)) - {extra} = 0", f"dt(q) - div(mu*grad(q)) = explicit({extra})"):
        with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
            model(text, **given).simulate(24, scheme="RK222", dt=1e-3)


@pytest.mark.parametrize("extra", HIDING)
def test_a_wall_that_holds_its_value_is_silent(extra):
    """The diffusion is 1 at the wall. The verdict was given: the equation was read."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "the diffusion of", CorrectnessWarning)
        sim = model(f"dt(q) - div(mu*grad(q)) - {extra} = 0", mu=lambda z: 1 + z, b=fb).simulate(24, scheme="RK222", dt=1e-3)
    assert sim.plan._walls_not_read == []


def test_a_coefficient_that_is_an_integral_of_given_data():
    for factor in ("integ(b)", "b(z=0.3)"):
        with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
            model(f"dt(q) - {factor}*div(mu*grad(q)) = 0", mu=lambda z: z, b=fb).simulate(24, scheme="RK222", dt=1e-3)


@pytest.mark.parametrize("bottom", ["q + integ(q) = 0", "q - integ(q) = 0", "q + integ(dz(b*q)) = 0"])
def test_a_condition_on_the_value_with_an_integral(bottom):
    """The integral is a number: the condition still gives the value at the wall."""
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        model("dt(q) - div(mu*grad(q)) + b*q = 0", bottom, mu=lambda z: z, b=fb).simulate(24, scheme="RK222", dt=1e-3)


@pytest.mark.parametrize("L", [1e-6, 1.0, 1e6, 1e12])
def test_the_unit_of_length_does_not_count(L):
    """A factor that vanishes at the wall on every term but the integral; and a steady answer that never converged."""
    def build(equation, evolves):
        m = cn.Model(cn.Box(z=cn.walls(0, L)))
        m.scalar("q")
        given = {"w": lambda z: z / L, "mu": lambda z: L * z, "nu": lambda z: z**2, "b": lambda z: 2 + z / L}
        m.given(**{name: f for name, f in given.items() if f"{name}*" in equation})
        m.equations(equation)
        m.at("walls", q=0)
        return m.simulate(32, scheme="RK222", dt=1e-3) if evolves else m.solve(32)
    for extra in (f"integ(q)/{L!r}", f"q(z={0.4 * L!r})"):
        for text, evolves in ((f"w*dt(q) - w*div(mu*grad(q)) - {extra} = 0", True),
                              (f"-div(nu*grad(q)) - {extra} = 1", False), (f"-div(nu*grad(q)) - b*{extra} = 1", False)):
            with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
                build(text, evolves)


def plane(equation, **given):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.scalar("q")
    m.given(**given)
    m.equations(equation)
    m.at("walls", q=0)
    return m


def test_the_mean_along_the_walls():
    """The mean and the wave feel two operators: steady answers of both."""
    q = plane("-dz(a*dz(q)) - dx(dx(q)) - integ(b*dz(dz(q)), x) = h", a=fa, b=fb, h=lambda x: 1 + np.sin(x)).solve((8, 32)).grid("q")
    q = np.asarray(q)
    mean, wave = q.mean(axis=0), 2 * (q * np.sin(2 * np.pi * np.arange(len(q)) / len(q))[:, None]).mean(axis=0)
    for got, op in ((mean, D @ A @ D + 2 * np.pi * B @ D @ D), (wave, D @ A @ D - np.eye(M + 1))):
        want = answer(op, heights(32))
        assert min(np.abs(got - v).max() for v in (want, want[::-1])) < 1e-9 * np.abs(want).max()


def test_the_mean_and_the_waves_are_both_judged():
    """The diffusion vanishes for the waves only, then for the mean only."""
    for text in ("dt(q) - div(mu*grad(q)) - integ(lap(q), x) = 0",
                 "dt(q) - lap(q) + integ(lap(q) - div(mu*grad(q)), x)/(2*pi) = 0"):
        with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
            plane(text, mu=lambda z: z).simulate((8, 24), scheme="RK222", dt=1e-3)
    sim = plane("dt(q) - div(mu*grad(q)) - integ(lap(q), x) = 0", mu=lambda z: 1 + z).simulate((8, 24), scheme="RK222", dt=1e-3)
    assert sim.plan._walls_not_read == []


@pytest.mark.parametrize("geometry, N", [(cn.Annulus(0.5, 1.5), (4, 24)), (cn.Disk(1.0), (4, 24)), (cn.Shell(0.5, 1.5), (4, 4, 24)),
                                         (cn.Ball(1.0), (4, 4, 24))])
def test_a_round_domain(geometry, N):
    """The diffusion vanishes at the outer wall; the integral is over the whole domain."""
    outer = 1.5 if isinstance(geometry, (cn.Annulus, cn.Shell)) else 1.0

    def build(mu):
        m = cn.Model(geometry)
        m.scalar("q")
        m.given(mu=mu)
        m.equations("dt(q) - mu*lap(q) - grad(mu)@grad(q) - integ(q) = 0" if outer > 1 else
                    "dt(q) - div(mu*grad(q)) - integ(q + div(mu*grad(q))) = 0")
        m.at("walls" if outer > 1 else "wall", q=0)
        return m.simulate(N, scheme="RK222", dt=1e-3)
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        build(lambda r: outer**2 - r**2)
    assert build(lambda r: 1 + r**2).plan._walls_not_read == []


def half_line(form, wall="q = 0", x=False):
    """What is said of the wall of a half line: the error, or the warnings, and "no series" when the model is refused after
    the check of the walls (an implicit coefficient that is no polynomial, an integral over the whole axis in a condition)."""
    m = cn.Model(cn.Box(**({"x": cn.periodic(2 * np.pi)} if x else {}), y=cn.half_line(0.0, scale=0.5)))
    m.scalar("q")
    m.given(**{k: f for k, f in {"Y": lambda y: y, "b": lambda y: np.exp(-y)}.items() if k in form + wall})
    m.equations(form)
    m.at("wall", wall)
    said = {"cannot be imposed": "refused", "falls only like": "slow", "itself gives": "given", "vanishes where": "doubt"}
    with warnings.catch_warnings(record=True) as heard:
        warnings.simplefilter("always")
        try:
            plan = m.simulate((8, 32) if x else 32, scheme="RK222", dt=1e-3).plan
        except BoundaryConditionError as e:
            return {said[k] for k in said if k in str(e)}
        except DiscretizationError:
            plan = None
    assert plan is None or plan._walls_not_read == []
    return ({"no series"} if plan is None else set()) | {next(said[k] for k in said if k in str(w.message)) for w in heard
            if issubclass(w.category, CorrectnessWarning) and any(k in str(w.message) for k in said)}


HALF = {"div(Y*grad(q))": {"refused"}, "Y*lap(q) + 1.5*dy(q)": {"refused"}, "Y*lap(q) + 0.6*dy(q)": {"slow"},
        "Y**2*lap(q)": {"given"}, "(1 + Y)*lap(q) + dy(q)": set()}


@pytest.mark.parametrize("term", ["", " + explicit(b*integ(q))", " - explicit(1e6*b*integ(b*dy(q)))", " + b*integ(q)"])
@pytest.mark.parametrize("form", HALF)
def test_an_integral_does_not_change_the_verdict_on_a_half_line(form, term):
    later = {"no series"} if term == " + b*integ(q)" and HALF[form] != {"refused"} else set()
    assert half_line(f"dt(q) = {form}{term}") == HALF[form] | later


@pytest.mark.parametrize("wall, said", [("q + integ(q) = 0", {"refused"}), ("q + dy(q) + integ(b*q) = 0", {"doubt", "no series"}),
                                        ("dy(q) + integ(q) = 0", {"no series"})])
def test_a_condition_with_an_integral_on_a_half_line(wall, said):
    """No model with such a condition is built there; the value that cannot hold is what is said first."""
    assert half_line("dt(q) = div(Y*grad(q))", wall) == said
    assert half_line("dt(q) = lap(q)", wall) == {"no series"}


@pytest.mark.parametrize("number", ["integ(b)", "b(y=0)"])
def test_an_integral_or_a_trace_of_given_data_on_a_half_line(number):
    """Both numbers are 1: with them the diffusion is y, or 1 + y."""
    assert half_line(f"dt(q) = {number}*div(Y*grad(q))") == {"refused"}
    assert half_line(f"dt(q) = div((Y - 1 + {number})*grad(q))") == {"refused"}
    assert half_line(f"dt(q) = div((Y + {number})*grad(q))") == set()


@pytest.mark.parametrize("drift, said", [("1.5*dy(q)", {"refused"}), ("0", set()), ("1.5*integ(dy(q), x)/(2*pi)", {"refused"}),
                                         ("1.5*dy(q) - 1.5*integ(dy(q), x)/(2*pi)", {"refused"})])
def test_mean_and_waves_of_a_half_line_are_both_judged(drift, said):
    """The drift acts on every part, on none, on the mean alone, on the waves alone."""
    assert half_line(f"dt(q) = Y*lap(q) + {drift}", x=True) == said
