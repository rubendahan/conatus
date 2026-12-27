"""Incompressible flow between walls: the implicit operator has no growing mode the equations do not
have, in SI units, on a fine horizontal grid, with a factor on an equation and with a variable
viscosity; ordinary cases keep the operator and the equations hash they had."""
import warnings

import numpy as np
import pytest
from scipy.linalg import eig
from scipy.optimize import brentq

import conatus as cn
from conatus.discretize import divergence_tau
from conatus.ensembles import Ensemble
from conatus.errors import BoundaryConditionError, CorrectnessWarning, UnderResolvedWarning
from conatus.io._identity import CheckpointWarning, equations_hash

LAB = dict(L=0.05, U=0.02, nu=1e-6)         # water, 10 cm channel, 2 cm/s: Re = 1000


def exact_rate(k, L, nu):
    """Slowest Stokes mode exp(-nu (k^2 + q^2) t) between two no-slip walls at +-L: q tan(q L) = -k tanh(k L)."""
    a = k * L
    q = brentq(lambda q: a * np.tanh(a) * np.cos(q) + q * np.sin(q), np.pi / 2 + 1e-9, np.pi - 1e-9)
    return -nu * (a * a + q * q) / L ** 2


def stokes(L=1.0, nu=1.0, eqs=("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0"), k=1.0, N=(16, 32), geo=None,
           given=None, dt=1e-2):
    m = cn.Model(geo or cn.Box(x=cn.periodic(2 * np.pi / k), y=cn.walls(-L, L)), nu=nu)
    m.velocity("u")
    m.pressure("p")
    if given:
        m.given(**given)
    m.equations(*eqs)
    m.at("walls", u=0)
    return m.simulate(N, scheme="RK222", dt=dt * L * L / (nu if nu else 1.0))


def rates(plan):
    """{horizontal wavenumbers: finite eigenvalues of s M + L}, the fastest growing first."""
    out = {}
    for g in plan.groups:
        A = plan.matrices(g)
        M, B = A.M.toarray(), A.L.toarray()
        w, V = eig(-B, M)
        size = np.linalg.norm(M @ V, axis=0) / (np.linalg.norm(M) * np.linalg.norm(V, axis=0))
        w = w[np.isfinite(w) & (size > 1e-10)]
        out[tuple(float(getattr(i, "k", 0.0)) for i in g)] = w[np.argsort(-w.real)]
    return out


def largest(plan):
    return max(w[0].real for w in rates(plan).values() if w.size)


def test_ordinary_flow_is_untouched():
    """Coefficient 1: the compiled equations hold no added term, the hash is the one of 0.5.2."""
    s = stokes()
    pb = s.plan.problem
    assert pb.plain_divergence_tau == {}
    assert "with coefficient" not in s.explain(full=True)


@pytest.mark.parametrize("k", [1.0, 3.0])
def test_stokes_rates_in_si_units(k):
    L, nu = LAB["L"], LAB["nu"]
    s = stokes(L, nu, k=k / L)
    got = rates(s.plan)
    assert len(s.plan.problem.plain_divergence_tau) == 1
    for ks, w in got.items():
        kx = max(ks)
        if kx > 0:
            assert w[0].real == pytest.approx(exact_rate(kx, L, nu), rel=1e-6), (ks, w[:3])


@pytest.mark.parametrize("a, b", [(1.0, 1e4), (1e-4, 1.0), (1e3, 1e-3), (1e-3, 1e3)])
def test_stokes_rates_with_scaled_equations(a, b):
    s = stokes(eqs=(f"{a!r}*(dt(u) - nu*lap(u) + grad(p)) = 0", f"{b!r}*div(u) = 0"))
    for ks, w in rates(s.plan).items():
        if max(ks) > 0:
            assert w[0].real == pytest.approx(exact_rate(max(ks), 1.0, 1.0), rel=1e-6)


FORMS = {
    "divergence of the strain": ("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0"),
    "variable, by parts": ("dt(u) - mu*lap(u) - dy(mu)*dy(u) + grad(p) = 0", "div(u) = 0"),
    "curl of the curl": ("dt(u) + nu*curl(curl(u)) + grad(p) = 0", "div(u) = 0"),
    "anisotropic": ("dt(u) - 10*nu*dx(dx(u)) - nu*dy(dy(u)) + grad(p) = 0", "div(u) = 0"),
    "a constant part explicit": ("dt(u) - 2*nu*lap(u) + grad(p) = -nu*lap(u)", "div(u) = 0"),
}


@pytest.mark.parametrize("form", FORMS)
def test_viscosity_is_read(form):
    given = {"mu": lambda y: 1e-3 * (1 + 0.5 * y)} if "mu" in FORMS[form][0] else None
    s = stokes(1.0, 1e-3, FORMS[form], N=(64, 24), given=given)
    assert len(s.plan.problem.plain_divergence_tau) == 1, s.explain()
    if "explicit" not in form:
        assert largest(s.plan) <= 1e-9
    # the smallest viscosity is 1e-3 (half of it for the variable one)
    k2, visc = 32.0 ** 2, 5e-4 if given else 1e-3
    top = 1 + k2 / (visc * 24 ** 3 * divergence_tau.DIVERGENCE_TAU_LIMIT)
    word = next(w for w in " ".join(s.explain(full=True).split()).split("up to ")[1:]).split()[0]
    assert float(word) == pytest.approx(top, rel=2e-2)


def test_two_horizontal_directions():
    geo = cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi), z=cn.walls(-1, 1))
    s = stokes(1.0, 1e-3, N=(8, 8, 16), geo=geo)
    assert len(s.plan.problem.plain_divergence_tau) == 1
    assert largest(s.plan) <= 1e-9


def variable(mu, N=(16, 32), k=5.0, dt=1e-2, nu=1e-4):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k), y=cn.walls(-1, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(mu=lambda y: nu * mu(y))
    m.equations("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0")
    m.at("walls", u=0)
    return m.simulate(N, scheme="RK222", dt=dt)


THIN = {"zero at mid-channel": lambda y: 2 * y ** 2, "1e-3 at mid-channel": lambda y: 1e-3 + 2 * y ** 2,
        "zero at y = 0.5": lambda y: 2 * (y - 0.5) ** 2}


@pytest.mark.parametrize("Ny", [24, 25, 48, 96])
@pytest.mark.parametrize("name", THIN)
def test_viscosity_small_in_the_interior(name, Ny):
    """Growth with coefficient 1 (N = 25 has a grid point at y = 0): no mode grows, in the pencil and in a
    run from noise."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        s = variable(THIN[name], (8, Ny))
    assert len(s.plan.problem.plain_divergence_tau) == 1
    assert largest(s.plan) < 0
    noise = np.random.default_rng(1)
    s.initial(u=lambda x, y: 1e-3 * noise.standard_normal((2,) + np.broadcast(x, y).shape), check=False)
    size = []
    for _ in range(4):
        s.run(steps=100)
        size.append(float(np.max(np.abs(np.asarray(s.grid("u"))))))
    assert size[3] < 1.02 * size[0], size            # the exact flow hardly moves in t = 4


@pytest.mark.parametrize("N", [(8, 16), (64, 24)])
def test_no_slip_where_the_viscosity_vanishes_is_refused(N):
    with pytest.raises(BoundaryConditionError, match="cannot be imposed"):
        variable(lambda y: 1 + y, N)


@pytest.mark.parametrize("N", [(8, 32), (64, 24)])
def test_unread_viscosity_is_said_on_every_grid(N):
    """A factor that is not evaluated (the derivative of a given field, 1e-3 here): nothing is concluded from
    what was not read, so the warning does not depend on the grid."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)))
    m.velocity("u")
    m.pressure("p")
    m.given(q=lambda y: 1e-3 * y)
    m.equations("dt(u) - dy(q)*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("walls", u=0)
    with pytest.warns(CorrectnessWarning, match="divergence tau keeps coefficient 1"):
        m.simulate(N, scheme="RK222", dt=1e-3)


def test_mapped_domain_uses_one_coefficient():
    geo = cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: -1 + 0.05 * np.cos(x), top=1.0))
    m = cn.Model(geo, nu=1e-3)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("top", u=0)
    m.at("bottom", u=0)
    comp = m.compile((32, 16))
    assert len(comp.problem.plain_divergence_tau) == 1
    assert "k^2" not in " ".join(comp.gauge)


def test_normal_mode_pressure():
    """One wavenumber, written by hand: k = 40, Re = 1000."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), k=40.0, nu=1e-3)
    m.scalar("u")
    m.scalar("w")
    m.pressure("p")
    m.eigenvalue("s", growth="real")
    m.equations("s*u + 1j*k*p - nu*(dz(dz(u)) - k**2*u) = 0", "s*w + dz(p) - nu*(dz(dz(w)) - k**2*w) = 0",
                "1j*k*u + dz(w) = 0")
    m.at("walls", u=0, w=0)
    ev = m.eigenvalues(32)
    got = np.asarray(ev.eigenvalues if hasattr(ev, "eigenvalues") else ev.values)
    assert np.max(got.real) == pytest.approx(exact_rate(40.0, 1.0, 1e-3), rel=1e-5)


def poiseuille(L, U, nu, N=(8, 32), scheme="RK222"):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi * L), y=cn.walls(-L, L)), nu=nu, G=2 * nu * U / L ** 2)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u) + G*ex", "div(u) = 0")
    m.at("walls", u=0)
    s = m.simulate(N, scheme=scheme, dt=0.02 * L / U)

    def ic(x, y):
        X, q = x / L, 1 - (y / L) ** 2
        return np.array([U * (q - 1e-2 * 4 * (y / L) * q * np.cos(X)), U * 1e-2 * q * q * np.sin(X)])
    s.initial(u=ic)
    return s


def test_poiseuille_in_si_units():
    """A laboratory channel: the run in metres and seconds is the dimensionless one. It stopped on NaN at
    13 convective times, and was wrong by a factor 10 at 10."""
    s, r = poiseuille(**LAB), poiseuille(1.0, 1.0, 1e-3)
    for q in (s, r):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")             # 8 points along x
            q.run(steps=750)
    A, B = np.asarray(s.grid("u")) / LAB["U"], np.asarray(r.grid("u"))
    wave = np.max(np.abs(B - B.mean(axis=1, keepdims=True)))
    assert np.max(np.abs(A - B)) <= 1e-4 * wave
    y = np.ravel(r.coordinate("y"))
    assert np.max(np.abs(B[0].mean(axis=0) - (1 - y ** 2))) <= 1e-3


def test_factor_on_the_continuity_equation_changes_nothing():
    """0.01*div(u) = 0, the workaround of 0.5.0 to 0.5.2, gives the run of div(u) = 0 (Re = 1500, x = 105)."""
    out = {}
    for b in (1.0, 0.01, 100.0):
        m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), nu=1 / 1500, G=2 / 1500)
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u) + G*ex", f"{b!r}*div(u) = 0")
        m.at("walls", u=0)
        s = m.simulate((96, 32), scheme="RK222", dt=5e-3)
        assert len(s.plan.problem.plain_divergence_tau) == (0 if b == 0.01 else 1)

        def ic(x, y):
            q, noise = 1 - y ** 2, 1e-8 * np.cos(40 * x)
            return np.array([q - 4 * y * q * (1e-2 * np.cos(x) + noise), q * q * (1e-2 * np.sin(x) + 4e-7 * np.sin(40 * x))])
        s.initial(u=ic)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UnderResolvedWarning)
            # the wall layer of p at the start (wall tail 1.2e-3 at t = 0.5, limit 1e-3), not a growth
            warnings.filterwarnings("ignore", "a thin layer or a fine structure", UnderResolvedWarning)
            s.run(steps=600)
        out[b] = np.asarray(s.grid("u")), np.asarray(s.grid("p"))
    wave = np.max(np.abs(out[0.01][0][1]))
    for b in (1.0, 100.0):
        assert np.max(np.abs(out[b][0] - out[0.01][0])) <= 1e-5 * wave
        assert np.max(np.abs(out[b][1] - out[0.01][1])) <= 1e-3 * np.max(np.abs(out[0.01][1]))


def _checkpoint_pair(monkeypatch, tmp_path, scheme):
    """(path of a checkpoint written with coefficient 1, the solver of this version, the grid at writing)"""
    with monkeypatch.context() as c:
        c.setattr(divergence_tau, "DIVERGENCE_TAU_LIMIT", 1e300)
        old = poiseuille(**LAB, scheme=scheme)
        assert old.plan.problem.plain_divergence_tau == {}
        old.run(steps=5)
        path = tmp_path / "old.npz"
        old.save(path)
    new = poiseuille(**LAB, scheme=scheme)
    assert len(new.plan.problem.plain_divergence_tau) == 1
    assert equations_hash(new.plan.problem) == equations_hash(old.plan.problem)
    return path, new, np.asarray(old.grid("u"))


@pytest.mark.filterwarnings("ignore::conatus.errors.UnderResolvedWarning")
@pytest.mark.parametrize("scheme", ["RK222", "SBDF2"])
def test_checkpoint_of_an_earlier_version(monkeypatch, tmp_path, scheme):
    path, new, u = _checkpoint_pair(monkeypatch, tmp_path, scheme)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        new.restart(path)
    said = [str(w.message) for w in W if issubclass(w.category, CheckpointWarning)]
    assert len(said) == 1 and "coefficient of the divergence tau" in said[0], said
    assert np.array_equal(np.asarray(new.grid("u")), u)
    assert "divergence tau differs" in new.explain()
    new.run(steps=5)
    # its own checkpoint: nothing to say
    new.save(tmp_path / "new.npz")
    again = poiseuille(**LAB, scheme=scheme)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CheckpointWarning)
        again.restart(tmp_path / "new.npz")


# --------------------------------------------------------------------------- a step that varies, an ensemble
@pytest.mark.filterwarnings("ignore::conatus.errors.UnderResolvedWarning")
def test_step_that_varies():
    """The coefficient does not hold the step: noise decays as with a constant step."""
    s = poiseuille(**LAB)
    (rule,) = s.plan.problem.divergence_taus.values()
    before, dt = rule.amount(), s.solver.dt
    assert before > 0
    size = []
    for factor in (1.0, 0.5, 0.25, 1.0):
        s.solver.set_dt(factor * dt)
        s.run(steps=round(20 / factor))
        size.append(np.asarray(s.grid("u")))
    fixed = poiseuille(**LAB)
    fixed.run(steps=80)
    assert rule.amount() == before
    assert np.max(np.abs(size[-1] - np.asarray(fixed.grid("u")))) <= 1e-3 * np.max(np.abs(size[-1]))


def test_ensemble_has_the_coefficient_of_the_single_run():
    s = stokes(nu=1e-4, dt=1e-6)
    assert len(s.plan.problem.plain_divergence_tau) == 1
    X0 = 1e-3 * np.random.default_rng(3).standard_normal((2, s.solver.system.n))
    e = Ensemble(s.solver, 2, rhs="loop")
    e.set_states(X0)
    e.run(20)
    for x0, x in zip(X0, np.asarray(e.X), strict=True):
        one = stokes(nu=1e-4, dt=1e-6)
        one.solver.X = x0.copy()
        one.run(steps=20)
        assert np.array_equal(x, one.solver.X)


# ------------------------------------------------------------------------------ parameters that change
def orr_sommerfeld(Re=1000.0, k=1.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k), y=cn.walls(-1, 1)), Re=Re)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) + grad(p) - 1/Re*lap(u) = -u@grad(u) + 2/Re*ex", "div(u) = 0")
    m.at("walls", u=0)
    return m


def test_one_value_one_coefficient_in_a_parametric_pencil():
    """The coefficient follows Re, whatever the values before, and is the one of a fresh problem."""
    base = {"u": lambda x, y: np.array([1 - y ** 2, 0 * y]), "p": 0}
    N = (32, 24)
    P = orr_sommerfeld(100.0).linearize(about=base).parametric(over=("Re",), N=N, k=1.0)
    there = {}
    for Re in (100.0, 3000.0, 1e5, 3000.0, 100.0):
        L, M = P.matrices(Re=Re)
        if Re in there:
            assert np.array_equal(L, there[Re])
        there[Re] = L
    assert P._scaled is not None
    fresh = orr_sommerfeld(1e5).linearize(about=base).parametric(over=("Re",), N=N, k=1.0)
    F, _ = fresh.matrices(Re=1e5)
    assert np.max(np.abs(F - there[1e5])) <= 1e-9 * np.max(np.abs(F))
    dL, _ = P.derivative("Re", Re=1e5)
    h = 10.0
    fd = (P.matrices(Re=1e5 + h)[0] - P.matrices(Re=1e5 - h)[0]) / (2 * h)
    assert np.max(np.abs(dL - fd)) <= 1e-6 * np.max(np.abs(fd))


def test_discretize_at_other_parameters():
    """``discretize(problem, params=)`` gives the operator of a model compiled at these values."""
    from conatus.expert import discretize
    pb = orr_sommerfeld(100.0).compile((32, 24)).problem
    far = orr_sommerfeld(1e5).compile((32, 24)).problem
    assert pb.plain_divergence_tau == {} and len(far.plain_divergence_tau) == 1
    plan, ref = discretize(pb, params={"Re": 1e5}), discretize(far)
    for g, h in zip(plan.groups, ref.groups, strict=True):
        assert abs(plan.matrices(g).L - ref.matrices(h).L).max() == 0
    back = discretize(far, params={"Re": 100.0})
    here = discretize(pb)
    for g, h in zip(back.groups, here.groups, strict=True):
        assert abs(back.matrices(g).L - here.matrices(h).L).max() == 0


def test_steady_problem_keeps_coefficient_one():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), nu=1e-6)
    m.velocity("u")
    m.pressure("p")
    m.given(F=lambda x, y: np.array([np.sin(x) * y, 0 * x * y]), rank=1)
    m.equations("-nu*lap(u) + grad(p) = F", "div(u) = 0")
    m.at("walls", u=0)
    assert "with coefficient" not in " ".join(m.compile((32, 16)).gauge)
