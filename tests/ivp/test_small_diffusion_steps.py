"""Time steps whose diffusion per step is small: heat, channel flow and variable coefficients keep the
digits of a dense solve. Oracles: closed-form decay, and NumPy's dense LU of the scaled matrices."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.adjoint import FlowMap
from conatus.errors import NumericalError
from conatus.discretize import conditioning
from conatus.discretize.equation_scale import equilibration_factors
from conatus.ensembles import Ensemble
from conatus.runtime import BorderedBanded

GAMMA = 1 - 1 / np.sqrt(2)


def box(period=2 * np.pi):
    return cn.Box(x=cn.periodic(period), z=cn.walls(-1, 1))


def scalar_divided(top, contrast):
    """dt(q) = div(mu grad q) divided by mu = top exp(-a (z + 1)), from top to top / contrast."""
    a = np.log(contrast) / 2
    m = cn.Model(box())
    m.scalar("q")
    m.given(r=lambda z: np.exp(a * (z + 1)) / top, h=lambda z: 0 * z - a)
    m.equations("r*dt(q) - lap(q) - h*dz(q) = 0")
    m.at("walls", q=0)
    return m


def velocity_divided(top, contrast):
    """Stokes flow with the same viscosity, momentum divided by it."""
    a = np.log(contrast) / 2
    m = cn.Model(box(2 * np.pi / 5))
    m.velocity("u")
    m.pressure("p")
    m.given(r=lambda z: np.exp(a * (z + 1)) / top, h=lambda z: 0 * z - a)
    m.equations("r*dt(u) - lap(u) - h*dz(u) + r*grad(p) = 0", "div(u) = 0")
    m.at("walls", u=0)
    return m


def degenerate(power):
    """mu = (1 + z)^power vanishes at the lower wall."""
    m = cn.Model(box())
    m.scalar("q")
    m.given(mu=lambda z: (1 + z)**power)
    m.equations("dt(q) - div(mu*grad(q)) = 0")
    m.at("walls", q=0)
    return m


def system(m, N, dt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return m.simulate((8, N), scheme="RK222", dt=dt).solver.system


def dense(system, dt, rhs, transpose=False):
    """Group by group: dense LU of the equilibrated matrix with one refinement."""
    x = np.zeros_like(rhs)
    for s in system.slots:
        A = (s.M + GAMMA * dt * s.L).toarray()
        A = A.T if transpose else A
        d, c = equilibration_factors(A)
        i = slice(s.offset, s.offset + s.size)
        Q = A * d[:, None] * c
        y = np.linalg.solve(Q, d * rhs[i])
        y += np.linalg.solve(Q, d * rhs[i] - Q @ y)
        x[i] = c * y
    return x


def consistent_rhs(y, rng):
    """M X for a smooth random X: the right-hand side of a time step."""
    X = rng.standard_normal(y.n) / (1 + np.arange(y.n) % 32)**3
    return y.M @ X


CASES = [pytest.param(lambda: scalar_divided(1e-4, 1e4), 32, 1e-4, id="scalar-1e4"),
         pytest.param(lambda: scalar_divided(1e-4, 1e2), 32, 1e-6, id="scalar-1e2"),
         pytest.param(lambda: velocity_divided(1e-4, np.exp(10.0)), 32, 1e-4, id="velocity-2e4"),
         pytest.param(lambda: velocity_divided(1e-4, 1e4), 64, 1e-6, id="velocity-1e4-N64")]


@pytest.mark.parametrize("make,N,dt", CASES)
def test_variable_coefficient_solves(make, N, dt, rng):
    y = system(make(), N, dt)
    b = consistent_rhs(y, rng)
    x, ref = y.solve(1.0, GAMMA * dt, b), dense(y, dt, b)
    fields = np.array([y.variables[int(k)].name in ("q", "u") for k in y.cols_obj])
    assert np.max(np.abs(x - ref)[fields]) < 1e-9 * np.max(np.abs(ref[fields]))
    # the transposed solve takes the same factors: <A^-1 b, c> = <b, A^-T c>
    c = np.where(fields, rng.standard_normal(y.n), 0.0)
    z = y.solve_transpose(1.0, GAMMA * dt, c)
    assert x @ c == pytest.approx(b @ z, rel=1e-8)
    assert "by row pivoting over the whole system" in y.explain()


@pytest.mark.parametrize("N,decades,dt", [(64, 28, 1e-1), (64, 28, 1e-3), (64, 32, 1e-3), (128, 32, 1e-5)])
def test_an_ill_conditioned_system_is_solved_not_refused(N, decades, dt, rng):
    """dz(rho)/rho with rho = exp(-decades z): the two products, each cut at N, leave entries up to 1e10 in the matrix
    (condition 1e10 to 1e13). A dense LU leaves a residual at rounding, so the step does too."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(rho=lambda z: np.exp(-decades * z))
    m.equations("dt(u) - lap(u) + dz(rho)/rho*u = 0")
    m.at("walls", u=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = m.simulate(N, scheme="SBDF2", dt=dt).solver.system
        for a in (1.0, 1.5):                             # the first step and the later ones
            A = a / dt * y.M + y.L
            b = A @ rng.standard_normal(y.n)
            x = y.solve(a / dt, 1.0, b)
            assert np.max(np.abs(b - A @ x) / (abs(A) @ np.abs(x) + np.abs(b))) < 1e-12


def nearly_repeated(near):
    """A fourth-order equation with q = 0 and q + near dz(q) = 0 at one wall: ill conditioned as 1 / near."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), e=near)
    m.scalar("q")
    m.equations("dt(q) + lap(lap(q)) = 0")
    m.at("bottom", "q = 0", "q + e*dz(q) = 0")
    m.at("top", "q = 0", "dz(q) = 0")
    return m


def test_an_ill_conditioned_run_warns_once():
    """Six factorizations, errors near 1e-4: one warning, a second only for an error ten times larger;
    none when the user was told that a coefficient of the same plan is the cause."""
    def texts(before):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s = nearly_repeated(1e-13).simulate(24, scheme="RK222", dt=1e-3).solver
            if before:
                conditioning._SAID[s.system.plan] = before
            s.run(2)
            for dt in (9e-4, 8e-4, 7e-4, 6e-4, 5e-4):
                s.set_dt(dt)
                s.run(1)
        return [str(x.message) for x in w if "ill conditioned" in str(x.message)]
    assert 1 <= len(texts(0.0)) <= 2
    assert texts(1.0) == []


@pytest.mark.parametrize("nudt", [1e-8, 1e-10, 1e-12])
@pytest.mark.parametrize("flow", ["heat", "channel"])
def test_decay_of_the_slowest_mode(flow, nudt):
    """q (or the wall-parallel velocity) = cos(pi z / 2) exp(-nu pi^2 t / 4), 1000 steps."""
    nu, dt, steps = 1e-5, nudt / 1e-5, 1000
    m = cn.Model(box(), nu=nu)
    if flow == "heat":
        m.scalar("q")
        m.equations("dt(q) - nu*lap(q) = 0")
        m.at("walls", q=0)
        start = {"q": lambda x, z: np.cos(np.pi * z / 2)}
    else:
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
        m.at("walls", u=0)
        start = {"u": lambda x, z: (np.cos(np.pi * z / 2) + 0 * x, 0 * x * z)}
    sim = m.simulate((8, 32), scheme="RK222", dt=dt)
    sim.initial(**start)
    X0 = sim.solver.X.copy()
    sim.solver.run(steps)
    y = sim.solver.system
    fields = np.array([y.variables[int(k)].name in ("q", "u") for k in y.cols_obj])
    exact = X0 * np.exp(-nu * np.pi**2 / 4 * steps * dt)
    assert np.max(np.abs(sim.solver.X - exact)[fields]) < 1e-10 * np.max(np.abs(X0[fields]))


@pytest.mark.parametrize("dt", [pytest.param(2.5e-3, id="control"), 1e-12])
@pytest.mark.parametrize("power,N", [(2, 32), (2, 64), (2, 128), (3, 64)])
def test_diffusivity_that_vanishes_at_a_wall(power, N, dt, rng):
    """The small step lost digits in 0.5.2; the large one did not and is a control."""
    y = system(degenerate(power), N, dt)
    b = consistent_rhs(y, rng)
    x, ref = y.solve(1.0, GAMMA * dt, b), dense(y, dt, b)
    q = np.array([y.variables[int(k)].name == "q" for k in y.cols_obj])
    assert np.max(np.abs(x - ref)[q]) < 1e-9 * np.max(np.abs(ref[q]))


def test_flow_map_and_its_adjoint(rng):
    """Ten steps of the divided velocity form: <J v, w> = <v, J^T w>."""
    sim = velocity_divided(1e-4, np.exp(10.0)).simulate((8, 32), scheme="RK222", dt=1e-4)
    fm = FlowMap(sim.solver, 10)
    X0, v, w = np.zeros(fm.n), rng.standard_normal(fm.n), rng.standard_normal(fm.n)
    Jv, Jtw = fm.jvp(X0, v), fm.vjp(X0, w)
    size = min(np.linalg.norm(Jv) * np.linalg.norm(w), np.linalg.norm(v) * np.linalg.norm(Jtw))
    assert abs(Jv @ w - v @ Jtw) < 1e-7 * size


def test_solves_are_judged_unknown_by_unknown():
    """The columns of u, p and of the constant that sets the level of p carry their variable's number, those of the
    lifted taus -1; each figure is its unknown's."""
    y = system(velocity_divided(1e-4, 1e4), 32, 1e-6)
    names = [v.name for v in y.variables]
    for _idx, _rows, cols in y._buckets:
        for got, var in zip(y.column_unknowns(cols).ravel(), y.cols_obj[cols].ravel(), strict=True):
            lifted = names[var] not in ("u", "p") and bool(y.variables[var].domain.bases)
            assert got == (-1 if lifted else var)
    assert any(not v.domain.bases for v in y.variables)
    idx, _, cols = y._buckets[0]
    s = y.slots[idx[0]]
    A = (s.M + GAMMA * 1e-6 * s.L).tocsr()[s.rperm][:, s.cperm]
    f = BorderedBanded(A, range(s.n_border), dtype=y.dtype, unknown=y.column_unknowns(cols)[0])
    assert f.pivoted and f.errors_bordered[names.index("u")] > 1e-9 > 1e2 * f.errors_pivoted[names.index("u")]


def test_ensemble_names_the_group_and_the_member():
    sim = velocity_divided(1e-4, 1e4).simulate((8, 32), scheme="RK222", dt=1e-6)
    e = Ensemble(sim.solver, 3, rhs="batched")
    batches = e.sys.factor(1.0, GAMMA * 1e-6)
    single = [s.label for s in sim.solver.system.slots]
    assert sorted(x for f in batches for x in f.labels) == sorted(f"{g}, member {k}" for g in single for k in range(3))


@pytest.mark.parametrize("domain", ["annulus", "shell"])
def test_curved_domains(domain, rng):
    """Heat in an annulus and a shell at nu dt = 1e-12: each group against the dense LU.
    Controls: 0.5.2 was right here."""
    dt = 1e-9
    make = {"annulus": lambda: cn.Annulus(1.0, 2.0), "shell": lambda: cn.Shell(1.0, 2.0)}[domain]
    m = cn.Model(make(), nu=1e-3)
    m.scalar("q")
    m.equations("dt(q) - nu*lap(q) = 0")
    m.at("inner", q=0)
    m.at("outer", q=0)
    y = m.simulate((8, 32) if domain == "annulus" else (8, 6, 32), scheme="RK222", dt=dt).solver.system
    b = consistent_rhs(y, rng)
    x, ref = y.solve(1.0, GAMMA * dt, b), dense(y, dt, b)
    q = np.array([y.variables[int(k)].name == "q" for k in y.cols_obj])
    assert np.max(np.abs(x - ref)[q]) < 1e-9 * np.max(np.abs(ref[q]))


@pytest.mark.gpu
def test_gpu_run_with_wrong_solves_is_refused():
    sim = velocity_divided(1e-4, np.exp(10.0)).simulate((8, 32), scheme="RK222", dt=1e-4, backend="cuda")
    with pytest.raises(NumericalError, match="backend='cpu'"):
        sim.solver.run(1)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore::conatus.errors.CorrectnessWarning")
def test_gpu_run_that_loses_few_digits_runs():
    """Heat at nu dt = 1e-8: the GPU keeps 1e-7 over 200 steps, and explain() gives its accuracy."""
    m = cn.Model(box(), nu=1e-5)
    m.scalar("q")
    m.equations("dt(q) - nu*lap(q) = 0")
    m.at("walls", q=0)
    runs = {}
    for backend in ("cpu", "cuda"):
        sim = m.simulate((8, 32), scheme="RK222", dt=1e-3, backend=backend)
        sim.initial(q=lambda x, z: np.cos(np.pi * z / 2))
        sim.solver.run(200)
        runs[backend] = sim
    q = {k: np.asarray(v.coeffs("q")) for k, v in runs.items()}
    assert np.max(np.abs(q["cuda"] - q["cpu"])) < 1e-7 * np.max(np.abs(q["cpu"]))
    assert "GPU accuracy" in runs["cuda"].solver.system.explain()
