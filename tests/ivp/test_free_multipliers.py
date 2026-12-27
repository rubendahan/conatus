"""Which combinations of the pressure and the taus does a step leave free, and which does it fix? Asked of the solve itself,
in every geometry, whatever fixes them: a gauge row, a tau alone in its row, the projection of m = 0 onto real fields, a
shift-reflect class. Only a free combination may be written as an extrapolated step mean: a fixed one grows by 1.19 per step
with CNLF2 (disk, annulus, pipe, Taylor-Couette, ball and shell stopped between steps 4100 and 4400)."""
import warnings

import numpy as np
import pytest

import conatus as cn
import conatus.expert as C
from conatus.adjoint import FlowMap
from conatus.ecs.pipe import pipe_flux_problem
from conatus.timestep import algebraic

NU, DT = 1e-3, 1e-2


def _flow(geometry, wall=0, at="walls"):
    m = cn.Model(geometry, nu=NU)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at(at, u=wall)
    return m


def _stream():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=NU)
    m.scalar("q")
    m.equations("dt(lap(q)) - nu*lap(lap(q)) = 0")
    m.at("walls", "q = 0", "dz(dz(q)) = 0")
    return m


def _box():
    return cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1))


CURVED = {
    "disk": (lambda: _flow(cn.Disk(1.0), at="wall"), (8, 16)),
    "annulus": (lambda: _flow(cn.Annulus(0.5, 1.5)), (8, 16)),
    "pipe": (lambda: _flow(cn.Pipe(1.0, 2.0), at="wall"), (8, 12, 4)),
    "taylor-couette": (lambda: _flow(cn.TaylorCouette(0.5, 1.5, 2.0)), (8, 12, 4)),
    "ball": (lambda: _flow(cn.Ball(1.0), at="wall"), (8, 6, 12)),
    "shell": (lambda: _flow(cn.Shell(0.5, 1.5)), (8, 6, 12)),
}
CASES = CURVED | {
    "channel": (lambda: _flow(_box()), (8, 16)),
    "channel, free slip": (lambda: _flow(_box(), cn.free_slip), (8, 16)),
    "streamfunction": (_stream, (8, 16)),
    "disk, free slip": (lambda: _flow(cn.Disk(1.0), cn.free_slip, "wall"), (8, 16)),
    "ball, free slip": (lambda: _flow(cn.Ball(1.0), cn.free_slip, "wall"), (8, 6, 12)),
}


def _solver(name, scheme="CNLF2"):
    if name == "pipe, shift-reflect":
        plan = pipe_flux_problem(m0=2, shift_reflect=True, Nphi=8, Nr=8, Nz=8, alpha=1.25, Re=200.0,
                                 dealias=1.5).plan
        return C.IVPSolver(plan, scheme, DT)
    make, size = CASES[name]
    return make().simulate(size, scheme=scheme, dt=DT).solver


def _noise(s, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(s.system.n)
    if np.iscomplexobj(np.zeros(1, s.system.dtype)):
        x = x + 1j * rng.standard_normal(s.system.n)
    return x


@pytest.mark.parametrize("name", [*CASES, "pipe, shift-reflect"])
def test_a_solve_returns_the_free_multipliers_and_only_them(name):
    """A history that holds multipliers q alone gives the right-hand side b L q. If the step leaves q free the solve
    absorbs it: q comes back, and nothing else moves. What the rule calls fixed must not depend on q at all."""
    s = _solver(name)
    d = algebraic.info(s)
    mc, fixed, proj = d["mult_cols"], d["mult_fixed"], algebraic.step_projection(s)
    a, b = 1 / (2 * DT), 0.5

    def back(q):
        X = np.zeros(s.system.n, s.system.dtype)
        X[mc] = q
        return s._solve_state(a, b, algebraic.impose(s, b * (s.system.L @ X), 0.0))

    noise = _noise(s)
    q = algebraic.projected_mean(fixed, proj, np.zeros_like(noise), mc, noise[mc])        # the free part of noise
    assert np.abs(q).max() > 0.1
    x = back(q)
    assert np.abs(x[mc] - q).max() < 1e-8 * np.abs(q).max()
    x[mc] = 0
    assert np.abs(x).max() < 1e-8 * np.abs(q).max()
    if fixed is not None:
        assert np.abs(fixed @ back(noise[mc])[mc]).max() < 1e-8


def _smooth(s):
    """Noise through three long implicit steps: smooth, and it meets the conditions."""
    X = _noise(s)
    for _ in range(3):
        X = s._solve_state(1.0, 100.0, algebraic.impose(s, s.system.M @ X, 0.0))
    s.set_state({})
    s.X = X / np.abs(X).max()
    return s


def _outside(s, size):
    """Multipliers that no real (or symmetric) field has: what a state given whole may carry at rounding level, larger."""
    X = np.zeros(s.system.n, s.system.dtype)
    mc = algebraic.info(s)["mult_cols"]
    X[mc] = _noise(s, 5)[mc]
    X[mc] -= algebraic.projected_mean(None, algebraic.step_projection(s), X, mc, X[mc])
    assert np.abs(X).max() > 0.1
    return size * X


def _pair(name, scheme):
    """The scheme and RK222 from one state."""
    s, ref = _solver(name, scheme), _solver(name, "RK222")
    if name == "pipe, shift-reflect":                      # constant flux: a perturbation of the laminar flow
        first = _solver(name, "SBDF2")
        first.X = first.symmetrize_state(5e-5 * _noise(first))
        first.run(20)
        x = np.array(first.X)
        for q in (s, ref):
            q.set_state({})
            q.X = x.copy()
    else:
        _smooth(s), _smooth(ref)
    # the solver refuses a step that leaves a declared symmetry class by more than 1e-9
    s.X = s.X + _outside(s, 1e-10 if name == "pipe, shift-reflect" else 1e-6)
    return s, ref


def _run_beside_rk222(name, scheme, steps, chunk):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, ref = _pair(name, scheme)
        mc = algebraic.info(s)["mult_cols"]
        for _ in range(steps // chunk):
            s.run(steps=chunk)
            ref.run(steps=chunk)
            X, Y = np.asarray(s.X), np.asarray(ref.X)
            size = np.abs(Y).max()
            assert np.abs(X[mc] - Y[mc]).max() < 1e-3 * size, s.iteration
            assert np.abs(X - Y).max() < 1e-3 * size, s.iteration


@pytest.mark.parametrize("name", [*CURVED, "pipe, shift-reflect"])
def test_cnlf2_over_1000_steps(name):
    """From a state whose pressure and taus are not those of a real field."""
    _run_beside_rk222(name, "CNLF2", 1000, 500)


@pytest.mark.slow
@pytest.mark.parametrize("name", CURVED)
def test_cnlf2_over_12000_steps(name):
    _run_beside_rk222(name, "CNLF2", 12000, 2000)


@pytest.mark.parametrize("scheme, steps", [("CNLF2", 4), ("CNAB2", 4), ("RK222", 4), ("RKGFY", 4), ("CNLF2", 1000)])
def test_flow_map_of_the_shell(scheme, steps):
    """The map is the solver's run; its tangent is its difference and its adjoint the transpose, on the pressure and
    the taus too."""
    s = _smooth(_solver("shell", scheme))
    x0 = np.array(s.X)
    fm = FlowMap(s, steps)
    end = fm(x0)
    # to rounding: the solver's history holds extrapolated multipliers, the trajectory's their means
    assert np.abs(fm.trajectory(x0)[-1] - end).max() < 1e-12 * max(10, steps) * np.abs(end).max()
    v, w = _noise(s, 2), _noise(s, 3)
    Jv, JTw = fm.jvp(x0, v), fm.vjp(x0, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dq = fm(x0 + v) - end                                       # a linear problem: exact
    assert np.abs(dq - Jv).max() < 1e-9 * np.abs(Jv).max()
    left, right = np.vdot(w, Jv).real, np.vdot(JTw, v).real
    assert abs(left - right) < 1e-10 * np.linalg.norm(w) * np.linalg.norm(Jv)


def _static_fields(eps, scheme="CNLF2", dt=1e-2):
    """A charge q and its potential in a channel, both without a time derivative. With the force eps*grad(phi), eps is a
    choice of units: u, p, q and eps*phi do not depend on it."""
    m = cn.Model(_box(), nu=0.1, eps=eps)
    m.velocity("u")
    m.pressure("p")
    m.scalar("phi")
    m.scalar("q")
    m.given(R=lambda x, z: np.cos(x) * np.cos(np.pi * z) + z, S=lambda z: 1 + z)
    m.equations("dt(u) - nu*lap(u) + grad(p) + eps*S*grad(phi) + q*ez = 0", "div(u) = 0", "eps*lap(phi) + q = 0",
                "lap(q) = R")
    m.at("walls", u=0, phi=0, q=0)
    return m.simulate((8, 16), scheme=scheme, dt=dt)


def test_the_choice_does_not_depend_on_units():
    n = {eps: algebraic.info(_static_fields(eps).solver)["n_fixed"] for eps in (1.0, 1e-6, 8.85e-12, 1e-20, 1e12)}
    assert len(set(n.values())) == 1, n


def test_static_fields_at_the_si_permittivity():
    fields = []
    for eps in (1.0, 8.85e-12):
        s = _static_fields(eps)
        s.run(steps=1000)
        fields.append({v: np.asarray(s.grid(v)) * (eps if v == "phi" else 1) for v in ("u", "p", "phi", "q")})
    for v, a in fields[0].items():
        assert np.abs(fields[1][v] - a).max() < 1e-6 * np.abs(a).max(), v


def test_flow_map_with_fixed_unknowns_of_two_sizes():
    """The projector is not symmetric here: the adjoint needs its transpose."""
    s = _static_fields(1e-3).solver
    fm = FlowMap(s, 5)
    x0 = np.zeros(s.system.n, s.system.dtype)
    v, w = _noise(s, 2), _noise(s, 3)
    Jv, JTw = fm.jvp(x0, v), fm.vjp(x0, w)
    assert abs(np.sum(w * Jv) - np.sum(JTw * v)) < 1e-10 * np.linalg.norm(w) * np.linalg.norm(Jv)


def test_fixed_part_with_one_free_combination_of_two_unknowns():
    """a p + b q = g with units far apart: C has the kernel of the row, whatever a and b."""
    for a, b in ((1.0, 1.0), (1e-14, 1.0), (1.0, 1e18)):
        C = algebraic.fixed_part(np.array([[a, b]]), [0, 1]).toarray()
        free = np.array([b, -a])
        assert np.abs(C @ free).max() < 1e-12 * np.abs(free).max()
        assert np.allclose(C @ C, C, rtol=1e-12)
        assert abs(np.trace(C) - 1) < 1e-12


def test_an_error_in_the_classification_is_not_hidden(monkeypatch):
    """The flow map used to go on without the rule of the multipliers, and the check of the start without the offset."""
    s = _smooth(_solver("channel"))
    fm = FlowMap(s, 2)

    def broken(*args, **kwargs):
        raise AttributeError("broken on purpose")
    monkeypatch.setattr(algebraic, "info", broken)
    with pytest.raises(AttributeError, match="on purpose"):
        FlowMap(s, 2)
    with pytest.raises(AttributeError, match="on purpose"):
        fm.explain()
    monkeypatch.undo()
    monkeypatch.setattr(algebraic._host(s), "scatter", broken)
    with pytest.raises(AttributeError, match="on purpose"):
        algebraic._offsets(s, algebraic.info(s), np.asarray(s.X))
