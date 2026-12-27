"""Pressure and taus over many steps: the combinations that an imposed row fixes by itself (the pressure level, a tau alone
in its row) are not extrapolated. Before, CNLF2 multiplied their rounding by 1.19 per step and every channel run with a
pressure stopped after some 4000 steps. Oracles: the closed-form decaying Stokes mode in a channel, with its pressure and a
hydrostatic one; the imposed rows themselves; the duality of the flow map."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import brentq

import conatus as cn
import conatus.expert as C
from conatus.adjoint.flowmap import FlowMap
from conatus.discretize import discretize
from conatus.ensembles import Ensemble
from conatus.errors import UnsupportedError
from conatus.timestep import IVPSolver, algebraic
from conatus.timestep.schemes import SCHEMES

NU = 0.1
FIRST = ("SBDF1", "RK111", "CNAB1")          # first-order schemes
P = brentq(lambda p: p * np.sin(p) + np.tanh(1.0) * np.cos(p), np.pi / 2, np.pi, xtol=1e-15)
RATE = -NU * (1 + P * P)                     # clamped Stokes mode of wavenumber 1 on (-1, 1)


def _u(x, z):
    g = np.cos(P * z) / np.cos(P) - np.cosh(z) / np.cosh(1.0)
    dg = -P * np.sin(P * z) / np.cos(P) - np.sinh(z) / np.cosh(1.0)
    return np.array([dg * np.cos(x), g * np.sin(x)])


def _p(x, z, t):
    """Pressure of that mode, plus sin(pi z)/pi from the force cos(pi z) ez (group k = 0)."""
    return RATE * np.sinh(z) / np.cosh(1.0) * np.sin(x) * np.exp(RATE * t) + np.sin(np.pi * z) / np.pi


def _channel(scheme, dt, N=24):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=NU)
    m.velocity("u")
    m.pressure("p")
    m.given(G=lambda z: np.cos(np.pi * z))
    m.equations("dt(u) - nu*lap(u) + grad(p) = G*ez", "div(u) = 0")
    m.at("walls", u=0)
    s = m.simulate((8, N), scheme=scheme, dt=dt)
    s.initial(u=_u, check=False)
    return s


def _mesh(s):
    return np.meshgrid(np.asarray(s.coordinate("x")), np.asarray(s.coordinate("z")), indexing="ij")


def _errors(s):
    X, Z = _mesh(s)
    p = np.asarray(s.grid("p"))
    q = _p(X, Z, s.t)
    u = np.abs(np.asarray(s.grid("u")) - _u(X, Z) * np.exp(RATE * s.t)).max()
    # the level of p is that of integ(p) = 0; both parts of q are odd in z or in x
    return u, np.abs(p - q).max()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_pressure_and_state_over_1000_steps(scheme):
    s = _channel(scheme, 1e-2)
    start = np.abs(np.asarray(s.solver.X)).max()
    s.run(steps=1000)
    u, p = _errors(s)
    lim = 2e-2 if scheme in FIRST else 1e-3
    assert u < lim and p < lim
    assert np.abs(np.asarray(s.solver.X)).max() < 10 * max(start, 1.0)      # 1.19**1000 = 1e75


@pytest.mark.parametrize("scheme", ["CNLF2", "MCNAB2", "CNAB2", "RKGFY", "RK222"])
def test_pressure_keeps_second_order(scheme):
    e = []
    for dt in (0.02, 0.01):
        s = _channel(scheme, dt)
        s.run(steps=round(1 / dt))
        e.append(_errors(s)[1])
    assert e[0] / e[1] > 3.2, e


@pytest.mark.parametrize("scheme", SCHEMES)
def test_taus_alone_in_a_row_do_not_grow(scheme):
    """Stress-free streamfunction form: in the group k = 0 two taus stand alone in the last rows."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=NU)
    m.scalar("q")
    m.equations("dt(lap(q)) - nu*lap(lap(q)) = 0")
    m.at("walls", "q = 0", "dz(dz(q)) = 0")
    s = m.simulate((8, 24), scheme=scheme, dt=1e-2)
    s.initial(q=lambda x, z: (1 + np.cos(x)) * np.cos(np.pi * z / 2), check=False)
    s.run(steps=600)
    X, Z = _mesh(s)
    b = np.pi ** 2 / 4
    exact = (np.exp(-NU * b * s.t) + np.exp(-NU * (1 + b) * s.t) * np.cos(X)) * np.cos(np.pi * Z / 2)
    assert np.abs(np.asarray(s.grid("q")) - exact).max() < (2e-2 if scheme in FIRST else 1e-3)
    assert np.abs(np.asarray(s.solver.X)).max() < 100


@pytest.mark.parametrize("scheme", ["CNLF2", "CNAB2", "MCNAB2", "RK222", "RKGFY", "RKSMR"])
def test_the_imposed_rows_hold_on_the_stored_state(scheme):
    s = _channel(scheme, 1e-2)
    s.run(steps=20)
    d = algebraic.info(s.solver)
    X = np.asarray(s.solver.X)
    size = np.asarray(d["absL"] @ np.abs(X)) + np.abs(d["G"])
    assert np.all(np.abs(d["Lr"] @ X - d["G"]) <= 1e-11 * np.maximum(size, 1.0))
    assert d["n_fixed"] >= 1 and "that the imposed rows fix" in algebraic.text(s.solver)


def test_no_multiplier_fixed_leaves_the_rule_as_it_was():
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), nu=1.0)
    m.scalar("q")
    m.equations("dt(q) - nu*lap(q) = 0")
    m.at("walls", q=0)
    s = m.simulate(16, scheme="CNLF2", dt=1e-3)
    assert algebraic.info(s.solver)["mult_fixed"] is None
    P = np.zeros(3)
    assert algebraic.fixed_mean(None, np.ones(3), P) is P


def test_fixed_part():
    rng = np.random.default_rng(1)
    B = np.zeros((7, 9), complex)
    B[0, [0, 2, 4]] = 1, -1 / 3, -1 / 15                   # a mean: one combination of three
    B[1, 5] = 1e-9                                         # alone in its row, small coefficient
    B[2:5, 6:8] = 1e6 * (rng.standard_normal((3, 2)) + 1j * rng.standard_normal((3, 2)))      # both fixed
    B[5] = 0                                               # B[6]: twice the same equation
    B[6] = 7 * B[0]
    C = algebraic.fixed_part(sp.csr_matrix(B)).toarray()
    assert np.allclose(C, C.conj().T) and np.allclose(C @ C, C)
    assert round(np.trace(C).real) == 4
    assert C[5, 5] == 1 and np.allclose(C[6:8, 6:8], np.eye(2))
    assert not C[[1, 3, 8]].any()
    p = rng.standard_normal(9)
    assert np.allclose(B @ (p - C @ p), 0, atol=1e-9)
    assert algebraic.fixed_part(sp.csr_matrix((3, 4))) is None


@pytest.mark.parametrize("scheme", ["CNLF2", "CNAB2", "MCNAB2", "RK222", "RKGFY", "RKSMR"])
def test_flow_map_tangent_and_adjoint(scheme):
    """The map is affine here: its tangent equals a difference of two runs, for perturbations of the multipliers too."""
    s = _channel(scheme, 1e-2, N=12)
    rng = np.random.default_rng(2)
    X0 = np.asarray(s.solver.X).copy()
    V, W = rng.standard_normal((2, X0.size))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in (1, 2, 5):
            fm = s.flowmap(n * 1e-2)
            J = np.asarray(fm.jvp(X0, V))
            diff = np.asarray(fm(X0 + V)) - np.asarray(fm(X0))
            assert np.abs(J - diff).max() < 1e-7 * np.abs(diff).max()
            assert abs(W @ J - np.asarray(fm.vjp(X0, W)) @ V) < 1e-9 * np.linalg.norm(W) * np.linalg.norm(J)


def _moving_level(scheme, dt=1e-2):
    """Stokes flow whose pressure level is a given function of time: integ(p) = sin(5 t)."""
    cs = C.CartesianCoordinates("x", "z")
    x, z = cs.coords
    bz = C.Chebyshev(z, 12, (-1, 1), dealias=1)
    D = C.Domain(cs, [C.RealFourier(x, 8, (0, 2 * np.pi), dealias=1), bz])
    Dx, t = D.without(z), C.Parameter("t", 0.0)
    u, p, tp = C.VectorField("u", D), C.Field("p", D), C.Field("tp", C.Domain(cs, []))
    t1, t2 = C.VectorField("t1", Dx), C.VectorField("t2", Dx)
    pb = C.IVP([u, p, tp, t1, t2])
    pb.add_equation((C.div(u) + C.dot(C.unit_vector(z), C.lift(t2, bz, -1)) + tp, 0))
    pb.add_equation((C.dt(u) - NU * C.lap(u) + C.grad(p) + C.lift(t1, bz, -1) + C.lift(t2, bz, -2), 0))
    pb.add_equation((C.interp(u, z, "left"), 0))
    pb.add_equation((C.interp(u, z, "right"), 0))
    pb.add_equation((C.integ(p), C.sin(5 * t)))
    s = IVPSolver(discretize(pb), scheme, dt, time_parameter="t", bc_time="stage")
    s.set_state({u: _u}, t=0.0)
    return s


def _level_error(s, X, t):
    """Residual of the row integ(p) = sin(5 t) on the state X, relative to the size of the row."""
    row = s._bc_data()[1]
    L = s.system.L.tocsr()[row]
    G = np.asarray(s._data_rhs(t))[row]
    assert np.abs(G).max() > 1e-3                                      # the row carries the data
    return float((np.abs(L @ X - G) / (abs(L) @ np.abs(X) + np.abs(G))).max())


@pytest.mark.parametrize("scheme", ["CNLF2", "CNAB2", "MCNAB2", "RK222", "RK443", "RKGFY", "RKSMR"])
def test_a_level_that_moves_in_time_is_not_extrapolated(scheme):
    """Solver and flow map: the stored pressure has the level given at the time of the state. Extrapolating it
    after it was taken from the solve would be off by about theta dt g' (2 % here)."""
    s = _moving_level(scheme)
    assert algebraic.info(s)["n_fixed"] == 1
    s.run(4)
    X0, t0 = np.array(s.X), s.t
    assert _level_error(s, X0, t0) < 1e-12
    fm = FlowMap(s, 5, t0=t0)
    end = np.array(fm(X0))
    assert _level_error(s, end, t0 + 5e-2) < 1e-12
    replay = np.array(fm.trajectory(X0)[-1])
    assert _level_error(s, replay, t0 + 5e-2) < 1e-12
    assert np.abs(replay - end).max() < 1e-11 * np.abs(end).max()


@pytest.mark.parametrize("rhs", ["loop", "batched"])
def test_ensembles_refuse_a_level_that_moves_in_time(rhs):
    """An ensemble has constant data only: there its rule is checked by the bits of single runs (tests/ensembles)."""
    with pytest.raises(UnsupportedError, match="time-dependent"):
        Ensemble(_moving_level("RK222"), 2, rhs=rhs)


@pytest.mark.parametrize("columns", [(), (3,), (3, 2)])
def test_the_one_rule_on_a_value_that_moves(columns):
    """The two functions that the solver, the ensembles and the flow map call, on one member, on several, and on several tangents of each: the
    fixed part is the solve's, the rest is extrapolated."""
    rng = np.random.default_rng(3)
    Cf = algebraic.fixed_part(sp.csr_matrix(np.array([[1.0, 2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 3.0, 0.0]])))
    raw, P, P0, raw0 = rng.standard_normal((4, *columns, 5))
    now, before = algebraic.fixed_mean(Cf, raw, P), algebraic.fixed_mean(Cf, raw0, P0)
    out = algebraic.extrapolate(Cf, now, before, 0.5)
    F = Cf.toarray()
    assert np.allclose(out @ F, raw @ F)
    free = np.eye(5) - F
    assert np.allclose(out @ free, (P + 0.5 * (P - P0)) @ free)
    assert np.abs((now + 0.5 * (now - before) - out) @ F).max() > 1e-2      # the order of the two steps matters
