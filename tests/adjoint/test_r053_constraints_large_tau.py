"""The constraints on the state (continuity, walls) do not depend on the coefficient of a tau.

``b div(u) + c tau = 0`` and the wall conditions, tau free: the admissible velocities are the same for every
c > 0, for every viscosity (which enters no equation without a time derivative), and in every unit of length
(same Chebyshev and Fourier coefficients). A large c used to hide b div(u) in rows of unit norm: constraints
fell below the rank tolerance and were dropped without a word."""
import warnings
from fractions import Fraction

import numpy as np
import pytest
import scipy.linalg as sla

import conatus as cn
from conatus._constraints import _without_strays, eliminate_other_columns, rank_against
from conatus.adjoint.nlop import AdmissibleProjector, EnergyInnerProduct
from conatus.discretize import discretize
from conatus.discretize.divergence_tau import stabilize
from conatus.errors import CorrectnessWarning, InputTypeError, RankError
from conatus.growth import periodic_operator
from conatus.ir import IVP, CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, diff, dt, integ, interp, lap, lift
from conatus.timestep import IVPSolver


def channel_projector(H=1.0, nu=1.0, Nx=6, N=13, a=1.0, b=1.0):
    """The projector of a plane channel flow of height H, viscosity nu (u, v; no slip). ``a``, ``b``: factors of
    the momentum and of the continuity equation."""
    cs = CartesianCoordinates("x", "y")
    x, y = cs.coords
    bx, by = RealFourier(x, Nx, (0, 6 * H), dealias=1.5), Chebyshev(y, N, (0, H), dealias=1.5)
    D = Domain(cs, [bx, by])
    D0 = D.without(y)
    u, v, p, tp = Field("u", D), Field("v", D), Field("p", D), Field("tp", Domain(cs, []))
    t = {c: (Field(f"t{c}1", D0), Field(f"t{c}2", D0)) for c in "uv"}

    def lifts(c):
        return lift(t[c][0], by, -1) + lift(t[c][1], by, -2)
    pb = IVP([u, v, p, tp, *t["u"], *t["v"]], name="channel")
    pb.add_equation((b * (diff(u, x) + diff(v, y)) + lift(t["v"][1], by, -1) + tp, 0))
    pb.add_equation((a * (dt(u) - nu * lap(u) + diff(p, x)) + lifts("u"), -a * (u * diff(u, x) + v * diff(u, y))))
    pb.add_equation((a * (dt(v) - nu * lap(v) + diff(p, y)) + lifts("v"), -a * (u * diff(v, x) + v * diff(v, y))))
    for f in (u, v):
        for side in ("left", "right"):
            pb.add_equation((interp(f, y, side), 0))
    pb.add_equation((integ(p), 0))
    stabilize(pb, 0, 2, v, lift(t["v"][1], by, -1), [bx, by])
    s = IVPSolver(discretize(pb), "RK443", 1e-3)
    return AdmissibleProjector(EnergyInnerProduct(s, ("u", "v")))


def outside(P, Q):
    """Relative energy norm of what ``Q`` removes from a random field projected by ``P``."""
    v = P(np.random.default_rng(1).standard_normal(P.n))
    e = Q(v) - v
    return np.sqrt(Q.ip.energy(e) / Q.ip.energy(v))


@pytest.mark.parametrize("H, nu", [(1.0, 1.0), (1.0, 1e-6), (1e-6, 1.0), (1e4, 1.0), (1e5, 1.0), (1e6, 1.0), (1e6, 1e-6), (1e3, 1.5e-5)])
def test_projector_in_any_unit_and_viscosity(H, nu):
    Q = channel_projector()
    P = channel_projector(H, nu)
    assert P.ranks == Q.ranks
    assert outside(P, Q) < 1e-12 and outside(Q, P) < 1e-12


@pytest.mark.parametrize("a, b", [(1e6, 1.0), (1e-6, 1.0), (1.0, 1e6), (1.0, 1e-6)])
def test_projector_with_an_equation_multiplied(a, b):
    Q, P = channel_projector(), channel_projector(a=a, b=b)
    assert P.ranks == Q.ranks
    assert outside(P, Q) < 1e-12 and outside(Q, P) < 1e-12


def _flow(nu, H=1.0, U=1.0, a=1.0, b=1.0, steady=False):
    """A plane flow between walls at -H and H, speed U; a, b as above."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi * H, complex=True), y=cn.walls(-H, H)), nu=nu)
    u, _ = m.velocity("u"), m.pressure("p")
    m.equations(f"{a!r}*dt(u) - {a!r}*nu*lap(u) + {a!r}*grad(p) = -{a!r}*(u@grad(u))", f"{b!r}*div(u) = 0")
    m.at("walls", u=0)
    if steady:
        return m.linearize(about={u: lambda x, y: (U * (1 - (y / H) ** 2), 0 * y)}, base_residual="accept")
    return m.linearize(about={u: lambda x, y, t: (U * (1 + np.cos(2 * np.pi * t)) * (1 - (y / H) ** 2), 0 * y)},
                       period=1.0, base_residual="accept")


@pytest.mark.parametrize("H, nu", [(1.0, 1.0), (1.0, 1e-6), (1e6, 1.0), (1e6, 1e-6)])
def test_admissible_states_of_a_periodic_base(H, nu):
    """The same states as at H = nu = 1, k H fixed (the shift and scaling of y change no coefficient)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z0 = _flow(1.0).periodic_operator(16, k=20.0).admissible_basis()
        Z = _flow(nu, H).periodic_operator(16, k=20.0 / H).admissible_basis()
    assert Z.shape == Z0.shape
    assert np.linalg.norm(Z - Z0 @ (Z0.conj().T @ Z)) < 1e-10


# the length in the unit L, the time in the same unit: H -> L H, U -> L U, nu -> L^2 nu, k -> k / L
SAME = [dict(L=1e6), dict(L=1e-6), dict(a=1e6), dict(a=1e-6), dict(b=1e6), dict(b=1e-6), dict(L=1e6, b=1e-6)]


@pytest.mark.parametrize("steady", [True, False])
def test_the_gain_in_two_units_and_with_an_equation_multiplied(steady):
    def run(L=1.0, a=1.0, b=1.0):
        lin = _flow(0.02 * L ** 2, H=L, U=L, a=a, b=b, steady=steady)
        op = lin.periodic_operator(24, k=1.0 / L)
        return op.admissible_basis(), lin.optimal_gain(24, k=1.0 / L, t0=0.0, T=0.5, steps=100, scheme="RK443").G
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z0, G0 = run()
        for case in SAME:
            Z, G = run(**case)
            assert Z.shape == Z0.shape, case
            assert np.linalg.norm(Z - Z0 @ (Z0.conj().T @ Z)) < 1e-10, case
            assert abs(G / G0 - 1) < 1e-7, (case, G, G0)


def _rows(c):
    """Two rows of continuity that share a tau, a wall row and a row solved by another unknown; tau * c."""
    Cs = np.random.default_rng(3).standard_normal((4, 6))
    Co = np.array([[0.5, 0], [-0.5, 0], [0, 0], [0.5, 1.0]]) * [c, 1.0]
    return Cs, Co


@pytest.mark.parametrize("c", [1e-12, 1e-6, 1.0, 1e6, 1e10, 1e12])
@pytest.mark.parametrize("unit", [1e-12, 1.0, 1e12])
def test_an_auxiliary_unknown_has_no_unit(c, unit):
    want = sla.orth(sla.null_space(np.hstack(_rows(1.0)))[:6])
    Cs, Co = _rows(c)
    D = np.diag([unit, unit, 1.0, unit])
    K, ref, r = eliminate_other_columns(D @ Cs, D @ Co, 1e-10)
    s, Vh = np.linalg.svd(K, full_matrices=True)[1:]
    Z = Vh[rank_against(s, ref, 1e-10):].T
    assert r == 2 and Z.shape == want.shape == (6, 4)
    assert np.linalg.norm(Z - want @ (want.T @ Z)) < 1e-10


def test_a_rank_that_is_not_clear_is_refused():
    assert rank_against(np.array([1.0, 1e-3, 1e-15]), 1.0, 1e-10) == 2
    with pytest.raises(RankError, match="is not clear"):
        rank_against(np.array([1.0, 1e-3, 5e-11]), 1.0, 1e-10)


def _direction(Cs, Co):
    """The one constraint of a system on (u, v), a unit vector; None when there is none."""
    K, ref, _ = eliminate_other_columns(np.array(Cs), np.array(Co), 1e-10)
    s, Vh = np.linalg.svd(K, full_matrices=True)[1:]
    n = rank_against(s, ref, 1e-10)
    assert n <= 1
    return Vh[0] if n else None


@pytest.mark.parametrize("e", [1e-6, 1e-9, 1e-14, 1e-16])
@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
def test_a_small_coefficient_of_the_state_is_no_reason_to_refuse(e, unit):
    """p = e u, p = v: the constraint is v = e u, known to rounding for any e."""
    v = _direction([[0.3 * e, 0], [0, 0.7]], np.array([[0.3], [0.7]]) * unit)
    assert abs(v @ [1.0, e]) < 1e-15 < abs(v[1])


@pytest.mark.parametrize("unit", [1e-9, 1.0, 1e9])
def test_a_constraint_is_accurate_or_refused(unit):
    """p - q + e u = 0, p = q = r = v, coefficients not exact in binary. Exact: u = 0. The rounding of p - q is of the
    size of v: the constraint is u + O(eps / e) v = 0, kept only when that is small."""
    Co = np.array([[0.3, -0.3, 0], [0.7, -0.7, 0], [0, 1 / 3, -1 / 3], [0, 0, 0.3]]) * unit
    for e in (1e-3, 1e-6, 1e-8):
        assert abs(_direction([[e, 0], [0, 0], [0, 0], [0, 0.3]], Co)[1]) < 1e-15 / e
    with pytest.raises(RankError, match="is not clear"):
        _direction([[1e-12, 0], [0, 0], [0, 0], [0, 0.3]], Co)


CHAIN = [[0, 0, 0], [0.7, -0.7, 0], [0, 1 / 3, -1 / 3], [0, 0, 0.3]]
NAMES = (("u", "v"), ("p", "q", "r"))


@pytest.mark.parametrize("e", [1e-14, 1e-16, 1e-30, 1e-300])
def test_an_equation_left_out_as_rounding_is_told(e):
    """The chain above below rounding: told, with the unknowns; and the two remedies of the message."""
    Co = np.array([[0.3, -0.3, 0], *CHAIN[1:]])
    Cs = np.array([[e, 0], [0, 0], [0, 0], [0, 0.3]])
    with pytest.warns(CorrectnessWarning, match="terms of u are .* of those of p, q"):
        K = eliminate_other_columns(Cs, Co, 1e-10, names=NAMES)[0]
    assert np.linalg.svd(K, compute_uv=False)[0] < 1e-13
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert abs(_direction(Cs, CHAIN)[1]) < 1e-15                                # p and q substituted by hand: e u = 0
        assert abs(_direction(Cs * [1 / e, 1], Co)[1]) < 1e-14       # u in a unit that suits


def test_a_refusal_names_the_unknowns_and_the_coefficient():
    with pytest.raises(RankError, match=r"constraint on u is not clear: once p, q are eliminated from 2 equations .* 2\.4e-12 of"):
        eliminate_other_columns(np.array([[1e-12, 0], [0, 0], [0, 0], [0, 0.3]]), np.array([[0.3, -0.3, 0], *CHAIN[1:]]),
                                1e-10, names=NAMES)


@pytest.mark.parametrize("unit", 10.0 ** np.arange(-9, 13, 3))
@pytest.mark.parametrize("N", [16, 48])
def test_the_rounding_of_an_exact_zero_is_not_told(unit, N):
    """Walls and continuity, a tau of any size; an equation written twice, with a small coefficient."""
    d = np.column_stack([np.r_[np.polynomial.chebyshev.chebder(e), 0.0][:N] for e in np.eye(N)])
    w, z, one = np.stack([np.ones(N), (-1.0) ** np.arange(N)]), np.zeros((2, N)), np.eye(N)
    Cs = np.vstack([np.hstack([1j * one, d]), np.hstack([w, z]), np.hstack([z, w])])
    Co = np.vstack([unit * (one[:, -1:] + d[:, -1:]), np.zeros((4, 1))])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eliminate_other_columns(Cs, Co, 1e-10)
        eliminate_other_columns(np.array([[1e-15], [2e-15]]), np.array([[1.0, 1.0], [2.0, 2.0]]) * unit, 1e-10)


@pytest.mark.parametrize("c", [1.0, 1e8, 1e12, 1e16])
@pytest.mark.parametrize("unit", [1e-12, 1.0, 1e12])
def test_the_rounding_of_the_assembly_is_not_a_coefficient(c, unit):
    """A tau in two rows of an equation, with 1e-16 of its coefficient in the others: the states without these entries."""
    rng = np.random.default_rng(5)
    Cs = rng.standard_normal((8, 10)) * unit
    Co = np.zeros((8, 1))
    Co[:2, 0] = 0.25 * c, c
    want = sla.null_space(np.vstack([Cs[:1] - 0.25 * Cs[1:2], Cs[2:]]) / unit)
    Co[2:, 0] = 1e-16 * c * rng.uniform(-1, 1, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        K, ref, r = eliminate_other_columns(Cs, Co, 1e-10, equations=np.zeros(8, int))
    s, Vh = np.linalg.svd(K, full_matrices=True)[1:]
    Z = Vh[rank_against(s, ref, 1e-10):].T
    assert r == 1 and Z.shape == want.shape == (10, 3)
    assert np.linalg.norm(Z - want @ (want.T @ Z)) < 1e-12


@pytest.mark.parametrize("seed", range(20))
def test_what_counts_as_rounding_does_not_follow_a_unit(seed):
    """Each equation times a power of two, each unknown in a unit that is one: the same entries are taken out and the
    others keep every bit. The factor of an equation multiplies all that its entries are compared with."""
    rng = np.random.default_rng(seed)
    eqs = rng.integers(0, 4, 24)
    Co = rng.standard_normal((24, 6)) * 10.0 ** rng.integers(-25, 3, (24, 6)) * (rng.random((24, 6)) < 0.7)
    out = _without_strays(Co, eqs)
    assert 0 < np.count_nonzero(out) < np.count_nonzero(Co)
    for _ in range(20):
        D = 2.0 ** rng.integers(-200, 201, 4)[eqs][:, None]
        E = 2.0 ** rng.integers(-200, 201, 6)
        assert np.array_equal(_without_strays(D * Co * E, eqs), D * out * E)
    assert np.array_equal(_without_strays(Co, np.arange(24)), Co) and _without_strays(Co, None) is Co


def porous_wall(kap, w):
    """v = kap p and u = 0 at the top, an open bottom (p = 2 nu dy v, no shear), nu = 1e-6; ``w``: the factors of
    continuity and of the four conditions. Continuity (24 rows, one with its tau), u = 0, the shear and v = kap p:
    25 constraints on 48."""
    nu, N = 1e-6, 24

    def build(par):
        k = par["kx"]
        cs = CartesianCoordinates("y")
        y = cs["y"]
        b = Chebyshev(y, N, (-1, 1), dealias=1)
        D = Domain(cs, [b])
        D0 = D.without(y)
        U, u, v, p = (Field(n, D) for n in ("U", "u", "v", "p"))
        t = [Field(f"t{i}", D0) for i in range(4)]

        def lap(f):
            return diff(diff(f, y), y) - k * k * f
        pb = IVP([u, v, p, *t], name="porous")
        for e in (w[0] * (1j * k * u + diff(v, y) + lift(t[2], b, -1)),
                  dt(u) + 1j * k * p - nu * lap(u) + 1j * k * U * u + lift(t[0], b, -1) + lift(t[1], b, -2),
                  dt(v) + diff(p, y) - nu * lap(v) + 1j * k * U * v + lift(t[2], b, -1) + lift(t[3], b, -2),
                  w[1] * interp(diff(u, y) + 1j * k * v, y, -1), w[2] * interp(p - 2 * nu * diff(v, y), y, -1),
                  w[3] * interp(u, y, 1), w[4] * interp(v - kap * p, y, 1)):
            pb.add_equation((e, 0))
        return pb
    prof = lambda Y: 0.5 * (1 - Y ** 2) + 0j  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        return periodic_operator(build, {"U": {1: prof, -1: prof}}, 1.0, 0.0, fields=("u", "v")).admissible_basis()


@pytest.mark.parametrize("w", [1e-9, 1e-4, 1.0, 1e4, 1e9])
def test_a_porous_wall_and_the_factor_of_its_equation(w):
    """kap was compared with the coefficient 1 of p at the bottom: 22 states instead of 23 for w = 1e-4."""
    assert porous_wall(1e-12, [1, 1, 1, 1, w]).shape == (48, 23)


@pytest.mark.parametrize("kap", [1e-10, 1e-11, 1e-12, 1e-13])
def test_a_porous_wall_and_factors_of_all_its_equations(kap):
    """With five rounds of scaling, one draw in four at kap = 1e-13 had a constraint too many, others were refused."""
    rng = np.random.default_rng(3)
    Z = porous_wall(kap, np.ones(5))
    for _ in range(12):
        Q = porous_wall(kap, 10.0 ** rng.uniform(-6, 6, 5))
        assert Q.shape == Z.shape == (48, 23) and np.linalg.norm(Q - Z @ (Z.conj().T @ Q)) < 1e-9


@pytest.mark.parametrize("kap", [1e-12, 1e-13])
def test_a_porous_wall_and_powers_of_two_on_its_equations(kap):
    """Whether five rounds of scaling are enough depends on the factors here; the number and the space of the constraints
    do not. Powers of two: the factors themselves add no rounding."""
    rng = np.random.default_rng(11)
    Z = porous_wall(kap, np.ones(5))
    assert Z.shape == (48, 23)
    for _ in range(20):
        Q = porous_wall(kap, 2.0 ** rng.integers(-20, 21, 5))
        assert Q.shape == Z.shape and np.linalg.norm(Q @ Q.conj().T - Z @ Z.conj().T, 2) < 1e-9


def slow_rows(n, kap):
    """n unknowns in n - 1 full rows, one of them held by kap alone: n independent rows, no constraint on the state."""
    rng = np.random.default_rng(3)
    Co = np.vstack([rng.standard_normal((n - 1, n)), kap * np.eye(n)[:1]])
    return np.vstack([0.3 * rng.standard_normal((n - 1, n + 1)), np.eye(n + 1)[:1]]), Co


@pytest.mark.parametrize("n", [6, 12, 24, 48])
@pytest.mark.parametrize("kap", [1e-6, 1e-9, 1e-12])
def test_a_small_coefficient_that_shows_slowly(n, kap):
    """The sizes grow by sqrt(n / (n - 1)) a round; stopped at five, or at a growth of 1.1, one constraint for n = 24."""
    Cs, Co = slow_rows(n, kap)
    for f in (0, 6):
        w = 10.0 ** np.random.default_rng(n).uniform(-f, f, (n, 1))
        K, _, r = eliminate_other_columns(w * Cs, w * Co, 1e-10)
        assert r == n and K.shape[0] == 0


def test_two_small_coefficients_that_hide_one_another():
    """Three unknowns in three independent rows, so no constraint; 1.75e-9 b beside the state, b held to a by 1.86e-9. The
    vanishing combination has b = 4e-9: taken for rounding, it gave one constraint without a word."""
    Cs = np.array([[-0.4375, 1.0], [0.0, -0.5], [0.5, -0.8125]])
    Co = np.array([[0.4375, -0.8125, -0.9375], [0.0, -1.75e-9, 0.0], [-1.86e-9, 0.5, 0.0]])
    K, _, r = eliminate_other_columns(Cs, Co, 1e-10)
    assert r == 3 and K.shape[0] == 0


@pytest.mark.parametrize("case", ["slow 1e-3", "slow 1e-9", "slow 1e-12", "copy"])
def test_the_scaling_does_not_follow_factors_and_units(case):
    """Powers of two on the unknowns: the same bits. On the equations too: the same rank and the same constraints."""
    if case == "copy":                                  # a third unknown equal to the sum of the two others
        Cs, Co = np.eye(4)[:, :2] + 0.5, np.array([[1.0, 0.25, 1.25], [0.5, -1.0, -0.5], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    else:
        Cs, Co = slow_rows(12, float(case.split()[1]))
    K, ref, r = eliminate_other_columns(Cs, Co, 1e-10)
    rng = np.random.default_rng(5)

    def space(K, ref):
        V = np.linalg.svd(K)[2][:rank_against(np.linalg.svd(K, compute_uv=False), ref, 1e-10)] if K.size else K
        return V.conj().T @ V
    for _ in range(20):
        q, e = 2.0 ** rng.integers(-20, 21, Co.shape[1]), 2.0 ** rng.integers(-20, 21, (Co.shape[0], 1))
        a = eliminate_other_columns(Cs, Co * q, 1e-10)
        assert np.array_equal(a[0], K) and a[1:] == (ref, r)
        a = eliminate_other_columns(e * Cs, e * Co * q, 1e-10)
        assert a[2] == r and np.allclose(space(*a[:2]), space(K, ref), rtol=0, atol=1e-9)


def test_a_scaling_that_does_not_settle_is_refused(monkeypatch):
    import conatus._constraints as c
    monkeypatch.setattr(c, "EQUILIBRATION_LIMIT", 8)
    with pytest.raises(RankError, match="the sizes of .* do not settle in 8 rounds"):
        eliminate_other_columns(*slow_rows(6, 1e-12), 1e-10)
    assert eliminate_other_columns(*slow_rows(6, 1e-3), 1e-10)[2] == 6


@pytest.mark.parametrize("N", [16, 48, 96])
@pytest.mark.parametrize("twice", [False, True])
def test_a_streamfunction_has_no_limit_of_the_scaling(N, twice, monkeypatch):
    """w + lap psi + two taus = 0, psi = psi' = 0 at both walls: two constraints on w, a redundant tau or not. Scaled for ever,
    psi outgrows w and a constraint is lost for N = 48. Five rounds are enough, so a limit of six is never reached."""
    import conatus._constraints as c
    monkeypatch.setattr(c, "EQUILIBRATION_LIMIT", 6)
    D = np.vstack([np.polynomial.chebyshev.chebder(np.eye(N)), np.zeros((1, N))])
    walls = np.stack([np.ones(N), (-1.0) ** np.arange(N)])
    Co = np.block([[D @ D - np.eye(N), np.eye(N)[:, -2:]], [walls, np.zeros((2, 2))], [walls @ D, np.zeros((2, 2))]])
    Co = np.hstack([Co, Co[:, -1:]]) if twice else Co
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        K, ref, _ = eliminate_other_columns(np.vstack([np.eye(N), np.zeros((4, N))]), Co, 1e-10)
    assert rank_against(np.linalg.svd(K, compute_uv=False), ref, 1e-10) == 2


def test_a_model_with_an_equation_left_out():
    """0.3 (p - q) + e u = 0, p = q = r = v beside dt(u) + s = 0, dt(v) + v = 0: u = 0 at every point."""
    from conatus.growth import periodic_operator
    from conatus.growth.periodic import _energy_basis

    def op(e, a=0.3):
        def build(par):
            cs = CartesianCoordinates("y")
            D = Domain(cs, [Chebyshev(cs["y"], 8, (-1.0, 1.0), dealias=1)])
            u, v, p, q, r, s, U = (Field(n, D) for n in ("u", "v", "p", "q", "r", "s", "U"))
            pb = IVP([u, v, p, q, r, s], name="chain")
            for lhs in (dt(u) + s, dt(v) + v + U * v, a * (p - q) + e * u if a else e * u, 0.7 * (p - q), q - r, r - v):
                pb.add_equation((lhs, 0))
            return pb
        return periodic_operator(build, {"U": {1: lambda y: 0.5 * y, -1: lambda y: 0.5 * y}}, 1.0, 0.0, fields=("u", "v"))
    with pytest.warns(CorrectnessWarning, match="terms of u are .* of those of p, q"):
        assert op(1e-14).admissible_basis().shape == (16, 16)
    with pytest.warns(CorrectnessWarning, match="terms of u are .* of those of p, q"):
        _energy_basis(op(1e-14))
    with pytest.raises(RankError, match="constraint on u is not clear: once p, q are eliminated"):
        op(1e-12).admissible_basis()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for good in (op(1.0), op(1e-14, a=0.0)):
            assert good.admissible_basis().shape == (16, 8)


def test_a_row_with_almost_no_state_does_not_blur_the_others():
    """Four equations, a state of three numbers and three auxiliary unknowns; the state enters the first with 1e-16. Against elimination
    in rational numbers. A unit in which that row counts like the others makes the elimination ill conditioned."""
    Cs = np.array([[-8e-17, 7e-17, 6e-17], [0, 0, -0.875], [0, -0.6875, 0], [-0.40625, 0, 0]])
    Co = np.array([[0, -0.5625, 0.75], [0, -0.96875, -0.8125], [0.578125, 0, 0.890625], [-0.34375, -0.90625, 0.84375]])
    A, B = ([[Fraction(float(x)) for x in row] for row in C] for C in (Co, Cs))

    def det(a, b, c):
        return sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))
    y = [(-1) ** i * det(*(A[j] for j in range(4) if j != i)) for i in range(4)]        # y A = 0: the cofactors
    want = np.array([[float(sum(y[i] * B[i][j] for i in range(4))) for j in range(3)]])
    K, ref, r = eliminate_other_columns(Cs, Co, 1e-10)
    s, Vh = np.linalg.svd(K, full_matrices=True)[1:]
    assert r == 3 and rank_against(s, ref, 1e-10) == len(want) == 1
    assert np.linalg.norm(want @ Vh[1:].T) < 1e-13 * np.linalg.norm(want)


@pytest.mark.parametrize("unit", [1e-15, 1e-12, 1e-11, 1e-9, 1e-3, 1e6, 1e9, 1e15])
@pytest.mark.parametrize("N", [16, 48])
def test_an_unknown_in_a_small_unit_is_not_a_state_lost_in_rounding(unit, N):
    """w + unit (q'' - q) = 0 up to two taus, q = q' = 0 at both walls: two conditions on w, the same in every unit
    of q. All the rows that hold w hold q with a coefficient up to N^4 unit."""
    d = np.polynomial.chebyshev.chebder
    D = np.column_stack([np.r_[d(e), 0.0][:N] for e in np.eye(N)])
    w = np.stack([np.ones(N), (-1.0) ** np.arange(N)])
    Cs = np.vstack([np.eye(N), np.zeros((4, N))])

    def states(c):
        Co = np.zeros((N + 4, N + 2))
        Co[:, :N] = c * np.vstack([D @ D - np.eye(N), w, w @ D])
        Co[N - 2:N, N:] = np.eye(2)
        K, ref, _ = eliminate_other_columns(Cs, Co, 1e-10)
        s, Vh = np.linalg.svd(K, full_matrices=True)[1:]
        return Vh[rank_against(s, ref, 1e-10):].T
    Z0, Z = states(1.0), states(unit)
    assert Z.shape == Z0.shape == (N, N - 2) and np.linalg.norm(Z - Z0 @ (Z0.T @ Z)) < 1e-12


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("where", [0, 1])
def test_a_coefficient_that_is_not_finite_is_refused(bad, where):
    C = [np.eye(2), np.ones((2, 1))]
    C[where][0, 0] = bad
    with pytest.raises(InputTypeError, match="non-finite"):
        eliminate_other_columns(*C, 1e-10)


@pytest.mark.parametrize("free_taus", [True, False])
def test_shell_projector_at_any_radius(free_taus):
    """Unforced flow in a shell, radii (0.5, 1.5) R: the constraints are those of R = 1."""
    from conatus.adjoint.sphere_energy import SphereAdmissibleProjector, SphereEnergyInnerProduct

    def projector(R):
        m = cn.Model(cn.Shell(0.5 * R, 1.5 * R), name="shell", nu=1.0)
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) + grad(p) - nu*lap(u) = 0", "div(u) = 0")
        for wall in ("inner", "outer"):
            m.at(wall, u=0)
        s = m.simulate((8, 5, 12), scheme="RK443", dt=1e-2).solver
        return SphereAdmissibleProjector(SphereEnergyInnerProduct(s, ("u",)), free_taus=free_taus)
    Q = projector(1.0)
    for R in 10.0 ** np.arange(-12, 13, 3):
        P = projector(R)
        assert P.ranks == Q.ranks, R
        assert outside(P, Q) < 1e-11 and outside(Q, P) < 1e-11, R

