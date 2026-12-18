"""Lot (0.5.1): energy-consistent transient growth and the finite/infinite split.

PH6 and F1: G(t) = ‖e^{tA}‖²_E of the tau generator rose with N at short
times (heat equation u_t = 0.05 u'' at N = 64: max_growth on (0, 1) gave 14.6 where G ≤ 1;
Couette Re = 15, kz = 1.56: 14.6 at N = 64; plane Poiseuille Re = 20, kz = 5: 30.7 at N = 96).
``state_space`` now builds the Galerkin generator by default. Oracles, none from conatus: closed
forms, the energy method (G ≤ 1 when the energy-method rate is negative), and the expm of an
independent Legendre–Galerkin discretization in the energy norm (oracle_galerkin_kx0.generator).

GL14 (GPT numerical review) and the cleanliness audit: reduce_pencil removed finite
eigenvalues above 1/infinite_tol as infinite (gain 0.99998 for e²; the root 1e12 of
(diag(-1, 1), diag(1e-12, 1))). The split is now the numerical-rank rule of solve_dense.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import sympy

from conatus.errors import CorrectnessWarning, OptionError, SpectralError
from conatus.nonmodal import (ModalSystem, Y, energy_growth, galerkin_numerical_abscissa,
                              max_growth, numerical_abscissa, parallel_shear_flow, restrict,
                              state_space)
from conatus.nonmodal.pencil import reduce_pencil

from oracle_galerkin_kx0 import generator as legendre_galerkin

NU = 0.05


def heat(nu=NU, bounds=(-1.0, 1.0)):
    return ModalSystem("heat", bounds, ("u",), {"u": 1.0}, (),
                       {("u", "u"): {2: sympy.Float(nu)}}, {}, {},
                       (("u", 0, "left"), ("u", 0, "right")))


def oracle_G(A, t):
    return float(np.linalg.norm(sla.expm(t * A), 2) ** 2)


# ---------------------------------------------------------------- PH6 / F1: short-time growth
@pytest.mark.parametrize("N", [16, 32, 64])
def test_heat_growth_is_the_closed_form_at_every_time(N):
    """G(t) = exp(-2 ν (π/2)² t) for u_t = ν u'' with u(±1) = 0 (lowest sine mode): G <= 1 for
    every t; the maximum on (0, 1) is 1 at t = 0 (0.5.0: 1.62, 4.43, 8.77 at N = 16, 32, 64)."""
    ss = state_space(heat().discretize(N))
    g, t = max_growth(ss, (0.0, 1.0), xtol=1e-12)
    assert abs(g - 1) < 1e-12 and t < 1e-6
    for tt in (1e-7, 1e-5, 1e-3, 0.1):
        assert energy_growth(ss, tt) <= 1 + 1e-12
    exact = np.exp(-2 * NU * (np.pi / 2) ** 2 * 1.0)
    assert abs(energy_growth(ss, 1.0) / exact - 1) < 1e-10
    assert ss.generator == "galerkin" and "Galerkin" in ss.explain()


def test_heat_control_tau_generator_still_wrong_and_warned():
    """Control: the tau generator (declared) keeps its short-time growth, and says so."""
    ss = state_space(heat().discretize(48), generator="tau", infinite_tol=1e-10)
    with pytest.warns(CorrectnessWarning, match="energy-method bound"):
        g, _ = max_growth(ss, (0.0, 1.0), xtol=1e-12)
    assert g > 2.0                       # 8.77 at N = 48 in 0.5.0: the defect is real
    with pytest.warns(CorrectnessWarning):
        energy_growth(ss, 1e-5)
    # a value that respects the bound is not warned
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        energy_growth(ss, 1.0)


@pytest.mark.parametrize("U, kz, Re", [(Y, 1.56, 15.0), (1 - Y ** 2, 5.0, 20.0)])
@pytest.mark.parametrize("N", [16, 32, 64])
def test_energy_stable_shear_flows_never_grow(U, kz, Re, N):
    """Couette Re = 15 (below energy stability) and Poiseuille Re = 20, kz = 5 (energy
    rate max|U'| - 2(kz² + π²/4)/Re < 0): G(t) <= 1 for all t, so max_growth on
    (0, 10) = 1 at t = 0 for every N (0.5.0: up to 14.6 and 30.7, growing with N)."""
    d = parallel_shear_flow(U, kx=0.0, kz=kz, Re=Re, walls="no-slip").discretize(N)
    ss = state_space(d)
    om = galerkin_numerical_abscissa(d)
    assert om < 0
    assert abs(numerical_abscissa(ss) - om) < 1e-10 * abs(om)
    g, t = max_growth(ss, (0.0, 10.0), xtol=1e-12)
    assert abs(g - 1) < 1e-12 and t < 1e-6
    for tt in (1e-6, 1e-4, 1e-2, 1.0):
        assert energy_growth(ss, tt) <= np.exp(2 * om * tt) * (1 + 1e-10)


def test_short_time_growth_converges_in_N():
    """At a fixed short time the growth no longer depends on N (0.5.0: anti-convergent)."""
    vals = []
    for N in (24, 48, 72):
        d = parallel_shear_flow(1 - Y ** 2, kx=0.0, kz=2.0, Re=1000.0, walls="no-slip").discretize(N)
        vals.append(energy_growth(state_space(d), 1e-3))
    assert abs(vals[2] / vals[1] - 1) < 1e-10 and abs(vals[1] / vals[0] - 1) < 1e-6
    assert vals[2] <= np.exp(2 * 1e-3 * 1.0)        # Reynolds-Orr: G <= exp(max|U'| t), U' <= 2


def test_growth_equals_expm_of_an_independent_galerkin_discretization():
    """Plane Poiseuille Re = 1000, kx = 0, kz = 2.044: G(t) against ‖expm(t A)‖² of a
    Legendre–Galerkin (ψ, u) discretization written without conatus, short and long times."""
    Re, kz = 1000.0, 2.044
    A = legendre_galerkin(60, kz, lambda y: -2 * y, Re)
    ss = state_space(parallel_shear_flow(1 - Y ** 2, kx=0.0, kz=kz, Re=Re,
                                         walls="no-slip").discretize(56))
    for t in (1e-4, 1e-2, 1.0, 10.0, 76.0, 200.0):
        assert abs(energy_growth(ss, t) / oracle_G(A, t) - 1) < 1e-8, t


# ---------------------------------------------------------------- GL14 / cleanliness
def two_rates(s, order=("u", "v"), extra=False):
    """u_t = -s u, v_t = 1e5 s v (and w_t = -3 s w): M = I, every eigenvalue is finite; at
    T = 1/(1e5 s) the gain is e² exactly (the GPT review's GL14 case)."""
    st = tuple(order) + (("w",) if extra else ())
    A = {("u", "u"): {0: sympy.Float(-s)}, ("v", "v"): {0: sympy.Float(1e5 * s)}}
    if extra:
        A[("w", "w")] = {0: sympy.Float(-3 * s)}
    return ModalSystem("two rates", (-1.0, 1.0), st, {n: 1.0 for n in st}, (), A, {}, {}, ())


@pytest.mark.parametrize("generator", ["galerkin", "tau"])
def test_gl14_sweep_keeps_every_finite_mode(generator):
    """s = 1e-12 .. 1e12, both variable orders, with and without an extra variable: the gain is
    e² and no eigenvalue is removed (0.5.0: at s = 1e6, 4 of 8 removed, gain 0.99998)."""
    for s in 10.0 ** np.arange(-12, 13, 2):
        for order in (("u", "v"), ("v", "u")):
            for extra in (False, True):
                d = two_rates(s, order, extra).discretize(4)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", CorrectnessWarning)
                    ss = state_space(d, generator=generator, infinite_tol=1e-10)
                assert ss.k == d.M.shape[0] and ss.n_infinite == 0, (s, order, extra)
                g = energy_growth(ss, 1 / (1e5 * s))
                assert abs(g / np.exp(2) - 1) < 1e-10, (s, order, extra, g)


def _reduce(J, M):
    return reduce_pencil(np.asarray(M, complex), -np.asarray(J, complex), np.arange(len(J)),
                         np.eye(len(J)), infinite_tol=1e-10)


def test_reduce_pencil_keeps_a_genuine_1e12_eigenvalue_and_warns_the_tolerance():
    """(J, M) = (diag(1, -1), diag(1e-12, 1)): eigenvalues {1e12, -1}, both finite (0.5.0 removed
    1e12 as infinite with infinite_tol = 1e-10, the value its own error message suggested)."""
    with pytest.warns(CorrectnessWarning, match="no finite eigenvalue was removed"):
        A, _, n_inf, _, _ = _reduce(np.diag([1.0, -1.0]), np.diag([1e-12, 1.0]))
    lam = np.sort(np.linalg.eigvals(A).real)
    assert n_inf == 0 and np.allclose(lam, [-1.0, 1e12], rtol=1e-10, atol=0)


def test_reduce_pencil_rounding_noise_row_is_infinite():
    """Nearby control: M = diag(1, 1e-18) (an algebraic row with rounding noise): one finite
    eigenvalue -1, one infinite."""
    A, _, n_inf, gap, _ = _reduce(np.diag([-1.0, 1.0]), np.diag([1.0, 1e-18]))
    assert n_inf == 1 and A.shape == (1, 1) and abs(A[0, 0] + 1) < 1e-14 and gap > 1e4


def test_reduce_pencil_large_root_with_unit_mass():
    A, _, n_inf, _, _ = _reduce(-np.diag([1.0, 1e13]), np.eye(2))
    assert n_inf == 0 and np.allclose(np.sort(np.linalg.eigvals(A).real), [-1e13, -1.0],
                                      rtol=1e-10, atol=0)


def test_empty_reductions_are_typed_errors():
    """No finite eigenvalue (M = 0): SpectralError; no state column: SpectralError; a bad
    generator name or a tau generator without infinite_tol: OptionError."""
    with pytest.raises(SpectralError, match="no finite eigenvalue"):
        _reduce(np.eye(2), np.zeros((2, 2)))
    with pytest.raises(SpectralError):
        reduce_pencil(np.eye(2, dtype=complex), np.eye(2, dtype=complex), np.array([], int),
                      np.zeros((0, 0)), infinite_tol=1e-10)
    d = heat().discretize(8)
    with pytest.raises(OptionError):
        state_space(d, generator="collocation")
    with pytest.raises(OptionError, match="infinite_tol"):
        state_space(d, generator="tau")
    with pytest.raises(OptionError):
        state_space(d, infinite_tol=float("nan"))


# ---------------------------------------------------------------- invariance of G(t)
def rescaled(sysm: ModalSystem, lam: dict, c: float = 1.0, H: float = 1.0) -> ModalSystem:
    """The same physics with unknown i measured in units lam[i] (s_i = lam_i s'_i), time
    t' = c t and the coordinate y' = H y (d/dy = H d/dy')."""
    yy = Y / H

    def op(o, factor):
        return {k: sympy.sympify(v).subs(Y, yy) * factor * H ** k for k, v in o.items()}

    A = {(i, j): op(o, sympy.Float(lam[j] / lam[i] / c)) for (i, j), o in sysm.A.items()}
    G = {(i, m): op(o, sympy.Float(1 / lam[i] / c)) for (i, m), o in sysm.G.items()}
    C = {(m, j): op(o, sympy.Float(lam[j])) for (m, j), o in sysm.C.items()}
    w = {i: sysm.weights[i] * lam[i] ** 2 for i in sysm.state}
    return ModalSystem(sysm.name, tuple(H * b for b in sysm.bounds), sysm.state, w,
                       sysm.multipliers, A, G, C, sysm.bcs)


@pytest.mark.parametrize("generator", ["galerkin", "tau"])
def test_growth_curve_invariant_under_units_time_and_variable_order(generator):
    """Couette Re = 400, (kx, kz) = (0.5, 1.5), N = 24: G(t) unchanged (1e-8) when v is in units
    1e-6 and w in 1e6, time in units 1e-3, the coordinate stretched by 1e3, the unknowns
    reordered, and (tau) every equation multiplied by 10^(-8..8)."""
    base = parallel_shear_flow(Y, kx=0.5, kz=1.5, Re=400.0, walls="no-slip")
    N, ts = 24, (1e-3, 0.5, 5.0, 20.0)

    def curve(sysm, c=1.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CorrectnessWarning)
            ss = state_space(sysm.discretize(N), generator=generator, infinite_tol=1e-10)
            return np.array([exp_norm2(ss, t * c) for t in ts])   # t' = c t

    ref = curve(base)
    lam = {"u": 1.0, "v": 1e-6, "w": 1e6}
    assert np.allclose(curve(rescaled(base, lam)), ref, rtol=1e-8, atol=0)
    assert np.allclose(curve(rescaled(base, {k: 1.0 for k in lam}, c=1e3), c=1e3), ref,
                       rtol=1e-8, atol=0)
    assert np.allclose(curve(rescaled(base, {k: 1.0 for k in lam}, H=1e3)), ref, rtol=1e-8, atol=0)
    perm = ModalSystem(base.name, base.bounds, ("w", "u", "v"), base.weights, base.multipliers,
                       base.A, base.G, base.C, base.bcs)
    assert np.allclose(curve(perm), ref, rtol=1e-8, atol=0)
    if generator == "tau":
        d = base.discretize(N)
        rng = np.random.default_rng(1)
        D = 10.0 ** rng.uniform(-8, 8, d.M.shape[0])
        ds = dataclasses.replace(d, M=D[:, None] * d.M, L=D[:, None] * d.L)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CorrectnessWarning)
            ss = state_space(ds, generator="tau", infinite_tol=1e-10)
        assert np.allclose([exp_norm2(ss, t) for t in ts], ref, rtol=1e-8, atol=0)


def exp_norm2(ss, t):
    from conatus.nonmodal import exp_norm
    return exp_norm(ss, t) ** 2


def test_restrict_keeps_the_generator():
    ss = state_space(heat().discretize(16))
    r = restrict(ss, cutoff=-1.0)
    assert r.generator == "galerkin" and "restricted" in r.explain()
