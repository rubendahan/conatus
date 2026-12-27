"""Lot r051s3: the silent wrong results of the adversarial review of r051s2 (review r051s2_adv, A, B, C1,
D-i), each against an oracle that does not use Conatus, with a nearby control.

A. ``ParametricEVP.check_path``: a deformed contour on the wrong side of the critical point returned the
   decaying mirror -c_i of an unstable mode. Oracles: the y -> -y symmetry (U = -tanh y has the c of
   U = tanh y), and synthetic half-path / opposite-path spectra for the rule itself.
B, C1. ``pencil_spectrum``: fast modes dropped as infinite when the slowest row rate goes to 0. Oracles:
   mpmath eigenvalues at 60 digits; the closed form diag(c, 1 + c, 1e8 + c).
D-i. ``critical()``: a scan point on a touching zero of the growth counted as a crossing. Oracle: the
   closed form g(r) = (r - 1)^2 (r - 2), onset r = 2.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace as NS

import numpy as np
import pytest

from conatus.errors import SpectralError
from conatus.solvers import parametric as PM


# ------------------------------------------------------------------ A: the rule on synthetic spectra
def _imag(c):
    return np.imag(c)


REAL = (np.array([[1.0, -0.5j], [0.3, 1.0j]]), np.array([[-1.0, 0.0], [0.0, -0.5j]]))   # real for b -> i b
COMPLEX = (np.array([[1.0 + 0.05j, -0.5j], [0.3, 1.0j]]), REAL[1])                       # i gamma: not


def _fake(half, opposite=None, flat=REAL):
    def comp(vals):
        return NS(_solve=lambda values: NS(values=np.asarray(vals, complex)),
                  admissible=lambda rc, values, select, growth=None: (np.ones(rc.values.size, bool), ""),
                  matrices=lambda **v: flat)
    comps = {0.5: comp(half), -1.0: None if opposite is None else comp(opposite), 0.0: comp([])}
    return NS(_contour_companion=lambda factor=0.5: comps[factor], drift=None)


FAR = [2.0 - 1.0j, -2.0 - 1.5j, 0.0 - 3.0j]


def _check(sigma, half, opposite=None, flat=REAL):
    return PM.ParametricEVP.check_path(_fake(half, opposite, flat), {"J": 0.0}, sigma, _imag)


def test_a_missed_mode_of_opposite_growth_sign_is_refused():
    """A mode 0.6 away growing at +0.01 while the selected one decays at -0.01: refused (it was
    accepted: growth compared with a fraction of an eigenvalue distance)."""
    with pytest.raises(SpectralError, match="grows faster"):
        _check(0.3 - 0.01j, [0.3 - 0.01j, -0.3 + 0.01j] + FAR)


def test_a_mode_moving_ten_percent_between_paths_is_refused():
    with pytest.raises(SpectralError, match="not found again"):
        _check(0.3 + 0.05j, [0.33 + 0.05j, -0.6 + 0.0j] + FAR)


def test_a_wrong_side_mirror_is_refused_and_the_right_side_accepted():
    """The selected -0.0898i has on the opposite path its mirror +0.0898i (found within 1e-7): the
    contour is on the wrong side. Control: the selected +0.0898i with the decaying mirror there."""
    c = 0.0898j
    with pytest.raises(SpectralError, match="wrong side"):
        _check(-c, [-c + 1e-6] + FAR, [c + 1e-7] + FAR)
    note = _check(c, [c + 4e-4] + FAR, [-c + 1e-7] + FAR)
    assert "not larger" in note


def test_a_mirror_test_skipped_for_a_complex_pencil():
    """With complex coefficients the eigenvalues need not come in mirror pairs: the same spectra as
    the wrong-side case above are accepted, and the log says the side was not checked. The pencil
    of the Taylor-Goldstein pattern (i alpha on the buoyancy) is real up to phases (control)."""
    c = 0.0898j
    note = _check(-c, [-c + 1e-6] + FAR, [c + 1e-7] + FAR, flat=COMPLEX)
    assert "side of the contour not checked" in note and "complex" in note
    assert PM._real_up_to_phases(*REAL)[0] and not PM._real_up_to_phases(*COMPLEX)[0]
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((5, 5)), rng.standard_normal((5, 5))
    D1, D2 = (np.diag(np.exp(1j * rng.uniform(0, 6, 5))) for _ in range(2))
    assert PM._real_up_to_phases(D1 @ A @ D2, D1 @ B @ D2)[0]


def test_a_legit_discretization_difference_is_accepted():
    """The gallery's neutral Taylor-Goldstein point: the mode 4.4e-4 away on the half path, the next
    eigenvalue 0.15 away; the mirror on the opposite path 1e-4 away (discretization), not refused."""
    note = _check(1e-16 + 1e-16j, [4.4e-4 - 1e-5j, 0.15 + 0.0j, -0.15j] + FAR,
                  [1e-4 + 1e-4j, 0.2 - 0.1j] + FAR)
    assert note.startswith("path independence checked")


# ------------------------------------------------------------------ A: Taylor-Goldstein, U = -tanh y
def _tg(sign, contour, N=96, alpha=0.5):
    from conatus.expert import (EVP, CartesianCoordinates, Domain, Field, MappedChebyshev,
                                Parameter, ParametricEVP, TanhMap, diff, interp)
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, N, TanhMap(2 / alpha, contour=contour), dealias=1)])
    v, b, U, S = Field("v", D), Field("b", D), Field("U", D), Field("S", D)
    c = Parameter("c", dtype=complex)
    J, a = Parameter("J", 0.2), Parameter("alpha", alpha)

    def L2(f):
        return diff(diff(f, y), y) - a ** 2 * f
    pb = EVP([v, b], eigenvalue=c, name="Taylor-Goldstein")
    pb.add_equation(((U - c) * L2(v) - diff(diff(U, y), y) * v - 1j * a * b, 0))
    pb.add_equation((1j * a * (U - c) * b + J * S * v, 0))
    pb.add_bc(interp(v, y, -np.inf), interp(v, y, np.inf), into=0)
    return ParametricEVP(pb, [J, a], ncc={U: lambda Y: sign * np.tanh(Y),
                                          S: lambda Y: 1 - np.tanh(Y) ** 2}, ncc_tail_tol=5e-5)


def _adm(c):
    return (np.abs(c) < 1) & (np.abs(c.real) < 0.95)


@pytest.mark.parametrize("J", [0.1, 0.2, 0.24, 0.248])
def test_a_stratified_layer_wrong_side_is_refused(J):
    """U = -tanh y is U = tanh y under y -> -y (same c). Contour +0.4 is on the wrong side for
    U = -tanh: -c_i was returned, accepted (+0.24717818i at J = 0.1). Now refused; contour -0.4
    gives the c of U = +tanh at contour +0.4 (control)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = _tg(+1, 0.4).least_stable(growth="imag", select=_adm, J=J, alpha=0.5).sigma
        good = _tg(-1, -0.4).least_stable(growth="imag", select=_adm, J=J, alpha=0.5).sigma
        assert ref.imag > 0 and abs(good - ref) < 1e-6
        with pytest.raises(SpectralError, match="wrong side|grows faster|not found again"):
            _tg(-1, 0.4).least_stable(growth="imag", select=_adm, J=J, alpha=0.5)


def _rayleigh_damped(contour, N=96, alpha=0.5):
    """Rayleigh, U = -tanh y, with i gamma L2(v): (U - c + i gamma) L2 v - U'' v = 0, so c = c_0 + i gamma
    exactly (c_0 the undamped eigenvalue): a complex pencil with a closed-form oracle."""
    from conatus.expert import (EVP, CartesianCoordinates, Domain, Field, MappedChebyshev,
                                Parameter, ParametricEVP, TanhMap, diff, interp)
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, N, TanhMap(2 / alpha, contour=contour), dealias=1)])
    v, U = Field("v", D), Field("U", D)
    c = Parameter("c", dtype=complex)
    g, a = Parameter("gamma", 0.05), Parameter("alpha", alpha)      # nominal: sets the scale

    def L2(f):
        return diff(diff(f, y), y) - a ** 2 * f
    pb = EVP([v], eigenvalue=c, name="Rayleigh, damped")
    pb.add_equation(((U - c) * L2(v) + 1j * g * L2(v) - diff(diff(U, y), y) * v, 0))
    pb.add_bc(interp(v, y, -np.inf), interp(v, y, np.inf), into=0)
    return ParametricEVP(pb, [g, a], ncc={U: lambda Y: -np.tanh(Y)}, ncc_tail_tol=5e-5)


def test_a_complex_coefficient_problem_is_not_falsely_refused():
    """i gamma makes the pencil complex: the mirror test is skipped (logged), the right-side answer
    c_0 + i gamma is accepted. Oracle: c_0 = +0.37502190i (gamma = 0, same contour), shifted by i gamma."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c0 = _rayleigh_damped(-0.4).least_stable(growth="imag", select=_adm, gamma=0.0,
                                                      alpha=0.5).sigma
        p = _rayleigh_damped(-0.4)
        m = p.least_stable(growth="imag", select=_adm, gamma=0.05, alpha=0.5)
    assert abs(c0 - 0.37502190j) < 1e-6
    assert abs(m.sigma - (c0 + 0.05j)) < 1e-6
    note = p.check_path({"gamma": 0.05, "alpha": 0.5}, m.sigma, _imag)
    assert "complex" in note and note.startswith("path independence checked")


# ------------------------------------------------------------------ B, C1: pencil_spectrum
def _mp_eig(J, M):
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 60
    E = mp.eig(mp.inverse(mp.matrix(M.tolist())) * mp.matrix(J.tolist()), left=False, right=False)
    return np.array([complex(e) for e in E])


@pytest.mark.parametrize("K,x", [(1e8, 1e-12), (1e4, 1e-16), (1e12, 1e-8), (1e8, 1e-8), (1e4, 1e-8)])
def test_b_fast_modes_never_dropped_silently_when_the_slow_rate_vanishes(K, x):
    """Row 0 = x a (slow), rows 1-4 = K B (fast), M = I. At K/x >= 1e20 the four fast ones (one
    unstable) were dropped as infinite with ambiguous = 0 (review r051s2_adv, B). Since
    (C2 exception withdrawn) pencil_spectrum splits as solve_dense does, in the unit of the
    slowest row: fast roots more than 1/(n eps) beyond the slow rate are removed and FLAGGED,
    their count in ``ambiguous`` and their moduli in ``ambiguous_removed`` (never silent; the
    unstable count is then not presented as exact). Below that spread every root is kept, and
    the fast ones to 1e-9 (K/x = 1e12: control)."""
    from conatus.bifurcation.equilibria import pencil_spectrum
    from conatus.expert import solve_dense
    rng = np.random.default_rng(7)
    B = rng.standard_normal((5, 5))
    J = K * B
    J[0] = x * np.array([-1.0, 0.3, -0.2, 0.5, 0.1])
    exact = _mp_eig(J, np.eye(5))
    s = pencil_spectrum(J, np.eye(5))
    r = solve_dense(-J, np.eye(5))
    assert s.values.size == r.values.size and s.ambiguous_removed.size == r.infinite_ambiguous.size
    fast = exact[np.argsort(np.abs(exact))][1:]
    if K / x * 5 * np.finfo(float).eps > 1:                  # beyond 1/(n eps): flagged
        assert s.values.size + s.ambiguous_removed.size == 5, s.note
        assert s.ambiguous_removed.size == 4 and s.ambiguous >= 4 and "ambiguous" in s.note, s.note
        # the flagged roots keep their values (refined in their own unit) for the test functions
        # of bifurcation curves, never in ``values``
        assert s.ambiguous_values.size == 4
        for e in fast:
            assert np.min(np.abs(s.ambiguous_values - e)) <= 1e-9 * abs(e)
        slow = exact[np.argmin(np.abs(exact))]
        assert abs(s.values[0] - slow) <= 1e-6 * abs(slow), (s.values, slow)
    else:
        assert s.values.size == 5 and s.ambiguous == 0, s.note
        for e in fast:
            assert np.min(np.abs(s.values - e)) <= 1e-9 * abs(e)
        assert int(np.sum(s.values.real > 0)) == int(np.sum(exact.real > 0))


@pytest.mark.parametrize("c", [1e-12, 1e-9, 1e-3])
def test_c1_offset_does_not_delete_a_root_silently(c):
    """J = diag(c, 1 + c, 1e8 + c) V, M = V: the roots c, 1 + c, 1e8 + c. An offset c = 1e-12 deleted
    1e8 with nothing reported. pencil_spectrum and solve_dense (one split since) keep
    every root within 1/(n eps) of the slowest rate and name the others with their count."""
    from conatus.bifurcation.equilibria import pencil_spectrum
    from conatus.expert import solve_dense
    rng = np.random.default_rng(3)
    V = rng.standard_normal((3, 3)) + 3 * np.eye(3)
    roots = np.array([c, 1 + c, 1e8 + c])
    J, M = np.diag(roots) @ V, V
    s = pencil_spectrum(J, M)
    assert s.values.size + s.ambiguous_removed.size == 3, s.note
    if s.ambiguous_removed.size:
        assert s.ambiguous == s.ambiguous_removed.size and 1e8 / c * 3 * np.finfo(float).eps > 1
    for e in roots[:3 - s.ambiguous_removed.size]:
        assert np.min(np.abs(s.values - e)) <= 1e-8 * max(abs(e), 1.0)
    r = solve_dense(-J, M)
    assert r.values.size + r.infinite_ambiguous.size >= 3, r.log[-1]
    assert r.values.size == s.values.size


# ------------------------------------------------------------------ D-i: critical() on a touching zero
def _toy(g):
    from conatus.expert import (EVP, CartesianCoordinates, ComplexFourier, Domain, Field, Parameter,
                                ParametricEVP, diff)
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [ComplexFourier(x, 4, (0, 2 * np.pi), dealias=1)])
    u, r, s = Field("u", D), Parameter("r", 1.0), Parameter("s", dtype=complex)
    pb = EVP([u], eigenvalue=s, name="toy")
    pb.add_equation((s * u - g(r) * u - diff(diff(u, x), x), 0))
    return ParametricEVP(pb, [r])


@pytest.mark.parametrize("bracket", [(0.0, 3.0), (0.1, 3.0)])
def test_d_touching_zero_on_a_scan_point_is_not_a_crossing(bracket):
    """Growth (r - 1)^2 (r - 2): it touches 0 at r = 1 (never unstable) and crosses at r = 2. With
    the scan point r = 1 (bracket (0, 3)) r_c = 1 was returned, verified. (0.1, 3): control."""
    from conatus.expert import critical
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cp = critical(_toy(lambda r: (r * r - 2 * r + 1) * (r - 2)), "r", bracket=bracket, xtol=1e-9)
    assert abs(cp.value - 2.0) < 1e-9
    assert len(cp.crossings) == 1
