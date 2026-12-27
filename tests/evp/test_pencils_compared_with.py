"""Left and right vectors of the error of eigenvalues, and the pencils that critical() builds only to compare with."""
import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import conatus as cn
import conatus.expert as x
from conatus.discretize import conditioning
from conatus.errors import RankError

L, ALPHA = 6.0, 0.4


def _shear_layer():
    """One unstable mode beside a continuous spectrum, c real in (-1, 1), whose discrete values move with any rounding."""
    m = cn.Model(cn.Box(y=cn.walls(-L, L)), alpha=ALPHA)
    m.scalar("v")
    m.given(U=lambda y: np.tanh(y))
    m.eigenvalue("c", growth="imag")
    m.equations("U*(dy(dy(v)) - alpha**2*v) - dy(dy(U))*v - c*(dy(dy(v)) - alpha**2*v) = 0")
    m.at("walls", "v = 0")
    return m


@pytest.mark.parametrize("N", [128, 160])
def test_the_estimate_of_a_large_pencil_is_that_of_the_whole_spectrum(monkeypatch, N):
    """Above ``RATES_DENSE`` the left and the right vectors come from two iterations: they must be of the same eigenvalues,
    also when several are at the same distance (here c and -c, and the values of a continuous spectrum)."""
    seen = []
    monkeypatch.setattr(conditioning, "judge_rates", lambda *a, **k: seen.append(a) or "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _shear_layer().eigenvalues(N, spurious="none")
    plan, group, gm, values = seen[0][:4]
    moved = conditioning._less(plan._at_rounding_distance(group, bool(getattr(gm, "reduced", False)), tail=True), gm)
    L_, M_ = csr_matrix(gm.L), csr_matrix(gm.M)
    values = np.asarray(values)[np.isfinite(values)]
    asked = [values[:3]] + [values[np.argsort(np.abs(values - c), kind="stable")[:3]] for c in (0, 0.3, -0.3, 0.7)]
    for some in asked:
        size = np.max(np.abs(some))
        shift = complex(some[0]) + 1e-3 * size
        found = []
        for dense in (10**6, 1):
            monkeypatch.setattr(conditioning, "RATES_DENSE", dense)
            found.append(conditioning.rates_error(conditioning._System(L_ + shift * M_), M_, moved, shift, some))
        assert found[1][0] <= 100 * found[0][0] + 1e-9 * size, (some, found)
        assert found[0][0] <= 100 * found[1][0] + 1e-9 * size, (some, found)


def test_a_left_vector_that_is_not_found_leaves_the_estimate_as_it_was(monkeypatch):
    """Above ``RATES_DENSE_LAST`` nothing wider is computed: the vectors at hand are taken together, as without matching."""
    A, M = csr_matrix(np.diag(np.arange(1.0, 41.0))), csr_matrix(np.eye(40))
    moved = [(1e-6 * csr_matrix(np.eye(40)), 0 * M)]
    monkeypatch.setattr(conditioning, "RATES_DENSE", 1)
    monkeypatch.setattr(conditioning, "RATES_DENSE_LAST", 1)
    right = conditioning.rates_error(conditioning._System(A), M, moved, 0.0)
    pairs = conditioning._pairs

    def lost(*a):
        w, X_, Y, of, held, sure = pairs(*a)
        return w, X_, Y, of, np.zeros_like(held), np.zeros_like(sure)
    monkeypatch.setattr(conditioning, "_pairs", lost)
    assert np.isclose(right[0], conditioning.ROUNDING_SAFETY * 1e-6)
    assert np.isclose(conditioning.rates_error(conditioning._System(A), M, moved, 0.0)[0], right[0])


def test_an_eigenvalue_that_a_strong_drift_makes_uncertain_is_refused():
    """s = D - 2500 - pi^2 = -2489.87; the rounding of dz(rho)/rho moves it to -2040 + 151i. The matched vectors alone said
    0.7 %, below the refusal; above the warning, the vectors taken together are heard too, and they say more."""
    D = 20.0
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(rho=lambda z: np.exp(-D * z))
    m.eigenvalue("s", growth="real")
    m.equations("s*u - lap(u) + 100*dz(u) + dz(rho)/rho*u = 0")
    m.at("walls", "u = 0")
    with pytest.raises(RankError, match="moves the eigenvalue"):
        m.eigenvalues(400, method="shift-invert", target=D - np.pi**2 - 2499.0, n_modes=6, spurious="none")


def test_the_larger_error_is_kept_only_when_the_matched_one_is_said(monkeypatch):
    """Vectors that do not correspond give any figure: a matched error below the warning is believed without them."""
    A, M = csr_matrix(np.diag(np.arange(1.0, 41.0))), csr_matrix(np.eye(40))
    monkeypatch.setattr(conditioning, "RATES_DENSE", 1)
    seen, real = [], conditioning._largest_move
    monkeypatch.setattr(conditioning, "_largest_move", lambda *a: seen.append(a[-1] is None) or (
        (0.5, 1.0, 1j) if a[-1] is None else real(*a)))
    for size, together, error in ((1e-12, [False], None), (1e-6, [False, True], 0.5)):
        seen.clear()
        got = conditioning.rates_error(conditioning._System(A), M, [(size * csr_matrix(np.eye(40)), 0 * M)], 0.0)
        assert seen == together
        assert np.isclose(got[0], error or conditioning.ROUNDING_SAFETY * size, rtol=1e-3, atol=0)


def test_a_left_search_that_returns_fewer_values_matches_none(monkeypatch):
    """ARPACK may return fewer values than asked. The vectors at hand are then taken together, as without matching."""
    A, M = csr_matrix(np.diag(np.arange(1.0, 41.0))), csr_matrix(np.eye(40))
    moved = [(1e-6 * csr_matrix(np.eye(40)), 0 * M)]
    monkeypatch.setattr(conditioning, "RATES_DENSE", 1)
    monkeypatch.setattr(conditioning, "RATES_DENSE_LAST", 1)
    eigs, calls, seen, move = conditioning.spla.eigs, [], [], conditioning._largest_move

    def fewer(*a, **k):
        calls.append(1)
        w, V = eigs(*a, **k)
        return (w, V) if len(calls) % 2 else (w[:-1], V[:, :-1])         # right, left, right, left
    monkeypatch.setattr(conditioning.spla, "eigs", fewer)
    monkeypatch.setattr(conditioning, "_largest_move", lambda *a: seen.append(a[-1] is None) or move(*a))
    found = conditioning.rates_error(conditioning._System(A), M, moved, 0.0)
    assert len(calls) == 4 and seen == [True]
    assert np.isclose(found[0], conditioning.ROUNDING_SAFETY * 1e-6)
    assert not conditioning._pairs(conditioning._System(A), M, conditioning.RATES_NEAR)[4].any()


def _on_a_shifted_path():
    """Rayleigh's equation on the whole line, on a path moved into the complex plane."""
    cs = x.CartesianCoordinates("y")
    y = cs["y"]
    D = x.Domain(cs, [x.MappedChebyshev(y, 48, x.TanhMap(5.0, contour=0.4), dealias=1)])
    v, U = x.Field("v", D), x.Field("U", D)
    c, a = x.Parameter("c", dtype=complex), x.Parameter("alpha", ALPHA)
    pb = x.EVP([v], eigenvalue=c, name="Rayleigh")
    ddy = lambda f: x.diff(x.diff(f, y), y)                                        # noqa: E731
    pb.add_equation(((U - c) * (ddy(v) - a**2 * v) - ddy(U) * v, 0))
    pb.add_bc(x.interp(v, y, -np.inf), x.interp(v, y, np.inf), into=0)
    return x.ParametricEVP(pb, [a], ncc={U: np.tanh}, ncc_tail_tol=1e-1)


def test_a_pencil_that_is_only_compared_with_is_not_refused(monkeypatch):
    """critical() and least_stable() rebuild the problem on other paths; the user's own pencil is refused as before."""
    def refuse(*a, **k):
        raise RankError("moves the eigenvalue")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = _on_a_shifted_path()
        monkeypatch.setattr(conditioning, "judge_rates", refuse)
        for factor in (0.5, -1.0, 0.0):
            assert "only compared with: moves the eigenvalue" in P._contour_companion(factor).rank_check
        with pytest.raises(RankError, match="moves the eigenvalue"):
            _on_a_shifted_path()
