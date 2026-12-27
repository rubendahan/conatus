"""Slow decay on an axis mapped to an infinite interval is warned, whatever the tail says.

Oracle: closed-form solutions of -u'' + u = F and u'' = F on (0, inf) and (-inf, inf). Before, (1 +
y)^-1/2 at N = 48 had a tail of 8e-6 and an error of 8e-3, without a word.
"""
import warnings

import numpy as np
import pytest

from conatus.errors import UnderResolvedWarning
from conatus.expert import LBVP, CartesianCoordinates, Domain, Field, diff, discretize, grid, interp
from conatus.ir.maps import MappedChebyshev, RationalMap, TanhMap, TanMap


def _finite(fn):
    return lambda y: np.where(np.isfinite(y), fn(np.where(np.isfinite(y), y, 0.0)), 0.0)


def _solve(N, mp, ends, u, d2u, helmholtz=True, given=False):
    """(solution, warnings, largest error on the grid) of -u'' + u = F, or u'' = F.
    ``given``: F given at the discretization, where callables are sampled off the grid."""
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, N, mp, dealias=1)])
    v, F = Field("u", D), Field("F", D)
    pb = LBVP([v])
    lhs = -diff(diff(v, y), y) + v if helmholtz else diff(diff(v, y), y)
    pb.add_equation((lhs, F))
    left = 0.0 if np.isinf(ends[0]) else float(u(np.array(ends[0])))
    pb.add_bc((interp(v, y, ends[0]), left), (interp(v, y, ends[1]), 0.0))
    data = _finite((lambda t: u(t) - d2u(t)) if helmholtz else d2u)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = discretize(pb, ncc={F: data}).solve() if given else discretize(pb).solve({F: data})
    Y = np.asarray(grid(D.bases[0], dealias=False)).ravel()
    err = np.abs(sol.grid("u").ravel() - _finite(u)(Y)).max()
    return sol, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)], err


def _power(a):
    return lambda y: (1 + y) ** -a, lambda y: a * (a + 1) * (1 + y) ** (-a - 2)


HALF = (0.0, np.inf)
LINE = (-np.inf, np.inf)


@pytest.mark.parametrize("helmholtz", [True, False])
@pytest.mark.parametrize("N", [32, 48, 64])
@pytest.mark.parametrize("a", [0.25, 0.5, 0.75])
def test_algebraic_decay_is_warned(a, N, helmholtz):
    sol, msgs, err = _solve(N, RationalMap(2.0), HALF, *_power(a), helmholtz)
    assert err > 1e-4
    assert msgs or err < 3e-4, (err, sol.explain())             # near the level the estimates may differ:
    assert any(s in sol.explain() for s in ("SLOW DECAY", "UNDER-RESOLVED", "without two estimates"))


def test_the_estimate_is_of_the_order_of_the_error():
    sol, msgs, err = _solve(48, RationalMap(2.0), HALF, *_power(0.5), False)
    left = _stated(msgs)
    assert any("converges slowly" in s for s in msgs)
    assert left == 0 or err / 10 < left < 10 * err, (left, err)


def test_an_exponential_the_map_does_not_follow_is_warned():
    """sech y on TanhMap(1.3): exp(-|y|) is a fractional power at the ends of xi."""
    def u(y):
        return 1 / np.cosh(np.clip(y, -300, 300))
    _, msgs, err = _solve(48, TanhMap(1.3), LINE, u, lambda y: u(y) - 2 * u(y) ** 3)
    assert err > 1e-3 and any("converges slowly" in s for s in msgs), (err, msgs)


@pytest.mark.parametrize("N", [32, 48, 64])
@pytest.mark.parametrize("case", ["exp", "rational", "square", "gauss"])
def test_a_resolved_half_line_is_silent(case, N):
    u, d2u = {"exp": (lambda y: np.exp(-y), lambda y: np.exp(-y)), "rational": _power(1.0),
              "square": _power(2.0),
              "gauss": (lambda y: np.exp(-y * y), lambda y: (4 * y * y - 2) * np.exp(-y * y))}[case]
    _, msgs, err = _solve(N, RationalMap(2.0), HALF, u, d2u)
    assert err < 1e-4 and not msgs, (err, msgs)


def test_a_resolved_line_is_silent():
    _, msgs, err = _solve(48, TanMap(1.0), LINE, lambda y: 1 / (1 + y * y),
                          lambda y: (6 * y * y - 2) / (1 + y * y) ** 3)
    assert err < 1e-12 and not msgs, msgs


def _stated(msgs):
    """The part left out that a slow-decay warning states; 0 without one."""
    return max((float(m.split("about ")[1].split()[0]) for m in msgs if "about " in m), default=0.0)


def _gauss(c):
    return (lambda y: np.exp(-np.minimum((y - c) ** 2, 700.0)),
            lambda y: (4 * (y - c) ** 2 - 2) * np.exp(-np.minimum((y - c) ** 2, 700.0)))


def _tanh(y):
    return 1 - np.tanh(np.minimum(y, 300.0))


@pytest.mark.parametrize("mp, ends, fns, sizes", [
    (RationalMap(8.0), HALF, _gauss(5.0), (72, 80, 84, 88)), (RationalMap(4.0), HALF, _gauss(5.0), (84, 88)),
    (RationalMap(1.0), HALF, _gauss(5.0), (100, 116)), (TanhMap(4.0), LINE, _gauss(0.0), (20, 24, 28)),
    (TanhMap(4.0), LINE, _gauss(1.5), (32,)), (TanMap(4.0), LINE, _gauss(0.0), (44,)),
    (RationalMap(2.0), HALF, _gauss(0.0), range(16, 73, 4)),
    (RationalMap(2.0), HALF, (_tanh, lambda y: 2 * (1 - _tanh(y)) * (1 - (1 - _tanh(y)) ** 2)), range(16, 73, 4))],
    ids=["gauss5-L8", "gauss5-L4", "gauss5-L1", "gauss-tanh4", "gauss1.5-tanh4", "gauss-tan4", "gauss", "tanh"])
def test_a_steepening_decay_is_not_overstated(mp, ends, fns, sizes):
    """The exponent of a Gaussian crosses every value once: exp(-(y - 5)^2) at N = 88 was said to leave
    out 4e-2 with an error of 2e-6. What is stated stays within 10 times the error."""
    for N in sizes:
        _, msgs, err = _solve(N, mp, ends, *fns)
        assert _stated(msgs) <= 10 * err and (err > 1e-5 or not msgs), (N, err, msgs)


def test_the_error_is_estimated_group_by_group():
    """sin x times a slow decay on a periodic strip, with an unknown the slow one is coupled to: the
    estimate is of the order of the error."""
    import conatus.expert as ex
    from conatus.resolution import _truncation_error
    cs = CartesianCoordinates("x", "y")
    x, y = cs["x"], cs["y"]
    D = Domain(cs, [ex.RealFourier(x, 8, (0, 2 * np.pi), dealias=1), MappedChebyshev(y, 48, RationalMap(2.0), dealias=1)])
    u, w, F = Field("u", D), Field("w", D), Field("F", D)
    pb = LBVP([u, w])
    pb.add_equation((diff(diff(u, y), y) + diff(diff(u, x), x), F))
    pb.add_equation((diff(diff(w, y), y) - w - u, 0.0))
    for f in (u, w):
        pb.add_bc((interp(f, y, 0.0), 0.0), (interp(f, y, np.inf), 0.0), into=0 if f is u else 1)
    f, d2f = (lambda t: t * (1 + t) ** -1.5), (lambda t: -3 * (1 + t) ** -2.5 + 3.75 * t * (1 + t) ** -3.5)
    plan = discretize(pb)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = plan.solve({F: lambda x, y: np.sin(x) * _finite(lambda t: d2f(t) - f(t))(y)})
    got = _truncation_error(plan, sol.coeffs)
    X, Y = (np.asarray(grid(b, dealias=False)) for b in D.bases)
    err = np.abs(sol.grid("u") - np.sin(X.reshape(-1, 1)) * _finite(f)(Y.reshape(1, -1))).max()
    err /= np.abs(sol.grid("u")).max()
    assert all(err / 10 < e < 10 * err for e in got["u"]) and np.all(np.isfinite(got["w"])), (got, err)


def _strip_problem(kinds, basis):
    """-lap(u) = F, u = 0 at y = -1, 1 (or the ends of ``basis``), in the subspace of the reflections
    ``kinds`` (x: u odd, y: u even)."""
    import conatus.expert as ex
    cs = CartesianCoordinates("x", "y")
    x, y = cs["x"], cs["y"]
    b = basis(y)
    D = Domain(cs, [ex.RealFourier(x, 8, (0, 2 * np.pi), dealias=1), b])
    R = {"x": ex.Reflection(x, about=0), "y": ex.Reflection(y, about=0)}
    # lift(t, -k) multiplies t by the polynomial of degree N - k: N is even here
    sign = {"u": {"x": ex.ODD, "y": ex.EVEN}, "F": {"x": ex.ODD, "y": ex.EVEN},
            "t1": {"x": ex.ODD, "y": ex.ODD}, "t2": {"x": ex.ODD, "y": ex.EVEN}}
    u, F, t1, t2 = (Field(n, D if n in "uF" else D.without(y), symmetry={R[k]: sign[n][k] for k in kinds} or None)
                    for n in ("u", "F", "t1", "t2"))
    pb = LBVP([u, t1, t2], symmetry=ex.SymmetrySubspace(*(R[k] for k in kinds)) if kinds else None)
    pb.add_equation((-diff(diff(u, y), y) - diff(diff(u, x), x) + ex.lift(t1, b, -1) + ex.lift(t2, b, -2), F))
    for end in b.bounds:
        pb.add_equation((interp(u, y, end), 0))
    return pb, F, D


@pytest.mark.parametrize("kinds", ["x", "y", "xy"])
def test_the_estimate_in_a_symmetry_subspace_is_that_of_the_full_system(kinds):
    """u = sin x (1 - y^2)^(5/2), singular at the ends as a slow decay is on a mapped axis. The system cut
    inside the subspace of the reflections in x and in y gives the estimates of the full one, and both the
    size of the error."""
    from conatus.expert import Chebyshev
    from conatus.resolution import _truncation_error
    def g(y):
        return (1 - y * y) ** 2.5

    def d2g(y):
        return -5 * (1 - y * y) ** 1.5 + 15 * y * y * (1 - y * y) ** 0.5
    got = []
    for ks in ("", kinds):
        pb, F, D = _strip_problem(ks, lambda y: Chebyshev(y, 32, (-1, 1), dealias=1))
        plan = discretize(pb)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sol = plan.solve({F: lambda x, y: np.sin(x) * (g(y) - d2g(y))})
        assert plan.matrices(plan.groups[1]).reduced == bool(ks)
        got.append(_truncation_error(plan, sol.coeffs)["u"])
    X, Y = (np.asarray(grid(b, dealias=False)) for b in D.bases)
    err = np.abs(sol.grid("u") - np.sin(X.reshape(-1, 1)) * g(Y.reshape(1, -1))).max()
    assert np.allclose(got[0], got[1], rtol=1e-6, atol=0), got
    assert all(err / 10 < e < 10 * err for e in got[1]), (got, err)


def test_a_symmetry_subspace_on_a_mapped_axis_is_refused():
    """The slow-decay check reads mapped axes only, and no problem on one has a symmetry subspace."""
    from conatus.errors import DiscretizationError
    pb, _, _ = _strip_problem("x", lambda y: MappedChebyshev(y, 32, TanhMap(3.0), dealias=1))
    with pytest.raises(DiscretizationError, match="symmetry subspaces on mapped intervals"):
        discretize(pb)


def test_the_second_estimate_runs_and_its_failure_is_not_hidden(monkeypatch):
    """A mistake in the estimate once raised on every call and was caught: nothing was warned any more."""
    from conatus import resolution as R
    ran = []
    inner = R._truncation_error
    monkeypatch.setattr(R, "_truncation_error", lambda *a: ran.append(inner(*a)) or ran[-1])
    _, msgs, err = _solve(48, RationalMap(2.0), HALF, *_power(0.5), False)
    assert len(ran) == 1 and err / 30 < min(ran[0]["u"]) < 30 * err and msgs

    def broken(*a):
        raise AttributeError("a mistake")
    monkeypatch.setattr(R, "_truncation_error", broken)
    with pytest.raises(AttributeError, match="a mistake"):
        _solve(48, RationalMap(2.0), HALF, *_power(0.5), False)


@pytest.mark.parametrize("left, cut, words", [
    (2e-3, (5e-3, 9e-3), "about 2.0e-03 of the unknown left out"), (4e-2, (1e-3, 9e-3), "not estimated reliably"),
    (4e-2, (1e-6, 9e-3), None), (4e-2, None, None)])
def test_a_number_needs_two_estimates_that_agree(monkeypatch, left, cut, words):
    from conatus import resolution as R
    monkeypatch.setattr(R, "_slow_decay", lambda *a: [("y", 48, 2.0, left)])
    monkeypatch.setattr(R, "_truncation_error", lambda *a: None if cut is None else {"u": cut})
    sol, msgs, _ = _solve(48, RationalMap(2.0), HALF, *_power(1.0))
    if words is None:
        assert not msgs and "without two estimates" in sol.explain()
    else:
        assert any(words in m for m in msgs), msgs


def test_no_estimate_is_given_for_data_the_grid_does_not_hold():
    """The estimates read the data at the grid points only: with a source narrower than their
    distance they are far below the error, so the number is not given."""
    u, d2u = _power(0.5)
    sol, msgs, _ = _solve(48, RationalMap(2.0), HALF, u, d2u, False, given=True)
    assert "SLOW DECAY" in sol.explain() and not any("input data" in m for m in msgs)
    sol, msgs, _ = _solve(48, RationalMap(2.0), HALF, u,
                          lambda y: d2u(y) + 1e2 * np.exp(-((y - 1.03) / 2e-3) ** 2), False, given=True)
    text = sol.explain()
    assert any("input data is not resolved" in m for m in msgs), text
    assert "no estimate of the error holds: given F not resolved along y" in text
    assert "of the unknown left out" not in text
