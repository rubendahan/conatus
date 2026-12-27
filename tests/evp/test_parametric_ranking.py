"""ParametricEVP: solve(), track() and least_stable() against closed forms and a second formulation.

Plane Poiseuille flow in streamfunction form has two tau modes growing like N^4. Oracle: the
velocity-pressure form of the same flow, which has none.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning, ResolutionWarning
from conatus.solvers.parametric import critical


def _box():
    return cn.Box(x=cn.periodic(2 * np.pi, complex=True), y=cn.walls(-1, 1))


def _streamfunction():
    m = cn.Model(_box(), nu=1e-3)
    m.scalar("s")
    m.given(U=lambda y: 1 - y * y)
    m.equations("dt(lap(s)) - nu*lap(lap(s)) = -U*dx(lap(s)) + dy(dy(U))*dx(s)")
    m.at("walls", "s = 0", "dy(s) = 0")
    return m.linearize(about={"s": 0})


@pytest.fixture(scope="module")
def truth():
    v = cn.Model(_box(), nu=1e-3)
    v.velocity("u")
    v.pressure("p")
    v.given(U=lambda y: 1 - y * y)
    v.equations("dt(u) + grad(p) - nu*lap(u) = -U*dx(u) - (u@ey)*dy(U)*ex", "div(u) = 0")
    v.at("walls", u=0)
    res = v.linearize(about={"u": 0, "p": 0}).eigenvalues(64, k=1.0)
    return res.values[res.order()[0]]


@pytest.mark.usefixtures("taus_in_T")
@pytest.mark.parametrize("N", [48, 64])
def test_solve_ranks_the_tau_modes_last(N, truth):
    lin = _streamfunction()
    P = lin.parametric(N, over="nu", k=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = P.solve(nu=1e-3)
    assert res.values.real.max() > 1e3                         # the tau modes are there, not removed
    assert abs(res.values[res.order()[0]] - truth) < 1e-6
    assert res.spurious[np.argmax(res.values.real)]
    assert "tau" in res.explain() and "14700" not in repr(res)
    # the same verdicts as eigenvalues() on the same pencil
    same = lin.eigenvalues(N, k=1.0)
    assert res.growth == same.growth and res.spurious.sum() == same.spurious.sum()


@pytest.mark.usefixtures("taus_in_T")
def test_track_warns_on_a_tau_mode_only(truth):
    P = _streamfunction().parametric(64, over="nu", k=1.0)
    res = P.solve(nu=1e-3)
    j, i = int(np.argmax(res.values.real)), int(res.order()[0])
    with pytest.warns(ResolutionWarning, match="tau mode"):
        t = P.track(res.values[j], res.vectors[:, j], nu=1.1e-3)
    assert "UNDER-RESOLVED" in repr(t)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = P.track(res.values[i], res.vectors[:, i], nu=1e-3)
    assert abs(t.sigma - truth) < 1e-6 and not t.unresolved_note


def test_solve_without_the_tail_test_says_so():
    P = _streamfunction().parametric(32, over="nu", k=1.0, spurious="none")
    res = P.solve(nu=1e-3)
    assert res.spurious is None and "spurious='none'" in res.explain()


def _two(A):
    """s u = u'' - A u, s v = v'', Dirichlet: eigenvalues -A - (n pi / 2)^2 and -(n pi / 2)^2."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u))", "s*v = dz(dz(v))")
    m.at("walls", u=0, v=0)
    return m


def _coarse_error(N):
    """Coarse eigenvalues of u'' (decreasing) and their relative error (closed form)."""
    one = cn.Model(cn.Box(z=cn.walls(-1, 1)))
    one.scalar("u")
    one.eigenvalue("s", growth="real")
    one.equations("s*u = dz(dz(u))")
    one.at("walls", u=0)
    mu = np.sort(one.eigenvalues(N=N).values.real)[::-1]
    exact = -(np.arange(1, 400) * np.pi / 2) ** 2
    return mu, np.array([np.abs(exact - x).min() / abs(x) for x in mu])


def test_least_stable_on_another_modes_eigenvalue_is_warned():
    """An unresolved mode of u (error above 1e-2) placed on the first eigenvalue of v: the finer pencil
    has one eigenvalue there for two kept modes. Away from it, and at A = 0 (every eigenvalue
    double, all right), nothing is said."""
    N, first = 32, -(np.pi / 2) ** 2
    mu, err = _coarse_error(N)
    A = float(mu[int(np.flatnonzero(err > 1e-2)[0])] - first)
    P = _two(A).parametric(N, over="A", drift=48, drift_tol=1e-6, spurious="none")

    def below(s):                                # the growing modes of u left out
        return s.real < 0.9 * first
    with pytest.warns(CorrectnessWarning, match="in doubt"):
        t = P.least_stable(A=A, select=below)
    assert abs(t.sigma - first) < 1e-6 and "in doubt" in t.explain()
    for a in (0.0, A + 1.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error", CorrectnessWarning)
            t = P.least_stable(A=a, select=below)
        assert "in doubt" not in t.explain()


def _steady(A):
    """Real pencil, sigma = 0 at the onset: r - (pi / 2)^2 for v, r - A - (n pi / 2)^2 for u."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A, r=1.0)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u)) + r*u", "s*v = dz(dz(v)) + r*v")
    m.at("walls", u=0, v=0)
    return m


def _rotating(A):
    """Real pencil, sigma = +-2i at the onset: each unknown of _steady is a pair turned at rate 2."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A, r=1.0)
    for name in ("u", "a", "v", "b"):
        m.scalar(name)
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u)) + r*u + 2*a", "s*a = -A*a + dz(dz(a)) + r*a - 2*u",
                "s*v = dz(dz(v)) + r*v + 2*b", "s*b = dz(dz(b)) + r*b - 2*v")
    m.at("walls", u=0, a=0, v=0, b=0)
    return m


def _drifting(A):
    """Complex pencil, sigma = -2i at the onset: _steady carried by a uniform stream (k = 1)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(-1, 1)), A=A, r=1.0)
    m.scalar("u")
    m.scalar("v")
    m.equations("dt(u) + 2*dx(u) = -A*u + dz(dz(u)) + r*u", "dt(v) + 2*dx(v) = dz(dz(v)) + r*v")
    m.at("walls", u=0, v=0)
    return m.linearize(about={"u": 0, "v": 0})


@pytest.mark.parametrize("model,omega,kw", [(_steady, 0.0, {}), (_rotating, 2.0, {}),
                                            (_drifting, 2.0, {"k": 1.0})],
                         ids=["real-steady", "real-oscillating", "complex"])
@pytest.mark.parametrize("N", [24, 32])
def test_critical_with_a_wrong_mode_on_the_critical_one_is_not_verified(model, omega, kw, N):
    """Neutral value r = (pi / 2)^2 of v; an unresolved mode of u is placed on it. Oracle: closed form
    (the value is right, but which mode it belongs to is not established). Control: u far away."""
    first = -(np.pi / 2) ** 2
    mu, err = _coarse_error(N)
    A = float(mu[int(np.flatnonzero(err > 1e-2)[0])] - first)

    def below(s):                                # the growing modes of u left out
        return s.real < 2.0
    P = model(A).parametric(N, over="r", drift=3 * N // 2, drift_tol=1e-6, spurious="none", **kw)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        c = critical(P, "r", bracket=(2.0, 3.0), select=below, xtol=1e-8)
    assert abs(c.value + first) < 1e-6 and abs(abs(c.mode.sigma) - omega) < 1e-6
    said = [str(w.message) for w in rec if "stand there than the finer pencil" in str(w.message)]
    assert len(said) == 1 and "the critical mode" in said[0] and said[0] in c.log
    assert not c.verified

    P = model(50.0).parametric(N, over="r", drift=3 * N // 2, drift_tol=1e-6, spurious="none", **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        c = critical(P, "r", bracket=(2.0, 3.0), select=below, xtol=1e-8)
    assert c.verified and abs(c.value + first) < 1e-6


@pytest.mark.parametrize("coupling", [1e-3, 1.0])
def test_least_stable_at_a_defective_eigenvalue_returns_the_pair_and_says_so(coupling):
    """u drives v at the same eigenvalue: a Jordan block, exact for A = 0. Closed form -(pi / 2)^2."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=1.0, c=coupling)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u))", "s*v = dz(dz(v)) + c*u")
    m.at("walls", u=0, v=0)
    P = m.parametric(24, over="A", drift=36, drift_tol=1e-6)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        t = P.least_stable(A=0.0)
    assert abs(t.sigma + (np.pi / 2) ** 2) < 1e-6 and np.isfinite(t.residual)
    said = [w for w in rec if "defective" in str(w.message)]
    assert (t.y is None) == bool(said)                   # no left vector without a word
    assert t.y is not None or "defective" in t.explain()


def test_least_stable_when_the_refinement_stops_on_a_singular_system(monkeypatch):
    P = _two(1.0).parametric(24, over="A", drift=36, drift_tol=1e-6)

    def singular(*a, **k):
        raise np.linalg.LinAlgError("singular")
    monkeypatch.setattr(P, "_track", singular)
    with pytest.warns(CorrectnessWarning, match="defective"):
        t = P.least_stable(A=1.0)
    assert t.y is None and abs(t.sigma + (np.pi / 2) ** 2) < 1e-8
