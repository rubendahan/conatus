"""The drift test takes the nearest finer eigenvalue; the kept modes are also paired one to one.

* An unresolved mode of one unknown whose wrong eigenvalue falls on a resolved eigenvalue of another
  passed with a drift of 1e-13 and no warning: two modes, one finer eigenvalue; kept, marked and
  warned. Oracle: the closed-form eigenvalues of each unknown, -A - (n pi / 2)^2 and
  -(n pi / 2)^2 (u'' - A u = s u, Dirichlet).
* Inviscid plane Couette flow U = y has no discrete regular mode (U'' = 0 leaves
  (U - c)(v'' - a^2 v) = 0, and v'' - a^2 v with v = 0 at the walls is invertible), yet
  c = +-0.7071 repeats when N and the drift resolution are divisible by 4: warned (N = 64), or
  removed when it moves by more than drift_tol (N = 32).
* A kept mode is within drift_tol |s| of an exact eigenvalue of its own unknown for every shift A.
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning, ResolutionError, ResolutionWarning

LAM = -(np.arange(1, 400) * np.pi / 2) ** 2


def _caught(fn):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [w for w in rec if issubclass(w.category, (CorrectnessWarning, ResolutionWarning))]


def _two(A, c=0.0, e=0.0, extra=0.0):
    """s u = u'' - A u + e (1 + z^2) v, s v = v'' + (c + e (1 + z^2)) u + extra v, Dirichlet."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A, c=c, e=e, extra=extra)
    m.scalar("u")
    m.scalar("v")
    m.given(g=lambda z: 1 + z ** 2)
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u)) + e*g*v", "s*v = dz(dz(v)) + c*u + e*g*u + extra*v")
    m.at("walls", u=0, v=0)
    return m


def _driven(A, c):
    """s u = u'' - A u, s v = v'' + c (1 + 0.3 z) u: every u mode drives every v mode."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A, c=c)
    m.scalar("u")
    m.scalar("v")
    m.given(h=lambda z: 1 + 0.3 * z)
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u))", "s*v = dz(dz(v)) + c*h*u")
    m.at("walls", u=0, v=0)
    return m


def _solve(m, N, **kw):
    return _caught(lambda: m.eigenvalues(N=N, drift=3 * N // 2, drift_tol=1e-6, **kw))


def _share(res, i):
    """|u| / |v| of mode i on the grid."""
    q = res.mode(i)
    return np.abs(q["u"]).max() / max(np.abs(q["v"]).max(), 1e-300)


def _landing(N, k, j=0):
    """A that puts the k-th coarse eigenvalue of u on the resolved j-th eigenvalue of v, and the
    relative error of that coarse eigenvalue (closed form)."""
    one = cn.Model(cn.Box(z=cn.walls(-1, 1)))
    one.scalar("u")
    one.eigenvalue("s", growth="real")
    one.equations("s*u = dz(dz(u))")
    one.at("walls", u=0)
    mu = np.sort(one.eigenvalues(N=N).values.real)[::-1]
    return float(mu[k] - LAM[j]), float(np.abs(LAM - mu[k]).min() / abs(mu[k]))


@pytest.mark.parametrize("c", [0.0, 1.0])
@pytest.mark.parametrize("N", [16, 24, 32])
def test_unresolved_mode_on_another_eigenvalue_is_marked(N, c):
    k = next(k for k in range(N - 2) if _landing(N, k)[1] > 1e-3)
    A, own = _landing(N, k)
    assert own > 1e-3
    res, warned = _solve(_two(A, c), N)
    there = np.flatnonzero(np.abs(res.values - LAM[0]) < 1e-5 * abs(LAM[0]))
    assert there.size == 2                                   # both kept: nothing is removed
    wrong = there[int(np.argmax([_share(res, i) for i in there]))]
    # u has no eigenvalue here: the nearest one is off by the error of the coarse mode
    assert np.abs(LAM - A - res.values[wrong]).min() > 1e-4 * abs(LAM[0])
    assert res.drift[wrong] < 1e-9
    # beside a coupling, the coarse pair is nearly parallel and both vectors hold some of the wrong u
    marked = np.flatnonzero(res.drift_unconfirmed).tolist()
    assert marked == [wrong] if c == 0 else wrong in marked and set(marked) <= set(there.tolist())
    assert [w.category for w in warned] == [CorrectnessWarning]
    assert "stand 2 modes, and the finer resolution has 1 eigenvalue" in str(warned[0].message)
    assert res.drift_note in res.explain() and "ON AN EIGENVALUE OF ANOTHER MODE" in repr(res)
    assert res.select([wrong], "test").drift_unconfirmed.tolist() == [True]


@pytest.mark.parametrize("c", [1e-3, 1.0, 30.0])
@pytest.mark.parametrize("N", [16, 24, 32])
def test_resonant_pair_with_the_same_vector_is_marked(N, c):
    """The wrong u mode drives v at its own eigenvalue: both coarse vectors are v to rounding, and
    the finer spectrum has one eigenvalue there (triangular system, closed forms), not two."""
    ks = [k for k in range(N - 2) if 1e-3 < _landing(N, k)[1] < 0.5][:5]
    tiny = 0
    for k in ks:
        A, _ = _landing(N, k)
        assert np.abs(LAM - A - LAM[0]).min() > 1e-4 * abs(LAM[0])    # one eigenvalue of v, none of u
        res, warned = _solve(_driven(A, c), N)
        there = np.flatnonzero(np.abs(res.values - LAM[0]) < 1e-5 * abs(LAM[0]))
        tiny += max(_share(res, i) for i in there) < 1e-3
        assert there.size == 1 or res.drift_unconfirmed[there].any(), (k, res.drift_note)
        assert there.size == 1 or warned
        others = np.setdiff1d(np.arange(res.values.size), there)
        assert not res.drift_unconfirmed[others].any()
    assert tiny or c < 1                       # the case was met (a weak drive leaves some of u)


@pytest.mark.parametrize("m", [
    _two(0.0), _two(0.0, 1.0),                               # exactly double; double and defective
    _two(0.0, 0.0, 1e-3, 1e-3), _two(0.0, 0.0, 1e-4, 1e-4), _two(0.0, 0.0, 3e-5, 3e-5),
    _two(0.0, 0.0, 1e-7, 1e-7), _two(0.0, 1.0, 1e-6)],       # near-double pairs, near-defective
    ids=["double", "defective", "1e-3", "1e-4", "3e-5", "1e-7", "near-defective"])
def test_multiple_and_close_eigenvalues_are_not_marked(m):
    for N in (16, 24, 48):
        res, warned = _solve(m, N)
        assert res.values.size >= 8 and not res.drift_unconfirmed.any(), (N, res.drift_note)
        assert not warned


def test_strongly_non_normal_modes_are_not_marked():
    os_ = cn.problems.native.orr_sommerfeld(Re=1e4, alpha=1.0, flow="poiseuille")
    for N in (64, 96):
        res, warned = _solve(os_, N)
        assert abs(res.values[res.order()[0]] - (0.23752649 + 0.00373967j)) < 1e-6   # Orszag (1971)
        assert not res.drift_unconfirmed.any() and not warned
    pipe = cn.problems.native.pipe_evp(k=1.0, Re=3000.0)
    res, warned = _caught(lambda: pipe.eigenvalues((8, 48, 4), m=1, kz=1.0, drift=(8, 72, 4),
                                                   drift_tol=1e-6))
    assert res.values.size > 20 and not res.drift_unconfirmed.any() and not warned


def _benard(Pr, Ra, k):
    return cn.problems.native.rayleigh_benard_evp(k=k, Ra=Ra, Pr=Pr)


def _hartmann(Ha, Pm, Re):
    """Channel flow under a wall-normal field, velocity and magnetic perturbations, k = 1."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=cn.walls(-1, 1)),
                 nu=1 / Re, eta=1 / (Re * Pm), B=Ha / Re / np.sqrt(Pm))
    m.velocity("u")
    m.pressure("p")
    m.vector("b")
    m.given(U=lambda z: 1 - z * z)
    m.equations("dt(u) + grad(p) - nu*lap(u) = -U*dx(u) - (u@ez)*dz(U)*ex + B*dz(b)", "div(u) = 0",
                "dt(b) - eta*lap(b) = B*dz(u) - U*dx(b) + (b@ez)*dz(U)*ex")
    m.at("walls", u=0, b=0)
    return m.linearize(about={"u": 0, "p": 0, "b": 0})


@pytest.mark.parametrize("Pr", [0.01, 0.025, 0.1, 0.7, 7.0, 100.0])
@pytest.mark.parametrize("Ra, k", [(1708.0, 3.117), (1e4, 3.117), (1e6, 5.0)])
def test_convection_at_every_prandtl_number_is_not_marked(Pr, Ra, k):
    """Right eigenvalues whose eigenvectors differ between the resolutions by up to 50 times an
    unknown (temperature or velocity driven at a scale N does not hold)."""
    lin = _benard(Pr, Ra, k)
    for N in (24, 32, 48, 64, 96):
        res, warned = _solve(lin, N, k=k)
        assert not res.drift_unconfirmed.any() and not res.drift_note
        assert not [w for w in warned if w.category is CorrectnessWarning and "in doubt" in str(w.message)]


@pytest.mark.parametrize("case", [(10.0, 1.0, 1e3), (50.0, 1e-3, 1e3), (10.0, 1e-5, 1e4)])
def test_hartmann_flow_is_not_marked(case):
    lin = _hartmann(*case)
    for N in (32, 48, 64):
        res, _ = _solve(lin, N, k=1.0)
        assert res.values.size and not res.drift_unconfirmed.any(), res.drift_note


@pytest.mark.parametrize("tol", [1e-6, 1e-4, 1e-3])
@pytest.mark.parametrize("m", [0, 1, 2])
def test_taylor_couette_is_not_marked(m, tol):
    lin = cn.problems.native.taylor_couette_evp(eta=0.5, mu=0.0, k=3.16, Re=68.19)
    for N in (24, 32, 48):
        res, _ = _caught(lambda: lin.eigenvalues((8, N, 4), m=m, kz=3.16,
                                                 drift=(8, 3 * N // 2, 4), drift_tol=tol))
        assert res.values.size and not res.drift_unconfirmed.any(), res.drift_note


def test_shift_invert_with_one_vector_of_a_double_eigenvalue():
    """n_modes = 5 cuts the third double eigenvalue: the finer result holds one vector of the pair,
    any combination of the two. Nothing is counted there, and the result says so."""
    res, warned = _solve(_two(0.0), 32, method="shift-invert", target=0.0, n_modes=5)
    assert np.allclose(np.sort(res.values.real), np.sort([LAM[0]] * 2 + [LAM[1]] * 2 + [LAM[2]]), rtol=1e-9)
    assert res.drift_unconfirmed is None and not warned
    assert "one-to-one count of the kept modes against the finer eigenvalues skipped" in res.explain()


@pytest.mark.parametrize("a", [0.5, 1.0])
def test_continuous_spectrum_repeating_on_two_grids_is_warned(a):
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), alpha=a)
    m.scalar("v")
    m.given(U=lambda y: y + 0 * y)
    m.eigenvalue("c", growth="imag")
    m.equations("(U - c)*(dy(dy(v)) - alpha**2*v) = 0")
    m.at("walls", "v = 0")
    # from 32 to 48 modes the false pair moves by 1.7e-6 (a = 0.5) and 7e-6 (a = 1) of its value: removed, and
    # nothing is left, which is the exact answer
    with pytest.raises(ResolutionError, match="removed every mode"):
        _solve(m, 32)
    # from 64 to 96 by 1.9e-7 and 7.6e-7: it repeats within the tolerance
    res, warned = _solve(m, 64)
    assert np.allclose(np.sort(res.values.real), [-np.sqrt(0.5), np.sqrt(0.5)], atol=1e-3)   # kept
    assert res.drift_tails.min() > 1e-10
    assert len(warned) == 1 and issubclass(warned[0].category, ResolutionWarning)
    assert "resolved at neither" in res.unresolved_note


@pytest.mark.parametrize("A", [0.0, 1e2, 1e4, 1e6, 1e8, 1e10])
def test_kept_modes_are_within_the_declared_tolerance(A):
    """Two unknowns carrying the shift -A beside one that does not: every kept mode is within
    drift_tol |s| of an exact eigenvalue of its own unknown. (Relative to s + A, the unshifted
    eigenvalue, the error can be larger, 3.5e-5 at A = 1e4 and N = 16: the test is relative to s.)"""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), A=A)
    for name in "uwv":
        m.scalar(name)
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -A*u + dz(dz(u))", "s*w = -A*w + dz(dz(w))", "s*v = dz(dz(v))")
    m.at("walls", u=0, w=0, v=0)
    for N in (16, 24, 32):
        res, warned = _solve(m, N)
        assert res.values.size >= 12 and not warned
        for i, s in enumerate(res.values):
            q = res.mode(i)
            own_v = np.abs(q["v"]).max() > max(np.abs(q["u"]).max(), np.abs(q["w"]).max())
            exact = LAM if own_v else LAM - A
            assert np.abs(exact - s).min() <= 1e-6 * abs(s) + 1e-14 * A, (N, i, s)
