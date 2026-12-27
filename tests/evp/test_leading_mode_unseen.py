"""The mode returned is not the leading one: a faster mode was set aside by a filter, or only the finer grid
has it. least_stable(), critical() and eigenvalues(drift=) say it, with the value and the reason."""
import warnings

import numpy as np
import pytest

import conatus as cn
import conatus.expert as X
from conatus.errors import ConvergenceError, CorrectnessWarning

W = cn.walls(-1, 1)
RC = np.pi ** 2 / 4                      # v'' + r v = s v, v = 0 at +-1: onset of the first mode


def _said(f):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = f()
    return out, [str(w.message) for w in rec if issubclass(w.category, CorrectnessWarning)]


def _lead(res):
    return res.values[res.order()[0]]


def _swift_hohenberg(L):
    m = cn.Model(cn.Box(z=cn.walls(0, L)), r=0.1)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = r*u - u - 2*dz(dz(u)) - dz(dz(dz(dz(u))))")
    m.at("walls", "u = 0", "dz(dz(u)) = 0")
    return m


def _sh_growth(L, r):                    # u = sin(n pi z / L)
    q = np.arange(1, 200) * np.pi / L
    return float((r - (1 - q * q) ** 2).max())


@pytest.mark.parametrize("N, wrong", [(16, True), (24, True), (32, True), (48, False), (64, False)])
def test_swift_hohenberg_on_a_long_box(N, wrong):
    P = _swift_hohenberg(40.0).parametric(N, over="r", drift=3 * N // 2, drift_tol=1e-6)
    mode, said = _said(lambda: P.least_stable(r=0.1))
    exact = _sh_growth(40.0, 0.1)
    assert bool(abs(mode.sigma.real - exact) > 1e-4) is wrong
    assert bool(said) is wrong, said
    if wrong:
        assert "raise N by half at least" in said[0].split(";")[0]
        assert "is not the leading one" in said[0] and said[0].split("least_stable(): ")[1] in mode.note
        if N > 16:                       # the finer grid resolves the leading mode: its growth is named
            assert f"growth {exact:.4g}"[:12] in said[0]


def _rotating(Ta, k):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=3e6, Ta=Ta)
    m.velocity("u")
    m.scalar("v")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) - sqrt(Ta)*v*ex = Ra*T*ez", "div(u) = 0",
                "dt(v) - lap(v) + sqrt(Ta)*(u@ex) = 0", "dt(T) - lap(T) = u@ez")
    m.at("walls", "u = 0", "v = 0", "T = 0")
    return m.linearize(about={"u": 0, "p": 0, "v": 0, "T": 0})


def test_rotating_convection_reported_as_stable():
    """Ta = 1e8, Ra = 3e6, k = 25: growing at 644.49, returned as decaying at N = 24."""
    lin = _rotating(1e8, 25.0)
    P = lin.parametric(24, over="Ra", k=25.0, drift=36, drift_tol=1e-4)
    mode, said = _said(lambda: P.least_stable(Ra=3e6))
    assert mode.sigma.real < 0 and said and "644.49" in said[0], said
    fine, said = _said(lambda: lin.parametric(64, over="Ra", k=25.0, drift=96, drift_tol=1e-6).least_stable(Ra=3e6))
    assert abs(fine.sigma.real - 644.49) < 1e-2 and not said, said


def test_rayleigh_benard_far_above_onset():
    lin = cn.problems.native.rayleigh_benard_evp(k=3.1, Ra=1e7, Pr=1.0)
    P = lin.parametric(16, over="Ra", k=3.1, drift=24, drift_tol=1e-6)
    mode, said = _said(lambda: P.least_stable(Ra=1e7))
    assert mode.sigma.real < 600 and said and "2151.37" in said[0], said


def test_critical_does_not_state_a_sign_it_did_not_establish():
    P = _swift_hohenberg(40.0).parametric(24, over="r", drift=36, drift_tol=1e-6)
    with pytest.raises(ConvergenceError, match="sign of the growth is not established") as err:
        X.critical(P, "r", bracket=(0.05, 0.3), xtol=1e-8)
    assert "same sign" not in str(err.value) and "raise N" in str(err.value)
    crit, said = _said(lambda: X.critical(P, "r", bracket=(0.05, 0.9), xtol=1e-8))
    assert crit.value > 0.3 and crit.verified is False           # the onset is at r = 0.0018
    assert any("may lie before" in t for t in said), said
    with pytest.raises(ConvergenceError, match="same sign"):      # a bracket that is really on one side
        X.critical(_swift_hohenberg(5.0).parametric(24, over="r", drift=36, drift_tol=1e-6), "r",
                   bracket=(-3.0, -2.0), xtol=1e-8)


def _hidden(d, n0=16):
    """v'' + r v beside a narrow band of modes of u about the n0-th, whose growth r - A is right on the finer
    grid (n0 half waves) and too small on N = 24. d: how far u lies below v on the coarse grid."""
    q0 = (n0 * np.pi / 2) ** 2
    m = cn.Model(cn.Box(z=W), q0=q0, A=d, r=1.0, e=1e-4)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -e*(dz(dz(dz(dz(u)))) + 2*q0*dz(dz(u)) + q0*q0*u) - A*u + r*u",
                "s*v = dz(dz(v)) + r*v")
    m.at("walls", "u = 0", "dz(dz(u)) = 0", "v = 0")
    return m


def test_growing_mode_that_only_the_finer_grid_has():
    """The coarse grid has the u mode at r - A - 1.78, below v; its onset r = A = 0.70 is far below that of v,
    2.4674, which critical() returned as verified."""
    m = _hidden(0.70)
    P = m.parametric(24, over="r", drift=36, drift_tol=1e-6)
    mode, said = _said(lambda: P.least_stable(r=2.0))
    assert abs(mode.sigma - (2.0 - RC)) < 1e-6 and said and "the finer resolution has" in said[0], said
    crit, said = _said(lambda: X.critical(P, "r", bracket=(2.0, 3.0), xtol=1e-8))
    assert abs(crit.value - RC) < 1e-6 and crit.verified is False and said
    res, said = _said(lambda: m.eigenvalues(24, drift=36, drift_tol=1e-6))
    assert res.set_aside_note and said
    # control: u stable everywhere in the bracket
    P = _hidden(8.0).parametric(24, over="r", drift=36, drift_tol=1e-6)
    crit, said = _said(lambda: X.critical(P, "r", bracket=(2.0, 3.0), xtol=1e-8))
    assert crit.verified and not said, said


@pytest.mark.parametrize("N", [48, 64, 96, 128])
@pytest.mark.parametrize("flow, Re, alpha", [("poiseuille", 1e4, 1.0), ("poiseuille", 5000.0, 1.0),
                                             ("poiseuille", 5772.22, 1.02056)])
def test_no_false_alarm_on_resolved_poiseuille_flow(flow, Re, alpha, N):
    """The tau modes of the clamped form (Im c up to 1e5) are not the leading mode, seen or unseen, with a finer
    grid or without one, whatever its size."""
    P = cn.problems.native.orr_sommerfeld(Re=Re, alpha=alpha, flow=flow).parametric(
        N, over="Re", drift=3 * N // 2, drift_tol=1e-6)
    mode, said = _said(lambda: P.least_stable(Re=Re))
    assert not said, said
    # what was not compared is counted, with the largest growth
    values = P._solve({"Re": Re}).values
    assert ("far mode(s) of larger growth, resolved on neither grid" in mode.note) is bool(
        values.imag.max() > 100.0), mode.note
    assert "tau modes of the discretization" not in mode.note            # not claimed
    for drift in ({}, {"drift": N + 2, "drift_tol": 1e-6}, {"drift": 2 * N, "drift_tol": 1e-6}):
        P = cn.problems.native.orr_sommerfeld(Re=Re, alpha=alpha, flow=flow).parametric(N, over="Re", **drift)
        assert not [t for t in _said(lambda P=P: P.least_stable(Re=Re))[1] if "leading" in t]


def _slow_scalar(Ra, tau, k=3.1):
    """Convection beside a scalar C that diffuses slowly: on a coarse grid only the slow modes of C are kept."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=Ra, tau=tau)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.scalar("C")
    m.equations("dt(u) + grad(p) - lap(u) = Ra*T*ez", "div(u) = 0", "dt(T) - lap(T) = u@ez",
                "dt(C) - tau*lap(C) = u@ez")
    m.at("walls", u=0, T=0, C=0)
    return m.linearize(about={"u": 0, "p": 0, "T": 0, "C": 0})


@pytest.mark.parametrize("N", [12, 16, 24])
@pytest.mark.parametrize("Ra, growth", [(1e9, 22038.5), (1e10, 69947.8)])
def test_convection_far_above_the_kept_modes_of_a_slow_scalar(Ra, growth, N):
    """The growing convective modes are more than 100 times the largest kept |s|: they were called tau modes of the
    discretization and -0.195 was returned in silence, by eigenvalues() too, with a finer grid and without."""
    lin = _slow_scalar(Ra, 1e-2)
    for drift in ({"drift": 3 * N // 2, "drift_tol": 1e-6}, {}):
        P = lin.parametric(N, over="Ra", k=3.1, **drift)
        mode, said = _said(lambda P=P: P.least_stable(Ra=Ra))
        res, said_e = _said(lambda drift=drift: lin.eigenvalues(N, k=3.1, **drift))
        for s, words in ((mode.sigma, said), (res.values[res.order()[0]], said_e)):
            assert abs(s.real - growth) < 1e-3 * growth or any("raise N by half" in t for t in words), (s, words)


def test_critical_beside_a_slow_scalar_states_no_sign():
    P = _slow_scalar(1e9, 1e-2).parametric(16, over="Ra", k=3.1, drift=24, drift_tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ConvergenceError, match="sign of the growth is not established") as err:
            X.critical(P, "Ra", bracket=(1e9, 1e10), xtol=1e-6)
    assert "same sign" not in str(err.value)


def test_far_modes_judged_one_by_one():
    """The rule itself on given spectra: kept |s| <= 1, set-aside modes at 1e4."""
    from conatus.solvers.spurious import faster_modes

    def far(tail, finer=(), finer_tail=1.0, s=1e4):
        f = faster_modes([-1.0], -1.0, [s], [s], lambda js: np.full(len(js), tail), finer, np.real(finer),
                         lambda js: np.full(len(js), finer_tail), 1e-6)
        return bool(f.far.any()), bool(f.aside.any()), bool(f.finer.any())
    # one grid: only a mode with nearly all its energy in the last coefficients goes unnamed
    assert far(1.0) == (True, False, False)
    assert far(0.5) == far(0.1) == far(np.nan) == (False, True, False)
    # a finer grid: moved by more than half, unnamed; found close by, named whatever the tail
    assert far(0.1, [5e4]) == (True, False, False)
    assert far(0.1, [1.2e4]) == (False, True, False)
    assert far(1.0, [1.001e4]) == (False, True, False)
    assert far(1.0, [1.05e4]) == (True, False, False)
    # resolved on its own grid, or on the finer one
    assert far(1e-6, [5e4]) == (False, True, False)
    assert far(1.0, [5e4], finer_tail=1e-6) == (True, False, True)
    # rounding: perfectly resolved on one grid, no trace on the other
    assert far(1e-17, [5e4]) == (True, False, False) and far(1.0, [5e4], finer_tail=1e-17) == (True, False, False)
    assert far(1.0, s=50.0) == (False, True, False)           # not far: never judged


def test_a_far_mode_is_compared_with_the_growth_of_a_tau_mode():
    """The rule on given spectra: with a finer grid, half the growth of a tau mode between the two grids; without
    one, larger than every growing mode of a coarser grid by that much."""
    from conatus.solvers.spurious import faster_modes

    def far(finer=(), growth=None, there=None, tail=0.1):
        calls = []
        f = faster_modes([-1.0], -1.0, [1e4], [1e4], lambda js: np.full(len(js), tail), finer, np.real(finer),
                         lambda js: np.ones(len(js)), 1e-6, growth, lambda: calls.append(1) or there)
        return bool(f.far.any()), len(calls)
    assert far([1.2e4], 0.3) == (True, 0) and far([1.1e4], 0.3) == (False, 0)
    assert far([1.2e4], 3.0) == (False, 0)                      # a tau mode would have moved by 3
    assert far(there=([2e3], [2e3], 3.0)) == (True, 1)
    assert far(there=([5e3], [5e3], 3.0)) == (False, 1)         # twice larger: a tau mode is 4 times larger
    assert far(there=([-2e3], [-2e3], 3.0)) == (False, 1)       # nothing grows there: no evidence
    assert far(there=None) == (False, 1)
    assert far(there=([5e3], [5e3], 3.0), tail=1.0) == (True, 0)                # not in doubt: no extra solve


def test_infinite_eigenvalues_made_finite_are_not_modes():
    from conatus.solvers.spurious import faster_modes
    f = faster_modes([-1.0], -1.0, [50.0, 60.0], [50.0, 60.0], lambda js: np.full(len(js), 1e-9), [70.0], [70.0],
                     lambda js: np.full(len(js), 1e-9), 1e-6, rounded=lambda js: js == 1,
                     finer_rounded=lambda js: np.ones(len(js), bool))
    assert f.aside.tolist() == [True, False] and f.rounded.tolist() == [False, True]
    assert f.rounded_finer.all() and not f.finer.any()


def _benard_psi(Ra, k=3.0, c=1.0):              # c: the unit of time
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=Ra, c=c)
    m.scalar("q")
    m.scalar("T")
    m.equations("c*dt(lap(q)) - lap(lap(q)) = Ra*dx(T)", "c*dt(T) - lap(T) = dx(q)")
    m.at("walls", "q = 0", "dz(q) = 0", "T = 0")
    return m.linearize(about={"q": 0, "T": 0})


def _taus_in_T(monkeypatch):
    """The taus of the streamfunction form in the last T_n, as up to 0.5.2: they give it large false eigenvalues."""
    for module in ("conatus.model.taus", "conatus.ir.tau_family"):
        monkeypatch.setattr(module + ".tau_level", lambda *args, **kw: 0)


@pytest.mark.parametrize("family", ["T", "C2"])
@pytest.mark.parametrize("N", [16, 20, 24, 28])
@pytest.mark.parametrize("Ra", [100.0, 1e5])
def test_no_false_alarm_on_clamped_forms_at_usual_sizes(N, Ra, family, monkeypatch):
    """Right answers, two time units: with the far tau modes of taus in T (tail 0.1 below N = 32), and with the taus
    that Conatus places, which make none."""
    if family == "T":
        _taus_in_T(monkeypatch)
    exact = {100.0: -16.8912, 1e5: 180.566}[Ra]
    for c in (1.0, 1e-7):
        lin = _benard_psi(Ra, c=c)
        for kw in ({}, dict(drift=N + 2, drift_tol=1e-4)):
            res, said = _said(lambda lin=lin, kw=kw: lin.eigenvalues(N, k=3.0, **kw))
            assert abs(c * res.values[res.order()[0]] / exact - 1) < 1e-3 and not said, (c, kw, said)
            P = lin.parametric(N, over="Ra", k=3.0, **kw)
            mode, said = _said(lambda P=P: P.least_stable(Ra=Ra))
            assert abs(c * mode.sigma / exact - 1) < 1e-3 and not said, (c, kw, said)
            assert ("far mode(s) of larger growth" in mode.note) == (family == "T")


def _hyperdiffusive(kh):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 3, complex=True), z=cn.walls(0, 1)), Ra=5e3, kh=kh)
    m.scalar("q")
    m.scalar("T")
    m.equations("dt(lap(q)) - lap(lap(q)) = Ra*dx(T)", "dt(T) - lap(T) + kh*lap(lap(T)) = dx(q)")
    m.at("walls", "q = 0", "dz(q) = 0", "T = 0", "dz(T) = 0")
    return m.linearize(about={"q": 0, "T": 0})


@pytest.mark.parametrize("N", [20, 24, 28])                # kh = 1e-4 is not resolved at N = 16
def test_two_equations_of_different_net_order(N):
    """The tau modes come from the streamfunction and grow like N^4, not N^8 as those of the other equation would."""
    for kh, exact in ((1e-4, 18.2719), (1e-2, 13.1155)):
        lin = _hyperdiffusive(kh)
        for f in (lambda lin=lin: _lead(lin.eigenvalues(N, k=3.0)),
                  lambda lin=lin: lin.parametric(N, over="Ra", k=3.0).least_stable(Ra=5e3).sigma):
            s, said = _said(f)
            assert abs(s / exact - 1) < 1e-3 and not said, (kh, said)


def _mapped_benard(Ra, eps):
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi / 3), z=cn.between(bottom=lambda x: eps * np.cos(3 * x), top=1.0)),
                 Ra=Ra)
    m.scalar("q")
    m.scalar("T")
    m.equations("dt(lap(q)) - lap(lap(q)) = Ra*dx(T)", "dt(T) - lap(T) = dx(q)")
    m.at("walls", "q = 0", "dz(q) = 0", "T = 0")
    return m.linearize(about={"q": 0, "T": 0})


@pytest.mark.parametrize("family", ["T", "C2"])
@pytest.mark.parametrize("N", [12, 16, 24])
def test_mapped_box_does_not_report_a_tau_mode(N, family, monkeypatch):
    """There was no tail test on a mapped domain: with taus in T, 26122 (N = 12) to 817590 (N = 24) came first, without
    a word. The taus that Conatus places make no such mode."""
    if family == "T":
        _taus_in_T(monkeypatch)
    exact = _benard_psi(1708.0).eigenvalues(48, k=3.0, drift=64, drift_tol=1e-6)
    exact = exact.values[exact.order()[0]].real
    lin = _mapped_benard(1708.0, 0.0)
    for kw in ({}, dict(drift=(8, N + 2), drift_tol=1e-4), dict(drift=(8, 3 * N // 2), drift_tol=1e-4)):
        res, said = _said(lambda kw=kw: lin.eigenvalues((8, N), **kw))
        right = abs(res.values[res.order()[0]] - exact) < 1e-3
        assert right or said, kw         # never a wrong one in silence
        if family == "C2":               # the drift test may doubt a far, unresolved kept mode (-284036 at N = 24)
            said = [t for t in said if "kept by the drift test are in doubt" not in t]
            assert right and not said and not any("far mode(s)" in t for t in res.log), (kw, said, res.log)
        elif N > 12:                     # at N = 12 the tau modes are less than 100 times the kept ones: named
            assert right, kw
            assert not said and any("far mode(s) of larger growth" in t for t in res.log), (kw, said)


def test_mapped_box_with_a_curved_wall():
    lin = _mapped_benard(1708.0, 0.03)
    lead = []
    for N in (12, 16, 20):
        res, said = _said(lambda N=N: lin.eigenvalues((16, N)))
        assert not said, (N, said)
        lead.append(res.values[res.order()[0]])
    assert abs(lead[0] - lead[2]) < 1e-2 and abs(lead[1] - lead[2]) < 1e-4, lead
    assert abs(lead[2]) < 1.0                    # the flat box is neutral here


def test_the_order_of_the_equations_gives_the_growth_of_a_tau_mode(monkeypatch):
    from conatus.solvers.spurious import _net_order
    _taus_in_T(monkeypatch)
    lin = _benard_psi(100.0)
    plan = lin.discretize(16, k=3.0)
    assert _net_order(plan) == 2
    assert _net_order(_swift_hohenberg(5.0).discretize(16)) == 4
    both = _hyperdiffusive(1e-2).discretize(16, k=3.0)
    assert (_net_order(both), _net_order(both, lowest=True)) == (4, 2)
    assert _net_order(_mapped_benard(100.0, 0.0).discretize((8, 12))) == 2

    def top(N):                                 # the largest eigenvalue of this form is a tau mode
        res, _ = _said(lambda: lin.eigenvalues(N, k=3.0))
        return np.sort(res.values.real)[-2:]
    for a, b in ((24, 26), (24, 36), (48, 50)):
        assert top(b)[0] / top(a)[1] > (b / (a + 1)) ** 4


def _hartmann(Pm, Re=1e4, Ha=1.0):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi, complex=True), z=W), Re=Re, Pm=Pm, Ha=Ha)
    m.velocity("u")
    m.pressure("p")
    m.vector("b")
    m.given(U=lambda z: 1 - z * z)
    m.equations("dt(u) + grad(p) - 1/Re*lap(u) = -U*dx(u) - (u@ez)*dz(U)*ex + Ha/Re/sqrt(Pm)*dz(b)",
                "div(u) = 0",
                "dt(b) - 1/(Re*Pm)*lap(b) = Ha/Re/sqrt(Pm)*dz(u) - U*dx(b) + (b@ez)*dz(U)*ex")
    m.at("walls", u=0, b=0)
    return m.linearize(about={"u": 0, "p": 0, "b": 0})


def test_infinite_eigenvalue_made_finite_by_rounding():
    """At small Pm, QZ returns infinite eigenvalues of the pencil as finite ones of 1e8 to 1e11."""
    lin = _hartmann(1e-10)
    mode, said = _said(lambda: lin.parametric(48, over="Re", k=1.0).least_stable(Re=1e4))
    right = abs(mode.sigma - (0.0036645 - 0.237526j)) < 1e-4
    assert right or any("rounding alone can change it" in t for t in said)
    P = lin.parametric(48, over="Re", k=1.0, drift=72, drift_tol=1e-4)
    mode, said = _said(lambda: P.least_stable(Re=1e4))
    assert abs(mode.sigma - (0.0036645 - 0.237526j)) < 1e-4 and not said, said


def test_over_a_second_parameter_the_hidden_mode_is_compared_at_its_own_value():
    """v has the onset pi^2/4 + 20 (q - 1)^2; u, right on the finer grid only, 2.3 + 30 (q - 1.5)^2: the minimum is 2.3
    at q = 1.5, where the curve of v is at 7.5. 2.4674 was returned as verified."""
    q0 = (16 * np.pi / 2) ** 2
    m = cn.Model(cn.Box(z=W), q0=q0, A=2.3, r=1.0, q=1.1, e=1e-4)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = -e*(dz(dz(dz(dz(u)))) + 2*q0*dz(dz(u)) + q0*q0*u) - A*u + r*u - 30*(q - 1.5)*(q - 1.5)*u",
                "s*v = dz(dz(v)) + r*v - 20*(q - 1)*(q - 1)*v")
    m.at("walls", "u = 0", "dz(dz(u)) = 0", "v = 0")
    P = m.parametric(24, over=("r", "q"), drift=36, drift_tol=1e-6)
    crit, said = _said(lambda: X.critical(P, "r", bracket=(1.0, 30.0), over={"q": (0.5, 2.0)}, over_points=7, xtol=1e-7))
    assert abs(crit.value - RC) > 1e-2 or (crit.verified is False and any("may lie before" in t for t in said)), said


def _chain(c):
    m = cn.Model(cn.Box(z=W), r=1.0, c=c)
    for n in ("a", "b", "d"):
        m.scalar(n)
    m.eigenvalue("s", growth="real")
    m.equations("s*a = dz(dz(a)) + r*a", "s*b = dz(dz(b)) + r*b + c*a", "s*d = dz(dz(d)) + r*d + c*b")
    m.at("walls", "a = 0", "b = 0", "d = 0")
    return m


def test_four_equal_modes_are_not_rounding():
    """Rounding splits a defective eigenvalue widely, but not over the whole spectrum as it does an infinite one:
    -1.4674 was dropped as rounding and -8.87 returned, with a word about defectiveness only."""
    m = cn.Model(cn.Box(z=W), r=1.0)
    names = "abde"
    for n in names:
        m.scalar(n)
    m.eigenvalue("s", growth="real")
    m.equations("s*a = dz(dz(a)) + r*a", *[f"s*{y} = dz(dz({y})) + r*{y} + {x}" for x, y in zip(names, names[1:])])
    m.at("walls", *[f"{n} = 0" for n in names])
    for N in (24, 32):
        P = m.parametric(N, over="r", drift=3 * N // 2, drift_tol=1e-4)
        mode, said = _said(lambda P=P: P.least_stable(r=1.0))
        if abs(mode.sigma - (1.0 - RC)) > 1e-2:
            assert any("leading one" in t for t in said), (N, mode.sigma, said)


@pytest.mark.parametrize("n,N", [(4, 16), (5, 16), (5, 24), (7, 32)])
def test_equal_modes_beside_a_very_slow_scalar_are_not_rounding(n, N):
    """The first-order error of a defective eigenvalue is larger than the eigenvalue, and beside a slow scalar larger
    than every kept one: the growing modes were dropped and the slow rate returned for 1.53 without a word."""
    m = cn.Model(cn.Box(z=W), r=4.0, c=30.0)
    names = [f"a{i}" for i in range(n)]
    for x in [*names, "slow"]:
        m.scalar(x)
    m.eigenvalue("s", growth="real")
    m.equations(*[f"s*{x} = dz(dz({x})) + r*{x}" + (f" + c*{names[i - 1]}" if i else "") for i, x in enumerate(names)],
                "s*slow = 1e-8*dz(dz(slow))")
    m.at("walls", *[f"{x} = 0" for x in [*names, "slow"]])
    for drift in (N + 2, 3 * N // 2):
        P = m.parametric(N, over="r", drift=drift, drift_tol=1e-4)
        mode, said = _said(lambda P=P: P.least_stable(r=4.0))
        if abs(mode.sigma - (4.0 - RC)) > 5e-2:
            assert any("leading one" in t for t in said), (drift, mode.sigma, said)


def test_a_value_far_from_every_eigenvalue_is_told():
    from conatus.solvers.spurious import no_eigenvalue_near
    # (L + s M) x = 0 with M = -1: five equal eigenvalues 4 with one eigenvector, one of 1e-9
    chain = np.diag([4.0] * 5 + [1e-9]) + np.diag([30.0] * 4 + [0.0], 1)
    values = np.array([4.0 + 1e-3j, 1e8, -50.0 + 50.0j, 1.0001e-9])
    assert no_eigenvalue_near(chain, -np.eye(6), values)(np.arange(4)).tolist() == [False, True, True, False]
    # one small mass, 1e-12: a true eigenvalue of 1e12, and nothing else beside the 1
    L, M = np.eye(3), np.diag([-1.0, -1e-12, 0.0])
    assert no_eigenvalue_near(L, M, np.array([1e12, 1e6, 1e15]))(np.arange(3)).tolist() == [False, True, True]


def test_verify_measures_the_conditioning_of_the_eigenvalue():
    """Advection 300 between walls: rate 60 % off, and every line of the report on the mode said PASS, its tail too."""
    from conatus.verify import verify

    def check(c, N):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), c=c)
        m.scalar("u")
        m.eigenvalue("s", growth="real")
        m.equations("s*u = lap(u) - c*dz(u)")
        m.at("walls", "u = 0")
        res, _ = _said(lambda: m.eigenvalues(N))
        i = res.order()[0]
        P = m.parametric(N, over="c")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mode = P.track(res.values[i], res.vectors[:, i], c=c)
            report = verify(P, mode)
        exact = -(c * c / 4 + np.pi ** 2)
        return abs(mode.sigma / exact - 1), {k.name: k for k in report.checks}["eigenvalue conditioning"]

    error, line = check(300.0, 96)
    assert error > 0.1 and line.status == "FAIL" and line.value > 0.1
    error, line = check(3.0, 32)
    assert error < 1e-9 and line.status == "PASS"


_ONE = (["s*a = r*dz(dz(a))"], ["dz(a) = 0"])
_PAIR = (["s*a = r*dz(dz(a)) - a + b", "s*b = 2*dz(dz(b)) + a - b"], ["dz(a) = 0", "dz(b) = 0"])
_NOT_IN_R = (["s*a = dz(dz(a)) + 0*r*a", "s*b = r*dz(dz(b)) - b + a"], ["dz(a) = 0", "b = 0"])


def _track_neutral(equations, walls, unit):
    m = cn.Model(cn.Box(z=W), r=1.3, c=unit)                    # c: the unit of time
    for x in "ab"[:len(equations)]:
        m.scalar(x)
    m.eigenvalue("s", growth="real")
    m.equations(*[t.replace("s*", "s*c*") for t in equations])
    m.at("walls", *walls)
    P = m.parametric(24, over="r")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = m.eigenvalues(24)
        i = int(np.argmin(np.abs(res.values)))
        return P, P.track(res.values[i], res.vectors[:, i], r=1.3)


@pytest.mark.parametrize("equations,walls,unit", [
    (*_ONE, 1.0), (*_ONE, 1e-9), (*_ONE, 1e9), (*_PAIR, 1.0), (*_PAIR, 1e9),
    (*_NOT_IN_R, 1.0), (*_NOT_IN_R, 1e-9), (*_NOT_IN_R, 1e9)])
def test_verify_passes_the_neutral_mode_of_a_conserved_quantity(equations, walls, unit):
    """sigma is 0 and no parameter moves it: the conditioning was divided by that zero (nan, or 1e5 to 1e18, FAIL)."""
    from conatus.verify import verify
    P, mode = _track_neutral(equations, walls, unit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        line = {k.name: k for k in verify(P, mode).checks}["eigenvalue conditioning"]
    assert line.status == "PASS" and line.value < 1e-9, line


def test_track_stops_loudly_on_a_neutral_pair_in_a_small_unit_of_time():
    """A known limit, kept here so that its cure shows: the stop test of track() has the floor 1 in the unit of the
    eigenvalue, below rounding for rates of 1e9. Once this mode is tracked, move the case to the test above."""
    with pytest.raises(ConvergenceError, match="eigenpair tracking did not converge"):
        _track_neutral(*_PAIR, 1e-9)


def _peclet_50(U=50.35, G=1.4127):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), g=1.0)
    m.scalar("u")
    m.scalar("c")
    m.eigenvalue("s", growth="real")
    m.equations(f"s*u = g*dz(dz(u)) - {U!r}*dz(u) + {U * U / 4 + np.pi ** 2 + G!r}*u", "s*c = 1e-6*dz(dz(c))")
    m.at("walls", "u = 0", "c = 0")
    return m


@pytest.mark.parametrize("route", ["least", "eig"])
def test_growing_mode_on_the_finer_grid_only_is_said(route):
    """Transport at Peclet 50 beside a slow scalar: N = 36 has the growing mode 1.4127, N = 24 does not. The slow rate
    came back, and only the note counted "1 far mode on the finer grid only"."""
    G, m = 1.4127, _peclet_50()
    kw = dict(drift=36, drift_tol=1e-6)
    res, said = _said(lambda: m.parametric(24, over="g", **kw).least_stable(g=1.0) if route == "least" else m.eigenvalues(24, **kw))
    s = res.sigma if route == "least" else res.values[res.order()[0]]
    assert abs(s - G) < 1e-3 * G or any("leading one" in t for t in said), (s, said)


@pytest.mark.parametrize("route", ["least", "eig"])
def test_a_pencil_too_large_for_the_matrix_test_goes_by_the_tail_and_says_so(route, monkeypatch):
    """Above CONDITION_MAX_SIZE the matrices are not asked: a resolved far mode without a trace on the other grid
    is left out as before that test existed, and the note says that nothing checked it."""
    from conatus.solvers import spurious
    monkeypatch.setattr(spurious, "CONDITION_MAX_SIZE", 10)
    assert spurious.no_eigenvalue_near(np.eye(11), np.eye(11), np.ones(1)) is None
    m = _peclet_50()
    kw = dict(drift=36, drift_tol=1e-6)
    res, said = _said(lambda: m.parametric(24, over="g", **kw).least_stable(g=1.0) if route == "least" else m.eigenvalues(24, **kw))
    note = res.note if route == "least" else " ".join(res.log)
    assert "without the check on the matrices" in note, (said, note)


def _convection(Ra):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 3, complex=True), z=cn.walls(0, 1)), Ra=Ra)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.equations("dt(u) + grad(p) - lap(u) = Ra*T*ez", "div(u) = 0", "dt(T) - lap(T) = u@ez")
    m.at("walls", u=0, T=0)
    return m.linearize(about={"u": 0, "p": 0, "T": 0})


@pytest.mark.parametrize("N", [32, 48])
def test_no_false_alarm_with_a_pressure(N):
    """Velocity and pressure put chains of infinite eigenvalues in the pencil; none of them is named beside a right
    answer. Reference: the streamfunction form of the same problem."""
    kw = dict(k=3.0, drift=3 * N // 2, drift_tol=1e-6)
    exact = _lead(_benard_psi(1e5).eigenvalues(48, k=3.0))
    lin = _convection(1e5)
    res, said = _said(lambda: lin.eigenvalues(N, **kw))
    assert abs(_lead(res) / exact - 1) < 1e-6 and not said, (_lead(res), exact, said)
    mode, said = _said(lambda: lin.parametric(N, over="Ra", **kw).least_stable(Ra=1e5))
    assert abs(mode.sigma / exact - 1) < 1e-6 and not said, (mode.sigma, exact, said)


def test_slow_modes_closer_than_the_floor_are_told_by_the_matrices():
    """Beside fast modes, SET_ASIDE_TOL times the size of the spectrum is larger than the slow rates themselves. Up to
    that floor a set-aside mode counts when it is ahead by more than rounding allows, on either grid."""
    from conatus.solvers.spurious import faster_modes
    kept, lead = [-2e-6, -1e3, -2e3, -3e3], -2e-6

    def named(error, slow=-1e-6):
        def tail(js):
            return np.full(len(js), 1e-9)

        def allowed(js):
            return np.full(len(js), error)
        a = faster_modes(kept, lead, [slow], [slow], tail, errors=allowed)
        b = faster_modes(kept, lead, [], [], None, [slow, -1e3], [slow, -1e3], tail, 1e-6, finer_errors=allowed)
        return bool(a.aside.any()), bool(b.finer[0])
    assert named(1e-12) == (True, True)                                          # apart: another mode, and it leads
    assert named(1e-6) == named(np.inf) == (False, False)                        # rounding can explain it
    assert named(0.0, slow=lead * (1 - 1e-10)) == (False, False)                 # the same growth to ten digits


def test_slowest_mode_of_a_passive_scalar_is_not_replaced_by_the_second():
    """Convection below the onset beside a passive scalar, each unknown in units of its own: the scalar leads, at
    exactly -tau (pi^2 + k^2). The drift test set that mode aside at its rounding, and the second mode of the scalar
    came back without a word, 32 % off. In plain units the drift test keeps the right one."""
    Pr, tau, k, N = 183.39, 1.47141e-08, 9.0223, 24
    unit = dict(p=1.37942e-09, T=4.6723e8, C=20.857)
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=23.6713 / unit["T"], Pr=Pr, tau=tau,
                 a=unit["p"], uT=unit["T"], uC=unit["C"])
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.scalar("C")
    m.equations("dt(u) + a*grad(p) - Pr*lap(u) = Pr*Ra*T*ez", "div(u) = 0", "dt(T) - lap(T) = uT*(u@ez)",
                "dt(C) - tau*lap(C) = uC*(u@ez)")
    m.at("walls", u=0, T=0, C=0)
    _leads_or_says(m.linearize(about={"u": 0, "p": 0, "T": 0, "C": 0}), -tau * (np.pi ** 2 + k * k), 23.6713 / unit["T"],
                   N, k=k, drift=3 * N // 2, drift_tol=1e-6)


def test_leading_mode_of_two_diffusing_scalars_is_not_replaced_by_the_second():
    """Two scalars that both drive the flow, diffusivities 1 and 3.7e-7: -4.3378e-4 for -4.32281e-4 at N = 24, without
    a word. Reference: N = 32 and 48, with and without drift=, agree on that value."""
    k = 3.79134
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / k, complex=True), z=cn.walls(0, 1)), Ra=184.741, Pr=0.25847, Le=3.73466e-7)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    m.scalar("C")
    m.equations("dt(u) + grad(p) - Pr*lap(u) = Pr*Ra*T*ez - 10*Pr*C*ez", "div(u) = 0", "dt(T) - lap(T) = u@ez",
                "dt(C) - Le*lap(C) = u@ez")
    m.at("walls", u=0, T=0, C=0)
    lin = m.linearize(about={"u": 0, "p": 0, "T": 0, "C": 0})
    _leads_or_says(lin, _lead(lin.eigenvalues(48, k=k)), 184.741, 24, k=k, drift=36, drift_tol=1e-6)


def _leads_or_says(lin, exact, Ra, N, **kw):
    for run in (lambda: _lead(lin.eigenvalues(N, **kw)), lambda: lin.parametric(N, over="Ra", **kw).least_stable(Ra=Ra).sigma):
        s, said = _said(run)
        assert abs(s / exact - 1) < 1e-3 or any("leading one" in t for t in said), (s, exact, said)


def test_explain_marks_the_under_resolved_modes_after_the_first():
    """The first mode is resolved at N = 16, the higher ones less and less: they were listed as good as the first."""
    m = cn.Model(cn.Box(z=W))
    m.scalar("T")
    m.equations("dt(T) = lap(T)")
    m.at("walls", "T = 0")
    lin = m.linearize(about={"T": 0})
    res, said = _said(lambda: lin.eigenvalues(16))
    assert not said and res.order()[0] not in res.unresolved and res.unresolved.size
    lines = [t for t in res.explain(n=16).splitlines() if "  residual " in t and "index" not in t]
    shown = [j for j in res.order() if j not in set(res.flagged.tolist())][:16]
    assert ["UNDER-RESOLVED" in t for t in lines] == [j in set(res.unresolved.tolist()) for j in shown]
    assert f"{res.unresolved.size} in all (res.unresolved" in res.explain()
    caution = "a small tail does not prove a value right"
    first = lin.eigenvalues(48).explain(n=1)                                    # resolved: said all the same
    assert caution in res.explain() and caution in first and "UNDER-RESOLVED" not in first
    res, _ = _said(lambda: lin.eigenvalues(16, drift=24, drift_tol=1e-6))       # the drift is the evidence there
    assert "UNDER-RESOLVED" not in res.explain() and caution not in res.explain()


def test_defective_eigenvalue():
    """Three modes with one eigenvector: QZ splits them by about the cube root of rounding, the drift test sets
    them aside, and the next eigenvalue, -21.2, was returned for -1.4674 with a word about defectiveness only.
    critical() on a defective pair stops in a typed error."""
    P = _chain(1.0).parametric(24, over="r", drift=36, drift_tol=1e-6)
    mode, said = _said(lambda: P.least_stable(r=1.0))
    if abs(mode.sigma - (1.0 - RC)) > 1e-3:
        assert any("-1.46" in t and "leading one" in t for t in said), said
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            crit = X.critical(P, "r", bracket=(2.0, 3.0), xtol=1e-8)
            assert not crit.verified or abs(crit.value - RC) < 1e-6
        except ConvergenceError:
            pass
