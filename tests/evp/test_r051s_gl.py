"""Lot the GPT numerical review of 0.5.0 (GL1, GL3, GL4, GL6, GL12) and the hunt findings
SW1, SW2, SW7 (6K), SM1, SM2 (6M), F2, F3 (6F), each with an oracle that does not use Conatus
and a passing control nearby.

Oracles: diagonal pencils (the eigenvalues are the entries); the Airy determinant
Ai(a) Bi(b) - Ai(b) Bi(a) for u'' + 100 z u = s u on [-1, 1] (GL3); lambda'(0) = int g q^2 with
q = cos(pi y / 2) by SciPy quadrature (GL4); B^2 = 5 I so that I + p B has the slopes +-sqrt(5)
(GL6). The manifolds findings (GL8, GL16) belong to the nonmodal ones (GL14, PH6,
reduce_pencil split) to."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import sympy

import conatus as cn


# ------------------------------------------------------------------ GL1
def _gl1(scale, nominal, p):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), p=nominal)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u + (1-1e-14*p)*u = 0", f"{scale}*(s*v + 2*v) = 0")
    return m


@pytest.mark.parametrize("scale", [1.0, 1e10])
def test_gl1_dropped_coefficients_refused_whatever_another_row(scale):
    """det = (s + 1 - 1e-14 p)(s + 2): at p = 2e14 the spectrum is {+1, -2}. The coefficient
    1e-14 p is dropped at the nominal p = 1; the evaluation is refused, whatever the factor on
    the unrelated second equation (it read {-1, -2} with residual 0 at scale 1e10)."""
    p = 2e14
    P = _gl1(scale, 1.0, p).parametric(8, over=("p",))
    with pytest.raises(cn.errors.ParameterError):
        P.solve(p=p)


def test_gl1_control_rebuilt_at_the_value():
    p = 2e14
    P = _gl1(1e10, p, p).parametric(8, over=("p",))
    assert np.allclose(np.sort(P.solve(p=p).values.real), [-2.0, 1.0], atol=1e-12)


# ------------------------------------------------------------------ GL3
def _airy_root():
    from scipy.optimize import brentq
    from scipy.special import airy

    def det(s):
        a = (s + 100) / 100 ** (2 / 3)
        b = (s - 100) / 100 ** (2 / 3)
        return airy(b)[0] - airy(a)[0] * airy(b)[2] / airy(a)[2]
    return brentq(det, 49.0, 50.0, xtol=1e-13)


def _gl3(r, stable):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), r=r)
    m.scalar("u")
    if stable:
        m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.given(Z=lambda z: z)
    eqs = ["s*u=dz(dz(u))+(r+100*Z)*u"]
    if stable:
        eqs.append("s*v=dz(dz(v))-1e8*v")
    m.equations(*eqs)
    m.at("walls", "u=0")
    if stable:
        m.at("walls", "v=0")
    return m


def test_gl3_stable_spectator_does_not_accept_a_wrong_sign():
    """Exact leading eigenvalue -0.001 (Airy root shifted). Without the spectator, N = 12 with
    drift 16 is refused; with a decoupled stable field at -1e8 the coarse +0.0018 was returned as
    resolved. It must be refused, or returned with the under-resolution warning."""
    r = -_airy_root() - 0.001
    with pytest.raises(cn.errors.ResolutionError):
        _gl3(r, False).eigenvalues(12, drift=16, drift_tol=1e-6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = _gl3(r, True).eigenvalues(12, drift=16, drift_tol=1e-6)
        except cn.errors.ResolutionError:
            return
    i = int(res.order()[0])
    if res.values[i].real > 0:
        assert res.unresolved_note, "wrong-sign leading mode returned as resolved"
        assert any(issubclass(w.category, cn.errors.ResolutionWarning) for w in caught)


def test_gl3_control_resolved():
    r = -_airy_root() - 0.001
    res = _gl3(r, True).eigenvalues(24, drift=32, drift_tol=1e-6)
    i = int(res.order()[0])
    assert abs(res.values[i].real + 0.001) < 1e-6
    assert not res.unresolved_note


# ------------------------------------------------------------------ GL4
@pytest.mark.parametrize("degree", [4, 32, 34])
def test_gl4_feedback_function_not_aliased(degree):
    from scipy.integrate import quad

    from conatus.nonmodal import ModalSystem
    from conatus.sensitivity import mode_pair, structural_sensitivity
    model = ModalSystem("Dirichlet diffusion", (-1.0, 1.0), ("u",), {"u": 1.0}, (),
                        {("u", "u"): {2: sympy.Integer(1)}}, {}, {},
                        (("u", 0, "left"), ("u", 0, "right")))
    pair = mode_pair(model, N=40, target=-np.pi ** 2 / 4, adjoint="discrete", infinite_tol=1e-10)
    sens = structural_sensitivity(pair)
    g = np.polynomial.Chebyshev.basis(degree)
    ref = quad(lambda y: g(y) * np.cos(np.pi * y / 2) ** 2, -1.0, 1.0, epsabs=1e-14,
               epsrel=1e-13, limit=200)[0]
    got, info = sens.feedback_shift(g, {("u", "u"): 1.0})
    # the aliased fit gave +0.74 for T32 (exact -1.4e-7); what remains at degrees 32 and 34 (up
    # to 6.5e-8, on an integrand of size 1) is the discrete adjoint of N = 40, whose highest
    # coefficients carry the tau correction, against the continuous cos^2 of the oracle
    assert abs(got.real - ref) <= (1e-10 if degree < 16 else 1e-6), (got, ref, info)


# ------------------------------------------------------------------ GL6
def test_gl6_multiple_eigenvalue_slopes():
    """I + p B, B^2 = 5 I: slopes +-sqrt(5) at p = 0, never +-1."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), p=1.0)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u=(1+p)*u+2*p*v", "s*v=2*p*u+(1-p)*v")
    P = m.parametric(8, over=("p",))
    exact = np.sqrt(5.0)
    r = P.solve(p=0.0, left=True)
    for i in range(2):
        mode = P.track(r.values[i], r.vectors[:, i], p=0.0)
        slopes = np.sort(P.branch_slopes(mode, "p").real)
        assert np.allclose(slopes, [-exact, exact], atol=1e-10)
        try:
            v = P.sensitivity(mode, "p")
        except cn.errors.SpectralError:
            continue
        assert min(abs(v.real - exact), abs(v.real + exact)) < 1e-10
    # control: off the degeneracy every slope is one of +-sqrt(5)
    r = P.solve(p=1e-4, left=True)
    for i in range(2):
        mode = P.track(r.values[i], r.vectors[:, i], p=1e-4)
        v = P.sensitivity(mode, "p").real
        assert min(abs(v - exact), abs(v + exact)) < 1e-8


# ------------------------------------------------------------------ GL12
@pytest.mark.parametrize("gap", [1e-3, 1e-5, 1e-7])
@pytest.mark.parametrize("unit", [1.0, 1e-8, 1e8])
def test_gl12_guard_shift_keeps_the_nearest(gap, unit):
    from conatus.solvers.evp import solve_sparse
    values = unit * np.array([1.0, 1.0 + 1j * gap, 1.0 - 1j * gap, 2.0, 3.0, 4.0, 5.0])
    L, M = -np.diag(values), np.eye(values.size)
    for n_modes in (1, 2):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = solve_sparse(L, M, target=unit * 1.0, n_modes=n_modes)
        exact = values[np.argsort(np.abs(values - unit))[:n_modes]]
        assert np.min(np.abs(r.values - unit)) <= 1e-12 * unit
        assert np.sort(np.abs(r.values - unit)).max() <= np.sort(np.abs(exact - unit)).max() \
            * (1 + 1e-9) + 1e-12 * unit


# ------------------------------------------------------------------ SM1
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
    return (np.abs(c) < 1) & (np.abs(c.real) < 0.5)


def test_sm1_mirrored_layer_contour_sign():
    """U = -tanh y is U = tanh y under y -> -y: the same unstable c_i. With contour = 0.4 (a path
    below the critical point of the mirrored mode) the stable mirror -0.375i was returned; it is
    refused now, and contour = -0.4 gives the c of U = +tanh (control)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = _tg(+1, 0.4).least_stable(growth="imag", select=_adm, J=0.0, alpha=0.5).sigma
        assert ref.imag > 0.3
        good = _tg(-1, -0.4).least_stable(growth="imag", select=_adm, J=0.0, alpha=0.5).sigma
        assert abs(good.imag - ref.imag) < 1e-6
        try:
            bad = _tg(-1, 0.4).least_stable(growth="imag", select=_adm, J=0.0, alpha=0.5).sigma
        except cn.errors.SpectralError:
            return
    assert abs(bad.imag - ref.imag) < 1e-6, bad


# ------------------------------------------------------------------ SW1
def _heat_sym():
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dz(dz(u))")
    m.at("walls", u=0)
    return m


def test_sw1_drift_one_mode_finer_refused():
    """N -> N + 1 on a wall axis changes one parity class only: refused (heat N = 64, drift 65
    kept 15 modes wrong by up to 92 %)."""
    with pytest.raises(cn.errors.ResolutionError):
        _heat_sym().eigenvalues(32, drift=33, drift_tol=1e-6)


def test_sw1_control_drift_two_finer_all_kept_modes_right():
    """s_n = -(n pi / 2)^2: every kept mode within 1e-5 of the closed form at drift N + 2."""
    res = _heat_sym().eigenvalues(32, drift=34, drift_tol=1e-6)
    exact = -(np.arange(1, 80) * np.pi / 2) ** 2
    for v in res.values:
        assert np.min(np.abs(exact - v.real)) <= 1e-5 * abs(v) and abs(v.imag) <= 1e-8 * abs(v)


# ------------------------------------------------------------------ SW2
def _advdiff(Pe):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="advection-diffusion", Pe=Pe)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dz(dz(u)) + Pe*dz(u)")
    m.at("walls", u=0)
    return m


@pytest.mark.parametrize("Pe", [60.0, 80.0, 120.0])
def test_sw2_ill_conditioned_eigenvalue_warned(Pe):
    """s_0 = -Pe^2/4 - pi^2: at Pe >= 60 the computed value is off by 2e-6 .. 18 % with a backward
    residual of 1e-15; the condition estimate must say so."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _advdiff(Pe).eigenvalues(64)
    i = int(res.order()[0])
    err = abs(res.values[i] - (-Pe ** 2 / 4 - np.pi ** 2)) / (Pe ** 2 / 4 + np.pi ** 2)
    assert res.accuracy_note, err
    assert any(issubclass(w.category, cn.errors.CorrectnessWarning) for w in caught)


def test_sw2_control_well_conditioned_silent():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _advdiff(10.0).eigenvalues(64)
    i = int(res.order()[0])
    assert abs(res.values[i] - (-25.0 - np.pi ** 2)) <= 1e-9 * (25.0 + np.pi ** 2)
    assert not res.accuracy_note
    assert not any("ill-conditioned" in str(w.message) for w in caught)


# ------------------------------------------------------------------ SW7
def _well(w):
    z0, A = 0.0052, 10 / (w * np.sqrt(np.pi))
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="well")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(V=lambda z: 1 + A * np.exp(-((z - z0) / w) ** 2))
    m.equations("s*u = dz(dz(u)) + V*u")
    m.at("walls", u=0)
    return m


def test_sw7_narrow_coefficient_warned():
    """V = 1 + A exp(-((z - z0)/w)^2), w = 1e-3: top s = 25.80 by shooting, while the
    grid sees V = 1 and gives -1.467: the off-grid probe must warn."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _well(1e-3).eigenvalues(64)
    i = int(res.order()[0])
    if abs(res.values[i].real - 25.7977) > 1e-2:
        assert any(issubclass(w.category, cn.errors.UnderResolvedWarning) for w in caught)
        assert "not resolved" in res.unresolved_note


def test_sw7_control_resolved_coefficient():
    """w = 0.2: top s = 1 + 10.50421829 (shooting oracle of for the spike alone, plus the
    constant 1 of V here), no data warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _well(0.2).eigenvalues(64)
    i = int(res.order()[0])
    assert abs(res.values[i].real - 11.50421829) < 1e-7
    assert not any(issubclass(w.category, cn.errors.UnderResolvedWarning) for w in caught)


# ------------------------------------------------------------------ SM2
def _hartmann():
    ch = np.cosh(10.0)
    mh = cn.Model(cn.Box(y=cn.walls(-1, 1)), Re=5e5, alpha=1.5, Ha=10.0)
    mh.scalar("v")
    mh.given(U=lambda y: (ch - np.cosh(10 * y)) / (ch - 1))
    mh.eigenvalue("c", growth="imag")
    mh.define("L2(f) = dy(dy(f)) - alpha**2*f")
    mh.equations("(L2(L2(v)) - Ha**2*dy(dy(v)))/(1j*alpha*Re) - U*L2(v) + dy(dy(U))*v "
                 "+ c*L2(v) = 0")
    mh.at("walls", "v = 0", "dy(v) = 0")
    return mh


# Hartmann Orr-Sommerfeld, Ha = 10, Re = 5e5, alpha = 1.5: the unstable mode with 40 digits (tau method written
# apart in mpmath, N = 200 and 240 agree to 14 digits had 0.147264354 + 0.000014246i by collocation)
HARTMANN = 0.14726435406793 + 0.00001424594821j


@pytest.mark.parametrize("N", [64, 80, 96])
def test_sm2_drift_removing_the_unstable_mode_is_said(N):
    """The unstable mode is not converged to 1e-6 at these N (error 1e-3 to 1e-5, more than its rate 1.4e-5, so the
    sign computed for it is chance): the drift test removes it and returns the stable 0.9997 - 0.0004i, which must be
    said whichever sign came out."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r = _hartmann().eigenvalues(N, drift=3 * N // 2, drift_tol=1e-6)
    assert r.values[r.order()[0]].imag < 0
    assert r.set_aside_note
    assert any(issubclass(w.category, cn.errors.CorrectnessWarning) for w in caught)


def test_sm2_the_unstable_mode_is_found_once_resolved():
    r = _hartmann().eigenvalues(128, drift=192, drift_tol=1e-6)
    assert abs(r.values[r.order()[0]] - HARTMANN) < 2e-7
    assert not r.set_aside_note


# ------------------------------------------------------------------ F2, F3
def test_f2_parametric_on_polar_linearization_typed():
    lin = cn.problems.native.taylor_couette_evp(eta=0.5, mu=0, k=3.16, Re=68)
    with pytest.raises(cn.errors.UnsupportedError):
        lin.parametric((4, 24, 4), over=("Re",), k={"phi": 0, "z": 3.16})


def test_f3_negative_m_typed_and_keyerror_compatible():
    lin = cn.problems.native.taylor_couette_evp(eta=0.5, mu=0, k=3.16, Re=68)
    with pytest.raises(cn.errors.OptionError) as err:
        lin.eigenvalues((8, 24, 4), m=-3, kz=3.16)
    assert isinstance(err.value, KeyError) and "conjugate" in str(err.value)


# ------------------------------------------------------------------ F4
def test_f4_unstable_below_is_a_maximum():
    """s u = nu u'' + (q - nu q^2) u on (0, pi), u = 0 at the walls: top growth q - nu (1 + q^2),
    neutral nu(q) = q / (1 + q^2), unstable for nu below it. The critical viscosity is the
    maximum over q: nu_c = 1/2 at q = 1 (closed form); a minimum returned the edge of over."""
    import conatus.expert as X
    m = cn.Model(cn.Box(x=cn.walls(0, np.pi)), nu=1.0, q=1.0)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u - nu*dx(dx(u)) - (q - nu*q**2)*u = 0")
    m.at("walls", "u=0")
    P = m.parametric(16, over=("nu", "q"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = X.critical(P, "nu", bracket=(0.05, 2.0), over={"q": (0.2, 3.0)}, xtol=1e-9)
    assert c.value == pytest.approx(0.5, abs=1e-7)
    assert c.over["q"] == pytest.approx(1.0, abs=1e-3)


# ------------------------------------------------------------------ (r06): units of two unknowns with M
def _ossq(av, ae):
    """Orr-Sommerfeld-Squire (v, eta), Poiseuille, Re = 1e4, alpha = beta = 1, written for
    V = av v and E = ae eta: the same problem in other units."""
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="OSSq", Re=1e4, alpha=1.0, beta=1.0, k2=2.0)
    m.scalar("V")
    m.scalar("E")
    m.given(U=lambda y: 1 - y ** 2)
    m.eigenvalue("c", growth="imag")
    v, e = f"(V/{av!r})", f"(E/{ae!r})"
    m.equations(f"(dy(dy(dy(dy({v})))) - 2*k2*dy(dy({v})) + k2**2*{v})/(1j*alpha*Re) "
                f"- U*(dy(dy({v})) - k2*{v}) + dy(dy(U))*{v} + c*(dy(dy({v})) - k2*{v}) = 0",
                f"(dy(dy({e})) - k2*{e})/(1j*alpha*Re) - U*{e} + c*{e} = beta/alpha*dy(U)*{v}")
    m.at("walls", "V = 0", "dy(V) = 0")
    m.at("walls", E=0)
    return m


def test_7b_tail_test_and_conditioning_do_not_depend_on_the_units_of_the_unknowns():
    """ (r06): with V = 1e7 v or E = 1e-12 eta the rounding noise of v in a Squire mode
    (v = 0 exactly) counted as significant next to eta in the spectral-tail test, so the least
    stable mode (unit 1: c = 0.99292893 - 0.00727107i, not flagged) was flagged and order()[0]
    jumped, with a CorrectnessWarning; the SW2 condition estimate, without the column groups, gave
    kappa 2e25 at V = 1e-12 v. Both now work in the units of each unknown (D-scales): same leading
    mode, same number flagged, no CorrectnessWarning, for V, E in {1e-12, 1, 1e7}."""
    ref = None
    for av in (1e-12, 1.0, 1e7):
        for ae in (1e-12, 1.0, 1e7):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                r = _ossq(av, ae).eigenvalues(64)
            i = int(r.order()[0])
            got = (complex(r.values[i]), int(np.sum(r.spurious)))
            if ref is None:
                ref = got
                assert abs(ref[0] - (0.99292893 - 0.00727107j)) < 1e-7
            assert abs(got[0] - ref[0]) <= 1e-8 * abs(ref[0]), (av, ae, got, ref)
            assert got[1] == ref[1], (av, ae, got, ref)
            assert not r.spurious[i]
            assert not any(issubclass(w.category, cn.errors.CorrectnessWarning) for w in caught), \
                (av, ae, [str(w.message)[:120] for w in caught])


def test_gl3_cluster_of_neutral_modes_is_kept_by_the_drift_test():
    """Review 17/12 item 9: 6 neutral modes computed as rounding noise (1e-15) beside 40 damped
    modes -n^2. The local floor came from the 8 nearest finer eigenvalues, mostly the noise
    itself (floor 1e-18): every neutral mode failed the drift test on its own noise. The floor's
    neighbours are now taken above the rounding level: the 6 are kept, the damped ones too."""
    from conatus.solvers.evp import EVPResult, drift_filter
    rng = np.random.default_rng(1)
    phys = -np.arange(1, 41, dtype=float) ** 2

    def noise(k):
        return 1e-15 * (rng.standard_normal(k) + 1j * rng.standard_normal(k))

    lo = np.concatenate([noise(6), phys[:30]])
    hi = np.concatenate([noise(6), phys])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = drift_filter(EVPResult(lo, None, np.zeros(lo.size), "synthetic"),
                           EVPResult(hi, None, np.zeros(hi.size), "synthetic"), 1e-6)
    assert int((np.abs(out.values) < 1e-10).sum()) == 6
    assert out.values.size == lo.size
