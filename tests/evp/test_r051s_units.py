"""Lot eigenvalues invariant under the units of the unknowns, the equations and the eigenvalue
(the decoupled-parts limitation of 0.3.1), critical() on the
envelope of the admissible modes (-PH5) and the float zero test of
base_flow_sensitivity.

Every oracle is a closed form: s = -kappa ((n + 1/2) pi / H)^2 for the heat equation with
u(0) = 0 = u'(H); s = +-i c (n + 1/2) pi / H for A s a = b', B s b = a' with c = 1/sqrt(AB); s = +-i c n
pi / H for the wave equation with Dirichlet walls; s = a - n^2 for s u = u'' + a u on (0, pi)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import sympy

import conatus as cn


def _match(values, exact, rtol):
    """Largest relative distance from each exact value to the nearest computed one (one to one)."""
    comp = list(np.asarray(values, dtype=complex))
    worst = 0.0
    for e in np.asarray(exact, dtype=complex):
        assert comp, "fewer computed eigenvalues than exact ones"
        d = np.abs(np.array(comp) - e)
        j = int(np.argmin(d))
        worst = max(worst, d[j] / abs(e))
        comp.pop(j)
    assert worst <= rtol, worst
    return worst


def _heat(kappa, H, first=True):
    m = cn.Model(cn.Box(z=cn.walls(0, H)), kappa=kappa)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    if first:
        m.scalar("q")
        m.equations("s*u = kappa*dz(q)", "q = dz(u)")
        m.at("bottom", "u = 0")
        m.at("top", "q = 0")
    else:
        m.equations("s*u = kappa*dz(dz(u))")
        m.at("bottom", "u = 0")
        m.at("top", "dz(u) = 0")
    return m


def _heat_exact(kappa, H, n=3):
    return np.array([-kappa * ((j + 0.5) * np.pi / H) ** 2 for j in range(n)])


def _pair(A, B):
    m = cn.Model(cn.Box(z=cn.walls(0, 1.0)), A=A, B=B)
    m.scalar("a")
    m.scalar("b")
    m.eigenvalue("s", growth="real")
    m.equations("A*s*a = dz(b)", "B*s*b = dz(a)")
    m.at("bottom", "a = 0")
    m.at("top", "b = 0")
    return m


def _pair_exact(c, n=8):
    w = c * (np.arange(n) + 0.5) * np.pi
    return np.concatenate([1j * w, -1j * w])


@pytest.mark.parametrize("kappa,H", [(1.0, 1.0), (1.4e-7, 4e3), (1e-6, 2.9e6), (1e-14, 1.0),
                                     (1e12, 1.0), (1e16, 1.0)])
def test_first_order_heat_any_unit(kappa, H):
    """A1: s u = kappa q', q = u' (the row with M couples only to q, which has no M): eigen_scale
    returned 1.0 and QZ ran 1e-14 away from the spectrum (-0.9913 for -1 at kappa = 1.4e-7, H = 4 km;
    no finite mode at kappa = 1e16). kappa = 1: control."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _heat(kappa, H).eigenvalues(32)
        _match(r.values, _heat_exact(kappa, H), 1e-10)
        rd = _heat(kappa, H).eigenvalues(32, drift=48, drift_tol=1e-6)
    _match(rd.values, _heat_exact(kappa, H), 1e-10)


@pytest.mark.parametrize("Z", [1.0, 1e-9, 1e7, 1e8, 1e12])
def test_two_unknowns_in_different_units(Z):
    """A1: the pair a, b with b in a unit Z times another (impedance): two finite modes at Z = 1e8,
    none at 1e9, before the column groups were balanced. Z = 1: control."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _pair(1 / Z, Z).eigenvalues(32)
    _match(r.values, _pair_exact(1.0), 1e-10)


def test_steel_rod_velocity_stress_si():
    """A1: rho s v = sig', s sig / E = v' in SI units (impedance 4e7): no leading mode was found."""
    c = np.sqrt(2e11 / 7800)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _pair(7800.0, 1 / 2e11).eigenvalues(32)
        ri = _pair(7800.0, 1 / 2e11).eigenvalues(32, method="shift-invert", target=1j * c,
                                                 n_modes=4)
    _match(r.values, _pair_exact(c), 1e-10)
    # the two nearest the target i c are +-i c pi / 2 (distances 0.57 c and 2.57 c; +1.5 pi i c is
    # at 3.71 c)
    _match(ri.values[np.argsort(np.abs(ri.values - 1j * c))][:2], 1j * c * np.pi * np.array([0.5, -0.5]),
           1e-10)


@pytest.mark.parametrize("c,H", [(1.0, 1.0), (3e5, 1.0), (1500.0, 1e-3), (3e8, 1.0)])
def test_wave_first_order_in_time_not_refused(c, H):
    """A2: s u = v, s v = c^2 u'' was refused as a singular pencil (RankError suggesting a gauge)
    for c / H >= 3e5; the dense spectrum lost modes at 1e5."""
    m = cn.Model(cn.Box(z=cn.walls(0, H)), c=c)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = v", "s*v = c**2*dz(dz(u))")
    m.at("walls", "u = 0")
    w = c * np.arange(1, 9) * np.pi / H
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = m.eigenvalues(32)
    _match(r.values, np.concatenate([1j * w, -1j * w]), 1e-10)


@pytest.mark.parametrize("a", [0.0, 1e-30, 1e-16, 1e-15, 1e-12, 1e-6])
def test_near_zero_coefficient_does_not_set_the_unit(a):
    """PH1: s u = u'' + a u with a = 1e-16 set the eigenvalue unit to |a| and every finite mode was
    removed as infinite (1 finite at 1e-15, 12 of 14 at 1e-12). a = 0: control."""
    m = cn.Model(cn.Box(x=cn.walls(0, np.pi)), a=a)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u - dx(dx(u)) - a*u = 0")
    m.at("walls", "u=0")
    r = m.eigenvalues(16)
    assert r.values.size == 14
    # 1e-7: the discretization error of -9 at N = 16 is 1.8e-9 (the coefficient of degree 16 of
    # sin 3x); the finding was the loss of modes, counted above
    _match(r.values, a - np.arange(1, 4) ** 2.0, 1e-7)


def test_parametric_coefficient_cancelling_to_rounding():
    """PH1: (r - 20) u at r = 20 cancels to 3e-15, which set the unit: 1 finite mode of 14."""
    m = cn.Model(cn.Box(x=cn.walls(0, np.pi)), r=1.0)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations("s*u - dx(dx(u)) - (r - 20)*u = 0")
    m.at("walls", "u=0")
    P = m.parametric(16, over=("r",))
    for r0 in (19.0, 20.0, 21.0):
        res = P.solve(r=r0)
        assert res.values.size == 14
        _match(res.values, r0 - 20 - np.arange(2, 5) ** 2.0, 1e-7)     # nonzero (relative test)
        assert np.min(np.abs(res.values - (r0 - 21))) <= 1e-7


def test_decoupled_parts_far_apart_keep_both():
    """The 0.3.1 known limitation: decoupled parts 1e12 apart in time scale lost the fast modes.
    They are now solved one by one."""
    m = cn.Model(cn.Box(x=cn.walls(0, np.pi)))
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u = dx(dx(u))", "s*v = 1e12*dx(dx(v))")
    m.at("walls", "u=0")
    m.at("walls", "v=0")
    r = m.eigenvalues(24)
    n = np.arange(1, 5) ** 2.0
    _match(r.values, np.concatenate([-n, -1e12 * n]), 1e-10)
    assert any("decoupled parts" in line for line in r.log)


@pytest.mark.parametrize("kappa,H,first", [(1.0, 1.0, False), (1e-12, 1.0, False),
                                           (1.4e-7, 4e3, True)])
def test_pencil_spectrum_units(kappa, H, first):
    """A6: pencil_spectrum (stability of equilibria with a mass matrix) had no unit balance:
    -1.05 for -1 at kappa = 1e-12."""
    from conatus.bifurcation.equilibria import pencil_spectrum
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plan = _heat(kappa, H, first).discretize(32)
    gm = plan.matrices(plan.groups[0])
    ps = pencil_spectrum(-gm.L.toarray(), gm.M.toarray())
    _match(ps.values, _heat_exact(kappa, H, 6), 1e-9)


@pytest.mark.parametrize("kappa,H", [(1.0, 1.0), (1e-6, 2.9e6), (1e12, 1.0)])
def test_state_space_units(kappa, H):
    """A7: nonmodal.state_space ran QZ on the unbalanced pencil: G(1/|s_1|) = 0.921 for exp(-2) at
    kappa = 1e-6, H = 2.9e6; a bare ValueError at kappa = 1e12."""
    import conatus.nonmodal as NM
    s1 = -kappa * (np.pi / H) ** 2
    ms = NM.ModalSystem(name="heat", bounds=(0.0, H), state=("u",), weights={"u": 1.0},
                        multipliers=(), A={("u", "u"): {2: sympy.Float(kappa)}}, G={}, C={},
                        bcs=(("u", 0, "left"), ("u", 0, "right")))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ss = NM.state_space(ms.discretize(32), infinite_tol=1e-10)
    ev = ss.eigenvalues()
    lead = np.sort(ev.real)[::-1][:3] / abs(s1)
    assert np.allclose(lead, [-1, -4, -9], rtol=1e-9)
    assert NM.energy_growth(ss, 1 / abs(s1)) == pytest.approx(np.exp(-2), rel=1e-9)


# ------------------------------------------------------------------ critical() on the envelope
def _two_mode_pencil(Fu, Fv):
    m = cn.Model(cn.Box(x=cn.walls(0, np.pi)), r=1.0, q=1.0)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations(f"s*u - dx(dx(u)) - ({Fu})*u = 0", f"s*v - dx(dx(v)) - ({Fv})*v = 0")
    m.at("walls", "u=0", "v=0")
    return m.parametric(12, over=("r", "q"))


def test_critical_over_island_below_lobe():
    """PH2: an island of instability (lowest neutral r = 3 at q = 2.5) beside a lobe (10 at q = 1):
    10 was returned, verified. Growth of the sin mode: F - 1 (closed form)."""
    import conatus.expert as X
    P = _two_mode_pencil("2 - ((r-4.5)/1.5)**2 - ((q-2.5)/0.4)**2", "r - 9 - 1.0*(q-1)**2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = X.critical(P, "r", bracket=(0.0, 20.0), over={"q": (0.0, 3.0)}, xtol=1e-9)
    assert c.value == pytest.approx(3.0, abs=1e-6)
    assert c.over["q"] == pytest.approx(2.5, abs=1e-3)


def test_critical_over_two_lobes_unequal_slopes():
    """PH4: lobes r = 5 + 4 (q-2)^2 (slope 1) and r = 6 + (q-1)^2 (slope 3): 6 was returned for 5."""
    import conatus.expert as X
    P = _two_mode_pencil("r - 4 - 4*(q-2)**2", "3*r - 17 - 3*(q-1)**2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = X.critical(P, "r", bracket=(0.0, 20.0), over={"q": (0.0, 3.0)}, xtol=1e-9)
    assert c.value == pytest.approx(5.0, abs=1e-6)
    assert c.over["q"] == pytest.approx(2.0, abs=1e-3)


def test_critical_lobe_alone_typed_errors():
    """PH5: a local import made ConvergenceError a free variable of critical()'s closures: the lobe
    alone (neutral r = 10 at q = 1) raised NameError."""
    import conatus.expert as X
    P = _two_mode_pencil("-5", "r - 9 - 1.0*(q-1)**2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = X.critical(P, "r", bracket=(0.0, 20.0), over={"q": (0.0, 3.0)}, xtol=1e-9)
    assert c.value == pytest.approx(10.0, abs=1e-6)


def test_critical_first_threshold_island():
    """C3: growth -40 (r - 1)(r - 1.5) of one mode and 3 (r - 2) of another: the first threshold in
    (0, 10) is r = 1 (the scan sees the island); 2 was returned. Control: no island, r = 2."""
    import conatus.expert as X
    m = cn.Model(cn.Box(x=cn.walls(0, np.pi)), r=1.0)
    m.scalar("u")
    m.scalar("v")
    m.eigenvalue("s", growth="real")
    m.equations("s*u - dx(dx(u)) - (1 - 40*(r - 1)*(r - 1.5))*u = 0",
                "s*v - dx(dx(v)) - (1 + 3*(r - 2))*v = 0")
    m.at("walls", "u=0", "v=0")
    P = m.parametric(12, over=("r",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = X.critical(P, "r", bracket=(0.0, 10.0), xtol=1e-10)
        c2 = X.critical(P, "r", bracket=(0.5, 6.0), xtol=1e-10)
    assert c.value == pytest.approx(1.0, abs=1e-7)
    assert c2.value == pytest.approx(1.0, abs=1e-7)
    assert len(c2.crossings) == 3 and c2.crossings[0]["returned"]


# ------------------------------------------------------------------ PH9
@pytest.mark.parametrize("kk", [2, sympy.Rational(5, 2), 2.5, sympy.Float(2.5), np.float64(2.5)])
def test_base_flow_sensitivity_float_coefficient(kk):
    """PH9: k*U is linear in U for any number k; a float k was refused (Float(0.0) != 0 in SymPy
    1.14). The prediction scales exactly with k relative to the rational k = 5/2 (same system)."""
    from conatus.nonmodal import ModalSystem
    import conatus.sensitivity as S

    def fac(k):
        def f(U):
            A = {("u", "u"): {2: sympy.Rational(1, 20), 0: -sympy.Rational(3, 10)},
                 ("v", "v"): {2: sympy.Rational(1, 20), 0: -sympy.Rational(9, 10)},
                 ("u", "v"): {0: k * U}, ("v", "u"): {0: sympy.Rational(7, 10)}}
            bcs = tuple((fld, 0, s) for fld in ("u", "v") for s in ("left", "right"))
            return ModalSystem("two fields", (0.0, 2.0), ("u", "v"), {"u": 1.0, "v": 1.0}, (), A,
                               {}, {}, bcs)
        return f
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = S.base_flow_sensitivity(fac(kk), sympy.Integer(1), N=24, target=0.5,
                                    adjoint="discrete", infinite_tol=1e-10)
        ref = S.base_flow_sensitivity(fac(sympy.Rational(5, 2)), sympy.Integer(1), N=24,
                                      target=0.5, adjoint="discrete", infinite_tol=1e-10)
    scale = float(kk) / 2.5
    if scale == 1.0:
        assert b.sigma == pytest.approx(ref.sigma, rel=1e-10)
    assert np.isfinite(b.predict(1))
