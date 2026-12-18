"""Compound intervals with a coefficient that jumps at an interface.

``dx(k*dx(u)) = 0`` with ``k = 1 | K`` on ``cn.walls(-1, 0, 1)`` gave ``u(0) = 1/2`` (continuity of
``dx(u)``) instead of ``K/(K+1)`` (continuity of the flux ``k*dx(u)``), with a zero residual and no
warning, on LBVP, IVP and EVP alike. Oracles are closed forms: piecewise linear (second order),
piecewise quartic (fourth order, a small dense solve of the exact polynomial pieces), and the
first eigenfunction of the two-material heat equation with ``K = 4`` (``cos s = -2/3``).
Also: ``explain()`` of a solution whose plan holds a compound, mapped-metric or NLBVP NCC report
raised AttributeError (no ``tail``); one protocol ``floor_tails()`` now serves every report."""
import numpy as np
import pytest

import conatus as cn
from conatus.errors import BoundaryConditionError

K = 10.0


def _step(lo, hi):
    return lambda x: np.where(x < 0, lo, hi)


def _flux(text, d):
    """The flux k*d (factors in either order) is stated continuous."""
    return f"flux k*{d} continuous" in text or f"flux {d}*k continuous" in text


def _poisson(k, eq="dx(k*dx(u)) = 0", N=(24, 24), left=0.0, right=1.0):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="jump")
    m.scalar("u")
    m.given(k=k)
    m.equations(eq)
    m.at("x=-1", u=left)
    m.at("x=1", u=right)
    return m, m.solve(N)


def test_flux_continuity_piecewise_linear():
    """u = (x + 1) K/(K + 1) for x < 0, K/(K + 1) + x/(K + 1) for x > 0 (rounding level)."""
    for Kv in (1.0, 10.0, 1e3):
        m, sol = _poisson(_step(1.0, Kv))
        X, U = sol.coordinate("x"), sol.grid("u")
        exact = np.where(X < 0, (X + 1) * Kv / (Kv + 1), Kv / (Kv + 1) + X / (Kv + 1))
        assert np.max(abs(U - exact)) < 1e-12, Kv
        assert sol.max_residual < 1e-12


def test_explain_states_the_interface_rule_and_does_not_raise():
    m, sol = _poisson(_step(1.0, K))
    txt = sol.explain()                       # AttributeError '_CompoundNCCReport'... before
    assert "interface conditions" in txt and "k" in txt
    summary = m.explain(N=(24, 24))
    assert _flux(summary, "dx(u)") and "u continuous" in summary
    full = m.explain(N=(24, 24), full=True)
    assert "divergence form" in full and "k = 1 below, 10 above" in full


def test_swapping_the_pieces_mirrors_the_solution():
    _, a = _poisson(_step(1.0, K), N=(20, 28))
    _, b = _poisson(_step(K, 1.0), N=(28, 20), left=1.0, right=0.0)
    Xa, Ua = a.coordinate("x"), a.grid("u")
    Xb, Ub = b.coordinate("x"), b.grid("u")
    ia, ib = np.argsort(Xa), np.argsort(-Xb)
    assert np.max(abs(Xa[ia] + Xb[ib])) < 1e-14
    assert np.max(abs(Ua[ia] - Ub[ib])) < 1e-12


def test_continuous_coefficient_keeps_the_plain_rule():
    """Smooth and kinked (continuous) k: conditions unchanged (u, dx(u) continuous), and the
    kinked closed form u = 1/2 + sign(x) ln(1 + |x|) / (2 ln 2) is reached."""
    for k in (lambda x: 1 + x**2 / 2, lambda x: 1 + np.abs(x)):
        m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="smooth")
        m.scalar("u")
        m.given(k=k)
        m.equations("dx(k*dx(u)) = 0")
        m.at("x=-1", u=0)
        m.at("x=1", u=1)
        c = m.compile((24, 24))
        conds = [t.condition for t in c.taus if t.boundary.startswith("interface")]
        assert conds == ["u continuous", "dx(u) continuous"]
        assert not any("Interface" in n for n in c.notes)
    sol = m.solve((24, 24))
    X = sol.coordinate("x")
    exact = 0.5 + np.sign(X) * np.log1p(np.abs(X)) / (2 * np.log(2))
    assert np.max(abs(sol.grid("u") - exact)) < 1e-12


def test_jump_in_a_lower_order_coefficient_keeps_the_plain_rule():
    """u'' + c u' = 0, c = 0 | 2: u' continuous (strong form, unambiguous):
    u = A (x + 1) below, A + A (1 - exp(-2x))/2 above, A = 1/(1 + (1 - e^-2)/2)."""
    m, sol = _poisson(_step(0.0, 2.0), eq="dx(dx(u)) + k*dx(u) = 0")
    A = 1 / (1 + (1 - np.exp(-2)) / 2)
    X = sol.coordinate("x")
    exact = np.where(X < 0, A * (X + 1), A + A * (1 - np.exp(-2 * X)) / 2)
    assert np.max(abs(sol.grid("u") - exact)) < 1e-12


def test_fourth_order_beam_with_a_stiffness_jump():
    """dx(dx(k dx(dx(u)))) = 1, clamped at both ends, k = 1 | K: M = k u'' = x^2/2 + A x + B,
    u = P/k + c1 x + c0 per piece with P = x^4/24 + A x^3/6 + B x^2/2."""
    Kv = 5.0
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="beam")
    m.scalar("u")
    m.given(k=_step(1.0, Kv))
    m.equations("dx(dx(k*dx(dx(u)))) = 1")
    for b in ("x=-1", "x=1"):
        m.at(b, u=0)
        m.at(b, "dx(u) = 0")
    sol = m.solve((24, 24))

    def P(x, A, B):
        return x**4 / 24 + A * x**3 / 6 + B * x**2 / 2

    def dP(x, A, B):
        return x**3 / 6 + A * x**2 / 2 + B * x

    rows, rhs = [], []                       # unknowns A, B, c0, c1 (P linear in A, B)
    for x, k, fn in ((-1.0, 1.0, P), (-1.0, 1.0, dP), (1.0, Kv, P), (1.0, Kv, dP)):
        base = fn(x, 0, 0) / k
        a, b = (fn(x, 1, 0) / k - base), (fn(x, 0, 1) / k - base)
        rows.append([a, b, 1.0 if fn is P else 0.0, x if fn is P else 1.0])
        rhs.append(-base)
    A, B, c0, c1 = np.linalg.solve(np.array(rows), np.array(rhs))
    X = sol.coordinate("x")
    exact = np.where(X < 0, P(X, A, B), P(X, A, B) / Kv) + c1 * X + c0
    assert np.max(abs(sol.grid("u") - exact)) < 1e-12
    txt = m.explain(N=(24, 24))
    assert _flux(txt, "dx(dx(u))") and "dx(u) continuous" in txt


# two-material heat equation, K = 4: phi = sin(s (x + 1)) below, 2 cos(s/2) sin(s (1 - x)/2) above,
# with flux continuity cos s = -2/3; also s = 2 pi n (see the docs page)
S1 = np.arccos(-2 / 3)


def _phi(x):
    return np.where(x < 0, np.sin(S1 * (x + 1)), 2 * np.cos(S1 / 2) * np.sin(S1 * (1 - x) / 2))


def test_heat_equation_decays_as_the_first_two_material_mode():
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="two-material heat")
    m.scalar("u")
    m.given(k=_step(1.0, 4.0))
    m.equations("dt(u) - dx(k*dx(u)) = 0")
    m.at("x=-1", u=0)
    m.at("x=1", u=0)
    sim = m.simulate(N=(24, 24), scheme="RK443", dt=2e-3)
    sim.initial(u=_phi)
    sim.run(until=0.2)
    X = sim.coordinate("x")
    err = np.max(abs(sim.grid("u") - np.exp(-S1**2 * sim.t) * _phi(X)))
    assert err < 1e-8, err


def test_eigenvalues_of_the_two_material_rod():
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="two-material modes")
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(k=_step(1.0, 4.0))
    m.equations("s*u - dx(k*dx(u)) = 0")
    m.at("x=-1", u=0)
    m.at("x=1", u=0)
    ev = np.sort(np.real(m.eigenvalues(N=(32, 32)).values))[::-1]
    exact = -np.array([S1, 2 * np.pi - S1, 2 * np.pi, 2 * np.pi + S1]) ** 2
    assert np.max(abs(ev[:4] - exact) / abs(exact)) < 1e-10


@pytest.mark.parametrize("eq, words", [
    ("k*dx(dx(u)) + dx(k)*dx(u) = 0", "outside a divergence form"),
    ("k*dx(dx(u)) = 1", "not in divergence form"),
    ("dt(u) - k*dx(dx(u)) = 0", "not in divergence form"),
])
def test_forms_without_a_sound_interface_rule_are_refused(eq, words):
    m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="refused")
    m.scalar("u")
    m.given(k=_step(1.0, K))
    m.equations(eq)
    m.at("x=-1", u=0)
    m.at("x=1", u=1)
    with pytest.raises(BoundaryConditionError, match=words) as e:
        m.compile((16, 16))
    assert "k" in str(e.value) and "x = 0" in str(e.value)


# ---- explain() of every NCC report class (protocol floor_tails) -------------------------------

def test_explain_with_a_mapped_metric_report():
    from conatus.expert import LBVP, CartesianCoordinates, Domain, Field, diff, discretize, interp
    from conatus.ir.maps import MappedChebyshev, RationalMap
    cs = CartesianCoordinates("y")
    y = cs["y"]
    D = Domain(cs, [MappedChebyshev(y, 32, RationalMap(2.0), dealias=1)])
    u, F = Field("u", D), Field("F", D)
    pb = LBVP([u])
    pb.add_equation((-diff(diff(u, y), y) + u, F))
    pb.add_bc((interp(u, y, 0.0), 1.0), interp(u, y, np.inf))
    sol = discretize(pb).solve({F: lambda Y: 0 * Y})
    assert "LBVP solution" in sol.explain()   # AttributeError '_MetricReport' ... 'tail' before


def test_explain_of_a_newton_solution_on_a_compound_interval():
    from conatus.expert import NewtonSolver
    m = cn.Model(cn.Box(x=cn.walls(0, 0.5, 1)), name="Bratu-like")
    m.scalar("u")
    m.given(a=lambda x: 1 + x)
    m.equations("dx(dx(u)) + a*u*u = 0")
    m.at("x=0", u=0)
    m.at("x=1", u=1)
    c = m.compile((16, 16), dealias=2)
    nw = NewtonSolver(c.problem, tol=1e-12, max_iterations=30, ncc=c.ncc)
    sol = nw.solve({c.fields["u"]: lambda x: x})
    assert "Newton on NLBVP" in sol.explain()


def test_every_ncc_report_class_has_the_protocol():
    from conatus.discretize import compiler, families, terrain_plan, ultraspherical
    from conatus.discretize.jacobi_family import _JacobiNCCReport
    for cls in (ultraspherical.NCCReport, families._PolyNCCReport, families._CompoundNCCReport,
                compiler._MetricReport, terrain_plan.NCCRecord, _JacobiNCCReport):
        assert hasattr(cls, "floor_tails") or cls is _JacobiNCCReport, cls
    rep = ultraspherical.NCCReport("a", 4, 8, 1e-9, 0.0, None)
    assert families._CompoundNCCReport([rep, rep]).floor_tails() == [(1e-9, "a")] * 2
    assert compiler._MetricReport(rep, "expanded").floor_tails() == [(1e-9, "a")]
    assert _JacobiNCCReport(rep, "Legendre").floor_tails() == [(1e-9, "a")]
    assert families._PolyNCCReport("V", 2, 40, "Hermite").floor_tails() == []
