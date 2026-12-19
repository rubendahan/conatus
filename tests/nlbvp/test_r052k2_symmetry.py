"""Lot r052k2 (review r052i_adv 2a, 2b): the translation symmetry of a periodic NLBVP and a phase
fixed only weakly by its coefficients.

2a. Swift-Hohenberg + (w^2 + v^2 - 1) u with w = cos x, v = sin x (identically zero), or
    0.01 (w^2 + v^2) u with w = 2 cos x, v = 2 sin x (= 0.04 u): the operator is translation
    invariant although w and v vary.'s test, F(u; w) against F(u; mean_x w), took them for a
    real dependence, no phase condition was demanded, and Newton "converged" at the guess's phase
    (-0.300 from 0.3, -1.100 from 1.1; 0.5.1 the same). Now the test is equivariance, F(u; T_a w)
    against F(u; w) for whole fine-grid shifts T_a: the phase condition is demanded.
2b. w = eps sin x, 1e-11 <= eps <= 1e-6: the symmetry is broken, but eps sin x cos(x + phi) has
    no mode-1 part, so the phase is pinned at order eps^2 only, and Newton "converged" at the
    guess's phase. Now the converged state is refused when the equilibrated Jacobian is nearly
    singular (below sqrt(eps)) along the shift, with the fix (a phase condition).

Oracles: A_ODD (odd-subspace Chebyshev solve of the gallery rolls, r = 0.1); for 0.04 u, the same
problem written with r = 0.14 and no coefficient; for eps = 1e-3 the pinned phase +-pi/2.
"""
import numpy as np
import pytest

from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, ProblemError, RealFourier, diff
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition

A_ODD = 0.365243301464940
AMP = 0.7 * np.sqrt(0.4 / 3)


def _opl(f, *cs):
    out = f
    for c in cs:
        out = out + diff(diff(f, c), c)
    return out


def _sh(coef, ncc, phase, N=32, r=0.1, tol=1e-11):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, N, (0, 2 * np.pi), dealias=2)])
    u = Field("u", D)
    fields = {n: Field(n, D) for n in ncc}
    pb = NLBVP([u])
    eq = Parameter("r", r) * u - _opl(_opl(u, x), x) - u * u * u
    if coef is not None:
        eq = eq + coef(u, fields)
    pb.add_equation((eq, 0))
    ph = PhaseCondition(u, x, kind="sin1") if phase else None
    s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=60, phase=ph,
                             ncc={fields[n]: f for n, f in ncc.items()})
    return s, u, x


def _phase(sol):
    c = np.asarray(sol.coeffs["u"]).ravel()
    return float(np.arctan2(-c[3], c[2])), float(np.hypot(c[2], c[3]))


S1 = (lambda u, f: (f["w"] * f["w"] + f["v"] * f["v"] - 1) * u,
      {"w": lambda X: np.cos(X), "v": lambda X: np.sin(X)})
S1B = (lambda u, f: 0.01 * (f["w"] * f["w"] + f["v"] * f["v"]) * u,
       {"w": lambda X: 2 * np.cos(X), "v": lambda X: 2 * np.sin(X)})


@pytest.mark.parametrize("N", [32, 256])
@pytest.mark.parametrize("case", [S1, S1B], ids=["w2v2m1", "w2v2"])
def test_invariant_combination_requires_the_phase_condition(case, N):
    with pytest.raises(ProblemError, match="leave the operator unchanged"):
        _sh(*case, phase=False, N=N)


def test_invariant_combination_with_phase_condition_solves():
    s, u, x = _sh(*S1, phase=True)
    sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)})
    ph, amp = _phase(sol)
    assert sol.converged and abs(amp - A_ODD) < 1e-11 and abs(ph) < 1e-12, sol.explain()
    s, u, x = _sh(*S1B, phase=True)
    ref_s, ru, _ = _sh(None, {}, phase=True, r=0.14)                 # 0.04 u written as r = 0.14
    sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)})
    ref = ref_s.solve({ru: lambda X: AMP * np.cos(X + 0.3)})
    assert sol.converged and abs(_phase(sol)[1] - _phase(ref)[1]) < 1e-11 and abs(_phase(sol)[0]) < 1e-12


@pytest.mark.parametrize("eps", [1e-11, 1e-9, 1e-8, 1e-6, 1e-5])
@pytest.mark.parametrize("ph0", [0.3, 1.1])
def test_weakly_pinned_phase_is_refused(eps, ph0):
    s, u, x = _sh(lambda u, f: f["w"] * u, {"w": lambda X: eps * np.sin(X)}, phase=False)
    assert s.invariant == []                                       # the symmetry is broken ...
    with pytest.raises(ProblemError, match="fixed only weakly"):  # ... but too weakly to fix the phase
        s.solve({u: lambda X: AMP * np.cos(X + ph0)}, require_convergence=False)


@pytest.mark.parametrize("eps", [1e-11, 1e-6])
def test_weakly_pinned_with_phase_condition_solves(eps):
    s, u, x = _sh(lambda u, f: f["w"] * u, {"w": lambda X: eps * np.sin(X)}, phase=True)
    sol = s.solve({u: lambda X: AMP * np.cos(X + 0.3)})
    ph, amp = _phase(sol)
    assert sol.converged and abs(ph) < 1e-12 and abs(amp - A_ODD) < 10 * eps + 1e-11


@pytest.mark.parametrize("ph0", [0.3, 1.1])
def test_strong_coefficient_pins_the_phase(ph0):
    """Control: w = 1e-3 sin x pins the phase at +-pi/2 (order eps^2 = 1e-6, well above sqrt(eps))."""
    s, u, x = _sh(lambda u, f: f["w"] * u, {"w": lambda X: 1e-3 * np.sin(X)}, phase=False)
    sol = s.solve({u: lambda X: AMP * np.cos(X + ph0)})
    ph, _ = _phase(sol)
    assert sol.converged and abs(abs(ph) - np.pi / 2) < 1e-8, (ph, sol.explain())


@pytest.mark.parametrize("decl", ["xy", "y"])
def test_two_dimensional_coefficient_along_y(decl):
    """Control (review 2c): w = 0.3 cos y is invariant along x (phase needed there), not along y."""
    cs = CartesianCoordinates("x", "y")
    x, y = cs.coords
    D = Domain(cs, [RealFourier(x, 16, (0, 2 * np.pi), dealias=2), RealFourier(y, 16, (0, 2 * np.pi), dealias=2)])
    Dw = D if decl == "xy" else Domain(cs, [D.basis(y)])
    u, w = Field("u", D), Field("w", Dw)
    pb = NLBVP([u])
    pb.add_equation((Parameter("r", 0.1) * u - _opl(_opl(u, x, y), x, y) - u * u * u + w * u, 0))
    with pytest.raises(ProblemError, match="invariant under translations along x"):
        PeriodicNewtonSolver(pb, tol=1e-10, damping=1.0, max_iterations=30, ncc={w: lambda X, Y: 0.3 * np.cos(Y) + 0 * X})
    s = PeriodicNewtonSolver(pb, tol=1e-10, damping=1.0, max_iterations=30, phase=PhaseCondition(u, x, kind="sin1"),
                             ncc={w: lambda X, Y: 0.3 * np.cos(Y) + 0 * X})
    assert [c.name for c in s.invariant] == ["x"]
    sol = s.solve({u: lambda X, Y: AMP * np.cos(X) * (1 + 0.2 * np.cos(Y))})
    assert sol.converged
