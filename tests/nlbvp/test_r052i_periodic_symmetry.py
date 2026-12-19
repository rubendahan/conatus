"""Lot (review r051q2_adv C3): the translation symmetry of a periodic NLBVP is decided from
the operator, not from the symbolic presence of an x-dependent coefficient field.

Swift-Hohenberg + w u with w = eps cos x and no phase condition: at eps = 0 (a field declared on x
whose data are zero) the problem is exactly translation invariant, but the field's presence
suppressed the phase-condition requirement and Newton "converged" at the guess's arbitrary phase
(0.3; equilibrated singular ratio 5e-12 above its threshold 7e-14). Now the residual is compared
with the coefficient's variation along x removed, F(u; w) against F(u; mean_x w), for a smooth
test state: a coefficient whose effect is below the rounding of the equation's terms (eps = 0,
1e-15) leaves the problem invariant and the phase condition is required. (A one-point shift of
u, the first version, compared two roundings of the derivatives and judged w = 0 not invariant.)

Oracle: A_ODD (odd-subspace Chebyshev solve of the gallery example, independent discretization),
and the residual of the returned state computed with NumPy FFTs.
"""
import numpy as np
import pytest

from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, ProblemError, RealFourier, diff
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition

A_ODD = 0.365243301464940


def _pinned(N, eps, phase):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [RealFourier(x, N, (0, 2 * np.pi), dealias=2)])
    u, w = Field("u", D), Field("w", D)

    def opl(f):
        return f + diff(diff(f, x), x)
    pb = NLBVP([u])
    pb.add_equation((Parameter("r", 0.1) * u - opl(opl(u)) - u * u * u + w * u, 0))
    ph = PhaseCondition(u, x, kind="sin1") if phase else None
    s = PeriodicNewtonSolver(pb, tol=1e-12, damping=1.0, max_iterations=30, phase=ph,
                             ncc={w: lambda X: eps * np.cos(X)})
    return s, u, x


def _numpy_residual(sol, eps):
    g = np.asarray(sol.grid("u")).ravel().real
    n = g.size
    k = np.fft.rfftfreq(n, 1.0 / n)
    L = np.fft.irfft((1 - k ** 2) ** 2 * np.fft.rfft(g), n)
    X = 2 * np.pi * np.arange(n) / n
    return float(np.abs(0.1 * g - L - g ** 3 + eps * np.cos(X) * g).max())


@pytest.mark.parametrize("N", [32, 256])
@pytest.mark.parametrize("eps", [0.0, 1e-15])
def test_inert_coefficient_requires_the_phase_condition(N, eps):
    with pytest.raises(ProblemError, match="leave the operator unchanged"):
        _pinned(N, eps, phase=False)


@pytest.mark.parametrize("eps", [0.0, 1e-15])
def test_inert_coefficient_with_phase_condition_solves(eps):
    s, u, x = _pinned(32, eps, phase=True)
    assert "x" in [c.name for c in s.invariant]
    sol = s.solve({u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X + 0.3)})
    assert sol.converged
    assert abs(sol.harmonic("u", x, 1) - A_ODD) < 1e-11
    assert abs(sol.coeffs["u"][3]) < 1e-14                   # the phase is fixed (pure cosine)
    assert _numpy_residual(sol, eps) < 1e-11


@pytest.mark.parametrize("eps", [1e-1, 1e-2])
def test_real_coefficient_still_pins_the_phase(eps):
    """Control: a coefficient that breaks the symmetry needs no phase condition (as before)."""
    s, u, x = _pinned(32, eps, phase=False)
    assert s.invariant == []
    sol = s.solve({u: lambda X: 0.7 * np.sqrt(0.4 / 3) * np.cos(X + 0.3)})
    assert sol.converged and _numpy_residual(sol, eps) < 1e-11
