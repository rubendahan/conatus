"""Lot r052h3: a complex factor of the Hopf test taken for a real one beside a stiff spectator.

Since r052h2 the Hopf test functions take their rounding band from the settled eigenvalues, and a
stiff spectator removed as ambiguous (here -1e8 beside the slow -1e-10, a ratio above 1/(n eps))
enters with its own band. The factor λ_Hopf + λ_slow = (1e-5 p - 1e-10) + i was then counted as
real, because "real" meant |Im f| <= 1e-8 of the largest factor, 1e-8 x 1e8 = 1. Its real part
goes through 0 at p = 1e-5, and the Hopf point at p = 0 was located there (F821, blame job 173803:
"converged at p = 1.000e-05, factor -4.07e-24 -> 3.50e-18"). Oracle: the closed form, eigenvalues
e (eps p +- i), the Hopf point at p = 0.
"""
import warnings

import numpy as np
import pytest

import conatus.expert as C
from conatus.bifurcation import continue_equilibria
from conatus.bifurcation.driver import Factors, _crossing_index
from conatus.bifurcation.equilibria import _pair_factors


def _hopf_system(eps, e, sig):
    ys = [f"y{k}" for k in range(len(sig))]

    def rhs(X, P):
        a = eps * P["p"]
        x, w = X["x"], X["w"]
        r2 = x * x + w * w
        return [e * (a * x - w - x * r2), e * (x + a * w - w * r2)] + \
            [e * s * X[y] for s, y in zip(sig, ys, strict=True)]
    return C.ir_system(C.ode_problem(["x", "w"] + ys, {"p": -0.3}, rhs), ["p"])


@pytest.mark.parametrize("e", [1.0, 1e-12])
@pytest.mark.parametrize("sig", [(-1e8, -1e-10), (-1e8, 0.0), (-1e8,)])
def test_hopf_beside_stiff_and_slow_spectators_is_at_p0(e, sig):
    """F821's failing case and its neighbours: one converged Hopf point, at p = 0 within 1e-6,
    crossing factor of opposite signs, omega = 1 in the time unit."""
    eps = 1e-5
    ds = _hopf_system(eps, e, list(sig))
    cfg = C.ContinuationSettings(ds=0.07, ds_min=1e-9, ds_max=0.07, tolerance=1e-10, max_points=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = continue_equilibria(ds, np.zeros(ds.n), "p", cfg, marginal_tol=abs(e) * eps * 1e-9,
                                 bounds=(-0.3, 0.3))
    good = [v for v in cv.events_of("hopf") if v.converged]
    assert len(good) == 1, [(v.kind, float(v.point.z[-1]), v.converged, v.reason) for v in cv.events]
    ev = good[0]
    f0, f1 = ev.data["crossing_factor"]
    assert abs(float(ev.point.z[-1])) <= 1e-6 and f0 * f1 <= 0, (ev.point.z[-1], f0, f1)
    assert abs(ev.data["omega"] / e - 1) <= 1e-6


def test_bt_normal_form_beside_a_stiff_spectator_has_no_zero_hopf():
    """F928 (b) at K = 1e8: with the imaginary level 1e-8 x 1e8 the Hopf pair +-0.12i of the
    fold-Hopf test counted as real, and the sign change of det J at the Bogdanov-Takens point was
    converged as a zero-Hopf event at b = 0.0075 (first version of this lot)."""
    import math

    from conatus.bifurcation import continue_codim2, ir_system, ode_problem
    from conatus.continuation import ContinuationSettings

    def rhs(q, p):
        x, u, v, w = (q[k] for k in "xuvw")
        return [u, p["a"] + p["b"] * u + x ** 2 + x * u, -v, -1e8 * w]
    ds = ir_system(ode_problem(list("xuvw"), {"a": -.04, "b": -.24}, rhs), ["a", "b"])
    cfg = ContinuationSettings(ds=.02, ds_min=1e-9, ds_max=.05, tolerance=1e-11, max_points=40,
                               dp_fd=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = continue_codim2(ds, np.array([-0.3, 0., 0., 0.]), "hopf", ("a", "b"), cfg,
                             par={"a": -0.09, "b": 0.3}, omega=math.sqrt(0.6), direction=-1.0,
                             bounds={"b": (-.2, .5)})
    assert not [e for e in cv.events_of("zh") if e.converged]


def test_complex_factor_beside_a_stiff_ambiguous_root_is_not_real():
    """_crossing_index: the factor λ_Hopf + λ_slow, Im = 1, whose real part changes sign, is not a
    crossing; the real factor 2 Re λ_Hopf is, with the stiff root -1e8 among the factors."""
    def factors(p):
        h = 1e-5 * p
        ev = np.array([h + 1j, h - 1j, -1e-10, -1e8 + 0j])
        band = np.array([7e-15, 7e-15, 7e-15, 9e-7])
        return _pair_factors(ev, band, 7e-15)
    fa, fb = factors(-1e-6), factors(2e-5)         # 2 Re λ: -2e-11 -> 4e-10; λ + slow: Re -1e-10 -> 1e-10
    ij = _crossing_index(fa, fb)
    assert ij is not None
    assert abs(np.asarray(fa.values)[ij[0]].imag) == 0 and np.asarray(fa.values)[ij[0]].real < 0
    # without a per-factor tolerance the former rule (1e-8 of the largest factor) is kept
    plain = Factors(np.asarray(fa.values), fa.zero)
    assert plain.imag_tol is None
