"""Lot r052h2 (0.5.2): review r052h_adv 4a. An ambiguous root (removed by the split, value kept in
``ambiguous_values``) must not widen the rounding band of the bifurcation test functions: the band
is that of the settled roots (as in 0.5.1); an ambiguous root enters the factors with its own band.

Oracle: the Hopf normal form a' = p a - b - a r^2, b' = a + p b - b r^2 has its Hopf point at p = 0
(eigenvalues p +- i); the spectator z' = -z with mass 1/K (eigenvalue -K) does not move it.
"""
import warnings

import numpy as np
import pytest

from conatus.bifurcation import continue_equilibria
from conatus.bifurcation.system import DynamicalSystem
from conatus.expert import ContinuationSettings


def _hopf_with_spectator(K, c, mass=True):
    n = 3

    def G(q, p):
        a, b, z = q
        r2 = a * a + b * b
        return c * np.array([p["p"] * a - b - a * r2, a + p["p"] * b - b * r2,
                             -(1.0 if mass else K) * z])

    def J(q, p):
        a, b, _ = q
        pp = p["p"]
        return c * np.array([[pp - 3 * a * a - b * b, -1 - 2 * a * b, 0.0],
                             [1 - 2 * a * b, pp - a * a - 3 * b * b, 0.0],
                             [0.0, 0.0, -(1.0 if mass else K)]])

    def Gp(q, p, name, order=1):
        return c * np.array([q[0], q[1], 0.0]) if order == 1 else np.zeros(n)

    def B(q, u, v, p):
        a, b = q[0], q[1]
        g = np.zeros(n, dtype=np.result_type(u, v, float))
        g[0] = -(6 * a * u[0] * v[0] + 2 * a * u[1] * v[1] + 2 * b * (u[0] * v[1] + u[1] * v[0]))
        g[1] = -(6 * b * u[1] * v[1] + 2 * b * u[0] * v[0] + 2 * a * (u[0] * v[1] + u[1] * v[0]))
        return c * g

    def C(q, u, v, w, p):
        g = np.zeros(n, dtype=np.result_type(u, v, w, float))
        g[0] = -(6 * u[0] * v[0] * w[0] + 2 * (u[0] * v[1] * w[1] + u[1] * v[0] * w[1]
                                               + u[1] * v[1] * w[0]))
        g[1] = -(6 * u[1] * v[1] * w[1] + 2 * (u[1] * v[0] * w[0] + u[0] * v[1] * w[0]
                                               + u[0] * v[0] * w[1]))
        return c * g

    M = np.diag([1.0, 1.0, 1.0 / K if mass else 1.0])
    return DynamicalSystem(n, params={"p": -0.5}, origin="hopf+spectator", G=G, J=J, Gp=Gp,
                           JF_dir=None, B=B, C=C, M=M)


@pytest.mark.parametrize("c", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("K", [1e12, 1e16])
def test_hopf_found_beside_a_small_mass_spectator(K, c):
    """4a: M = diag(1, 1, 1e-16): the spectator -1e16 was in ambiguous_values, the band
    10 n eps max|λ| became 66.6, the Hopf factor 2p = +-0.04 stayed inside it, and no Hopf point
    was found at any time unit (0.5.1 found it). K = 1e12: the spectator is settled (control)."""
    ds = _hopf_with_spectator(K, c)
    cfg = ContinuationSettings(ds=0.05, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv = continue_equilibria(ds, np.zeros(3), "p", cfg, marginal_tol=1e-9 * c,
                                 bounds=(-0.5, 1.5), direction=1.0)
    hopf = [e for e in cv.events if e.kind == "hopf" and e.converged]
    assert len(hopf) == 1, [(e.kind, e.converged, e.point.z[-1]) for e in cv.events]
    assert abs(hopf[0].point.z[-1]) <= 1e-8
    if K == 1e16:
        assert any(len(p.data.get("eigenvalues_ambiguous", ())) for p in cv.points)
