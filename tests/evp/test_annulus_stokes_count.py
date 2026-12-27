"""Finite spectrum of the annulus and disk Stokes pencils: no infinite eigenvalue kept as finite.

An earlier annulus discretization returned values of modulus 1e11 beside the Stokes modes, eigenvalues
of the Jordan blocks at infinity (div u = 0 and the pressure). Oracle: a staircase deflation of the
infinite eigenvalues with NumPy/SciPy only (compress to the null spaces of M until M is regular), its
count and its extreme values; and the physics, Re s < 0 for every Stokes mode of a no-slip container.
"""
import numpy as np
import pytest
import scipy.linalg as sl

import conatus as cn
from conatus.solvers.evp import pencil_groups, solve_dense

EPS = np.finfo(float).eps


def _equilibrate(L, M):
    r = np.maximum(abs(L).max(1), abs(M).max(1))
    r[r == 0] = 1
    L, M = L / r[:, None], M / r[:, None]
    c = np.maximum(abs(L).max(0), abs(M).max(0))
    c[c == 0] = 1
    return L / c, M / c


def _deflated(L, M):
    """Finite eigenvalues of (L + s M) x = 0 by deflation of the null spaces of M."""
    L, M = _equilibrate(L, M)
    for _ in range(6):
        U, sv, _ = sl.svd(M)
        n = L.shape[0]
        r = int((sv > n * EPS * sv[0]).sum())
        if r == n:
            return sl.eigvals(-L, M)
        W, Q = U[:, r:], U[:, :r]
        _, sc, Vh = sl.svd(W.conj().T @ L)
        rc = int((sc > 10 * n * EPS * sc[0]).sum())
        assert rc == W.shape[1], "singular pencil"
        Z = Vh[rc:].conj().T
        L, M = _equilibrate(Q.conj().T @ L @ Z, Q.conj().T @ M @ Z)
    raise AssertionError("deflation did not end")


@pytest.mark.parametrize("geometry, N, groups", [
    ("annulus", (32, 32), slice(None)), ("annulus", (256, 32), slice(0, None, 16)),
    ("annulus", (256, 64), slice(113, 114)), ("disk", (32, 64), slice(0, None, 4))])
def test_finite_count_equals_the_deflated_one(geometry, N, groups):
    disk = geometry == "disk"
    m = cn.Model(cn.Disk(1.0) if disk else cn.Annulus(0.5, 1.5), nu=1e-3)
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
    m.at("wall" if disk else "walls", u=0)
    plan = m.simulate(N=N, scheme="RK222", dt=0.0625).plan
    for g in list(plan.groups)[groups]:
        gm = plan.matrices(g)
        res = solve_dense(gm.L, gm.M, label=gm.label, groups=pencil_groups(gm))
        ref = _deflated(gm.L.toarray(), gm.M.toarray())
        assert res.values.size == ref.size, gm.label
        assert res.values_ambiguous is None or not res.values_ambiguous.any(), gm.label
        assert np.abs(res.values).max() == pytest.approx(np.abs(ref).max(), rel=1e-6)
        assert res.values.real.max() == pytest.approx(ref.real.max(), rel=1e-6)
        assert res.values.real.max() < 0 and np.abs(res.values).max() < 1e4
