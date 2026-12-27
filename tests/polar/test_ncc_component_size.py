"""A component of a tensor coefficient that is zero to the rounding of the whole coefficient is not
judged; every other component is judged against its own size.

Before: each spin component of grad(U0) had its Chebyshev tail measured against its own largest
coefficient. At solid-body rotation (Taylor-Couette mu = 1: U0 = A r e_phi, the component u_r / r of
grad(U0) is zero) and on the Rayleigh line (mu = eta^2: V' + V / r = 2 A = 0) the component held
only the rounding of the others (1e-14), read as a tail of order 1, and both routes refused the
problem ("NCC grad(U0)[0, 0]: not resolved"). Near those lines (mu = eta^2 + 1e-7, mu = 1 - 1e-6 at
N = 48) the small but nonzero component is still judged against its own size, as before.

A first version judged every component against the size of the whole coefficient: a Galilean offset
c0 e_z (c0 >= 1e4) then hid an unresolved layer in u_phi (pipe scalar advection, accepted with
eigenvalues wrong by 6e-4; review p53_adv B1). The control below keeps that case refused.

Oracle: an independent Chebyshev collocation of the same linear problem (primitive variables,
u = 0 on both cylinders; NumPy only, written for this test).
"""
import numpy as np
import pytest
import scipy.linalg as sla

from conatus import problems as P
from conatus.discretize import discretize
from conatus.discretize import ultraspherical as us
from conatus.discretize.compiler import DiscretizationError
from conatus.solvers import eigenvalues


def _cheb(N):
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(N + 1))
    return D - np.diag(D.sum(axis=1)), x


def _tc_oracle(N, Re, eta, mu, m, k):
    """Eigenvalues s of exp(i m phi + i k z + s t) about V = A r + B / r (gap 1, inner speed 1)."""
    ri, ro = eta / (1 - eta), 1 / (1 - eta)
    A_ = (mu - eta ** 2) / (1 - eta ** 2) / ri
    B_ = ri * (1 - mu) / (1 - eta ** 2)
    D, x = _cheb(N)
    r = ri + (x + 1) / 2 * (ro - ri)
    D = D * 2 / (ro - ri)
    n = N + 1
    I, Z = np.eye(n), np.zeros((n, n))
    R1, R2 = np.diag(1 / r), np.diag(1 / r ** 2)
    V = A_ * r + B_ / r
    Vr = np.diag(V / r)
    Lap = D @ D + R1 @ D - m * m * R2 - k * k * I
    nu = 1 / Re
    Am = np.block([
        [-1j * m * Vr + nu * (Lap - R2), 2 * Vr - 2j * m * nu * R2, Z, -D],
        [-np.diag(2 * A_ + 0 * r) + 2j * m * nu * R2, -1j * m * Vr + nu * (Lap - R2), Z, -1j * m * R1],
        [Z, Z, -1j * m * Vr + nu * Lap, -1j * k * I],
        [D + R1, 1j * m * R1, 1j * k * I, Z]]).astype(complex)
    Bm = np.block([[I, Z, Z, Z], [Z, I, Z, Z], [Z, Z, I, Z], [Z, Z, Z, Z]]).astype(complex)
    for blk in range(3):
        for i in (blk * n, blk * n + n - 1):
            Am[i, :], Bm[i, :] = 0, 0
            Am[i, i] = 1
    s = sla.eigvals(Am, Bm)
    s = s[np.isfinite(s) & (np.abs(s) < 1e6)]
    return s[np.argsort(-s.real)]


CASES = [(0.5, 1.0, 0, 3.16, 24), (0.7, 1.0, 1, 3.0, 24), (0.5, 0.25, 0, 3.16, 24),
         (0.5, 1.0, 2, 2.0, 48)]


@pytest.mark.parametrize("eta, mu, m, k, N", CASES)
def test_taylor_couette_solid_body_and_rayleigh_line_solved(eta, mu, m, k, N):
    """Expert route: the four least stable eigenvalues equal the oracle's (each, or its
    conjugate: the frequency sign of the oracle's Fourier convention) to 1e-8."""
    Re = 100.0
    r = P.taylor_couette_evp(N=N, Re=Re, eta=eta, mu=mu, m=m, k=k)
    plan = discretize(r.problem, ncc=r.ncc)
    res = eigenvalues(plan, plan.group(m, k))
    top = res.values[res.order()[:4]]
    ref = _tc_oracle(40, Re, eta, mu, m, k)
    for s in top:
        d = min(np.min(np.abs(ref - s)), np.min(np.abs(ref - np.conj(s))))
        assert d < 1e-8 * max(1.0, abs(s)), (s, d)


def test_taylor_couette_solid_body_native_route():
    """Native route at mu = 1 (it was refused on the same component)."""
    lin = P.native.taylor_couette_evp(eta=0.5, mu=1.0, k=3.16, Re=100.0)
    res = lin.eigenvalues((4, 24, 4), m=0, kz=3.16)
    ref = _tc_oracle(40, 100.0, 0.5, 1.0, 0, 3.16)
    for s in res.values[res.order()[:4]]:
        assert min(np.min(np.abs(ref - s)), np.min(np.abs(ref - np.conj(s)))) < 1e-8


def test_under_resolved_coefficient_still_refused():
    """Control: a coefficient that N does not resolve is still refused (mu = 0, the B / r part,
    at N = 6)."""
    r = P.taylor_couette_evp(N=6, Re=100.0, eta=0.5, mu=0.0, m=0, k=3.16)
    with pytest.raises(DiscretizationError, match="not resolved"):
        plan = discretize(r.problem, ncc=r.ncc)
        eigenvalues(plan, plan.group(0, 3.16))


@pytest.mark.parametrize("mu", [0.2500001, 0.999999])
def test_near_the_lines_refused_or_right(mu):
    """Near the Rayleigh line and solid-body rotation the small component is judged against its
    own size: its tail is the rounding of the others (1e-8 .. 1e-7 of it at N = 48), so it may be
    refused; when it is accepted, the eigenvalues are the oracle's. Never accepted and wrong."""
    r = P.taylor_couette_evp(N=48, Re=100.0, eta=0.5, mu=mu, m=0, k=3.16)
    try:
        plan = discretize(r.problem, ncc=r.ncc)
        res = eigenvalues(plan, plan.group(0, 3.16))
    except DiscretizationError as e:
        assert "not resolved" in str(e)
        return
    ref = _tc_oracle(40, 100.0, 0.5, mu, 0, 3.16)
    for s in res.values[res.order()[:4]]:
        assert min(np.min(np.abs(ref - s)), np.min(np.abs(ref - np.conj(s)))) < 1e-8 * max(1.0, abs(s))


def test_component_at_rounding_of_the_coefficient_not_judged():
    """Unit: noise 1e-14 in a component of a coefficient of size 2 is below its rounding level
    (component_rounding) and passes as rounding; the same series as a component of a coefficient
    of size 1e-12 is judged on its own and refused; a slow series is refused whatever the size."""
    noise = 1e-14 * np.cos(np.arange(24) * 1.7)
    zero = us.component_rounding(2.0)
    assert np.abs(noise).max() <= zero
    _a, rep = us._ncc_coeffs(noise, "c[0, 0]", None, mean_free=False, floor=zero)
    assert rep.resolved
    assert not np.abs(noise).max() <= us.component_rounding(1e-12)
    with pytest.raises(DiscretizationError):
        us._ncc_coeffs(noise, "c[0, 0]", None, mean_free=False)
    slow = 0.5 * 0.9 ** np.arange(16)
    assert not np.abs(slow).max() <= us.component_rounding(1e6)


def _pipe_layer(c0, amp, Nr, delta=0.03):
    """Pipe scalar advection-diffusion, W = c0 e_z + V(r) e_phi with a tanh layer in V."""
    import conatus as cn
    m = cn.Model(cn.Pipe(1.0, 2 * np.pi), name="pipe_layer", kappa=1e-2)
    m.scalar("u")
    m.eigenvalue("s", growth="real")

    def W(phi, r, z):
        z0 = 0 * (phi + r + z)
        V = amp * r * (1 + np.tanh((r - 0.5) / delta)) / 2
        return np.stack(np.broadcast_arrays(V + z0, z0, c0 + z0))
    m.given("W", W, rank=1)
    m.equations("s*u + W@grad(u) = kappa*lap(u)")
    m.at("wall", u=0)
    return m.eigenvalues(N=(8, Nr, 4), m=1, kz=1.0)


@pytest.mark.parametrize("Nr", [24, 48, 64])
@pytest.mark.parametrize("c0", [0.0, 1e4, 1e6, 1e8])
def test_offset_in_one_component_does_not_hide_a_layer_in_another(c0, Nr):
    """Review p53_adv B1: the e_phi component V has a tanh layer (width 0.03) that Nr <= 64 does
    not resolve (its own tail 8e-5 .. 8e-3; the converged spectrum needs Nr = 256). A constant
    c0 in the e_z component must not excuse it: refused at every c0, as at c0 = 0."""
    with pytest.raises(DiscretizationError, match="not resolved"):
        _pipe_layer(c0, 1.0, Nr)


def _pipe_lap(c, Nr):
    """Pipe, coefficient lap(W) with W = c (1 - r^2) e_z + r (1 + tanh((r - 1/2)/0.03))/2 e_phi:
    lap(W) = -4c e_z + Q(r) e_phi, Q a layer that Nr <= 96 does not resolve."""
    import conatus as cn
    m = cn.Model(cn.Pipe(1.0, 2 * np.pi), name="pipe_lap", kappa=1e-2)
    m.scalar("u")
    m.eigenvalue("s", growth="real")

    def W(phi, r, z):
        z0 = 0 * (phi + r + z)
        return np.stack(np.broadcast_arrays(r * (1 + np.tanh((r - 0.5) / 0.03)) / 2 + z0, z0,
                                            c * (1 - r * r) + z0))
    m.given("W", W, rank=1)
    m.equations("s*u + lap(W)@grad(u) = kappa*lap(u)")
    m.at("wall", u=0)
    return m.eigenvalues(N=(8, Nr, 4), m=1, kz=1.0)


@pytest.mark.parametrize("Nr", [32, 64, 96])
@pytest.mark.parametrize("c", [0.0, 1e6, 1e8])
def test_offset_under_a_derivative_does_not_hide_a_layer(c, Nr):
    """Review p53_adv B3: a floor of NCC_ROUNDING eps size n^(2k) (k derivatives) put the e_phi
    layer of lap(W) under the rounding of the e_z part -4c and excused it (c = 1e8 accepted at
    Nr 32 with eigenvalues wrong by 7.7). The layer is judged on its own: refused at every c."""
    with pytest.raises(DiscretizationError, match="not resolved"):
        _pipe_lap(c, Nr)

