"""Lot r052h2 (0.5.2): review r052h_adv 1a-1c. res.mode(i) gives the same normalised mode at every
resolution when |q| has several maxima of equal height (ties decided by position, not rounding)
and along a periodic axis where |q| is constant (phase at the start of the period).

Oracles are closed forms: the heat modes sin(n pi (z + 1) / 2) (Dirichlet) and cos(n pi (z + 1) / 2)
(Neumann), whose leftmost maximum is +1; the travelling wave exp(i k x) cos(pi z / 2) of
s T + V dx T = lap T. For Orr-Sommerfeld (no closed form) the modes at N = 80..128 are compared
with N = 160: their difference is the eigenvector error (1e-14..1e-6), never a sign flip.
"""
import numpy as np
import pytest

import conatus as cn

#: resolutions where the eigenvector of every mode below is accurate to better than PEAK_TIE_REL
#: (at N = 16 the n = 4 mode is accurate to about 1e-6 only: its maxima differ by more than the
#: tie tolerance there, the documented limit)
NS = (24, 25, 32, 40, 64)


def _heat_mode(N, n, bc):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T = dz(dz(T))")
    if bc == "dirichlet":
        m.at("walls", T=0)
    else:
        m.at("walls", "dz(T) = 0")
    r = m.eigenvalues(N=N)
    return r.mode(int(np.argmin(np.abs(r.values + (n * np.pi / 2) ** 2))))


@pytest.mark.parametrize("bc,n", [("dirichlet", 2), ("dirichlet", 3), ("dirichlet", 4),
                                  ("neumann", 1), ("neumann", 2), ("neumann", 3)])
def test_heat_modes_with_equal_maxima_are_the_closed_form_at_every_n(bc, n):
    """1a: Dirichlet n = 3, 4 and Neumann n = 2 flipped sign across N in {16, ..., 64} (signs
    '+--+' vs '-++-'): the phase followed which of the equal maxima won by rounding. Now the
    leftmost maximum is real positive: the mode is the closed form at every N (to its
    discretization error, below 1e-7 from N = 24)."""
    z = np.linspace(-1, 1, 301)
    exact = (np.sin if bc == "dirichlet" else np.cos)(n * np.pi * (z + 1) / 2)
    for N in NS:
        v = np.asarray(_heat_mode(N, n, bc).at("T", z=z)).ravel()
        assert np.abs(v - exact).max() < 1e-7, (N, np.abs(v - exact).max())


def test_heat_mode_tie_does_not_follow_a_perturbation_of_the_eigenvector():
    """1a (A5): the n = 2 Dirichlet mode with its eigenvector perturbed at 1e-11 flipped sign 4 times
    out of 8. A perturbation below PEAK_TIE_REL never decides the tie."""
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T = dz(dz(T))")
    m.at("walls", T=0)
    r = m.eigenvalues(N=32)
    i = int(np.argmin(np.abs(r.values + np.pi ** 2)))
    base = r.vectors[:, i].copy()
    rng = np.random.default_rng(0)
    for _ in range(8):
        r.vectors[:, i] = base + 1e-11 * np.abs(base).max() * rng.standard_normal(base.size)
        v = np.asarray(r.mode(i).at("T", z=np.array([-0.5, 0.5]))).ravel()
        assert abs(v[0] - 1) < 1e-8 and abs(v[1] + 1) < 1e-8, v


@pytest.mark.parametrize("Re,Ns", [(1e4, (80, 96, 112, 128, 160)), (2e4, (120, 140, 160, 200))])
def test_orr_sommerfeld_odd_modes_do_not_flip_sign_across_n(Re, Ns):
    """1a: Poiseuille Re 1e4, the odd modes flipped sign in 28 of 90 comparisons (N 80..128 vs
    160), 16 of 75 at Re 2e4. Every mode with Im c > -0.15 found at every N agrees with the
    finest N to 1e-5 (its eigenvector error), and no comparison is a sign flip. (Further down the
    spectrum, c = 0.8147 - 0.1838i at Re 2e4, the eigenvector error reaches 2e-6, above the tie
    tolerance: the documented limit.)"""
    yp = np.linspace(-0.95, 0.95, 39)
    m = cn.problems.native.orr_sommerfeld(Re=Re, alpha=1.0, flow="poiseuille")
    res = {N: m.eigenvalues(N=N) for N in Ns}
    ref = res[Ns[-1]]
    cand = [i for i in np.argsort(-ref.values.imag)
            if ref.values[i].imag > -0.15 and abs(ref.values[i]) < 2][:16]
    compared = 0
    for i in cand:
        c = ref.values[i]
        vref = np.asarray(ref.mode(int(i)).at("v", y=yp)).ravel()
        for N in Ns[:-1]:
            r = res[N]
            j = int(np.argmin(np.abs(r.values - c)))
            if abs(r.values[j] - c) > 1e-7 * max(1, abs(c)):
                continue
            v = np.asarray(r.mode(j).at("v", y=yp)).ravel()
            assert np.abs(v - vref).max() < 1e-5, (Re, c, N, np.abs(v - vref).max())
            compared += 1
    assert compared >= 20


def _adv_mode(Nx, Nz, cplx, sign=1):
    per = cn.periodic(2 * np.pi, complex=True) if cplx else cn.periodic(2 * np.pi)
    m = cn.Model(cn.Box(x=per, z=cn.walls(-1, 1)), name="adv", V=1.0)
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T + V*dx(T) = dx(dx(T)) + dz(dz(T))")
    m.at("walls", T=0)
    r = m.eigenvalues(N={"x": Nx, "z": Nz}, k=1)
    target = -(1 + np.pi ** 2 / 4) - sign * 1j          # T = exp(i sign x) cos(pi z / 2)
    i = int(np.argmin(np.abs(r.values - target)))
    assert abs(r.values[i] - target) < 1e-10
    return r.mode(i)


@pytest.mark.parametrize("cplx,sign", [(False, 1), (False, -1), (True, 1)])
@pytest.mark.parametrize("Nx,Nz", [(8, 24), (8, 25), (8, 32), (16, 40), (12, 33)])
def test_travelling_wave_phase_is_set_at_the_start_of_the_period(Nx, Nz, cplx, sign):
    """1b, 1c: s T + dx T = lap T, T = exp(+-i x) cos(pi z / 2). |T| does not depend on x; on a real
    Fourier axis the phase of T(0, 0) spread over 2.04 rad across N (Newton stopped anywhere on a
    flat |T|), on a complex one it was set 1 or 2 grid points from x = 0 (0.65 rad). Now the phase
    is that of x = 0: the normalised mode is the closed form."""
    md = _adv_mode(Nx, Nz, cplx, sign)
    x = np.asarray(md.coordinate("x"))
    z = np.array([-0.5, 0.0, 0.3])
    T = np.asarray(md.at("T", z=z)).reshape(x.size, z.size)
    exact = np.exp(1j * sign * x)[:, None] * np.cos(np.pi * z / 2)[None, :]
    assert np.abs(T - exact).max() < 1e-9, np.abs(T - exact).max()
