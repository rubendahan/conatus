"""Slice phase against a closed-form travelling wave (health map 09/12, row "Slices,
symmetry subspaces": untested).

u(x, t) = f(x - c t) with a band-limited profile f(x) = M + sum_n a_n cos(n k1 x + phi_n) on a
periodic interval of length L. With tau_l f(x) = f(x + l), u(t) = tau_{-c t} f, so the slice shift
is l(t) = l(0) - c t, and the default template (cos_1 of the first variable: X_hat has a real
positive first mode) gives l(0) = phi_1 / k1 (mod L) and the reduced state
X_hat(x) = M + a_1 cos(k1 x) + sum_{n >= 2} a_n cos(n k1 x + phi_n - n phi_1).
Every state is built from grid values through the solver's transform (``set_state``), never with
the translation operator under test. The mean M (0, 5, 1e6) does not enter the phase.
"""
import numpy as np
import pytest

from conatus.ecs import FourierOps, ks_solver
from conatus.slices import FirstFourierModeSlice

L = 22.0
K1 = 2 * np.pi / L
AMPS = [(0.7, 0.3), (0.4, -1.1), (0.2, 2.0)]          # (a_n, phi_n), n = 1, 2, 3


def _profile(M, shift_first=False):
    def f(X):
        out = M + 0 * X
        phi1 = AMPS[0][1]
        for n, (a, ph) in enumerate(AMPS, start=1):
            out = out + a * np.cos(n * K1 * X + (ph - n * phi1 if shift_first else ph))
        return out
    return f


def _state(solver, u, fn):
    solver.set_state({u: fn})
    return np.array(solver.X)


@pytest.mark.parametrize("M", [0.0, 5.0, 1e6])
@pytest.mark.parametrize("c", [0.37, -1.9])
def test_slice_phase_of_a_travelling_wave(M, c):
    s = ks_solver(L=L, N=32, dealias=1.5, scheme="RK443", timestep=0.01)
    u = s.system.variables[0]
    f = _profile(M)
    t = np.linspace(0.0, 3.2 * L / abs(c), 161)              # more than three laps, < pi per sample
    X = np.array([_state(s, u, lambda x, tt=tt: f(x - c * tt)) for tt in t])
    slc = FirstFourierModeSlice(FourierOps(s), border_tol=1e-8)
    ops = slc.ops
    st = slc.reduce_trajectory(t, X, v=lambda Y: -c * ops.ddx(Y))
    # rounding of the transform of a state of size max(1, |M|) (a mean of 1e6 leaves ~1e-10 in
    # the other coefficients, a phase error of that order relative to a_1)
    tol = 1e-12 * max(1.0, abs(M))
    # l(0) = phi_1 / k1 modulo L
    d0 = (st.ell[0] - AMPS[0][1] / K1) / L
    assert abs(d0 - round(d0)) < tol
    # unwrapped shift: l(t) - l(0) = -c t over several laps
    assert np.abs((st.ell - st.ell[0]) - (-c * t)).max() < tol * L
    # phase velocity from the in-slice velocity, every sample
    assert np.abs(st.ell_dot + c).max() < 1e-12 * abs(c)
    # the reduced states are the closed-form X_hat (one state for the whole wave)
    Xh = _state(s, u, _profile(M, shift_first=True))
    scale = np.abs(Xh).max()
    assert np.abs(st.X_hat - Xh).max() < 1e-12 * scale
    assert max(abs(slc.slice_condition(x)) for x in st.X_hat) < 1e-13
    assert len(st.border_hits) == 0


def test_default_template_is_the_first_cosine_from_the_transform():
    """The default template (no index typed in the slice code) is the coefficient vector of
    cos(k1 (x - a)) of the first variable, as the solver's transform gives it."""
    s = ks_solver(L=L, N=32, dealias=1.5, scheme="RK443", timestep=0.01)
    u = s.system.variables[0]
    slc = FirstFourierModeSlice(FourierOps(s), border_tol=1e-8)
    p = _state(s, u, lambda x: np.cos(K1 * x))
    assert np.abs(slc.p - p / np.linalg.norm(p)).max() < 1e-15
