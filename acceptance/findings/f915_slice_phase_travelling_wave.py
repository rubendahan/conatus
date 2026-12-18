"""F915 (health map: slices untested): the first-Fourier-mode slice gives the phase
of a closed-form travelling wave.

u(x, t) = f(x - c t), f(x) = M + sum_n a_n cos(n k1 x + phi_n): the slice shift is
l(t) = phi_1 / k1 - c t (unwrapped over several laps), the phase velocity is -c, and the reduced
state is f with phi_1 removed. States are built from grid values by the solver's transform.
"""
import numpy as np
from _acceptance import check, passed, start

start(915, "slice phase and reduced state of a travelling wave against the closed form")
from conatus.ecs import FourierOps, ks_solver  # noqa: E402
from conatus.slices import FirstFourierModeSlice  # noqa: E402

L = 22.0
K1 = 2 * np.pi / L
AMPS = [(0.7, 0.3), (0.4, -1.1), (0.2, 2.0)]


def prof(M, reduced=False):
    def f(x):
        out = M + 0 * x
        for n, (a, ph) in enumerate(AMPS, start=1):
            out = out + a * np.cos(n * K1 * x + (ph - n * AMPS[0][1] if reduced else ph))
        return out
    return f


s = ks_solver(L=L, N=32, dealias=1.5, scheme="RK443", timestep=0.01)
u = s.system.variables[0]


def state(fn):
    s.set_state({u: fn})
    return np.array(s.X)


for M in (0.0, 1e6):
    for c in (0.37, -1.9):
        t = np.linspace(0.0, 3.2 * L / abs(c), 161)
        X = np.array([state(lambda x, tt=tt, c=c, M=M: prof(M)(x - c * tt)) for tt in t])
        slc = FirstFourierModeSlice(FourierOps(s), border_tol=1e-8)
        st = slc.reduce_trajectory(t, X, v=lambda Y, c=c, slc=slc: -c * slc.ops.ddx(Y))
        tol = 1e-12 * max(1.0, M)
        d0 = (st.ell[0] - AMPS[0][1] / K1) / L
        check(abs(d0 - round(d0)) < tol, f"M={M:g} c={c}: l(0) off by {d0 - round(d0):.2e} L")
        err = np.abs((st.ell - st.ell[0]) + c * t).max()
        check(err < tol * L, f"M={M:g} c={c}: shift error {err:.2e}")
        check(np.abs(st.ell_dot + c).max() < 1e-12 * abs(c), f"M={M:g} c={c}: phase velocity")
        Xh = state(prof(M, reduced=True))
        e = np.abs(st.X_hat - Xh).max() / np.abs(Xh).max()
        check(e < 1e-12, f"M={M:g} c={c}: reduced state differs by {e:.2e}")
passed("l(t) = phi_1/k1 - c t over 3.2 laps, phase velocity -c, reduced state closed form")
