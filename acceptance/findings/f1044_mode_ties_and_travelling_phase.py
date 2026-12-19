"""F1044 (r052h2, review r052h_adv 1a-1c): the 0.5.2 candidate promised that two resolutions give the
same normalised res.mode(i) to the accuracy of the eigenvector, but (a) modes with several maxima of
equal height flipped sign across N (heat s T = T'', Dirichlet n = 3: signs '+--+' vs '-++-'; odd
Orr-Sommerfeld modes), the tie decided by rounding (PEAK_TIE_REL = 1e-12); (b) a travelling wave
exp(i x) cos(pi z / 2) on a real Fourier axis took an arbitrary phase (spread 2.04 rad over N).
Fix: ties within 1e-6 decided by position (leftmost maximum); along a periodic axis where |q| is
constant the phase is set at the start of the period.
Oracle: the closed forms sin(n pi (z + 1) / 2), n = 3, 4 (leftmost maximum +1) and exp(i x) cos(pi z / 2).
"""
import numpy as np
from _acceptance import check, passed, start

start(1044, "res.mode(i): equal maxima and travelling waves give one mode at every N")
import conatus as cn  # noqa: E402

z = np.linspace(-1, 1, 201)
for n in (3, 4):
    for N in (24, 25, 32, 40, 64):
        m = cn.Model(cn.Box(z=cn.walls(-1, 1)), name="heat")
        m.scalar("T")
        m.eigenvalue("s", growth="real")
        m.equations("s*T = dz(dz(T))")
        m.at("walls", T=0)
        r = m.eigenvalues(N=N)
        md = r.mode(int(np.argmin(np.abs(r.values + (n * np.pi / 2) ** 2))))
        err = np.abs(np.asarray(md.at("T", z=z)).ravel() - np.sin(n * np.pi * (z + 1) / 2)).max()
        check(err < 1e-7, f"heat n = {n}, N = {N}: max |T - sin(n pi (z + 1) / 2)| = {err:.1e}")
for Nx, Nz in ((8, 24), (8, 25), (8, 32), (16, 40)):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), name="adv", V=1.0)
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T + V*dx(T) = dx(dx(T)) + dz(dz(T))")
    m.at("walls", T=0)
    r = m.eigenvalues(N={"x": Nx, "z": Nz}, k=1)
    md = r.mode(int(np.argmin(np.abs(r.values + (1 + np.pi ** 2 / 4) + 1j))))
    x = np.asarray(md.coordinate("x"))
    T = np.asarray(md.at("T", z=np.array([0.0]))).reshape(x.size)
    err = np.abs(T - np.exp(1j * x)).max()
    check(err < 1e-9, f"travelling wave (Nx, Nz) = ({Nx}, {Nz}): T(0, 0) = {T[np.argmin(np.abs(x))]:.6f}, "
                      f"max |T - exp(i x)| at z = 0: {err:.1e}")
passed()
