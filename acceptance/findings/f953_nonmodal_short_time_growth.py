"""F953 (hunts 6F F1 and 6H PH6 of 0.5.0): transient growth at short times was the work of the tau rows.
energy_growth / max_growth used the tau generator, whose numerical range lies far in the right half
plane: the heat equation u_t = 0.05 u'' (u = 0 at y = +-1) gave max_growth on (0, 1) = 1.62, 4.43,
8.77, 14.6 at N = 16, 32, 48, 64; plane Couette Re = 15, kz = 1.56 and plane Poiseuille Re = 20,
kz = 5 gave up to 14.6 and 30.7, growing with N. Oracles (independent of conatus): the heat
equation G(t) = exp(-2 nu (pi/2)^2 t) <= 1; the energy method, dE/dt <= (max|U'| - 2 (kz^2 +
pi^2/4)/Re) E < 0 for Poiseuille Re = 20, kz = 5 (G <= 1 for every t), and Couette Re = 15 lies
below the energy-stability Reynolds number (G <= 1). Control: windows starting at t >= 1 (the
tau generator already gave them right).
"""
from _acceptance import check, passed, start
start(953, "short-time transient growth obeys the energy method")
import numpy as np  # noqa: E402
import sympy  # noqa: E402
from conatus.nonmodal import (ModalSystem, Y, energy_growth, max_growth,  # noqa: E402
                              parallel_shear_flow, state_space)

nu = 0.05
heat = ModalSystem("heat", (-1.0, 1.0), ("u",), {"u": 1.0}, (), {("u", "u"): {2: sympy.Float(nu)}},
                   {}, {}, (("u", 0, "left"), ("u", 0, "right")))
for N in (16, 32, 48, 64):
    ss = state_space(heat.discretize(N))
    g, t = max_growth(ss, (0.0, 1.0), xtol=1e-12)
    check(abs(g - 1) < 1e-12, f"heat N={N}: max_growth on (0, 1) = {g:.6g} at t = {t:.2e} (exact 1 at t = 0)")
    for tt in (1e-6, 1e-4, 1e-2, 1.0):
        ex = np.exp(-2 * nu * (np.pi / 2) ** 2 * tt)
        check(abs(energy_growth(ss, tt) / ex - 1) < 1e-9,
              f"heat N={N}: G({tt:g}) = {energy_growth(ss, tt):.12g}, exact {ex:.12g}")
for U, kz, Re in ((Y, 1.56, 15.0), (1 - Y ** 2, 5.0, 20.0)):
    for N in (16, 32, 64, 96):
        ss = state_space(parallel_shear_flow(U, kx=0.0, kz=kz, Re=Re, walls="no-slip").discretize(N))
        g, t = max_growth(ss, (0.0, 10.0), xtol=1e-12)
        check(abs(g - 1) < 1e-12, f"U={U} kz={kz} Re={Re} N={N}: max_growth on (0, 10) = {g:.6g} at {t:.2e}")
        check(energy_growth(ss, 1e-5) <= 1 + 1e-12, f"U={U} N={N}: G(1e-5) = {energy_growth(ss, 1e-5)}")
# control: the classical window (Poiseuille Re = 1000, kz = 2.044, t in (50, 110)) is unchanged
g48, _ = max_growth(state_space(parallel_shear_flow(1 - Y ** 2, kx=0.0, kz=2.044, Re=1000.0,
                                                    walls="no-slip").discretize(48)), (50, 110), xtol=1e-6)
check(abs(g48 - 196) <= 0.5, f"control: Poiseuille Re = 1000 G_max = {g48:.4f} (196, Reddy & Henningson 1993)")
passed("heat equation exact at every t; energy-stable shear flows never grow, N = 16..96")
