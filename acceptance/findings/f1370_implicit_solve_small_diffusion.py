"""F1370: implicit solves lost digits when the diffusion per time step is small.

The solver eliminated the wall conditions apart from the other equations. The block left can be
nearly singular although the whole system is well conditioned: at small nu dt, or with a variable
viscosity. Heat with nu = 1e-5 and dt = 1e-5 drifted from its closed form, and a Stokes flow whose
momentum equation is divided by a viscosity from 1e-4 to 5e-9 grew instead of decaying. No message.
Fix: such a system is eliminated whole, with row pivoting. Oracles: exp(-nu pi^2 t / 4); the
kinetic energy of an unforced viscous flow cannot grow.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1370, "implicit solves keep their digits at a small diffusion per step")
import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
nu, dt, steps = 1e-5, 1e-5, 2000
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=nu)
m.scalar("q")
m.equations("dt(q) - nu*lap(q) = 0")
m.at("walls", q=0)
s = m.simulate((8, 32), scheme="RK222", dt=dt)
s.initial(q=lambda x, z: np.cos(np.pi * z / 2))
q0 = np.array(s.grid("q"))
s.run(steps=steps)
drift = float(np.max(np.abs(np.array(s.grid("q")) - q0 * np.exp(-nu * np.pi**2 / 4 * steps * dt))))
check(drift < 1e-10, f"heat, nu dt = 1e-10: error {drift:.1e} after {steps} steps")

a = 5.0                                                   # viscosity 1e-4 exp(-a (z + 1))
m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / 5), z=cn.walls(-1, 1)))
m.velocity("u")
m.pressure("p")
m.given(r=lambda z: 1e4 * np.exp(a * (z + 1)), h=lambda z: 0 * z - a)
m.equations("r*dt(u) - lap(u) - h*dz(u) + r*grad(p) = 0", "div(u) = 0")
m.at("walls", u=0)
s = m.simulate((8, 32), scheme="RK222", dt=1e-4)
# stream function (1 - z^2)^2 sin(5 x): no slip, divergence 0
s.initial(u=lambda x, z: (4 * z * (1 - z**2) * np.sin(5 * x), 5 * (1 - z**2)**2 * np.cos(5 * x)))
E0 = float(np.sum(np.array(s.grid("u"))**2))
s.run(steps=steps)
gain = float(np.sum(np.array(s.grid("u"))**2)) / E0
check(gain < 1.0 + 1e-6, f"Stokes flow with a variable viscosity: energy times {gain:.3g} after {steps} steps")
passed(f"heat error {drift:.1e}; energy of the Stokes flow times {gain:.6f}")
