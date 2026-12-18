"""F818 (max(1, |x|) floors in manifolds): connection Newton, fixed-step
trajectories and the end-sphere crossing decide in the units of their own quantities.

Oracles: (1) projection exp((q - q*)/q*) - 1 has the root q*; Newton from 2 q* with xtol = 1e-10
must return q* to 1e-10 relative for q* = 1e-8, 1, 1e8 (0.5.0 stopped at |Δq| <= xtol max(1, |q|):
1.6e-6 relative error at q* = 1e-8). (2) A fixed-step map with dt = 1e-12 cannot reach 2.5 dt
(0.5.0 accepted |n dt - t| <= 1e-9 max(1, |t|) and rounded to whole steps). (3) x' = -x/τ, τ = 1e-12
from 1 enters the sphere |x| = 0.5 at τ ln 2 (0.5.0 located it to 1e-12 in absolute time, the size
of τ).
"""
import numpy as np
from _acceptance import check, passed, refused, start

start(818, "manifolds: Newton stop, whole steps and end crossing in their own units")
from conatus.bifurcation import DynamicalSystem, ode_problem  # noqa: E402
from conatus.expert import IVPSolver, discretize  # noqa: E402
from conatus.manifolds import ODEIntegrator, SolverIntegrator, find_connection  # noqa: E402

still = DynamicalSystem.from_callables(lambda x, p: np.zeros(1), 1, {}, jac=lambda x, p: np.zeros((1, 1)),
                                       fd_x=1e-4, fd_p=1e-6, name="still")
integ = ODEIntegrator(still, method="DOP853", rtol=1e-12, atol=1e-14)
for qs in (1e-8, 1.0, 1e8):
    def setup(q, qs=qs):
        return dict(x0=np.array([np.exp((q[0] - qs) / qs)]), integrator=integ, x_plus=np.ones(1),
                    Psi=np.eye(1), M=np.eye(1), start_defect=0.0)
    con = find_connection(setup, 1.0, q0=[2 * qs], fd_step=1e-7 * qs, xtol=1e-10)
    err = abs(con.unknowns[0] - qs) / qs
    check(err <= 1e-10, f"q* = {qs:g}: Newton returned {con.unknowns[0]!r}, relative error {err:.1e}")

pb = ode_problem(["x"], {}, lambda X, P: [-X["x"]])
smap = SolverIntegrator(IVPSolver(discretize(pb), "RK443", 1e-12), dt=1e-12)
no, out = refused(smap.integrate, np.ones(1), 2.5e-12)
check(no, f"dt = 1e-12, until = 2.5e-12: accepted, ends at t = {None if no else out.t[-1]!r}")
tr = smap.integrate(np.ones(1), 3e-12)
check(abs(tr.t[-1] - 3e-12) <= 1e-26, f"dt = 1e-12, until = 3e-12: ends at {tr.t[-1]!r}")

tau = 1e-12
decay = DynamicalSystem.from_callables(lambda x, p: -x / tau, 1, {}, jac=lambda x, p: -np.eye(1) / tau,
                                       fd_x=1e-4, fd_p=1e-6, name="decay")
dinteg = ODEIntegrator(decay, method="DOP853", rtol=1e-12, atol=1e-14)


def end_setup(q):
    return dict(x0=np.array([1.0 + q[0]]), integrator=dinteg, x_plus=np.zeros(1), Psi=np.eye(1),
                M=np.eye(1), start_defect=0.0, end_radius=0.5)


# the right end of a connection at q = 0 (private: the end point alone, no root to solve)
from conatus.manifolds.connections import _evaluate  # noqa: E402
p, info = _evaluate(end_setup, [0.0], 5 * tau)
check(info["reached"] and abs(info["t_end"] - tau * np.log(2)) < 1e-9 * tau,
      f"end crossing at t = {info['t_end']!r}, closed form {tau * np.log(2)!r}")
check(abs(info["x_end"][0] - 0.5) < 1e-9, f"end point {info['x_end']}")
passed("Newton to 1e-10 relative at q* = 1e-8..1e8; 2.5 dt refused at dt = 1e-12; crossing at tau ln 2")
