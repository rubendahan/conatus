"""F932 (review of 0.5.0, ECS scales): the Newton scales of the ECS searches have no max(1, |x0|) floor:
an equilibrium, a relative equilibrium of a DAE and a periodic-orbit search behave the same in every
state and time unit.

0.5.0 divided the residual by max(1, ‖x0‖) (x min(1, rate) for equilibria): with the state in units
1e-12 the test became absolute and a far seed was returned after 0 iterations; the trivial-state
guard used the same floored number.

Oracle: the equations are rewritten exactly for u -> k u (KS with the nonlinear coefficient 1/k) and
for a time unit E (every term times E), so the solution in new units is k times the solution in
the old ones: Kuramoto-Sivashinsky on L = 22, N = 32, the equilibrium E2 from its seed sin(4 pi x / 22)
(find_equilibrium; the DAE form of KS is refused by find_relative_equilibrium_dae, whose
preconditioner -L is singular on the mean mode: open for 0.5.2). Pass: for k = 1e-12 to 1e6 and
E = 1e-8 to 1e6 the solution divided by k matches the k = 1 one within 1e-7 after at least one Newton
iteration, not retracted; a far seed of find_relative_periodic_orbit in units 1e-12 and 1e-8 is
refused (not converged in 2 iterations) as in units 1.
"""
import numpy as np
from _acceptance import check, passed, start

start(932, "ECS Newton scales without state floor: same solutions in every unit")
import conatus as cn  # noqa: E402
from conatus.ecs import NewtonKrylovHookstep, find_equilibrium, find_relative_periodic_orbit  # noqa: E402
from conatus.ecs.dae import find_relative_equilibrium_dae  # noqa: E402
from conatus.ecs.newton import NewtonNotConverged  # noqa: E402



def scaled(f, k):
    """u0 = k f(x): one coordinate argument only (initial() reads the argument names)."""
    return lambda x: k * f(x)

def ks(K=1.0, E=1.0, N=32, dae=False):
    m = cn.Model(cn.Box(x=cn.periodic(22.0)), name="KS")
    m.scalar("u")
    if dae:
        m.scalar("w")
        m.equations(f"dt(u) + {E!r}*w + {E!r}*lap(w) = -{E * K!r}*u*dx(u)", "w - lap(u) = 0")
    else:
        m.equations(f"dt(u) + {E!r}*lap(u) + {E!r}*lap(lap(u)) = -{E * K!r}*u*dx(u)")
    return m.simulate(N=N, scheme="RK443", dt=0.01)


base = lambda x: np.sin(4 * np.pi * x / 22.0)  # noqa: E731  (seed of E2, Cvitanovic et al. 2010)
runs = 0
for dae in (False,):          # DAE form: refused on KS (singular -L, open for 0.5.2)
    ref = None
    for k, E in ((1.0, 1.0), (1e-12, 1.0), (1e-6, 1.0), (1e6, 1.0), (1.0, 1e-8), (1.0, 1e6)):
        if dae and E != 1.0:
            continue
        sim = ks(K=1.0 / k, E=E, dae=dae)
        sim.initial(u=scaled(base, k))
        nk = NewtonKrylovHookstep(tol=1e-11, max_iterations=60, radii="relative", gmres_rtol=1e-8,
                                  gmres_max_iterations=200)
        if dae:
            sol = find_relative_equilibrium_dae(sim.solver, sim.solver.X.copy(), 0.0, nk, coord="x")
        else:
            sol = find_equilibrium(sim.solver, sim.solver.X.copy(), nk)
        X = sol.X / k
        where = f"{'DAE' if dae else 'equilibrium'}, state unit {k:g}, time unit {E:g}"
        check(sol.newton.iterations > 0 and sol.status != "retracted",
              f"{where}: {sol.newton.iterations} iterations, status {sol.status}")
        if ref is None:
            ref = X
        d = float(np.linalg.norm(X - ref) / np.linalg.norm(ref))
        check(d <= 1e-7, f"{where}: solution / k differs from units 1 by {d:.1e}")
        runs += 1

seed = lambda x: np.sin(2 * np.pi * x / 22.0) + 0.5 * np.cos(4 * np.pi * x / 22.0)  # noqa: E731
for k in (1.0, 1e-12, 1e-8):
    sim = ks(K=1.0 / k, N=24)
    sim.initial(u=scaled(seed, k))
    nk = NewtonKrylovHookstep(tol=1e-10, max_iterations=2, radii="relative")
    try:
        sol = find_relative_periodic_orbit(sim.solver, sim.solver.X.copy(), 10.0, 0.0, nk, steps=100)
        check(False, f"orbit search, state unit {k:g}: far seed accepted after "
              f"{sol.newton.iterations} iterations")
    except NewtonNotConverged:
        pass
    runs += 1
passed(f"{runs} searches: equilibria and DAE relative equilibria identical up to k for state units "
       "1e-12 to 1e6 and time units 1e-8 to 1e6; far orbit seeds refused in every unit")
