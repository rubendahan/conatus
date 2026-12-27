# Simulations and time steppers

A model with `dt(...)` is integrated by `m.simulate(...)`, with the resolution, the scheme and the
time step written in the call.

```python
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(64, 32), scheme="RK443", dt=5e-4)       # N, scheme and dt are required
sim.initial(T=lambda x, z: -z + 1e-3*np.cos(np.pi*x)*np.cos(np.pi*z))
sim.run(until=0.1)                                           # or sim.run(steps=200)
sim.grid("T"), sim.coeffs("T"), sim.t, sim.iteration
print(sim.explain())
```

`initial(...)` takes callables of the coordinate names, numbers, explicit data, or arrays of grid
values with exactly the shape of `sim.grid(name)`, for instance the state of another simulation at
the same resolution. Arrays are not broadcast or interpolated: another shape is refused. Unknowns
not given start at zero, and `explain()` says so. An array is read in the layout of `sim.grid`
(components first, then the coordinates in the order of the geometry: `np.meshgrid(x, z,
indexing="ij")`). On a grid with two axes of the same size, the shape cannot tell this layout from
NumPy's default `indexing="xy"` (the transpose). A raw array is then refused unless it was
returned by `sim.grid(...)` or you declare `initial(T=array, layout="ij")`. A callable
`T=lambda x, z: ...` has no such ambiguity and is the preferred form. A parameter changed after
`simulate()` (`m.kappa = 2`) reaches the next `simulate()`, not an existing simulation. Conatus
warns and names the simulations that keep the old value, and `sim.explain()` lists the values in
use. `sim.evaluate("dz(T)")` gives grid values of an
expression written as in the equations; an expression constant in space (`"integ(u@u)/2"`) is
returned as a number. The stop time of `run(until=t)` must be a whole number of time steps from
the current time. Otherwise the call is refused and the message gives the number of steps to use.
When a callback changes dt during the run (a CFL loop), the steps left are counted again. If the
new dt does not divide the time left, the run stops with an error that names a dt that lands on
`until`. Every `run(until=)` checks at its end that t equals `until`.

Callable initial data are checked before the run starts. The callable is sampled a second time on
a grid twice as fine along each direction in turn, and the part of the data that the resolution
cannot hold is measured (the largest Fourier coefficient at `|k| >= N/2`, or Chebyshev coefficient
of degree `>= N`, over the largest one). Two levels (`cn.tolerances.explain()`):

- above `INITIAL_TAIL_REFUSE = 1e-2` the data are clearly wrong and refused with the direction
  named: `cos(15*x)` at `N = 16` (aliased: on the grid it is exactly `cos(x)`), `sin(2*np.pi*x)` on
  `cn.periodic(2*np.pi)` (not periodic on the box; also refused at any `N` when the values at the
  two ends of a periodic direction differ by more than `1e-2` of the largest value);
- between `INITIAL_TAIL_TOL = 1e-6` and `1e-2` the data are only not fully resolved (smooth data at
  a coarse `N`, e.g. `exp(cos(x))` at `N = 8` in a resolution study): one
  `cn.errors.InitialDataWarning`, repeated by `explain()`; the run starts from the projection.

Values that are not finite (`np.log(x - 1)`) are refused as well. `initial(..., check=False)`
silences both levels and `explain()` says so. A callable that returns different values on each call
(random noise) is checked for finiteness only; arrays and numbers are not checked beyond
finiteness, nor are mapped boxes and sine/cosine axes (said by `explain()`). Each direction of a box is
also sampled densely along two lines, so that a feature narrower than the grid spacing is warned. On a disk,
annulus, pipe, sphere, shell or ball the data are compared with their projection on the basis, between
the grid points: a difference above `1e-6` of their variation is warned, never refused. The random
generators a callable holds are put back after the check, and the run starts from the first values of each
callable, so its start does not depend on the check.

## Schemes

All schemes are implicit–explicit: the linear terms are solved implicitly, the nonlinear terms
are explicit ({doc}`equations`).

| Scheme | Family (`solver.family`) | Implicit part on $L$ / explicit part on $F$ | Order | Reference |
|---|---|---|---|---|
| `SBDF1`–`SBDF4` | multistep (`"sbdf"`) | BDF$q$ / $q$-step extrapolation | $q$ (with the default `startup="lower_order"`: $\min(q, 2)$) | Wang & Ruuth 2008 |
| `CNAB1` | multistep (`"cn"`) | Crank–Nicolson / forward Euler | 1 | Wang & Ruuth 2008, eq. 2.5 with $\gamma = 1/2$ |
| `CNAB2` | multistep (`"cn"`) | Crank–Nicolson / Adams–Bashforth 2 | 2 | eq. 2.9 |
| `MCNAB2` | multistep (`"cn"`) | modified CN (9/16, 6/16, 1/16) / Adams–Bashforth 2 | 2 | eq. 2.10 |
| `CNLF2` | multistep (`"cn"`) | CN over $2\,dt$ / leapfrog | 2 | eq. 2.11 |
| `RK111`, `RK222`, `RK443` | Runge–Kutta (`"rk"`) | L-stable SDIRK / explicit RK | 1, 2, 3 | Ascher, Ruuth & Spiteri 1997 |
| `RKSMR` | Runge–Kutta (`"rk"`) | CN per stage (order 2) / Wray RK3 (order 3) | 2 | Spalart, Moser & Rogers 1991 |
| `RKGFY` | Runge–Kutta (`"rk"`) | Crank–Nicolson / Heun | 2 | — |

With `CNAB1`, `CNAB2`, `CNLF2` and `RKGFY` the returned pressure keeps the fast modes of the start; for a
pressure drag use `SBDF2`, or `RK222` after 20 steps (see "Pressure and taus" below).

Their names are listed by `conatus.expert.SCHEMES`. Each scheme is implemented from its paper.
The tests check the order conditions exactly and measure the observed orders (heat equation,
$u_t=-u^2$ with $L=0$, Burgers/Cole–Hopf). `explain()` prints the line of the table for the chosen
scheme. The CN family keeps a history of $MX$, $LX$ and $F$ (saved in checkpoints); `set_dt` is
refused for every multistep scheme. The ensembles run SBDF and
Runge–Kutta schemes only and refuse the CN family with an explicit `OptionError`.

The observed orders of the Crank–Nicolson family and of the two low-storage Runge–Kutta schemes,
on a heat equation with a nonlinear source (implicit $u_{xx}$, explicit $-u^2$), against a
reference computed with RK443 at a ten times smaller step:

```{literalinclude} _check_features.py
:language: python
:start-after: "# [schemes]"
:end-before: "# [/schemes]"
:dedent: 4
```

```{literalinclude} outputs/schemes.txt
:language: text
```

### Time-dependent boundary data

A boundary condition whose value depends on time ($u(\pm1, t) = g(t)$) is a row of the system
without a time derivative. The moment at which it is imposed changes the order of the schemes, so
it is a declared choice, `bc_time`. `explain()` prints it with the equations it concerns.

| `bc_time` | What a stage imposes |
|---|---|
| `"auto"` (default) | `"rk"` when $g'(t)$ is known exactly, otherwise `"stage"` (the reason is printed) |
| `"rk"` | $g_i = g(t_n) + dt\sum_j H_{ij}\, g'(t_n + c_j dt)$: the implicit tableau applied to $g'$ |
| `"stage"` | $g(t_n + c_i dt)$ at every stage |
| `"step"` | $g$ carried by the explicit part, with the explicit weights |

Moving boundaries do not raise the order of a scheme. A first-order scheme stays first order in
every mode. The table gives the observed orders on one test problem: $u_t = u_{yy}/2$ on
$[0, 5]$ with both walls moving, exact solution $u = e^{-y}\cos(t - y)$, Chebyshev $N = 32$, error
at $t = 1$, for $dt = 0.02 \to 0.01 \to 0.005$ (`tests/ivp/test_bc_time.py`).

| Scheme | `"rk"` | `"stage"` | `"step"` |
|---|---|---|---|
| `RK111` | 1.0 | 1.0 | 1 |
| `RK222` | 2.0 | 2.0 | 1.05–1.2 |
| `RK443` | 2.8 | 2.0 | 1.05–1.2 |
| `RKSMR` | 2.0 | 1.9 | 1.05–1.2 |
| `RKGFY` | 2.0 | 2.0 | not measured |
| `SBDF1`–`SBDF4` | as `"stage"` | 1.0, 2.0, 3.0, 4.0 | not measured |
| `CNAB1` | as `"stage"` | 2.0 (no explicit term here) | 1.0 |
| `CNAB2`, `MCNAB2` | as `"stage"` | 2.0 | `CNAB2`: 1.3 then 0.7 |
| `CNLF2` | as `"stage"` | 2.0 | 2.8 then 1.4 |

Multistep schemes (SBDF, CN family) solve once per step and impose $g(t_{n+1})$ in the first three
modes. Their RK443 start-up substeps follow the mode. $g'(t)$ is the symbolic derivative of the
boundary right-hand side (sums, products, powers, `exp`, `sin`, `cos`, `tanh`, `sqrt`, `log`, any
linear spatial operator). A value without a derivative (`sign(t)`) makes `"auto"` fall back to
`"stage"` with the reason in `explain()`, and an explicit `bc_time="rk"` is then refused. With
`"rk"`, the wall value of the state at $t_n$ is $g(t_n)$ up to the local error of the quadrature
of $g'$. This error does not accumulate, because each step starts from $g(t_n)$. With `"stage"`
the wall value is exact. Constant boundary data give the same numbers in every mode, bit for bit.
Checkpoints record the mode, and a restart in another mode is refused. The tangent and adjoint
maps of `FlowMap` are unaffected, because the boundary rows do not depend on the state. The polar
and spherical solvers follow the same rule.

In the native layer `t` is the time: a boundary value is written as text or as a function of `t`.

```python
import numpy as np
import conatus as cn

m = cn.Model(cn.Box(y=cn.walls(0, 5)), name="moving walls")
m.scalar("u")
m.equations("dt(u) - dy(dy(u))/2 = 0")
m.at("bottom", u="cos(t)")                                # text
m.at("top", u=lambda t: np.exp(-5) * np.cos(t - 5))       # numpy functions of t
sim = m.simulate(N=32, scheme="RK443", dt=1e-2, dealias=1)
print(sim.explain())     # "boundary data: ... (bc_time='rk', default 'auto'; RK443 about order 2.8 ..."
sim_d = m.simulate(N=32, scheme="RK443", dt=1e-2, dealias=1, bc_time="step")   # data in the explicit part
```

In the expert layer the same problem reads

```python
import numpy as np
import conatus.expert as ex

cs = ex.CartesianCoordinates("y")
y = cs["y"]
by = ex.Chebyshev(y, 32, (0, 5), dealias=1)
u, t = ex.Field("u", ex.Domain(cs, [by])), ex.Parameter("t", 0.0)
pb = ex.IVP([u])
pb.add_equation((ex.dt(u) - ex.diff(ex.diff(u, y), y) / 2, 0))
pb.add_bc((ex.interp(u, y, 0), ex.cos(t)), (ex.interp(u, y, 5), np.exp(-5) * ex.cos(t - 5)))
plan = ex.discretize(pb)
s = ex.IVPSolver(plan, "RK443", 1e-2, time_parameter="t")                    # bc_time="auto" -> "rk"
s_s = ex.IVPSolver(plan, "RK443", 1e-2, time_parameter="t", bc_time="stage")  # g at the stage times
```

A time-dependent forcing in the volume equations is evaluated at the stage times by $F$; on a stiff
operator it can reduce the observed order of several schemes, independently of `bc_time`: the
classical order reduction on stiff forced problems, strongest for Runge–Kutta methods. RK443 is not the only
one: RKSMR drops to about 1.5, and RK222 and SBDF2 are below 2 at these steps. The table gives
the observed orders on $u_t - k\,\nabla^2 u + a\,u = f(x, z, t)$ with $k = 1 + z/2$,
$a = 1 + z^2$, static wall data (Dirichlet at the bottom, Robin at the top), $N = (8, 24)$ on a
box, and the same problem with $k(r)$, $a(r)$ on the annulus $1 < r < 2$; error at $t = 1$, orders
from $dt = 1/20 \to 1/40$ and $1/40 \to 1/80$, box and annulus pooled
(the development test suite, cases BF and AF). 0.5.0 gives the same numbers.

| Scheme | Stated | Observed (forced, stiff) | Scheme | Stated | Observed (forced, stiff) |
|---|---|---|---|---|---|
| `SBDF1` | 1 | 1.00–1.01 | `RK111` | 1 | 1.00–1.01 |
| `SBDF2` | 2 | 1.76–1.89 | `RK222` | 2 | 1.69–1.79 |
| `SBDF3` | 3 | 3.02–3.03 | `RK443` | 3 | 1.90–2.10 |
| `SBDF4` | 4 | 3.41–3.78 | `RKSMR` | 2 | 1.41–1.64 |
| `CNAB1` | 1 | 1.00 | `RKGFY` | 2 | 2.00 |
| `CNAB2`, `MCNAB2` | 2 | 1.90–1.96 | `CNLF2` | 2 | 1.98–2.00 |

SBDF2, SBDF4 and RK222 approach their order as $dt$ decreases (the second ratio is the larger);
RK443 stays near 2 and RKSMR does not approach 2 (1.58 then 1.41 on the box). The reduction is a
property of the scheme on a stiff forced problem, not an error of the implementation: the same
schemes keep their stated order on the non-stiff tests above. When the time
accuracy of a forced wall-bounded run matters, measure it by halving $dt$, or use SBDF3, CNLF2 or
RKGFY, which kept their order here. `sim.solver.effective_order` reports the stated order, not this
reduced one.

**A derivative at a wall that moves.** With time-dependent Dirichlet data (`u = g(t)` at a wall), the
derivative of `u` at that wall, a flux or the unknown `w` of a first-order form `w - dz(u) = 0`, can
converge more slowly than `u`. The order depends on the problem and is irregular at larger steps.
Measured on four problems (two forced with a variable coefficient, two heat equations driven by the
walls alone), for the smallest steps used, `dt = 1/160` to `1/1280`:

| Scheme | Stated order | Observed order of the wall flux |
|---|---|---|
| `RK222` | 2 | 1.5 on one problem, 1.7 to 2 on the others |
| `RK443` | 3 | 1.4 to 1.7 on the forced ones, 2.3 to 2.5 on the others |
| `RKSMR` | 2 | 0.9 to 1.9 on three problems, 1.9 to 2 on one |
| `RKGFY` | 2 | 1.7 to 2 |
| `SBDF1` to `SBDF4`, `RK111`, `CNAB1`, `CNAB2`, `MCNAB2`, `CNLF2` | 1 to 4 | the stated order or above |

The orders on the two forced problems are checked by our tests, and `explain()` recalls them for
`RK222`, `RK443` and `RKSMR` with such data. When a wall flux or a stress is the result of the run,
use SBDF3 or CNLF2, or measure the order by halving `dt`.

```python
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(64, 32), scheme="SBDF3", dt=1e-3, startup="rk443")
```

Either way the choice is printed by `explain()` and written in the *Methods* paragraph.

### Time-dependent coefficients

A coefficient or source of the right-hand side that depends on `t` (an advecting base flow
`cos(t)*dx(u)`, a forcing `f(y)*sin(t)`) is evaluated at the time of each stage
($t_n + c_i\,\Delta t$ for Runge–Kutta schemes) or of each history level (multistep schemes), never
frozen at the start of the step. Every scheme keeps its order on smooth non-stiff data: the
observed order on $u_t + \cos(t)\,u_x = \nu u_{xx}$ (exact solution by characteristics) and on a
wall-bounded manufactured case is tested for the 13 schemes. `explain()` states it. On a stiff
operator (walls, fine radial grids) a time-dependent source reduces the order of several schemes:
see the forced-order table above.

### Equations without a time derivative

Boundary conditions, `div(u) = 0`, gauges, tau rows and constraints such as `lap(psi) + w = 0`
have no time derivative. Every scheme imposes them exactly at the time of the state it computes.
Up to 0.5.0, the Crank–Nicolson multistep schemes and RKGFY carried them through the scheme's
history instead: from an initial state that violated them, a wall value flipped sign every step
and `div(u)` kept its initial value.

- **At the start.** Unknowns fixed by such equations and not given (`psi` when only `w` is given)
  are computed from the given ones at $t_0$. A given state that violates them (a temperature of 1
  with $T = 0$ at the walls, a velocity with nonzero divergence) is kept as given, and every step
  imposes them at its new time, so the state satisfies them from the first step on; an
  `InitialDataWarning` and `explain()` give the residual and say what is done. The exact solution
  of such data is the limit $t \to t_0^+$: a wall layer of width $\sqrt{\kappa (t - t_0)}$ that
  SBDF, RK111, RK222 and RK443 resolve at their order. CNAB1, CNAB2, CNLF2, MCNAB2, RKSMR and RKGFY
  do not annihilate stiff modes, so they take their first two steps with RK443 substeps
  (`startup_substeps` each) and start their history after them; without that, CNAB2 was wrong by
  56-100 % at every $\Delta t$ in 0.5.0. Observed orders against the exact series of the heat
  equation on an interval and a disk: every scheme at its stated order (CN family 2). A
  projection of the data at $t_0$ is not done:
  any projection that holds the rows exactly changes the data in a layer whose width is set by
  $\Delta t$, and costs every scheme its order.
- **Pressure and taus.** An unknown without time derivative that only acts as a multiplier
  (pressure, tau variables) is determined by a step only as a mean over the step. The value
  returned with the state is that mean extrapolated to the state's time (first order on the
  first step after a new state or restart). SBDF schemes and RK111 solve it at the new time.
  It can be read as the instantaneous pressure of the returned state from the second step on when the
  start is already a solution of the flow (a restart). After any other start, even a smooth one that
  satisfies the walls, it is up to 100 % off or more until the fast viscous modes of the start have
  died: about 10 steps with RK222, RK443, RKSMR and MCNAB2 (below 1 % in most cases after 10 steps,
  0.3 % after 20), but as long as `CNAB2`, `RKGFY` and `CNLF2` keep these modes, which can be more
  than 1000 steps when `nu dt` is large (measured on Stokes flow in a channel and a disk,
  `nu dt = 1e-3`, half gap 1). The velocity is not concerned. To read the pressure early, use SBDF2,
  whose pressure is that of the state at every step.
  Assigning `sim.solver.X = ...` is a new state: the pressure of the next step is first order, and
  assigning at every step keeps it first order all along (0.3 to 1 % off at `dt = 1e-3` on a decaying
  channel flow; the velocity is unchanged for one-step schemes). To filter or nudge a running
  state, write in place, `sim.solver.X[...] = ...`, which continues the run.
  The observed order of the returned pressure, per scheme, on unsteady Stokes in a periodic
  channel (manufactured $u = \cos t\,\nabla\times\psi$, $p = \sin t\,\cos x\,z$, $N = (8, 12)$,
  $dt = 1/20 \to 1/40 \to 1/80$, error at $t = 1$; the development test suite, case B):


  | Scheme | Stated order | Pressure order | Scheme | Stated order | Pressure order |
  |---|---|---|---|---|---|
  | `SBDF1`, `RK111` | 1 | 1.01–1.02 | `CNAB1` | 1 | 0.98–0.99 |
  | `SBDF2` | 2 | 1.97–1.99 | `CNAB2`, `MCNAB2` | 2 | 1.98–1.99 |
  | `SBDF3` | 3 | 3.04–3.08 | `CNLF2` | 2 | 1.95–1.98 |
  | `SBDF4` | 4 | 3.95–3.98 | `RKGFY` | 2 | 1.97–1.99 |
  | `RK222` | 2 | 2.00–2.02 | `RKSMR` | 2 | 2.01 |
  | `RK443` | 3 | 1.88–1.93 | | | |

  The pressure of RK443 is second order, not third: on this problem its velocity is also near 2
  (1.89–2.03, the forced-order reduction above). Up to 0.5.0 the pressure returned by RK222,
  RK443, RKSMR and CNAB2 was first order (0.87–1.01 on the same problem) while the velocity kept
  its order. Flow maps (`sim.flowmap`), their tangents and adjoints, and ensembles
  (`sim.lyapunov`) return the step mean itself, which does not depend on the multipliers of the
  input state, so they add no spurious neutral direction. Combinations that a gauge or a
  boundary condition fixes by itself (the pressure level) are not extrapolated: they keep the value of
  the solve. One exception is stated by
  `explain()`: under CNAB1, CNAB2, CNLF2 and RKGFY a tau unknown that an algebraic equation also
  ties to the velocity (the first-order form of `div(u) = 0` in the native Rayleigh–Bénard
  problem) carries an undamped mode of the scheme's own map. The solution is not affected, but a
  tangent map sees a multiplier of 1, so `sim.lyapunov` refuses RKGFY there; use MCNAB2, SBDF or
  RK443 for tangent dynamics.

## Choosing the time step

`dt` stays at the value you give unless you ask for adaptive stepping. Two indicators help you
choose it, and they answer different questions:

- **CFL** (`sim.cfl("u", safety=0.5)`) is the advective stability limit of the current state,
  $\Delta t_{\rm cfl} = \text{safety} / \max \sum_i |u_i|/\Delta x_i$. It limits the step for
  stability. It does not estimate the temporal error. $\Delta x_i$ is the node spacing of the
  scale-1 (not dealiased) grid, from `np.gradient` with first-order ends. Dedalus' `CFL` measures
  on the dealiased grid with second-order ends, which halves the spacing at a Chebyshev wall node,
  so at the same `safety` `sim.cfl` gives a larger step: 1.5–2.0 times Dedalus' at `dealias=1`
  and 2.1–3.0 times at Dedalus' default 3/2 (measured on a sheared 2-D flow between walls,
  $N = (16, 16)$ to $(16, 64)$). To stay at or below the step a Dedalus script takes, divide its
  `safety` by 3 (for example 0.5 becomes 0.17).
- **Temporal error**: `EmbeddedError(sim.solver)` compares one step with a lower-order companion
  on the same data (SBDF$q$ against SBDF$q{-}1$, RK443 against RK222, RKSMR or RKGFY against
  RK111; refused for the CN family, which has no companion) and reports the
  difference: the largest, over the unknowns, of max |X_k - X_low,k| over the variation of
  unknown k on its grid. The tau variables and multipliers (pressure) are left out: they hold the
  constraint rows, whose round-off grows as `dt` shrinks. Every unknown given nonzero is measured
  on its own scale, however small next to the others; an unknown exactly zero at the first
  estimate (the velocity of a conduction state) is left out while it stays at round-off level
  (below 1e-13 of the largest unknown), named in a warning and in `explain()`, and measured once
  it grows. The ratio does not change when time, the state or any one unknown is rescaled, nor
  when a constant is added to an unknown (a temperature in K). The difference is split on the grid
  into its uniform part (per component) and the rest, and each is compared with the current size
  of that part, the larger at the start and the end of the step: the rest with the unknown's
  variation (max - min), the uniform part with its mean or, when larger, its variation; never a
  past maximum and never another part's size. So 300 K with a 1e-6 K fluctuation that varies in
  space is measured on 1e-6 K, a decaying mode on its current amplitude, an unknown zero at t0 on
  the size its first step gives it, and a mean that drifts never sets the scale of the
  fluctuation. A signal uniform in space riding on the offset (300 + 1e-6 sin t) belongs to the
  uniform part and is held to `tol` of 300 K only. When a step accepted that way was wrong by more
  than `tol` of the motion of the mean (or of the unknown's variation in space, if larger), a
  `CorrectnessWarning` and `explain()` give the ratio, measured by redoing some of the steps in
  two halves (up to 0.5.2 nothing was said: such a signal could come out wrong by more than its
  size). It is judged once the mean has turned twice, a whole swing: before, the motion seen may
  only be its beginning. **A motion that never turns, a relaxation or a slow growth, is therefore
  never warned**, and a signal whose steps, unbounded, skip whole periods may not be (seen with
  `RKGFY`; set `dt_max=`); `explain()` lists it as provisional, with the difference from the
  companion, an upper bound of the step's error in practice (up to thousands of times too large). The
  checkpoints carry what the watch has seen. `dt` is not reduced for it: from rest, a first-order
  companion differs from the step by as much as the mean has moved, at any `dt`. Remove the offset (`u = 300 + v`, `v` the unknown) to have the
  signal held to `tol`, or declare the size that matters with `scales=`. A step whose difference
  from the companion is below about 2e-12 of the offset, or a motion below about 2e-10 of it, is within its rounding: no warning, `explain()` lists
  it, and the signal can still be lost. **`tol` is relative to each unknown's
  variation, a background that varies in space included** (a conduction profile of 1 K under a
  1 mK convective fluctuation sets the scale at 1 K). `scales={"T": U}` raises an unknown's scale
  to U (a floor, for a unit larger than its variation); it cannot lower it below the variation,
  so to hold the fluctuation alone to `tol`, solve for the perturbation (`T = T_b(z) + theta`, the
  background a given field). The estimate depends on the state alone: a restart from a checkpoint
  takes the same steps. Both scales are floored at the rounding of the offset, 4 eps of the mean:
  a variation at that rounding is a constant (not judged, not warned); where the rounding is above
  `tol` times the variation it counts as `tol`, never more (no step collapse), and when it is above
  `tol` times the largest variation since the start (a seed of 1e-13 on a mean of 1, a
  fluctuation of 1 on 1e12) a `CorrectnessWarning` and `explain()` give the accuracy reached,
  rounding over that variation. When the estimate stops falling as `dt` falls because the
  difference has reached the rounding of the unknown's size (an offset under the boundary solve,
  or fed by a coupled unknown), that unknown alone is held to the accuracy it reaches, which a
  warning and `explain()` give; the others keep `tol`. An unknown that is no larger than the
  rounding of the step does not set the step: the constant of the pressure gauge, or a velocity at
  rest, which a `CorrectnessWarning` then names, since a flow that grows from it has grown from
  rounding. That rounding is measured, by redoing the step from a state moved by a few eps, and only
  when an estimate is above `tol`. What helps after such a warning: solve for the difference from a
  large constant (`T = 300 + theta`; before 0.5.2 such an offset hid the error: 0.57 for `tol = 1e-6`), or start
  from a larger perturbation. From the same start, `dt_max=` at a tenth of the largest `dt` of the run
  lowers the error at most to the rounding of the steps, which grows with their number. When several unknowns
  carry a constant, subtract them all: a smaller `dt_max=` can then make the error larger. It adapts `dt` only if you ask, with `adapt=True` and an explicit `tol=` and
  `safety=` (Runge–Kutta schemes): a step whose estimate exceeds `tol` is rejected, the state
  restored and the step retried with a smaller `dt`; an accepted step proposes the next `dt`.
  If `tol` cannot be met at `dt_min` (or after 20 rejections in a row) a `ConvergenceError` is
  raised, so no step above `tol` is kept. A source or a coefficient you supply must depend only
  on the state and the time: a rejected step, and a step measured for the warning above, call it
  again, so one that draws at random or counts its calls changes the answer.

```python
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
from conatus.expert import EmbeddedError

sim = m.simulate(N=(64, 32), scheme="RK443", dt=5e-4)
sim.initial(T=lambda x, z: -z + 1e-3*np.cos(np.pi*x)*np.cos(np.pi*z))
e = EmbeddedError(sim.solver)
print(e.step())   # relative difference of one step; dt unchanged
```

## A run that blows up stops

A diverging run (time step too large, an instability the resolution cannot follow) is stopped.
The state is tested for NaN or inf every 100 steps, at the end of each `run` call and before each
checkpoint or output write. A `cn.errors.NumericalError` then names the iteration, the time, the
unknown and the last iteration checked finite, and suggests fixes (smaller `dt`, `sim.cfl`,
higher `N`). One reduction over the state per check (one host synchronisation on
the GPU, none inside a replayed CUDA graph): measured at about 0.1 % of the step cost on one CPU core (Kuramoto–Sivashinsky N = 64 and Rayleigh–Bénard up to 256×64). `check_finite=10` checks more
often, `check_finite=False` turns the check off; `sim.explain()` says which.

```python
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(64, 32), scheme="RK443", dt=1e-3, check_finite=10)
```

## Warnings for under-resolution and ill-posed implicit terms

At each finite-state check the relative spectral tail of every unknown along every direction (the
largest coefficient among the last 10 % of the mode numbers over the largest one, as in
{doc}`resolution`) is measured on the coefficients in memory. Above `RUN_TAIL_TOL = 1e-3` (a ratio of
amplitudes: a tail coefficient then carries about $10^{-6}$ of the energy of the largest one; `1e-4` warned on the resolved flagship run, KS `L = 22`,
`N = 32`, tutorial 5) a `cn.errors.UnderResolvedWarning` names the
unknown, the direction, the tail and the time, once per run, and `sim.explain()` repeats it. The
run itself is not modified. Kuramoto–Sivashinsky on `L = 22` with `N = 8` (where `max|u|` reaches 64 instead of
staying below 3) warns at `t = 1` with a tail of 0.76; at `N = 64` it does not. Cost: about 6 ms for
Rayleigh–Bénard 256×64 on one CPU core, 1.5 % of one step, so about 0.015 % at the default cadence
(on the GPU the small envelopes return in one transfer, at the synchronisation the finite check
already makes). An unknown whose large tail cannot be told from rounding is not warned but
named by `explain()` as "not judged": below `RUN_TAIL_FLOOR` of an unknown its equations couple it to, in the units of the equations;
at most `RUN_SOLVE_ROUNDING` times what the implicit solves of the run leave in it by rounding (one solve is measured, times the number of steps made; a restart from a checkpoint goes on counting); or no larger
than the rounding of its own right-hand side. The size of an unknown that its equations do not contain plays no part (up to 0.5.2 it did: a
concentration of 1e-10 beside a temperature of 300 was not judged, and nothing said so). A field that should be exactly zero can still be
warned, when a term cancels inside itself, when its forcing is zero at the time of the check, or after `initial()` or a restart (above all when the step had been cut by 10 or more before the checkpoint): compare its size with
the terms of its equation, or two values of N. The level of the solves grows
with the number of steps, so a small unknown that is right and under-resolved may be named instead of warned: below about 1e-12 of the larger unknown in a ball,
a disk or on the half line (3000 to 10000 steps), and at 3e-11 and 2e-10 of it on a `MappedBox` (1000 steps). When `explain()` names an unknown that matters, run it again in a
larger `N`, or alone if its equation holds no other. Such unknowns
are not judged, nor are directions with too few modes to have a tail: a Chebyshev axis
with `N < 8` (up to 0.5.2 `N <= 20`), a Fourier axis with `N < 6`. On an axis whose last 10 % hold fewer
than 3 coefficients (a Chebyshev axis with `N <= 20`) a large tail still warns, but a small one does not
show that the run is resolved: `explain()` then says "not judged" for it.

Every axis is measured: a compound axis piece by piece, the whole line and the half line by the index of
their Hermite and Laguerre functions, a mapped box along `x` and its mapped coordinate. Up to 0.5.2 a run on
these axes was not checked at all.

The tail is one coefficient, not an error bound. At a wall every Chebyshev polynomial is ±1, so
the missing coefficients add up, and the error of a thin wall layer can be 10 to 100 times the tail.
A Chebyshev, Legendre, Hermite or Laguerre direction (a bounded axis or a piece of one, the line, the half
line, the radius of an annulus or a shell) is therefore also measured by its *wall tail*, an estimate of that sum from the last half of the coefficients;
above `RUN_WALL_TAIL_TOL = 1e-3` a second warning says that a thin layer or a fine structure may be
under-resolved. It is calibrated on wall layers and fronts, not a bound either: an algebraic
singularity at a wall (a square root, `y log y`) can be 3e-3 to 8e-3 off without a warning, a wave
just resolved (`sin(30 z)` on `N = 48`) warns although it is right, and the radius of a disk or a ball has no such check.

On polar and spherical domains the directions are the azimuthal wavenumber $|m|$, the
radial index, the degree $l$ and the axial $|k_z|$ of a cylinder, and the unknowns are compared with
each other in their own units (the column scale of the pencil), not in raw coefficients. `explain()`
says which directions were left out.

When the model is compiled, the principal symbol of each evolution equation is read off its implicit
terms: a term that is a number times derivatives of the evolved unknown (`dx`, `lap`, ...)
contributes `c (ik)^p` along each coordinate. If the leading power gives a growth rate that
increases without bound with the wavenumber, a `cn.errors.IllPosedWarning` names the term and the
sign that would make the problem well-posed, and `explain()` keeps it:

```text
ill-posed: in [eq0] the implicit term kappa*lap(T) makes dt(T) grow like +1 k^2 along x (...);
did you mean -kappa*lap(T) on the left side, that is dt(T) = kappa*lap(T) + ...?
```

Lower-order terms of the destabilising sign are physics and are not reported (the `+lap(u)` of
Kuramoto–Sivashinsky is dominated by `+lap(lap(u))`); a term whose symbol is not read (non-constant
coefficient, `grad`/`div`/`curl`, another unknown) of the leading order skips the check for that
equation.

## Small diffusion per step

At each new time step the solver factorizes one system per group of modes, and checks each
factorization: how much worse conditioned the system becomes once the wall conditions are set apart,
and the error of two solves whose solution is known. A system that would lose digits (small diffusivity times time step, or a
coefficient that nearly vanishes) is factorized whole, with row pivoting. Its solution is then close to
that of a dense solver, at a higher cost for those groups. The pressure is less precise when the viscosity varies
strongly: up to 4.4e-7 off after 10000 steps for a viscosity that varies by 1e4. At constant viscosity it is less precise too
in a ball with 96 radial modes: 4e-5 off after 2000 steps with free slip at `nu dt = 1e-11` (4e-7 with a dense solver), and
2e-7 off with no slip at `nu dt = 1e-6` (1e-9 with a dense solver). The velocity is as right as with a dense solver. `sim.explain()` says how many groups
are concerned. There is nothing to choose.

In a run of many small steps the rounding of the solves adds up in proportion to the number of steps. Measured with a
steady state plus a decaying mode of size 1, 32 radial modes, diffusivity 1e-3 and `dt = 1e-7`: after 12000 steps the
error is 4.7e-9 in a disk (about 4e-13 per step), 2.1e-10 in a ball and 1.1e-10 in an annulus. For a run of
$10^6$ such steps in a disk, expect about 4e-7 if the growth stays linear (not measured).

A system can also be ill conditioned itself, with a very small time step or a coefficient that varies by a factor 1e6: rounding
alone then moves its solution, whatever the elimination. `sim.explain()` names the group and gives the figure
from 1e-10; from 1e-6 a `CorrectnessWarning` does, once per solver unless the error becomes ten times larger, and
not at all when a warning about the rounding of a coefficient has already named the cause. If the error exceeds 1e-6 and the residual shows that the
conditioning is not the reason, the run stops with a `NumericalError` that names the group.

Equations or unknowns in units of wildly different size cost speed on the CPU, not accuracy: the fast factorization then loses
digits, which the check sees, and the groups concerned are factorized whole. The GPU has no such second
factorization and may refuse them ({doc}`gpu`): give equations and unknowns comparable sizes there.

## Restarting exactly

A checkpoint stores the state and the multistep history, so a restarted run continues bit for bit,
including a restart during the start-up phase:

```python
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(64, 32), scheme="RK443", dt=5e-4)
sim.initial(T=lambda x, z: -z + 1e-3*np.cos(np.pi*x)*np.cos(np.pi*z))
sim.run(steps=20)
sim.save("ck_rb.h5")
sim2 = m.simulate(N=(64, 32), scheme="RK443", dt=5e-4)
sim2.restart("ck_rb.h5")                       # same numbers as an uninterrupted run
sim.run(steps=10); sim2.run(steps=10)
print(np.array_equal(sim.grid("T"), sim2.grid("T")))     # True
```

A checkpoint loaded into a simulation with different numerics (another `dt`, scheme or start-up)
is refused with the difference, and so is a checkpoint of another model, other equations, other
parameter values, other given-field data, another box, another resolution or another
discretisation option that changes the operators (`ncc_cutoff`, `assembly`), for every scheme
({doc}`io`); `restart(path, allow=("kappa",))`
continues the state at a new value of a named parameter, declared by `explain()`. Periodic
checkpoints, snapshots and runs split over several jobs: {doc}`io`.

## Watching during a run

`sim.run(steps=n, callback=f, every=10)` calls `f(sim)` every 10 steps (the expert
`sim.solver.run(n, callback=f, every=10)` calls `f(sim.solver)`); the period is part of the run and
has no default. The number of steps and the period must be integers.
`sim.run(..., record=True)` records the run in the registry and returns it ({doc}`runs`).
A callback ends a run early by raising `cn.StopRun` (the Studio's *stop* raises the same); with
`on_stop="return"` the run returns and `sim.stopped` says why, with the default `"raise"` the
exception leaves `run`:

```python
import numpy as np
import conatus as cn

sim = cn.problems.native.kuramoto_sivashinsky(L=22.0).simulate(N=32, scheme="RK443", dt=0.01)
sim.initial(u=lambda x: 0.1 * np.cos(2 * np.pi * x / 22))

def guard(sim):
    if np.max(np.abs(sim.grid("u"))) > 1.0 or sim.t >= 0.5 - 1e-12:
        raise cn.StopRun(f"stopped at t = {sim.t:.2f}")

sim.run(steps=100, callback=guard, every=10, on_stop="return")
print(sim.stopped, sim.iteration)          # stopped at t = 0.50 50
```

To keep a run so that you can find, compare and reproduce it, see {doc}`runs`.

- **Watching a run.** For anything you want to see while the run goes on (fields, curves,
  controls), use the {doc}`studio`. Watching does not change the computed numbers.

## On a GPU

Add `backend="cuda"`: the same model, scheme and time step run on the device ({doc}`gpu`).

```python
# requires: gpu
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(256, 128), scheme="RK443", dt=1e-4, backend="cuda")
```

## Underneath

`sim.solver` is the expert time stepper (`IVPSolver`) and `sim.plan` the discretised problem.
Options of the solver can be passed through `simulate(...)`: `startup=`, `f_backend="fused"`
({doc}`gpu`), `complexify=True` (cos/sin pairs solved as complex systems of half size). The
{doc}`expert layer <expert>` describes them.

In a spherical shell, `border=` chooses how the linear solve of each $(m, \ell)$ group is laid
out (`"auto"` by default, the same matrix solved exactly either way): see {doc}`shells`.
