# Tau terms by hand

In the expert layer you place the boundary terms yourself; a rank check refuses an ill-posed
system before any factorisation.

Conatus imposes boundary conditions with the **generalised tau method**: for each condition, one
extra unknown (a *tau variable*, constant along the bounded coordinate) enters a bulk equation
through a *lift* polynomial, and the system stays square and banded. The native layer writes
these terms for you ({doc}`boundary_conditions`); this page is for problems you write by hand.

## The short way: `add_bc`

```python
import numpy as np
from conatus.expert import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter,
                            dt, interp, lap)

cs = CartesianCoordinates("x"); x = cs["x"]
b = Chebyshev(x, 24, (-1, 1), dealias=3/2)
D = Domain(cs, [b])
u = Field("u", D)
a = Parameter("a", 1.0)
pb = IVP([u], name="heat 1D")
pb.add_equation((dt(u) - lap(u), -a * u))
pb.add_bc(interp(u, x, "left"), interp(u, x, "right"))
print(pb.explain())
```

```text
Equations (LHS implicit/linear | RHS explicit):
  [0] -lap(u) + lift(tau_x0_2, x, -2) + lift(tau_x0_1, x, -1) + dt(u) = -a*u
  [1] u(x=-1) = 0
  [2] u(x=1) = 0
```

`add_bc` creates one tau per condition and lifts them into modes $N-1, N-2, \dots$ of the target
equation, in the order of the conditions. The target is the only bulk equation along that
coordinate. When more than one target is possible, specify it with `into=`. With a
symmetry subspace, `add_bc` refuses and asks you to declare the taus and their parities.

## The explicit way

The same problem with the taus written out, which is what `add_bc` produces:

```python
from conatus.expert import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, dt,
                            interp, lap, lift)

cs = CartesianCoordinates("x"); x = cs["x"]
b = Chebyshev(x, 24, (-1, 1), dealias=3/2)
D = Domain(cs, [b])
u, a = Field("u", D), Parameter("a", 1.0)
t1, t2 = Field("t1", D.without(x)), Field("t2", D.without(x))   # constant along x
pb = IVP([u, t1, t2], name="heat 1D")
pb.add_equation((dt(u) - lap(u) + lift(t1, b, -1) + lift(t2, b, -2), -a * u))
pb.add_equation((interp(u, x, "left"), 0))
pb.add_equation((interp(u, x, "right"), 0))
```

`lift(tau, basis, n, lam=q)` can also lift into the ultraspherical basis $C^{(q)}$ of an order-$q$
equation, which puts the taus in its last $q$ rows. Curvilinear geometries use this form.

### Fourth-order equations in time: use `lam=2`

In an equation such as `dt(lap(q)) - lap(lap(q)) = ...` (a streamfunction, a wall-normal velocity),
taus lifted into the last Chebyshev modes create false modes that grow, at a rate of about
$\nu N^4/h^4$ ($h$: half the distance between the walls), although every solution decays. With a small time step
the run overflows, and it can be wrong before it does. With `lift(tau, basis, -k, lam=2)` they are absent: Charalambides and Waleffe
([2008](https://doi.org/10.1137/070704228)) prove it for $D^4u = s\,D^2u$ with clamped walls, and
it was measured on the other cases (a wavenumber, advection, a varying viscosity, stress-free walls,
an interval in pieces).
At the same $N$ the eigenvalues are as accurate as with Chebyshev lifts down to errors of about 1e-10, and 10 to 130 times less below.
On an interval in several pieces a rate that is not yet converged is less accurate at the same $N$: 5 to 40 times for a
clamped mode (errors above 1e-10), up to 400 times for plane Poiseuille flow at Re = 3000 (3.7e-8 against 9.8e-11 with 40 modes per piece).
Take a few more modes per piece: 16 were enough for 1e-6 for a clamped streamfunction. The check of the selected mode takes this into
account: for an equation of order 4 or more in pieces it speaks from a spectral tail of 1e-14 instead of 1e-10
(`conatus.tolerances.UNRESOLVED_TAIL_TOL_PIECES`).

The native layer and `add_bc` make this choice themselves for an equation of order 4 or more whose
time derivative (or eigenvalue term) contains second derivatives across the walls, or acts on another
unknown than the one of highest order (`dt(w) - lap(lap(q))` with `w = lap(q)`), or stands in another equation
(`dt(lap(q)) - g = 0` with `g - lap(lap(q)) = 0`); `explain()` says it. `add_bc` reads the equations added before it.
A beam (`dt(q) - v = 0`, `dt(v) + lap(lap(q)) = 0`) takes `lam=1`: `v` is the rate of `q` itself. `lam=2` gives it growing modes
with a free end or in pieces, Chebyshev lifts as soon as it has a viscous damping (`dt(q) - c*lap(q) - v = 0`), or another
damping in pieces. A few growing modes are left whatever the lifts. A `CorrectnessWarning` gives the sizes from which they are
common: a damped beam from 64 modes per piece, or from 32 when a piece is thinner than a tenth of the interval, and an undamped
one with such a piece from 48. Below these sizes a few are possible without a warning (seen from 24 modes per piece). A plate
between two circles has some too, from 12 radial modes at a ratio of 0.1 to 64 at 0.9. Use one interval, or fewer modes.
For order 8 and more the choice is `lam=3`, with a `CorrectnessWarning`: on an interval in pieces false growing modes
remain with every level tried (2 to 4), and on one interval at some resolutions.
Order 6 in pieces has them too with every level tried (0 to 4) and gives the same warning; on one interval none was found with `lam=2`.
Between two circles (`cn.Annulus`, `cn.TaylorCouette`) the level is the order of the equation, `lam=4` at order 4, because the
rows of an equation of order $k$ are written there in the polynomials $C^{(k)}$: the taus then take the place of its last rows.
This holds for `dt(q) + lap(lap(q))` too, and for `dt(lap(lap(q))) - lap(lap(lap(q)))` with `lam=6`. The rule is empirical: for
the six other equations of order 6 and 8 that were tried (such as `dt(q) - lap(lap(lap(q)))`) false growing modes remain at some
or most ratios with every level tried (2, 4 and the order). They keep `lam=2`, and a `CorrectnessWarning` says so. The warning
also comes when order 6 is written as an equation of order 4 and one of order 2, but not when these are coupled to another
unknown that evolves, nor for three equations of order 2: write the equation as one there. In the runs measured, the coupled
form grew only at steps of 4e-13 or less. With taus placed by `add_bc`, write a clamped streamfunction between circles as one
equation of order 4 too: as `dt(w) - lap(w) = 0`, `w - lap(q) = 0` with `q = 0` and `dr(q) = 0` it still has false growing
modes, as in 0.5.2, without a warning (measured at ratios of 0.1, 0.3 and 0.5; none in a box). At order 4, with a lower level
false modes grow at most ratios of the radii. At the same $N$ a rate that is not converged is less accurate than with `lam=2`: 4
radial modes more were enough from a ratio of 0.3 on. Take at least $7/\sqrt{\text{ratio}}$ radial modes (23 at 0.1, 50 at
0.02); with fewer, the rates measured were off by 1e-5 to 5e-2 with clamped circles; with `lap(q) = 0` on a small inner circle
they can be wrong altogether and a mode can grow. A `ResolutionWarning` says so. This is measured, not proved: order 4, clamped,
stress-free and mixed walls, 16 to 128 radial modes, 20 ratios from 0.1 to 0.95. Below 0.1, false growing modes remain when a
second derivative is prescribed on the inner circle (a stress-free wall at 0.02): a `CorrectnessWarning` says so, unless the
inner circle is clamped by `q = 0` and `dr(q) = 0`.
Taus you write yourself are kept as written, and a `CorrectnessWarning` tells you. Other equations,
`dt(q) + lap(lap(q))` on an interval among them, keep the Chebyshev lifts.

### Coefficients that vary across the walls

When the coefficient of the highest derivative varies along a Chebyshev direction, as in
`div(mu*grad(q))` with `mu(z)`, the equation is assembled with more rows than it keeps and projected
on the taus' own family, so that the whole product with the coefficient is used.
`plan.explain()` says so.

| Term of highest order | Assembly |
|---|---|
| `div(mu*grad(q))`, `mu*lap(q)`, for a scalar or a velocity | projected |
| `lap(mu*q)` | as in 0.5.2, not projected |
| `mu` constant along the direction, or only in lower-order terms | as in 0.5.2, not projected |
| any of these in an annulus, a shell, a disk or a ball | as in 0.5.2, not projected |

`lap(mu*q)` differentiates the product `mu*q` as one unknown. Projected, it gained growing modes for a
`mu` thin at a wall (933 of 4031 random `mu`, against 8 without), so it is left alone. The 8 have a
`mu` very small inside the domain and grow slowly; raise N there.

Two limits. A coefficient that is very small at a wall where the value is fixed, and rises quickly
from it, must be resolved: with `mu = eps + 1 - z**2` on (-1, 1), take `eps*N**2` above 2, or a
growing mode that the equation does not have can remain. In the expert layer the taus stay where you
lift them: keep `lam=0` (the default) for such an equation, since higher levels gave growing modes
or larger errors in our tests.

## The rank report refuses ill-posed systems

Two checks run before any factorisation:

1. **On the problem**, `pb.explain()` counts, per bounded direction, the differential order of
   the bulk equations, the lifted taus, the boundary conditions and the tau variables. A mismatch
   is shown as `Status: CHECK` (it can be legitimate: pressure gauges, mixed-order systems).
2. **On the discrete system**, each group's structural rank is computed. A system that is not
   square or not of full rank is refused with a `RankError` before the solver is built, instead
   of a "singular matrix" deep inside a factorisation. Forgetting one boundary condition:

   ```text
   RankError: system refused before factorization:
   Unknown coefficient DOFs         24
   Tau DOFs                          2
   PDE equations                    24
   Boundary equations                1
   Structural rank                  25 / 26
   FAIL
   ```

   `plan.rank_report()` and `plan.check()` give the same analysis on demand; `plan.explain()`
   ends with it.

## Watching the taus during a run

`TauWatch(solver, growth_limit=1e3)` records the largest coefficient of each tau variable and
warns, naming the tau, when one grows by more than the declared factor. It does not change the
solver:

```python
import numpy as np
from conatus.expert import (IVP, CartesianCoordinates, Chebyshev, Domain, Field, IVPSolver,
                            TauWatch, discretize, dt, interp, lap)

cs = CartesianCoordinates("x"); x = cs["x"]
u = Field("u", Domain(cs, [Chebyshev(x, 24, (-1, 1), dealias=3/2)]))
pb = IVP([u], name="heat 1D")
pb.add_equation((dt(u) - lap(u), 0))
pb.add_bc(interp(u, x, "left"), interp(u, x, "right"))
solver = IVPSolver(discretize(pb), "RK443", 1e-3)
solver.set_state({u: lambda X: np.cos(np.pi * X / 2)})

tw = TauWatch(solver, growth_limit=1e3)
solver.run(1000, callback=tw, every=10)     # the period is explicit
print(sorted(tw.history))                   # ['tau_x0_1', 'tau_x0_2']: one series per tau
```
