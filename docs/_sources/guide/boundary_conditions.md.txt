# Boundary conditions

Conditions are declared by boundary name, as on paper; Conatus decides how each one enters the
discrete system and prints that decision.

```python
import conatus as cn

m = cn.Model(cn.Box(x=cn.periodic(2.0), z=cn.walls(-0.5, 0.5)), name="convection", Ra=2500, Pr=1)
u, p, T = m.velocity("u"), m.pressure("p"), m.scalar("T")
m.at("bottom", u=0, T=+0.5)             # no slip, hot plate
m.at("top", u=0, T=-0.5)                # no slip, cold plate

os_ = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="Orr-Sommerfeld", Re=1e4, alpha=1.0)
v = os_.scalar("v")
os_.at("walls", "v = 0", "dy(v) = 0")   # conditions as text, on both walls
```

Keywords set an unknown to a value (a number, or a callable of the boundary's coordinates). Text
conditions accept any equation that involves one unknown at that boundary: derivatives
(`dz(T) = 0`), Robin conditions (`dz(T) + Bi*T = 0`), values given by a parameter. Boundary names
come from the geometry ({doc}`geometries`): `walls` stands for both ends.

## How many conditions

Each unknown needs as many conditions as its order along the bounded coordinate, times the number
of walls divided by two. A temperature with $\nabla^2 T$ between two plates needs two; the
Orr–Sommerfeld equation, fourth order in $y$, needs four (two per wall); in a disk, a ball or a
pipe the centre is not a boundary, so a second-order unknown needs one condition at `wall`.
A pressure that only appears under `grad(p)` needs none: Conatus recognises the incompressibility
structure (below).

A missing condition is refused before anything is built:

```python
import conatus as cn

m = cn.Model(cn.Box(x=cn.walls(0, 1)), name="heat", kappa=1.0)
T = m.scalar("T")
m.equations("dt(T) - kappa*lap(T) = 0")
m.at("x=0", T=0)
try:
    m.simulate(N=16, scheme="SBDF2", dt=1e-3)
except cn.errors.BoundaryConditionError as err:
    print(err)
```

```text
T: 1 boundary condition(s) for 2 needed (order 2 along x, 2 wall(s))
  where: at(...) calls: at('x=0', T = 0)
  why:   missing conditions leave the discrete system singular
  fix:   declare 2 condition(s) on T (boundaries: 'bottom', 'top', 'x=0', 'x=1', 'walls')
  docs:  guide/boundary_conditions  (python -m conatus docs guide/boundary_conditions)
```

## What Conatus does with them

Conatus imposes conditions with the tau method: each condition adds one unknown coefficient. It
does not depend on the wall-normal coordinate and may vary along the wall. It enters one equation
multiplied by a fixed polynomial in the wall-normal coordinate. You do not write these terms. They are
placed by one deterministic rule:

- each condition constrains **one** unknown;
- it goes into the equation where that unknown has its **highest order** along the bounded
  coordinate;
- inside that equation, the conditions fill the highest modes in the order you declared them.

`m.explain()` lists every placement:

```text
Boundary conditions -> tau terms (automatic, deterministic):
  T = 0 at walls (left: x=0): tau_T1 lifted into mode N_x-1 of [0] eq0 -- T has its highest x-order (2) there
  T = 0 at walls (right: x=1): tau_T2 lifted into mode N_x-2 of [0] eq0 -- T has its highest x-order (2) there
```

**Incompressibility** is recognised from the structure of the equations, from a divergence
constraint. The pattern is a scalar that appears only under `grad(·)` and has no condition,
paired with the single equation without a time derivative that contains `div(u)`. Conatus then fixes the mean pressure
(`integ(p) = 0`) and adds the divergence correction of the geometry. `m.pressure("p")` only asks
Conatus to check that this structure is there.

## When the rule cannot decide

When the rule cannot decide, Conatus raises an error. Each message names the condition and what to write:

| Situation | What to write |
|---|---|
| the unknown has its highest order in two equations | `m.at(..., into="momentum")`: name the equation that receives the condition |
| a condition involves two unknowns, or none | split it, or write the problem in the {doc}`expert layer <expert>` |
| too many conditions for an unknown | remove one (the extra one would perturb an equation) |
| a scalar condition on one component of a vector unknown | the {doc}`expert layer <expert>`; a stress-free wall is `u=cn.free_slip` (below) |
| an unknown boundary name | one of the names listed by `geometry.boundaries()` |

Writing `lift(...)` yourself in a native model is refused: the placement is Conatus's job, and the
expert layer is there when you want to do it by hand ({doc}`taus`).

## Spurious modes in eigenvalue problems

Truncation creates a few spurious eigenvalues (very large, sometimes unstable). The growing ones of
fourth-order equations such as `dt(lap(q)) - lap(lap(q)) = ...` are avoided on a `Box` by the
placement of the taus ({doc}`taus`). For the others, Conatus does not
filter them with a hidden threshold. `m.eigenvalues(N=64, drift=96, drift_tol=1e-6)` solves the problem again
at 96 modes and keeps only the eigenvalues found at both resolutions within the drift tolerance
(yours, required: it decides which modes are returned); the result says how many were removed. A physical filter is allowed, but it is yours and it is logged:
`res.select(np.flatnonzero(abs(res.values) < 2), why="|c| < 2")`. Worked example: {doc}`../tutorials/01_orr_sommerfeld`.

## Free-slip walls in the native layer

In the native layer (`cn.Model`) conditions are written by boundary name and the taus are
placed for you. A stress-free wall is one declaration on the velocity:

```python
import conatus as cn

box = cn.Box(x=cn.periodic(2.0), z=cn.walls(0, 1))
free = cn.Model(box, name="RB stress-free", Ra=700, Pr=1)
u, T = free.velocity("u"), free.scalar("T")
free.at("walls", u=cn.free_slip, T=0)          # u·n = 0 and dz(u_t) = 0 at both walls

rigid = cn.Model(box, name="RB rigid", Ra=2000, Pr=1)
u, T = rigid.velocity("u"), rigid.scalar("T")
rigid.at("walls", u=cn.no_slip, T=0)           # the same as u=0, named for symmetry

slip = cn.Model(box, name="partial slip", nu=1.0)
u = slip.velocity("u")
slip.pressure("p")
slip.equations("dt(u) + grad(p) - nu*lap(u) = -u@grad(u)", "div(u) = 0")
slip.at("bottom", u=cn.navier_slip(0.1))       # u·n = 0, u_t + 0.1 dn(u_t) = 0 (Navier slip length)
slip.at("top", u=cn.no_slip)
slip.simulate(N=(16, 16), scheme="RK443", dt=1e-3).run(steps=2)
```

For a plane wall of normal $n = e_z$ it is compiled as **one vector condition** on the single
unknown $u$,

$$ B(u) = (I - n n)\cdot\partial_z u + n\,(n\cdot u) = 0, $$

whose normal component is $u_z = 0$ and whose tangential components are $\partial_z u_x = 0$
($\partial_z u_y = 0$ in 3D). It therefore reuses the vector-tau rule unchanged: one vector tau per
wall in the equation where $u$ has its highest $z$-order (momentum), and the divergence tau of the
Cartesian recipe in the continuity equation. For the stress-free Rayleigh–Bénard model of
{doc}`bases` (*Sine/cosine walls*):

```{literalinclude} _check_features.py
:language: python
:start-after: "# [sincos]"
:end-before: "# [/sincos]"
:dedent: 4
```

`m.explain(full=True)` prints the choices; with Chebyshev walls, the taus are:

```{literalinclude} _check_features.py
:language: python
:start-after: "# [sincos-explain]"
:end-before: "# [/sincos-explain]"
:dedent: 4
```

```{literalinclude} outputs/sincos_free_slip.txt
:language: text
:lines: 9-
```

Validation: the Rayleigh–Bénard onset between stress-free
isothermal walls, $Ra_c = 27\pi^4/4$ at $k_c = \pi/\sqrt{2}$ (Rayleigh 1916; Chandrasekhar 1961),
and the exact growth rate of the mode $n = 1$ to $\sim 10^{-12}$ at $N_z = 16$; the same model
text with `cn.walls(0, 1, basis="sincos")` needs no tau at all ({doc}`bases`, *Sine/cosine
walls*).

On curved walls (disk, annulus, pipe, ball, shell) `m.at("wall", u=cn.free_slip)` (or `"walls"`,
`"inner"`, `"outer"`) means $u_r = 0$ and a vanishing tangential traction,
$r\,\partial_r(u_t/r) = 0$, written without any division by $r$ as one vector condition per wall,
$R\,P_t\cdot\partial_r u + K\cdot u = 0$ with $P_t = I - e_r e_r$ and $K = e_r e_r - P_c$ ($P_c$ projects on
the curved tangential directions; along the pipe axis the condition is $\partial_r u_z = 0$). The
taus are those of no-slip. Checks: a solid-body rotation is
a steady solution (drift $4\times10^{-15}$ in the ball, $2\times10^{-14}$ in the shell over 100 steps,
while no-slip does not even admit it), Stokes decay rates match their Bessel closed forms to
$2\times10^{-12}$ (disk, pipe, ball), $8\times10^{-13}$ (annulus) and $10^{-10}$ (shell). The rank report flags the rigid rotations (groups $\ell=1$ or
$m=0$): a physical kernel, angular momentum is conserved with stress-free walls.

## The divergence tau of incompressible flow

Between two walls the continuity equation of an incompressible model receives the last velocity
tau. It stands in the last wall mode only, so its coefficient $c$ is a choice of the
discretization, not of the problem. Viscosity damps its feedback on the momentum equation while

$$ \frac{S}{c} = \frac{1}{c}\,\frac{b\,L\,(kL)^2}{V N^3} \lesssim 4, $$

with $L$ half the distance between the walls, $N$ the wall modes, $k$ a horizontal wavenumber, and
$b$, $V$ the factors of `div(u)` and `lap(u)` as written. In a model without dimensions
$S = Re\,k^2/N^3$. Conatus keeps $c = 1$ while $S \le 2.5$ at the largest wavenumber of the grid and
takes $c(k) = 1 + S(k)/2.5$ otherwise; `explain(full=True)` gives the
value. The bound is measured, not derived: in 400
random channels between flat walls ($N$ = 12 to 65) the lowest growing mode is at 4.7 for $N$ = 12 and at 6.5 for $N \ge 17$.

The viscosity may be written with any function of parameters and given fields (`sqrt(Pr/Ra)`, `nu*rho`): it is
evaluated at the values of the run. When it cannot be, or when there is none, $c$ stays 1 and a
`CorrectnessWarning` says so.

The total viscosity counts, implicit and explicit together. An explicit viscous term with a factor that varies
in time or holds an unknown has no value beforehand: $c$ then allows for a total down to 1/100 of the implicit
viscosity. The `CorrectnessWarning` that follows names the term and, if your total falls lower, the factor $f$
to write in `f*div(u) = 0`.

A viscosity that varies counts by its smallest value on the grid. This was measured with a zero or a small
value inside the channel ($2z^2$, $2(z-0.5)^2$). A viscosity that is zero at a wall is the subject of the next section.

Up to version 0.5.2 some smooth positive coefficients, $e^{2z}$ for one, gave growing modes to the implicit
diffusion `div(mu*grad(q))` itself, of a scalar as of a velocity, whatever $c$. The whole product with the
coefficient is now used, and none was found in 4337 random smooth profiles. A coefficient very small at a wall
is another matter: it has to be resolved there.

Two cases keep $c = 1$ whatever $S$: the spherical shell, and a problem whose taus you write
yourself (IR, translated Dedalus script; the ready problems of `cn.problems` have the coefficient). There, check a long run against one with more wall modes.

## A diffusion coefficient that is zero at a wall

Whether you can give the value of $q$ at a wall where its diffusion vanishes depends on the form of the
equation. Take $s$, the distance to the wall:

| Equation | `q = 0` at the wall |
|---|---|
| `dt(q) - div(mu*grad(q)) = 0`, $\mu = s$ | refused: no solution of finite dissipation takes a given value |
| `dt(q) - mu*lap(q) = 0`, $\mu = s$ | accepted, and spectrally accurate |
| `dt(q) - mu*lap(q) - p*dz(q) = 0`, $\mu = s$, $0 < p < 1/2$ | warning with the size of the error to expect: right, but it converges slowly |
| the same, $p < 0$ (the drift enters) | no growing mode between flat walls if $N$ resolves the wall where the drift leaves; on a curved wall a warning from about $p = -10$ on: modes grow, see below |
| the same, $1/2 \le p < 1$ | refused: the equation holds the value, polynomials do not reach it |
| either form, $\mu = s^2$ | warning: the equation itself gives the wall value |
| `dt(q) - mu*lap(q) - p*dz(q) = 0`, $\mu = s$, $p \ge 1$ | refused, like the first line ($p = 1$) |
| `dt(q) - div(mu*grad(q)) = 0`, $\mu = s^{1.5}$ | warning: growing modes are possible (powers 0.7 to 2, not integer); below 0.7 the warning of a slow convergence |

In the first case the answer is wrong at every resolution, and between flat walls the discrete problem has modes
that grow like $N^2$. Write `dz(dz(q)) = 0` at that wall instead, or `lap(q) = 0` on an annulus, a shell, a disk or a ball.
`dz(q) = 0` gives the same solution, but its error falls only like $1/N^2$: 3 % with $N = 24$ where the second derivative
gives 0.01 %. With $\mu = s^2$ the condition
is right only if the initial state and the sources agree with it at the wall.

With the drift $p$ the solution varies like $s^{1-p}$ near the wall. For $p < 1/2$ the error is about
$4 N^{-2(1-p)} / (1 - 2p)$ of the answer (a rough figure): 2 % at $p = 1/4$ and 40 % at $p = 0.45$ with $N = 64$. Two
numbers of modes look converged long before the answer is. For $p \ge 1/2$ the discrete problem gives another solution,
or modes that grow. A coordinate where the solution is smooth cures both: with $s = x^2/4$, $s q'' + q'/2$ is $q_{xx}$.

The conditions on a derivative alone, with $\mu = s$ and the same drift $p$ (positive: it leaves the domain):

| | `dz(q) = 0` | `dz(dz(q)) = 0` |
|---|---|---|
| $1/2 \le p \le 10$ | right, error like $1/N^2$ | right |
| $10 < p < 20$ | warned: modes may grow, from an N that depends on $p$ | right |
| $p \ge 20$ | refused: modes that grow like $N^2$ | right |
| $p < 0$: the drift enters, the equation needs the value | another problem, where the wall value follows the source: give the value (on a curved wall read the limit below first) | refused or warned |

For another profile $p$ is replaced by $D = s\,b/\mu(s)$ at the distance that $N$ modes see, $s$ from $8/N^2$ to $20/N^2$ of the
interval, with $b$ the drift. With $\mu = s^2$ this is $b N^2/20$: a drift of $10^{-9}$, the residual of a velocity solver, is
harmless, $b = 1$ is refused from $N = 24$ on. With $\mu = d + s$ or a constant $d$, small but above zero, more modes help, and a warning
gives their number.

`dz(dz(q)) = 0` leaves the solution as the equation makes it, which needs no condition where the drift leaves. On a curved wall,
where the library has no second radial derivative at a point, `lap(q) = 0` does the same. With $\mu = s^2$ and a weak drift the approach to the steady state is slow (time $1/b$ and more): nothing grew in runs of
12000 steps, but the slowest were still far from that state. If the
coefficient of `dt(q)` vanishes at the wall as well, the equation itself says $q' = 0$ there: with $p < 0$ the condition
`dz(q) = 0` then fixes nothing, and it is refused (from $p = -1.65$ down) or warned (from $-1$).

If the equation of $q$ also holds the wall derivative of another unknown $w$, the verdict is the same as without it, unless
$q$ comes back through $w$ with as many derivatives as in its own drift: `lap(q)` in the equation of $w$, or a $w$ that has
no diffusion. A warning then says that this was not decided: compare the largest rate for two numbers of modes. A scalar
unknown that stands for a flux or a gradient, `w - mu*dz(q) = 0`, is replaced by its definition before the check.

A flux `mu*dz(q) = 0` with $\mu = 0$ at the wall is no condition: every smooth $q$ meets it, and only its rounding is left in the
discrete problem. A `CorrectnessWarning` names the wall, and a run is refused (`RankError`) when this rounding can move the
solution. It is refused even where the largest rate happens to be right: with $\mu = \sin z$ and 24 modes this rate was 80,
and -1.35, the right one, with the same $\mu$ written $2 \sin(z/2) \cos(z/2)$. Write `dz(dz(q)) = 0`
(without a drift, or with one that leaves the domain there); `dz(q) = 0` does not grow either but is less accurate, up to 9 % off
on 24 points. Where the drift enters, give the value of `q`; on a curved
wall (an annulus, a disk, a pipe, a shell, a ball) a strong drift that enters also needs a coefficient above zero
there, see the limit below. On a curved wall, write `lap(q) = 0` in place of `dz(dz(q)) = 0`.

The other cure is a coefficient $d$ above zero at the wall, large enough for the grid: $N^2 d / (b L) \ge 8$, with $b$ the drift
that leaves and $L$ the distance between the walls. With $\mu = d + s$ a value imposed there was then within 0.3 % after
12000 steps ($b$ from 1 to 40), with four times less it was 2 to 90 % off. This is the error against the equation with $d$.
The constant also moves the solution itself: with $N^2 d / (b L) = 8$ and $N = 64$ by about 1 % for $b = 12$, by up to a third for a
weak drift that enters. Compare two values of $d$.

A value is the right condition where the drift enters. On a curved wall (an annulus, a disk, a pipe, a shell, a ball) the discrete problem can still have modes
that grow there, when the coefficient at the wall is zero or small. The equation has none: its rates are negative. With $d$ the coefficient at the wall, $b$ the
speed of the drift across it and $L$ the distance between the walls (the radius of a disk, a pipe or a ball), a warning comes while $N^2 d / (b L) < 1.25$ (2.5 where
another unknown may change the drift):

- $d > 0$: more modes cure it, from about $\sqrt{1.25\,b L/d}$ on, and so does a larger $d$. The warning gives both numbers. For $b = 1$ and
  $L = 1$ the limit is $d = 3 \cdot 10^{-4}$ with $N = 64$; for $b = 30$ it is $9 \cdot 10^{-3}$.
- $d = 0$: more modes never cure it. This is a fault of the discretisation, not a layer that your grid should resolve. With $\mu = s$ it takes a strong drift ($b$ above about 10), with $\mu = s^2$ or $s^3$ any drift is enough
  once $N$ is large. Add a constant of about $b L/N^2$ to the coefficient. It moves the solution in proportion: for $\mu = s^2$ and $b = 1$ by 2 %
  with $N = 24$ and 0.3 % with $N = 64$.

This was measured with $N$ up to 96. Above, the limits follow from the scaling and were not measured (above 64 in a shell and a ball). A run may be right with an implicit step; the rates are not.

Between flat walls look at the other wall, where the drift leaves. If the coefficient $d$ there is too small for the grid, modes grow as well, and **the build says
nothing**. With $\mu = 0.0068$ everywhere, $b = 10.1$ and $N = 24$ the largest rate was 3351 instead of -236. In 994 cases (one interval with a value at both
ends, $N$ from 12 to 96, $b$ from 0.01 to 100) growth without a message at the build came only with $N^2 d / (b L)$ below 1.8. Above it nothing grew when the drift enters where the
coefficient is zero. For a constant coefficient we measured what speaks later: every run that grew warned at its start that it was under-resolved, and `eigenvalues()` warns.
Raise $N$ until both are quiet.

On a half line (`cn.half_line`) a value imposed adds no growing mode, and the limit is $p = 1$: the value is refused from there on (so for the
first row), and warned for $0 < p < 1$, where the error falls only like $N^{-(1-p)}$: 23 % at $p = 0.6$ with $N = 32$.

A coefficient that is small there without being zero needs a grid that resolves its layer. With $d$ the distance
over which it doubles and $L$ the distance between the walls, Conatus warns when $N^2 d / L < 2$ and gives the
number of modes to use. Over 4031 random profiles between flat walls no growing mode was found above 1.63. The warning can also come
where nothing grows. A coefficient that is thin inside the domain is not looked at.

A factor on the whole equation, or on the condition, does not change the verdict.

The check reads the coefficients at the values of the run, in `simulate`, `solve` and `eigenvalues`, and at each
point of a parametric pencil: between two flat
or mapped walls, at the walls of an annulus or a shell, and at the outer wall of a disk or a ball (never at
$r = 0$). A condition that
mixes the value and the derivative, such as `q - dz(q) = 0`, gives warnings, not a refusal. On a joined
interval, `cn.walls(a, c, b)`, $N$ and $L$ are those of each piece, and a small or zero coefficient at an
interface gives a warning too. On mapped and curved domains it reads coefficients given as functions, not as
arrays. It does not see a coefficient that depends on time or on an unknown, nor equations of order above two,
nor nonlinear or coupled steady problems: compare two numbers of modes there. A steady linear problem gets the
refusals and the warnings of a slow convergence and of a power that is not an integer, not the others, and
no refusal when all its conditions are at the degenerate wall
(Lane-Emden, `f = 1` and `dr(f) = 0` at `r = 0`), where the value chooses the smooth solution.

## Interfaces, half lines and the whole line

On a compound interval (`cn.walls(a, c, b)`) you declare the wall conditions only. For each
unknown of order $q$ the native layer adds, at every interface, the continuity of the value and
of the derivatives up to $q-1$, written with one-sided traces, and gives each piece $q$ tau terms
in its last modes; `explain()` lists them (see {doc}`bases`). Where a given coefficient jumps,
the fluxes of the divergence form replace the highest derivatives, or the model is refused
({doc}`compound_intervals`). In the IR the same conditions read

```python
import numpy as np
from conatus.expert import (LBVP, CartesianCoordinates, CompoundChebyshev, Domain, Field, diff,
                            discretize, interp, lap, lift)

cs = CartesianCoordinates("x"); x = cs["x"]
b = CompoundChebyshev(x, (24, 24), (-1, 0.0, 1), dealias=1)     # two pieces, interface x = 0
D = Domain(cs, [b])
u, f = Field("u", D), Field("f", D)
t01, t02, t11, t12 = (Field(name, D.without(x)) for name in ("t01", "t02", "t11", "t12"))
pb = LBVP([u, t01, t02, t11, t12], name="Poisson on two pieces")
pb.add_equation((lap(u) + lift(t01, b, -1, piece=0) + lift(t02, b, -2, piece=0)
                 + lift(t11, b, -1, piece=1) + lift(t12, b, -2, piece=1), f))
pb.add_equation((interp(u, x, 0.0, side="above") - interp(u, x, 0.0, side="below"), 0))
pb.add_equation((interp(diff(u, x), x, 0.0, side="above")
                 - interp(diff(u, x), x, 0.0, side="below"), 0))
pb.add_equation((interp(u, x, "left"), 0))
pb.add_equation((interp(u, x, "right"), 0))
sol = discretize(pb).solve({f: lambda X: -np.pi**2 * np.sin(np.pi * X)})   # u = sin(pi x)
```

and a trace at an interface without `side=` is refused (it is one-sided there). The banded solver
keeps, for each piece, as many pinned columns as that piece has taus (otherwise its banded part
would split into non-square blocks).

`cn.half_line(...)` has one wall (`"wall"`): an equation of order $q$ takes $q/2$ conditions
there, exactly like the radial axis of a disk. `cn.line(...)` has no boundary: a condition on it
is refused (`no boundary`), and so is a trace at $\pm\infty$ in the IR (the Hermite functions
decay; there is nothing to impose).

## Boundary values that depend on time

`t` is the time of a time-dependent model. A boundary value may be any expression of `t`, the
parameters and the given fields, written as text or as a function of `t`:

```python
import numpy as np
import conatus as cn

m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="moving walls")
u, T = m.scalar("u"), m.scalar("T")
m.given(S=lambda x: np.sin(x), C=lambda x: np.cos(x))
m.equations("dt(u) - lap(u) = 0", "dt(T) - lap(T) = 0")
m.at("bottom", u="S*cos(t) - C*sin(t)",          # sin(x - t): separable form with given fields
     T="cos(t)")                                 # keyword value as text
m.at("top", "u = 0.5*sin(2*t)",                  # condition text
     T=lambda t: np.exp(-t))                     # numpy functions of t build the expression
m.simulate(N=(16, 16), scheme="RK222", dt=1e-2).run(steps=2)
```

A function of `t` **and** of coordinates (`lambda x, t: np.sin(x - t)`) is refused with the
separable form to write instead: a coordinate itself is not smooth data on a periodic axis. `t` in
an implicit term (`t*u` on the left) or in a model without `dt()` is refused. Such values are
imposed by default with the stage values that the scheme gives for $g'(t)$, exact here
(`bc_time="auto"` → `"rk"`), so that the Runge–Kutta schemes keep their order (RK443 2.8 instead
of 2.0 with $g$ at the stage times). `bc_time="stage"` and `bc_time="step"` are the other
conventions. See {doc}`timesteppers`. In the expert layer the same holds for
`pb.add_bc((interp(u, y, 0), cos(t)))` with `IVPSolver(..., time_parameter="t")`.

On a disk, an annulus, a pipe or a sphere, a given field of the wall coordinate used in a wall
condition (`m.given(g=lambda phi, r: ...)`, `m.at("wall", "T = g")`) is replaced by its trace at the
wall, evaluated from its function (exact, listed by `explain()`); under a derivative (`dr(g)`) it
is refused: declare the wall value as a function of the other coordinates.
