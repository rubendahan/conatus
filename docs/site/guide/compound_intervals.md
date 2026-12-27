# Compound intervals and interfaces

`cn.walls(a, c, ..., b)` splits a bounded axis into pieces $[a, c], \dots$, each with its own
Chebyshev series and its own size (`N=(N_1, N_2, ...)` along that axis). You declare the wall
conditions at $a$ and $b$ only. At every interface Conatus writes the matching conditions itself,
gives each piece $q$ tau terms in its last modes, and lists them in `explain()`. This page states
the rule it uses and what it refuses.

## The interface rule

For an unknown $u$ of order $q$ along the axis, the equation that receives the conditions of $u$
decides the rule at each interface $c$:

- **Every coefficient of that equation is continuous at $c$** (the default): $u$ and its
  derivatives up to order $q-1$ are continuous.
- **A coefficient jumps at $c$** (its two one-sided values differ): the equation must be in
  divergence form, and the fluxes replace the highest derivatives. For
  $\partial_x(k\,\partial_x u) = f$ the conditions are $[u] = 0$ and $[k\,\partial_x u] = 0$; for
  $\partial_x^2(k\,\partial_x^2 u) = f$ they are $[u] = [\partial_x u] = 0$,
  $[k\,\partial_x^2 u] = 0$ and $[\partial_x(k\,\partial_x^2 u)] = 0$. In general, if the equation
  reads $\partial_x(H_1) + R_1$, $H_1 = \partial_x(H_2) + R_2$, ..., down to a flux $H_p$ of order
  $q - p$ in $u$, the conditions are the continuity of $u$ up to order $q - p - 1$ and of
  $H_1, \dots, H_p$. This is the weak form of the equation: $\partial_x H_1$ is bounded, so $H_1$
  has no jump, and so on inwards.

A coefficient is whatever multiplies the unknown, however it is written: a given, a user function
`K(s)` of a continuous field, `11 + 9*sign(s)`, `dx(u)/r`, a product of factors. The jump is
measured on its values: Conatus evaluates the coefficient on a small window on each side of the
interface (as wide as the distance to the nearest grid node) and compares the two one-sided limits
with its size there. A relative difference above `conatus.model.interfaces.LIMIT_RTOL` = 1e-10 gives
the flux condition, which is also right for a continuous coefficient; a refusal (below) needs a
jump above `JUMP_RTOL` = 1e-6 that is still there on a window ten thousand times narrower. Where the
equation differentiates a coefficient twice or more, a jump of its derivative (a kink) counts as
well (against the size of the coefficient itself, on windows where the rounding error of the
derivative is small).
`explain()` says which coefficients were found to jump or to be continuous, and the
conditions that follow.

In a system, the condition of one unknown decides which of its derivatives jump, and the others
follow: with `dx(k*dx(u)) = 0` and `dx(dx(v)) + dx(dx(u)) = 0`, $\partial_x u$ jumps with $k$, so
$\partial_x v + \partial_x u$ is continuous, not $\partial_x v$.

```python
import numpy as np
import conatus as cn

K = 10.0
m = cn.Model(cn.Box(x=cn.walls(-1, 0, 1)), name="two materials")
m.scalar("u")
m.given(k=lambda x: np.where(x < 0, 1.0, K))   # conductivity 1 | K
m.equations("dx(k*dx(u)) = 0")
m.at("x=-1", u=0)
m.at("x=1", u=1)
sol = m.solve((24, 24))
X = sol.coordinate("x")
exact = np.where(X < 0, (X + 1) * K / (K + 1), K / (K + 1) + X / (K + 1))
print(f"u(0) = K/(K+1); max error {np.max(abs(sol.grid('u') - exact)):.1e}")
print(sol.explain())          # the interface conditions imposed, flux k*dx(u) included
assert np.max(abs(sol.grid("u") - exact)) < 1e-12
```

The heat equation `dt(u) - dx(k*dx(u)) = 0` and the eigenvalue problem
`s*u - dx(k*dx(u)) = 0` follow the same rule. With $k = 1 \mid 4$ on $[-1, 0, 1]$ and
$u(\pm 1) = 0$ the modes are $\sin(s(x+1))$ below and $2\cos(s/2)\sin(s(1-x)/2)$ above, with
$\cos s = -2/3$ or $s = 2\pi n$, decay rates $s^2$.

## Parameters and data that change

One compiled problem serves other parameter values: `discretize(params=...)`, Newton, a
continuation, `parametric(over=...)`. Refusals are judged at the values used, so
`(1 + a*K(s))*dx(dx(u)) = f` is solved at `a = 0`, and judged again at each new value or new data: at
`a = 9` it is refused with the value named. In divergence form the flux condition is chosen as soon as
the coefficient jumps at another value of its parameters, so `dx((1 + a*K(s))*dx(u))` is right from
`a = 0` on. That other value is a single sample: a jump that appears only in special cases, such
as `K(s - p)` at `p = 0` or a threshold in `p`, is refused when the new value is used ("the interface
conditions of the compiled problem do not hold for p = 0"); compile the model for that value
(`m.solve(N, p=0)` does).

A given may be replaced by values on the grid (`FieldData`). Its one-sided values are then those of
its interpolant on each side. When the data are not resolved, a difference of the two sides within
the truncation error (ten times the sum of the last quarter of the coefficients) cannot be told from
a jump: it is taken as zero, and a `CorrectnessWarning` gives its size when a condition depends on it.
This has a limit: a jump is compared with the largest value of the data, their mean included, so one
smaller than 1e-6 of it is neither refused nor warned. A jump of 1 in data with noise 0.1 is seen on a
mean of 1e6, and lost without a message from 2e6 on. Remove a large constant from data that
are differentiated.

## What is refused

A `BoundaryConditionError` names the coefficient and the interface when the form of the equation
gives no sound rule:

- **a derivative of the jumping coefficient** outside a divergence:
  `k*dx(dx(u)) + dx(k)*dx(u) = 0` is the product rule expanded by hand; `dx(k)` is a Dirac mass
  at the interface, which each piece drops. Write `dx(k*dx(u)) = 0`.
- **a jumping coefficient on the highest derivative without a divergence**: `k*dx(dx(u)) = f`
  could mean the flux `k*dx(u)` continuous (divergence form) or `dx(u)` continuous (the equation
  taken literally, $u'' = f/k$); they give different solutions. Write the divergence form, or
  divide by $k$.
- **a source or an explicit flux that jumps**: `dx(k)` as a source is a given jump of the flux, and
  `explicit(dx(k*u))` or `dx(k*u*u)` would need an explicit or nonlinear interface condition.
- **a derivative of a coefficient that jumps beside the interface**, nearer than the first grid node
  (`dx(dx(u)) = dx(K(s - 1e-5))`), or changes there in a layer much thinner than that distance: the
  grid sees the jump at the interface. Put the breakpoint where the jump is. A layer
  that is not so thin is accepted and not resolved: with `K = tanh(s/d)`, $d$ from 1/20 to 1 times that
  distance, the solution is wrong by 100 to 70 %, without a message.
- terms of order above the flux order outside the divergence, a flux that holds the eigenvalue or
  `dt()`, a nonlinear flux, and a vector unknown (`UnsupportedError`).

A coefficient that depends on the unknown (`dx(K(u)*dx(u))`) is taken continuous, because the
unknown is; `explain()` says so, and `sign(u)` under a derivative is warned, since it is wrong if the
sign changes at the interface itself. A coefficient of the time $t$ is evaluated at a few times.

A jump in a coefficient of a lower-order term only (`dx(dx(u)) + c*dx(u) = 0` with $c$ jumping)
keeps the default rule: the highest derivative has a continuous coefficient, so $\partial_x u$ is
continuous.

```{note}
Up to 0.5.0 the default rule was applied whatever the coefficients: the example above gave
$u(0) = 1/2$ instead of $K/(K+1)$ with a zero residual and no warning (fixed in 0.5.1).
Up to 0.5.2 only the given fields were looked at: the same jump written as a function (`K(s)`,
`sign(s)`) still gave $1/2$, and in a system the jump of $\partial_x u$ was ignored in the
conditions of the other unknowns (fixed in 0.5.3).
```

## In the IR

`CompoundChebyshev` (expert layer) writes nothing: you add the interface conditions with
one-sided traces `interp(e, x, c, side="below")` / `side="above"` and lift their taus with
`lift(tau, basis, -k, piece=p)` (example in {doc}`boundary_conditions`). For a coefficient that
jumps, the second condition is the jump of the flux,
`interp(k*diff(u, x), x, c, side="above") - interp(k*diff(u, x), x, c, side="below")`.
