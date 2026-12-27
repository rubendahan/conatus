# Resolution

The resolution report says, for each unknown and each direction, whether the spectral
coefficients have decayed, and how many modes a target accuracy would need.

```python
import numpy as np
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(16, 24), scheme="RK443", dt=5e-4)
sim.initial(T=lambda x, z: -z + 1e-3 * np.cos(np.pi * x) * np.cos(np.pi * z))
sim.run(steps=10)
rep = sim.plan.resolution_report(sim.solver, velocity="u")   # a simulation, an LBVP solution, or data
print(rep.explain())
rep.ok                          # complete, and every (variable, direction) resolved
rep.complete, rep.unmeasured    # every variable measured? the ones the state lacks
rep.recommend(target=1e-10)     # suggested resolutions; the plan is unchanged
rep.entry("T", "z").modes_for(1e-12)
```

A state that lacks a variable of the plan (an empty mapping, or only some of the fields) gives an
incomplete report: the missing variables are listed in `rep.unmeasured`, the headline says
"INCOMPLETE" (or "NOT MEASURED" when nothing was measured), and `rep.ok` is False. Tau variables
and variables without a spectral direction are not counted. An array whose shape is not the
variable's on the plan is refused with the expected shape.

For each variable and each direction, the report measures the **spectral tail** of the
coefficients:

- the mode number is the polynomial degree (Chebyshev, Legendre, Jacobi) or $|n|$ (Fourier; ±n
  merged, Nyquist excluded);
- the envelope $e[m]$ is the maximum of $|c|$ over the other axes and components, made
  monotone from the right;
- the **tail** is $E[M-n_\text{tail}]/E[1]$ with
  $n_\text{tail} = \max(2, \lceil 0.1 M\rceil)$: $E[1]$ is the largest coefficient above mode 0,
  so a constant added to the field does not change the tail; a field whose variation is below
  `conatus.ir.tails.VARIATION_FLOOR` = 1e-12 of its mean is a constant to rounding (tail 0).

All thresholds are named constants of `conatus.resolution`, and each report prints them:

| Verdict | Tail |
|---|---|
| resolved | ≤ `TAIL_TARGET` = 1e-8 |
| marginal | ≤ `TAIL_MARGINAL` = 1e-4 |
| under-resolved | above |

The decay rate σ is fitted on the last half of the modes above the round-off floor. The **"how
many modes?"** estimate gives the smallest size whose predicted tail reaches the target. Its
stated assumption: the fitted exponential decay continues beyond the resolved modes.
`cn.resolution.estimate_modes(coeffs, basis, target=...)` does the same for one array.

The report also gives:

- the dealias factor of each basis;
- when a velocity and `dt` are known, the advective CFL number $\Delta t\,\max\sum_i |u_i|/\Delta
  x_i$. It estimates a stability-limited time step. Estimate the integration error separately.

### Data that do not fit a gauge constant

A problem that fixes an unknown only up to a constant (Neumann conditions, a pressure) is closed by
a gauge constant, `lap(p) + tc = f` with `integ(p) = 0`. The problem has a solution only when the
data satisfy a compatibility condition, and `tc` is what is missing. After a boundary-value solve
its size is read against the largest varying term of its equation:

| Size of the constant | What is said |
|---|---|
| rounding | nothing |
| ≤ `SOLVE_TAIL_TOL` = 1e-4 | named in `sol.explain()`, no warning |
| above | `CorrectnessWarning`, and a line in `sol.explain()` |

Such a constant has two possible causes, data that are incompatible or data that the resolution
does not hold; if it falls when N is raised, it was the resolution. An incompatibility smaller
than 1e-4 is therefore only named in `sol.explain()`.

The check has limits. A problem written in first order (`T' = q`, `q' + tc = g`) is named in
`sol.explain()` only, without a warning, whatever the size. Not covered, so that neither a warning
nor `sol.explain()` shows the defect:

- time stepping;
- a constant that is a term of a depth-integrated equation;
- a constant whose value depends on an integral condition of another unknown: its gauge, or a given
  flow rate;
- a constant that depends on a coordinate and is added to a wall condition;
- a defect in an equation whose terms are all below 1.4e-14 of the largest datum of the problem.

In these cases look at the value of the constant yourself.

A recommendation such as "increase Nz from 24 to ~36" is text. The report leaves the plan, the
bases and the solver unchanged (tested).

For example, $\tanh(10x)$ on 24 Chebyshev polynomials is reported under-resolved with an
estimate of about 170 modes; $\sin(\pi x)$ on 32 is resolved, with no recommendation.

Tau variables are skipped unless `include_taus=True`. Polar and spherical plans are refused with
`UnsupportedError` rather than approximated.

### Coefficients that the data do not determine

`dz(rho)/rho` is known less well than `rho`. The derivative of given data is known to the rounding of their largest value,
and to what their series loses by stopping at N; the division amplifies both where `rho` is small. Conatus moves
the coefficients by that much, solves again, and compares. Above 1e-8 a `CorrectnessWarning` gives the
error and the terms concerned. Above a limit the result is refused (`RankError`):

| Result | Refused from | Why this limit |
|---|---|---|
| a direct solve | 3e-4 of an unknown | the answer is final: from this figure the measured errors reached 1e-4 and more |
| eigenvalues | 1e-2 of the largest rate judged | an error above 1 % of the rates can hide whether a slow mode grows |
| a time run | 1e-1 of an unknown or of the rates | the error grows with the length of the run, which is not known when the solver is built: the warning gives it per unit of time. Every run that blew up because the data vary by a large factor was above |

Write `dz(log(rho))` in a box, or give the ratio itself as data: neither has this error. The figure is an estimate, and it
does not contain the error of a solution that is not resolved: compare two resolutions for that. At a wall where the diffusion
vanishes it says nothing about false growing modes: for `div(z**1.25*grad(q))` with `q = 0` it was 0.002 beside a growth rate
of 887 that the equation does not have. There, follow the warning that names the wall ({doc}`boundary_conditions`).

An unknown that is exactly zero because two terms cancel, as in `dz(rho)/rho*u + 5*u` with `rho = exp(-5*z)`, is refused
at any density ratio: what is computed for it is only the error of the coefficient. Leave these two terms out.
