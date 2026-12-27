# Changelog

All notable changes to Conatus.

## [Unreleased]

## [0.5.3] - 2026-12-27

A correctness release. It corrects the wrong results published as known issues of 0.5.2 and others found
since, most of them given without a warning. If you ran incompressible flows between walls, variable
diffusivities, streamfunction equations or stability problems with 0.5.0 to 0.5.2, read the first section:
each entry says which runs to repeat.

Time stepping

- **Incompressible flow between plane walls no longer grows on a grid that is fine along the walls** (first
  known issue of 0.5.2). The term that closes the continuity equation now follows the viscosity and the grid.
  In 400 random channels none grows; 154 did before. The workaround `0.01*div(u) = 0` is no longer needed
  and does no harm. Ready-made models such as `cn.problems.native.channel` are corrected too.
  *Repeat:* channel, Couette and convection runs with Re k^2 / N^3 above 3 (k the largest wavenumber along
  the walls, N the points between them, lengths in half-gaps). Affected: 0.5.0 to 0.5.2.
- **Diffusion or viscosity that varies strongly between two walls no longer grows** (known issue of 0.5.2). The
  whole product with the coefficient is now used, in the equations and in the conditions at the walls.
  *Repeat:* runs where the largest value of the coefficient is more than 6 times the smallest. Resolved
  results move within their truncation error. A coefficient that is very small at a wall and rises quickly there can still
  grow on a coarse grid; a `CorrectnessWarning` says from which N it stops. Affected: 0.5.2; earlier versions were not measured.
- **Rayleigh's equation for a shear flow no longer has a false mode faster than the true one.** With `U = sin(y)`
  between walls at -pi and pi and `alpha = 0.4`, 0.5.2 found a growth of 0.40 to 0.43 for 0.3187 and set it aside with a warning. For a
  flow that has no discrete mode (inviscid Couette flow) `drift=` now refuses ("removed every mode") or warns; 0.5.2 returned
  values without a word. *Repeat:* inviscid stability results. Affected: 0.5.2;
  earlier versions were not measured.
- **A boundary condition with a varying coefficient no longer makes a diffusion grow** (known issue of 0.5.2),
  between two walls (`mu*dz(q) = 0`, a stress, an integral) and on a half line. The condition imposed is the
  one written. *Repeat:* runs with such a condition. Affected: 0.5.2; earlier versions were not measured.
- **A flow that grows with the distance, on a half line or a line, no longer makes the solution explode**
  (known issue of 0.5.2). *Repeat:* runs with a term such as `y*dy(q)` on these axes. All
  results on a half line move within their truncation error. Affected: 0.5.2;
  earlier versions were not measured.
- **Streamfunction and wall-normal velocity equations no longer grow at small time steps** (known issue of
  0.5.2), between plane walls and between two circles. `optimal_gain` of such a model now agrees with the
  velocity and pressure form. *Repeat:* every run of `dt(lap(q)) - nu*lap(lap(q)) = ...` with q and its
  normal derivative given at a wall. A checkpoint of such a run made by an earlier version is refused. On walls in several pieces the slowest
  rate is less accurate at the same number of modes while it is not converged. Some forms keep false growing modes (order 6 in several
  pieces, order 8, tau terms written by hand, two equations of order 2 between two circles): see the known limitations.
  Affected: 0.5.2; earlier versions were not measured.
- **Fourth-order diffusion between two circles, and a beam with a viscous damping, no longer grow at small time steps** (known
  issues of 0.5.2). This was measured, not proved: between two circles no growing mode was found at 20 ratios of the radii from 0.1 to
  0.95. More modes are needed there for the same accuracy, about 4 more from a ratio of 0.3 on. A beam on walls in several pieces, a
  plate between two circles and most equations of order 6 and 8 between circles keep some growing modes: see the known limitations.
  *Repeat:* runs with these equations. Affected: 0.5.2; earlier versions were not measured.
- **Very small time steps no longer lose digits** (known issue of 0.5.2). Each factorization is checked, and done again with
  full pivoting when it is not accurate; if that is not enough, a warning gives the error or the run stops. Equations
  divided by their variable diffusivity (`r*dt(q) - lap(q) = 0`) were 10 to 40 % off with a diffusivity of 1e-4 to
  1e-8. In 188 random models chosen because
  they fail in one of our versions, 357 of 1852 solves were wrong in 0.5.2 and none is now; 2 adjoint solves of one model still are. Many runs change in their last digits. A step takes 16 to 20 % longer in 3-D and on fine grids, 7 to 10 % on small
  2-D grids. *Repeat:* runs
  where nu dt / h^2 is below 1e-8 (h half the gap), or below 1e-6 for a streamfunction equation with stress-free
  walls; at larger values too with a magnetic field, a rotation or several coupled scalars. Affected: 0.5.2; earlier versions were not measured.
- **`CNLF2` returns the right pressure in long runs, which no longer stop** (known issue of 0.5.2). *Repeat:* any use
  of the pressure of a `CNLF2` run of more than 400 steps, and the whole run in an annulus, a disk or a
  ball. Affected: 0.5.1 and 0.5.2.
- **Adaptive time steps keep their tolerance after a restart** or when the controller is made during a run, or when the
  start is a very small perturbation (known issue of 0.5.2). A restarted run takes the steps of the
  uninterrupted one. A step that gives NaN is taken again with a smaller `dt`. *Repeat:* adaptive runs with
  a pressure that were continued from a checkpoint, and those started from a very small perturbation. Affected: 0.5.2; earlier versions were not measured.
- **A given factor that does not decay is right in an explicit or nonlinear term on a line and a half line** (known issue of
  0.5.2). `explicit(c*y*dy(q))` was 2 to 8 % off on a half line after 3000 steps, whatever N, and 1e-4 to 3e-3 on a line; it is now
  4e-10 to 2e-8 off at N = 64. *Repeat:* runs with such a factor on these axes. Affected: 0.5.2; earlier versions
  were not measured.
- **In a spherical shell, the derivative of a product is complete when a component of the product is zero** (known issue of
  0.5.2). Such products come from a radial, zonal or meridional flow or from a coefficient `a(r)`; in an implicit term they
  lost curvature terms, like the `2/r` of a divergence, at every resolution. Eigenvalues, `solve` and time stepping were
  affected, and so were wall conditions that hold such a term. With a flow, `div(V*q)` was wrong at every degree; with
  `a(r)`, `div(a*grad(q))` was wrong for the mean over the sphere, and for degree 1 too when q is a vector. For `V = 0.1*r`,
  `nu = 0.05` and a uniform source, the mean profile had a peak of 2.385 for 1.687. *Repeat:* shell results with such a term
  outside `explicit(...)`. The products written out (`V@grad(q) + div(V)*q`, `a*lap(q) + grad(a)@grad(q)`) were right.
  Affected: 0.5.2; earlier versions were not measured.
- **A product of two varying coefficients, as in `div(rho*grad(u))/rho`, no longer makes the solution grow** (known issue of
  0.5.2). Between flat walls, on a disk, a pipe, an annulus and a ball the growth was there from a density ratio of 148, and more
  points made it worse; a box with a varying bottom (`MappedBox`) had the same fault. The rates are now right up to a ratio
  of 5e8 between flat walls and 9e6 on the curved domains.
  *Repeat:* runs with such a term and a density ratio above 20. Affected: 0.5.2; earlier versions were not measured.
- **A run with `mu*dz(q) = 0` at a wall where mu is zero can be refused.** The condition says 0 = 0 there, and only its rounding is
  left. This can stop a script even where the rates are right. What 0.5.2 does with this condition was not
  measured. Without a drift, or with one that leaves the domain there at up to 9 times the slope of mu, write `dz(dz(q)) = 0` (`lap(q) = 0` in an annulus); `dz(q) = 0` was up to 9 % off on 24 points. Where a drift
  enters, give the value of q.
- **A strong flow through the walls on a grid too coarse for its layer is warned** (known issue of 0.5.2). For
  `dt(q) - lap(q) - 1000*dz(q) = 0` the solution can only decay, but it grows without limit on 8 to 20 points, and nothing was said
  below about 24. An `UnderResolvedWarning` now comes within 200 steps. The growth itself is still there: use more
  points. Affected: 0.5.2; earlier versions were not measured.
- **A wrong wall value in the initial data is no longer hidden by a very large constant** on a disk, an annulus, a
  pipe, a ball or a shell. With `T = 1e10` at the wall and data off by 1 there, nothing was said, and `CNAB2` and
  `RKGFY` were wrong by 3e-3 to 4e-3 instead of 3e-5 (known issue of 0.5.2). An `InitialDataWarning` now says it, and the first
  steps are damped. *Repeat:* runs on these domains whose unknown is 1e10 or more at a wall, if the initial data
  may miss the wall value. On a `MappedBox` the warning is still missing; the run measured there is right.
  Affected: 0.5.1 and 0.5.2, the shell in 0.5.2 only.
- **A small signal under a large constant is now reported by `EmbeddedError(adapt=True)`**: `u = 300 +
  1e-6 sin t` came out wrong by 4 times the signal. The steps taken are the same; a `CorrectnessWarning` says
  that the signal is lost. Write the unknown without its constant to have it resolved. Affected: 0.5.0 to
  0.5.2.
- **A level that only rounding holds is refused**: `lap(q) - 1e-16*q = S` with zero-slope walls returned a mean 46
  times the size of q. `solve()` warns and gives the error; a time step is refused. Affected: 0.5.0 to
  0.5.2.

Steady solutions and boundary-value problems

- **Data for which the problem has no solution are named**: a Poisson or Stokes problem with given fluxes that do not
  balance the source was solved with the imbalance hidden in the gauge constant. A `CorrectnessWarning`
  now gives it. The solution returned is the same. Affected: 0.5.0 to 0.5.2.
- **A coefficient that is NaN or infinite is refused on a disk, an annulus and a pipe** (known issue of 0.5.2),
  where it counted as zero, and so are such right-hand sides and wall values on all curved domains, with the
  places where it happens. *Repeat:* any solve during which NumPy printed `invalid value` or `divide by zero`.
  Affected: 0.5.0 to 0.5.2.
- **A value given at a wall where the diffusivity vanishes is refused** when the equation cannot hold it (known issue
  of 0.5.2). The message says what to write instead. *Repeat:* such problems. Affected: 0.5.2; earlier versions
  were not measured.
- **Other conditions at a wall where the diffusivity vanishes are judged too.** `dz(q) = 0` is refused where a strong drift leaves the
  domain, and `dz(dz(q)) = 0` where a drift enters and false growing modes appear; a weak drift is accepted without a word, and
  a warning comes in between. An equation that holds the wall derivative of another unknown is judged, and an unknown that
  stands for a flux (`w - mu*dz(q) = 0`) is replaced by its definition first. In 300 random models, each at
  several resolutions, no right case was refused, 64 were warned, and no growing mode was silent; in a second, harder set 9
  slowly growing ones (rates up to 8e-5) were. Equations of order two only.
  *Repeat:* runs with such a condition. Affected: 0.5.2; earlier versions were not measured.
- **A value given at a curved wall where the drift enters can make modes grow, and a message now says so; this is not cured.** On
  an annulus, a disk, a pipe, a shell or a ball, with a diffusivity that is zero or small at that wall: `mu = s` (s the distance
  to the wall) and a drift 30 times its slope, or `mu = s**2` and a drift of 1. More modes cure a small diffusivity, never a zero
  one; the message gives their number, or the constant to add. *Repeat:* rates and runs of such problems. Affected: 0.5.2;
  earlier versions were not measured.
- **A coefficient that jumps at an interface keeps the flux continuous, however it is written**. With `dx(K(s)*dx(u))`
  and K a function, or `sign(s)`, the slope was made continuous instead and u was 0.41 off. *Repeat:*
  problems on `cn.walls(a, c, b)` with a jump that was not written as a given field. Affected: 0.5.0 to 0.5.2.
- **A user function whose result changes is seen**: after a change of a variable that the function reads,
  `simulate()`, `plan.solve()` and a second solver kept the old matrices. *Repeat:* parameter scans done by
  changing a variable read inside a function. Affected: 0.5.0 to 0.5.2.
- **An unresolved coefficient under a large constant is no longer accepted**: `U0 + tanh((r - 0.5)/0.05)` was refused
  for U0 = 0 and accepted for a large U0. On a line, `1e10 + x^2/4` lost its second term. Write the
  constant as a separate term. *Repeat:* problems whose coefficients carry a large constant and a thin layer.
  Affected: 0.5.0 to 0.5.2.
- **Data narrower than the grid spacing, and slow decay on an infinite axis, are warned.** A potential with a
  feature of width 1e-4 was never seen by the solver (-1.47 for 25.98). A large unknown no longer hides a small
  one that is not resolved. Initial data are now checked on curved domains too. Affected: 0.5.0 to 0.5.2.
- **Resolution is checked on the line, the half line, compound walls and `MappedBox`** in `solve()` and `simulate()`
  (known issue of 0.5.2). Heat on the line at N = 48 was 35 % off without a warning. In a survey, results wrong by more
  than 1 % without a warning went from 266 to 0 for `solve()` and from 78 to 1 for `simulate()`. Many right results
  are warned too: with errors below 1e-4, 40 % of the solves on the line and 36 % on the half line. *Repeat:* runs on
  these axes with one and a half times the points. Affected: 0.5.2; earlier versions were not measured.
- **A Newton solution states its absolute error**, and "converged" means that `tol` is met for the deviation from a
  background, not for the background (theta in `T = theta + 1e9 cos 2x` was wrong by its own size). A front
  held where the guess had put it is warned. Affected: 0.5.0 to 0.5.2.
- **`NewtonSolver` judges each component of a vector or a tensor on its own** (known issue of 0.5.2). A large force
  on one component hid the error of another: 7 % at B = 1e8 in the published example, with `converged = True`.
  *Repeat:* nonlinear solves whose components differ by a factor of 1e6 or more. Affected: 0.5.2; earlier
  versions were not measured.
- **The rounding of coefficients is judged in solves, runs and eigenvalues**: when it moves the result by more than about 1e-8, as
  `dz(rho)/rho` does with a density that varies by many orders of magnitude, a warning names the term, the error and
  a better way to write it. The figure holds the rounding of the coefficient and what its series loses by stopping at N; a grid too
  coarse for the solution is another error, sometimes the larger one: compare with more modes. A larger error stops with `RankError`: from 3e-4 for a solve, 1e-1 for
  a run, and 1e-2 for eigenvalues. An unknown that is exactly zero because two terms cancel can be refused although it is right. The first solve of a problem
  with a single group of equations takes about 2.5 times as long; a second identical `simulate()` does not repeat the check. A large
  eigenvalue problem can need a search of its whole spectrum for this, up to 54 s for 2000 complex unknowns on one thread, and several when it
  warns; the total was not measured. *For eigenvalues the check has gaps:*
  - `eigenvalues()` judges the first three values by growth. A later one can be wrong without a message about the coefficients: 23 of 120 spectra chosen for
    it (a well-known field comes first), by up to 2e-4 of its size.
  - `m.parametric(...)` judges once, when it is built, the three eigenvalues nearest to zero at the parameter values of the model. The mode that
    `least_stable()`, `track()`, `solve()` or `critical()` returns, at these or other values, is not judged for itself, and a refusal can
    come from an eigenvalue that you did not ask for.
  - Under a strong drift through the layer (`40*dz(u)` or `80*dz(u)` with a diffusivity of 0.3 or 1, depth 1), `dz(rho)/rho` and `dz(log(rho))`
    disagreed without a message about the coefficients in 40 of 189 results, by 3e-6 to 6e-2 of the size; in 53 others the error said was smaller
    than the difference, which reached 27 %. Neither form is then sure: a drift this strong moves the
    eigenvalues of the rounded matrix, whatever the coefficient. `eigenvalues(N)` warns of that ("is ill-conditioned"), but `method="shift-invert"`
    and `m.parametric(...).solve()` do not: 4 % and up to 9 % off at `100*dz(u)` with a diffusivity of 1 and constant coefficients, measured on 0.5.2.
  - When equal modes stand together, some with such a coefficient and some without, the figure can be that of a well-known one (1e-30).
  - Some right values are refused: 50 times in samples chosen to be difficult, with a true error below 1e-5 of the size.
  - Sometimes the error cannot be measured, and only the log of the result says so ("not measured"). It is rare without a strong drift, frequent
    with one: 55 of 274 models. One such value was 9.5 % off (`100*dz(u)`, 489 modes).
  - Nearly equal eigenvalues that share almost one eigenvector are not covered: one moved by 4.2e-5 where the figure was 1.3e-10.
  - Near `alpha = 0.3`, `critical()` on a shifted path (`contour=0.25`, N = 128) gave a threshold 1.3e-5 off for a stratified shear layer, with a
    warning.

  Affected: 0.5.2.
- **`integ(...)` in an equation on a `Sphere`, a `Shell` or a `Ball` is no longer too small by a factor sqrt(2)** (known issue of
  0.5.2). **Remove a factor sqrt(2) that you wrote by hand to correct it.** *Repeat:* results with `integ(...)` in an equation on
  these three domains, unless it only sets the integral to zero. Affected: 0.5.2; earlier versions were not measured.
- **In a spherical shell, products with a flow along phi or theta are right in implicit terms** (known issue of 0.5.2):
  `curl(V*q)`, `lap(V*q)`, `div(outer(u, V))` and `div(q*grad(a))` were 5 to 35 % off. On a sphere, a shell or a ball a vector with a component along
  phi or theta given as a function of r alone was taken as zero; it is refused, and the message shows what to write.
  *Repeat:* results with such a product or such a flow. Affected: 0.5.2; earlier versions were not measured.
- **One value given for a vector is refused** (known issue of 0.5.2): it was copied into every component, without a message. Write
  one value per component, zeros included; the message shows the list. The number 0 alone stays the zero vector. On a
  `MappedBox` the first rows in x of the one value were read as the components, and a list with too many components lost
  the last one; both are refused. *Repeat:* results with one value given for a vector, unless you meant it in every
  component; on a `MappedBox`, all of them. Affected: 0.5.2; earlier versions were
  not measured.
- **On `cn.half_line`, an equation written with a second unknown no longer grows where the same equation in one line does not**
  (part of the known issue of 0.5.2). With `w - lap(q) = 0` beside `dt(q) - (0.1 + Y**2)*w - 12*dy(q) = 0` and `q = 0` at the wall the
  largest rate was 36 at N = 16 and 38 at N = 32, for -0.56 and -0.24. This holds when the second unknown is defined
  alone or times a number. In equations of order two a growth that remains is said, with its rate and the time in which it grows
  tenfold, except with vorticity and heat together (see the known limitations). *Repeat:* half-line results
  written with a second unknown. Affected: 0.5.2; earlier versions were not measured.
- **An unknown about 1e12 times smaller than another is checked for resolution again** (known issue of 0.5.2). A concentration of
  1e-10 beside a temperature of 300 was left out of the check, and `sim.explain()` said "none so far". Each unknown is now judged on
  its own equations. One that cannot be told from rounding is named as "not judged" in `explain()`, and with units many decades apart that
  happens to real signals too; a field that should be exactly zero is sometimes warned (see the known limitations). The check costs up to
  7.8 % of a step (24 small unknowns between walls, 64 points), at most 1.0 % in a two-dimensional box and 1.6 % in a disk. *Repeat:* runs
  with such unknowns, with more modes. Affected: 0.5.2; earlier versions were not measured.
- **Implicit solves of equations of very different sizes lose digits less often, and in most cases say so when they still do** (known
  issue of 0.5.2). With unknowns in units from 1e-9 to 1e9, solves of a run lost digits and adjoint ones could lose all,
  without a warning. Among 40 390 random systems 432 had a solve off by more than 1e-6; 56 are left. Among 4744 others of this kind, now
  solved by row pivoting, 2317 were wrong and are right. *Eight went the other way:* right in 0.5.2, wrong in 0.5.3, with a
  warning; one has no right digit. Every wrong solve left in these samples gives a warning, "may lose digits", but in another sample 79 of
  422 gave none: an unknown much smaller than the others can still be lost without a message. A right solve is often warned too.
  On a GPU only the warning is new, and it was not run. What to do is in the known limitations. *Repeat:* gradients
  (`vjp`, `sim.nlop`) and runs of models with such units. Affected: 0.5.2; earlier versions were not measured.
- **`least_stable()` no longer returns a wrong value for rates near 1e-20** (part of the known issue of 0.5.2 on slow modes). It was
  wrong in 54 of 127 such models, without a warning, where `eigenvalues()` was right in all. If the last refinement makes a mode
  worse, the mode is now returned without it, and its note says so.
  `sensitivity()` keeps limits at tiny rates: see the known limitations. *Repeat:* `least_stable()` for rates far below 1e-16.
  Affected: 0.5.2; earlier versions were not measured.
- **`critical()` no longer returns a wrong threshold without a warning when slow scalars stand beside a fast one** (known issue of
  0.5.2). In 6 of 400 models the threshold was up to 0.17 % off, with `verified=True` and an accuracy of 1e-8 (slow rates of 8e-4
  to 2e-2); 4 more were off with a warning and 24 stopped. Now 399 are right to 1e-6; the last, at a rate near 3e-15, is
  0.012 % off with a warning (see the known limitations). *Repeat:* thresholds of models with slow modes beside much faster
  ones. Affected: 0.5.2; earlier versions were not measured.
- **Two texts read in one way only, and integer parameters.** `integ(u, z, z)` was a single integral, and `u(z=left)`
  with your own number `left` could be taken for a wall: both are refused. In the expert layer, a large integer parameter
  such as `P = 10**10` in `P**2*u` overflowed. Affected: 0.5.0 to 0.5.2.

Stability, gains and bifurcations

- **`least_stable()`, `critical()` and `eigenvalues(drift=)` say when a faster mode was set aside or is seen only on the
  finer grid** (known issue of 0.5.2). At Ra = 1e7 on 16 points `least_stable()` gave 525.8 for 2151.4. *Repeat:*
  results obtained without a second resolution. Affected: 0.5.0 to 0.5.2.
- **A growing mode that only the finer grid of `drift=` resolves is warned about.** Transport at Peclet 50 beside a
  slowly diffusing scalar, 24 points with `drift=36`, returned -9.9e-6 for 1.41 without a warning. *Repeat:* stability results obtained with `drift=` for a strong flow beside something that
  diffuses very slowly. Affected: 0.5.2; earlier versions were not measured.
- **When the slowest mode is set aside beside much faster ones, a warning now names it** (part of the known issue of 0.5.2 on
  `least_stable()`). With `drift=`, convection with a slow scalar and unknowns in very different units returned the second mode of
  the scalar, 32 % off; two scalars of diffusivities 1 and 3.7e-7 that drive a flow gave -4.338e-4 for -4.323e-4 at N = 24, both
  without a message. *Repeat:* stability results obtained with `drift=` in which a very slow
  rate stands beside fast ones. Affected: 0.5.2; earlier versions were not measured.
- **`continue_equilibria` warns on a curve with a continuous symmetry or a conserved quantity** (known issue of 0.5.2). One eigenvalue
  is then zero all along the curve and events can be false or missing; they are not corrected. The message gives the remedy.
  *Repeat:* such curves, with the remedy. Affected: 0.5.2; earlier versions were not measured.
- **`linearize(about=...)` reads a base state between the grid points and between its 64 instants** (known issue of 0.5.2).
  A travelling wave given with `period=` was taken as uniform; it is refused. Harmonics above 16 are refused,
  a base too sharp for the grid is warned. *Repeat:* `floquet` and `optimal_gain` results with `period=`.
  Affected: 0.5.2; earlier versions were not measured.
- **A wrong velocity beside a large force is no longer accepted as a base state**: each component of an equation is judged
  on its own terms (known issue of 0.5.2). With a buoyancy or a rotation of 1e4, a velocity 0.1 % too large was accepted in
  four channels of four; all are refused now. A base given with `period=` that does not solve the equations is warned.
  A base that carries noise in a component that should be zero can now be refused: give 0 for it. *Repeat:* stability results
  at large Ra whose base came from your own formula or another code. Affected: 0.5.2; earlier versions were not measured.
- **The initial states allowed by `optimal_gain`, `floquet` and `sim.nlop(...)` no longer depend on the unit of length or on a factor
  in front of an equation** (known issue of 0.5.2). With a streamfunction written beside a vorticity, `w + q*lap(psi) = 0`, and q divided
  by the square of the length of 1e-11 or less, 0.5.2 kept at least one constraint too many, and the gain was too small: 0.330 for 1.447 at
  1e-12, for example with q = 1 and a half-height of 1e6, without a message. The gain is now the same in every unit tried, to 3e-11. A constraint that cannot be told from rounding stops with a `RankError` that
  names the unknowns, and this can stop a model that 0.5.2 accepted. An unknown held only by a coefficient below about 1e-12 can still
  give a wrong number of constraints without a message. A wavenumber `k=` below 1e-12 was taken as zero; it is kept. *Repeat:*
  such results with coefficients or wavenumbers that small. Affected: 0.5.2; earlier versions were not measured.
- **`optimal_gain` about a steady base no longer depends on the frame or the units.** With the walls and the base moved at
  speed 100, plane Couette flow gave 579 for 1184.56. For a periodic base the gain is computed twice and the
  difference is warned. *Repeat:* gains of flows written with a large mean velocity or an equation multiplied by
  a number. Affected: 0.5.0 to 0.5.2.
- **`track()` says when it may have changed branch**, and takes smaller steps before that. Affected: 0.5.0 to 0.5.2.
- **A wrong mode that falls on a right eigenvalue is marked**, and `m.parametric(...).solve(...)` puts numerical modes last:
  for plane Poiseuille flow in streamfunction form its first mode was 14700.87 for a stable flow. Affected: 0.5.0 to
  0.5.2.
- **`eigenvalues()` on a `MappedBox` could report a numerical mode first** (known issue of 0.5.2): 817590 for -0.024 in a
  streamfunction problem. *Repeat:* eigenvalues on a `MappedBox` computed without `drift=`. Affected: 0.5.2 and
  earlier.
- **Counts of unstable modes in the bifurcation tools do not depend on the unit of an unknown, and a root that rounding
  makes is no longer counted as certain.** The count is then given as a range. Affected: 0.5.0 to 0.5.2.
- **A run that blew up is no longer counted as one that decays** in `ensemble_fate` and `EdgeTracker` (known issue of
  0.5.2). In an ensemble such a member is marked in `fate.blew_up` and counted by `fate.n_blew_up`, not by
  `counts()`, and a `CorrectnessWarning` says so; an edge trial that blew up is refused. `linearize` and
  `unstable_manifold` refuse data that are not finite. *Repeat:* ensembles in which a member may have
  overflowed. Affected: 0.5.2; earlier versions were not measured.
- **The pipe stability problem of the expert layer at 40 points and more** returned an infinite eigenvalue as the
  least stable one, with warnings that named another cause. Affected: 0.5.0 and 0.5.1.

### Fixed

- Stability along a branch of a flow with a pressure works again (0.5.2 gave no count), and two eigenvalues that
  cross together are located once.
- `FlowMap(..., solves="superlu")`, the option that checks a flow map with another solver, was itself up to 4e-4 off at very
  small steps. The default was right.
- Units: a shell problem or a Stokes flow whose unknowns are written in units of 1e12 or 1e-12, an equation
  multiplied by a constant on a disk or in a ball, and a Poisson problem on a rational map from 60 points are
  no longer refused.
- Right coefficients that were refused: `lap(U)` of a smooth profile in a box, Taylor-Couette flow in solid-body
  rotation and on the Rayleigh line.
- Newton solves: a resolved coefficient made of the iterate, such as `dz(u) - s` close to zero, is no longer refused for the
  rounding that the previous step left in it. Some are still refused in the derivative of `u - c*w` with c of 1e2 to 1e4: solve for
  the deviation `u - c*w` instead.
- A coefficient of the highest derivative that is zero everywhere (`k*lap(u) - u = 1` with `k = 0`) is refused by name on a
  disk, an annulus and a ball too; the solve ended with the advice to raise N, which cures nothing here.
- `energy_growth` and `propagator_growth` warn when the growth cannot be compared with its energy bound, and `python -m
  conatus check` says when a check failed instead of leaving it out.
- The guide's example of `eigenvalues(region=...)` gave a count that was the grid's: 12 eigenvalues in the box at N = 64. The equation
  has 9, found from N = 80 on; the page now uses N = 100. `res.count` counts every mode of the grid, resolved or not: compare it at two
  values of N. Only the first mode that is not resolved gives a warning; `res.unresolved` lists them all.
- `explain()` of an eigenvalue result obtained without `drift=` gives the spectral tail of each mode it lists and marks the
  under-resolved ones. A small tail does not prove that a value is right; it says so.
- The pipe, Taylor-Couette and convection stability problems accept k = 0. `optimal_gain`, `floquet` and `resolvent` on
  a curved domain are refused with a clear message.
- A user function in a disk or cylinder model runs on the GPU.
- On a GPU, a run whose time step changes no longer keeps the factorization of every step it has used. A long run could fill the
  card and stop with an out-of-memory error; no result was wrong.
- Known data may be written inside a wall condition: `u - g = 0`, `dz(u - g) = 0`.

### Behaviour changes

- **Worse than 0.5.2, with a warning: a constant flow off the wall of `cn.half_line` with `dy(q) = 0` there.** For `dt(q) - nu*lap(q) + dy(q) = 0`
  with nu = 0.1 and `scale=0.5` nothing should grow, but the largest rate is 0.053 at N = 32 and 0.027 at N = 64; it was 0.0016 and 0.000003
  in 0.5.2. A short run is right (at t = 12, 8e-4 off with N = 32 and 1e-6 with N = 64); from a start of size 1 the answer near the wall
  is 19 times too large at t = 75 with N = 32, and 18 times at t = 150 with N = 64. The warning gives the time of a tenfold
  growth. For a long run use a finite interval, `cn.walls(0, L)`, and compare two lengths and two resolutions.
- On a line and a half line a coefficient that is not a polynomial, such as `1 + exp(-y)`, is refused at every
  resolution, not only at some: where it was accepted, the diffusion could grow (known issue of 0.5.2). The message names two ways to write the problem.
- More warnings. Coarse runs and solves that were silent can now give an `UnderResolvedWarning` or a
  `CorrectnessWarning`. Some right answers near a limit are warned too, and a few are refused: the guide says which.
- Random initial data from a seeded generator on a box start from its first draw, not the third. To compare with an
  older run, start both from the same array.
- Expert plans built in a loop over a variable all read its last value, as Python does. Bind it to keep
  each value: `lambda x, K=K: K + 0*x`. A random function gives other draws in expert calls.
- `eigenvalues(target=...)` returns the same bits at each call, sorted by distance to the target.

### Faster

- `critical()` computes each spectrum once: 15.5 s for 20.8 s on the onset of convection, on one core.

### Known limitations

- **Incompressible flow between plane walls, problems written with the expert layer or translated from
  Dedalus**: the coefficient that keeps short waves stable is not set for you, because the tau terms are
  yours. Compute x = Re k^2 / N^3 as in the known limitations of 0.5.2; above 3, multiply `div(u)` by 2.5/x.
- **Diffusion with a coefficient that is very small at a wall and rises quickly from it** can still grow when
  the grid does not resolve the rise. A `CorrectnessWarning` gives the number of points from which it stops.
  The form `lap(mu*q)` was not changed: 8 of 4031 random profiles of `mu` still grow slowly, without a
  warning. Variable coefficients in annuli, shells, disks and balls were not tested for growth.
- **Half line, expert layer**: a tau with a level or a factor of its own, or `dt(q)` in a condition, keeps the
  tau terms of 0.5.2, which can grow: a `CorrectnessWarning` says so.
- **The leading mode on a grid that is too coarse**: a faster mode that neither the grid nor the finer grid of
  `drift=` contains cannot be named. The warning says that the leading mode is not established, not what it is.
- **A time-periodic base state** with a pulse shorter than about 1/5000 of the period can fall between the
  instants where it is read, without a warning.
- **Very small time steps on a GPU** can still lose digits: `sim.explain(full=True)` gives the error of a solve, a
  `CorrectnessWarning` gives it above 1e-8, and the run is refused above 1e-5. Run it on the CPU.
- **`linearize()` on curved, mapped and sine/cosine geometries, or about a time-periodic base**, does not
  refuse a source or a wall value that is NaN; `explain()` says that the residual was not computed.
- **Resolution on the half line**: with errors below 1e-4, 36 % of the solves on the half line and 40 % on the line
  are warned although they are right. Data narrower than the grid spacing can still be missed: three such cases in two
  surveys. Repeat with 3/2 times the points.
- **Line and half line, explicit terms with given data that do not decay**: a derivative of such data (`dy(Z)*q`), their
  product with a value or an integral of the unknown, and their use in the adjoint are refused.
- **A strong flow through the walls still grows when the grid is too coarse for its layer.** An `UnderResolvedWarning` now says
  that the run is under-resolved. Take N above 4*sqrt(U*H/nu), with U the velocity through the walls and H the distance between
  them.
- **Initial data that miss a wall value by less than the rounding of a large constant** (1e-2 for a constant of 1e10 on a disk, a pipe or a
  ball) are not reported. On a `MappedBox` the warning is missing for a constant of 1e10 or more.
- **On the surface of a sphere, a density that varies with latitude by more than about 1e4 can still make the solution grow.** With
  rho = exp(a*cos(theta)), `div(rho*grad(u))/rho` and `lap(u) + dot(grad(rho), grad(u))/rho` were right up to a ratio of 2.2e4. From 1.6e5
  there were false growing modes: with 16 points for the first form, with 16 and 32 for the second, and with 48 too from 1.2e6. With 16
  points the solution grew to 1e91. Such an equation is now warned about when the density varies by more than 1e3. Give L = ln(rho) and write `lap(u) + dot(grad(L), grad(u))`: right over
  12000 steps up to 9e6. A shell whose density varies with latitude was not measured.
- **Seven decisions depend on the units of your variables, without a message** (measured on 0.5.2; earlier
  versions were not measured; found after the release). They are right when the state, the parameter and the
  equations are of order 1. They were wrong at 1e-6 or at 1e6, the sizes measured for each one below; sizes in
  between are not safe either.
  - *Parameter derivatives:* `matrix_derivative`, and `parameter_sensitivity` which uses it. The difference
    step is not smaller than `rel_h` (1e-3 by default in `matrix_derivative`) whatever the parameter. With a
    parameter of order 1e-6 the derivative was wrong by 100 % (a sensitivity of -0.307 came out as 4.7e-4); with
    one of order 1e-3 it was up to 1.4 % off. What to do: write the problem with q = p / P, P the typical value
    of p, and divide the result by P.
  - *Folds with a small parameter:* `PseudoArclength` with `dp_fd="auto"`, and `NLBVPContinuation`, which uses
    the same step. With a parameter of order 1e-6, `PseudoArclength` missed a fold; no wrong result was measured
    with `NLBVPContinuation`. What to do: with `PseudoArclength`, give `dp_fd` as a number, about 1e-6 of the typical
    value of the parameter, or the analytic derivative `dGdp`. With `NLBVPContinuation`, write the problem with
    q = p / P, so that `ds`, the state and the parameter are all of order 1.
  - *Equations with small terms:* `PseudoArclength` without `scale=` compares the residual with the tolerance as
    it is. With an equation multiplied by 1e-6, points were up to 4.7e-4 off the branch for a tolerance of 1e-9. What
    to do: give `scale=`, a function that returns the size of the terms, for example `scale=lambda x, p: 1e-6`.
  - *Declared degree:* `unstable_manifold` and `ecs_system` check the degree of the vector field at states of
    order 1 only. With a state of order 1e6, a term of higher degree was accepted.
  - *Invariant subspace:* the check of `restrict_system` has the same limit.
  - *Complex start:* `PseudoArclength` and `KrylovArclength` started from a complex state of order 1e-6 drop a
    small imaginary part instead of refusing it.
  - *Declared translation:* `ShootingRPO` with a state of order 1e6 accepted an equation without this symmetry.
  - *What to do for the last four:* write the problem in units where the state is of order 1. The same faulty
    inputs were then refused.
  - Not corrected in 0.5.3.
- **`continue_equilibria` still gives false events, and misses true ones, on curves with a continuous symmetry or a conserved quantity.**
  A `CorrectnessWarning` now says so. The remedy is in the known limitations of 0.5.2 and in the guide on continuation.
- **A beam on walls in several pieces** keeps some growing modes, and a `CorrectnessWarning` says so: a damped one from 64 modes per
  piece, or from 32 when a piece is thinner than a tenth of the interval; an undamped one with such a piece from 48. Below these sizes, a few with 24 to 47 modes per
  piece had one without a warning; their runs of 12000 steps stayed bounded. A plate between two circles is as in 0.5.2 and keeps some, from
  12 radial modes at a ratio of the radii of 0.1 to 64 at 0.9, with the same warning.
- **Between two circles**, with a ratio of the radii below 0.1 and a second derivative given on the inner circle, and for the equations of
  order 6 and 8 that were tried other than `dt(lap(lap(q))) = lap(lap(lap(q)))`, false growing modes remain: a `CorrectnessWarning` says so.
  An equation of order 6 written as several equations is not always recognised: write it as one equation to get the warning.
- **On `cn.half_line`, a condition that leaves the value free at the wall (`dy(q) = 0`, `q - a*dy(q) = 0`) with a flow that leaves the wall, or a
  diffusion that grows from it, can still give a false growth.** A warning gives the rate and the time in which the mode grows tenfold. For
  a constant flow off the wall with `dy(q) = 0` this is worse than in 0.5.2: 0.053 for 0.0016 at N = 32 (nu = 0.1, flow 1). A short run is
  right; for a long one use `cn.walls(0, L)` and compare two lengths. A condition on a flux that is itself an unknown, and a definition
  with a given factor such as `m*w - m*lap(q) = 0`, are warned about too: write one equation. A false growth in an equation of order four is not said: compare
  `eigenvalues()` at two resolutions.
- **Streamfunction equations with tau terms written by hand** keep the terms as written, and can grow as in
  0.5.2: a `CorrectnessWarning` says so.
  Between two circles there is one form without a warning: a vorticity and a clamped streamfunction written as two equations of order 2, with
  `add_bc`. It keeps the growing modes of 0.5.2: write it as one equation of order 4, whose growing modes 0.5.3 removes.
  Equations of order 8, and of order 6 on walls in several pieces, keep some growing modes too, and a `CorrectnessWarning` says so.
  A checkpoint of such a run made by an earlier version is refused.
- **A steady equation whose diffusivity vanishes like the square of the distance to a wall, with a value given
  at that wall** (measured on 0.5.2; earlier versions were not measured; found after the release). Take
  `-div(mu*grad(q)) + c*q = f` in `solve`, with mu equal to the square of the distance and c above zero. At the
  wall only `c*q = f` is left: the equation itself gives the value there, `q = f/c`. Another value, such as
  `q = 0`, is accepted, and the answer is wrong. The only message is an `UnderResolvedWarning`, given in all 104
  runs with `q = 0`; more points do not cure it. This entry is about `solve`; for runs in time see the entry on
  a diffusivity that is zero at a wall.
  - *How wrong:* 26 problems with a known solution, with `q = 0`: 20 on a line, with a drift term `b*z*dz(q)`
    added and c from 0.1 to 6; 3 between plane walls with a source that depends on x; 3 in an annulus (radii 1
    and 2, `mu = (r - 1)**2`). Errors are in percent of the largest value of the solution.
    - Near the wall 55 to 95 % on 128 points, hardly less than on 16.
    - Farther than 0.2 from the wall, on 128 points: 0.2 to 57 % on the line, 0.01 % between plane walls and at
      most 0.002 % in the annulus.
  - *What to do:* give `dz(dz(q)) = 0` at that wall, or `lap(q) = 0` in an annulus. It leaves the solution as it
    is.
    - Between plane walls the error was at rounding level, in the annulus at most 0.03 % on 16 points.
    - On the line it was at most 0.05 % away from the wall on 128 points, in all 20 cases. Near the wall it is
      large only where the solution itself is steep there, like z to a small power: 5.6 % for the power 0.03.
    - The value of the equation, `q = f/c`, is right too, and exact to rounding between plane walls and in the
      annulus. Where the solution is steep at the wall it is the worse choice: 2.8 % away from the wall on 128
      points for the power 0.03, against less than 0.05 % with the zero second derivative.
  - *If c is below zero,* as in `-div(z**2*grad(q)) - q = 1`: no condition at this wall helps. The equation has
    no bounded solution, or many. For `c = -1` the value in the middle was 0.10, 2.35, -0.47 and 0.65 on 16, 32,
    64 and 128 points with `q = 0`, and as erratic with `dz(q) = 0` and `dz(dz(q)) = 0`. For `c = -0.1` and
    `-0.2` the answers settle, but on a solution that is not bounded at the wall. Check the sign of c.
  - *With a later version:* a value that is not that of the equation is planned to be refused, or to get a warning where Conatus cannot read the value of the equation. Not corrected in 0.5.3.
  - *Results already made:* a steady result with such a diffusivity and a value given at that wall must be done
    again, unless that value is `f/c`.
- **A field that should be exactly zero can be warned as under-resolved** in a run, where 0.5.2 was silent: when a term cancels inside itself
  (`u@grad(T)` along the streamlines), when a forcing is zero or has ended, after `initial()`, or after a restart (7 of 9 runs whose step had been
  divided by 10 or more before the checkpoint, none of 6 with the same step or half of it). With units many decades apart, 19 of 480 chosen
  convection models gave such a warning (2 without the change). Compare the size of the field with the terms of its equation, or two values of N:
  rounding does not converge.
  
  **A small unknown that is under-resolved is not always warned.** One below 1e-12 of another that its own equations contain is not
  judged, for example a slow flow under a large hydrostatic pressure. With temperature, salinity and pressure in units of any value between 1e-9 and 1e9,
  129 of 240 small under-resolved salinities were warned; the other 111 were only named "not judged" in `sim.explain()`. In a long
  run less can be judged, because the rounding of the solves adds up. And a run warns once: after a first warning no other unknown is checked, and
  `sim.explain()` says so. With units far apart, read `sim.explain()`, or write the small unknown in a unit of its own size.
- **A diffusivity that is zero at a wall, with a value given there**, is refused for equations of order two
  only. On an annulus, a disk, a pipe, a shell or a ball, a drift that enters through that wall can make modes grow whatever the
  number of modes: a warning says so and gives the constant to add to the diffusivity. Not cured.
  **Between flat walls, a small diffusivity at the wall where the drift leaves** can make modes grow too, and the build does not say it:
  with 0.0068 everywhere, a drift of 10.1 and N = 24 a rate was 3351 for -236. A run warns that it is under-resolved, and `eigenvalues()`
  warns. Use more modes.
  **A condition at such a wall that holds the value of given data at the other wall**, as `b(z=right)*q = 0`, is not judged and nothing is
  said: false growing modes are possible (a rate of 489 in our test, where `q = 0` is refused). Write it as `q = 0`, which is judged.
  **A check of the walls, or of the growth on a half line, can be lost without a message**: when it stops on an error of its own, the run goes
  on without it, and neither a warning nor `explain()` says so.
- **`cn.half_line`: a shear flow with vorticity and heat can grow without bound** (measured on 0.5.2; older
  versions were not run; found after the release). In a stable, stratified shear flow written with the
  vorticity, a false mode grows when `nu` is small, and no message says that it is false. The equations were
  `dt(w) + Y*dx(w) - nu*lap(w) - b*dx(T) = 0`, `w - lap(q) = 0`, `dt(T) + Y*dx(T) - nu*lap(T) + dx(q) = 0`,
  with `Y = y`, wavenumber 1 along x, and q, w and T zero at the wall.
  - *What we measured:* with nu = 0.002 and b = 1 the solution decays at the rate 0.058; on the half line the
    largest rate is +0.121, the same with 32, 64 and 96 modes. A run falls until t = 50, as it should, then grows:
    with 64 modes the largest T is 1e9 at t = 300, where it should be 6e-9.
  - *Messages:* in the run, one about the initial data and none about this growth. `eigenvalues()` gives the false rate, with a warning that the
    mode is under-resolved; more modes do not cure it.
  - *Other cases:* also seen with nu = 0.01 (+0.09 for -0.14) and with b = 0.3 (+0.05 for -0.10). With nu = 0.05,
    and with b = 0, nothing grew, but the slowest rate was still wrong: -0.02 to -0.04 for -0.33 with nu = 0.05,
    and -0.004 for -0.149 with b = 0 and nu = 0.002. Do not trust a decay rate there either.
  - *What to do:* use a finite interval, `y=cn.walls(0, L)`, with the same conditions at both ends, and compare
    two lengths and two resolutions. With L = 20, on 96 and 128 modes, T decays to 6e-9 at t = 300, at the
    right rate.
  - *One equation is not a cure in 0.5.2:* with `lap(q)` in place of `w`, some cases still grow: +0.05 with
    b = 0.3, and +0.10 with b = 1 and `scale=0.2`.
  - *Results already made:* on a half line, with a shear that grows with the distance and a small viscosity,
    repeat the run on a finite interval. A run that has not begun to grow can still hold this mode.
  - Not corrected in 0.5.3, and not warned about: the rate in the first case is 0.126 there.
- **Initial states of `optimal_gain`, `floquet` and `sim.nlop(...)`**: an unknown held only by a coefficient below about 1e-12 of the
  others, or coefficients of the state spread over more than 12 decades, can still give a wrong number of constraints without a message.
  Substitute such an unknown by hand, or measure the state in a unit in which its terms are of the size of the others.
- **Slow modes beside much faster ones**: when the resolution test of `drift=` sets the leading mode aside, a warning names it, and the
  value returned can still be the next mode. Salt fingers with a diffusivity ratio of 1.5e-8, with unknowns in very different units,
  and a layer of the Earth's mantle in metres and seconds are of this kind: warned about, not right. Write
  the equations without dimensions, with every unknown scaled to order one: with 0.5.2 that form was right in all solves tried (72 and 36).
  Above 4000 unknowns the test that tells such modes from rounding is not made.
  **`sensitivity()` at tiny rates is not cured**, and can be wrong without a warning (often 0 for a slope of 1). We tried models with one
  fast scalar and several slow ones, the parameter on one of the slow ones, with rates and units spread over many decades: 41 of 1042
  calls were wrong by more than 0.1 %, 27 of them without a warning, at rates up to 1e-10. A note about a multiple eigenvalue can be false
  there. To be sure, take the difference of two `eigenvalues()` calls, at p and at 0.999 p.
- **`critical()` at tiny rates** can return a wrong threshold with `verified=True`: 9.86844 for 9.86960, for rates near 3e-15 beside a fast
  scalar. This was 1 of 400 models with slow scalars; in models close to that one the threshold was up to 2 % off. All these gave a
  warning about the resolution or the accuracy. With `P = m.parametric(N, over="g")`, find by bisection where the real part of
  `r.values[r.order()[0]]`, `r = P.solve(g=...)`, changes sign: right to 1e-6 in all 490 models tried.
- **Floquet exponents by `method="hill"` can miss the leading exponent when lengths are large numbers**
  (measured on 0.5.2; earlier versions were not measured; found after the release). It concerns a problem that
  you write yourself for `conatus.growth.floquet_exponents` with a vorticity and a streamfunction,
  `w + q*lap(psi) = 0`, and psi and its normal derivative given at the walls. The exponents are computed
  correctly, but the check of their residual then sets right ones aside. The ones returned are true exponents,
  but the leading one may not be among them, and there is no message. A flow can look much more stable than it
  is.
  - *An ordinary case:* a wave of wavenumber k = 1/H in a channel 1000 m deep (walls at y = -H and H, H = 500 m)
    at U0 = 0.1 m/s, in metres and seconds: `dt(w) + 1j*k*U*w - 2j*k*(U0/H^2)*psi - nu*lap(w) = 0` and
    `w + lap(psi) = 0`, with U = U0*(1 - (y/H)^2) + U0*(y/H)*cos(2*pi*t/P), P = H/U0 = 5000 s, nu = 0.001*U0*H,
    N = 48, `Nh=8`, `targets=[0.0]`, `n_modes=3`, `tol=1e-12`. The leading exponent times P is -0.042 - 0.346i.
    Conatus gave -0.278 - 0.642i, without a message (the same with N = 32; with N = 64, -0.097 - 0.498i). At 1
    m/s, and at 0.1 m/s in 300 m, the same channel was right. At depths of 2 km to 1000 km at 0.1 m/s, and 5 km
    to 1000 km at 1 m/s, Conatus stopped with an error ("no Floquet exponent with a residual below 1e-08").
  - *With a period of 1* and walls at y = -H and H (U0 = H): right up to H = 3.2e4. At H = 5.6e4 the leading
    exponent was -0.295 - 0.428i instead of -0.042 - 0.346i, and at H = 1e5 it was -1.176 - 0.667i. From H =
    1.8e5 Conatus stopped with the same error. For a uniform flow U = H*cos(2*pi*t), the second and third
    exponents were missing at H = 5.6e4, and the leading one was right.
  - *The number of exponents returned is no sign:* with 3 asked, the wrong answers came with 1, 2, 3, 4 or 9
    exponents.
  - *What was right:* the same two flows written with `cn.Model` in velocity and pressure, with both methods,
    for H up to 1e7 with a period of 1, and for depths of 1 km to 1000 km in metres and seconds.
  - *What to do:* there are two remedies, both run on 0.5.2. Write the problem with the half-height as the unit
    of length, H/U0 as the unit of time and q = 1; the same channel then gives -0.042 - 0.346i. Keep q near 1
    there: with H = 1 and q = 1e-8, one exponent came back for the three asked. Or use `method="monodromy"`
    (here `steps=200, scheme="RK443"`). In metres and seconds it agreed with the half-height units to about 1e-8
    (exponents times P) for depths of 1 km to 100 km, and stopped with an error at 300 km and 1000 km.
  - *Results already made:* look at `fl.details["dropped (residual >= 1e-08)"]`, the number of candidates set
    aside. If it is not 0, compute again with one of the two remedies. With a target of 0 it was above 0 in
    every wrong answer we measured. With a target far from the leading exponent, 0 proves nothing: with a target
    of -3, in the same code, 54 of the 55 answers that missed the leading exponent had 0. Compute those again,
    with a target near 0 or with `method="monodromy"`. (An earlier version of this note said that 0 came only
    with right exponents.)
  - *Not tested:* a `cn.Model` in vorticity and streamfunction (Conatus refused the channel written that way,
    because its base flow multiplies psi), other pairs of unknowns of very different sizes, and other
    geometries.
  - Not corrected in 0.5.3.
- **Equations of very different sizes** (unknowns in units many powers of ten apart, or lengths very far apart): an implicit solve can still
  lose digits, an adjoint one more than a solve of a run. Most of these losses give a warning ("may lose digits", with an estimate), *not all*:
  the estimate is of the whole solution, and an unknown much smaller than the others can be lost without a message (79 of 422 failing solves
  of a run, in random models chosen for it). Below the size difference from which solves are tested, about 1 solve of a run in 3000 failed. Many warned solves are
  right: 665 of 827 in one sample, 1305 of 1623 in the other. In rare cases 0.5.3 is less accurate than 0.5.2, with a warning: 8 of 4744 systems
  with very large size differences (stratified flows, a chain of scalars, flows in an annulus or a shell with the pressure in a unit of 1e-9 or 1e-6; one keeps
  no right digit), and 3 systems of five coupled scalars in units from 1e-9 to 1e8, off by up to 1.3e-4.
  - *Units:* write the unknowns so that no coefficient is there only because of a unit, `grad(p)` and not `1e-9*grad(p)`. Of 60 warned
    models none was warned after that.
  - *Lengths:* with walls 1e4 apart, or a thin gap at a large radius, measure lengths in the distance between the walls, or in the radius. The
    error fell in 87 of 94 such models, and 41 were still warned. It does not help a box 1e4 long and 1e-3 high.
  - *Convection in viscous or thermal units* is tested at each new time step from a Rayleigh number of about 1e4 to 1e5 on: a run whose step
    changes all the time takes 1.4 to 2.1 times as long. Free-fall units avoid it.
  - *On a GPU* the better elimination does not exist: the warning advises the CPU. This warning was not run on a GPU.
- **`explicit(...)` written in one equation can also change a term of another equation, without a warning**
  (measured on 0.5.2; 0.5.0 and 0.5.1 were not run; found after the release). The equations solved are the right
  ones. What changes is the time scheme: a term that you left to the implicit part is stepped explicitly, so a
  run that should be stable at any time step can grow.
  - *When:* a linear term marked `explicit(...)` in one equation stands, unmarked, in another equation that has
    no mark of its own. A number, a parameter or a given field in front of it makes no difference: with
    `explicit(a)` in one equation, `a`, `-K*a` and `f*a` in the other were taken as marked too, whichever
    equation comes first.
  - *How to see it:* `model.explain()` and `sim.explain()` list the terms taken as explicit, with their
    equation. For the model below: `linear terms explicit by your explicit(...): a [eq0], -K*a [eq1]`. A term
    that you did not mark should not be there.
  - *What we measured:* `dt(a) - lap(a) - K*b = explicit(a)` and `dt(b) - lap(b) = -K*a` on (0, 1), both zero at
    the walls, N = 24, from a = sin(pi z) and b = 0. The exact solution never exceeds 1.

    | | SBDF1 | SBDF2 | CNAB2 | RK443 |
    |---|---|---|---|---|
    | K = 1e4, dt = 1e-3, 20 steps, as written: largest coefficient | 2e39 | 3e38 | 4e36 | 3e102 |
    | the same with either workaround | below 1 | below 1 | below 1 | below 1 |
    | K = 100, dt = 1e-3, t = 0.1, as written: error | 7e-3 | 3e-3 | 3e-3 | 4e-5 |
    | the same with either workaround | 6e-2 | 6e-3 | 1e-3 | 4e-5 |

    With the workaround the first run is stable, not accurate: K*dt = 10 is too large a step to follow the
    oscillation. Where the step is small enough for both, the two forms differ by the error of the time scheme,
    in either direction.
  - *What to do:* mark as implicit another term of the second equation, one that is implicit anyway:
    `dt(b) - implicit(lap(b)) = -K*a`. Or write the marked term with a given field equal to 1, `explicit(one*a)`
    with `m.given(one=lambda z: 1 + 0*z)`. We ran both; each term then goes where it was written. Do not mark
    the term itself: `implicit(-K*a)` beside `explicit(a)` is refused, with a message about "whole terms".
  - *The same message on a right model:* `explicit(a)` in two equations, or twice in one equation, is refused in
    0.5.2 too, as if the mark did not cover a whole term. Nothing is computed in that case.
  - *Results already made:* a run that stayed bounded and does not change when the time step is halved is not in
    question. If a run grew, or needed a smaller step than expected, look at that line of `explain()`.
  - Not corrected in 0.5.3.
- **With a strong drift between two walls, `eigenvalues(method="shift-invert")` and `parametric(...).solve()`
  can return wrong eigenvalues without a warning** (measured on 0.5.2; earlier versions were not run). With a
  drift across the walls the eigenvalues of the matrix move by a large amount when its entries are rounded to
  double precision. `eigenvalues(N)` checks this and says "is ill-conditioned". These two calls do not make the
  check, and do not say so.
  - *When:* advection across the walls, `U*dz(u)`, with diffusion `nu` on a length L, and U L/nu of about 80 or
    more. Constant coefficients are enough. With `eigenvalues(N)`, nu = 1 and nu = 0.01 gave errors of similar
    size at the same U L/nu.
  - *What we measured:* `s*u - nu*lap(u) + U*dz(u) - G*u = 0`, u = 0 at z = 0 and 1, nu = 1. The exact leading
    eigenvalue is G - U^2/(4 nu) - nu pi^2. Relative error of the first value returned, N = 64 and 128:

    | U L/nu | 60 | 80 | 100 | 133 | says something |
    |---|---|---|---|---|---|
    | `eigenvalues(N, method="shift-invert", ...)` | below 3e-7 | 2e-4 to 10 % | 4 % | 6 % to 17 % | no |
    | `parametric(N, over=...).solve(...)` | below 4e-6 | 1 % | 6 % to 9 % | 22 % | no |
    | `eigenvalues(N)` | below 9e-6 | 1 % to 2 % | 8 % to 10 % | 21 % to 23 % | warning |
    | `eigenvalues(N, drift=3*N//2, drift_tol=1e-6)` | | | | | stops with an error |
    | `least_stable()`, `track()`, `critical()` | | | | | stop with an error |

    The target of the first line was 1 above the exact value.
  - *Too few modes:* `eigenvalues(N)` too was silent at U L/nu = 80 with N = 32 (24 % off) and at 133 with N =
    40 (52 % off). With N = 64 or more it warned in every case with an error above 1e-6. With `drift_tol=1e-2`,
    from 80 on, it returned another mode, far from the leading one, with a warning.
  - *How to see it:* call `eigenvalues(N)` without `method=` and read the warning, or `accuracy_note` of its
    result. That note is empty after the two silent calls, which does not mean that the value is right. Two
    values of N can agree on a wrong value: at U L/nu = 100 `shift-invert` gave -2405 and -2408 at N = 64 and
    128, for -2510. Reversing the drift does not show it either.
  - *What to do:* remove the drift by a change of variable. With u = exp(U z/(2 nu)) w the equation becomes
    `s*w - nu*lap(w) + U**2/(4*nu)*w - G*w = 0`, with w = 0 at the walls and the same eigenvalues. Every call of
    the table was then right to 3e-15 at the four values of U L/nu, `least_stable()`, `track()` and `critical()`
    included. A condition on the slope of u becomes one on w and dz(w) (not run). Fewer modes do not help. A
    shorter domain does, but it is another problem, with other eigenvalues.
  - *Results already made:* for values from one of the two silent calls with a drift, run `eigenvalues(N)` once
    on the same model.
  - Not corrected in 0.5.3: the two calls are still silent. One line of the table changes: `least_stable()` stops at U L/nu = 60, and from 65 on it returns a value with two warnings. The value was 1e-3 off at 75, 1 % at 80, 6 % to 9 % at 100 and 22 % at 133. The second warning, "not established", is right; the first blames two merging modes and suggests a smaller error.

Unchanged from 0.5.2:

- Algebraic rows whose right-hand side depends on the unknowns hold at the new time only if the
  initial state satisfies them. After a restart, MCNAB2 and CNLF2 return first-order multipliers
  until a step mean is available.
- On compound Chebyshev intervals the tau entries gather rounding noise up to about 2e-7 after
  800 steps (the solution stays at 5e-15).
- A CFL loop with `run(until=)` must choose a dt that lands on `until`.
- The time-stepped gains and the native `h2_norm` and `hinf_norm` use the tau pencil.
- With the Galerkin generator, rounding grows like eps N^4 where the constraints couple the
  unknowns (Couette at kx != 0).
- `cn.time_average` does not detect long memory; `SPOD.confidence` covers the Welch expectation,
  not S(f).

## [0.5.2] - 2026-12-18

A correctness release: it fixes wrong results given without a warning by 0.5.1 and earlier
releases, and three known limitations of 0.5.1. Some results change; see Behaviour changes.

### Fixed: wrong results without a warning

- `PeriodicNewtonSolver` accepted a phase condition on an operator whose coefficients pin the phase:
  the multiplier absorbed the coefficients (mu = -1.1e-4 for a forcing 1e-4 cos(x + 0.4)) and the
  state came back at the wrong phase, because the drift test allowed 1e3 tol x the terms. It now
  allows max(tol, rounding) x the terms and says why. Affected: 0.1.0 to 0.5.1.
- `PeriodicNewtonSolver` with an unknown carrying a large x-dependent background (T = theta +
  c cos 2x, c = 1e6 to 1e9) "converged after 1 iteration" with theta 0.46 to 2.9 off. A single
  correction is no longer enough unless the residual is at rounding, and a note says when a background
  may limit the accuracy of theta to tol x c; write the equations for theta to measure it. Affected:
  0.1.0 to 0.5.1.
Time stepping

- `EmbeddedError` divided the error of an unknown by its constant offset: an unknown varying by
  less than about 1e-8 of its size (300 K with a microkelvin fluctuation) was measured against its
  whole size, and RK443 with `tol=1e-6` returned an error of 0.57. The error that varies in space is now
  measured against the current variation of the unknown, and its uniform part against the current
  mean (or the variation, when larger); the offset enters the first only through its rounding.
  Nothing is measured against a past maximum. Affected: 0.1.0 to 0.5.1.
- The start rule took initial data that violate a wall condition as consistent when the wall value
  carried a large offset (`T = T0` at the walls, data `T0 + cos(pi x)`, `T0` 1e10 times the
  fluctuation), or when a small unknown sat beside one held at 1e10 or more: no
  `InitialDataWarning`, no damped start, CNAB2 and RKGFY 130 to 700 times less accurate. Each row
  is now judged on its own scale, without the constant part of each component (a vector offset
  `U0 e_x` included). Affected: 0.5.1.
- With `initial=True`, the t0 row of output files held an unknown without time derivative that was
  not given in the data (`psi` of `lap(psi) + w = 0`) as 0, while `explain()` said it was computed.
  Affected: 0.5.1.
- `sim.properties` after a second `sim.initial()` returned the reductions of the previous
  trajectory until the next evaluation (`p.max("T")` 1.04 for a state whose maximum was 2.95).
  Affected: 0.1.0 to 0.5.1.
- On a disk, annulus, cylinder, shell or ball, eigenvalues and time-stepper states had no
  resolution check: an under-resolved answer came back without a warning (rotating-shell onset at
  Nr = 32: growth rate 18 times the converged one; disk libration at Nr = 32: velocity 11 % off).
  These plans now have the spectral-tail check, the flags and the warnings of Cartesian plans.
  Affected: 0.1.0 to 0.5.1.
- On a disk or a ball, the statement of a direct solve (`plan.solve()`,
  `conatus.resolution.solution_tails`) measured one window at the top of the radial array, which is
  padding for the rows of large m or l: such rows were never judged (a disk solution 57 % off came
  back with a worst tail of 2e-15). Each row is now measured over its own length. Affected: 0.2.3 to
  0.5.1.
- A large constant offset made a field read as resolved: a variation below 1e-12 of the mean was
  taken as constant (an unresolved Burgers run written as 1e12 + u reported tail 0, no warning).
  The tail is now measured without the mean and reported with the rounding of the mean beside it;
  a tail at or below that rounding is not judged. Affected: `resolution_report` and the
  statement of solves 0.1.0 to 0.5.1 (up to 0.5.0 the tail was measured against the largest
  coefficient, the mean included).

Steady states, orbits and eigenvalues

- `NewtonSolver` and `PeriodicNewtonSolver` reported convergence far from the solution when the
  unknowns carry a large constant (T = T0 + theta): the tolerance was read against the offset
  (Swift-Hohenberg at `tol=1e-10`: 46 % off at T0 = 1e9; Bratu at `tol=1e-11`: 2.2e-2 off at
  c = 1e9). A tolerance the offset makes unreachable is now reported as not converged, with the
  accuracy reached. Affected: `NewtonSolver` 0.1.0 to 0.5.1, `PeriodicNewtonSolver` 0.5.1.
- `NewtonSolver` with an unknown that carries a background (U = c z + u) reported convergence far
  from `tol` (Bratu, c = 1e9, `tol=1e-11`: 2.4e-5 off), or returned the guess itself after 0
  iterations (`tol=1e-6`: 70 % off). Each equation is now judged against its own terms, not its
  linearization, and convergence also needs the last Newton step below `tol` (one iteration more
  per solve). Affected: 0.1.0 to 0.5.1.
- `NewtonSolver` and `PeriodicNewtonSolver` with `require_convergence=False` returned an unconverged
  iterate with only the result's `converged` flag to say so. They now also issue a
  `CorrectnessWarning` with the accuracy reached. Affected: 0.1.0 to 0.5.1.
- `PeriodicNewtonSolver` without a phase condition converged at an arbitrary phase when the
  coefficients vary but cancel ((w^2 + v^2 - 1) u with w = cos x, v = sin x) or pin the phase only
  weakly (1e-6 sin x u). The symmetry is now decided by shifting the coefficients, and a weakly pinned
  phase is refused with the fix (a phase condition). Affected: 0.1.0 to 0.5.1.
- `PeriodicNewtonSolver` without a phase condition converged at an arbitrary phase when an
  x-dependent coefficient was in fact constant (`w = 0 * cos x`). The translation symmetry is now
  decided from the operator, and the phase condition is required there. Affected: 0.1.0 to 0.5.1.
- `res.mode(i)` was normalised on its largest grid value, so the same converged mode at two
  resolutions differed by up to 5e-3. It is now normalised on the maximum of the expansion,
  between the grid points; maxima of equal height (to 1e-6) are told apart by position, and along
  a periodic axis where |q| is constant the phase is set at the start of the period (up to 16 equal
  maxima, eigenvectors accurate to better than 1e-6). Affected: 0.1.0 to 0.5.1.
- `generalized_eigenvalues(J, M)` left out the roots it could not tell from infinite ones (beyond
  about 1/(n eps) times the slowest rate where M is numerically singular, e.g. 1e17 of
  J = diag(-1, 1), M = diag(1, 1e-17)) and returned the array without saying so; a count of
  unstable roots read from it could be wrong. It now warns (`CorrectnessWarning`), and
  `pencil_spectrum(J, M).count_range(tol)` gives the range of counts. Affected: 0.1.0 to 0.5.1.
- `critical()` at a multiple root returned a value 7e-6 off for `xtol=1e-9` without saying so. It
  now gives the accuracy reached (`CriticalPoint.accuracy`, a `CorrectnessWarning`). Affected:
  0.1.0 to 0.5.1.
- Dense eigenvalues far beyond the slowest rate lost digits in some time units (1e13 returned as
  9.9997e12); poorly resolved pairs are now refined by Newton, and a refinement that would merge
  two eigenvalues of a cluster is rejected and named in the log. Affected: 0.1.0 to 0.5.1.
- The Galerkin generator of `state_space` lost digits on slow modes (Couette H2 lift-up
  coefficient 8e-10 off at N = 80); its basis is now built per group of coupled unknowns. This
  helps where the constraints keep unknowns apart (Couette at kx = 0); at kx != 0 the loss remains.
  Affected: 0.5.1.

### Fixed

- Equivalent spellings of a linear equation give the same model: `dt(u) = lap(u - g)`,
  `div(grad(u - g))` and `integ(psi - c) = 0` were stepped explicitly or refused; a written gauge
  with a factor (`2*integ(psi) = 0`, `0 = integ(psi)`) was refused.
- `from_dedalus` translates grid expressions on their own line (`x = r*np.cos(phi)`), skips
  output-only expressions (an analysis task's vorticity, an unused CFL) instead of marking the
  translation incomplete, and reads `d3.Differentiate(u, coords['x'])`.
- `integ(b, (phi, z))` is read as `integ(b, phi, z)`.
- A boundary-value solve whose right-hand side cancels to rounding (the Lane-Emden example) no
  longer warns "under-resolved" on that rounding.
- `TerrainSimulation.run(until=)` refuses a non-finite or non-numeric `until` with a typed error
  and keeps an exact clock (t = 100.0 after 1000 steps of 0.1).
- `sim.output(path, {"tt": "t"})` and `sim.properties(tt="t")` accept the time and parameters.
- A disk with too many azimuthal modes for its radial resolution is refused with the cause and the
  shapes that work, instead of a bare rank error.
- A written gauge with zero-mean initial data no longer raises a false `InitialDataWarning`.
- An adaptive run from a small seed whose variation decays while its mean grows (the logistic
  equation from 1e-9) no longer stops at the step cap: 0.5.1 reached t = 5.3 in 40000 steps, now
  t = 10 in 514.

### Behaviour changes

- A term linear in the unknowns whose coefficient holds the time `t` is stepped explicitly where it
  is written; on the right-hand side it was refused in 0.5.0 and 0.5.1. A left-hand term written
  with `t` is still refused.
- `pencil_spectrum` and `generalized_eigenvalues` split finite and infinite roots as `solve_dense`
  does, independent of the scale of each equation and of the time unit. Where M, with the rows of
  the pencil equilibrated, is numerically singular (this includes M = I beside rates more than
  1/(n eps) apart, as J = diag(-2e-9, 1e8)), a root more than about 1/(n eps) times the slowest
  rate is removed and flagged (`ambiguous`, `ambiguous_removed`,
  its value in `ambiguous_values`); counts become ranges (`PencilSpectrum.count_range`; curve data
  `unstable_range`, `crossing_range`, with `unstable` and `crossing_count` None where the range is
  not one number) and `generalized_eigenvalues` warns. The bifurcation test functions use these
  roots with their own rounding level.
- `compare_resolvent_adjoints` takes `generator=` with the default `"galerkin"`, as
  `compare_adjoints`; pass `generator="tau"` for the former comparison.
- Periodic-orbit continuation measures arclength in the units of the start point; step sizes along
  curves change.

### Added

- `CriticalPoint.accuracy`, `PencilSpectrum.ambiguous_values`, `expert.LBVPSolution(..., cancel=None)`.

### Documentation

- The time-steppers guide gives the observed stiff order and pressure order of the 13 schemes; the
  Dedalus page gives the CFL factor against Dedalus and its `ncc_cutoff` default; the geometries
  guide states the disk truncation limit.

### Known limitations fixed

- `NewtonSolver` with a large additive offset (0.5.1 known limitation): fixed for a constant and for U = c z + u, see
  above; not when the background is itself an unknown, see its entry in the known issues.
- Periodic-orbit continuation in state units 1e-8 now turns a fold of cycles.
- `res.mode(i)` normalisation across resolutions: fixed, see above.

### Known limitations

- **Time-stepped incompressible flow between plane walls can go wrong on a grid that is fine along the
  walls** (0.5.0, 0.5.1 and 0.5.2; found after the release). The shortest waves along the walls grow:
  the run stops on NaN, or ends normally with a wrong answer and an `UnderResolvedWarning` on `p` that
  names the wrong cause (more points along the walls make it worse). Plane Poiseuille flow with
  N = (200, 64): NaN at Re = 3000 and 5000; at Re = 1500 the run ended normally with the mean wall
  shear 0.9 % too high. Rayleigh-Benard convection (Pr = 1) stops on NaN at Ra = 1e7 with N = (384, 96)
  and at Ra = 1e8 with N = (512, 128); with a small factor on `div(u)`, as below, both run to the end.
  - *When:* compute x = Re k^2 / N^3, with lengths in half-gaps, k the largest wavenumber of the grid
    along the walls (pi Nx / Lx) and N the points between the walls. In dimensional units
    x = L (k L)^2 / (nu N^3), L the half-gap, for `div(u) = 0` and `dt(u)` written with coefficient 1.
    With a viscosity that varies, take its smallest value; a viscosity that vanishes somewhere is not
    covered by this rule. Stay below x = 3: in 400 random channels no growing mode was found below
    x = 4.6. Wrong runs were seen from x = 24.
  - *What to do:* write the continuity equation as `0.01*div(u) = 0`. The equations are the same and `u`
    and `p` keep their meaning; at x = 57, 114 and 191 the wall shear then agrees with a run at N = 128
    to 1e-8. The factor 0.01 is enough up to about x = 400; above, write 2.5/x in its place (added on
    25 December). In 154 random channels that grow as first written, 57 still grew with 0.01, all above
    x = 1300, and none with 2.5/x. A factor smaller than needed did no harm in our runs. In the ready-made models (`cn.problems.native.channel`, `plane_couette`,
    `rayleigh_benard`, the Stokes and Ekman layers) the equation cannot be changed: take more points
    between the walls (N^3 > Re k^2 / 3), or write the model out with the changed line.
  - *Runs already done:* if x is above 3, look at the velocity spectrum along the walls. Energy that
    rises towards the shortest waves is the sign; the total energy does not show it.
  - Steady solves, periodic boxes, sine/cosine walls, disk, pipe, annulus and ball do not use this term.
    The spherical shell showed no growth in its test runs. Corrected in 0.5.3.
- **Diffusion with a coefficient that varies strongly between two walls can grow instead of decaying**
  (measured on 0.5.2; earlier versions were not measured; found after the release). With `dt(q) - div(mu*grad(q)) = 0`, q = 0 at both walls z = -1, 1 and mu = 1e-4*exp(2*z),
  every solution decays, but the computed one has a growing mode, of rate 0.34 at N = 24 and 7.8 at
  N = 48. The profile is smooth and positive; more points make it worse. The run stops on NaN, or
  ends with finite wrong values (error 6.7e-3 at t = 4 for N = 32, against 5e-6 with the remedy below). Variable viscosity is concerned in
  the same way.
  - *When:* the coefficient of the highest derivative varies along a Chebyshev axis and is on the
    implicit side. What counts is the ratio of the largest to the smallest value of mu: in 4337 random
    smooth profiles none of the 2791 with a ratio below 6 grew; growth was seen from 9, and in most
    profiles above 200. A profile chosen to be unfavourable grew at 6.7. This was measured, not proved. A large time step can hide the growth. The
    `UnderResolvedWarning` that may appear names the wrong cause. A mapped domain with a constant
    coefficient did not grow in our tests. `eigenvalues()` sets these modes aside with a warning.
  - *What to do:* divide the equation by mu, so that the highest derivative has a constant
    coefficient. With `r = 1/mu` and `h = mu'/mu` as given fields: `r*dt(q) - lap(q) - h*dz(q) = 0`.
    In 100 test runs none grew, against 66 as first written. This is for a scalar, and it has a
    limit (added on 25 December after runs of 12000 steps): it loses digits when the smallest mu
    times dt, divided by the square of the half width, is very small. On N = 32 with RK222 the
    relative error was about 1e-3 at 1e-10, 1e-2 at 1e-11 and 0.1 to 0.3 at 1e-12, and one run at
    1e-14 grew; no message says so. Keep that number well above 1e-10, and compare with a run at a
    larger dt.
  - *For a velocity there is no safe remedy yet* (corrected on 25 December: this note first gave the
    divided form `r*dt(u) - lap(u) - h*dz(u) + r*grad(p) = 0`). For a viscosity that varies by a
    factor 2e4 it blew up in a long run (12000 steps at dt = 1e-4) that looked right over 800 steps.
    Keep the ratio of the largest to the smallest viscosity below 6, or wait for the correction.
  - Putting only the variable part on the explicit side does not help.
  - *Runs already done:* for a scalar, repeat one with the divided equation and compare. For a
    velocity, compute the ratio; above 6 the run is in doubt.
  - Corrected in 0.5.3.
- **On a half line, a flow towards the wall that grows with the distance makes the solution
  explode** (measured on 0.5.2; earlier versions were not measured; found after the release). The
  equation `dt(q) - nu*lap(q) - c*Z*dy(q) = 0` with `Z = y`, as near a stagnation point, has a
  growing mode in its matrices that the equation does not have, whatever N. With nu = 0.1, c = 0.5,
  N = 32, `RK222` and dt = 1e-3, the exact solution stays below 0.4 and the computed one reached 2e8
  at t = 0.2 and 3e58 at t = 1, without a message about the growth.
  - The seven schemes we tried failed, with q = 0 or dy(q) = 0 at the wall, and with the term
    written as `dy(Z*q) - q` or inside `explicit(...)`. A weaker flow takes longer: with c = 0.1 and
    N = 32 the error was 0.06 at t = 1 and 6e4 at t = 3. A large time step can damp the false mode
    and hide it. On the development version, `Z*Z*dy(q)` and `(1 + Z)*dy(q)` have the same false
    growth.
  - *On the whole line* the same term gives a wrong solution that does not decay, without a warning:
    with c = 1 and a scale of 1, the error at t = 12 was 1.2 at N = 24 and 0.02 at N = 64, where the
    exact solution is 1e-10. With c = 0.1 it was right at N = 48.
  - *What to do:* replace the half line by an interval with a second wall far away, for example
    `cn.walls(0, 10)` with q = 0 at both ends. For c = 0.1, 0.5 and 2, on (0, 6) and (0, 10) with N
    = 48 and 64, the error stayed below 1e-6 over 12000 steps. This holds while the solution stays
    far from the second wall. Diffusion alone on the half line was right over the same time.
  - Corrected in 0.5.3.
- **`least_stable()` can return a slower mode without a warning when the grid is too coarse**
  (0.5.0, 0.5.1 and 0.5.2; earlier versions were not measured; found after the release). When the leading
  mode fails the resolution tests it is set aside, and the next one is returned without a message.
  In 240 solves of ordinary flows on N = 12 to 48, 78 were right, 127 were refused and about 30 were
  wrong with no warning. Rayleigh-Benard convection at Ra = 1e7, k = 3.1, N = 16 checked against 24,
  gave 525.8 for a true growth rate of 2151.4; a rotating case and a Swift-Hohenberg case were
  called stable while they are unstable.
  - *What to do:* check with `eigenvalues(N, drift=...)`, drift being 3N/2: it gave a warning in all
    35 cases where `least_stable()` was wrong and silent. Or compare with a run at 3N/2 or more, not
    at N + 2, which repeated the wrong value in 10 of 34 cases.
  - *Where this check fails too* (added on 25 December): when a slow quantity is carried by a fast
    flow, for example a scalar 100 times less diffusive than heat in convection. In 112 such solves
    `eigenvalues(N, drift=...)` was wrong with no warning in 55: at Ra = 1e10 it returned -0.19 for
    a true growth rate of 69948, and the same value on a finer grid. The only sign is a line in
    `res.log`, "set-aside mode(s) of larger growth lie beyond SET_ASIDE_FAR"; it calls them tau
    modes, which can be false. If it is there, the leading mode is not established.
  - *What to do then:* run `eigenvalues()` with `spurious="none"` and without `drift`, at N and at
    3N/2 or 2N, and take the fastest mode of the first run that the second also has within 1 %. On
    0.5.2 this gave the right mode in all 56 cases of this kind that we tried, and in 6 of 6 for
    plane Poiseuille flow at Re = 5772 and 10000. With 0.1 % it failed in 2 of 56.
  - `critical()` gave no wrong value for these flows, but its message that the growth rate keeps one
    sign over the interval can be false for the same reason.
  - 0.5.3 warns in these cases.
- **Stability about a given base state: `linearize(about=...)` can misread the base** (measured on
  0.5.2; earlier versions were not measured; found after the release). The base is read at the grid
  points and at 64 instants per period, and what these miss is not always reported.
  - *A travelling wave with `period=`,* for example `3*cos(x - 2*pi*t)`, can be taken as uniform
    along x, with the default options and no warning. `optimal_gain` returned a value in 230 of 450
    cases and refused the others. The same wave shifted along x gave 1.876 and 0.424, where the two
    must be equal. `floquet` did the same in 60 of 96 cases. *What to do:* do not use `period=` with
    a base that varies along a periodic direction; there is no safe remedy yet.
  - *Fast oscillations in time:* `floquet` with a base in `cos(2*pi*m*t)`, period 1, was right for m
    = 1 and 8, refused m = 20 and 40, and returned 11.33 for 5.33 at m = 64 and 128 with no message
    about the base. *What to do:* keep the frequencies of the base well below 64 per period.
  - *A base state too sharp for the grid across the walls:* `floquet`, `optimal_gain` and
    `resolvent` do not report it, and `eigenvalues()` misses the narrowest cases (a spike of width
    1e-4 on N = 64 gave -3.47 for 23.98). In our cases this needed `base_residual="accept"` or a
    time-periodic base: the default check of a steady base refuses one that does not solve its
    equations on the grid, but it is not made for a periodic base. *What to do:* repeat with twice
    the points, and leave the default check on.
  - *A wrong velocity beside a much larger force* (added on 25 December): the default check of a
    steady base compares what is left of its equations with their largest term, so a wrong velocity
    can be accepted, and called a steady solution by `explain()`, when buoyancy or a force held by
    the pressure is much larger than the viscous one. The results are then those of the wrong flow,
    and the sign of the growth rate can be wrong. Plane Poiseuille flow at Re = 1e4, k = 1, with a
    uniform buoyancy 1000 times the inertia: the right base gave the known growth rate 0.00374; a
    velocity 10 % too small was accepted and gave 0.00298, and one of half the right size gave
    -0.00088, a stable flow for an unstable one. In a channel heated from below, a velocity wrong by
    10 % was refused at Ra = 1e4 and 1e5 but accepted from Ra = 1e6; there the phase speed was wrong
    by 10 % and the growth rate hardly changed. In these tests the right base was accepted, with its
    right result. *What to do:* check the balance of each velocity component of your base by itself
    (for a channel, force plus viscosity times U'' must be zero), or check the base once with the
    large force removed when it does not change the flow.
  - With `base_residual="accept"`, a steady base that varies along x between the grid points only,
    such as `cos(4*x)` on 4 points, is also taken as uniform. *What to do:* give more points along x
    than four per wavelength.
  - Corrected in 0.5.3.
- **`CNLF2` returns a wrong pressure after a few hundred steps** (measured on 0.5.2; 0.5.1 has the
  same code, 0.5.0 does not; found after the release; wording corrected on 25 December). In
  velocity-pressure form between plane walls, the constant level of the pressure grows by a factor
  of about 1.19 per step, starting from rounding, without a message about it. In our linear tests
  (channels with no-slip or stress-free walls, and convection below onset) it showed after 400 to
  800 steps, whatever the time step, and the run stopped with a `NumericalError` after 4300 to 4800
  steps. Pressure differences are lost too once that level is large. The velocity stayed right in
  these flows. A flow whose mean pressure is exactly zero at the start and stays so did not show it.
  - *The velocity can be wrong too* (added on 25 December). In an annulus, a disk and a ball, with
    nu = 1e-3, half gap or radius 1, N = 32 and dt = 1e-4, the velocity was wrong by step 400 to
    600; at dt = 1e-2 it was right up to step 2000, with a wrong pressure in the annulus and the
    disk. These runs stopped between steps 4100 and 4400. The equation `dt(lap(q)) - nu*lap(lap(q))
    = 0` with q = 0 and dz(dz(q)) = 0 at both walls, which has no pressure, went wrong by step 200.
  - *What to do:* use another scheme, for example `SBDF2` or `RK222`. The 12 other schemes ran 20000
    steps in the same three flows without this growth.
  - *Runs already done with `CNLF2`:* do not use the pressure, nor what is computed from it. In an
    annulus, a disk or a ball, or for a streamfunction equation, repeat the run with another scheme.
  - Corrected in 0.5.3.
- **Very small time steps between walls lose digits, or make a solution grow** (measured on 0.5.2; earlier versions were not
  measured; found after the release). The solve of the implicit part is less exact than it should be
  when `nu*dt`, divided by the square of the half width, is very small, `nu` being the smallest
  diffusivity or viscosity. No message says so. Over 100000 steps of a heat equation and of a
  channel flow (RK222 and SBDF2, half width 1) the relative error was at most 6e-11 at 1e-6; 2e-8 to
  1e-7 at 1e-8, 2e-5 to 4.5e-4 at 1e-10 and 2e-3 to 8e-2 at 1e-12 for N = 32. On N = 96 it was
  smaller: 3e-10 at 1e-8 and 2e-6 at 1e-10.
  - *Stress-free streamfunction equations are hit much harder* (added on 25 December). For
    `dt(lap(q)) - nu*lap(lap(q)) = 0` with q = 0 and dz(dz(q)) = 0 at both walls, N = 24 and RK222,
    the relative error after 10000 steps was 3e-5 when that number is 1e-6, 9e-3 at 1e-7 and 0.4 at
    1e-8. At 1e-9 and below the solution grew without bound. SBDF2 and CNAB2 grew too, and a smooth
    start does not help. No message names the cause.
  - *What to do:* compute that number for your run. For this streamfunction equation keep it at 1e-6
    or more. For the others, below 1e-9, repeat with a larger dt and compare. This lowers the risk and does
    not remove it: among 188 random models chosen because they lose digits, 37 of 820 solves still had an
    error above 1e-6 with that number at 1e-6 or more, most of them with a magnetic field, and 99 of 1356 at
    1e-9 or more. See the entry "Implicit solves can lose digits".
  - With a coefficient that varies strongly between the walls the loss is larger, see the entry on
    variable diffusivity above.
  - Corrected in 0.5.3.
- **Adaptive time steps can miss their tolerance when they start during a run, after a restart, or
  from a very small perturbation** (measured on 0.5.2; earlier versions were not measured; found
  after the release). When `EmbeddedError(..., adapt=True)` is made on a simulation that has already
  run, or after `restart()`, and the flow has a pressure between walls, the time step can grow far
  beyond what the tolerance allows. Rayleigh-Bénard at Ra = 1e5 on 32 x 24 points with tol = 1e-6,
  continued from a checkpoint, had a relative error in the velocity of 1.2e-3 with RKGFY, 1.1e-4
  with RK222, 6.1e-5 with RKSMR and 8.1e-6 with RK443; the same runs without the restart had 1e-9 to
  2e-7. These errors depend on rounding: in a nearly identical setting the same restart with RK222
  was only 5e-7 off. A warning is given, but it names only a tau unknown such as `tau_p`, not the
  velocity. In another case, without a checkpoint (temperature offset 300, RK443, 40 constant steps,
  then adaptive steps), one run stopped on NaN and a repeat ended 5.9e-3 off. It also happens from
  t = 0 when the velocity starts very
  small: conduction plus a perturbation of 1e-8, with RK443 and tol = 1e-6, gave a velocity 7.2e-3
  off, this time with a warning that names it. A start from a perturbation of 1e-2 was right.
  - *What to do:* use a constant time step, no larger than the last one before the checkpoint, and
    check it against a run at half the step. In the same flow, constant steps with RK222 stayed
    within 1.8e-6 of the reference over 12000 steps. Only this flow was measured. A sudden growth of
    the time step is the sign of the fault.
  - In a spherical shell the restarted fields were right, with about 9 times more steps. Without a
    pressure the restart is exact.
  - Corrected in 0.5.3.
- **On a disk or an annulus, a coefficient that is not a number is taken as zero** (measured on
  0.5.2; earlier versions were not measured; found after the release). When a coefficient evaluates
  to NaN or infinity at some points, it is dropped instead of being refused, and the solution is
  wrong without a message from Conatus. This can happen with a formula that is finite everywhere:
  for `lap(u) - log(U - 1)*u = f` on a disk, with U = 1 + exp(-k*r) and N = 48, the interpolated U
  dips below 1, and u was 71 % off for k = 10 and 107 % off for k = 15. On an annulus `1/(U - U0)`
  with U0 = 1e9 gave errors of 1e-3 to 6e-2. In a box such a coefficient is refused. In a ball and a
  shell the cases measured were refused too, without naming the cause. The sphere was not measured.
  A right-hand side that is not finite gives a solution that is NaN, without a message.
  - *What to do:* NumPy prints `invalid value encountered` or `divide by zero encountered` when the
    model is built. Do not use the result of a run that printed it, and check that each coefficient
    is finite on a fine grid.
  - 0.5.3 refuses such a coefficient.
- **A run that blows up can be counted as one that decays, in `ensemble_fate` and `EdgeTracker`**
  (measured on 0.5.2; earlier versions were not measured; found after the release). A state that has
  become NaN is passed to your classifier, and a comparison with NaN is false. With a test such as
  `max(abs(u)) > 1`, the member that blew up was labelled as decaying. Two related cases give a
  false assurance: `linearize()` reports a steady residual of zero when a given source or wall value
  is NaN, and `unstable_manifold` can accept a polynomial degree as exact when the vector field is
  not defined at one of its test points.
  - *What to do:* let the classifier test `numpy.isfinite` first and give a state that is not finite
    its own label. Check that the data given to `linearize()` and the vector field given to
    `unstable_manifold` are finite in the range used.
  - Corrected in 0.5.3.
- **`solve()` and `simulate()` may not warn of a grid that is too coarse on the infinite line, the
  half line, compound walls or a `MappedBox`** (measured on 0.5.2; earlier versions were not
  measured; found after the release). The solution is the one of the grid you gave, but no warning
  says that it is far from the exact one. In a survey against closed forms, every run on the line
  with an error above 1 % was silent (36 of 36), and so were 14 of 33 on the half line, 12 of 29 on
  compound walls and 5 of 5 in a mapped box; for `solve()`, 90 of 90, 54 of 54, 101 of 117 and 12 of
  12. Example: for a smooth pulse on the line, a run was off by 0.74 of the variation of u at N = 12
  and by 0.076 at N = 24. The same smooth cases converge to rounding or to the error of the time
  step on a finer grid.
  - *What to do:* on these axes repeat the computation with 3/2 times the points and compare; on the
    line and the half line, also try another scale of the basis. For runs on the line and on
    compound walls, and for `solve()`, `explain()` says that the check is not available or that the
    solution is not judged; for a run in a `MappedBox` it says nothing.
  - 0.5.3 warns in these cases.
- **A boundary condition with a varying coefficient can make a diffusion grow** (measured on 0.5.2;
  earlier versions were not measured; found after the release). With constant diffusion, `dt(q) -
  lap(q) = 0` between z = -1 and 1, the condition `mu*dz(q) = 0` with mu = exp(2*z) is the same as
  `dz(q) = 0`, but the computed problem has a false growing mode. With RK222 and dt = 1e-5 the run
  stopped with a `NumericalError` for N = 16, 24, 32 and 48. A larger dt can hide it: at dt = 1e-3
  the runs with N = 24 to 65 were right. With a stronger variation (a factor 1000 between the walls,
  N = 32, dt = 1e-5) the run ended normally with values of 1e230. The `UnderResolvedWarning` that
  may appear names the wrong cause: more points do not help. mu = 1 + 0.5*sin(3*z) and 1 + 0.1*z
  were right. The same happens on a half line: `dt(q) + nu*lap(lap(q)) = 0` with q = 0 and `(1 +
  y**2)*dy(q) = 0` reached 4e147 with N = 8 and dt = 1e-3, without a message about the growth.
  - *What to do:* when the right-hand side is zero, divide the condition by its coefficient and
    write `dz(q) = 0`. All the runs with constant diffusion written so were right over 12000 steps,
    at dt = 1e-3 and 1e-5.
  - This does not help when the diffusivity itself varies: see the entry on variable diffusivity
    above.
  - Corrected in 0.5.3.
- **`NewtonSolver` can announce convergence while one component of a vector is wrong** (measured on
  0.5.2; earlier versions were not measured; found after the release). The test of convergence looks
  at all the components of a vector together. When a force on one component is very large, the error
  of another component is hidden behind it: `converged` is True and there is no warning. Example: a
  vector u on [-1, 1] with -u_x'' + u_x**2 = 2 and -u_y'' = 2*B, N = 32; u_x does not depend on B
  and is of order 1. With tol = 1e-8 the error of u_x was 1.5e-7 at B = 1e6, 0.074 at B = 1e8 and
  0.72 from B = 1e10. With tol = 1e-6 it was 0.074 at B = 1e6 already. A stricter tol only moves the
  limit (0.074 at B = 1e12 with tol = 1e-12), and damping = 0.5 makes the error larger.
  - *What to do:* write the components as separate scalar unknowns with their own equations, or
    remove a large force that does not change the component you want. In this example both gave an
    error below 1e-14 for every B up to 1e12. A flow with a pressure was not tested.
  - *Solutions already computed:* evaluate the residual of each component by itself. In every case
    measured, the residual of u_x followed its error.
  - Corrected in 0.5.3.
- **A given factor in an explicit or nonlinear term is wrong on a line or a half line** (measured on
  0.5.2; earlier versions were not measured; found after the release). On `cn.line` and
  `cn.half_line`, a function given with `m.given` that does not decay far away, such as Z = y, is
  replaced by another function when it stands in an `explicit(...)` term. A nonlinear term with such
  a factor goes through the same code. Example: `dt(q) - nu*lap(q) = explicit(c*Z*dy(q))` with Z =
  y, nu = 0.1, abs(c) = 0.5 and RK222. After 3000 steps the error was between 1.6 % and 8 % on the
  half line and between 1e-4 and 3e-3 on the line. It was about the same with 32 and 64 modes, and
  no message named the cause.
  - *What to do:* do not use such a factor in an explicit or nonlinear term on these two axes. More
    modes do not help.
  - Writing the term on the implicit side is not a general way out: see the entry on a flow towards
    the wall of a half line.
  - Corrected in 0.5.3.
- **A coefficient such as 1 + exp(-y) on a half line can be accepted and give a false growth**
  (measured on 0.5.2; earlier versions were not measured; found after the release). On an unbounded
  axis a varying coefficient must be a polynomial, and others are refused. With enough modes this
  test lets some others pass. Example: `dt(q) - nu*div(mu*grad(q)) = 0` with mu = 1 + exp(-y), nu =
  0.1, `cn.half_line(0, scale=0.5)` and dt = 1e-3. N = 32 is refused, as it should be. N = 48 and 64
  are accepted, with false growth rates of 6.7 and 13.9, and with q = 0 at the wall the solution,
  which should decay, reached 32 and 8e11 after 3000 steps. No message named the coefficient. With 1
  + exp(-y/2), N = 32 is accepted too.
  - *What to do:* on a line or a half line use only polynomial coefficients. Do not raise N to get
    another one accepted.
  - 0.5.3 refuses such a coefficient.
- **A strong flow through the walls grows without a warning when the grid is too coarse** (measured
  on 0.5.2; earlier versions were not measured; found after the release). With a flow that enters by
  one wall and leaves by the other, the solution has a thin layer at one of them. On a grid that
  does not hold this layer the computed problem has a false growing mode. Example: `dt(q) - lap(q) -
  P*dz(q) = 0` between z = -0.5 and 0.5, q = 0 at both walls, P = 1000, N = 16, SBDF2, dt = 1.9e-5.
  The solution can only decay from its start (at most 1.2), but it was above 3 after 100 steps and
  above 1e30 after 400, without any warning. No growing case with N up to 20 was warned. With 24
  points or more almost all of them were.
  - *What to do:* take N above 4*sqrt(U*H/nu), with U the velocity through the walls and H the
    distance between them. No false growth was found above this limit for U*H/nu up to 1e4, with a
    value or a flux imposed at each wall. Compare with a larger N to know the error.
  - *This limit is for a constant nu.* When nu varies strongly between the walls and the term is written
    `div(nu*grad(q))`, more points can make the false growth worse: in one model its rate went from 1.3e5 at
    N = 16 to 1.8e7 at N = 96. See the entry on a coefficient that varies strongly between two walls. Its
    remedy was not run together with a strong flow.
  - 0.5.3 warns in these cases. The growth itself is not removed yet.
- **Initial data that do not fit a wall value are not reported on curved geometries when the field
  has a very large constant** (measured on 0.5.1 and 0.5.2; found after the release). On a disk, an
  annulus, a pipe and a ball, and in 0.5.2 a shell, the check of the initial data compares the
  misfit at the wall with the whole size of the field. With a temperature of 1e10 plus a variation
  of order 1, wall data off by 1 gave no `InitialDataWarning` and no damped start. With CNAB2 the
  error on 0.5.2 was then 3e-3 to 4e-3, against 3e-5 to 4e-5 without the constant. With a constant
  of 1e5 the warning was given.
  - *What to do:* solve for the deviation from the large constant, or give initial data that satisfy
    the wall conditions.
  - 0.5.3 warns in these cases.
- **A product of two varying coefficients, as in div(rho*grad(u))/rho, can give a false growth**
  (measured on 0.5.2; earlier versions were not measured; found after the release; pipe, ball, sphere,
  pressure and eigenvalues added on 26 December). This is the usual form of diffusion in a stratified gas (a
  star, an atmosphere). Each product is cut to N modes before the next one, and this makes a false
  growing mode when rho varies strongly. The ratio below is the largest density over the smallest.
  - *Where:* `div(rho*grad(u))/rho`, u given at the walls, rho exponential: right at a ratio of 20, false growing mode at
    148, between two flat walls and on a disk, an annulus, a pipe and a ball. More points make it worse. A
    shell refuses this form. `lap(u) + dz(rho)/rho*dz(u)` had a false mode from a ratio of 3000 at N = 32.
  - *Runs:* whether it shows depends on N and dt. With SBDF2, dt = 1e-3 and N = 32, 200 steps multiplied the
    solution by 1e30 on a disk and a pipe, 1e28 on a ball and 1e167 on an annulus. On the pipe and the ball,
    N = 64 at the same dt looked right, and dt = 1e-4 gave more than 1e96. Between flat walls the runs at
    dt = 1e-3 to 1e-5 looked right, and one at 1e-6 grew. On two joined intervals, a run with a ratio of 3000
    grew by 3e30 without any warning. Often an `UnderResolvedWarning` comes, but its advice to raise N makes
    the growth faster.
  - *A flow with a pressure:* convection between two plates, ratio 148, with `div(rho*grad(u))/rho` and
    `div(rho*grad(S))/rho`. RK222 runs at dt = 1e-3 and 1e-4 were right with N = 32 and 64. At 1e-6 with
    N = 32, and at 1e-7 with N = 32 and 64, RK222 stopped on values that are not finite within 100 steps; SBDF2
    did the same with N = 32 within 400. The error message advises a smaller dt, which does not help here.
  - *Eigenvalues:* at a ratio of 148 with N = 32 and 64, `eigenvalues()` still ranked the right modes first,
    with and without `drift=`, for this flow and for one scalar between flat walls and on a disk, a pipe and a
    ball. So did `least_stable()` and `critical()` for the flow. The false modes are flagged and ranked
    last, but without `drift=` they are still in `values`: do not take the largest of `values` yourself. On a
    disk, a pipe and a ball a `CorrectnessWarning` names the false mode.
  - *What to do:* give the logarithm of the density, or its derivative, as one known field computed outside Conatus.
    - Flat walls: g = d(ln rho)/dz with `m.given`, and `dt(u) - lap(u) - g*dz(u) = f`.
    - Disk, annulus, pipe: L = ln(rho) with `m.given`, and `dt(u) - lap(u) - dot(grad(L), grad(u)) = f`.
    - Ball, where this last form is refused: L = ln(rho) and K, the Laplacian of L, both with `m.given`, and
      `dt(u) - lap(u) - 0.5*lap(L*u) + 0.5*L*lap(u) + 0.5*K*u = f`.
  - *How far this was checked:* 12000 steps against an independent code, for one scalar with given values at the walls.
    - Flat walls, disk, annulus, dt from 1e-5 to 0.1: right for an exponential density up to a ratio of 5e8 (N = 32 and
      64), and for a polytrope of index 1.5 at 148 with N = 64. The polytrope with N = 32, or with a larger ratio, was refused.
    - Pipe, dt = 1e-5 and 1e-3: right for the exponential at 148 and 3000 (N = 32), and for the polytrope at 148 (N = 64 and
      128) and 3000 (N = 128; N = 64 is refused).
    - Ball, same dt: right for the exponential at 148 and 3000 (N = 32), and for the polytrope at 148 with N = 128 (N = 64 is
      refused). At 3000 the polytrope is refused at N = 64 and 128.
    - The flow with a pressure, exponential density, d(ln rho)/dz given as a number in every equation: growth rates right at
      N = 24 to 64, and 3000 steps without a false growth at dt = 1e-7 to 1e-3.
  - *A box with a bottom that varies* (`MappedBox`) has the same fault: see its own entry below.
  - *Density that varies with latitude on the surface of a sphere:* rho = exp(a*cos(theta)) was right up to a ratio of
    2.2e4. From 1.6e5 there were false growing modes. With 16 points, SBDF2 and dt = 1e-4 the solution grew to 1e91 without
    any warning. Here more points help: with N = 32 and 48, `div(rho*grad(u))/rho` had the right growth rates up to
    9e6. `lap(u) + dot(grad(rho), grad(u))/rho` was false at N = 32 from 1.6e5, and at 48 from 1.2e6. Give L = ln(rho) and write `lap(u) + dot(grad(L), grad(u))`: right over
    12000 steps at 3000, 1.6e5 and 9e6, with N = 16 and 32. A shell whose density varies with latitude was not measured.
  - *The form `lap(rho)/rho*u` on a sphere:* rho = exp(-D/2*cos(theta)), axisymmetric, 24 and 48 points in
    latitude, compared with an independent code. A steady solve was right up to a ratio of 1.6e5, off by 3e-5
    (24 points) and 1.5e-6 (48 points) at 3.3e6 without a warning, and wrong by 30 % and more from 4.9e8, with
    an `UnderResolvedWarning`; 48 points were no better than 24 there. Runs were right up to 3000; one blew up
    at 2.2e4 (24 points) and one at 1.6e5 (48 points); at 3.3e6 one was off by 8e-4 without a
    warning. False growing modes are in `values` from 2.2e4 with 24
    points and from 1.6e5 with 48, at 3.3e6 with 48 without a warning. Compute lap(rho)/rho outside Conatus and give it as one known field with
    `m.given`: right in all 54 cases, up to a ratio of 5.8e14.
  - *Runs already done:* compute the ratio of the densities. Above 20 the run is in doubt; repeat it in the form above
    and compare.
  - Corrected in 0.5.3, except for coefficients that vary with latitude on a sphere, where it warns.
- **Spherical shell: the divergence of a radial product is wrong in implicit terms**
  (measured on 0.5.2; the same lines are in the source since spherical domains were added, older versions were
  not run; found after the release). In a `Shell`, an implicit term such as `div(V*q)` with a given radial flow V, or
  `div(a*grad(q))` with a given a(r), loses the 2/r part of the divergence. There is no message, and more points do
  not help. Eigenvalues, `solve` and runs are all affected. Boxes, disks, annuli, pipes and the surface of a
  sphere are right; a ball is right too, but refuses a radial flow given this way.
  - *Wrong at every degree tried (l = 0, 1, 2; l = 0 is the mean over the sphere):* `div(V*q)`, `lap(V*q)`,
    `div(q*grad(a))`, `div(outer(V, u))`, `div(outer(u, V))`; and `curl(cross(V, u))` at l = 1 and 2.
  - *Wrong at l = 0:* `div(a*grad(q))`, also written `lap(q) + div((a-1)*grad(q))`; `div(a*u)`, `grad(div(a*u))`,
    `lap(a*u)`. At l = 0 and l = 1: `div(a*grad(u))` for a vector, a variable viscosity.
  - *Right in every case measured:* `a*lap(q) + grad(a)@grad(q)`, `a*lap(u) + grad(a)@grad(u)`, `lap(a*q)`,
    `V@grad(q)`, `V@grad(u)`, `u@grad(V)`, and any of the forms above inside `explicit(...)`. The usual
    `nu*lap(u)`, `div(u) = 0` and `V@grad(q)` are not affected.
  - *Size of the error:* for `nu*lap(q) + nu*div((a-1)*grad(q))` with a = 1 + e*r**2 and q = 0 on both walls of the shell
    0.5 < r < 1.5, the slowest rate at l = 0 is off by 0.3 % for e = 0.01 and by 12 % for e = 1; with no flux at
    the outer wall, by 1 % and 63 %. For a flow V = w*r with nu = 0.05 and a uniform source, the mean profile has a peak
    of 2.385 instead of 1.687 at w = 0.1, and of 1.136 instead of 0.580 at w = 0.5.
  - *What to do:* write the product out.
    - Diffusion: `nu*a*lap(q) + nu*(grad(a)@grad(q))`.
    - Flow: `V@grad(q) + dv*q`, with dv the divergence of V, given as a function or a number
      (dV/dr + 2*V/r; it is 3*w for V = w*r).
    - Or keep the form and put the whole term in `explicit(...)`. For a diffusion this limits the time step: with
      nu = 0.05, a = 1 + r**2 and 32 radial modes, dt = 1e-3 was unstable (the run stopped with a
      `NumericalError`); RK443 was stable at 3e-4 and SBDF2 at 1e-4.
  - *How far this was checked:* 12000 steps of 1e-3 with SBDF2 and RK443 against an independent solution, for one scalar.
    The products written out were right to 1e-6 with 16 radial modes and to 6e-10 with 32.
  - *Runs already done:* a run in a shell with one of the wrong forms must be done again.
  - Corrected in 0.5.3.
- **Seven decisions depend on the units of your variables, without a message** (measured on 0.5.2; earlier
  versions were not measured; found after the release). They are right when the state, the parameter and the
  equations are of order 1. They were wrong at 1e-6 or at 1e6, the sizes measured for each one below; sizes in
  between are not safe either.
  - *Parameter derivatives:* `matrix_derivative`, and `parameter_sensitivity` which uses it. The difference
    step is not smaller than `rel_h` (1e-3 by default in `matrix_derivative`) whatever the parameter. With a
    parameter of order 1e-6 the derivative was wrong by 100 % (a sensitivity of -0.307 came out as 4.7e-4); with
    one of order 1e-3 it was up to 1.4 % off. What to do: write the problem with q = p / P, P the typical value
    of p, and divide the result by P.
  - *Folds with a small parameter:* `PseudoArclength` with `dp_fd="auto"`, and `NLBVPContinuation`, which uses
    the same step. With a parameter of order 1e-6, `PseudoArclength` missed a fold; no wrong result was measured
    with `NLBVPContinuation`. What to do: with `PseudoArclength`, give `dp_fd` as a number, about 1e-6 of the typical
    value of the parameter, or the analytic derivative `dGdp`. With `NLBVPContinuation`, write the problem with
    q = p / P, so that `ds`, the state and the parameter are all of order 1.
  - *Equations with small terms:* `PseudoArclength` without `scale=` compares the residual with the tolerance as
    it is. With an equation multiplied by 1e-6, points were up to 4.7e-4 off the branch for a tolerance of 1e-9. What
    to do: give `scale=`, a function that returns the size of the terms, for example `scale=lambda x, p: 1e-6`.
  - *Declared degree:* `unstable_manifold` and `ecs_system` check the degree of the vector field at states of
    order 1 only. With a state of order 1e6, a term of higher degree was accepted.
  - *Invariant subspace:* the check of `restrict_system` has the same limit.
  - *Complex start:* `PseudoArclength` and `KrylovArclength` started from a complex state of order 1e-6 drop a
    small imaginary part instead of refusing it.
  - *Declared translation:* `ShootingRPO` with a state of order 1e6 accepted an equation without this symmetry.
  - *What to do for the last four:* write the problem in units where the state is of order 1. The same faulty
    inputs were then refused.
  - Not corrected in 0.5.3.
- **Sphere, shell and ball: `integ(...)` in an equation is too small by a factor sqrt(2)**
  (measured on 0.5.2; older versions were not run; found after the release). On a `Sphere`, a `Shell` or a `Ball`,
  an integral written in an equation is 0.7071 times the right one. There is no message, and more points do not
  help. Eigenvalues, `solve` and runs are all affected. A disk, an annulus and a pipe are right.
  - *Size of the error,* with nu = 0.3 and 20 radial modes. The shell is 0.5 < r < 1.5; the ball and the sphere
    have radius 1.
    - `integ(q) = 5` with q constant gives q = 0.5627 instead of 0.3979 on the sphere, 0.5194 instead of
      0.3673 in the shell, 1.6881 instead of 1.1937 in the ball.
    - `nu*lap(q) + 1 - integ(q) = 0`, zero at the walls: the largest grid value is 0.12215 instead of 0.09424
      in the shell, 0.33312 instead of 0.28608 in the ball. `solve` and `simulate` give the same wrong value.
    - `s*q = nu*lap(q) - integ(q)`: the slowest rate at l = 0 (the mean over the sphere) is -8.918 instead of
      -10.048 in the shell, -4.634 instead of -5.241 in the ball.
  - *Not affected:* the pressure level `integ(p) = 0`. A buoyant flow marched 200 steps, in the shell and in the
    ball, was the same with the integral corrected (relative differences up to 2e-12). A condition
    `integ(q) = c` with c not zero is affected, as in the first example.
  - *Refused, so never wrong,* in a shell and a ball: `sim.evaluate("integ(q)")`, the integral of `properties()`,
    `integ(q*q)` on the right side, `explicit(integ(q))`, and `a*integ(q)` with a given a(r).
  - *What to do:* write `1.4142135623730951*integ(q)`, on a sphere, a shell or a ball only. On a disk, an annulus
    or a pipe this factor makes a right result wrong.
  - *With the next version:* **remove the factor when you move to 0.5.3.** The integral is right there, and with
    the factor the result would be wrong again.
  - *How far this was checked:* with the factor, all the cases above are right to the digits given. Runs of 12000
    steps of 1e-3 were compared with an independent solution, for one scalar, with SBDF2 and RK443, nu = 0.05
    and 0.3. The largest relative error was 4.5e-9 in the shell with 16 radial modes and 1.1e-13 with 32, 2.7e-13
    in the ball (16 and 32), and 7.5e-12 on the sphere (8 and 16 modes in theta). Without the factor, the same
    runs with nu = 0.05 were off by 39 % in the shell, 33 % in the ball and 3 % on the sphere.
  - *Results already made:* a result on one of these three domains with `integ(...)` in an equation must be done
    again, unless the equation only sets the integral to zero.
  - *In 0.5.3:* Corrected.
- **`continue_equilibria`: false events on curves with a continuous symmetry or a conserved quantity** (measured
  on 0.5.2; earlier versions were not measured). When the equations can be rotated or shifted without changing
  and the state itself is moved by it (a pattern, not the state at rest), or when they keep a quantity constant,
  one eigenvalue is zero all along the branch. Its computed sign is rounding, and the tests for events read that
  sign. Events are then reported with `converged=True` where nothing crosses, and true ones can be missed. The
  curve can also go round the circle of equilibria at a fixed parameter.
  - *Measured, in our families:* 1717 runs with known crossings (circles of equilibria, some with a kept
    quantity, other rates from 1e-11 to 1e12; some curves were run with several tolerances). 799 runs (47 %) had
    at least one false converged event, 2234 false events in all; the share depends on the equations (none of 30
    to 39 of 40 in the families of a second, independent set). Of 3464 true crossings, 2030 were located, 763
    came as not converged and 671 had no event. (Two opposite crossings in one step can also hide each other;
    this happens without a symmetry too.) 0.5.2 gives no warning that names this.
  - *Example:* x^2 + y^2 = p is a circle of equilibria, and z crosses at p = 1.5.
    ```python
    import numpy as np
    import conatus.expert as C
    from conatus.bifurcation import continue_equilibria

    p0, angle = 0.5, 0.7
    x0, y0 = np.sqrt(p0) * np.cos(angle), np.sqrt(p0) * np.sin(angle)
    PULL = 0.0                                    # 1.0: the remedy

    def rhs(X, P):
        x, y, z, p = X["x"], X["y"], X["z"], P["p"]
        g = p - x * x - y * y
        phase = PULL * (x0 * y - y0 * x) / (x0 * x0 + y0 * y0)     # 0 at the start phase
        return [g * x + phase * y, g * y - phase * x, (p - 1.5) * z - z ** 3]

    system = C.ir_system(C.ode_problem(["x", "y", "z"], {"p": p0}, rhs), ["p"])
    settings = C.ContinuationSettings(ds=0.1, ds_min=1e-9, ds_max=0.1, tolerance=1e-10, max_points=100)
    curve = continue_equilibria(system, np.array([x0, y0, 0.0]), "p", settings, marginal_tol=1e-9, bounds=(0.2, 3.0))
    for e in curve.events:
        print(e.kind, round(float(e.point.z[-1]), 4), e.converged)
    print("smallest |eigenvalue|, largest over the curve:",
          max(abs(q.data["eigenvalues"]).min() for q in curve.points))
    ```
    0.5.2 prints branch points at 0.5271 (not converged), 1.4893 and 2.1506 (both converged). None is at 1.5.
    With `PULL = 1.0` it prints one branch point, at 1.5.
  - *How to recognise it:* the last line above. An eigenvalue that stays near the corrector tolerance at every
    point (6e-11 here; 1.6 with the remedy) is the sign. At a true crossing an eigenvalue is small near one
    point only.
  - *What to do:* remove the free direction, then run again.
    - A rotation: the `phase` term above. It is zero at the phase of the start point and turns the zero
      eigenvalue into a decay rate. Give it the size of the other rates of your problem.
    - **Several pairs that turn together: the term goes on every pair, with one common phase.** Measure `phase`
      on one pair (x, y) that stays away from zero along the branch, and add `phase * y_k` and `-phase * x_k` to
      the equations of each pair (x_k, y_k). With the term on x, y only, 40 of 40 crossings of two coupled pairs
      were missed without a message; with the term on both pairs, 40 of 40 were located. This is for pairs that
      turn by the same angle. If a pair turns m times as fast (the m-th Fourier mode of a pattern, for example),
      multiply its two terms by m, and by -1 if it turns the other way (run on 26 December: with -1, 40 of 40
      crossings of two pairs that turn opposite ways were located; with +1, none, and 9 false events). With the
      plain term on a pair that turns twice as fast, 30 of 30 crossings were missed and 23 of 30 curves had a
      false converged event; with the factor 2, 27 were located and 3 came as not converged.
    - **After the run, evaluate your own right side, without the term, at the points of the curve.** If it is
      not zero, the state has started to turn: those points are rotating states, not equilibria of your
      equations. The curve does not say so (right side 1.14 at points reported as converged, in a test where the
      turning rate changes with p).
    - Measure `phase` as said, on one such pair. A phase measured along the whole start pattern can give one
      false event, where the pattern has changed so much that its overlap with the start pattern changes sign
      (15 of 20 curves in a test made for this; 0 of 20 with one pair). In doubt, restart from the last point
      before the event, with that point as the new start pattern: the 15 false events were gone and 80 of 80
      true ones were found again.
    - A quantity that is kept, x + y = C: add `-(x + y - C)` to one of the two equations (30 of 30 crossings
      located). For another quantity, choose an equation whose unknown increases it: for x - y = C, add
      `-(x - y - C)` to the x equation. In the y equation it makes the kept direction grow, and the number of
      unstable directions is one too high. A state z that never changes: `dz/dt = -(z - z0)`.
    - Or solve without the free direction, here on the line y = 0 with the unknowns x and z. **This shows only
      the crossings inside the subspace.** Those that break its symmetry are missed without a message: 40 of 40
      with two coupled pairs, 18 of 60 on a PDE (40 curves in the even subspace).
  - *How far this was checked:* the same 1717 runs (one rotating pair, or states that never change).

    | | runs with a false converged event | false converged events | crossings located | not converged | no event |
    |---|---|---|---|---|---|
    | as given | 799 | 2234 | 2030 | 763 | 671 |
    | with the added term | 27 | 27 | 2443 | 671 | 350 |
    | without the free direction | 21 | 21 | 2441 | 676 | 347 |

    What is left is comparable with curves that have no symmetry: of 820 of them on 0.5.2, 11 had a false
    converged event, and 223 of 2021 crossings had no event. The second set: two coupled pairs and a kept sum,
    with the counts above, and one PDE (Swift-Hohenberg, periodic, 16 Fourier modes; 39 curves, 27 crossings).
    There the term along the shift, on every mode, `-(v0 . u) / (v0 . v0) * du/dx` with v0 = du/dx of the start
    pattern, gave no false event; 23 crossings were located and 4 (two double crossings) came as not converged.
    This phase is measured along the whole start pattern: restart as said above if an event is in doubt.
  - *In 0.5.3:* 0.5.3 warns in these cases; the events are not corrected.
- **Spherical shell: products with a flow along phi or theta, and a flow given as a function of r alone**
  (measured on 0.5.2; older versions were not run; found after the release). Two faults of a `Shell`, both silent;
  more points do not help. The entry on radial products is about flows along r; this one is about the other
  directions.
  - **Products in implicit terms.** V is a given flow, along phi only (zonal) or along theta and r (meridional).
    The four products below are wrong in eigenvalues, `solve` and runs. Relative error of the term at l = 0, 1
    and 2, first for the zonal flow `r*sin(theta)`, then for the meridional flow
    `(x*z, y*z, -(x**2 + y**2))`:
    - `curl(V*q)`: 20, 24 and 17 %; then 17, 19 and 14 %.
    - `lap(V*q)`: 5, 12 and 18 %; then 12, 29 and 10 %.
    - `div(outer(u, V))`: right at l = 0, then 12 and 9 % at l = 1 and 2; right, then 8 and 9 %.
    - `div(q*grad(a))` with a function a(r): 33, 35 and 29 %.
    - In a run of `dt(b) - nu*lap(b) = curl(V*q)` with a solid rotation, the largest value of b along theta was
      0.1378 instead of 0.2576, and along r 0.3266 instead of 0.3828.
  - *Right for these flows:* `div(V*q)`, `V@grad(q)`, `div(outer(V, u))`, `curl(cross(V, u))`, `V@grad(u)` and
    `u@grad(V)`.
  - *What to do, in `solve`, `eigenvalues` and runs:* write the product out.
    - `curl(V*q)`: `q*cV + cross(grad(q), V)`, with cV the curl of V, given by hand. For the solid rotation
      `V = w*r*sin(theta)` along phi, its components are `0`, `-2*w*sin(theta)` and `2*w*cos(theta)`.
    - `div(outer(u, V))`: `V*div(u) + u@grad(V)`.
    - `div(q*grad(a))`: `grad(a)@grad(q) + la*q`, with la the Laplacian of a, given by hand as a function of r
      (6 for `a = 1 + r**2`). With `q*lap(a)` the model was refused at 32 radial modes ("not resolved").
    - `lap(V*q)` in the equation of another unknown: no way was found in `solve` and `eigenvalues`. The product
      written out with `q*lap(V)` is refused, and so is the implicit form when q has a condition at the walls.
  - *In runs only,* the whole term can also be put in `explicit(...)`, `lap(V*q)` included. `solve` and
    `eigenvalues` refuse `explicit(...)`, and their message leads back to the wrong form: do not follow it, write
    the product out.
    - In the equation of another unknown, `explicit(lap(V*q))` was stable up to the largest step tried, 0.1.
    - Where the term acts back on q it can be unstable. With `explicit(c*(V@lap(V*q)))`, nu = 0.3 and `c*V**2` up to
      `0.75*nu`, SBDF2 was unstable at steps of 0.1 and 1e-2 with 16 and 32 radial modes, and at 1e-3 with 32;
      RK443 was stable from 1e-4 to 0.1. With `c*V**2` up to `3.8*nu` both were unstable at 0.1, 1e-2 and 1e-3.
      No smaller step was tried in the unstable cases. An unstable run stops with a `NumericalError`.
  - **A flow given as a function of r alone.** `m.given(rank=1, W=lambda r: [2*r, 0*r, 0*r])` is taken as zero:
    the parts along phi and theta are lost. With `s*q = nu*lap(q) - W@grad(q)` at m = 1 and l = 1 the mode does
    not turn, and in a run its phase at t = 0.2 is 0 instead of 0.4000.
    - Such a flow has no value at the poles. The flow meant is most often a solid rotation, with the factor
      sin(theta). Write it as a function of theta and r:
      `m.given(rank=1, W=lambda theta, r: np.stack(np.broadcast_arrays(2*r*np.sin(theta), 0*r*theta, 0*r)))`.
      Then the rate is -3.6213 - 2.0000i and the phase 0.4000, both right.
    - Adding theta without the factor sin(theta) is not enough: a run gives the phase 0.4223, without a message.
      `eigenvalues` only warns that the mode is not resolved.
  - *How far this was checked:* with 16 and 32 radial modes and flows of size 1 and 10.
    - The three products written out, in runs of 12000 steps of 1e-3 against fields known in advance, as implicit
      terms, SBDF2 and RK443 (not every combination): right to 7e-13, for both flows.
    - The same in `solve`, against fields with l = 0 to 4: right to 5e-14 in all 28 cases.
    - The same in `eigenvalues`, against matrices written without Conatus, for the five leading rates at m = 0, 1
      and 2 (at l = 0 to 4 for `div(q*grad(a))`). At size 1 right to 5e-6 in all 10 cases. At size 10 the
      resolution decides, and a `ResolutionWarning` was given in every case that was off:
      `curl(V*q)` right to 8e-8; `div(q*grad(a))` 40 % off with 16 radial modes, right to 4e-6 with 32;
      `div(outer(u, V))` with the zonal flow off by 1e-4 with 12 modes in theta, right to 3e-8 with 20, and with
      the meridional flow off by 10 % with 12, 0.5 % with 20 and 2e-5 with 28.
    - `explicit(...)`: right to 2e-12 for the solid rotation, for the four products. For the meridional flow only
      the terms were compared, right to 2e-12, without a long run.
    - `div(outer(u, V))` in the equation of u itself was run in time at size 1 only: at size 10 that equation has
      growing solutions of its own.
  - *Results already made:* a result in a shell with one of the four products in an implicit term, or with a flow
    along phi or theta given as a function of r alone, must be done again.
  - *With the next version:* 0.5.3 corrects these products, and refuses a flow along phi or theta given without
    theta.
  - *In 0.5.3:* The products are corrected; the flow without theta is refused.
- **A beam with a viscous damping can blow up at small time steps** (measured on 0.5.2; older versions were not
  run). No run that grew was silent: each gave an `UnderResolvedWarning` or stopped with a `NumericalError`.
  Eigenvalue problems return the right leading mode. The equations are `dt(q) - c*lap(q) - v = 0` and
  `dt(v) + lap(lap(q)) = 0`, or the same with `- c*dt(lap(q))` in the second one. For c > 0 the solutions decay,
  but the discrete equations have modes that grow.
  - *Where it happens:* between two clamped walls (`q = 0`, `dz(q) = 0`), on one interval, for every c tried
    from 1e-6 to 5 and with 16 to 64 modes.
    - The growth rate is proportional to c and rises with the resolution. With walls at -1 and 1 and `c = 1`:
      2.8e3 with 16 modes, 1.8e4 with 24, 1.1e6 with 64.
    - In runs of 12000 steps between clamped walls, the smallest c with a growth was 0.01, at steps of 1e-4
      (`CNAB2`) and 1e-5 (`RK222`).
    - `CNAB2` also failed at 1e-3 for `c = 0.1` and at 1e-2 for `c = 1`. `SBDF2` and `RK443` failed for c from
      0.1 on, at steps of 1e-4 or less.
    - With hinged walls (`q = 0`, `dz(dz(q)) = 0`) only `RK222` failed, at a step of 1e-6 with 24 modes, for
      `c = 1e-6` and also without damping.
  - *The warning speaks of resolution, but more modes do not cure it.* A smaller step does not either.
  - *What to do:* use `RK443`, `SBDF2` or `RK222`, not `CNAB2`, with a step of 1e-3 to 1e-2. This is for half
    the distance between the walls equal to 1 and a coefficient of 1 in front of `lap(lap(q))`.
    - Prefer `RK443`, or a step of 1e-3. At 1e-2 the solution was off after 12000 steps by up to 16 % with
      `SBDF2`, 7 % with `RK222` and 0.3 % with `RK443`; at 1e-3 by less than 0.05 % with all three.
  - *In eigenvalue problems* the growing modes are in `values`, without a warning from 32 modes on: use the mode
    that is returned first, not the largest real part of `values`.
  - *How far this was checked:* the remedy in 360 runs of 12000 steps, none grew: c from 1e-4 to 5, 24, 48 and
    64 modes, clamped and hinged walls, both ways of writing the damping. The growth in runs with 24 and 48
    modes.
  - *With the next version:* Corrected in 0.5.3.
- **Fourth-order diffusion between two circles can blow up at small time steps** (measured on 0.5.2; older
  versions were not run). On `cn.Annulus`, `dt(q) + lap(lap(q)) = 0` with `q = 0` and `dr(q) = 0` on both
  circles only has solutions that decay. When the inner radius is small, the discrete equation has modes that
  grow. It can be silent.
  - *Where it happens:* at ratios of the radii of 0.1 and 0.2 with `RK222`, `SBDF2` and `CNAB2`, and at 0.3 with
    `CNAB2` only. None at 0.4 and 0.5.
    - The step at which it starts depends on the resolution. Outer radius 1, coefficient 1, ratio 0.1 (decay
      time of the slowest mode: 1.2e-3), 16 radial modes: `RK222` was wrong at a step of 1.2e-5, `CNAB2` at
      3.6e-5. With 48 modes both were still right at 1.2e-5.
    - In that `RK222` run the amplitude was 1e93 after 200 steps, without a warning. With smaller steps the runs
      stop with a `NumericalError` (non-finite state), often after an `UnderResolvedWarning`.
  - *A smaller step makes it worse,* so do not reduce the step to check a result: change the number of radial
    modes.
  - *What to do:* use `SBDF2` with a step between a thirtieth and a tenth of the decay time of the slowest mode.
    `RK222` held at a tenth, and failed once at a thirtieth (ratio 0.05, 16 modes). Do not use `CNAB2` here.
  - *How far this was checked:*
    - The fault: ratios 0.1 to 0.5, 16 to 48 radial modes, clamped circles, two decay times.
    - The remedy: runs of 12000 steps with a steady source, ratios 0.05 to 0.5, 16 to 48 modes, clamped and
      stress-free walls. `SBDF2` stayed on the steady solution in all 80 runs, with an error below 5e-5 from 24
      modes on.
  - *With the next version:* Corrected in 0.5.3.
- **In a box with a bottom that varies, a product of two varying coefficients can give a false growth** (measured on
  0.5.2; older versions were not run). The usual form is the diffusion in a stratified gas, `div(a*grad(u))/a`. The runs
  that ended gave no warning. The ratio below is the largest value of a over the smallest.
  - *Where it happens:* in a `MappedBox`, with a flat bottom and with a bottom 0.02*cos(x), for exponential coefficients of z
    alone, u = 0 at the walls, 24, 32 and 48 modes in z (24 and 32 over the hill).
    - `div(a*grad(u))/a`, and `a*dz(b*dz(u))` with b = 1/a: a false growing mode at a ratio of 148, the smallest that was
      measured, and at almost every larger one, up to 1e6.
    - `a*dz(b*u)`: right up to a ratio of 1e4, wrong from 3e4 with 24 modes.
    - `dz(a)/a*u`: right up to a ratio of 1e6.
  - *Whether a run shows it depends on the step.* With `SBDF2`, 24 modes, 500 steps and a flat bottom:
    - `lap(u) + a*dz(b*dz(u))/4` at a ratio of 148 gave 4e158 instead of 2e-3 at a step of 1e-3.
    - `div(a*grad(u))/a` at a ratio of 3000 looked right at 1e-3, stopped on values that are not finite at 1e-4, and gave
      5e24 instead of 0.95 at 1e-5.
    - `a*dz(b*u)` at a ratio of 1e5 looked right at 1e-3 and gave 3e168 at 1e-4.
  - *What to do:* give the derivative as one known field, computed outside Conatus. With g = d(ln a)/dz (`m.given`), write
    `lap(u) + g*dz(u)` for `div(a*grad(u))/a`, `dz(dz(u)) - g*dz(u)` for `a*dz(b*dz(u))`, and `dz(u) - g*u` for `a*dz(b*u)`.
    - If g is not resolved, Conatus refuses the problem and says so: here more modes are the answer. For a density
      (1 + c*(1 - z))**3, 32 modes were enough at a ratio of 148, and 48 were needed at 3000. For the power 1.5 at 148, 48
      modes were refused.
  - *How far this was checked:* growth rates, and runs of 12000 steps with `SBDF2`. No run grew falsely.
    - Exponential a, ratios from 148 to 1e6, 24 and 32 modes. Flat bottom, steps from 1e-5 to 1e-2: 96 runs agreed with an
      independent code up to the time error of the scheme. Over the hill, steps of 1e-5 and 1e-3: 48 runs, with no
      independent code to compare them with.
    - Density (1 + c*(1 - z))**3, steps of 1e-5 and 1e-3, 24, 32 and 48 modes at a ratio of 148 and 48 modes at 3000. Flat
      bottom: 24 runs within 2e-8 of an independent code. Over the hill: 24 runs within 2e-8 of runs of Conatus with
      64 modes in z and twice the points in x.
  - *With the next version:* Corrected in 0.5.3.
- **`NewtonSolver` can announce convergence on a wrong answer when a large background is itself an unknown**
  (measured on 0.5.2; earlier versions were not measured; found after the release). The corrections of 0.5.2 for
  a large constant (T = T0 + theta) and for a background (U = c z + u) do not cover this writing: U = u + B,
  where B varies in space, is much larger than u, and is a second unknown with its own equation (`B - k*W = 0`),
  while the nonlinear terms hold U - B. The last Newton step is compared with the size of U, background
  included, so an error of the size of u can pass: `converged` is True and there is no warning. Example: u''
  - 0.5 exp(u) = F on [-1, 1] with u = 0.3 sin(2z + 0.4) and B = c sin(2z), N = 56, started with u 0.1 off in
  the middle. The solver stopped after one iteration. With tol = 1e-4 the error of u was 0.2 % of u with damping
  = 1 and 20 % with damping = 0.4, for every c from 1e4 to 1e8 (smaller c were not measured). With tol = 1e-8 it
  was the same from c = 1e7. Over three equations of this kind, 40 of 42 solves were wrong by more than 10 times
  tol, up to 20 %.
  - *What to do:* solve for the deviation u itself, with its own wall values, and add B afterwards. The same
    three problems then met tol (error at most the tolerance). A smaller tol is not a remedy: it only moves the
    limit.
  - *Solutions already computed:* solve again for u from the same start, and compare with U - B.
  - With the background written as given data (`U - k*W`, no unknown B), no solve was silently wrong: the error
    was at most 1.6 times tol, or the solver refused or said "not converged".
  - *With the next version:* the correction is in the code of 0.5.3; none of the same 42 solves was silently
    wrong with it (12 were refused).
  - *In 0.5.3:* Corrected.
- **`cn.half_line`: an equation with a second unknown, or a slope condition, can grow without bound** (corrected
  on 26 December: the interval advised at first, L = 20, was too short; measured on 0.5.2; older versions were
  not run; found after the release). With `w - lap(q) = 0` and a coefficient that multiplies `w` and grows with
  the distance, the discrete problem can have growing modes that the equation does not have. No message says so.
  - *Example.* `dt(q) - nu*(0.1 + Y**2)*w - 12*nu*dy(q) = 0`, `w - lap(q) = 0`, `q = 0` at the wall, `Y = y`, nu
    = 0.1, `scale=0.5`. The solution decays. The largest rate is +3.6 with 16 modes and +3.8 with 32. After
    12000 steps of 1e-3 from `y*exp(-y^2)` the largest value is 5e18 with 32 modes; the right one is 8.5e-4.
    With 64 modes it is wrong by seven times the answer.
  - *What to do.* Use a finite interval, `cn.walls(0, L)`, and compare two resolutions and two lengths. The
    length matters most here, because this diffusion carries the solution far. For 0 < y < 10 after 12000 steps,
    L = 20 is 21 % of the answer off, and L = 40 (256 modes) 3 %. For the same equation without the drift these
    are 10 % and 1 %, and with a drift of the other sign (`+ nu*dy(q)`) 17 % and 1.4 %. With 64 modes on L = 40
    the example is lost there too, with a warning that it is under-resolved.
  - *Writing one equation is not enough in 0.5.2.* On the half line, `dt(q) - nu*(0.1 + Y**2)*lap(q) = 0` alone
    is wrong by 47 % after the same run with 64 modes, a fault of its own, corrected for 0.5.3.
  - *With the slope, or a mixed condition, one equation grows too.* `dt(q) - nu*(1 + Y**2)*lap(q) = 0` with
    `dy(q) = 0` at the wall, from `exp(-y^2)`: after the same run the answer is wrong by 1.1 with 32 modes and
    by 1.3 with 64, for a solution whose largest value is 0.51. With `q - 0.5*dy(q) = 0`, from
    `(0.5 + y)*exp(-y^2)`: wrong by 0.51 and 0.72, for 0.20. More modes make it worse, and no message names it.
    On `cn.walls(0, 40)` with 192 modes, the same condition at the wall and `dy(q) = 0` (with the mixed
    condition `q = 0`) at the far end, the two are right to 0.3 % and 1 %; with L = 20 they are 3 % and 13 %
    off.
  - *Right in the same test* with 64 modes, to 2e-6 of the answer: `nu*lap(q)`, alone and with a flow of 0.5 or
    1 away from the wall, and `nu*(1 + Y)*lap(q)`, with both conditions. `nu*div((1 + Y**2)*grad(q))` does not
    grow but is 5 % and 9 % off with 64 modes.
  - *With the next version:* Corrected in 0.5.3 with a second unknown; a growth that remains with a slope condition is warned about: see the known limitations. With this coefficient both still converge slowly on
    a half line (10 % off with 64 modes): the finite interval stays the better choice.
- **One value given for a vector is copied into every component** (measured on 0.5.2; older versions were not
  run; found after the release). `m.given(rank=1, W=lambda theta, r: r*np.sin(theta))` in a shell is not a flow
  along phi: it is the vector with `r*np.sin(theta)` along phi, along theta and along r. No message says so, and
  more points do not help. If you gave one component per value, you are not affected.
  - *On each kind of domain,* one function given for `W` in `dt(q) - nu*lap(q) = -explicit(W@grad(q))`, and in
    implicit terms, 40 steps. "Copied" means equal, bit for bit, to the run with the same value in every
    component:

    | Domain | Explicit terms | Implicit terms |
    |---|---|---|
    | `Box`, periodic and `walls` | copied | copied |
    | `Box`, joined `walls(0, 0.5, 1)` | copied | copied |
    | `Box`, all periodic; `Box` with `half_line` | copied | not measured |
    | `Box`, `walls` with `basis="sincos"` | refused (parity) | refused (parity) |
    | `Disk`, `Annulus`, `Sphere`, `Shell` | copied | copied |
    | `Pipe`, `Ball` | copied | not measured |

    It is never the first component alone. In these runs q differed by 8 to 76 % from the one with the value in
    the first component only.
  - *Also copied:* a number (`W=2.0`), a list of one value, a velocity given at a wall as one function
    (`m.at("top", u=lambda x: np.sin(x))`), and a base state of `linearize` (`about={"u": lambda y: 1 - y*y}`).
  - *On a `MappedBox` (added on 26 December 2026)* the error is another one. For one function given for a
    vector, the first component takes the value at the first grid point in x, the second component the value at
    the second point, and neither varies with x any more. No error is raised. This holds for a given field, a
    forcing in `solve`, a velocity at a wall **and initial data**, which are refused on the other domains. In
    our runs on a box periodic in x, the result differed from the one with the value in the first component only
    by 8 % for a given `W`, and by 63 to 69 % for the three others. A list with one component too many is
    accepted, and the last one is ignored. The remedy below is right there too, bit for bit, in the four cases.
  - *Not affected:* zero (`u=0` at a wall); initial data given as one function, which are refused, except on a
    `MappedBox`; and a domain with one coordinate, `Box(z=walls(0, 1))` or `Box(x=periodic(L))`: a vector has
    one component there, and `W=lambda z: z + 1` is right for a given field (with an interior wall,
    `cn.walls(-1, 0, 1)`, it can be refused: give a list of one value).
  - *What to do:* give one value per component, each with the shape of the others: `0*` in front of the same
    expression, not a bare `0`.

    ```python
    m.given(rank=1, W=lambda theta, r: [r*np.sin(theta), 0*r*np.sin(theta), 0*r*np.sin(theta)])
    ```

    The order is that of the coordinates (`phi, theta, r` in a shell). With a bare `0`, 0.5.2 stops with an
    error on joined walls, a mapped box, a disk, an annulus, a pipe, a sphere, a shell and a ball.
  - *How far this was checked:* on 0.5.2, this form gives the same run, bit for bit, as an array written out
    component by component, for each component in turn, on the ten domains above where the value is copied
    (explicit terms).
  - *With the next version:* 0.5.3 refuses one value for a vector and shows the list to write.
  - *Results already made:* a result with one value given for a vector must be done again, unless you meant the
    same value in every component.
- **A streamfunction equation between no-slip walls can grow at small time steps** (measured on 0.5.2; earlier
  versions were not measured; found after the release). The equation `dt(lap(q)) - nu*lap(lap(q)) = ...` with q
  and dz(q) given at a wall has false growing modes, of rate about nu N^4 / h^4 (h the half-gap, N the points
  between the walls). Plane Poiseuille flow at Re = 1000 with N = 32 and dt = 0.01 stops on NaN with RK222,
  RK443 and CNAB2. A run that ends before the overflow returns wrong finite values: with CNAB2, N = 64 and dt =
  0.005 the error is 8e-4 at t = 0.3 without a message.
  - *When:* a second-order operator under the time derivative, and both the unknown and its normal derivative
    given at one or both walls. With CNAB2 the run grows at every time step; with the others when dt is below c
    h^4 / (nu N^4), c up to 19 for RK222, 13 for RK443, 11 for SBDF3 and 6.5 for SBDF2. SBDF2 is therefore not a
    cure.
  - *What to do:* write the flow in velocity and pressure, `dt(u) - nu*lap(u) + grad(p) = ...` with
    `div(u) = 0`, and read the first item of this list. In 20 runs of Poiseuille flow (Re = 1000 and 10000, N =
    32 and 64, five schemes) this form was right each time; the streamfunction form failed in 14.
  - *Annulus and Taylor-Couette flow:* the same equation in r grows there too (added on 25 December), to 1e30
    and more with finite values and no error; the only message may be `UnderResolvedWarning`. With radii 0.5 and
    1.5 and N = 32 to 96 this was seen for dt from 5e-6/nu to 3e-5/nu with RK222 and RK443, and up to 1e-4/nu
    with CNAB2; at 1e-4/nu and above RK222, RK443 and SBDF2 were right. The disk showed no growth. The
    velocity-pressure form was right in every run that started, for the same N and dt.
  - *Vorticity and streamfunction between two circles* (added on 26 December): written with the expert layer as
    `dt(w) - lap(w) = 0`, `w - lap(q) = 0`, with q and dr(q) given on both circles by `add_bc`, the same flow
    has false growing modes too. `cn.Model` refuses this form. Measured with an outer radius and a viscosity of
    1.
    - At a ratio of the radii of 0.1, 16 modes and a step of 2.2e-3 (a tenth of the decay time), `CNAB2`
      followed the exact decay at first and reached 1e296 about 3000 steps later, without a warning.
    - At 0.1 `RK222` and `RK443` also failed at 6.7e-4 on coarse grids, and `CNAB2` failed at 0.3 (24 and 48
      modes) and 0.5 (48). These runs stopped on non-finite values or gave an `UnderResolvedWarning`. Many runs
      at smaller steps did not start: the system was refused as singular.
    - *One equation of order 4 is not a cure in 0.5.2.* At a ratio of 0.1, `dt(lap(q)) - lap(lap(q)) = 0` fails
      at larger steps than given above, up to 2.2e-3 with all four schemes (16 and 24 modes). At 2.2e-5 with 16
      modes it reached 5e29 after 4000 steps, without a warning.
    - *What to do:* write the flow in velocity and pressure. In 144 runs of up to 13000 steps (ratios 0.1 to
      0.7, 16 to 48 modes, `RK222`, `RK443`, `SBDF2`, `CNAB2`, steps from a thousandth to a tenth of the decay
      time) 140 followed the exact decay, within 5e-3 at the largest step. The other 4 were refused at the
      start. At a hundred-thousandth of the decay time all were refused. This was checked on the slowest mode
      with one wave around the circle.
  - *Eigenvalues:* with the default options `eigenvalues()`, `least_stable()` and `critical()` gave the right
    first mode in our tests; the false modes stay in the list, flagged. `optimal_gain` of such a model can be
    wrong without a message (1e265 at Re = 1000, N = 32): use the velocity form. On a `MappedBox` the first mode
    itself can be false without a message (seen on the development version, not measured on 0.5.2): pass
    `drift=`.
  - Corrected in 0.5.3.
- **A steady equation whose diffusivity vanishes like the square of the distance to a wall, with a value given
  at that wall** (measured on 0.5.2; earlier versions were not measured; found after the release). Take
  `-div(mu*grad(q)) + c*q = f` in `solve`, with mu equal to the square of the distance and c above zero. At the
  wall only `c*q = f` is left: the equation itself gives the value there, `q = f/c`. Another value, such as
  `q = 0`, is accepted, and the answer is wrong. The only message is an `UnderResolvedWarning`, given in all 104
  runs with `q = 0`; more points do not cure it. This entry is about `solve`; for runs in time see the entry on
  a diffusivity that is zero at a wall.
  - *How wrong:* 26 problems with a known solution, with `q = 0`: 20 on a line, with a drift term `b*z*dz(q)`
    added and c from 0.1 to 6; 3 between plane walls with a source that depends on x; 3 in an annulus (radii 1
    and 2, `mu = (r - 1)**2`). Errors are in percent of the largest value of the solution.
    - Near the wall 55 to 95 % on 128 points, hardly less than on 16.
    - Farther than 0.2 from the wall, on 128 points: 0.2 to 57 % on the line, 0.01 % between plane walls and at
      most 0.002 % in the annulus.
  - *What to do:* give `dz(dz(q)) = 0` at that wall, or `lap(q) = 0` in an annulus. It leaves the solution as it
    is.
    - Between plane walls the error was at rounding level, in the annulus at most 0.03 % on 16 points.
    - On the line it was at most 0.05 % away from the wall on 128 points, in all 20 cases. Near the wall it is
      large only where the solution itself is steep there, like z to a small power: 5.6 % for the power 0.03.
    - The value of the equation, `q = f/c`, is right too, and exact to rounding between plane walls and in the
      annulus. Where the solution is steep at the wall it is the worse choice: 2.8 % away from the wall on 128
      points for the power 0.03, against less than 0.05 % with the zero second derivative.
  - *If c is below zero,* as in `-div(z**2*grad(q)) - q = 1`: no condition at this wall helps. The equation has
    no bounded solution, or many. For `c = -1` the value in the middle was 0.10, 2.35, -0.47 and 0.65 on 16, 32,
    64 and 128 points with `q = 0`, and as erratic with `dz(q) = 0` and `dz(dz(q)) = 0`. For `c = -0.1` and
    `-0.2` the answers settle, but on a solution that is not bounded at the wall. Check the sign of c.
  - *With a later version:* a value that is not that of the equation is planned to be refused, or to get a warning where Conatus cannot read the value of the equation. Not corrected in 0.5.3.
  - *Results already made:* a steady result with such a diffusivity and a value given at that wall must be done
    again, unless that value is `f/c`.
- **A run does not warn that an unknown is under-resolved when another unknown is about 1e12 times larger**
  (measured on 0.5.2; 0.5.0 and 0.5.1 were not run; found after the release). The resolution check of a run
  leaves out any unknown whose largest coefficient is below 1e-12 of the largest one of the state, as if it were
  rounding. It compares raw numbers, so the units chosen for the unknowns decide, even when the two have
  nothing to do with each other. `sim.explain()` does not name the unknown left out: it says "none so far". The
  computed values are not changed by this; only the warning is lost.
  - *When:* time runs in boxes, with walls or periodic, that hold a very small unknown beside a large one, for example
    a concentration of 1e-10 beside a temperature of 300, or one of 1e-8 beside a quantity of 1e5. By the code, disks,
    balls and other curved domains compare in the units of the equations instead; we did not measure them here.
  - *What we measured:* a scalar c carried by a steady flow that gathers it into a front,
    `dt(c) - 1e-3*lap(c) = -sin(2*pi*z)*dz(c)` on (0, 1), with SBDF2 and dt = 1e-3 to t = 1, beside a second scalar with its
    own diffusion equation; c is zero at one wall and has its full size at the other. The error is the largest difference from a run at N = 256, over the size of c.

    | second scalar | N = 24, c wrong by 8.0 % | N = 32, c wrong by 7.3 % |
    |---|---|---|
    | none, or 1e11 times larger than c | warned | warned |
    | 1e12 or 1e13 times larger | no warning | no warning |
    | 300, with c of size 1e-10 | no warning | no warning |
    | 1e5, with c of size 1e-8 | no warning | no warning |
    | the same two, with c written in a unit of its own size | warned | warned |

  - *What to do:* write each unknown in a unit of its own size, so that the numbers of all of them are of comparable
    size (for example c in units of 1e-10), in the equations, the initial data and the boundary data. The warning
    then comes back. It does not make the run right: raise N until it stays silent. N = 256 was right and silent here.
  - With few modes there is no warning in any case: at N = 16 the error was 6.9 % and c was not judged, even alone.
    0.5.2 does not judge a direction between walls with up to about 20 modes; with c alone, `sim.explain()` said so.
  - *Results already made:* if the unknowns of a run differ by a factor of 1e12 or more, silence says nothing about the small
    ones. Look at the spectrum of each of them, or repeat the run with more modes and compare.
  - Corrected in 0.5.3.
- **A diffusivity or viscosity that is zero at a wall, with a value given at that wall** (measured on 0.5.2;
  earlier versions were not measured; found after the release). For `div(mu*grad(q))` with mu proportional to
  the distance to the wall, the equation cannot hold a condition such as `q = 0` there, and nothing says so.
  Between plane walls the run grows without bound. In an annulus (radii 1 and 2, mu = r - 1) the slowest decay
  rate is 40, 31 and 26 % off for N = 24, 48 and 96. This is without a drift, a term such as `c*dz(q)`: a drift
  changes it, see below.
  - *What to do:* (corrected on 26 December: the first version advised `dz(q) = 0` in every case.) The condition
    to give depends on the drift at that wall. Take the speed of the drift normal to the wall and the slope of
    mu there (both have the unit of a speed). The figures are errors against the steady solution after 12000
    steps with `RK222` and `SBDF2`, on 24 and 64 points, between plane walls (one direction) and in the annulus.
    - *No drift, or a drift that leaves the domain by that wall at up to 9 times the slope of mu:* give a zero
      second derivative, `dz(dz(q)) = 0`, or `lap(q) = 0` in an annulus. The error was at most 0.08 % on 24
      points and 0.04 % on 64. `dz(q) = 0` did not grow either, but it was up to 9 % off on 24 points and 1.6 %
      on 64.
    - *A drift that leaves faster than that, between plane walls:* no condition is safe on a fine grid. At 12
      and 20 times the slope the runs were right to 0.02 % on 24 points with `dz(dz(q)) = 0`; on 64 points three
      of the four runs were wrong (0.5 %, 21 % and without bound). In the annulus the same runs stayed right.
    - *A drift that enters by that wall at 2 to 12 times the slope of mu:* the value is needed and `q = 0` is
      right (error at most 0.03 %). Do not give a derivative there (measured between plane walls): `dz(q) = 0`
      and `dz(dz(q)) = 0` let the wall value drift away, and no message says so.
    - *A drift that enters faster than that by a curved wall* (annulus, disk, pipe, shell, ball; corrected later
      on 26 December: this entry said that `q = 0` was right for any faster drift, but our runs had stopped at
      12 times the slope): `q = 0` creates modes that grow and that the equation does not have, without a
      message, and more points make them grow faster. We computed the growth rates on 16 to 64 points. At 12
      times the slope they were all negative, as they must be. At 30 times they were positive on all five
      domains, from 16 or 24 points on. Runs of 12000 steps at 30 times the slope (annulus at either wall, disk,
      shell and ball; 24 and 64 points) depend on the time step. With dt = 0.01 or 0.001 all 30 were right, to
      1e-8: the step damps these modes. With dt = 0.0001, of 20 runs 10 grew without bound, 7 were right and 3
      (all in a shell) stopped at the start with "the implicit operator has a spurious growing tau mode". Of the
      10 that grew, 8 warned early that they were under-resolved; 2 said nothing until they stopped with
      "non-finite state". Steps between 0.001 and 0.0001 were not tried, nor the pipe. The remedy is a constant
      added to mu: with 8*b/N**2 (b the speed of the drift at the wall, for a gap or a radius of 1) all 50 runs,
      at the three time steps, were right for the changed equation. But the constant is not small: it moved the
      steady solution by 13 to 36 % on 24 points and by 2 to 7 % on 64. Compare two sizes of N.
    - *A drift that enters more slowly:* at 1.5 times the slope `q = 0` was 0.4 % off on 24 points and 0.02 % on
      64. At half the slope it was 7 % off or worse, and neither derivative is reliable.
    - *mu that vanishes with a zero slope, such as the square of the distance:* no condition is safe. Between
      plane walls, `dz(q) = 0`, `dz(dz(q)) = 0` and `q = 0` each made some of the runs grow without bound, on 24
      or on 64 points; in the annulus `q = 0` did. With `q = 0` and a drift that enters, the growth rates of a
      disk, a pipe, a shell and a ball were positive too on fine grids.
    - *Where no condition is safe,* add a small constant to mu. With 8*V/N**2 times the height of the domain (V
      the speed of the drift; 8/N**2 when V was below 1), `q = 0` for a drift that enters and `dz(q) = 0` for
      one that leaves, all runs on 64 points stayed within 0.04 % of the solution of the changed equation; on 24
      points two of 40 grew. The constant also moves the solution itself: on 64 points by 1 to 2 % when V is at
      least 1, up to 9 % for a slower drift that leaves, and by a third for a slower one that enters. Compare
      two sizes of N.
  - `mu*lap(q)` with the same mu and `q = 0` is right.
  - 0.5.3 refuses such a condition; on a curved wall where a drift enters, false growing modes remain and a warning says so.
- **`cn.half_line`: a shear flow with vorticity and heat can grow without bound** (measured on 0.5.2; older
  versions were not run; found after the release). In a stable, stratified shear flow written with the
  vorticity, a false mode grows when `nu` is small, and no message says that it is false. The equations were
  `dt(w) + Y*dx(w) - nu*lap(w) - b*dx(T) = 0`, `w - lap(q) = 0`, `dt(T) + Y*dx(T) - nu*lap(T) + dx(q) = 0`,
  with `Y = y`, wavenumber 1 along x, and q, w and T zero at the wall.
  - *What we measured:* with nu = 0.002 and b = 1 the solution decays at the rate 0.058; on the half line the
    largest rate is +0.121, the same with 32, 64 and 96 modes. A run falls until t = 50, as it should, then grows:
    with 64 modes the largest T is 1e9 at t = 300, where it should be 6e-9.
  - *Messages:* in the run, one about the initial data and none about this growth. `eigenvalues()` gives the false rate, with a warning that the
    mode is under-resolved; more modes do not cure it.
  - *Other cases:* also seen with nu = 0.01 (+0.09 for -0.14) and with b = 0.3 (+0.05 for -0.10). With nu = 0.05,
    and with b = 0, nothing grew, but the slowest rate was still wrong: -0.02 to -0.04 for -0.33 with nu = 0.05,
    and -0.004 for -0.149 with b = 0 and nu = 0.002. Do not trust a decay rate there either.
  - *What to do:* use a finite interval, `y=cn.walls(0, L)`, with the same conditions at both ends, and compare
    two lengths and two resolutions. With L = 20, on 96 and 128 modes, T decays to 6e-9 at t = 300, at the
    right rate.
  - *One equation is not a cure in 0.5.2:* with `lap(q)` in place of `w`, some cases still grow: +0.05 with
    b = 0.3, and +0.10 with b = 1 and `scale=0.2`.
  - *Results already made:* on a half line, with a shear that grows with the distance and a small viscosity,
    repeat the run on a finite interval. A run that has not begun to grow can still hold this mode.
  - Not corrected in 0.5.3, and not warned about: the rate in the first case is 0.126 there.
- **`optimal_gain` with a vorticity and a streamfunction can be far too small when lengths are large numbers**
  (measured on 0.5.2; earlier versions were not measured; found after the release). It concerns a problem that
  you write yourself for `conatus.growth.optimal_gain`, with the streamfunction in an equation without a time
  derivative, `w + q*lap(psi) = 0`, and psi and its normal derivative given at the walls. What counts is q
  divided by the square of the length, q/H^2 for walls at y = -H and H. When it is about 1e-11 or less, Conatus
  takes some initial states for forbidden, and the gain is the largest over those that are left. With q = 1 this
  happens when lengths are of the order of 1e6, for example a layer of 1000 km written in metres.
  - *How wrong:* a wave of wavenumber k = 1/H in a channel, `dt(w) + 1j*k*U*w - 2j*k*(q/H)*psi - nu*lap(w) = 0`,
    with U = H*(1 - (y/H)^2) + y*cos(2*pi*t), nu = 0.001*H^2, t0 = 0, T = 5, 1000 steps of RK443,
    `fields=("w",)` and N = 32. The gain is 1.44703 whatever q and H. With q/H^2 = 1e-10 it was right to 1e-8.
    With 1e-11 it was 1.4443 (0.2 % too small), and with 1e-12, for q = 1e-12 and H = 1 as for q = 1 and H =
    1e6, it was 0.330, both without a message. With H = 1e7 it was about 5e-11 instead of 1.447, with only a
    message on an ill-conditioned matrix, which does not say that the gain is wrong. N = 48 fails at the same
    ratios. Over a shorter time, `T=0.5`, the gain was 1.4 % too small at 1e-11 and 20 % at 1e-12.
  - *What to do:* write the problem in units where q/H^2 is near 1, for example with the half-height as the unit
    of length. The same flow with q = 1 and H = 1 gives 1.44703. Every ratio we tried from 1e-10 to 1 gave the
    right gain, to 1e-7 or better.
  - *Results already made:* compute q/H^2. At 1e-10 or more, our cases were right; at 1e-11 or less, compute the
    gain again in other units.
  - *How to check your own case:* the gain is a ratio of energies, so it must not change with the unit of
    length. Divide all lengths by the half-height: the base velocity is divided by it, the viscosity by its
    square, and the wavenumber is multiplied by it. Then compare the two gains.
  - `floquet_exponents` with `method="monodromy"` uses the same conditions on the state. We tested it on two
    flows with N = 32 and 48: it was right for q/H^2 from 1e-9 to 1, and from 1e-10 to 1e-13 it stopped with an
    error in all 28 cases, so it gave no wrong value. `method="hill"` does not use these conditions, but it has
    another fault: see the entry on `method="hill"`.
  - Corrected in 0.5.3.
- **The leading eigenvalue can be wrong when a model has slow modes beside much faster ones** (measured on
  0.5.2; earlier versions were not measured; found after the release). Examples: a dissolved scalar that
  diffuses millions of times more slowly than heat, or rates written in 1/s for a geophysical layer. There are
  four cases.
  - *A slow mode is dropped by the resolution test.* With `drift=` and `drift_tol=1e-6`, `eigenvalues()` or
    `least_stable()` can leave out the leading mode and report the next one. In a model of two dissolved scalars
    at N = 24 the growth rate was 0.35 % off, without a warning. In 40 copies of a two-equation model close to
    onset, equal up to rounding, 10 of 240 answers were wrong: -1.1e-2 in place of -7.4e-12. `eigenvalues()`
    warned in its 4 wrong answers; `least_stable()` was silent in its 6. *What to do:* use `drift_tol=1e-4`. The
    answers of both models were then all right (246 of 246, at N = 24, 32 and 48, with both functions).
  - *`least_stable()` is wrong when the growth rate is tiny in the units of the model.* In a family of 909
    models, 54 of the 127 with a rate near 1e-20 were wrong, by 1 % to a factor of 3 million, all without a
    warning. None of the 782 with a rate of 1e-16 or more was wrong; sizes in between were not tried. *What to
    do:* call `eigenvalues()` at the same N: it was right in all 909. For a layer of the Earth's mantle in
    metres and seconds (rate 2.2e-21 per second) it is not enough: `least_stable()` was 2.6 to 34 times too
    large without a warning in three of four solves (the fourth stopped with an error), and `eigenvalues()` was
    wrong in the same three, but with a warning. For such a layer, write the equations without dimensions
    (lengths in layer depths, times in thermal diffusion times): that form of the same model was right in all 72
    solves (N = 24, 32 and 48, with and without inertia, both functions).
  - *The rate is lost in rounding.* Salt fingers with a diffusivity ratio of 1.5e-8 and the two scalars in very
    different units gave -1.8e-6 (N = 24), -1.0e-5 (N = 32) and -2.5e-6 (N = 48) in place of -1.3e-6, mostly
    without a warning. No value of `drift_tol` helped. *How to see it:* solve at two or three values of N; here
    the answer changes each time. *What to do:* write the equations without dimensions, with the scalars and the
    pressure scaled to order one: the same model was then right in all 36 solves.
  - *`sensitivity()` fails, or is a few percent off, for slow modes.* It can stop and say that the eigenvalue
    has a multiplicity (156, for example) that it does not have. We saw this for rates of 1e-12 and below in
    models in plain units, not at 1e-8 or above, and already at 3e-9 with six scalars in very different units.
    For the same six scalars with a parameter that multiplies every diffusivity, and rates of 6e-24 and 6e-25,
    the slope was 2 to 8 % off in 4 of 6 solves without a warning, although the growth rate was right; the other
    two stopped. *What to do:* for a parameter that acts on the leading mode, take the difference of two
    `eigenvalues()` calls, at p and at 0.999 p: it was right in all 60 solves. A change of the time unit is not
    a remedy: `sensitivity()` still stopped in 16 of 72 solves.
  - *Not covered by these remedies:* chains of five or more almost equal modes can still be missed.
  - *In 0.5.3:* Corrected in part in 0.5.3: see the known limitations.
- **`critical()` can return a wrong threshold with `verified=True`** (0.5.2; earlier versions were not measured). In 400 random
  models with one to six slow scalars beside a fast one, 6 thresholds were wrong by 0.0003 to 0.17 % without a warning, the
  accuracy given being 1e-8 (slow rates of 8e-4 to 2e-2); 4 more were off within a much coarser accuracy that a warning gave, and
  24 solves stopped with an error. *How to see it:* solve again with `eigenvalues()` at 0.9999 and 1.0001 times the threshold.
  If the leading growth rate does not change sign, the threshold is wrong; if it does, it is right to 0.01 %, no better.
  *What to do:* with `P = m.parametric(N, over="g")`, find by bisection where the real part of `r.values[r.order()[0]]`, `r = P.solve(g=...)`,
  changes sign: right to 1e-6 in all 400 models.
  - *In 0.5.3:* corrected in 399 of these 400 models; the last one, at a rate near 3e-15, gets a warning: see the known limitations.
- **Floquet exponents by `method="hill"` can miss the leading exponent when lengths are large numbers**
  (measured on 0.5.2; earlier versions were not measured; found after the release). It concerns a problem that
  you write yourself for `conatus.growth.floquet_exponents` with a vorticity and a streamfunction,
  `w + q*lap(psi) = 0`, and psi and its normal derivative given at the walls. The exponents are computed
  correctly, but the check of their residual then sets right ones aside. The ones returned are true exponents,
  but the leading one may not be among them, and there is no message. A flow can look much more stable than it
  is.
  - *An ordinary case:* a wave of wavenumber k = 1/H in a channel 1000 m deep (walls at y = -H and H, H = 500 m)
    at U0 = 0.1 m/s, in metres and seconds: `dt(w) + 1j*k*U*w - 2j*k*(U0/H^2)*psi - nu*lap(w) = 0` and
    `w + lap(psi) = 0`, with U = U0*(1 - (y/H)^2) + U0*(y/H)*cos(2*pi*t/P), P = H/U0 = 5000 s, nu = 0.001*U0*H,
    N = 48, `Nh=8`, `targets=[0.0]`, `n_modes=3`, `tol=1e-12`. The leading exponent times P is -0.042 - 0.346i.
    Conatus gave -0.278 - 0.642i, without a message (the same with N = 32; with N = 64, -0.097 - 0.498i). At 1
    m/s, and at 0.1 m/s in 300 m, the same channel was right. At depths of 2 km to 1000 km at 0.1 m/s, and 5 km
    to 1000 km at 1 m/s, Conatus stopped with an error ("no Floquet exponent with a residual below 1e-08").
  - *With a period of 1* and walls at y = -H and H (U0 = H): right up to H = 3.2e4. At H = 5.6e4 the leading
    exponent was -0.295 - 0.428i instead of -0.042 - 0.346i, and at H = 1e5 it was -1.176 - 0.667i. From H =
    1.8e5 Conatus stopped with the same error. For a uniform flow U = H*cos(2*pi*t), the second and third
    exponents were missing at H = 5.6e4, and the leading one was right.
  - *The number of exponents returned is no sign:* with 3 asked, the wrong answers came with 1, 2, 3, 4 or 9
    exponents.
  - *What was right:* the same two flows written with `cn.Model` in velocity and pressure, with both methods,
    for H up to 1e7 with a period of 1, and for depths of 1 km to 1000 km in metres and seconds.
  - *What to do:* there are two remedies, both run on 0.5.2. Write the problem with the half-height as the unit
    of length, H/U0 as the unit of time and q = 1; the same channel then gives -0.042 - 0.346i. Keep q near 1
    there: with H = 1 and q = 1e-8, one exponent came back for the three asked. Or use `method="monodromy"`
    (here `steps=200, scheme="RK443"`). In metres and seconds it agreed with the half-height units to about 1e-8
    (exponents times P) for depths of 1 km to 100 km, and stopped with an error at 300 km and 1000 km.
  - *Results already made:* look at `fl.details["dropped (residual >= 1e-08)"]`, the number of candidates set
    aside. If it is not 0, compute again with one of the two remedies. With a target of 0 it was above 0 in
    every wrong answer we measured. With a target far from the leading exponent, 0 proves nothing: with a target
    of -3, in the same code, 54 of the 55 answers that missed the leading exponent had 0. Compute those again,
    with a target near 0 or with `method="monodromy"`. (An earlier version of this note said that 0 came only
    with right exponents.)
  - *Not tested:* a `cn.Model` in vorticity and streamfunction (Conatus refused the channel written that way,
    because its base flow multiplies psi), other pairs of unknowns of very different sizes, and other
    geometries.
  - Not corrected in 0.5.3.
- **Implicit solves can lose digits, or all of them, without a message, when the time step is very small or when
  unknowns are in very small or very large units** (measured on 0.5.2 on the CPU; 0.5.0, 0.5.1 and the GPU were
  not run; found after the release). The elimination in use treats the boundary rows apart from the rest; one
  with row pivoting over the whole system solves nearly all of these systems. *Earlier versions of this entry
  gave "every unit set to 1" as the remedy. That is wrong: it lowers the losses and does not remove them.*
  - *Which functions:* the solve of every implicit time step (`sim.run`, ensembles, `flowmap(T)` and its `jvp`,
    `lyapunov`) and its transpose, which is hit harder by extreme units (`flowmap(T).vjp`, `vjp_physical`, the
    gradient of `sim.nlop`).
  - *What we measured:* 188 random models, each with up to ten implicit systems at random time steps, against an
    elimination in higher precision. A failure is an error above 1e-6 that is also more than 10 times the one of
    a solve with full row pivoting. *The models were chosen because they fail in one of our versions: the counts
    are not a frequency.*

    | 0.5.2 | models | run solves that fail | adjoint solves that fail |
    |---|---|---|---|
    | moderate units: factors from 1e-3 to 1e3 | 30 | 153 of 300, in all 30 models | 23, in 8 models |
    | other kinds of models, factors up to 1e9 | 158 | 1059 of 1506 | 991, in 146 models |
    | the same 188 models, every factor 1 | 188 | 357 of 1852, in 109 models | 119, in 49 models |

    None gave a warning. In the last row the median error of the failures is 3e-5; 61 are above 1e-3, and some
    keep no right digit. The development version solves these 1852 systems without a failed run solve; 2 adjoint
    solves of one model still fail.
  - *Which models:* reaction and diffusion, fourth derivatives, variable diffusivity, magnetic field, rotation,
    stratification, chains of scalars, an interval in pieces, a half line: with or without factors. An annulus
    and a disk: only with factors. A pipe gave no wrong answer.
  - *With every factor 1*, failures go with small values of `nu*dt/a^2` (nu the smallest diffusivity, a half the
    distance between the walls, a^4 for a fourth derivative): 320 of 1032 solves fail below 1e-6, and 37 of 820,
    in 17 models, at or above it, most of them with a magnetic field, the worst with no right digit.
  - *What to do for a run:* **0.5.2 has no complete remedy.** Write the equations so that no coefficient is
    there only because of the unit of an unknown (`grad(p)`, not `1e-9*grad(p)`), and avoid very small time
    steps: failures become rarer. On the same models a larger time step left failures at each of the seven sizes
    that we tried, and `ordering="variable-major"` did no better.
  - *What to do for a gradient or a flow map:* `FlowMap(sim.solver, steps, solves="superlu")` (from
    `conatus.adjoint`) solves with another factorisation. It helps much and is not a complete remedy. On 176 of
    these models (every factor 1, five steps each, 880 maps; not for an annulus, a disk or a pipe, where 0.5.2
    has no flow map), `vjp` fails in 66 maps with the default and 19 with `"superlu"` (up to 4e-2), `jvp` in 220
    and 37 (up to 0.4). Over one step it is 53 and 2, 60 and 0. The default runs of five steps fail in the same
    220 cases; in 39 of them the error is larger than the solution.
  - *How to see it in 0.5.2:* compare the two factorisations on your model, at your time step.

    ```python
    import numpy as np
    from conatus.adjoint import FlowMap

    s, r = sim.solver, np.random.default_rng(0)
    n, z = s.system.n, np.issubdtype(s.system.dtype, np.complexfloating)
    v = r.standard_normal(n) + (1j * r.standard_normal(n) if z else 0)
    a, b = (FlowMap(s, 5, t0=s.t, solves=k) for k in ("banded", "superlu"))
    for name in ("jvp", "vjp"):          # runs, gradients
        p, q = getattr(a, name)(s.X, v), getattr(b, name)(s.X, v)
        print(name, abs(p - q).max() / abs(q).max())
    ```

    We ran these lines on the 880 cases above, each at a zero state. A difference above 1e-8 was found in 217 of
    the 220 that fail for runs and in all 66 for gradients, but also in 142 and 282 cases right to 1e-6: it is a
    reason to doubt, not a proof. A smaller one is not a guarantee.
  - Corrected in part in 0.5.3: most of these losses are gone and most of those left get a warning, not all. See the known limitations.
- **`explicit(...)` written in one equation can also change a term of another equation, without a warning**
  (measured on 0.5.2; 0.5.0 and 0.5.1 were not run; found after the release). The equations solved are the right
  ones. What changes is the time scheme: a term that you left to the implicit part is stepped explicitly, so a
  run that should be stable at any time step can grow.
  - *When:* a linear term marked `explicit(...)` in one equation stands, unmarked, in another equation that has
    no mark of its own. A number, a parameter or a given field in front of it makes no difference: with
    `explicit(a)` in one equation, `a`, `-K*a` and `f*a` in the other were taken as marked too, whichever
    equation comes first.
  - *How to see it:* `model.explain()` and `sim.explain()` list the terms taken as explicit, with their
    equation. For the model below: `linear terms explicit by your explicit(...): a [eq0], -K*a [eq1]`. A term
    that you did not mark should not be there.
  - *What we measured:* `dt(a) - lap(a) - K*b = explicit(a)` and `dt(b) - lap(b) = -K*a` on (0, 1), both zero at
    the walls, N = 24, from a = sin(pi z) and b = 0. The exact solution never exceeds 1.

    | | SBDF1 | SBDF2 | CNAB2 | RK443 |
    |---|---|---|---|---|
    | K = 1e4, dt = 1e-3, 20 steps, as written: largest coefficient | 2e39 | 3e38 | 4e36 | 3e102 |
    | the same with either workaround | below 1 | below 1 | below 1 | below 1 |
    | K = 100, dt = 1e-3, t = 0.1, as written: error | 7e-3 | 3e-3 | 3e-3 | 4e-5 |
    | the same with either workaround | 6e-2 | 6e-3 | 1e-3 | 4e-5 |

    With the workaround the first run is stable, not accurate: K*dt = 10 is too large a step to follow the
    oscillation. Where the step is small enough for both, the two forms differ by the error of the time scheme,
    in either direction.
  - *What to do:* mark as implicit another term of the second equation, one that is implicit anyway:
    `dt(b) - implicit(lap(b)) = -K*a`. Or write the marked term with a given field equal to 1, `explicit(one*a)`
    with `m.given(one=lambda z: 1 + 0*z)`. We ran both; each term then goes where it was written. Do not mark
    the term itself: `implicit(-K*a)` beside `explicit(a)` is refused, with a message about "whole terms".
  - *The same message on a right model:* `explicit(a)` in two equations, or twice in one equation, is refused in
    0.5.2 too, as if the mark did not cover a whole term. Nothing is computed in that case.
  - *Results already made:* a run that stayed bounded and does not change when the time step is halved is not in
    question. If a run grew, or needed a smaller step than expected, look at that line of `explain()`.
  - Not corrected in 0.5.3.
- **With a strong drift between two walls, `eigenvalues(method="shift-invert")` and `parametric(...).solve()`
  can return wrong eigenvalues without a warning** (measured on 0.5.2; earlier versions were not run). With a
  drift across the walls the eigenvalues of the matrix move by a large amount when its entries are rounded to
  double precision. `eigenvalues(N)` checks this and says "is ill-conditioned". These two calls do not make the
  check, and do not say so.
  - *When:* advection across the walls, `U*dz(u)`, with diffusion `nu` on a length L, and U L/nu of about 80 or
    more. Constant coefficients are enough. With `eigenvalues(N)`, nu = 1 and nu = 0.01 gave errors of similar
    size at the same U L/nu.
  - *What we measured:* `s*u - nu*lap(u) + U*dz(u) - G*u = 0`, u = 0 at z = 0 and 1, nu = 1. The exact leading
    eigenvalue is G - U^2/(4 nu) - nu pi^2. Relative error of the first value returned, N = 64 and 128:

    | U L/nu | 60 | 80 | 100 | 133 | says something |
    |---|---|---|---|---|---|
    | `eigenvalues(N, method="shift-invert", ...)` | below 3e-7 | 2e-4 to 10 % | 4 % | 6 % to 17 % | no |
    | `parametric(N, over=...).solve(...)` | below 4e-6 | 1 % | 6 % to 9 % | 22 % | no |
    | `eigenvalues(N)` | below 9e-6 | 1 % to 2 % | 8 % to 10 % | 21 % to 23 % | warning |
    | `eigenvalues(N, drift=3*N//2, drift_tol=1e-6)` | | | | | stops with an error |
    | `least_stable()`, `track()`, `critical()` | | | | | stop with an error |

    The target of the first line was 1 above the exact value.
  - *Too few modes:* `eigenvalues(N)` too was silent at U L/nu = 80 with N = 32 (24 % off) and at 133 with N =
    40 (52 % off). With N = 64 or more it warned in every case with an error above 1e-6. With `drift_tol=1e-2`,
    from 80 on, it returned another mode, far from the leading one, with a warning.
  - *How to see it:* call `eigenvalues(N)` without `method=` and read the warning, or `accuracy_note` of its
    result. That note is empty after the two silent calls, which does not mean that the value is right. Two
    values of N can agree on a wrong value: at U L/nu = 100 `shift-invert` gave -2405 and -2408 at N = 64 and
    128, for -2510. Reversing the drift does not show it either.
  - *What to do:* remove the drift by a change of variable. With u = exp(U z/(2 nu)) w the equation becomes
    `s*w - nu*lap(w) + U**2/(4*nu)*w - G*w = 0`, with w = 0 at the walls and the same eigenvalues. Every call of
    the table was then right to 3e-15 at the four values of U L/nu, `least_stable()`, `track()` and `critical()`
    included. A condition on the slope of u becomes one on w and dz(w) (not run). Fewer modes do not help. A
    shorter domain does, but it is another problem, with other eigenvalues.
  - *Results already made:* for values from one of the two silent calls with a drift, run `eigenvalues(N)` once
    on the same model.
  - Not corrected in 0.5.3: the two calls are still silent. One line of the table changes: `least_stable()` stops at U L/nu = 60, and from 65 on it returns a value with two warnings. The value was 1e-3 off at 75, 1 % at 80, 6 % to 9 % at 100 and 22 % at 133. The second warning, "not established", is right; the first blames two merging modes and suggests a smaller error.

Unchanged from 0.5.1:

- Algebraic rows whose right-hand side depends on the unknowns hold at the new time only if the
  initial state satisfies them. After a restart, MCNAB2 and CNLF2 return first-order multipliers
  until a step mean is available.
- On compound Chebyshev intervals the tau entries gather rounding noise up to about 2e-7 after
  800 steps (the solution stays at 5e-15).
- A CFL loop with `run(until=)` must choose a dt that lands on `until`.
- The time-stepped gains and the native `h2_norm` and `hinf_norm` use the tau pencil.
- With the Galerkin generator, rounding grows like eps N^4 where the constraints couple the
  unknowns (Couette at kx != 0).
- `cn.time_average` does not detect long memory; `SPOD.confidence` covers the Welch expectation,
  not S(f).

## [0.5.1] - 2026-12-18

A correctness release: it fixes wrong results given without a warning by 0.5.0 and earlier
releases. Some results change; see Behaviour changes.

### Fixed: wrong results without a warning

Time stepping

- Equations without a time derivative (boundary conditions, `div(u) = 0`, constraints, taus) were
  carried through the history of CNAB1, CNAB2, CNLF2 and RKGFY instead of imposed at the new time:
  Rayleigh-Benard growth 5.21 for 5.54, and 56 to 100 % error at every dt from initial data that
  violate them. Affected: every release up to 0.5.0.
- The pressure and every tau variable returned with the state were at the wrong time (about 100 %
  off with CNAB1, CNAB2, CNLF2, RKGFY; first order with RK222, RK443, RKSMR), and an unknown fixed
  by a constraint but not given started at 0, which made every scheme first order. The velocity
  was not affected. Affected: every release up to 0.5.0.
- `sim.lyapunov` and flow-map derivatives had spurious neutral directions in the pressure and tau
  entries (an exponent of +0.024 for a stable state), and after a restart that dropped the
  multistep history a flow map's `jvp` differed from the map by 7.4 to 61 %. Affected: every
  release up to 0.5.0.
- `EmbeddedError` measured every unknown against the largest one, so a large unknown hid the error
  of the others. Affected: every release up to 0.5.0.
- `sim.run(until=T)` with a callback that changes dt ended at the wrong time (t = 0.55 for
  `until=1` when dt was halved). Affected: 0.1.0 to 0.5.0.
- `sim.solver.run_graph(n)` skipped outputs, dye, tracer particles, checkpoints, properties and the
  Studio watch (tracers 0.3 behind after 30 steps). Affected: 0.1.0 to 0.5.0.
- Native incompressible flow on `cn.Annulus`, `cn.TaylorCouette` and `problems.taylor_couette` had
  growing modes at m != 0 (growth rate 53.6 at 32 x 32 for a decaying Stokes flow; a run grew from
  6e-5 to 4e4 in 10 steps). Affected: 0.5.0; earlier releases not checked.

Equations, geometries and data

- `curl()` in a 3D Box with x, y, z declared in an odd order had the opposite sign (relative error
  2.0). Affected: 0.1.0 to 0.5.0.
- Nested powers were folded: `(u**2)**0.5` became `u` (relative error 1.08), and a negative
  constant to a fractional power gave a complex root in a real problem. Affected: 0.1.0 to 0.5.0.
- `cn.walls(a, c, b)` ignored a coefficient that jumps at an interface: `dx(k*dx(u)) = 0` with
  k = 1 | 10 gave u(0) = 1/2 instead of 10/11. Affected: 0.1.0 to 0.5.0. In a time step on a
  compound interval, a constant source acted in the first piece only.
- A source that does not depend on r was too small by sqrt(2) on the disk and the pipe and by
  sqrt(3)/2 on the ball, and a constant on a line or half line became a decaying function (0.53
  for 1). Affected: 0.5.0 and earlier.
- A large constant mean hid what three checks measure: aliased data (a solution 0.5 off, 2112
  times the true variation; affected: 0.2.4 to 0.5.0), unresolved coefficients and drifting
  eigenvalues (modes 0.7 % off kept; affected: every release up to 0.5.0). Curved plans were not
  probed for aliased data, and data at the Nyquist wavenumber was dropped (found in 0.5.0).
- `initial()` copied a scalar callable into every component of a vector unknown. Found in 0.5.0.

Eigenvalues, stability and non-modal analysis

- Transient growth at short times (`energy_growth`, `max_growth`, pseudospectra, resolvent norms
  and Kreiss constant of a `state_space`) included the work of the tau rows: 14.6 where the true
  maximum is 1. Affected: 0.1.0 to 0.5.0.
- `state_space` removed finite eigenvalues larger than 1/`infinite_tol` (a gain of 0.99998 for
  e^2 = 7.39). Affected: 0.1.0 to 0.5.0.
- Eigenvalue problems in very different units lost digits or whole modes; `drift=N+1` on a wall
  axis kept wrong modes (up to 92 % off); the spurious-mode flag depended on the units of the
  unknowns; small eigenvalues passed the drift test untested; faster modes set aside were not
  said. Found in 0.5.0, the units problem present since the dense solver.
- `critical()` could return a neutral value that is not the lowest one, or an end of the interval
  when the unstable side is below it. `sensitivity()` of a multiple eigenvalue returned an
  arbitrary slope (+-1 for +-sqrt(5)). Found in 0.5.0.
- `critical()` counted a scan point where the growth only touches zero as a crossing:
  (r - 1)^2 (r - 2) returned r_c = 1, a value where nothing is unstable, for the onset 2, with only
  a warning about the number of sign changes. A crossing now needs growths of opposite signs on its
  two sides. Affected: 0.1.0 to 0.5.0.
- Eigenvalues whose rates span more than about 1e16 (fast rows 1e8, a slow row 1e-8 or below):
  the dense solver dropped the fast modes as infinite, an unstable one included, with M
  nonsingular and nothing reported as ambiguous. Such a pair is now reported in
  `infinite_ambiguous` and named in the log. Affected: 0.1.0 to 0.5.0.
- The spectrum of equilibria, codimension-2 points, manifolds and normal forms (`pencil_spectrum`)
  on the same pencils returned the slow eigenvalue wrong by factors up to 1e13, without a warning;
  it is now within 1e-13 of a 60-digit reference. Affected: 0.2.4 to 0.5.0.
- Also found in 0.5.0: `ParametricEVP` dropped the parameter dependence of rows in small units;
  shift-invert could miss the nearest modes; a deformed contour on the wrong side of the critical
  layer gave another problem's eigenvalue; narrow coefficients and adaptive fits were checked on
  the nodes only; `mode_pair` split finite and infinite modes by another rule than the solver.
- Floquet and gains: `optimal_gain` returned 0.135 for e^2 when auxiliary rows were combined;
  secant root searches reported a root 1.4e-6 off as converged; a winding count returned 0 for 16
  exponents; monodromy showed residual 0 beside a large error; Floquet-Hill returned 0.5015 for
  an exponent of exactly 0.5. Found in 0.5.0.

Nonlinear solvers, continuation and exact coherent structures

- `NewtonSolver` and `PeriodicNewtonSolver` reported a problem converged while one equation was
  unsolved beside a much larger variable (error 0.9), and `PeriodicNewtonSolver` at large N
  accepted a guess 30 % off (amplitude error 0.11 at tol = 1e-8). Affected: 0.1.0 to 0.5.0.
  `NLBVPContinuation` had the same single scale, and the exact coherent structure searches were
  absolute for small states. Found in 0.5.0.
- `continue_orbits` and `continue_codim2` tested the corrector absolutely (multipliers 2e-4 off at
  state unit 1e-6), reported Neimark-Sacker points that are split real pairs and zero-Hopf points
  as Bogdanov-Takens. Affected: 0.1.0 to 0.5.0.
- Periodic-orbit continuation past a fold of cycles kept points collapsed onto the equilibrium as
  converged orbits. Affected: 0.5.0.
- Bifurcation events at the edge of the rounding band were reported converged, the equilibrium
  corrector accepted uncorrected points (a Hopf point at 24.726 for 24.737), a pole was located as
  a generalized Hopf point, and a one-lap cycle was counted as two laps. Found in 0.5.0.
- `ShootingRPO` accepted a declared symmetry the equations do not have, and returned as converged
  an orbit whose component outside the symmetric subspace drifted by a whole period; `result()`
  labelled unsolved candidates converged. Found in 0.5.0. An orbit about a large mean state was
  reported as repeated (known since 0.3.1).
- Invariant manifolds and connections: a small unstable complex pair became two real copies, a
  defective eigenvalue gave a rank-1 chart, a quartic field passed as cubic, and roots close
  together were missed by `poincare_crossings` and `scan_connection`. Affected: 0.1.0 to 0.5.0.

Data-driven analysis, runs and translation

- `dmd(method="exact")` ignored `times=` (rates wrong; reconstruction 71 % off); optimized DMD
  depended on the unit of time with SciPy 1.17 and later (rates 15 % off). Affected: 0.1.0 to
  0.5.0. `spod(onesided=True)` accepted some complex Gram matrices (energy 0.725 for 0.5;
  affected: 0.2.2 to 0.5.0). `cn.time_average` intervals of intermittent series covered 79 %
  (affected: 0.1.0 to 0.5.0).
- Cached functions that read files, the registry or the process state came back from the cache
  with stale values, as did a bound method whose receiver changed. Affected: 0.5.0 and earlier. A
  restart under another `ncc_cutoff` continued with RK222 and SBDF2 (difference 3.2e-4), and
  `initial()` after outputs appended a second trajectory to the first one's files. Found in 0.5.0.
- `from_dedalus` said complete while it computed something else: a left-hand-side field written
  after `build_solver` ran with its new value (3.1 % off; affected: 0.1.0 to 0.5.0); a time step
  that changes, stop rules from argparse, `right_handed=False`, odd orders of x, y, z and a second
  solver were translated wrongly or dropped (affected: 0.5.0 and earlier).

### Fixed

- `explain()` of an LBVP solution with a coefficient on a compound or mapped axis, and of a
  `NewtonSolver` solution, raised `AttributeError` (affected: 0.1.0 to 0.5.0).
- Bare `AttributeError`, `LinAlgError`, `JSONDecodeError` and `BadZipFile` are now typed errors or
  skipped with a warning: `NewtonSolver` on curved and mapped plans, `Ensemble` on a disk,
  `continue_equilibria` beside a stiff mode, `cn.runs.find` on a damaged record, `cn.io.latest` on
  a cut checkpoint (it now returns the newest readable one).
- The fused right-hand side accepts constant powers (`-(1/s)*u*dx(u)`); `continue_codim2` and
  `KrylovArclength` no longer stall in small time or state units; uniform snapshot times far from
  zero are no longer refused.
- `from_dedalus` solves LBVPs with `integ`, interpolation or cross products of data, and reads
  `d3.Integrate(b, x)` or `np.exp(b)` in equation strings.
- Studio: with the watch open, the statistics at the end of a run are those of the final state.
  Lower memory use for PNG frames. Systems of size zero are refused.

### Security

- `tr.to_script()` escapes the Dedalus script text it copies into comments; a line break there
  could start a line of code.
- `conatus[studio]` needs `tornado>=6.6.1`, and the Studio hub image pins it (CVE-2026-126347 in
  6.6).

### Behaviour changes

- `IVPSolver(..., start="auto")` (default, also `m.simulate(start=)`): rows without a time
  derivative hold at every new time, initial data that violate them are kept with an
  `InitialDataWarning`, and CNAB1, CNAB2, CNLF2, MCNAB2, RKSMR and RKGFY take their first two steps
  with RK443 substeps. `start="as_given"` is the Dedalus convention, used by `from_dedalus`.
  Checkpoints of the other convention need `allow=("start",)`.
- States compared bit for bit with 0.5.0 differ in the pressure and tau entries; the unknowns with
  a time derivative are unchanged for a consistent initial state, up to rounding.
- Native annulus results at m != 0 change. Checkpoints written by 0.5.0 from a native annulus
  model are refused on restart; `allow=("equations",)` continues from them, about 1e-5 away from
  the 0.5.0 continuation.
- Results driven by a source without r change by sqrt(2) on the disk and pipe and by 2/sqrt(3) on
  the ball. A model declared with x, y, z in an odd order gets the opposite (now right) curl.
- Now refused: a dt that does not land on `until`; `run_graph` with outputs or other per-step
  hooks; `initial()` after outputs were written; a restart under another `ncc_cutoff` or
  `assembly`; constants on a line or half line; angle-dependent data without r on the ball;
  `drift=N+1` on a wall axis; non-uniform times in exact DMD; unknown keys in `set_state`; unknown
  arguments of MCP tools; a scalar callable for a vector unknown in `initial()`.
- Now warned: a cached function that reads external state (computed at every call), `abs()` or
  `sign()` of fields, ill-conditioned eigenvalues, set-aside faster modes, skewed batch means in
  `cn.time_average`, Floquet results that change with steps or harmonics.
- `state_space` builds the energy-consistent Galerkin generator by default; `generator="tau"`
  gives the former one. `floquet(method="monodromy")` costs about three integrations instead of
  one. `CertifiedRoot.certify` is relative to |mu| without `scale=`.
- Spectral tails, data checks and the drift test are measured against the variation, not the mean:
  some fields and coefficients with a large mean are now reported under-resolved.
- `reproduce()` reports `identical` only when the registry and the stored files both agree.
  `from_dedalus` replays Dedalus's own clock (one step more in 88 of 231 pairs tried).
- `ShootingRPO.result()` returns kind `"candidate"`; `ShootingRPOResult` adds `residual_full`.
- The `backend="cuda"` refusal and `python -m conatus doctor` name the CUDA wheel and the GPU
  install page. The PyPI summary says experimental research software.

### Added

- `cn.runs.Run.verify_files(names=None)`: checks each stored output file of a run against the
  sha256 recorded when it was written.
- `ParametricEVP.branch_slopes()`: the slopes of the branches through a multiple eigenvalue.
- `IVPSolver(..., start=)`, `expert.unstable_manifold(..., independence_tol=1e-6)`,
  `expert.DataInnerProduct(..., imag_coupling=None)` and its property `imaginary_coupling`,
  `integ(..., phi)` on polar plans.
- A validation test suite of about 410 slow tests: manufactured solutions derived from the
  equation strings, rates and budgets read back from files of cut and restarted runs on six
  geometries, observed orders of the 13 schemes, and bit-for-bit restart identity.

### Documentation

- A "Status of features" page gives each feature a level (stable, beta, experimental) with its
  evidence; a feature with a wrong result found in the last month is not stable. Only
  diagnostics, particles and dye are stable today.
- A validation page with five checks anyone can rerun (`examples/validation/`), a page of known
  limitations and fixed wrong results, and a guide page *Compound intervals and interfaces*.
- The Benchmarks page says the MPI and multi-GPU timings were measured with development code
  that is not in the package. Corrected pages: run registry root, AGENTS.md, displayed outputs,
  `cn.uncertainty`, environment variables. Site search, sitemap and accessibility improved.

### Known limitations

- Algebraic rows whose right-hand side depends on the unknowns hold at the new time only if the
  initial state satisfies them. After a restart, MCNAB2 and CNLF2 return first-order multipliers
  until a step mean is available.
- On compound Chebyshev intervals the tau entries still gather rounding noise up to about 2e-7
  after 800 steps (the solution stays at 5e-15). Compare states on the unknowns with a time
  derivative.
- A CFL loop with `run(until=)` must choose a dt that lands on `until`; clipping the last step is
  planned for 0.5.2.
- The time-stepped gains and the native `h2_norm` and `hinf_norm` still use the tau pencil and
  include the work of the tau rows at short horizons or large frequencies.
- With the Galerkin generator, rounding grows like eps N^4 (H2 coefficient accurate to about 1e-9
  at N = 64).
- Periodic-orbit continuation in state units 1e-8 cannot turn a fold of cycles; it now stops
  there with its reason.
- `cn.time_average` does not detect long memory (coverage 53 to 78 % for fractional Gaussian
  noise); `SPOD.confidence` covers the Welch expectation, not S(f).
- An eigenvector returned by `res.mode(i)` is normalised by its maximum on the grid points, so
  the same mode computed at two resolutions differs by about 1/N^2 in amplitude.
- `NewtonSolver` can report convergence with a 2 % error when a large additive offset is added
  to the unknowns.

## [0.5.0] - 2026-11-11

GPU and multi-GPU, measured on NVIDIA L40S cards: the GPU test suite and the GPU benchmarks run on
the current code, three wrong results of the low-level CUDA classes are fixed, and the distributed
solver is timed on up to eight GPUs. The results of the solvers on the CPU are unchanged.
The distributed solver (`conatus.distributed`, MPI and more than one GPU) is development code that
is not in this release: the wheel and the public source contain no multi-GPU or MPI execution, and
its timings were measured on the development tree.

### Behaviour changes

- `conatus.runtime.cuda.Imex` (an internal class, no public page) with an SBDF scheme refuses a `run` that does not continue the
  previous one (the state and time that run returned). Call `reset()` to start a new trajectory.
  Before, it reused the history of the previous run on the new state and gave wrong values.
- `conatus.runtime.cuda.BandedBatch.solve_mapped` (internal) refuses index maps outside the arrays, repeated
  output indices, and `rhs` and `x` in overlapping memory unless they are one array with one map
  for both. Each of these gave wrong values or wrote outside the arrays.

### Fixed

- Two solves of one `cuda.BandedBatch` on two CUDA streams could return wrong values for systems
  longer than 5120 entries solved without the level schedule. Each such solve now allocates its own
  work memory on its stream; this also works inside a captured CUDA graph.
- The core cuFFT plan cache keeps at most 64 plans.
- The memory report counts the work vector of those long solves as a transient of each solve in
  the CUDA driver's pool (`driver_transient_peak_bytes`, included in the peak bound), no longer as
  persistent factor memory.

### Performance

- The distributed poloidal-toroidal right-hand side forms its six grid products in one GPU kernel,
  with the same results bit for bit: one-rank steps at 128 x 65 x 128 go from 32.8 to 29.8 ms on
  an L40S.
- GPU benchmarks: the initial-value cases of the benchmark suite run on the CPU and on the GPU, and
  a GPU time is compared with a CPU time only when both runs pass the case's oracle check with
  errors within 5 % of each other. Each speed-up on the Benchmarks guide page names its two CPU
  baselines: 4 cores of the GPU node (AMD EPYC 9254) and 8 threads of an AMD EPYC 9654 node.
- Multi-GPU timings of the plane channel on 2 to 8 L40S, with efficiencies against the
  single-GPU solver and against the distributed solver on one GPU (Benchmarks guide page).

### Known limitations

- On small problems the GPU path without a fused right-hand side or a CUDA graph is slower than
  one CPU core (about 2 ms per step in 1D).
- The poloidal-toroidal form keeps about 30 % efficiency at 8 GPUs over four nodes: the exchange
  between nodes dominates its step.
- `cuda.Imex.run` checks the continuation by copying the state to the host: about 0.2 ms per call
  at 512 systems of 256 unknowns. A long `run` is not affected.

## [0.4.0] - 2026-11-11

Performance on one CPU node: a benchmark suite with oracle checks, threaded banded solves, a faster
right-hand side, cost estimates before a run, and measured MPI scaling. The threaded solves and the
right-hand side changes leave the result of a time step unchanged, bit for bit, at any number of
threads (checked against 0.3.0 on the IVP cases of the suite). This release also carries the
fixes planned for 0.3.2 (typed refusals of unknown keywords and unsafe files, run status at exit,
record trust, Studio connection state). The MPI scaling was measured with the distributed solver
of the development tree, which is not in this release: the wheel runs one process per simulation.

### Behaviour changes

- `OMP_NUM_THREADS` (or `CONATUS_SOLVE_THREADS`, which takes precedence) now also sets the threads
  of the CPU banded solves. Results do not change; time per step does.
- An unknown or missing keyword in a public call raises `cn.errors.ArgumentError` (`CN151`), still a
  `TypeError`. Code that matched the text of Python's `TypeError` sees a different message.
- `conatus.expert.<name>` for a name it does not export raises `NameNotExportedError` (`CN231`), an
  `AttributeError`.
- The file readers refuse HDF5 links, external storage, virtual datasets and pickled `.npz` arrays
  (`UnsafeFileError`, `CN171`, a `ValueError`).
- A watched script that fails outside `sim.run`, or exits with `sys.exit(n)` and n != 0, is shown
  `failed` instead of `finished`.
- `run.reproduce(trust_record=True)` refuses a record that changed on disk since it was loaded.
- A function given to `pointwise()` receives a copy of its grid values on the CPU.
- `import conatus` takes about 38 ms instead of 15 ms on the benchmark node (the keyword guard is
  installed at import).

### Known limitations

- A watched script ended by `SIGTERM`, or by `raise SystemExit(n)` written directly, is still shown
  as it was last reported (`running` or `finished`).
- Callable initial data given to the expert interface (`plan`, `IVPSolver.set_state`) are not checked
  for periodicity; `sim.initial` is.
- The solve thread rule and the cost-estimate coefficients were measured on one AMD EPYC 9654 node.

### Added

- A benchmark suite of nine fixed problems (IVPs in 1D, 2D and 3D with Fourier and Chebyshev
  bases, an LBVP, dense and shift-invert eigenvalue problems, a continuation, Floquet exponents).
  Each case checks its answer against an oracle in the same run and records wall time, time per
  step, peak memory, threads, hardware and versions. See the Benchmarks guide page.
- `conatus.cost.estimate`: predicted time per step, run time and memory of a CPU run before it
  starts, from the discretised system, with the error measured on held-out resolutions.

### Changed

- The batched banded solves of a CPU time step can run on several threads
  (`CONATUS_SOLVE_THREADS`, else `OMP_NUM_THREADS`, else one thread). The result is the same bit
  for bit for any number of threads. The number of threads a solve uses follows a measured rule:
  min(allowed, systems, √(unknowns / 900)), one thread below about 3600 unknowns.
  `explain()` of a solver bucket states the threads a solve uses. The rule was measured on one
  node type (AMD EPYC 9654).
- A function given to `pointwise()` now receives a copy of its grid values on the CPU (the grid
  of a field is now shared by the terms of one right-hand side). Writing into the argument has
  no effect outside the function, as in 0.3.0.
- A keyword that a public call does not accept raises `cn.errors.ArgumentError` (code `CN151`),
  instead of Python's bare `TypeError`. It is an `OptionError` and a `TypeError`, so existing
  `except` clauses still catch it. The message names the new name of a former keyword
  (`sim.run(nsteps=)` says `steps`) and lists every accepted keyword. A missing required argument
  raises the same error.
- `m.eigenvalues(nmodes=)` suggests `n_modes`, and its list of options includes the method's own
  keywords (`n_modes`, `drift`, `k`, `dealias`).
- `conatus.expert.<name>` for a name it does not export raises `NameNotExportedError` (`CN231`, an
  `AttributeError`) naming the module that defines it, for example `conatus.ecs.shooting.ShootingRPO`.
- The loaders refuse HDF5 links, external storage, virtual datasets and pickled `.npz` arrays with
  `UnsafeFileError` (`CN171`, a `ValueError`), in `restart`, `cn.io.read` and the other readers.
  `m.linearize(about={"T": "-z"})` raises `InputTypeError` instead of an internal `TypeError`.

### Fixed

- `plan.resolution_report(...)` on a polar, spherical or mapped plan raised `AttributeError`. It
  raises `UnsupportedError`, as the function form did. A mapped plan has `plan.rank_report()`
  (refused, `plan.check()` reports its rank) and `plan.methods()`.
- A watched script that raised between two `sim.run` calls or after the last one, or ended with
  `sys.exit` and a non-zero code, was shown `finished` in the Studio, the agent API and the MCP
  server. It is shown `failed`, with the exception type in the event log.
- `run.reproduce(trust_record=True)` checks the registry root too, and runs only the record it has
  just checked on disk: a record that changed since the run was loaded is refused.
- When the link to the hub hangs without closing, the Studio page says within about 20 s that the
  connection is lost and that the values shown are the last known ones. It used to keep showing
  `running` and the last latency until the reconnection.
- The event log no longer lists `kind`, `run_id` and `relay` as warnings on every run.
- Every Studio screen shows bidirectional and control characters of server text as U+FFFD, the Board
  included.
- The install page says the wheels need glibc 2.17 or newer, which their tags and symbols show; it
  said 2.28, the version they are built and tested on.

### Performance

- The CPU right-hand side evaluates all equations with one cache of sub-expressions and grids, and
  avoids per-call overhead in the reference transforms and the Chebyshev derivative. The results
  are the same bit for bit (tested on the bytes of F and on the state of the benchmark runs).
- Against 0.3.0, three interleaved rounds on one node: 1.02 to
  1.11 times faster per step on one thread and 1.04 to 1.72 times on 8 threads for the IVP cases of
  the suite (largest: 3D Rayleigh-Benard 16 x 16 x 24 and 2D at 256 x 64), with identical states.

## [0.3.1] - 2026-11-11

A correction release. The wrong results listed as known limitations of 0.3.0 are fixed or refused,
with those of four later bug hunts on eigenvalue problems, time stepping, run records, orbits and
statistics. Several calls that returned a number with an assurance now refuse, flag or warn; they
are listed first.

### Changed: new refusals, flags and warnings

- `cn.uncertainty` needs four or more resolutions for `trusted`: three fit any convergence law, so
  the study is flagged and the larger of the geometric and algebraic estimates is the error.
- A restart, an output append and a checkpoint chain refuse a user function or given field whose
  value has no content hash ("cannot be compared"), unless `allow=` names it.
- `continue_equilibria(direction=...)` refuses 0, NaN, a boolean and an array (`InputTypeError`); a
  vector goes in `tangent=`.
- `cn.from_dedalus`: `ivp_solver()`, `discretize()`, `initial_state()` and `ncc()` refuse a
  translation with an unsupported line unless `allow_incomplete=True` (then a `CorrectnessWarning`).
  File handlers, their tasks and `GlobalFlowProperty` are output only: skipped with a note, they do
  not make a translation incomplete. `CFL` stays unsupported.
- `branch_switch` answers `"undetermined"` when its two classifications disagree.
- A double crossing that bisection cannot separate is an event `"unresolved crossing"` with
  `converged=False`.
- `critical()` warns when the growth changes sign more than once in the bracket. Its scan of the
  bracket runs once per call (8 more dense solves); with `over=` the inner calls do not repeat it.
- `ginzburg_landau(kind="oscillatory")` returns `v_g = NaN`, with the reason in the notes, when the
  observable cannot tell the direction of the wave.
- The sensitivity of a multiple eigenvalue raises `SpectralError` with the slopes of its branches.
- `amplitude_equation` refuses a degenerate pitchfork and an observable blind to the critical mode.
- `ShootingRPO` returns status `"retracted"` for a travelling wave, an equilibrium or the trivial
  state; the orbit finders return status `"repeated"` (or `repetitions` in the point data) for k
  laps of a shorter orbit.
- Shift-invert with fewer converged modes than `n_modes`, a Hill solve with a larger resolved
  exponent outside the targets, and an unconfirmed crossing pair in `poincare_section` give a
  `CorrectnessWarning`.
- Loading a checkpoint written by another version, or by a version before 0.3.1, gives a
  `CheckpointWarning` that names both versions.
- Typed refusals where values were accepted or bare NumPy errors were raised: `save_field` of masked,
  object, datetime, timedelta or unicode arrays; `sim.initial` with masked entries or object,
  structured or datetime arrays; a `DynamicalSystem` state of the wrong length or complex, an
  unknown name in `par=`; `EmbeddedError` with a non-boolean `adapt`, or `tol` and `safety` without
  `adapt=True`; `cn.units` scales that are infinite, boolean, text or not positive; reversed or
  non-finite continuation `bounds`; a run record whose `state` or `status` is not a known value.
- The cache no longer stores a run with a callback, a masked, matrix or recarray return, or a key
  holding a structured array with object fields: such calls are computed every time.
- `run(until=...)` refuses a stop time more than 2**53 steps away (`until=1e300` ran for ever).
- `cn.time_average` reports the largest of four standard errors: intervals on a plain AR(1)
  series are about 20 % wider than the true error, and a correlation longer than a batch is flagged.


### Fixed: run records, cache, restart, inputs, display

- A run with a callback is never a cache source: the callback can change the state, and the
  cache key does not represent it. A later run without the callback computed 4 for 1 from it.
- A cached return keeps what it can: a masked array, matrix or recarray return is not stored, so
  the call is not cached (a masked mean came back as 50.5 for 1). A 0-d array stays 0-d, a dict
  keeps its key order and a Fortran-ordered array stays Fortran-ordered. Not kept, and stated: the
  read-only flag and other strides.
- Structured arrays with an object field are not cache keys (they were hashed by pointer).
- The scan for hidden state counts external processes (`subprocess`, `os.system`, `os.popen`).
  The guide says the scan is a list of names.
- A restart, an output append and a checkpoint chain compare a user function or a given field
  that reads a value without a content hash as "cannot be compared", never as equal. A restart
  refuses it unless `allow=` names it; the allow is recorded by `explain()`.
- `run.save_field` refuses masked arrays, Python objects, datetimes, timedeltas and unicode
  strings with `InputTypeError` at the call. They were accepted, then lost in the writer thread.
  `load_field` of a field with no stored snapshot raises `OptionError` with the writer's error.
- `sim.initial` refuses a masked array with masked entries, and object, structured or datetime
  arrays, with `InputTypeError`.
- Typed errors: `continue_equilibria(direction=<array>)` (`InputTypeError`), a mode switch in
  `critical` (`ConvergenceError`, still a `RuntimeError`), reversed or non-finite continuation
  `bounds` (`OptionError`), and a `DynamicalSystem` state of the wrong length or complex, an
  unknown parameter in `par=`, a non-integer `n` or `max_iterations` (they were accepted or raised
  bare NumPy errors). `floquet_multipliers` at the zero state names the absent marginal directions
  in `marginal_absent` instead of NaN overlaps.
- The HTML table of `cn.runs.find()` escapes every field, and a record whose `state` or `status`
  is not a known value is refused on load.
- `EmbeddedError` measures the unknowns and leaves out the tau variables, whose round-off grows
  as dt shrinks. At c dt = 1e-6 for u_t = c u_zz it reported 9e-2 for a true error of 1e-12, and an
  adaptive run with tol = 1e-7 failed at c >= 1e4 with a message that blamed tol. The estimate
  is now the same for t -> c t. A run of rejections says whether the estimate fell with dt.
- `EmbeddedError` refuses a non-boolean `adapt` (`"no"` adapted), a boolean or text `tol` or
  `safety`, and `tol` or `safety` without `adapt=True` (they were ignored). `cn.units` refuses an
  infinite, boolean or text scale, a prefactor <= 0, a NaN or negative energy and a box size
  <= 0 with `OptionError`; a missing scale is an `OptionError` instead of a bare `KeyError`.
  `cn.periodic` accepts a 0-d array.
- An analysis file records the time step of each row (`scales/dt`, `cn.io.read(...).dt`), and
  its `dt` attribute is the step of the last row. A dt change during a run left the first dt there,
  and the chain could not resume with either dt; it now appends after a restart.
- Checkpoints record `conatus_version`; a load of one written by another version, or by one
  before 0.3.1, warns (`CheckpointWarning`) and names both.

### Changed: bifurcation events and continuation

- Branch points, Hopf points, period doublings, Neimark-Sacker points, branch points of cycles and
  the codimension-2 points other than folds are located on the sign change of their test function,
  until the bracket is narrower than `crossing_tol` times the step. The event reports the bracket
  and the values, at its two ends, of the factor that changed sign; `explain()` prints both.
  Folds and LPC still stop at `|t_p| <= fold_tol`. `event_max_iterations` defaults to 60 (was 30).
- The corrector of `continue_equilibria` divides each |G_i| by max_j |[G_x G_p]_ij| x max(1, max|z|): the
  tolerance is relative to the size of the equations, so a change of time unit changes nothing.
  `find_equilibrium`, `find_travelling_wave` and the Krylov continuation multiply their residual
  scale by min(1, ‖J u‖) over two unit probes u: the test only gets stricter, for slow problems.
- Factors at rounding level (an exactly neutral decoupled mode) are left out of the sign of the
  test functions. A bordered Jacobian that is exactly singular at the start (for example y' = 0)
  is solved in the least-squares sense, which keeps that direction fixed; the curve notes say so.
- `branch_switch` returns the classification `"undetermined"` when the ABE coefficients and the
  normal form disagree between transcritical and pitchfork.
- Each point of `continue_orbits` keeps its mesh in `data["mesh"]`; `PeriodicOrbitProblem.on_mesh(mesh)`
  reads a point on its own mesh.
- `CriticalPoint` has `crossings` (every sign change found by the scan of the bracket) and
  `direction`.

### Fixed: bifurcation events and continuation

- Two crossings in one continuation step were lost (branch points or Hopf points 0.01 apart, two
  period doublings, two Neimark-Sacker points). The number of eigenvalues across the boundary is now
  compared with the located events, and the step is bisected until they agree. A double crossing
  at one point is reported as an event `"unresolved crossing"` with `converged=False`.
- An event could be placed at the wrong parameter, with `converged=True`, when a decoupled mode was
  slow or exactly neutral (p = 0.099 for a branch point at 0 with a mode of rate -1e-12), or when
  every rate was below about 1e-11. An exactly neutral mode raised `LinAlgError`.
- Hopf points at rates of 1e-12 were placed at p = 0.038 for 0; at rates of 1e12 they did not
  converge.
- The corrector tolerance of `continue_equilibria` acted as an absolute one: x' = e(p - x²) with
  e = 1e-10 gave a branch off by 0.33 and a fold at p = -0.125. `find_equilibrium` returned the seed
  of a slow problem after 0 iterations.
- `NewtonKrylovHookstep` computed a zero residual norm at a residual of 1e-200 (underflow) and
  returned the seed. Its norms and its trust-region step are now scaled.
- `branch_switch` called x' = p x - 1e-9 x² a pitchfork.
- `ginzburg_landau` could follow another mode in its finite differences of the growth rate (D =
  0.405 for 4). It now follows the critical eigenvector, and refuses when the mode cannot be told.
- `critical()` returned one of three neutral points without a word. It now lists every sign change
  found by its scan, gives the direction of the returned one, and warns when there are several.
- After `continue_orbits(remesh_every=...)`, earlier points were read on the last mesh (field error
  0.4). Branch switching at a period doubling uses the point's own mesh.
- `poincare_section` lost both crossings when two fell within one step (2 of 4 crossings of
  y = 0.99 on a limit cycle at dt = 0.2, return time read as twice the period). A parabola through
  g at the last three steps now flags such steps; g is evaluated at its predicted extremum with one
  step of the scheme and both crossings are located. A predicted pair that is not confirmed is
  stated in the notes and with a `CorrectnessWarning`.
- A Neimark-Sacker point of cycles with two slow decoupled modes was rejected as a neutral saddle.
  Cycle events and Hopf points are now classified by the factor that changed sign across the
  bracket, not by the factor closest to zero.
- `continue_orbits` raised a bare `ValueError` at the fold of a planar cycle with the default
  tests: a test whose set of resolved multipliers changes between two points no longer counts as
  a sign change.
- `ginzburg_landau(kind="oscillatory")` gave the group velocity of a rightward wave with the wrong
  sign (v_g = -|V| for advection speed V). It now takes the eigenvalue of the e^{+ik_c x} mode,
  told from its conjugate by `cos_mode_observable`; with an observable that cannot tell the
  direction, `v_g` is NaN and the notes say why.
- `amplitude_equation` built a Landau equation with g3 = 0 for a degenerate pitchfork
  (u' = p u - u^5), and divided by zero for an observable that does not see the critical mode. Both
  are now refused with a typed error; `LandauEquation.amplitude` and `GinzburgLandau.tau0` refuse a
  zero coefficient.

### Fixed: stability, Floquet and orbits

- Floquet by the Hill method: `fl.leading` is the leading exponent. Shift-invert finds the exponents
  nearest the targets; a Hill matrix of at most `dense_check` rows (default 1500) is now also solved
  densely, and any resolved exponent with a larger real part is added with a `CorrectnessWarning`
  (with `targets=[0.0]` and a true exponent of 19 it returned 4). Above that size
  `details["exponents returned"]` and `explain()` say that larger exponents are not excluded.
  `n_modes` counts distinct modes nearest each target: copies `mu + i n omega` count once.
- Floquet by the Hill method: two independent modes with close exponents (+-1e-9) are both
  returned, and the result no longer varies between calls (fixed Arnoldi start vector). Copies of
  one exponent are recognised by their eigenvectors, not by the distance between exponents.
- `equilibrium_eigenvalues`, `floquet_multipliers`, `symmetry_breaking_check` and
  `ecs_system(odd=False)` measure whether the equations conserve the mean. A mean that is not
  conserved (a reaction term) is kept as an unknown; its rate was missing (top -0.5 for +0.5,
  "no symmetry-breaking instability" at rate 1). The decision is in `sol.stability`,
  `result["space"]`, `result["mean"]` and `explain()`.
- `ShootingRPO` (experimental) no longer returns a travelling wave, an equilibrium or the trivial
  state as a relative periodic orbit: the result has `kind` and `status` (`"retracted"`), as the
  1-D finder's.
- Orbit finders (`find_relative_periodic_orbit`, `ShootingRPO`, collocation orbits) say when a
  solution is k laps of a shorter orbit: status `"repeated"` with the primitive period, or
  `repetitions` in the point data. A seed at 3T of a known orbit used to be reported with period 3T
  and no note.
- Collocation orbits: `|mu_triv - 1|` is described as the error of the trivial multiplier only.
  A Liouville defect (the product of all multipliers against `exp(T int tr J)`) is stored on every
  point and returned by `floquet_from_collocation`.

### Fixed: eigenvalue problems, contour counts and sensitivity

- Eigenvalues of the tested problems no longer depend on their units (diffusion in SI units and
  scale factors from 1e-16 to 1e16, shift-invert near an eigenvalue). Dense QZ and shift-invert run on a
  balanced pencil: the eigenvalue in the unit of the slowest physical row, tau columns scaled to
  their rows, rows equilibrated. `s*T = kappa*dz(dz(T))` in SI units lost 3 digits
  (kappa = 1.4e-7, H = 4 km), was off by a factor 6.6 for kappa = 1e-6, H = 2900 km, and
  `s*u = c*u''` with c = 1e16 returned no finite mode. The finite/infinite split no longer
  depends on units. Pencils near their own units (scale factors within 1e-2 .. 1e2) are solved as
  before. The published Orr-Sommerfeld, pipe-flow and Rayleigh-Benard cases change at rounding
  level only: residual columns and the 11th to 12th digit of a few eigenvalues. Tutorial 13
  prints the position of the wavemaker maximum as |x| < 1e-6 instead of 4e-11: the maximum is
  flat and its position, set by rounding, differs between machines. Tutorial 10 prints the branch point at r = 1 (0.3.0:
  0.999999999999) and the Hopf point of the Lorenz system at 24.736842105263 = 470/19 (0.3.0:
  24.736842105252).
- Shift-invert with the target on an eigenvalue (target 0 beside a neutral mode) no longer raises
  a bare `RuntimeError`, and no longer drops the other requested modes as infinite: the shift
  moves by 1e-5 (relative) and the log says so. Fewer modes than `n_modes` raise a
  `CorrectnessWarning`.
- `contour.count` and the Floquet winding (`HillBlocks.winding`) miscounted a double eigenvalue
  close to the boundary (2 for 3 at a quarter of the positions along an edge). Each half step now
  bounds the whole complex increment of log det T.
- `sensitivity` / `eigenvalue_sensitivity(EVPResult, ...)` at a multiple eigenvalue returned an
  arbitrary number; it now raises `SpectralError` with the slopes of the branches.
  `solvers.evp.cluster_sensitivity` returns those slopes.
- `LBVPSolution.coordinate` works on disk, annulus and other curvilinear plans.

### Changed: Dedalus translation

- `cn.from_dedalus`: `tr.ivp_solver()`, `tr.discretize()`, `tr.initial_state()` and `tr.ncc()`
  refuse a translation with an unsupported statement. The `UnsupportedError` names the statements.
  `allow_incomplete=True` proceeds and gives a `CorrectnessWarning` that names them.
- `cn.from_dedalus` counts the equations against the variables. When an equation line was not
  translated, the difference is an unsupported line and the solver refuses it before the build.
  When every equation translated, the count is a note: Dedalus checks squareness per group on the
  modes each variable has there (a constant tau field in no equation is accepted, as in the
  official pipe-flow example), and so does the discretization.
- `cn.from_dedalus`: after the solve or the time loop, a statement that writes no field data and
  does not solve again (plots, `set_state`, loops over the eigenvalues) is skipped with its reason.
  Selecting a Dedalus subproblem is skipped too. A loop around the solve (a parameter sweep, as in
  the official Mathieu example) is unsupported: the translation computes one solve.
- `cn.from_dedalus`: an `if` is read as an MPI guard only when it compares the rank of
  `MPI.COMM_WORLD` or `dist.comm` with 0, and only when its branches change no field data or
  problem. Any other condition is unsupported.
- `cn.from_dedalus`: a grid at another scale (`local_grid(..., scale=2)`, `change_scales(2)` before
  the data) is approximated: the data are sampled on the grid of the basis size.

### Fixed: Dedalus translation

- `cn.from_dedalus` replays field data in program order. `v['g'] = u['g']; u['g'] += 1` leaves `v`
  at its value at the assignment. A field that reads itself (`u['g'] - np.max(u['g'])`) no
  longer recurses. `b = a; b += 1` changes the array `a`, as in Python.
- `cn.from_dedalus` reports as unsupported a change of field data through a view or a method:
  `d = u['g']; d += 1`, `u['g'].fill(3)`, `out=u['g']`, and a helper or loop that writes data. The
  data of that field is then not translated. These used to be dropped with `complete=True`.
- `cn.from_dedalus`: `if rank_threshold > 1:` was taken as an MPI guard because of its text, and its
  body was run.
- `cn.from_dedalus` raised `KeyError`, `TypeError`, `ValueError`, `RecursionError` or a private
  exception on valid scripts (`3 // 2` in data, `u['g'][0] = 16`, a dropped equation, a helper in
  data). Each is now an unsupported line, or an `UnsupportedError` that names the line. An f-string
  equation is translated with the script's numbers.
- `cn.from_dedalus`: `tr.steps()` is the first stop limit reached, as in Dedalus. With
  `stop_sim_time = 1`, `dt = 1/8` and `stop_iteration = 16`, the translation ran 16 steps to t = 2
  with `complete=True`. A time loop is read only as `while solver.proceed:`. Another condition
  (`solver.proceed and solver.iteration < 8`) is unsupported, because `solver.run(n)` would ignore
  it. `stop_wall_time` is approximated: the run is assumed to end on another limit first.
- `cn.from_dedalus`: field data written after the time loop or the solve is unsupported. It used to
  be replayed into the initial state.

### Changed: verification and statistics

- `cn.uncertainty` accepts three or more resolutions and tests the convergence law in N. Each
  three consecutive values give a geometric rate (q_inf + C e^-aN) and an algebraic order
  (q_inf + C N^-p). Three resolutions fit either law: the larger estimate is given and the study
  is flagged, so `trusted` now needs four. With four or more, a law whose rate drops by more than
  `LAW_TOL` = 10 % between triples is rejected; the report names the law it kept
  (`rep.spatial.law`) and prints both estimates. A refinement that leaves the value unchanged next
  to one that changes it (a parity step: odd and even N give the same result for an even
  solution) is flagged. On 0.3.0 such studies were trusted with errors 1.3 to 1400 times too small.
- `cn.time_average`: tau is the larger of Sokal's window sum and Geyer's initial positive sequence;
  the standard error is the largest of the autocorrelation, 20-batch-means, batch-means
  extrapolated and low-frequency periodogram estimates (new fields `acf_stderr`,
  `extrapolated_stderr`, `spectral_stderr`). A positive autocorrelation longer than one batch is
  flagged. A slow component carrying 15 % of the variance gave trusted intervals that covered the
  mean 64 % of the time on 0.3.0; the measured coverage is now 93.5-97.7 % in 11 settings.
- `verify()`'s "spectral tail" measures every piece of a CompoundChebyshev unknown and every Fourier
  line of the group. It measured the last piece of the last line only, so a mode whose first piece
  was unresolved (eigenvalue 2-5 % off) passed. Its text says the tail is necessary, not sufficient.

### Fixed: found in the review of this release

- `pencil_spectrum` reported the moduli of its ambiguous roots in the unit of the normalised
  pencil, off by max|J| / max|M|.
- The primitive-period check of collocation orbits divided by the largest state value: one lap of
  a limit cycle far from the origin of the state read as eight laps.
- The tolerances table listed a constant of a module that the published package does not contain.
- With a stiff decoupled mode (rate 1e8), events were placed where their factor entered the
  rounding band of the eigenvalues, not at its zero: a branch point at p = 0 at p = -6.7e-7 and a
  Hopf point at -3.3e-7, with a bracket of 1e-11 of the step; at rate 1e10, 100 times further. The
  zero of the factor is now located by following that factor; `explain()` says so.
- The corrector of `continue_equilibria` used one scale for all equations, so a stiff decoupled
  equation loosened the others by its rate: a fold was placed at p = -6.3e-6 for 0 beside a mode
  of rate 1e8. The residual is now relative equation by equation.

### Known limitations

- Two crossings of one test factor within one continuation step (a factor that changes sign and
  changes back) are not seen; the crossing count compares the ends of the step.
- `critical()` scans 8 interior points of the bracket: two neutral points closer than the scan
  spacing are not listed.
- The correctors of `continue_codim2` and `continue_orbits` and the stop test of
  `ParametricEVP.track` are absolute.
- `poincare_section` detects a pair of crossings within one step from a parabola through the last
  three steps: a pair in the first step is not seen, and a pair is a prediction until confirmed.
- `EmbeddedError` measures the whole state, tau variables included, on polar, sphere and
  distributed solvers, as in 0.3.0.
- The primitive-period check of the ECS orbit finders divides by the norm of the state: a large
  mean state can hide a difference.
- `continue_orbits` continued into the end of a cycle family at a Hopf point can turn back there
  and report a fold of cycles at that point.
- Collocation multipliers are checked together (the Liouville defect), not one by one.
- Every checkpoint written before 0.3.1 warns on load.
- An eigenvalue problem whose decoupled parts differ in time scale by 1e12 (two diffusion
  equations at rates 1 and 1e12 in one pencil) loses modes of the fast part to the infinite
  ones without a warning; at 1e9 every mode is found.
- Orr-Sommerfeld written in primitive variables with a dimensional velocity scale U0 <= 1e-3
  returns a spurious unstable mode (c = 0.60 + 4.44i at N = 64, residual 7e-16) as the least
  stable one; 0.3.0 did the same. `drift=` (a second resolution) removes it: use it when the
  equations carry dimensional coefficients.
- `cn.uncertainty`: a clean study whose spatial errors change sign while they shrink (the heat
  equation of the guide at N = 8 to 20) is flagged and not trusted; its error is then the larger
  of the last two differences, which can be well above the true error.
- Contour counts are sampled tests, not proofs; a cluster of four eigenvalues at 1e-7 from an edge
  is refused.

## [0.3.0] - 2026-11-01

A release for agents and the Studio. The new `python -m conatus mcp` serves documentation, runs and records to MCP clients, read-only by default; the Studio pass adds a run log, Compare tables and a sign-in page. The deprecations announced for 0.3 now raise. No numerical result changes.

### Added

- Studio: run names and parameters on gallery cards, with the reason when a run failed and any
  non-finite value. The gallery uses more columns on a wide screen.
- Studio: a **Log** sheet: status changes, commands, checkpoints, warnings and errors with their times.
- Studio: Controls shows each command as sending, pending, done or failed, with the reason. New run
  events `checkpoint_failed` and `fork_failed`; `checkpoint_written` and `fork_written` carry `seq`.
- Studio: axis labels on plots, with units from `meta={"units": {...}}`; a legend in Compare.
- Studio Compare: a table of the parameters that differ, and each run's last value, minimum, maximum
  and record count.
- `packaging/acceptance/studio_truth.sh`: browser checks of the installed Studio against each run's
  stored data, including reload, stop and a lost connection on runs that are running.

### Changed

- The sign-in page of `hub serve --local` asks for the token only and says why a sign-in failed. It
  follows the system's light or dark theme. An empty form no longer counts as a failed attempt.
- Compare lists runs in name order, independent of the clicks, and refreshes while a selected run is
  live. It selects up to six runs, as the page always did.
- The agent API and the Studio report a paused run that has gone silent for 30 s as `stale`. A paused
  run now sends a status every 10 s. A run of an earlier version paused for more than 30 s reads `stale`.

### Fixed

- An exact steady base could read as not steady, from rounding of the base at a wall: plane Poiseuille at about half of the resolutions from 16 to 128. It was a false `BaseStateWarning` in 0.2 and would have been a refusal in 0.3. A base that really is not steady is still refused.
- A failure while writing the initial row of an analysis file ended a watched run as `finished`. It now ends as `failed`, with the reason.
- A hub reading a run slower than the run writes called the run `stale`. It keeps saying `running` while records arrive, and the page and the agent API say how far behind the view is. The local hub reads up to 8 MB/s, and one fast run no longer holds back the others.
- One run file with a line nested too deeply stopped the whole list of runs of the agent channel. That line is now counted as malformed.
- Whole numbers with more digits than the display precision were rounded and looked exact: iteration
  12345 showed as 12350. Counts now show every digit.
- A run killed while paused stayed `paused` for ever.
- The last statistic and frame of a run could be older than its final time. `sim.unwatch()` now
  records the final state, except after a failure.
- After the connection to the Studio dropped, the state and values on screen still looked current. A
  banner now gives their time, states read `last known: ...`, and commands are disabled with the reason.
- A statistic with only non-finite values said "No data yet", and one with a single point too.
- A non-finite simulated time showed as `t = –`; it is now shown as it is (`t = nan`).
- Compare did not update a curve while its run was live.
- A malformed escape in a `/run/` address left a blank page.
- Bidirectional control characters in a run name could reverse the text around it. They now show as `�`.
- The access log of the hub included query strings, so a token pasted into a URL could reach a log.
- A failed checkpoint or fork was visible only in the log; a request without `checkpoint_dir` gave no
  answer in Controls.
- Compare was not reachable from the header at phone width.
- `python -m conatus mcp` (extra `conatus[mcp]`, experimental): an MCP server on stdin and stdout over the
  agent channel and the run registry. Read-only by default. `--allow <command>` adds one write tool and states
  what it permits. No tool runs a script, submits a job or calls `reproduce()`. Run and record text is
  marked as data. Rate limited. Guide page `mcp`.
- `llms.txt` and `docs-bundle.json` (every documentation page as JSON, includes expanded) at the root of
  the site, generated from the pages at site build. `/AGENTS.md` is served there too.
- Recipes (guide page `recipes`): common tasks mapped to the shortest correct code. A test runs each one
  and checks its value against a closed form or a printed value.
- Stable error codes: every typed error has `error_code` (`CN150`), and `ConatusError.as_dict()` returns the
  refusal and its fix as data. `agent check` reports the code. Guide page `error_codes`.

### Changed: new refusals (the deprecations announced for 0.3)
Each former use below now raises, and the message says what to write. None of them changes a result that was
computed: a script that ran without these warnings runs the same.
- Renamed arguments: every former name listed under the releases 0.1 to 0.2 (`maxit=`, `nsteps=`, `k=` for a
  count, `X0=`, `xatol=`, `tolerance=` of `NewtonSolver`, ...) raises `OptionError` naming the new one.
- `conatus.expert.<name>`, for a name the expert layer no longer lists, raises `AttributeError` naming its module.
- `ContinuationSettings` and `KrylovContinuationSettings` take keywords only. `TaylorCouette.radius_ratio` is gone: read `.eta`.
- `m.eigenvalue(name)` needs `growth=`. It was a `DefaultChoiceWarning`.
- `eigenvalues()` on a model with several groups needs the group (`k=`, or `m=` with `kz=` or `ell=`). It was a `GroupWarning`.
- A linearization about a base state above `BASE_RESIDUAL_TOL` raises `OptionError` unless declared with
  `base_residual="accept"`. It was a `BaseStateWarning`.
- `equilibrium_eigenvalues` and `floquet_multipliers` need `arnoldi_tol=`.
- `eigenvalues(k=<integer>)` as a count, and `n_modes=` with a dense method, raise `OptionError`.
- The classes `BaseStateWarning` and `GroupWarning` stay importable and are no longer emitted.

### Changed: new refusals and warnings
- The spool transport refuses more than 60 commands a minute per spool (code 429). Answers of a refused
  command also hold `error_code`.

### Known limitations: open wrong results in the numerics
Each item below was reproduced on this release with a small script and a known answer. None is new in 0.3.0 except where stated. Until they are fixed, check results in these situations by another route.

Bifurcation events and continuation
- **Two crossings in one step are lost.** A double eigenvalue, or two crossings closer than a continuation step, gives no event for branch points, Hopf, period doubling, branch points of cycles and Neimark-Sacker. The unstable count jumps (from 0 to 2 or 4) with no event and no warning.
- **Regression in 0.2.4: an event can be placed at the wrong parameter when another mode is slow or neutral.** Take a branch point at p = 0 with a decoupled mode of rate -1e-12: the event is reported converged at p = 0.099 (it was right in 0.2.3). `crossing_tol` is applied to the smallest factor rather than to the factor that changed sign, unlike what `explain()` prints. The same happens when all rates are below about 1e-11 (p = 0.199 where the crossing is at 0). With two or more spectators the event can vanish, and an exactly neutral spectator can raise `LinAlgError`.
- **Slow Hopf points.** With every rate scaled by 1e-12, a Hopf point at p = 0 is reported converged at p = 0.038. Scaled by 1e12, the event says it did not converge.
- **"Relative" `tolerance` of the corrector and of `find_equilibrium` acts as an absolute one.** On x' = e(p - x²) with `tolerance=1e-10`, the branch is off by 9e-3 at e = 1e-8, and points still say converged. On a slow equilibrium problem (rate 1e-10) the seed is returned after 0 iterations as the solution.
- **`NewtonKrylovHookstep(scale=...)` can report a zero residual at the wrong point.** With a residual scale of 1e-200 the seed is returned with residual 0, at distance 1 from the root.
- **`branch_switch` calls a transcritical point a pitchfork** when the quadratic coefficient is small (1e-9); `normal_form` gives the right kind.
- **`continue_orbits(remesh_every=...)`** can continue from a remeshed point that no longer solves the problem (field error 0.4, residual 5), and the point says converged.
- **`ginzburg_landau`** with a finite-difference step `h` larger than the distance to a second mode's crossing gives a wrong `D` (0.405 for 4 at a gap of 4e-5, `h=0.1`). A smaller `h` gives the right value.
- **`critical()` with a growth rate that changes sign three times in the bracket** returns one of the neutral points without saying it is not the first (3 where the first is 1).

Stability and Floquet
- **Hill `leading` is only the leading exponent near the targets.** With a target at 0 and a true exponent of 19, it returns 4; with a target of -9 and a true exponent of 0.5, it returns -2.5, which reads as stable. There is no warning. `n_modes` can return fewer modes than asked. Compare with the monodromy.
- **Hill with slow rates.** With exponents of ±1e-9 and a tolerance of 1e-12, it returns one exponent where there are two, and the unstable one is missing in about half of the calls. The result varies between calls.
- **The mean is dropped from three ECS stability paths without checking that it is conserved.** `equilibrium_eigenvalues`, `floquet_multipliers` and `ecs_system(odd=False)` on an equation with a reaction term report a top value of -0.5 (multiplier 0.61) where the truth is +0.5 (1.65). `explain()` calls the mean conserved.
- **`symmetry_breaking_check`** can say there is no symmetry-breaking instability when there is one: on a problem with a true rate of 1 it reports 0 (and -2 where the rate is -1).

Dedalus translation (`cn.from_dedalus`)
- **`complete=True` with a wrong initial state.** Aliases and in-place changes are lost or misapplied: `d=u['g']; d+=1` gives 1 for 2, `u['g'].fill(3)` is dropped, and `v['g']=u['g']; u['g']+=1` changes `v` too.
- **A branch on a name such as `rank_threshold` is taken as if true.** `if rank_threshold > 1:` runs its body with `rank_threshold = 0`, with `complete=True`.
- **`ivp_solver()` on an incomplete translation gives no warning.** Only `complete` and `explain()` say so: initial data set in a loop or by `exec` come out as 0.
- **Crashes on valid scripts.** `u['g']-np.mean(u['g'])` raises `RecursionError` with `complete=True`. Others raise `KeyError`, `ValueError`, or an error about a non-square system where an equation was dropped.

Run records, cache and restart
- **The cache ignores what a callback did.** `run(callback=..., record=...)` changes the state, and `run(cache=True)` without the callback returns the changed state (4 for 1).
- **The cache loses masks.** A cached `MaskedArray` comes back plain with a different mean (50.5 for 1).
- **Structured arrays with object fields are hashed by pointer,** so a changed value can return the old result.
- **`subprocess` is not in the scan for hidden state,** so a cached call that reads one returns the old value.
- **`restart` accepts a changed function.** If `m.function` closes over a changed value, the restart does not report the change.
- **`save_field`** on datetime, string or object arrays records the run as completed and fails on load with `IndexError`. It removes masks.
- **A cache hit differs from the computed return in type details:** a 0-d array becomes a scalar, read-only becomes writable, Fortran order becomes C, and dict order is sorted. Values are the same.

Inputs and errors
- **`sim.initial` reads a masked entry as data,** without a warning. Object, structured and datetime arrays raise bare NumPy errors.
- **Bare errors:** `continue_equilibria(direction=<array>)`, a mode switch in `critical`, and NaN overlaps in `floquet_multipliers` at the zero state.

Notebook display
- **The HTML table of `cn.runs.find()` does not escape `state` and `status` of a stored record.** Display only registries you trust.

## [0.2.4] - 2026-10-31

A correction release, from an external review of 0.2.3. Several results can differ from 0.2.3; they are listed here.

### Security
- HDF5 loaders refuse datasets stored in other files (external storage, virtual datasets), as they
  already refused links, before any payload read. This covers checkpoints, `cn.io.read`, analysis
  files and the HDF5 data of run records. A virtual dataset you made yourself is refused too.

### Changed: results that can differ
- `generalized_eigenvalues` and everything built on it (`continue_equilibria`, codimension-2
  continuation, normal forms, manifolds, amplitude equations) keep every finite root when M is
  nonsingular. Stiff systems gain large roots and can gain unstable counts. A root at rounding level of
  a singular M is still removed; `continue_equilibria` counts it in `data['ambiguous']` and warns.
- Period-doubling, Neimark-Sacker, branch-point and zero-Hopf events are located and judged by the
  distance of their own critical multiplier or eigenvalue. Locations change in systems with several
  noncritical modes, and an event can now report not converged where a product used to pass. Pairs
  with sum 0 or product 1 that are not conjugate are no longer reported as Hopf or Neimark-Sacker.
- `normal_form(kind="zero")`: the kind no longer depends on parameter units. "transcritical" needs
  its own conditions. The new kind "unresolved" (with `degenerate` True) replaces the former answer
  when `parameter` is missing or the parameter does not unfold the point. A fold with a2 = 0 and a
  pitchfork with mu = 0 are flagged degenerate. A Hopf normal form at a real pair is refused.
- `record()` stores `growth_max` by the declared growth convention, plus `growth_convention`.
- Function cache keys and records distinguish list and tuple, NumPy and Python scalars, int, float and
  bool, bytes and dict order. Calls cached by earlier versions are computed again. Cached results are
  not reused across this change.

### Changed: new refusals and warnings
- `find_travelling_wave`, `find_relative_periodic_orbit`, `find_relative_equilibrium_dae` and
  `ShootingRPO` refuse, with `SymmetryError`, equations that do not commute with the translation they
  assume. The DAE finder and `AffineSteadyProblem` refuse time-dependent right-hand sides.
- `ir_system` refuses any parameter-dependent mass above rounding, however small, and refuses evaluation
  beyond 1e15 times the reference value of a left-hand-side parameter.
- `reproduce`: `code_identical` also covers helpers, closures and globals, and is None when they cannot
  be compared. `require_same_code=True` raises in both cases. A decorated-call record from before 0.2.4
  that holds a list is refused.
- `m.solve` and `m.simulate` warn (`UnderResolvedWarning`) when a callable given field disagrees with the
  interpolant of its grid values off the grid. Coordinates written inside an equation's text are not probed.
- `m.solve` and `m.simulate` call a callable given up to five more times per direction, off the grid. The
  computed values do not change. The global random states are restored. A callable that holds a random
  generator, is not repeatable or takes over one second per evaluation is not checked, and a solve's
  `explain()` names it. A callable that counts its own calls sees the extra ones.
- A closure or global holding a tuple or NumPy scalar changes the computation identity, so a checkpoint
  or HDF5 append from an earlier version that holds one reports an identity difference.

## [0.2.3] - 2026-10-31

A correction release. It adds a resolution statement to boundary-value solves, fixes the security
items listed below, and fixes the Studio gallery. Some calls now warn or refuse, listed under Changed.

### Security

- `to_script()`: a Dedalus file name with quotes and a newline could put code into the generated program.
  It is now escaped, and only the template's imports are generated.
- `?format=png` on a frame is limited to 2^24 values, checked before anything is allocated, and runs off
  the hub's event loop. A small planted frame could exhaust memory and stall the hub.
- `HubClient` refuses a redirect to another origin. It used to send the bearer token to the new address.
- Control files, relay reads and atomic record writes do not follow planted links.
- Recorded command lines also hide `--pass`, `--pwd`, `--key`, `--bearer`, `--signature`, `TOKEN=value`,
  a value that starts with a dash, and URL passwords and secret query values.
- Checkpoint discovery reads `.npz` shapes from headers, so a small file declaring gigabytes no longer
  allocates them. HDF5 checkpoints holding a link to other data are skipped.
- The native core refuses an `ldab` above the range of `int`, is safe when an RHS callback calls
  `set_rhs(None)` on itself, and is built with a stack protector and full RELRO. FORTIFY is on, and it rewrites no call in this code.
- Added `SECURITY.md`. A run registry carries code: treat one you receive as you would a script.
- Hub: an HTTP connection idle for 300 s is closed, and a throttled address writes one audit line per 15 minutes.
  `[::1]evil.com` is no longer read as loopback.

### Changed

Behaviour changes:

- `m.solve()` and other boundary-value solves warn with `UnderResolvedWarning` when an unknown's relative
  spectral tail exceeds `SOLVE_TAIL_TOL = 1e-4` (8 or more mode numbers), and `explain()` prints the
  tail. They used to say nothing. Nothing else changes: the values and `N` are as before. A mapped domain
  or a compound, Hermite or Laguerre direction is not judged, and `explain()` says so. The right-hand side of a
  Cartesian linear solve is read as well, with `SOLVE_DATA_TAIL_TOL = 1e-2`. This fixes the limitation
  listed under 0.2.2. A solution with real content in the last 10 % of its modes is warned even if it is
  exact there, such as a polynomial of degree `N - 1`.
- A coefficient that is exactly zero, or terms that cancel, now lower the order that boundary conditions
  are counted against. `nu*dz(dz(u)) - u = 1` with `nu = 0` and two wall conditions raises
  `BoundaryConditionError`. It used to return a wrong answer with residual 0. This also applies to
  evolution and eigenvalue models: Euler written as `nu*lap(u)` with `nu = 0` and no-slip or free-slip
  conditions on Chebyshev walls is refused. A zero number or a given callable that is zero on the grid
  counts as a zero coefficient, also under a derivative.
- A SymPy string given as a base flow or coefficient (`parallel_shear_flow`, `conatus.sensitivity`) raises
  `InputTypeError`, because SymPy evaluates a string as Python. Pass an expression, a number or a callable.
- `conatus[studio]` needs `tornado>=6.6`.
- `hub serve --agent-scope` defaults to `read`, and an agent or user is limited to 60 commands a minute on
  the API (429 above).
- `?format=png` scales a frame by its longest side, not its width, to reach 256 px.

### Fixed

- One NaN in a run's watch metadata emptied the Studio gallery for every run. Non-finite values are now
  stored and sent as the strings `nan`, `inf` and `-inf`, and displayed as such. The hub also reads them
  from older files.
- One malformed status record made `/api/v1/runs` and `/board` answer 500 for all runs. A run whose
  records cannot be read is now listed as `unreadable`.
- The hub's limit of 200 runs is stated in the gallery, and a deep link to a dropped run says so.
  `hub serve --max-runs` raises it, and the hub logs the first time it drops a run.
- `0**-1` in an equation raises a typed error instead of `ZeroDivisionError`.

### Known limitations

- An order drop that shows only across a first-order system, or a point `nu = 0` of a `parametric` pencil, is
  not refused. The resolution statement reads the solution and the data, and passes a small unresolved
  layer beside a much larger smooth part. Compare two values of `N`.
- A malformed checkpoint can still cost time before it is refused. Read files from people you trust.
- Recorded command lines keep short options such as `-p` and code records keep the diff of tracked
  files, so a secret passed or committed that way stays in the record.
- The hub's content security policy allows any WebSocket address, and it accepts HTTP/1.0 requests without
  a `Host` header. The hosted mode, which is not part of the public release, trusts proxy headers on its port.

## [0.2.2] - 2026-10-30

A correction release from an external review of 0.2.1. Upgrading is recommended: several paths returned
wrong values without an error, listed first under Fixed. Some calls that used to return a value now
refuse, listed under Changed.

### Security

- Behaviour change: reproducing a decorated call now needs `fn=` or `trust_record=True`, and only trust
  records you made. `run.reproduce()` used to import and call the function a run record names. A
  registry you unpack or copy from someone else belongs to your account, so the ownership check did
  not protect you: such a record could run code of its author's choosing when you called
  `reproduce()` without `fn=`. Loading and searching a registry never ran code. The ownership and mode
  checks still apply under `trust_record=True`. `reproduce()` in 0.2.1 and earlier is affected:
  upgrade, and until then pass `fn=` for any record you did not make.

### Fixed

Wrong results returned without an error:

- `FlowMap.vjp_physical` returns the Hermitian adjoint on complex states. It returned a bilinear
  transpose, which could reverse the sign of a gradient. Real states are unchanged.
- Integrals along a nonperiodic axis were wrong in the batched and fused right-hand sides and in their
  tangent, for Chebyshev, Jacobi and ultraspherical bases.
- A multistep restart reused its history after an operator had changed. A checkpoint now records the
  operators: an allowed change discards the history with a warning and the declared start-up runs from
  the state. Reordered equations with history are refused unless `allow=("equations",)` is passed.
- `conj` of a native complex unknown is kept; it was dropped.
- `normal_form` no longer changes its decision when an equation is multiplied by a constant.
- The SPOD interval `confidence(alpha)` was reported for cases it does not cover. See Changed.
- Standalone particles check the final position against the walls, and the first adaptive step
  respects the bounds on `dt`.
- The vector potential and the dye use the wavenumbers of the first derivative at Nyquist; a mode with
  only Nyquist wavenumbers, which no grid curl produces, is refused.
- Dye variance is centred before squaring, so it no longer loses a small variance at a large offset.
- The first output of an integer value no longer fixes an integer dataset; a complex value after a real
  one no longer fails. Integer tasks stay integer.
- Optimized DMD returned NaN modes when the clock origin was far from the data.
- POD and EDMD of integer snapshots wrapped in their Gram products.
- `rbf` used an algebraic square for complex states and dropped the imaginary part of complex centers.
- Hopf events no longer depend on stable spectator modes, in `PseudoArclength` and
  `continue_equilibria`.
- `cos_mode_observable` keeps the imaginary part of a complex vector; `discrete_shift` is a first-order
  derivative for a nonlinear factory; Poincare cutoffs apply to the crossing time, and refined
  crossings stay in their segment.
- A parametric derivative no longer loses an order-one entry when its small coefficient is pruned.
- Newton keeps a declared complex unknown complex on every basis.
- `validity_radius` scans radii before it bisects, because the defect need not be monotone. The answer
  is a sampled one and the docstring says so.
- Subspace invariance is measured as the residual in the range of `M Q`.
- A scalar neutral mode no longer returns a NaN residual.

Refused or flagged with a clear message:

- Singular pencils (`solve_dense`, descriptors), a degenerate cubic coefficient, non-finite eigenvalue
  callbacks and Poincare sections, Lyapunov vectors beyond a projected dimension, an antilinear
  right-hand side with `f_transpose="dense"`, products of different base-flow harmonics in
  `periodic_operator` and `hill_from_plan`, and Newton on overflowed data.
- `DataInnerProduct.gram` refuses non-finite and non-Hermitian matrices, also at extreme scales.
- `uniform_dt` refuses infinite times and an overflowing step.
- Restart and append guards compare `time_parameter`. `latest` skips an incomplete checkpoint with a
  warning, and a load validates names and shapes before it changes the solver.
- `xarray` export keeps user names; a colliding coordinate or coefficient array gets a free name, listed
  in the Dataset attributes. XDMF comments and dataset references are valid XML.
- Strict replay compares the source before the call and refuses a change; otherwise it warns and
  records `code_identical=False`. Differences of booleans and large integers are exact.
- A cached call that reads a file, the environment or an unseeded generator through an alias no longer
  gets a content identity.

### Changed

- `SPOD.confidence(alpha)` holds for one entry and non-overlapping blocks and refuses other cases.
  `confidence(alpha, approximate=True)` returns the same formula with a stated, measured coverage.
- `spod(onesided=True)` refuses a Gram matrix with an imaginary part.
- Optimized DMD with `times` not starting at 0: the amplitudes hold at the first time
  (`DMD.time_origin`), and `reconstruct` takes times on the clock of the data.
- `edmd(dt=...)` needs a finite `dt > 0` or `None`, as `dmd` does. `spod` and `welch_blocks` check `dt`
  and the window.
- `cn.uncertainty` flags spatial differences of opposite sign, so such a study is no longer `trusted`.
- `count(control=(box, n))` counts no pole in the control box; `(box, n, poles)` declares them.

### Documentation

- The Studio guide starts the server first and then a run long enough to be seen live. It no longer
  promises a registry view in the local hub.
- The published pages now match the source pages for the nonmodal mathematics, Floquet and install
  pages. `docs/site/build.sh --setup` works on the public tree.
- The pipe-flow API states the tabulated frequencies and the sign of the eigenvalue of `exp(s t)`.
- Corrections to the Kelvin-Helmholtz caption, the growth-rate rule (alpha Im c, for alpha > 0), the
  energy slope, the weighted adjoint and tutorial 8, which now minimises over k.
- Plots stay readable in the dark theme; duplicate page ids are removed.

### Known limitations

- A small residual does not show that a linear boundary-value solution is resolved. With an
  under-resolved boundary layer (`nu = 1e-10`, `N = 32`, `nu*dz(dz(u)) - u = 1`, `u = 0` at both walls)
  `solve()` returns values down to -1.995, where the solution lies in [-1, 0], with residual 7e-18 and no
  warning. It also accepts `nu = 0` with two wall conditions. Check by raising `N`.
- Contour counts are sampled tests, not proofs. `validity_radius` is sampled as well.
- `SPOD.confidence(approximate=True)` is a pointwise approximation for many blocks and separated eigenvalues.
- The dependency tracking of cached calls is name-based for a reader reached through an object method
  (`Path.read_text` on a variable).
- `solve_dense` removes a root at the scale of the noise of `M` and reports it in `infinite_ambiguous`,
  because such a pencil cannot be told apart from a noise row in double precision.

## [0.2.1] - 2026-10-24

A correction release for the local Studio. Upgrading is recommended for anyone who uses it: in
0.2.0 the Studio app installed from the wheel showed a blank page. The solver library is unchanged
apart from how a watched run reports its end.

### Fixed

- Studio: the web app of the installed package showed a blank page. The release build changed the
  app's JavaScript after it was built, and the result did not parse. The app is now shipped as
  built, and every release is checked by signing in to the Studio of the installed wheel in a
  headless browser.
- Studio: the app's files have a new name in each release. Browsers keep these files for a year,
  so a 0.2.0 page would otherwise have kept the broken file after the upgrade.
- Studio: a watched run that raises (a blow-up stopped by the finite-state check, an error in a
  callback, an interrupt) is reported as failed, with the exception type and message, in the app
  and to `python -m conatus studio`. It was reported as finished.
- Studio: a run stopped from the Studio is shown as stopped in the gallery, the run header and the
  Board, as the agent interface already reported it. The app showed it as finished. The app now
  shows the six states of the agent interface (running, paused, stale, finished, failed, stopped).
- Studio: "Confirm stop" and "Confirm fork" go back to "Stop" and "Fork" after 5 seconds. A later
  click no longer sends the command.
- `python -m conatus studio status <run>` with no `--hub`, `--spool`, `$CN_STUDIO_URL` or
  configuration file now says that no source is configured, instead of an empty list of known runs.

### Documentation

- Studio guide: a fixed state directory is given before the subcommand,
  `python -m conatus.studio.hub --state ./hub_state serve --local ...`; the guide showed it after
  `serve`, which the command refuses.

## [0.2.0] - 2026-10-24

This release adds a set of published studies reproduced by public scripts and corrects the findings
of an external review of 0.1.2. Each fix has a test against an independent reference value.
Upgrading is recommended: some results of 0.1.2 were wrong (see Correctness). Results that can
differ from 0.1.2: invariant solutions with a conserved mean, flow maps after a change of time step,
the finite/infinite split of dense QZ under a rescaled equation, spectral POD confidence intervals
at zero and Nyquist frequency, certified Floquet roots, cached calls of functions that draw random
numbers, angles between complex covariant Lyapunov vectors, and contour counts of a function with
poles near the boundary.

### Added

- Published studies reproduced, in `examples/published/`: the Orr–Sommerfeld spectrum of plane
  Poiseuille flow (Orszag 1971, 32 eigenvalues and the critical point), linearised pipe flow from
  Re = 10² to 10⁷ (Meseguer & Trefethen 2003, Table 1, 17 eigenvalues), the marginal curves of
  Rayleigh–Bénard onset for three pairs of walls (Rayleigh 1916, Chandrasekhar 1961) and the
  equilibria and travelling waves of Kuramoto–Sivashinsky at L = 22 (Cvitanović, Davidchack &
  Siminos 2010). Each script prints, for every published value, the computed value, the gap and
  whether it is within the rounding of the printed digits; `examples/published/run.sh <case>`
  records the output with the script hash, the version and the machine. The site has a page that
  draws the published values over the computed ones, and Validation rows link to the script that
  prints them.
- `EVPResult.infinite_ambiguous`: the moduli of the eigenvalue pairs removed as infinite on
  numerical rank alone.
- `SPOD.dof()` (degrees of freedom per frequency) and `SPOD.real_data`.
- `FlowMap.dt`: the time step a flow map was built with.

### Security

- Studio hub sessions carry a second secret next to the cookie: a session key that the app keeps in
  the storage of its own origin and sends with every data request, command and WebSocket. A cookie
  replayed by another service on the same host name, without the key, is refused (401). Bearer
  tokens of agents are unchanged.

### Correctness

- Invariant solutions (`find_equilibrium`, `find_travelling_wave`, `find_relative_periodic_orbit`)
  keep the mean of the initial guess; it was reset to 0 (1 + cos x came back as cos x). A result
  whose full equations, frozen mean included, miss the tolerance is refused
  (`NewtonNotConverged`); `u_t = 1` returned an "equilibrium". The orbit Newton uses the
  derivative of the discrete map for its period column, so it converges at its full rate.
- `FlowMap` keeps the time step it was built with; after `solver.set_dt`, calling the map ran at
  the new step while `trajectory` and `jvp` kept the old one. Repeated orbit residuals no longer
  depend on the period evaluated before.
- Dense QZ: the finite/infinite split no longer depends on the scale of each equation. A pair
  removed only because `M` is numerically singular is listed with its modulus in
  `EVPResult.infinite_ambiguous` and in the log.
- `SPOD.confidence`: N_b degrees of freedom at f = 0 and Nyquist of real data (2 N_b elsewhere);
  the nominal 95 % intervals covered 83 % there.
- `CertifiedRoot.certify` requires a finite root that matches the finest resolution of its study;
  changing the root or its evidence afterwards withdraws the certification.
- Run cache: a function that reads a global random generator, the clock or an unseeded
  `default_rng()` is never served from the cache (it was, after reseeding). A generator built from
  a seed argument, or a module-level value named like one (`seed = 7`), keeps the cache key.
- `clv_subspace_angles` and `LyapunovResult.pair_angle` use the Hermitian product for complex
  vectors.
- Eigenvalue results report a failure to identify the tau variables in `spurious_note` /
  `filter_note` instead of treating it as "no tau".
- `cn.contour.count` for a function `T(z)` that may have poles: a zero just inside an edge and a
  pole just outside it (1e-3 apart) were counted 0 instead of 1. The walk now refines where
  `log det T` bends, and when a zero or a pole lies closer to the boundary than 1e-3 of the
  perimeter the count warns (`CorrectnessWarning`, also in `CountResult.near_edge`) and suggests
  moving or shrinking the box.
- The Studio example's kinetic energy is ½∫|u|² (it was half of that).

### Documentation

- The methods pages state the derivative each method uses and the hypotheses of each result: the
  tangent of a Runge–Kutta stage sums over the earlier stages, the phase residual of
  pseudo-arclength continuation carries the weight W of its bordered row, DMD modes are not
  orthogonal in general, the growth rate of a mode with phase speed c is α Im c, and the
  conventions of the energy-gain slope, the Floquet fundamental matrix, the real and complex
  adjoints and the covariance of Lyapunov vectors. Each identity is checked by a test.
- References shown by the site, the docs, the docstrings and the examples are checked against
  Crossref or arXiv; one reference that does not exist was removed, twenty were corrected, and a
  wrong equation number fixed.
- Guides, tutorials and the site describe what the code does, without comparison with other codes.
  A gallery picture reports only what its own run measured; the install page and the docs build
  their tables of releases and optional extras from one source. Docstrings of the public API carry
  no internal identifiers.

### Changed

- The package follows one import rule between its layers (base, IR, reference, discretisation,
  execution, methods, model, user). Six large modules were split; their former import paths still
  work.
- The warnings that 0.1 announced as errors "in v0.2" (`BaseStateWarning`, `GroupWarning`,
  `DefaultChoiceWarning`, `arnoldi_tol`, the `k=`/`n_modes` names and the other renamed arguments)
  stay warnings in 0.2.0 and become errors in 0.3. The messages and the guide say so.
- The status table of the documentation lists the local Studio server
  (`python -m conatus.studio.hub serve --local`) as shipped; serving the hub beyond 127.0.0.1 and a
  relay to a remote hub are not supported in this release.

### Known limitations

- A contour count for a function `T(z)` with poles is a test on samples, not a proof: a zero and
  a pole on opposite sides of an edge whose bend is hidden by a stronger smooth variation of
  `det T` can still cancel.
- The GPU paths were not run again on GPU hardware for this release; the GPU statements of the
  documentation refer to the last release that ran them (0.1.x).
- Unchanged from 0.1.2: the dense QZ limitation on pencils with a singular `M` and finite
  eigenvalues above about 1e12 times the scale of the pencil.

## [0.1.2] - 2026-10-21

A correction release for the findings of an external review of 0.1.1 and of a review of its
documentation. Each fix has a test against an independent reference value. Upgrading is
recommended: some results of 0.1.1 were wrong (see Correctness). Results that can differ from
0.1.1: large finite eigenvalues of dense QZ, parametric pencils with small parameter terms,
contour results with close roots, `critical(over=)` and the Hopf curves of `continue_codim2`.

### Security

- Local Studio: the session cookie is `cn_session_<port>` with `--local` and `__Host-cn_session`
  over HTTPS, and each session is bound to the `Host` it was opened at. The cookie was valid when
  replayed from any port of 127.0.0.1. On plain HTTP, another service on the same host name and
  port can still read it; the Studio guide says so.
- Telemetry spools, Studio audit logs and token files are created 0600 in 0700 directories,
  whatever the umask; they took the umask's mode. Run records and outputs keep the umask's mode.
- `hub serve --local --state hub_state` uses the directory given; the explicit spelling of the
  default was replaced by a temporary directory.

### Correctness

- Dense QZ (`solve_dense`, `m.eigenvalues(method="dense")`): with a nonsingular `M` every
  eigenvalue is finite and returned; `L = -diag(1, 1e13)`, `M = I` lost 1e13 as infinite. The
  rank of `M` is measured on `M` as given, so a row of rounding noise where `M` has a zero row
  does not make `M` look nonsingular (its infinite eigenvalue was returned as a finite value near
  1e17). The log states the rank and names the pairs it cannot classify.
- Parametric pencils (`m.parametric`): a coefficient entry is discarded only at rounding level
  for that entry; a whole matrix 1e-14 times the pencil's largest entry was deleted as
  "identically zero" (eigenvalue 1e-14 r read 0 at r = 1e14). An evaluation where the discarded
  entries could matter is refused.
- `continue_codim2(kind="hopf")` stops at the Bogdanov–Takens point (κ = ω² = 0) and keeps only
  points whose Jacobian has the pair ±iω; it continued into real-saddle points. Tutorial 10, its
  figure and its checks are corrected.
- `cn.contour.beyn`: close distinct roots (0.2 and 0.2000001) are returned separately, each
  counted on its own square; they were one root "of multiplicity 2" at their mean.
  `multiplicity` is the number of eigenvalues in a square of half-side `enclosure` (new field)
  around each value.
- `cn.contour.beyn(counted=...)` refuses a count of another operator (it evaluates `det T` again
  at points the count recorded); it accepted any count of the same box.
- `cn.contour.count` is described as a test on samples of the boundary. For a function `T(z)`
  with poles, a zero and a pole on opposite sides of the boundary, closer to it than a step, are
  not seen; `count_method`, `explain()` and the new `CountResult.scope` and
  `poles_by_construction` say so. The contour results no longer use the word "certified".
- `BeynResult.residual_definition` states the scale of the residuals; the guide's formula for a
  function `T(z)` was not the one computed.
- `critical(over=)` computes the neutral value at `over_points` points of the interval (default
  9) and refines every local minimum of that scan; one bounded Brent search could return a higher
  local minimum as the critical value. The log lists the minima found, and a point where the
  pencil is refused is logged as unchecked.
- The run cache refuses a function whose code reads a value chosen at run time (`getattr`,
  `vars`, `os.environ`, `open`, `np.load`, ...); such a read kept the cache key, and a changed
  configuration returned the old value.

### Checks that reported success without measuring it

- `verify()` measures the right and left residuals of the vectors the mode holds when it is
  called; it printed the residual stored by `track()`, so a mode whose vector had been changed
  still passed. A zero vector, or a vector of the wrong size, is not a pass. A point where the
  parametric pencil is refused is reported as a failed check instead of an exception.
- `resolution_report` is `ok` only when every variable of the plan was measured; an empty or
  partial state is reported as not measured (`complete`, `unmeasured`). An array of the wrong
  shape is refused with the expected shape instead of an `IndexError`.
- `python -m conatus agent check` checks the argument values of `Simulation.run` and
  `IVPSolver.run` at the stop (`run(steps=-1)` was reported ok); the new `validated` field says
  whether the values of the stopped call were checked.
- The acceptance scripts shipped with the package check the mathematical requirement of each
  case, and their runner counts a script that crashes or prints no result as a failure.
- `uncertainty(...).explain()` prints tuple resolutions such as `N=[(8, 8), (12, 12), (16, 16)]`
  (it raised `TypeError`).

### Documentation and website

- The home page and the README start with one complete calculation, the critical Reynolds number
  of plane Poiseuille flow, shown with its recorded output. The site and the documentation share
  one navigation and one getting-started route.
- The code shown on the guide and tutorial pages runs when copied in order, and the outputs shown
  are what it prints; a test runs every page.
- Tutorial figures redrawn: tables where a plot carried little information, captions computed
  from the plotted data, values below the axis floor drawn as upper limits.
- Wording: claims are stated with their scope and threshold, without slogans; the time-stepper
  orders are given per scheme; the pages no longer compare Conatus with other codes.
- The Validation page lists published values and closed forms; the values are labelled as
  reported by the author, since their run records are not public.
- Pages no longer cite examples or test files that the package does not ship; the deprecation
  versions and the release status are read from the package.
- `SHA256SUMS` lists bare file names, so `sha256sum -c SHA256SUMS` works in the directory that
  holds the downloaded wheels.

### Known limitations

- Unchanged from 0.1.1 (see below).
- A contour count for a user function `T(z)` with poles is a test on samples, not a proof.
- Local Studio over plain HTTP: another service on the same host name and port can replay the
  session cookie.
- Dense QZ: a pencil whose `M` is singular and which also has finite eigenvalues larger than
  about 1e12 times the scale of the pencil can have pairs that cannot be classified; they are
  kept as finite and named in the log.

## [0.1.1] - 2026-10-20

A correction release: every finding of an external review of 0.1.0, and of our own audits of
security, input validation, shared state, invariance and assurances (checks that
reported success without measuring it), is fixed, each with a test. Upgrading is
recommended: some results of 0.1.0 were wrong (see Correctness). Changes that can alter a result
you computed with 0.1.0: the default dealiasing grid of some models, complex fields, the modes
kept by the eigenvalue filter, and the random draws of Lyapunov spectra (all below).

### Added

- **Conatus Studio, local**: `python -m conatus studio` serves live runs, telemetry and controls on
  your machine (`pip install "conatus[studio]"`; on a cluster, a batch job and an ssh tunnel). It
  is experimental (see below); a hosted hub is not part of this release.
- **An interface for AI agents**: `python -m conatus agent` (`info`, `explain <name>`,
  `check <script.py>`), with `AGENTS.md` at the root of the repository.
- **Eigenvalues in a region of the complex plane**:
  `m.eigenvalues(N, ..., region=cn.box(re=(a, b), im=(c, d)))` returns every eigenvalue of the
  discretised problem in the box, with `res.count` certified by the argument principle (computed
  from the sparse LU, never the determinant itself) and the eigenvalues from Beyn's
  contour-integral method, each validated by its residual. `cn.contour.count` and
  `cn.contour.beyn` do the same for a pencil, a Floquet-Hill operator or a function `z -> T(z)`
  (nonlinear eigenproblems).
- **Experimental features are marked**: `cn.errors.ExperimentalWarning`, once per process, on the
  first use of a feature that is shipped and tested but not promised (the Studio,
  a spherical shell larger than 64 × 48 × 48, `ShootingRPO`, `PipeTravellingWave`); the guide
  page "Experimental features" lists them.
- One-line `repr` of simulations, solvers and `NewtonKrylovHookstep`; the under-resolved warning
  of an eigenvalue states the accuracy to expect (about sqrt(tail) relative, an order of
  magnitude, not a bound).

### Deprecated

- `conatus.expert` exports only the names the guide documents. Any other name written as
  `conatus.expert.<name>` still works, with a `DeprecationWarning` naming the module to import it
  from, and stops working in 0.3. The Studio protocol moved to `conatus.telemetry`, the BibTeX
  strings to `conatus.methods.BIBTEX`.
- The `__all__` of the public modules lists documented names only; the other names stay
  importable at the same path.

### Security

- `run.reproduce()` of a decorated call no longer imports and calls the `module:function` named by
  a run record that another account can write (the record, its run directory or `runs/` not owned
  by you, or writable by group or others): a typed `OptionError` names the two ways out (`fn=`,
  `chmod go-w`). New run directories are created without group/other write whatever the umask, so
  your own records are never refused; a deliberately group-writable shared registry needs `fn=`.
- `from_dedalus` refuses private and dunder names of `dedalus.public` (`d3.__dict__`, `d3.tr`,
  `d3.__reduce_ex__`) and attributes of the distributor outside a whitelist: they handed the
  script the translator's own interpreter.
- Run records redact the value of credential-like command-line options (`--token X`,
  `--api-key=X`) in `invocation.argv`.
- File names in the run registry (`Registry.run_dir`, `Run.file_path`, `save_file`) cannot leave
  the run directory; a forged inline array in a record (shape not matching its values, too long,
  negative dimension, non-numeric dtype) is refused; temporary `.npz` names are random
  (`mkstemp`); the adjoint journal refuses file names that are not its own generation files.

### Correctness (wrong results now fixed)

Simulation and models:
- A field declared complex is solved in a complex system (its imaginary part was dropped).
- The default dealiasing factor counts spatially varying given fields as factors of a product
  (`U*u*u` is cubic: factor 2, not 3/2), and a function of given fields alone (`exp(G)`, `1/G`) as
  one factor (`exp(G)*u**3`: 5/2); `explain()` states the condition (fields truncated at N modes)
  instead of a universal "exact (alias-free)". **This changes the default grid** of a model whose
  equations multiply given fields with a total degree of 3 or more (printed by `explain()`); pass
  `dealias=3/2` to keep the 0.1.0 grid.
- `plan.solve(data)` with new data for a coefficient of the operator (`q` in `q*u = f`) rebuilds
  the operator instead of changing only the right-hand side, and the residual is that of the
  updated problem (mapped, Cartesian, polar and spherical plans). Data are compared by value (an
  array changed in place is new data); the last rebuilt plan is reused when the same coefficient
  is passed again.
- Integrals on a sine/cosine axis (`walls(a, b, basis="sincos")`) are over the physical interval
  [a, b], exact for both parities, in `evaluate()`, the dye diagnostics and equations (they were
  over the doubled period).
- `EmbeddedError(adapt=True)` rejects a step whose error estimate exceeds `tol` and retries it with
  a smaller `dt` (the step used to be kept, only the next `dt` changed); `ConvergenceError` when
  `tol` cannot be met at `dt_min`.
- SBDF3 and SBDF4 with the default `startup="lower_order"` converge at order 2, and now say so:
  `solver.effective_order` and `explain()` give the effective order,
  `scheme_description(name, effective=)` gives the formal and the effective order;
  `startup="rk443"` keeps the nominal order.
- A failing model declaration (`equations`, `at`, `given`, `dye`, `define`, `function`,
  `eigenvalue`) leaves the model unchanged, so the corrected call works.
- User functions (`m.function`) work on the sphere; tensor boundary conditions keep their rows
  whatever their scale.
- A user function name belongs to its model: another model, or a re-run notebook cell, can declare
  its own `g`.
- No false "under-resolved" warning for a field exactly represented on very few modes.
- `sim.particles`: splitting a run into several `run()` calls no longer lowers the order.
- Ensembles stop exactly at `max_steps`; counts, indices and labels are never truncated;
  `Ensemble.states()` and velocity snapshots are copies.
- Checks that reported success without having measured it now say what they found: NaN or
  infinite data make `resolution_report` and `estimate_modes` say "non-finite" (an all-NaN field
  was "all resolved") and give a NaN or infinite CFL; `verify()` measures the tail of every
  component of a vector unknown and fails a tail it could not measure; `critical(over=)` says
  when the minimum sits at an end of `over`; `time_average` flags an unreliable batch-means error;
  NaN residuals are kept, never shown as small.

Analysis:
- Floquet–Hill operators: a singular intermediate block no longer gives NaN (a pivoted banded LU
  takes over), and `solve` checks its backward error.
- Generalized eigenvalue filtering is invariant under a scaling of the equations.
- `uncertainty()`: the spatial error uses the actual resolution increments; `trusted` requires
  `scheme_order` and a consistent refinement.
- `max_growth()` compares the ends of the interval; a `CertifiedRoot` is never certified when
  unconverged.
- POD reports the fraction of the total energy; the low-level optimal response is the propagated
  state.
- Continuation of boundary-value problems converges at the fold of a uniform state (the residual
  scale includes the parameter terms).
- `from_dedalus`: `**options` in calls are expanded, a problem's own `namespace={...}` resolves its
  equations, NumPy keywords in initial data are kept, and `complete` is true only without
  unsupported or approximated lines. `DedalusTranslation.to_script()` writes a runnable program (it
  replays the translation and runs it).

Results that changed silently with unchecked inputs (now refused with a typed error naming the fix):
- `ncc_cutoff=nan` reduced every non-constant coefficient to its mean; `P.least_stable(re=...)` on
  a pencil in `Re` used the declared Re; `time_parameter=` naming no parameter froze the forcing;
  the CFL step of a 1D scalar velocity was computed from its first grid value; a complex `M` in
  `generalized_eigenvalues` was cast to float; switches given as text were truthy
  (`complex="no"` was True); 2D or complex series in `cn.time_average` were flattened or cast;
  decreasing snapshot times gave a negative `dt`; `Decimal` parameter values compiled as complex;
  a shift-invert `n_modes` above the pencil size was clipped.
- `plan.params` writes are checked, and a change after the group matrices were assembled is
  refused (the cached groups kept the old value).
- A model that declares `t` itself and uses it in a time-dependent model gets a
  `DefaultChoiceWarning` (its `sin(t)` is constant).

State shared between calls:
- A solver keeps at most `FACTOR_CACHE_SIZE` (16) factorizations, least recently used dropped
  first: an adaptive step (`EmbeddedError(adapt=True)`) or a search over the period kept one more
  set per step until memory ran out (CPU Cartesian, polar, spherical and batched solvers).
- Package sources (or the compiled core) changed after `import conatus` are declared by
  `provenance.code_state()` (`changed_since_import`, not reproducible, "restart the interpreter"),
  and such a run is never a cache source or a cache hit: the hashes named the files on disk, not
  the code that ran. The change is judged by the content of the modules the process imported
  (sha256 recorded at import), not by modification times: an immediate edit or a deleted module is
  seen, a `touch` or a checkout back to the same text is not a change.
- `diagnostics.Grid.weights()` and `cell_volumes()`, `sim.coordinate("theta")` on the sphere,
  `sim.coeffs()` on a mapped domain, `EVPMode.grid/coeffs/coordinate` and
  `PipeTravellingWave.phi` return the caller's own arrays (an in-place edit changed later
  integrals, coordinates or the simulation's state); the sphere's cached grid and the cached Jacobi
  operators are read-only.
- `sim.flowmap(T)(X0)` leaves the simulation where it was (state, time, iteration, multistep
  history); it used to move it to the map's end point.
- A user pointwise function redeclared with another `value_at_zero` no longer overwrites the value
  of the first declaration; user pointwise functions nothing uses any more are released (a cell
  run again with a new lambda kept every earlier closure alive).
- The parallel group assembly (`CONATUS_BUILD_WORKERS`) no longer goes through a module global (two
  concurrent builds could exchange their groups).

Equivalent computations give the same answer:
- `solver.effective_order` and `explain()` include the boundary-data convention:
  RK222/RK443/RKSMR/CNAB2/CNLF2 with time-dependent wall data under `bc_time="step"` are first
  order, RK443 under `"stage"` second order (they said "global order 3"); the mapped-box stepper
  states its order (SBDF3/SBDF4 and RK443 with moving walls: 2).
- The spurious-mode drift test is relative to the eigenvalue, floored at a fraction of the
  spectrum's median, instead of max(|sigma|, 1): the modes kept no longer depend on the unit of
  the eigenvalue.
- Dense eigenvalue solves equilibrate the rows of the pencil: an equation multiplied by a constant
  no longer loses digits (Orr-Sommerfeld times 1e-8 lost every mode).
- The rank check of a system equilibrates rows and columns: a well-posed equation written times
  1e8 is no longer refused as singular.
- Newton (boundary-value problems) and its continuation measure the relative residual of each
  row in its own unit: an equation multiplied by a constant converges as the original.
- Lyapunov spectra draw each trajectory's tangent vectors from the seed and its start: a
  trajectory's exponents no longer depend on its place in the batch (random draws differ from
  0.1.0).

Low-level solvers (`conatus.runtime`):
- `BorderedBandedBatch` takes its dtype from every matrix, not the first.
- `ImexIntegrator` (SBDF) no longer mixes the history of a previous run into a new one: `run`
  continues from the returned (x, t) or refuses; new `reset()`. A callback that refers to its
  integrator is collected by the garbage collector (it leaked).

Identity of a computation (cache, checkpoints, provenance, run registry, HDF5):
- The cache key, checkpoint restart, checkpoint directory guard, provenance record and HDF5 append
  share one identity of the computation, which includes the data of every given field by content
  and user functions by their code: two forcings no longer share a cache key or restart into each
  other; `allow=("f",)` names a deliberate change of a given field.
- The provenance record includes `time_parameter`, `bc_time`, `f_backend`, complexify/decouple and
  pivoting. `reproduce()` compares bits (dtype, sign of zero) and the whole end state (history and
  clock), and keeps positional-only arguments. A record written by 0.1.0 lacks these keys:
  `reproduce()` names them in an `IdentityWarning` and still compares the end state bit for bit.
- Cache of decorated functions: closure values and the globals read are part of the key, with the
  attributes read from a user module or a user class; the user's own decorators under `@track` are
  called (they were skipped) and keyed. A cache hit returns the recorded types, and its series are
  readable from the new run.
- Simulation cache: the `series` functions and `series_every` are part of the key (a hit with other
  series returned the source run's).
- Run registry: series are streamed to disk during the run; `close(timeout=)` is one deadline; a
  malformed `run.json` no longer breaks `find()`.

### Refusals (silent before, loud now)

- Complex coefficients or initial data on fields declared real: `DtypeError` (they were cast).
- About 40 public entry points refuse NaN, infinity, text, flags, wrong shapes and unknown
  names or keywords with a `conatus.errors` class (each a subclass of the built-in type raised
  before); 0-d arrays, `Decimal`/`Fraction` values and 0/1 switches are accepted.
- `sim.save("x.hdf")` (or `.nc`, ...) is refused instead of writing a NumPy file `x.hdf.npz`; a
  Revolve budget of `checkpoints=0` is refused (it was the schedule of 1 and stored a state); the
  polar and spherical solvers check `time_parameter=` and `reduced=` like the Cartesian one;
  `eigenvalues(method=...)` and the shift-invert target are checked before anything is assembled;
  `optimal_gain` checks its arguments before building the operator.
- `m.params |= {...}` with NaN or undeclared names; an unknown axis in `dealias={...}`;
  `dealias=nan` or `inf`; non-finite scalar initial data; repeated macro arguments; keyword-only
  data functions; complex or non-finite initial data, and `dt=inf`, on a mapped domain.
- `EmbeddedError`: `tol`, `dt_min` and `dt_max` are validated first.
- The integral of a sine series inside an equation.
- `sim.dye()` checks what it can compute before creating its file (refused on curvilinear
  geometries); `sim.cfl()` and `CFL` state their Cartesian contract and refuse curvilinear
  coordinates.
- `output(..., mode="a")` refuses to append another computation (other parameters, data,
  tasks...).
- Checkpoints: a refused write is refused again on retry; foreign files in a checkpoint chain
  directory are refused before anything is deleted; `cn.io.latest` ignores files that are not
  Conatus checkpoints.
- Cache of decorated functions: a value without a content hash, or a container that contains
  itself, disables the cache for that call, with a warning.
- Run registry: a bad gzip `level` is refused at the call.
- `from_dedalus`: a time loop that changes the simulation is reported unsupported;
  `to_script()` refuses untranslated lines.
- `normal_form` refuses a point that is not an equilibrium; DMD refuses zero or non-finite data
  early.
- Low-level solvers: complex data is refused, never cut to its real part, by real factors and by a
  real `ImexIntegrator` (matrices, `x0`, `F(x, t)`); a right-hand side of the wrong shape is refused
  instead of reshaped; a matrix with NaN or Inf is refused (it reported a condition number of 0).
- C++ core: every LAPACK return code is checked, and array sizes are checked for overflow.

### Documentation and website

- A ten-minute getting-started page (one equation, one plot, one physical number, four guided
  changes); the website shows the same page as the documentation.
- Claims corrected: run recording and the resolution check are on request; a table says which GPU
  paths have run on GPU hardware; the licences of the bundled GCC runtimes are stated exactly;
  digits are given as absolute and relative differences; the spin convention of tutorial 8; stale
  limits removed.
- Tutorial 11 no longer touches the working directory; the `tutorials` extra includes xarray.
- Tutorial outputs and figures re-executed with this release.
- Every gallery script asserts its published value; the user API page lists every public name.
- Install commands pinned to the release and copyable; films can be paused; the home-page
  animation is labelled as a browser illustration; search links open real sections and say when
  results are capped.
- The acceptance scripts of the review ship in `acceptance/findings/`: run them against an
  installed wheel with `python acceptance/findings/run_all.py --installed`.

### Known limitations

- Unchanged from 0.1.0: the CPU path is a NumPy reference implementation (slower than established
  CPU codes on large grids); the GPU path and the CUDA 12 wheel are in beta (the wheel needs a
  driver supporting CUDA 12.9); one CPU process or one GPU per simulation; set `OMP_NUM_THREADS`
  as `python -m conatus doctor` advises; the 0.1 API may still change, through a
  `DeprecationWarning`.
- SBDF3 and SBDF4 reach their nominal order only with `startup="rk443"`.
- Time-dependent wall data: RK222, RK443, RKSMR, CNAB2 and CNLF2 are first order under
  `bc_time="step"`; RK443 is second order under `bc_time="stage"` (`solver.effective_order`
  says which).
- `sim.cfl()`, `CFL` and `sim.dye()` are Cartesian only.
- Records written by 0.1.0 are reproduced with a warning: the keys 0.1.0 did not record are not
  compared.

## [0.1.0] - 2026-10-12

First public release. Linux x86-64, CPython 3.11–3.13. BSD-3-Clause.

### What ships

- **Models written as on paper**: `cn.Model` on boxes, channels, disks, annuli, pipes, spheres,
  balls and spherical shells; unknowns, parameters and equations as text; boundary conditions by
  boundary name; every decision (bases, boundary-condition placement, gauge, implicit/explicit
  split, dealiasing) printed by `explain()`.
- **Simulation**: IMEX time steppers (SBDF1–4, Crank–Nicolson family, RK222, RK443) on the CPU,
  and on one NVIDIA GPU (beta, `backend="cuda"`); checks for non-finite states, spectral tails
  and aliased initial data while stepping; self-describing HDF5 outputs and checkpoints.
- **Linear stability**: eigenvalues with residuals and resolution drift, adjoint modes,
  critical parameters (`critical`, `least_stable`), non-modal growth of steady flows.
- **Floquet–Hill** analysis of time-periodic linear systems, with a residual for every exponent.
- **Invariant solutions and continuation**: Newton–Krylov with hookstep, equilibria, travelling
  waves, periodic orbits of one-dimensional models, pseudo-arclength continuation, bifurcation
  detection and branch switching.
- **Dynamics and data**: Lyapunov spectra and covariant Lyapunov vectors, tracers and dye, DMD and
  SPOD.
- **Run registry** (`cn.runs`): record, query and compare runs.
- Documentation: tutorials, user guide, API reference and the mathematics of each method.

### Install

`pip install conatus` (CPU wheel from PyPI, compiled core included). The CUDA 12 wheel (beta,
version `0.1.0+cu12`) is attached to the GitHub release only; install that file with the `[gpu]`
extra (CuPy). From source: `pip install .` with LAPACK/BLAS available.

### Known limitations

- The CPU path is a NumPy reference implementation: slower than established CPU codes on large
  grids. Speed comes from the GPU path, which is in beta (tested on NVIDIA A100 and L40S; the CUDA
  wheel needs a driver supporting CUDA 12.9).
- One CPU process or one GPU per simulation: no multi-GPU or MPI execution.
- NumPy, SciPy and the core each load OpenBLAS: set `OMP_NUM_THREADS` (about half the CPUs) to
  avoid oversubscription; `python -m conatus doctor` prints the value to set.
- The 0.1 API may still change; changes go through a `DeprecationWarning`.

Features under development are listed on the website's
[Coming next](https://rubendahan.github.io/conatus/coming-next/) page.
