# Eigenvalues and stability

Normal modes of a linear problem, each with its backward residual, and the tests that flag or remove spurious modes.

A linear model with an eigenvalue, or the linearization of a nonlinear model about a base
state, is discretised into the generalized eigenvalue problem

$$ (L + \sigma M)\,x = 0 $$

for each wavenumber. All finite eigenvalues are computed (dense QZ) unless you ask for a few near
a target (shift-invert Arnoldi). Infinite eigenvalues (rows of boundary conditions) are counted
and removed. The dense solver classifies an eigenvalue as infinite when $|\beta|$ is small
relative to $|\alpha|$ in its QZ pair $(\alpha, \beta)$; the threshold is printed by
`res.explain(full=True)`. Each finite mode reports its relative backward residual
$\|(L+\sigma M)x\| / ((\|L\| + |\sigma|\,\|M\|)\,\|x\|)$.

## An eigenvalue problem written as on paper

The Orr–Sommerfeld equation for plane Poiseuille flow: the eigenvalue `c` is declared, the base
flow `U(y)` is a given field, the conditions are named by boundary.

```{literalinclude} _check.py
:language: python
:start-after: "[eig-model]"
:end-before: "[/eig-model]"
:dedent: 4
```

## Solving, with a drift test

```{literalinclude} _check.py
:language: python
:start-after: "[eig-solve]"
:end-before: "[/eig-solve]"
:dedent: 4
```

Spectral tau methods can produce spurious finite eigenvalues. `drift=96` recomputes the spectrum
at a second resolution and keeps only the modes found again within `drift_tol`. A removed mode is
not converged by this test; it is not necessarily spurious, since an under-resolved physical mode
also moves between the two resolutions. The filter, and
how many modes it removed, appear in `res.explain()`. Without `drift=`, all finite modes are
returned, and `res.explain()` and the
one-line `repr(res)` say so once ("no spurious-mode filter: tau modes may appear").

A cheaper test runs on every result, with or without `drift=`: the **spectral tail** of each
eigenvector. A spurious tau mode, or a mode the resolution does not hold, has its energy in the
last coefficients of the wall-normal axis (for Orr–Sommerfeld at $N = 64$: a relative tail energy
of 0.96–1.0 for the tau modes $c \approx 0.017 + 1470i$ that Chebyshev lifts give, $10^{-17}$ for the
least stable physical mode; the native layer no longer creates these two, see {doc}`../taus`). On a disk, annulus, cylinder, shell or ball the lines are radial, one per component (and per
degree $l$ on a sphere); in a spherical group that holds several degrees (a coefficient depending on
$\theta$, such as the Coriolis term) the lines along $l$ are measured too. There the first coefficient
of a line, when it is the constant function along it, is left out of the energy it is divided by, so a
large mean does not hide the tail. A mode whose tail energy in the last 10 % of the coefficients
(`cn.tolerances.SPURIOUS_TAIL_FRACTION` $= 0.1$; an unknown whose energy is below
`cn.tolerances.SPURIOUS_SIGNIFICANT` $= 10^{-12}$ of the most excited one holds round-off and is not
judged) exceeds `cn.tolerances.SPURIOUS_TAIL_TOL` ($10^{-3}$, declared) is *flagged*: it stays in `res.values` and
`res.mode(i)`, is listed by `res.explain()` with its tail, its indices are `res.flagged`, and
`res.order()` ranks it after the modes that pass, so `res.order()[0]` is the least stable mode
that passes. `critical` and `least_stable` select only modes that pass. The flag keeps the mode in
the result; `drift=` is the filter that removes modes. `spurious="none"` turns the flag off, and
the result says so.

A mode can pass the flag and still be under-resolved: for Orr–Sommerfeld at $Re = 10^4$ and
$N = 24$ the least stable mode that passes is $c = 0.580 + 0.024i$ (the converged value is
$0.2375 + 0.0037i$), with a tail of $3.7\times10^{-4}$ and a residual of $10^{-16}$. So the mode a
result **selects** (`res.order()[0]`, `P.least_stable(...)`, the mode of `critical(...)`) is
held to a second, stricter declared level, `cn.tolerances.UNRESOLVED_TAIL_TOL` ($10^{-10}$; measured:
the tail is $10^{-8}$ at $N = 32$ with $c$ off by $4\times10^{-5}$, $10^{-12}$ at $N = 48$ with
$9\times10^{-8}$). Without `drift=`, a selected mode above it gets the sentence "selected mode
under-resolved: ... use drift= or a larger N" in `res.unresolved_note`, in `repr(res)` and
`res.explain()`, with the size of its last coefficients: the tail is an energy, so they are about
$\sqrt{\text{tail}}$ of the mode. That is no estimate of the error of the eigenvalue. Here the error is
smaller ($4\times10^{-5}$ for $10^{-4}$ at $N = 32$); in plane Couette flow at $Re = 300$, $N = 16$, it is
35 times larger ($3.5\times10^{-2}$ for $10^{-3}$). The drift test measures it. One
`cn.errors.ResolutionWarning` is raised too; `res.unresolved` lists every passing mode
above the level. These modes stay in the result, in the same order. With `drift=` this
sentence is not given; another one is, when the finer mode is above the level too (below). `critical()` without a drift pencil prints the tail of the critical mode
and warns when it is above the level (the case above gives $Re_c = 5037.6$ instead of $5772.2$).

The tail is not compared with the size of the eigenvalue. Near a neutral state the relative error can therefore
reach 1 % without a warning: clamped convection at $Ra = 1708$, $k = 3$, on an interval in two or three pieces of
10 modes each, gives $s = -0.02397$ and $-0.02405$ for $-0.02426$ (1.2 and 0.8 % off, that is 1.5e-5 and 1.1e-5 of
the diffusive rate $\pi^2 + k^2$), with tails of 3e-13 and 3e-12. Use `drift=` for the growth rate of a nearly neutral mode.

The drift test itself is checked before any solve: `drift` must be finer than `N` (equal keeps every
mode, coarser removes resolved ones), `drift_tol` must lie in $(0, 10^{-2}]$
(`cn.tolerances.DRIFT_TOL_MAX`: above it most modes find a neighbour and nothing is filtered), and a
drift test that removes every mode raises `ResolutionError` instead of returning an empty result.
On a wall (Chebyshev or Legendre) axis `drift` must be at least `N + 2`: `N + 1` changes the
resolution of one parity class only, and is refused. Eigenvalues much smaller than their
neighbours are compared with a floor taken from the eight nearest eigenvalues; a selected mode
below that floor is not tested, and the result says so. A mode removed by the drift test that
grows faster than the returned one is reported in `res.set_aside_note` with a warning. So is a resolved
mode of the finer grid that grows faster and that no kept mode reproduces.

`P.least_stable(...)` and `critical()` say the same: the leading mode may be the one the grid does not
resolve. For Rayleigh-Bénard convection at $Ra = 10^7$, $k = 3.1$, the mode kept at $N = 16$ (`drift=24`)
grows at 525.8, the leading one at 2151.4. The warning names the faster mode, its growth and why it was set
aside. Raise $N$ by half at least and compare: a wrong value often repeats at $N + 2$. When the mode
kept decays and another one grows, `critical()` sets `verified` to `False`, or, when it finds no neutral
value, refuses with "the sign of the growth is not established". A mode set aside that is more than
100 times larger than every kept eigenvalue is often a tau mode, but not always: convection beside a slowly
diffusing scalar has fast modes of its own. It is counted in the note without a warning only when almost all its
energy sits in the last coefficients, or when it grows with $N$ as a tau mode does: like $N^4$ for diffusion and
for the fourth-order streamfunction and Orr-Sommerfeld equations, while a mode of the problem converges. With
`drift=` the two grids show it. Without `drift=`, and only when a far mode is in doubt, the problem is solved once
more with $2N/3$ coefficients across the walls. On clamped convection at $N = 24$ this takes
`P.least_stable(...)` from 0.013 to 0.024 s, and `critical()`, which does it for each spectrum, from 0.20 to
0.54 s; at $N = 48$ and 64 the time of `critical()` is unchanged. Otherwise the warning names the mode. A value
to which the matrices have no eigenvalue nearer than 0.8 of its size is an infinite eigenvalue that rounding made
finite: it is not compared. When several modes with the same growth share one eigenvector, rounding splits them,
and the warning names those that come out slightly faster, even if the value returned is right. `P.least_stable(...)` without `drift=` warns when rounding
can change the eigenvalue it returns by more than 1 %.

On a mapped domain (`cn.MappedBox`) the same tests read the coefficients along the mapped axis. The resolution
along the periodic axes is not judged: compare two sizes of them yourself.

The drift test is relative to the eigenvalue itself: a kept mode moved by at most `drift_tol` times
$|\sigma|$. When $\sigma$ carries a large constant ($\sigma = -A + \mu$ from a term $-A u$), the
relative error of $\mu$ can be larger than `drift_tol`, by the factor $|\sigma| / |\mu|$: for
$u'' - A u = \sigma u$ with $A = 10^4$ and $N = 16$, a kept mode is right to $3\times10^{-7}$ of
$\sigma$ and to $3.5\times10^{-5}$ of $\mu$. (When the constant dominates the whole spectrum, it is
recognised and left out of the size.)

An eigenvalue found again is not always the same mode: an unresolved mode of one unknown can fall on
the eigenvalue of another. So the kept modes are paired one to one with the finer eigenvalues, within
10 times `drift_tol`. Where there are more modes than eigenvalues, one of them is wrong: they stay in
the result, marked in `res.drift_unconfirmed` (the eigenvectors tell which one when they can), and
`res.drift_note` says so with a warning. Three cases are not seen: a wrong mode less than 10 `drift_tol`
from an eigenvalue of its own or of a third mode; a wrong mode alone on a finer eigenvalue whose own mode
the coarse grid does not have (one mode, one eigenvalue; its spectral tail is usually flagged); and any
with `method="shift-invert"` or `region=`, which do not return every finer eigenvalue (`res.explain()`
says that the count was skipped).

A selected mode whose eigenfunction is resolved at neither resolution gets a sentence in
`res.unresolved_note` and a warning, although it was found again: its eigenvalue may be right, or a
point of a continuous spectrum (in inviscid plane Couette flow these repeat when the two grids share a
node).

The selected mode is also judged on its variation alone: a wall layer of amplitude $10^{-8}$ beside a
constant has a negligible share of the energy, and may be unresolved while the eigenvalue is exact.
`res.unresolved_note` then names the unknown.

`res.values` is in the order of the solver and holds the flagged modes: read the least stable mode as
`res.values[res.order()[0]]`, not as `res.values.real.max()`. In a fourth-order form with a
second-order operator under `dt` (streamfunction, $\partial_t \nabla^2\psi - \nu\nabla^4\psi$, with
$\psi = \partial_y \psi = 0$ at the walls) taus lifted into Chebyshev modes, as `lift(tau, basis, -k)` writes
them, add two modes that grow like $\nu N^4$: +650 at $N = 32$ and +76000 at $N = 96$ for plane Poiseuille flow
at $Re = 1000$, which is stable. They are flagged, ranked last and named by `res.explain()`; `drift=` removes
them. The native layer lifts these taus with `lam=2` and has no such modes ({doc}`../taus`).

Two identical calls return the same bits, with `method="shift-invert"` too: the start vector of the
Arnoldi method is fixed. Its modes are sorted by distance to `target`, and at equal distance the
larger imaginary part comes first.

Without `drift=`, the dense solve also estimates the condition number of the least stable mode;
when it leaves fewer than six correct digits, `res.accuracy_note` says so with a warning. Data
given as a function (a base flow, a coefficient) is sampled off the grid as well: a coefficient
narrower than the grid is reported in `res.unresolved_note`. A base state that varies along a
periodic direction is refused; on a box, also when it varies only between the grid points.

`res.order()` ranks the modes from the least stable by the growth convention of the eigenvalue
(here the phase speed `c`, declared `m.eigenvalue("c", growth="imag")`: the mode $e^{i\alpha(x-ct)}$ grows as
$e^{\alpha\operatorname{Im}(c)\,t}$, so the sign of $\operatorname{Im} c$ decides for $\alpha > 0$), and
`res.explain()` prints them in that order with the rule it used; `res.order("real")` and `res.order("imag")` sort by a part.

## Eigenfunctions on the grid

```{literalinclude} _check.py
:language: python
:start-after: "[eig-mode]"
:end-before: "[/eig-mode]"
:dedent: 4
```

`res.mode(i)` unpacks eigenvector `i` into the named unknowns on the physical (non-dealiased) grid,
tau variables (the fields lifted by a `lift(...)` term) left out: `mode["v"]` (complex values; a vector unknown has its components first),
`mode.coeffs("v")`, `mode.coordinate("y")`, and `mode.at("v", y=points)` for the value of the
expansion at any point (the walls included). An eigenvector is defined up to a complex factor; the
declared normalisation (`mode.explain()`) makes the first non-zero unknown have $\max|q| = 1$, real
and positive where $|q|$ is largest, the other unknowns scaled by the same factor; an unknown whose
largest coefficient is below $10^{-10}$ of the eigenvector's counts as zero, so that round-off is
not scaled to 1. The maximum is that of the expansion over the domain, found between the grid
points (Newton on $|q|^2$ from the largest grid values, walls included), so the grid values
themselves stay at or below 1 and two resolutions or two codes give the same mode to the accuracy
of the eigenvector (before 0.5.2 the grid maximum was used: the same converged mode at $N$ and
$N + 1$ differed by its sampling error, $5.3 \times 10^{-3}$ at $N = 24$ for the first mode of
$s\,T = T''$, $T(\pm 1) = 0$). When $|q|$ has several maxima of equal height (to $10^{-6}$
relative: an odd mode, or $\cos(3\pi z/2)$), the phase is set at the one of smallest coordinate
(first axis first), so the sign does not depend on rounding. Along a periodic coordinate where
$|q|$ does not vary (a single travelling wave $e^{\pm i k x}$, on a complex or a real Fourier axis)
the phase is set at the start of the period, at the maximum over the other coordinates, and
$\max|q| = 1$ holds there to $10^{-6}$. These rules hold for up to 16 maxima of equal height and
for eigenvectors accurate to better than $10^{-6}$. On a basis without an exact
point evaluation the grid maximum is kept, and `mode.explain()` says so. The same works on
`lin.eigenvalues(...)` (unknown names, not the perturbation variables) and on the expert
`conatus.expert.eigenvalues(plan, ...)` of a Cartesian plan.

## What a result holds

Everything `res.explain()` prints is also an attribute, for a script or a notebook:

```python
import conatus as cn

m = cn.problems.native.orr_sommerfeld(Re=1e4, alpha=1.0, flow="poiseuille")
res = m.eigenvalues(N=64, drift=96, drift_tol=1e-6)
print(res.label, "|", res.method)         # the group solved, and how (dense QZ here)
print(len(res), "modes kept;", res.n_infinite, "infinite eigenvalues (M singular on tau rows)")
print(res.infinite_ambiguous)             # moduli of removed pairs not proved infinite: [inf inf inf inf] here
print(res.values_ambiguous)               # kept modes that could be infinite (None: every kept mode is settled)
print(res.growth_rule())                  # how order() ranks the modes, in words
print(res.growth_note)                    # where that rule comes from (the declared growth=)
print(res.filter_note)                    # the spurious-mode filter that ran (drift here)
print(res.drift[:3])                      # drift ratio of each kept mode
print(res.drift_floored[:3])              # kept only because of the floor near 0 (GL3 rule above)
print(res.drift_unconfirmed.any(), res.drift_note)  # more modes than finer eigenvalues at one place; none here
print(res.drift_tails[:3])                # spectral tail of the finer mode each one was matched with
print(res.set_aside[:3], res.set_aside_note)  # removed by the drift test; a note if one grows faster
print(res.unit)                           # eigenvalue unit of the balanced pencil QZ solved
print(res.vectors.shape, res.left)        # right eigenvectors; left ones with left=True
print(res.context is not None)            # what res.mode(i) needs to unpack a vector

raw = m.eigenvalues(N=64)                 # no drift test: the spectral-tail flag only
print(raw.spurious_note)                  # the flag that ran, in words
print(raw.flagged, raw.spurious.sum())    # indices flagged (kept, ranked last), boolean flag
print(raw.tails[:3])                      # relative tail energy of each mode
print(raw.unresolved, raw.unresolved_note)   # passing modes with a large tail; a note if selected
print(raw.accuracy_note)                  # ill-conditioned least stable mode; empty here
```

## Which eigenvalues are infinite, and what "ambiguous" means

A constraint has no time derivative: its rows of the mass matrix $M$ are zero, and it makes infinite
eigenvalues. Those of incompressibility and of boundary conditions follow from the structure of the
equations and are removed. (When the time derivative acts through an operator, as in the Orr-Sommerfeld
equation or a streamfunction form, those of the wall conditions are removed too, but stay listed in
`infinite_ambiguous`, as `inf`.) An eigenvalue is called ambiguous when double precision cannot tell
whether it is finite; a count of unstable modes beside it is given as a range (`unstable_range`
on the points of a continuation, with `unstable = None`). Three cases do that:

- **A very small mass.** A row of $M$ at $10^{-13}$ of the others can be a small parameter or
  the rounding of an exact zero, and the results are the same. When the equation also holds a rate near
  zero (below $10^{-8}$ of its ordinary rates), it is marked ambiguous if the eigenvalue it gives is
  more than $10^8$ times those ordinary rates. Closer than that it is taken as genuine: for a row $\eta u' = u$, from $\eta \approx 10^{-8}$ when the ordinary rates are
  about 5, from $10^{-12}$ at rates of $5\times10^4$, from $10^{-16}$ at $5\times10^8$. Write
  an algebraic equation without its time derivative, not with a very small one.
- **A constraint on a position**, $x' = v$, $v' = \dots - H\lambda$, $H^T x = 0$ (a wave or beam
  equation written as a first-order pair with $u = 0$ at a wall, an incompressible elastic
  layer). It makes three infinite eigenvalues where a constraint on a velocity makes two, and the
  third comes back as a large number, $10^5$ to $10^9$, of either sign. The number of infinite
  eigenvalues is then not established and the count stays a range. Differentiating the constraint
  in time gives a settled count; each constraint then adds one eigenvalue 0, a displacement that breaks it.
  In matrices, write $H^T v = 0$. For a wave equation $\partial_t u = v$ with $u = 0$ at a wall, give the
  wall condition as `dt(u) = 0` (`v = 0` is refused there). For the incompressible elastic layer no form
  that the library accepts is known: `div(V) = 0` with `X = 0` at the walls is refused, and its count
  stays a range.
- **Genuine rates near the limit of double precision**, about $10^{12}$ times the slow ones.

The verdict does not depend on the unit of an unknown or of an equation while the rates stay within
about $10^6$ of each other and the units given to the unknowns between $10^{-3}$ and $10^3$ (one of them may be
any factor from $10^{-8}$ to $10^8$). With genuine rates up to $10^{12}$, or units spread over
$10^{-8}$ to $10^8$, another unit can turn a count into a range, and in rare cases change a settled
one: scale such a model first.

## Linearizing a nonlinear model

A model with time derivatives is linearized about a base state given by value or as a function of
the coordinates. Here Rayleigh–Bénard convection about the conduction state, for the wavenumber
$k = \pi$:

```{literalinclude} _check.py
:language: python
:start-after: "[eig-linearize]"
:end-before: "[/eig-linearize]"
:dedent: 4
```

`lin.explain()` states how the base state entered (the zero field, or a non-constant coefficient
and along which coordinates) and which Fourier sizes were chosen to hold `k`.

It also states whether the base is a steady solution: the steady equations and boundary
conditions (time derivatives dropped) are evaluated at the base, the unknowns without a base value
(pressure, taus) fitted by least squares, and the largest relative residual, per component of each
equation, is printed ("base state: steady residual ..."). Each term counts by itself, at least with the size its
linear terms have for a smooth profile of the same variation between the walls: in plane Couette flow every term
of the momentum equation is zero, and the rounding of a computed base must not be compared with itself.
A velocity component that should be zero and holds
the error of a computed base is left out when it brings less than $10^{-6}$ of the other coefficients to every
row of the linear operator; the same line names it. A larger error is refused, even where it hardly moves an
eigenvalue: a base taken from a simulation can carry such noise in a component that should be zero
or constant; give 0 or the constant for it.
The residual of a scalar equation below about
$2 \times 10^{-13}$ of the largest term of the whole problem counts as rounding, so an error in a
temperature that changes the terms of its own equation by a fraction $e$ can pass under a load more than about
$5 \times 10^{12}\,e$ times these terms. Above `cn.tolerances.BASE_RESIDUAL_TOL` ($10^{-6}$) the
base is not a solution: about $T = +z$ instead of $-z$ the residual is 2, in `T(z=-0.5) = 0.5`;
plane Poiseuille without its driving force has 1 in the momentum equation. Such a base is
refused with `OptionError` since 0.3; a base that
knowingly is not a solution (a frozen or forced profile) is declared with
`m.linearize(about=..., base_residual="accept")`. On a disk, annulus, cylinder, sphere, shell,
ball or mapped box the steady residual is not computed: `explain()` says so, and the base state is
not checked there: a wrong base of Taylor-Couette or pipe flow gives no message. A time-periodic base is checked on the time-dependent equations, with a warning
({doc}`nonmodal`).

Each wavenumber of a periodic direction is its own set of modes, chosen with `k=`. This holds for
`m.eigenvalues(N, k=...)` on a model with a periodic axis too: without `k=` the call is refused, since
0.3. `k` is always a
wavenumber; the number of modes of `method="shift-invert"` is `n_modes=` (`k` on a model without a periodic direction is refused). A curvilinear geometry chooses its group with `m=`
(and `kz=` or `ell=`).

## What a linearization holds

```python
import numpy as np
import conatus as cn

lin = cn.problems.native.rayleigh_benard_evp(k=3.1, Ra=1000.0, Pr=1.0)   # below onset
print(lin.about)                          # the base state, by unknown
print(lin.period, lin.base_residual_mode) # None: a steady base; 'check': its residual is checked
print(lin.wavenumber_names())             # {'k': 'x'}: the names parametric(over=...) takes
plan = lin.discretize(24, k=3.1)
print(lin.group(plan, k=3.1))             # the group of the plan that holds k = 3.1
```

## Critical parameters

`m.parametric(N, over=...)` keeps the parameters symbolic in the matrices, so that the neutral
curve and its minimum are found by root finding on derivatives with respect to the parameters (a linearization has the same
call, with its wavenumber `k` as a parameter: {doc}`onset`):

```{literalinclude} _check.py
:language: python
:start-after: "[eig-critical]"
:end-before: "[/eig-critical]"
:dedent: 4
```

The drift test of `drift=96` (as for `eigenvalues`) decides which modes may be the least stable
one; when more kept modes than finer eigenvalues stand at the mode returned, a warning says that it is in
doubt, and `crit.verified` is False. The finite/infinite classification of QZ is a separate filter with its own threshold.
`select=` remains available for a physical restriction, and is logged. Modes flagged by the
spectral-tail test are not candidates. `P.solve(...)` returns every mode at one set of values, in the
solver's order and without the drift test: read `res.values[res.order()[0]]`, as for `eigenvalues`. `P.track(...)`
follows whatever mode it is given, and warns when that mode is a tau mode. The growth of a mode
is declared with the eigenvalue: `m.eigenvalue("c", growth="imag")` for a phase speed (mode
$e^{i\alpha(x - ct)}$, of temporal growth rate $\alpha\operatorname{Im} c$; `Im c` is the value ranked), `growth="real"` for a rate (mode $e^{st}$),
or `critical(growth=...)` for one call; a linearization's eigenvalue is the $s$ of $e^{st}$
(growth $\operatorname{Re} s$, declared by construction). An undeclared convention is refused since 0.3. A parameter of the pencil that a call leaves out
takes the value declared in the model (logged in `crit.explain()`). The growth of the least stable
admissible mode is computed at both ends of the bracket on every call (with `values=`, `over=` or
neither; logged): a bracket in which it does not change sign is refused with the growth at both
ends and the sub-brackets where a scan of the bracket finds a sign change. A neutral curve can
cross a bracket twice (Orr–Sommerfeld at $\alpha = 1$ between $Re = 5000$ and $40000$: the
lower branch near 5815 and the upper one near 31956): the refusal names both, and each branch is
found from its own bracket. The side of the instability is read from the scan: when the mode
grows above the neutral value (a Rayleigh or Reynolds number) the lowest crossing is returned and
`over=` minimises; when it grows below (a viscosity or a diffusivity) the highest crossing is
returned and `over=` maximises. The log says which.

## Left eigenvectors and sensitivity

```{literalinclude} _check.py
:language: python
:start-after: "[eig-left]"
:end-before: "[/eig-left]"
:dedent: 4
```

With `left=True` the result also carries the left eigenvectors $y$, $y^H(L + \sigma M) = 0$. They
give the derivative of an eigenvalue with respect to any parameter,
$\mathrm d\sigma/\mathrm dp = -\,y^H (\partial_p L + \sigma\,\partial_p M)\,x \,/\, (y^H M x)$.

## What you choose

- The resolution `N`, the second resolution of the drift test and its tolerance.
- The growth convention of the eigenvalue (`m.eigenvalue("c", growth="imag")`).
- Whether flagged modes are flagged (`spurious="tail"`, the default, or `"none"`).
- Dense or sparse solution (`method=`, `target=`, `n_modes=`).
- The wavenumber `k=` of a periodic direction (or `m=`, `kz=`, `ell=` of a curvilinear one).
- A singular pencil (a missing or extra boundary condition) is refused with a rank report.

## Validation

Read the residual of the mode you use and its drift between two resolutions. The spectral tail
of the eigenvector is checked by `verify` (see {doc}`../resolution`).

On a `ParametricEVP`, `pevp.branch_slopes(mode, name)` gives the slope $d\sigma/dp$ of every branch
through a tracked eigenvalue: one value for a simple eigenvalue, one per branch at a semisimple
multiple eigenvalue (where a single `sensitivity` would be arbitrary).
`pevp.check_path(values, sigma, growth)` checks a mode selected on a deformed contour: on the path shifted by half as much
it must be found again and no admissible mode may be less stable; it returns a note, or raises
`SpectralError` when the contour crossed a critical point.

**See also:** tutorial {doc}`../../tutorials/01_orr_sommerfeld` (Orszag 1971);
{doc}`eigenvalues <../../api/_generated/_stubs/conatus.expert.eigenvalues>`, {doc}`EVPResult <../../api/_generated/_stubs/conatus.expert.EVPResult>`,
{doc}`ParametricEVP <../../api/_generated/_stubs/conatus.expert.ParametricEVP>`, {doc}`critical <../../api/_generated/_stubs/conatus.expert.critical>`.
