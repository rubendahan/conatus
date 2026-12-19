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
of 0.96–1.0 for the tau modes $c \approx 0.017 + 1470i$, $10^{-17}$ for the least stable physical
mode). On a disk, annulus, cylinder, shell or ball the lines are radial, one per component (and per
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
under-resolved: ... use drift= or a larger N" in `res.unresolved_note`, with the accuracy to expect
of its eigenvalue: the tail is an energy, so the truncated coefficients are about
$\sqrt{\text{tail}}$ of the mode in amplitude, and so, to an order of magnitude, is the relative
error of the eigenvalue ($\sqrt{10^{-8}} = 10^{-4}$ at $N = 32$, for an error of $4\times10^{-5}$;
not a bound: the drift test measures it), in `repr(res)` and
`res.explain()`, and one `cn.errors.ResolutionWarning`; `res.unresolved` lists every passing mode
above the level. These modes stay in the result, in the same order. With `drift=`, the drift test
replaces the tail warning. `critical()` without a drift pencil prints the tail of the critical mode
and warns when it is above the level (the case above gives $Re_c = 5037.6$ instead of $5772.2$).

The drift test itself is checked before any solve: `drift` must be finer than `N` (equal keeps every
mode, coarser removes resolved ones), `drift_tol` must lie in $(0, 10^{-2}]$
(`cn.tolerances.DRIFT_TOL_MAX`: above it most modes find a neighbour and nothing is filtered), and a
drift test that removes every mode raises `ResolutionError` instead of returning an empty result.
On a wall (Chebyshev or Legendre) axis `drift` must be at least `N + 2`: `N + 1` changes the
resolution of one parity class only, and is refused. Eigenvalues much smaller than their
neighbours are compared with a floor taken from the eight nearest eigenvalues; a selected mode
below that floor is not tested, and the result says so. A mode removed by the drift test that
grows faster than the returned one is reported in `res.set_aside_note` with a warning.

Without `drift=`, the dense solve also estimates the condition number of the least stable mode;
when it leaves fewer than six correct digits, `res.accuracy_note` says so with a warning. Data
given as a function (a base flow, a coefficient) is sampled off the grid as well: a coefficient
narrower than the grid is reported in `res.unresolved_note`.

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
print(res.infinite_ambiguous)             # moduli of removed pairs that could be finite (empty)
print(res.growth_rule())                  # how order() ranks the modes, in words
print(res.growth_note)                    # where that rule comes from (the declared growth=)
print(res.filter_note)                    # the spurious-mode filter that ran (drift here)
print(res.drift[:3])                      # drift ratio of each kept mode
print(res.drift_floored[:3])              # kept only because of the floor near 0 (GL3 rule above)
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
(pressure, taus) fitted by least squares, and the largest relative residual per equation is
printed ("base state: steady residual ..."). Above `cn.tolerances.BASE_RESIDUAL_TOL` ($10^{-6}$) the
base is not a solution: about $T = +z$ instead of $-z$ the residual is 2, in `T(z=-0.5) = 0.5`;
plane Poiseuille without its driving force has 1 in the momentum equation. Such a base is
refused with `OptionError` since 0.3; a base that
knowingly is not a solution (a frozen or forced profile) is declared with
`m.linearize(about=..., base_residual="accept")`. On a disk, annulus, cylinder, sphere, shell,
ball or mapped box the steady residual is not computed: `explain()` says so, and the base state is
not checked there.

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
one. The finite/infinite classification of QZ is a separate filter with its own threshold.
`select=` remains available for a physical restriction, and is logged. Modes flagged by the
spectral-tail test are not candidates. The growth of a mode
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
