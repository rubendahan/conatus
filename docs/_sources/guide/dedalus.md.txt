# Importing Dedalus scripts

`cn.from_dedalus(script)` builds a Conatus problem from the supported subset of a Dedalus 3 script
and reports translated, approximated and unsupported constructs. It reports, line by line, what it translated. {doc}`../tutorials/14_from_dedalus` goes
through one complete example.

## Usage

The call returns:

- the Conatus problem;
- the declared time stepping;
- the initial and given data;
- a **line-by-line report**.

```python
from pathlib import Path

import conatus as cn

Path("kdv_dedalus.py").write_text("""
import numpy as np
import dedalus.public as d3
period, Nx, damping, dispersion = 8, 64, 3e-4, 5e-4
s = d3.Coordinate('x')
mesh = d3.Distributor(s, dtype=np.float64)
ring = d3.RealFourier(s, size=Nx, bounds=(0, period), dealias=1.5)
h = mesh.Field(name='h', bases=ring)
D = lambda F: d3.Differentiate(F, s)
wave = d3.IVP([h], namespace=locals())
wave.add_equation("dt(h) - damping*D(D(h)) - dispersion*D(D(D(h))) = -h*D(h)")
xs = mesh.local_grid(ring)
h['g'] = np.exp(-2*(xs - 4)**2)
run = wave.build_solver(d3.SBDF3)
run.stop_sim_time = 0.025
dt_fixed = 2.5e-3
while run.proceed:
    run.step(dt_fixed)
""")                                                 # a Dedalus 3 script (KdV-Burgers)

tr = cn.from_dedalus("kdv_dedalus.py")            # a path, or the source text
print(tr.explain())                               # counts + one line per statement
tr.problem                                        # an ordinary Conatus Problem
solver = tr.ivp_solver(startup="lower_order")     # scheme and fixed dt from the script
solver.run(tr.steps())                            # Dedalus's step count (11), no Python loop
print(tr.to_script())                             # a runnable program, report as comments
```

In a notebook, `tr` displays the report as a colour-coded table.

## How the script is read

The translator does not execute the script. Python's `ast` module parses it, and a restricted
interpreter walks it statement by statement. It understands:

- literals, arithmetic, tuples and lambdas;
- the `dedalus.public` names it knows;
- a whitelist of NumPy/SciPy functions, used for constants and initial data;
- the equation strings, which go through the {doc}`equations` parser.

Python executes no statement of the script, and the translator does not import Dedalus.

Each statement gets one of four statuses:

| Status | Meaning |
|---|---|
| **translated** | same mathematics and same method; the note lists any declared rewrite (`trace(grad(u)) -> div(u)`) or default of the source script made explicit (`dealias=1`) |
| **approximated** | translated, but the method differs in a way that can change digits; the note says how |
| **unsupported** | not translated, with the reason and what to write instead; everything that depends on it is reported as well |
| **skipped** | output only: logging, plots, file handlers and their tasks, `GlobalFlowProperty`, reading results after the solve (nothing is written; the note says what to use) |

`tr.complete` is true only when a problem was translated with no line unsupported and none
approximated. It becomes false after a boundary-value solve whose data do not satisfy the
compatibility condition of a gauge constant (`+ tau_p`), and `tr.explain()` gives the constant. For a
script written in first order it stays true, and only `sol.explain()` names the constant; the cases
that nothing shows are listed in [Resolution](resolution.md#data-that-do-not-fit-a-gauge-constant). A time loop whose body changes the simulation (writes field data, calls a mutating
method, stops on a condition) is unsupported, because `solver.run(n)` cannot reproduce it.
`tr.ivp_solver()`, `tr.discretize()`, `tr.initial_state()` and `tr.ncc()` raise
`UnsupportedError` when a line is unsupported, and name the lines. With `allow_incomplete=True`
they go on and give a `CorrectnessWarning` that names them. The equations are counted against the
variables: a difference left by an equation that was not translated is refused before the build;
otherwise, as in Dedalus, squareness is checked per group at discretization (a constant tau field
in no equation has no modes outside the zero group). After the solve or the time loop, statements
that only read results (plots, `set_state`, loops over the eigenvalues) are skipped.

Field data statements (`u['g'] = ...`, `u['g'] += ...`) are replayed in the script's order, with
Dedalus's value semantics. `v['g'] = u['g']` takes the value `u` has at that line. A field that
reads its own data sees its previous value, and a new field is zero. Arrays and lists follow
Python: `b = a; b += 1` changes `a`. A change of data through a view or a method is unsupported,
and the data of that field is then not translated. Examples are `d = u['g']; d += 1`,
`u['g'].fill(3)`, `out=u['g']`, and a loop or a function of the script that writes data. Data
written after the time loop or the solve is unsupported. An `if` is read only when it is
`if __name__ == "__main__":` or an MPI guard: the rank of `MPI.COMM_WORLD` or `dist.comm`
compared with 0, with branches that change no data or problem. The translation is serial, so
the body runs. Any other condition is unsupported.

`tr.steps()` is the first limit reached, `stop_iteration` or `stop_sim_time`, because Dedalus
checks every limit. The time is summed step by step in floating point, as Dedalus does, and the
loop stops once that sum reaches `stop_sim_time`: the example above takes 11 steps, because ten
steps of 2.5e-3 sum to 0.024999999999999998, just below 0.025. The time loop must be
`while solver.proceed:`. Any other loop condition is unsupported. The step must stay the same:
a step that changes inside the loop or between loops, a stop rule or step read from a module the
translator does not read, and a second solver after the loop are unsupported.

`**options` in a call are expanded. A problem's own `namespace={...}` alone resolves the names of
its equations. `tr.to_script()` returns a runnable program. It translates the embedded script
again and refuses to run if a line is unsupported. It then runs the IVP or solves the LBVP. For an
EVP or NLBVP it stops at the discretized plan, because the group or the initial guess is your
choice.

## The translated subset

| Dedalus | Conatus | Note |
|---|---|---|
| `Coordinate`, `CartesianCoordinates`, `PolarCoordinates`, `Distributor(dtype=...)` | coordinate systems; field dtype | process mesh and `comm` are ignored (parallel layout is decided at run time) |
| `RealFourier`, `ChebyshevT`/`Chebyshev`, `Legendre`, `Jacobi(a, b)` | same bases | an omitted `dealias` takes the source default of 1, **written explicitly** |
| `ComplexFourier(N)` | `ComplexFourier(N)` | **approximated**: the source basis keeps the Nyquist mode $k=-N/2$; Conatus drops it, so that group is absent |
| `DiskBasis(coords, shape=(Nphi, Nr))` | `RealFourier`/`ComplexFourier(phi)` × `DiskBasis(r)` | same polynomial space for each $m$ |
| `AnnulusBasis` | × `AnnulusBasis(r)` | **approximated**: Conatus multiplies the equations by a declared power of $r$ |
| `SphereBasis`, `ShellBasis`, `BallBasis`, `S2Coordinates`, `SphericalCoordinates` | — | **unsupported** in the translator: the geometries exist in Conatus ({doc}`geometries`), but the shape-to-size mapping is not automatic |
| `dist.Field`, `VectorField` (named or not) | `Field`, `VectorField` | an unnamed field takes its variable's name (reported) |
| `IVP`, `LBVP`, `EVP(eigenvalue=s)`, `NLBVP`, `IVP(time=t)` | same classes | a 0-dimensional eigenvalue or time field becomes a `Parameter` |
| `add_equation("...")`, `add_equation((lhs, rhs))` | `add_equation` | `u*v` of two tensors is `outer(u, v)` (as in the source language, reported); `d3.Integrate(b, x)`, `np.exp(b)`, `np.pi` inside the string are read as `integ(b, x)`, `exp(b)` and the number (reported); other module names are unsupported |
| `CartesianCoordinates(..., right_handed=False)`, or x, y, z declared in an odd order (`'x', 'z', 'y'`) | — | **unsupported**: Dedalus orients a frame by the order of declaration, Conatus orients x, y, z by their names; declare x, y, z in a cyclic order |
| LBVP right-hand side nonlinear in given data, with `dealias` other than 1 | evaluated on the basis grid | **approximated**: the source evaluates it on the dealias grid |
| `Lift(A, basis.derivative_basis(q), n)` | `lift(A, basis, n, lam=q)` | Chebyshev, Legendre, Jacobi, `ChebyshevU/V`, `Ultraspherical` and disk bases (data given in coefficient space on `ChebyshevU/V` is refused: their coefficients are normalised differently) |
| `trace`, `div(ez*lift(tau))` of first-order formulations | `div`, `dot`, `dz` | exact identities, listed in the note |
| `SBDF1-4`, `CNAB1`, `CNAB2`, `MCNAB2`, `CNLF2`, `RK111`, `RK222`, `RK443`, `RKSMR`, `RKGFY` | same schemes, same start-up (lower order first) | time-dependent boundary data: `tr.ivp_solver()` carries them in the explicit part, as the source script does (`bc_time="step"`, said by `explain()`); pass `bc_time="auto"` or `"stage"` to `ivp_solver` for the other conventions ({doc}`timesteppers`); `SBDF2_R`, `RK443_IMEX` are unsupported |
| `solver.step(dt)` in `while solver.proceed` | `solver.run(n)` with fixed `dt` | the time loop becomes one call |
| `CFL(...)`, `compute_timestep()` | — | **unsupported**: Conatus runs with a fixed `dt`; give `dt`, and `conatus.expert.CFL` reports the CFL step. At the same `safety` the Conatus step is 1.5–3 times larger than Dedalus' (spacing of the non-dealiased grid, first-order ends): divide the script's `safety` by 3 ({doc}`timesteppers`, *Choosing the time step*) |
| `f['g'] = ...`, `f['g'][i] += ...` with grids from `local_grids` | grid functions `tr.data`, used by `set_state` / `ncc` | NumPy/SciPy whitelist |
| `fill_random`, `low_pass_filter`, `f['c'] = ...` | — | **unsupported**: the random layout of the source cannot be reproduced; write an explicit initial condition |
| file handlers, `GlobalFlowProperty` | — | **skipped** (output only, the solution is unchanged): use `conatus.runs` and the Studio |
| `solve_dense` / `solve_sparse(subproblems[i])` | `eigenvalues(plan, group)` | **approximated**: a subproblem index of the source is not a Conatus group; select the group by wavenumber |

**Small NCC coefficients.** Dedalus' `build_solver` drops the Chebyshev coefficients of a
non-constant coefficient (NCC) of the left-hand side whose modulus is below `ncc_cutoff`, an
absolute threshold of $10^{-6}$ by default. Conatus keeps every coefficient of a resolved NCC
unless a truncation is declared (`discretize(..., ncc_cutoff=c)`, which drops coefficients below
$c \max|a|$, a relative threshold). A script that relies on the default is reported
**translated** and `tr.complete` is true, but the two codes then solve slightly different
operators: on a diffusion problem with $K(z) = 0.05\,e^{z}$ ($16 \times 32$, 40 SBDF2 steps) the
fields differ by $10^{-7}$ relative, and by $4 \times 10^{-14}$ when Dedalus is run with
`ncc_cutoff=1e-14`; other smooth NCCs gave $3 \times 10^{-9}$ to $7 \times 10^{-7}$. An explicit
`build_solver(..., ncc_cutoff=1e-6)` in the script is reported **approximated** for the same
reason. To compare the two codes below $10^{-6}$, run Dedalus with a small `ncc_cutoff`.

Scripts that build their problem inside a function (for example `rayleigh_benard_evp.py`) are
translated with `from_dedalus(script, entry=("max_growth_rate", dict(Rayleigh=1710, ...)))`.
`overrides={"Nx": 64}` replaces top-level assignments (also a name bound by unpacking, `Nx, Nz = 256, 64`), and each override is listed in the report; an override that matches no top-level assignment is refused with the names that can be overridden.

## Checking a translation

The translator is tested on every official Dedalus 3 example, read unmodified. Seven of them were
also run in both forms on a reduced case (smaller sizes, a short time, a deterministic initial
condition, a fixed `dt`): KdV–Burgers (100 steps), Rayleigh–Bénard and the 2D shear flow (50 steps each),
the Poisson problem, the Rayleigh–Bénard eigenvalue problem, the pipe-flow eigenvalues and the disk
libration (20 steps). These runs compare the steps of the two codes, not their behaviour at long times. The two
results agree to rounding, except the disk libration at its reduced radial resolution (`Nr = 32`):
its Ekman-layer base flow is not resolved there and each code interpolates it on its own radial
grid; the harness also runs it at `Nr = 96` and with a thicker layer (`Ekman = 0.125`). The annulus example is translated and
its report checked, but not run. The spherical examples (sphere, shell, ball) are not translated
automatically; write them as native models ({doc}`geometries`). To check your own translation, run the original script
and the translated problem on a small case and compare one output quantity, as the optional
check script of {doc}`../tutorials/14_from_dedalus` does.
