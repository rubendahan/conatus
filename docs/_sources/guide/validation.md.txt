# Validation checks you can rerun

The scripts of `examples/validation/` check Conatus against methods that share no code with it,
on problems that no example, tutorial or test of the repository uses. Each script prints every
comparison with its tolerance and ends with one line:
`RESULT <name>: <n> passed, <n> failed, <n> known limitation(s) reproduced`. A row marked as a
known limitation reproduces a limitation that the changelog states; it never changes the verdict.

All five checks use the Orr–Sommerfeld problem of a parallel flow between two walls. The
independent oracles are in `examples/validation/oracles.py` and use NumPy and SciPy only:

- **Chebyshev collocation** at Gauss–Lobatto points, with dense differentiation matrices. It gives
  the whole spectrum to about 1e-7 (the script prints its change between two of its own
  resolutions).
- **Shooting**: the equation integrated across the channel in compound-matrix form, with a
  Runge–Kutta method of order 8 and a secant iteration on the eigenvalue. It refines one eigenvalue
  to about 1e-11. Both oracles are first checked on the value that Orszag (1971) printed for
  $Re = 10^4$, $\alpha = 1$.

## Run them

From a clone of the repository, with Conatus installed:

```bash
python examples/validation/run_all.py              # all five checks, about one minute on one core
python examples/validation/check_units.py          # one check
python examples/validation/run_all.py --record     # rewrite the recorded outputs below
```

A failed check makes
`run_all.py` exit with status 1: run it after a change to a model, an operator or a scheme.

## The checks

| Script | What changes | Oracle | Tolerance |
|---|---|---|---|
| `check_reference.py` | Four flows outside the examples: plane Poiseuille ($Re = 8000$), plane Couette, an asymmetric Couette–Poiseuille flow, a cosine profile | Collocation (12 least stable modes, both ways) and shooting (least stable mode, and each of the 6 least stable Conatus modes) | 1e-6, or ten times the collocation's own change when larger; 1e-9 for shooting |
| `check_units.py` | The same problems in physical units from 1e-4 to 250, other wall positions and velocity scales, the frequency or the growth rate as the eigenvalue, and the equations in velocity and pressure | The exact scaling law of the equation | 1e-8 |
| `check_invariance.py` | A uniform speed added, the mirrored profile, the wavenumber $-\alpha$, the equation multiplied by 1e6, 1e-6 or $i$, derivatives written out, and Squire's transformation of an oblique wave | Exact properties of the continuous equation; the Squire modes by collocation | 1e-8 (1e-7 for the Squire modes) |
| `check_convergence.py` | 24 to 256 Chebyshev modes, no filter | Shooting | Error below 1e-9 for every $N$ from 96 to 256 |
| `check_residual.py` | The computed eigenfunction, interpolated and differentiated by NumPy, put into the continuous equations at 2001 points | The equations themselves | See the output: the fourth-order form loses digits at the walls as $N$ grows, the velocity–pressure form does not |

## Recorded outputs

Each output starts with a header: the SHA-256 of the sources the check ran, the versions of
Conatus, Python, NumPy and SciPy, the date, the wall time, the CPU and the thread count.

```{literalinclude} ../../../examples/validation/outputs/reference.txt
:language: text
:caption: check_reference.py
```

```{literalinclude} ../../../examples/validation/outputs/units.txt
:language: text
:caption: check_units.py
```

```{literalinclude} ../../../examples/validation/outputs/invariance.txt
:language: text
:caption: check_invariance.py
```

```{literalinclude} ../../../examples/validation/outputs/convergence.txt
:language: text
:caption: check_convergence.py
```

```{literalinclude} ../../../examples/validation/outputs/residual.txt
:language: text
:caption: check_residual.py
```
