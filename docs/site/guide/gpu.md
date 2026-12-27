# GPU

The same model runs on an NVIDIA GPU by adding `backend="cuda"`. The GPU path uses double
precision. It is experimental (status table: {doc}`../install`, "Release status and extras"). For
0.5.3 its test suite ran on an NVIDIA A100; the L40S was last run for 0.5.2.

```python
# requires: gpu
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(256, 128), scheme="RK443", dt=1e-4, backend="cuda")
sim.initial(T=lambda x, z: -z + 1e-3 * (1 - 4 * z**2))
sim.run(until=0.01)
```

The run uses the backend you pass. If the GPU cannot be used, the call raises an error that says
what is missing; it does not switch to the CPU.

## Is there a GPU here?

```python
import conatus.expert as ex
ex.gpu_available()        # True when backend="cuda" can run
print(ex.gpu_report())    # one line per requirement, with the reason when one is missing
```

`python -m conatus doctor` gives the same information with the rest of the installation
({doc}`doctor`).

## Faster steps

Two options of the time stepper make each step cheaper; both compute the same arithmetic (in
spherical geometries some sums are taken in another order: same numbers up to round-off, declared
by `explain()`):

| Option | What it does | Refused when |
|---|---|---|
| `f_backend="fused"` | box and channel: the nonlinear terms are compiled into a few fused kernels | the right-hand side depends on time |
| `f_backend="fused"` | sphere, ball, shell: the right-hand side is planned once (shared terms computed once, coefficient fields kept on the GPU, transforms that use the reality of the fields, one generated kernel per product); time-dependent right-hand sides are allowed | complex fields, `ComplexFourier`, a symmetry subspace |
| `sim.solver.run_graph(n)` | captures one step as a CUDA graph and replays it `n` times: box and channel; shell with a Runge–Kutta scheme, also when the right-hand side depends on time ({doc}`shells`) | on the CPU; box and channel: a right-hand side that depends on time; a simulation with outputs, particles, dye, checkpoints, properties or a watch attached |

```python
# requires: gpu
import conatus as cn

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
sim = m.simulate(N=(256, 128), scheme="RK443", dt=1e-4, backend="cuda", f_backend="fused")
sim.initial(T=lambda x, z: -z + 1e-3 * (1 - 4 * z**2))
sim.solver.run_graph(1000)
```

In a shell ({doc}`shells`):

```python
# requires: gpu
import conatus as cn

m = cn.problems.native.rotating_shell_convection(eta=0.35, Ra=100, E=1e-3, Pr=1)
sim = m.simulate((64, 48, 48), scheme="RK443", dt=1e-3, backend="cuda", f_backend="fused")
print(sim.explain())           # what is planned, and which sums change order (rounding only)
```

`run` and `run_graph` can be mixed on a simulation that has nothing attached to its steps. The
replayed graph repeats the arithmetic of a step and nothing else: it does not write output rows,
move particles, keep checkpoints, evaluate properties or call a watch. So `run_graph` refuses
(`UnsupportedError`, naming what is attached) when `sim.output`, `sim.particles`, `sim.dye`,
`sim.checkpoints`, `sim.properties` or `sim.watch` has been used, before any step is taken; use
`sim.run(steps=n)` there. Up to version 0.5.0 it advanced `t` and the iteration and skipped them
without a message. A run restarted from a checkpoint taken on the GPU matched the uninterrupted
run bit for bit (L40S, 0.5.0; A100, 0.5.3). Where a GPU path has been run on GPU hardware
its results agreed with the CPU to round-off; which paths have been run is listed below.

## What runs on the GPU

| Capability | On the GPU |
|---|---|
| Simulations in a box or a channel (2D and 3D) | yes, with fused kernels and CUDA graphs |
| Simulations in a disk, an annulus, a pipe, on a sphere, in a ball or a shell | yes (`backend="cuda"`) |
| Tangent and adjoint of the time-stepping map | yes |
| Floquet–Hill determinants | yes, batched over many trial exponents |
| Transient growth (propagator) | yes |
| Several GPUs | not in this release |
| Eigenvalue problems, steady Newton solves, continuation | CPU |

## Accuracy of the implicit solves

The GPU has the fast factorization only, not the row-pivoted one that the CPU uses for a group
of modes with little diffusion per step ({doc}`timesteppers`). The error of one solve is therefore measured on
the CPU for each group, at the first time step and again when the step changes by more than a factor 2 (one
CPU factorization per group each time):

| Relative error of one solve, where the CPU does better | What happens |
|---|---|
| up to 1e-8 | the run goes on; `sim.explain()` gives the error from 1e-12 |
| 1e-8 to 1e-5 | the run goes on, with a `CorrectnessWarning` that names the group and the remedy |
| above 1e-5 | `NumericalError` |

Where the system itself is ill conditioned, the CPU has the same error: `sim.explain()` gives it from 1e-10, and a
`CorrectnessWarning` from 1e-6.

These errors add up from step to step. In 298 groups marched for 12000 steps with the fast factorization, a
group below 1e-8 ended with fields right to 1e-5 or better; between 1e-8 and 1e-5 the worst of 96 groups was
0.6 % off, so a warned run needs a comparison with the CPU; between 1e-5 and 1e-4 6 of 48 were more than
1 % off, and above 1e-4 77 of 129, some of which grew without bound. (Measured on the CPU, with the same elimination.)

The remedies are a larger time step, more points across the walls, or `backend="cpu"`.

## What has been tested on a GPU

Each GPU path has tests that compare it with the CPU (`pytest -m gpu`; they are skipped on a
machine without a GPU). For 0.5.3 the whole GPU suite of the development tree (`pytest -m gpu`, 378
tests on the release candidate, 27 December 2026) ran on one NVIDIA A100: 377 passed and one was skipped,
because it needs two GPUs. The CUDA wheel for Python 3.12 was installed on the same machine and passed the 29 GPU tests run
on it. The L40S was not run for 0.5.3.

For 0.5.0, the GPU suite without its slow tests (`pytest -m "gpu and not
slow"`, 335 tests on the release candidate, 11 November 2026) ran on one NVIDIA L40S: 332 passed,
2 were skipped (one needs two GPUs, one an optional package) and one failed. The failure was a
low-level banded solve called with its input and output in the same array; that call is now
refused, and the tests of that class were rerun on the L40S and pass. Some GPU tests use development infrastructure
and are not in the public source tree; the table says "development suite only" for those.

| Capability | GPU tests in the public tree | Run on GPU hardware (L40S: 0.5.0; A100: 0.5.3) |
|---|---|---|
| Box and channel simulations, fused kernels, CUDA graphs | `tests/ivp/test_gpu_backend.py`, `tests/cross_backend/` | A100 and L40S |
| HDF5 checkpoints and restarts on the GPU | `tests/ivp/test_checkpoint_series_gpu.py` | A100 and L40S |
| Disk, annulus, pipe, sphere, ball, shell | `tests/spherical/`; disk to pipe: development suite only | L40S and A100 |
| Hermite, Laguerre and compound bases | development suite only | A100 and L40S |
| Legendre, Jacobi and ultraspherical bases | development suite only | L40S and A100 |
| User functions (`m.function`) | `tests/model/test_pointwise_function_gpu.py` | L40S and A100 |
| Tangent and adjoint of the time-stepping map | development suite only | A100 and L40S |
| Floquet–Hill determinants | development suite only | A100 and L40S |
| Ensembles | `tests/ensembles/test_gpu_ensemble.py` | A100 and L40S |
| Tracers, dye, Lyapunov exponents | `tests/model/test_particles_gpu.py` | L40S and A100 |
| Symmetry subspaces of the disk, cylinder and pipe | development suite only | L40S and A100 |

## How much GPU memory?

The device memory of a run is predicted before any GPU is used, from the compiled objects:

```python
import conatus as cn
from conatus.runtime.memory import plan_memory

m = cn.problems.native.rayleigh_benard(Lx=2.0, Ra=2500, Pr=1)
rep = plan_memory(m.discretize((256, 128)), "RK443")   # no GPU needed
print(rep.explain())
```

The report lists the bytes held by the two allocators (CuPy's pool and the compiled core's pool,
buffer by buffer), then, on its own line, the **CUDA process floor**: the CUDA context, kernel images
and cuFFT/cuBLAS handles that every GPU process holds and that no buffer model predicts. It is a
declared constant, `CUDA_PROCESS_FLOOR_BYTES` = 512 MiB, the largest floor measured on A100 and
L40S (439 to 504 MiB over 24 cases, CUDA 12.9) rounded up; the `TOTAL` line includes it.
`sim.solver.memory_report()` gives the same report for a solver built with `backend="cuda"`; on a
CPU solver it refuses and points to `plan_memory`.

## On a cluster

Submit GPU work as a batch job on an allocated GPU node, under the cluster's scheduling policy. Build the compiled core once
for the architectures of your cards ({doc}`../install`, GPU section: tested CUDA and CuPy versions
and the exact commands; A100 and L40S are the tested targets), then
run your script in a job that requests one GPU. Recording the run ({doc}`runs`) keeps the host,
the GPU and the job id with the results.
