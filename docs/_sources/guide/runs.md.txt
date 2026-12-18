# The run registry

`cn.runs` records the computations you may want to find, compare, cite or re-run later, with
their numerics, code and machine.

It needs no service: an SQLite index plus one directory per run (a JSON record, an HDF5 file for
series and fields, solver checkpoints) under a root you declare. Tutorial:
{doc}`../tutorials/11_runs`.

## Where runs go

Set `$CN_RUNS` to the directory you choose, or pass `root=` to each call. An installed package
has no default: without either, recording refuses with the line to write. (A development checkout
of the source falls back to its scratch directory; a fallback that resolves under your home
directory is refused, since runs belong on scratch storage.) `cn.runs.explain()` prints the root
and every declared constant.

## Recording

```python
import os

import numpy as np
import conatus as cn

os.environ.setdefault("CN_RUNS", "runs")      # the registry root: ./runs unless CN_RUNS is set


def heat(kappa):
    """u_t = kappa u_xx, u(x, 0) = sin(3x): the amplitude decays as exp(-9 kappa t)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="heat", kappa=kappa)
    m.scalar("u")
    m.equations("dt(u) = kappa*lap(u)")
    return m.simulate(N=32, scheme="RK443", dt=1e-3).initial(u=lambda x: np.sin(3 * x))


def decay_rate(sim):
    g = sim.grid("u")
    x = np.linspace(0, 2 * np.pi, g.size, endpoint=False)
    return -np.log(2 * np.mean(g * np.sin(3 * x))) / sim.t

sim = heat(0.2)
with cn.runs.track("heat_k0.2", tags=["decay"], params={"note": "first try"}) as run:
    sim.solver.run(200, record=run)       # problem hash, numerics, explain(), start/end state
    rate = decay_rate(sim)
    run.log(t=sim.t, rate=rate)           # a row of series (in memory, written at the end)
    run.result(rate=rate, rel_error=abs(rate - 1.8) / 1.8)   # scalar results, queryable
    run.save_field("u", sim.grid("u"), compression="gzip")   # compression has no default
run.certify("decay rate = 9 kappa (closed form)", evidence={"rel_error": run.results["rel_error"]})
```

Other ways in:

| Call | Records |
|---|---|
| `solver.run(n, record=True)` (or a name, or a dict of options) | one run per call: numerics, problem hash, parameters, code, hardware, Slurm job, start/end state; returns the run |
| `sim.run(until=..., record=True)` (native layer; also `cache=True`) | the same, through the native simulation; returns the run |
| `cn.runs.record(obj, name=..., results=..., fields=..., compression=...)` | a finished object in one call; an `EVPResult` gives eigenvalues, residuals, `growth_max`, `residual_max` |
| `@cn.runs.track("name")` on a function | one run per call: arguments as parameters, the return value as results / fields |

Each record holds the structural hash of the problem, the **values** of its parameters, the
numerical configuration and `explain()` text, the executed code (commit, dirty paths, sha256 of
the imported tree and of the compiled core), versions, host, GPU, batch job and the command line.
A field that cannot be read is recorded as unreadable.

Scalars are kept in memory and written when the run closes. Series are buffered and appended to a
temporary file (`.series.jsonl.part`) every `SERIES_FLUSH_ROWS` rows (4096); when the run closes,
the file is converted into `data.h5`. Fields, files and states are copied and written by a
background thread through a bounded queue. When the queue is full, the item is dropped and the
drop is counted (`run.dropped`); the computation does not wait. A disk error is recorded and
reported by a `RegistryWriteWarning` when the run closes. The computed numbers are bit-for-bit
those of an unrecorded run (tested with an unwritable root).

Statuses: `provisional` (default), `certified`, `retracted`. Changing one needs a reason (and
optional evidence such as residuals). The history is kept. `certify(reason, evidence)` records your
statement, with your user name and the time: Conatus checks nothing about the run when you call it,
and `status="certified"` in a query means "certified by whoever called `certify`". A retracted run stays in the registry
and is not reused. A run failing inside a `with` block is recorded as `failed` and the exception propagates.

## Querying

```python
import numpy as np
import conatus as cn


def heat(kappa):
    """u_t = kappa u_xx, u(x, 0) = sin(3x): the amplitude decays as exp(-9 kappa t)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="heat", kappa=kappa)
    m.scalar("u")
    m.equations("dt(u) = kappa*lap(u)")
    return m.simulate(N=32, scheme="RK443", dt=1e-3).initial(u=lambda x: np.sin(3 * x))


def decay_rate(sim):
    g = sim.grid("u")
    x = np.linspace(0, 2 * np.pi, g.size, endpoint=False)
    return -np.log(2 * np.mean(g * np.sin(3 * x))) / sim.t

import socket

for kappa in (0.2, 0.4):                             # two recorded runs to query
    sim = heat(kappa)
    with cn.runs.track(f"heat_k{kappa}", tags=["decay"]) as run:
        sim.solver.run(100, record=run)
        run.log(t=sim.t, rate=decay_rate(sim))
        run.result(rate=decay_rate(sim))
    run.certify("decay rate = 9 kappa", evidence={"rate": run.results["rate"]})

print(cn.runs.find(problem=sim.solver.plan.problem, kappa__gt=0.15, status="certified",
                   tags=["decay"]))
print(cn.runs.find(rate__ge=1.0, host__contains=socket.gethostname()))   # results, index columns
a = cn.runs.find(name="heat_k0.2")[0]                 # or cn.runs.get(id or unique id prefix)
b = cn.runs.find(name="heat_k0.4")[0]
print(cn.runs.compare(a, b).explain())               # parameters, numerics, results, code
cn.runs.compare(a, b).plot("rate", x="t")            # both curves, each on its own abscissae
print(cn.runs.lineage(a).explain())                  # parents, forks, reproductions, cache reuse
```

`cn.runs.to_dataframe(tags="decay")` gives the same rows as a pandas table (pandas is optional).

`run.params` and `run.results` hold the values as stored in `run.json`, which is JSON: a non-finite
number is the text `"nan"`, `"inf"` or `"-inf"`, a complex number is `{"complex": [re, im]}`, and a small
array is `{"ndarray": [...], "shape": [...], "dtype": ...}`. The filters of `find` compare numbers with
numbers, so `kappa=0.2` matches a run whose `kappa` is 0.2, and `kappa="0.2"` is refused when every run
stores `kappa` as a number.

Filters are `key=value` or `key__op=value` with `op` in `eq, ne, gt, ge, lt, le, in, contains`. A key
is an index column (`host`, `gpu`, `git_head`, `slurm_job`, `telemetry_id`, ...), else a parameter,
else a result. A key that is both a parameter and a result is refused (write `param_Re` or
`result_Re`). An unknown key raises an error that suggests the supported names.

## Reproducing

```python
import numpy as np
import conatus as cn


def heat(kappa):
    """u_t = kappa u_xx, u(x, 0) = sin(3x): the amplitude decays as exp(-9 kappa t)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="heat", kappa=kappa)
    m.scalar("u")
    m.equations("dt(u) = kappa*lap(u)")
    return m.simulate(N=32, scheme="RK443", dt=1e-3).initial(u=lambda x: np.sin(3 * x))


def decay_rate(sim):
    g = sim.grid("u")
    x = np.linspace(0, 2 * np.pi, g.size, endpoint=False)
    return -np.log(2 * np.mean(g * np.sin(3 * x))) / sim.t

run = heat(0.2).run(steps=200, record="heat_k0.2")   # a recorded run
sim = heat(0.2)                       # built by your script for the same problem
report = run.reproduce(sim)           # the Simulation, or its IVPSolver sim.solver
print(report.explain())               # bit-for-bit identical?  code identical?
```

Reproduction requires the recorded problem hash, parameter values and numerical settings. A
mismatch raises an error that lists the differences. The recorded start state is loaded, the same number of steps
is taken in a new run (`relation="reproduce"`), and the whole end state (the state, every multistep
history array, the time and the iteration) is compared bit for bit: same dtype and same bytes, so
`-0.0` differs from `0.0`. A run recorded by 0.1.0 does not hold the given-field data, the user
functions and six numerical choices that 0.1.1 records: an `IdentityWarning` names them (they are
not compared) and the end state is still compared bit for bit. If the
executed code changed since the run, a `CodeChangedWarning` says how (`require_same_code=True`
makes it an error).

The verdict is reached twice, by two routes. The first compares the values read back by the
registry's loader. The second reduces every array to its dtype, shape and the sha256 of its bytes,
read straight from the stored files (`state_end.npz` with `numpy.load`, the datasets of `data.h5`),
and compares those digests with the new output and with the new run's own files.
`report.identical` is True only when both say identical. If they disagree, a
`ReproduceDisagreementWarning` names both results. `report.details["independent check"]` lists what was compared.

A decorated call is reproduced with the function you pass: `run.reproduce(fn=my_function)` calls it with
the recorded arguments. `report.code_identical` is True when the Conatus and environment fingerprint, the
function's source, and what it reads (the helpers it calls, its closure values and the module globals it names,
followed as for a cache key) all match the record. It is False when one of them differs, and None when no
difference was found but what it reads cannot be compared: an object without a content hash, or a record
written before 0.2.4. `require_same_code=True` makes False and None errors. Arguments come back with their
types, so a tuple stays a tuple; a record written before 0.2.4 that holds a list is refused. **A run registry is code-bearing input**: treat one you receive as you would a script (`SECURITY.md`). `run.reproduce(trust_record=True)` imports and calls the function the record
names, which runs whatever the record says. Use it only for records you made: a registry you unpacked or
copied belongs to your account whoever wrote it. A record that other accounts can write is refused
even then.

## The cache: only when you ask

```python
import numpy as np
import conatus as cn


def heat(kappa):
    """u_t = kappa u_xx, u(x, 0) = sin(3x): the amplitude decays as exp(-9 kappa t)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi)), name="heat", kappa=kappa)
    m.scalar("u")
    m.equations("dt(u) = kappa*lap(u)")
    return m.simulate(N=32, scheme="RK443", dt=1e-3).initial(u=lambda x: np.sin(3 * x))


def decay_rate(sim):
    g = sim.grid("u")
    x = np.linspace(0, 2 * np.pi, g.size, endpoint=False)
    return -np.log(2 * np.mean(g * np.sin(3 * x))) / sim.t

heat(0.4).solver.run(200, record=True)                # computed and recorded
again = heat(0.4).solver.run(200, record=True, cache=True)   # read back: CacheReuseWarning
print(again.cache_report["hit"])
```

With `cache=True`, an identical computation already in the registry is read instead of computed,
and a `CacheReuseWarning` says which run was reused and what was read (`run.cache_report` has the
key and its parts). Identical means the same identity of the computation (the one the checkpoint
guards and the HDF5 append also compare: problem hash, parameter values, the data of every given
field by content, user functions by code, every numerical choice including `time_parameter`,
`bc_time` and `f_backend`), exact start state (and multistep history), number of steps, the
`series` functions and `series_every` (a hit returns the source run's series), and executed
code (tree and compiled core hashes, Python/NumPy/SciPy versions, architecture). For a decorated
function, identical also covers what it reads besides its arguments: its closure values and the
module globals its code names (by content; library modules, functions and classes by name and
version; the attributes it names of a user module or a user class, such as `cfg.A` or `Cfg.A`, by
content), followed into the user functions it calls, so two closures `make(1)` and `make(2)` of
one factory, or one function under `@scale(2)` and `@scale(3)`, are two computations (your own
decorators under `@track` are part of what is called and of the key). The identity is read from
the code, so a read whose target is chosen at run time cannot be followed: a function (or a user
function it calls) whose code uses `getattr`, `hasattr`, `vars`, `globals`, `eval`, `exec`,
`os.environ`, `os.getenv`, `open`, `np.load` or another name of
`conatus.io._identity.DYNAMIC_READS` is uncachable, and the warning names the read. So is a function that
reads hidden library state: the global random generators, the clock, the entropy of the system, or an
external process (`subprocess`, `os.system`; `conatus.io._identity.HIDDEN_STATE_READS` and the lists next
to it). So is a function that reads external state through a callable the identity knows by object,
whatever name the code uses for it: conatus's readers (`cn.io.read`, `cn.io.latest`, `cn.runs.find`,
`cn.runs.get`, `sim.restart`, checkpoint loaders), file-system queries (`scipy.io.loadmat`,
`np.memmap`, `os.path.getsize`, `os.stat`, `os.listdir`, `Path.exists`, `glob`) and the state of the
process (`sys.argv`, `os.getcwd`, `os.getpid`); and a call during which a file is read. A bound
method the function holds (`total = data.sum`) is identified with its receiver: an array by its
content, any other object makes the call uncachable. These are lists, not a proof of purity: a read
they do not name (a C extension, a socket, a value cached by a library) is not seen. A cache source
is used only when its stored files match the sha256 recorded when they were written; a replaced or
damaged file makes the call compute again with a `RegistryReadWarning` (runs written before 0.5.1
have no checksums and are computed once more). `run.verify_files()` makes the same check on demand: it
returns None when every stored file matches its recorded sha256, and otherwise says what differs. The cache is off by default; it needs `record=`; it is refused
with a callback, since a hit would not call it, and a run that had a callback is never a cache source
(the callback can change the state, and the key does not represent it); retracted runs are not reused; an argument, or a
value read by the function or by a user pointwise function, without a content hash makes the
call uncachable (said with a `CacheReuseWarning` naming it, then computed). A hit returns values of
the recorded type (a NumPy scalar keeps its dtype, a 0-d array stays a 0-d array, a dict keeps its
key order, a Fortran-ordered array stays Fortran-ordered, the string `"nan"` stays a string). A hit
does not keep the read-only flag (arrays come back writable) or other strides. A return that
holds a masked array, a matrix, a recarray or an array HDF5 cannot store (dates, unicode strings,
Python objects) is not stored, so that call is never a cache source. The
series and fields of a hit are read from the source run through the new run (`run.series(...)`).

## Studio and export

- The {doc}`studio` server of this release does not read the registry: its Runs view shows the runs of
  its spool directory. List, filter and compare registry runs in Python with `cn.runs.find` and
  `cn.runs.compare`.
- `cn.runs.export(dir)` writes runs as small JSON files (filters as in `find`); `cn.runs.export_mlflow(runs)`
  copies runs to MLflow if you have it (never installed by Conatus).

## Reference

```{eval-rst}
.. autofunction:: conatus.runs.track
.. autofunction:: conatus.runs.record
.. autofunction:: conatus.runs.find
.. autofunction:: conatus.runs.get
.. autofunction:: conatus.runs.compare
.. autofunction:: conatus.runs.lineage
.. autofunction:: conatus.runs.reproduce
.. autofunction:: conatus.runs.export_mlflow
.. autoclass:: conatus.runs.Run
   :members: log, result, save_field, save_file, attach, certify, retract, close, series, load_field, reproduce, verify_files, explain
```
