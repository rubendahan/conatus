"""The canonical identity of a computation.

**One** definition of what makes two computations the same, consumed by every place that needs
it: the registry cache key (``conatus.runs.keys``), the checkpoint restart and overwrite guards
(``IVPSolver.load_checkpoint``, ``cn.io.CheckpointSeries``), the provenance record
(``conatus.provenance.numerics``), the registry record and the HDF5 append (``cn.io.AnalysisFile``,
``mode="a"``). Before 0.1.1 each of them read its own subset and none read the data of the given
fields, so two forcings ``f = 1`` and ``f = 2`` shared a cache key and a checkpoint of one
restarted silently with the other.

:func:`computation_identity` (version :data:`IDENTITY_VERSION`) holds:

* ``model``: the name of the problem (the native model's name);
* ``equations``: a hash of the equations as compiled (kind, unknowns, left and right sides,
  symmetry subspace), independent of the parameter values; compared only when the resolution
  and the geometry agree (the tau lifts of the compiled equations carry the basis size and
  bounds, so a resolution change would also show as an equation change);
* ``parameters``: the value of every declared parameter;
* ``resolution``: the size of the basis along each coordinate;
* ``geometry``: the basis family and the bounds (or radius) along each coordinate;
* ``data``: every given field / bound coefficient by name, domain (hash of its bases), rank,
  shape, dtype and **content** (sha256 of the bytes the plan uses);
* ``functions``: every user pointwise function of the equations (``m.function``) by its code and
  the values it reads (closure cells, module globals, and the attributes it names of a user
  module or a user class, :func:`callable_identity`);
* ``numerics``: the numerical choices of a solver (:func:`stepping`: scheme, dt, start-up,
  time parameter, boundary-data convention, backends, dtype, ordering, reduced space, pivoting);
* ``undeclared``: the dependencies that cannot be hashed by content (a closure over an object, a
  data function of a mapped domain whose code reads one): a computation that has any is never
  given a cache key (refused loudly, never a silent hit).

A checkpoint records :func:`checkpoint_identity` (all of it but the numerics and ``undeclared``:
the numerics are compared by the solver itself, and a CPU checkpoint may restart on a GPU) in
``meta["identity"]`` (both formats), and a restart compares it with the solver it is loaded into.
Any difference is refused with the list of what differs, unless ``allow=`` names it: a parameter,
given-field or function name (``allow=("kappa",)``: continue this state at a new kappa, the
legitimate use) or one of the categories ``"parameters"``, ``"data"``, ``"functions"``,
``"model"``, ``"equations"``, ``"geometry"``. The resolution can never be allowed (the state would
be read in the wrong layout). An allowed difference is recorded: ``explain()`` prints it and every
later checkpoint carries it (``meta["restart_changes"]``). A checkpoint written before this
record (no ``identity``) is restarted with a warning, after comparing what it holds (the problem
name); one written by 0.1.0 (identity without ``data``) warns that its given fields were not
compared.
"""
from __future__ import annotations

import builtins
import hashlib
import inspect
import os
import random as _random_module
import sys
import threading
import types
import warnings
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from .._arrays import value_key  # noqa: F401  (moved to the base layer; importable here as before)
from ..errors import OptionError, did_you_mean

__all__ = ["IDENTITY_VERSION", "IDENTITY_KEYS", "ALLOWABLE", "IdentityWarning", "CheckpointWarning",
           "Undeclared", "array_digest", "value_key", "DYNAMIC_READS", "HIDDEN_STATE_READS", "observe_reads",
           "value_identity", "callable_identity", "digest", "equations_hash", "divergence_tau", "given_data",
           "user_functions", "history_operators", "stepping", "checkpoint_identity", "computation_identity", "allowable_names",
           "INCOMPARABLE", "unrecorded", "check_allow", "compare_identity"]

#: Version of the identity record (1: v0.1.0, without data, functions and numerics).
IDENTITY_VERSION = 2
#: The compared parts of a checkpoint's identity, in the order a mismatch lists them.
IDENTITY_KEYS = ("model", "resolution", "geometry", "equations", "parameters", "data", "functions")
#: Categories ``allow=`` accepts besides parameter, given-field and function names ("resolution"
#: is never allowed).
ALLOWABLE = ("parameters", "data", "functions", "model", "equations", "geometry", "start")
_DOC = "docs/site/guide/io.md"
#: Top-level packages whose code is identified by name and version, never walked: their
#: executed code is in the cache key's code fingerprint (numpy, scipy, conatus) or is a library.
_LIBRARIES = frozenset({"numpy", "scipy", "conatus", "cupy", "h5py", "cupyx", "mpi4py", "numba"})


class IdentityWarning(UserWarning):
    """A comparison of identities that could not be complete (a file written before the
    identity record held what is now compared): what could not be compared is named."""


class CheckpointWarning(IdentityWarning):
    """A restart from a checkpoint that cannot be fully checked (written before the identity
    record): what could not be compared is named."""


class Undeclared(Exception):  # noqa: N818 -- an internal signal, never raised to the user
    """A dependency of a computation that has no content hash (the message names it)."""


# ------------------------------------------------------------------------------- hashing helpers
def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def array_digest(a: Any) -> dict:
    """{shape, dtype, sha256} of an array's exact bytes (CuPy arrays copied to the host)."""
    if type(a).__module__.split(".")[0] == "cupy":
        a = a.get()
    a = np.ascontiguousarray(np.asarray(a))
    if a.dtype.hasobject:
        raise Undeclared("an array of Python objects")
    return {"shape": [int(s) for s in a.shape], "dtype": a.dtype.str, "sha256": _sha(a.tobytes())}


def _is_library(module: str | None) -> bool:
    """True for code identified by its module name and version: the standard library, the
    packages of :data:`_LIBRARIES`, and anything installed in a site-packages directory."""
    if not module:
        return False
    root = module.split(".")[0]
    if root in _LIBRARIES or root in sys.stdlib_module_names or root == "builtins":
        return True
    mod = sys.modules.get(root)
    path = str(getattr(mod, "__file__", "") or "")
    return "site-packages" in path or "dist-packages" in path


def _version(module: str | None) -> str | None:
    mod = sys.modules.get((module or "").split(".")[0])
    v = getattr(mod, "__version__", None)
    return None if v is None else str(v)


def _code_digest(code: types.CodeType) -> str:
    """sha256 of a code object (bytecode, names, constants, nested code), never of its source
    text: a function defined in a notebook or by exec() is identified too."""
    h = hashlib.sha256()
    h.update(code.co_code)
    h.update(repr((code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars)).encode())
    for c in code.co_consts:
        h.update(_const_text(c).encode())
    return h.hexdigest()


def _const_text(c: Any) -> str:
    """Deterministic text of a code constant (a frozenset's order depends on the hash seed)."""
    if isinstance(c, types.CodeType):
        return "code:" + _code_digest(c)
    if isinstance(c, (frozenset, set)):
        return "frozenset:" + ",".join(sorted(_const_text(x) for x in c))
    if isinstance(c, tuple):
        return "tuple:(" + ",".join(_const_text(x) for x in c) + ")"
    return f"{type(c).__name__}:{c!r}"


def global_names(code: types.CodeType) -> set[str]:
    """Names a code object (and the code nested in it: comprehensions, inner functions) looks up
    as globals. Attribute names (``np.sin`` -> ``sin``) are among them; a name that is not a
    global of the function is ignored by the caller."""
    out = set(code.co_names)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= global_names(c)
    return out


#: Names whose call or attribute reads state the identity cannot follow statically: a computed
#: attribute or global name (``getattr(cfg, "factor")``: the name is a string constant, not a
#: code name), the environment, files, and code built at run time. A function whose code (or
#: the code of a user function it calls) names one of them has an undeclared dependency, so it
#: is never given a cache key (earlier versions: ``getattr(cfg, 'factor')`` kept the key after
#: ``cfg.factor`` changed, a stale cache hit). Conservative: an attribute of the same name used
#: for something else (``obj.load``) refuses the cache too.
DYNAMIC_READS = frozenset({
    # computed attribute / global / name lookups
    "getattr", "hasattr", "vars", "globals", "locals", "__dict__", "__getattribute__",
    "attrgetter", "eval", "exec", "compile", "__import__", "import_module", "reload",
    # the environment
    "environ", "getenv", "environb",
    # files and other external input
    "open", "read_text", "read_bytes", "load", "loads", "loadtxt", "genfromtxt", "fromfile",
    "read_csv", "read_json", "read_hdf", "File", "urlopen", "input",
    "memmap", "fromregex", "loadmat", "whosmat", "read_parquet", "read_excel", "read_feather",
    "read_pickle", "read_table", "read_fwf", "read_sql", "open_dataset", "open_mfdataset",
    "open_zarr", "imread",
    # conatus's own readers of files and of the run registry (cn.io.read,
    # cn.io.latest and sim.restart inside a cached function returned the value of the first
    # file after the file changed); cn.runs.find and cn.runs.get are caught by object
    # (:func:`_resolved_reads`), their names being too common
    "read", "latest", "restart", "load_checkpoint", "read_checkpoint", "CheckpointSeries",
    "AnalysisFile", "load_field", "load_return", "read_arrays",
    # queries of the file system: sizes, dates, existence, directory listings
    "stat", "lstat", "getsize", "getmtime", "getatime", "getctime", "exists", "lexists",
    "isfile", "isdir", "islink", "ismount", "is_file", "is_dir", "is_symlink", "samefile",
    "listdir", "scandir", "iterdir", "walk", "glob", "iglob", "rglob", "readlink", "realpath",
    "abspath", "absolute", "resolve", "expanduser", "cwd", "home", "disk_usage", "access",
    # the state of the process: command line, working directory, process id, CPUs, host
    "argv", "orig_argv", "getcwd", "getcwdb", "getpid", "getppid", "sched_getaffinity",
    "cpu_count", "process_cpu_count", "getlogin", "gethostname", "getuid", "uname",
    # external processes (review H10: subprocess.run(['date', '+%N']) kept a cached value)
    "subprocess", "Popen", "check_output", "check_call", "getoutput", "getstatusoutput"})


def _dynamic_reads(code: types.CodeType) -> list[str]:
    """The names of :data:`DYNAMIC_READS` a code object (and the code nested in it) uses."""
    return sorted(global_names(code) & DYNAMIC_READS)


#: Names whose call reads hidden mutable state of a library: the global random generators of
#: NumPy (``np.random.random``, ``np.random.seed``, ...) and of the standard library
#: (``random.random``), and the clock or the operating system's entropy. Their result changes
#: with that state while the function's code, closure and globals do not, so a function that
#: uses one (as a global or an attribute, see :func:`_hidden_state_reads`) has no content
#: identity and is never given a cache key (earlier versions: a tracked ``draw()`` returning
#: ``np.random.random()`` came back from the cache after ``np.random.seed(2)`` with the value
#: drawn after ``seed(1)``). A generator built from a seed argument (``np.random.default_rng(seed)``)
#: is a pure function of that argument and is accepted; ``default_rng()``, ``RandomState()``,
#: ``Random()`` without a seed are refused. Conservative, like :data:`DYNAMIC_READS`: a user
#: attribute or global of the same name refuses the cache too.
HIDDEN_STATE_READS = frozenset({
    # global random generators (numpy.random legacy functions, the random module)
    "random", "rand", "randn", "randint", "random_integers", "random_sample", "ranf",
    "standard_normal", "standard_exponential", "seed", "get_state", "set_state", "getrandbits",
    "randrange", "gauss", "normalvariate", "shuffle", "permutation", "randbytes",
    # the clock and operating-system entropy
    "time", "time_ns", "perf_counter", "perf_counter_ns", "monotonic", "process_time", "now",
    "utcnow", "today", "urandom", "uuid1", "uuid4", "token_bytes", "token_hex", "token_urlsafe"})

#: Generator constructors that are pure functions of their seed argument, and only of it.
SEEDED_CONSTRUCTORS = frozenset({"default_rng", "RandomState", "Random", "SeedSequence",
                                  "Generator", "PCG64", "MT19937", "Philox", "SFC64"})
#: Methods of the global generators of NumPy and of the standard library
#: (``np.random.normal``, ``random.choice``): attributes of a state namespace that read its state.
_GLOBAL_GENERATOR_METHODS = frozenset(
    n for gen in (np.random.mtrand._rand, _random_module._inst) for n in dir(gen)
    if not n.startswith("_") and callable(getattr(gen, n)))
_LOADS = ("LOAD_ATTR", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_METHOD", "LOAD_DEREF", "LOAD_FAST",
          "LOAD_FAST_CHECK", "LOAD_CLOSURE", "IMPORT_FROM", "IMPORT_NAME")
_SKIP = ("PUSH_NULL", "CACHE", "PRECALL", "NOP", "EXTENDED_ARG")
#: Names (as written in code) and modules whose attributes of :data:`HIDDEN_STATE_READS` read
#: hidden state.
_STATE_NAMESPACES = frozenset({"random", "time", "datetime", "date", "os", "uuid", "secrets"})
_STATE_MODULES = frozenset({"numpy.random", "random", "time", "datetime", "os", "uuid", "secrets"})
#: Calls that start an external process, counted as attributes of ``subprocess`` or ``os``
#: (``sp.run`` for ``import subprocess as sp``; ``os.system``); not as bare globals, where
#: ``run`` would name the user's own functions. A bare global bound to one of them is caught by
#: :func:`_state_reader`.
_PROCESS_CALLS = frozenset({"run", "call", "Popen", "check_call", "check_output", "getoutput",
                            "getstatusoutput", "system", "popen", "execv", "execvp", "spawnv",
                            "spawnvp", "posix_spawn", "posix_spawnp"})
_PROCESS_NAMESPACES = frozenset({"subprocess", "os"})


def _hidden_state_reads(code: types.CodeType, g: Mapping | None = None) -> list[str]:
    """What in ``code`` (and nested code) reads hidden library state:

    * a name of :data:`HIDDEN_STATE_READS` loaded as a global (``from numpy.random import rand``;
      a global bound to a non-callable value, such as ``seed = 7``, is data and is not counted)
      or as an attribute of a state-holding namespace (:data:`_STATE_NAMESPACES`:
      ``np.random.random``, ``random.random``, ``time.time``; a global alias of one of those
      modules counts, through ``g``), and not used as a namespace on the way to another
      attribute (``np.random.default_rng`` uses ``random`` as a namespace). A method of a
      generator object (``rng.standard_normal``) is not one: the generator is a value the
      identity hashes or refuses;
    * a constructor of :data:`SEEDED_CONSTRUCTORS` called with no argument (``default_rng()``)."""
    import dis
    g = {} if g is None else g
    out = set()
    ins = [x for x in dis.get_instructions(code) if x.opname not in _SKIP]
    for i, x in enumerate(ins):
        if x.opname not in _LOADS or not isinstance(x.argval, str):
            continue
        nxt = ins[i + 1] if i + 1 < len(ins) else None
        prev = ins[i - 1] if i else None
        name = x.argval
        as_namespace = nxt is not None and nxt.opname in ("LOAD_ATTR", "LOAD_METHOD", "IMPORT_FROM")
        if name in HIDDEN_STATE_READS and not as_namespace:
            if x.opname in ("LOAD_GLOBAL", "LOAD_NAME", "IMPORT_FROM"):
                # a module global bound to data (``seed = 7``, ``time = np.linspace(...)``) is a
                # value the identity hashes, not a read of library state (review of lot N)
                if not (x.opname == "LOAD_GLOBAL" and name in g and not callable(g[name])):
                    out.add(name)
            elif x.opname in ("LOAD_ATTR", "LOAD_METHOD") and prev is not None and \
                    isinstance(prev.argval, str) and prev.opname in _LOADS and (
                        prev.argval in _STATE_NAMESPACES or getattr(
                            g.get(prev.argval), "__name__", None) in _STATE_MODULES):
                out.add(name)
        if (name in _GLOBAL_GENERATOR_METHODS and not as_namespace
                and x.opname in ("LOAD_ATTR", "LOAD_METHOD") and prev is not None
                and isinstance(prev.argval, str) and prev.opname in _LOADS and (
                    prev.argval in _STATE_NAMESPACES
                    or getattr(g.get(prev.argval), "__name__", None) in _STATE_MODULES)):
            out.add(name)
        if (name in _PROCESS_CALLS and x.opname in ("LOAD_ATTR", "LOAD_METHOD")
                and prev is not None and isinstance(prev.argval, str) and prev.opname in _LOADS
                and (prev.argval in _PROCESS_NAMESPACES
                     or getattr(g.get(prev.argval), "__name__", None) in _PROCESS_NAMESPACES)):
            out.add(f"{name} (an external process)")
        if name in SEEDED_CONSTRUCTORS and nxt is not None:
            after = ins[i + 2] if i + 2 < len(ins) else None
            if (nxt.opname.startswith("CALL") and (nxt.arg or 0) == 0) or (
                    nxt.opname == "LOAD_CONST" and nxt.argval is None and after is not None
                    and after.opname.startswith("CALL") and after.arg == 1):
                out.add(f"{name}() without a seed")
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= set(_hidden_state_reads(c, g))
    return sorted(out)


# --------------------------------------------------- reads observed while a computation runs
#: Audit events (PEP 578) that read external state: a file opened for reading, a directory
#: listed or globbed, a file mapped, a process started, a socket or a URL opened.
_READ_EVENTS = frozenset({"open", "os.listdir", "os.scandir", "glob.glob", "glob.glob/2",
                          "mmap.__new__", "subprocess.Popen", "os.system", "os.exec",
                          "os.posix_spawn", "os.spawn", "socket.connect", "urllib.Request"})
_OBSERVERS = threading.local()
_HOOKED = False


def _code_paths() -> tuple[str, ...]:
    """Directories whose files are code and installed data (the interpreter, site-packages, the
    conatus package): reading them is importing, not reading the computation's input."""
    import sysconfig
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs = {sys.prefix, sys.base_prefix, sys.exec_prefix, here,
            *(sysconfig.get_paths().get(k, "") for k in ("stdlib", "platstdlib", "purelib",
                                                          "platlib"))}
    return tuple(os.path.join(os.path.realpath(d), "") for d in dirs if d)


def _audit(event: str, args: tuple) -> None:
    """The audit hook: records the reads of the observers of the current thread. Never raises
    (an exception in an audit hook would fail the user's operation)."""
    stack = getattr(_OBSERVERS, "stack", None)
    if not stack or event not in _READ_EVENTS:
        return
    try:
        _record(event, args, stack)
    except Exception:  # noqa: BLE001 -- the hook must not break the read it observes
        for seen in stack:
            seen.reads.append(f"{event} (not decoded)")


def _record(event: str, args: tuple, stack: list) -> None:
    if event == "open":
        path, mode = (tuple(args) + (None, None))[:2]
        if not isinstance(path, (str, bytes, os.PathLike)):
            return                                  # a file descriptor: opened before
        mode = "r" if mode is None else str(mode)
        if not ("r" in mode or "+" in mode):
            return                                  # a write is an output, not an input
        path = os.fsdecode(path)
        if path.endswith((".py", ".pyc", ".so", ".pyd", ".pth")):
            return
        real = os.path.realpath(path)
        if real.startswith(_CODE_PATHS):
            return
        for seen in stack:
            if not real.startswith(seen.ignore):
                seen.reads.append(f"open({path!r})")
    else:
        what = args[0] if args else ""
        text = os.fsdecode(what) if isinstance(what, (str, bytes)) else what
        for seen in stack:
            seen.reads.append(f"{event}({text!r})")


_CODE_PATHS: tuple[str, ...] = ()


class observe_reads:  # noqa: N801 -- used as a context manager, like open
    """``with observe_reads(ignore=(dir,)) as seen: ...``: ``seen.reads`` lists the external
    reads made by the current thread inside the block (files opened for reading outside the
    interpreter, site-packages and conatus, directory listings, globs, memory maps, processes,
    sockets). The static scan (:func:`callable_identity`) works on names and known objects; a
    library function that opens a file under another name is seen here. Reads in
    other threads or processes are not seen, nor queries that raise no audit event (``os.stat``:
    those are refused by the static scan)."""

    def __init__(self, ignore: Iterable[str] = ()) -> None:
        self.reads: list[str] = []
        self.ignore = tuple(os.path.join(os.path.realpath(str(d)), "") for d in ignore)

    def __enter__(self) -> observe_reads:
        global _HOOKED, _CODE_PATHS
        if not _HOOKED:
            _CODE_PATHS = _code_paths()
            sys.addaudithook(_audit)                # cannot be removed: idle outside a block
            _HOOKED = True
        if not hasattr(_OBSERVERS, "stack"):
            _OBSERVERS.stack = []
        _OBSERVERS.stack.append(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        _OBSERVERS.stack.remove(self)


def value_identity(v: Any, what: str, seen: set[int] | None = None,
                   _active: set[int] | None = None) -> Any:
    """Content identity of a value a computation reads: data by content (numbers, strings,
    arrays and containers of them), modules, library functions and classes by name and version,
    user functions by :func:`callable_identity`. Anything else raises :class:`Undeclared`
    naming ``what``: its state cannot be hashed, so a computation reading it is never cached.
    A container that contains itself is undeclared too (identity review: it used to recurse
    until RecursionError, a crash instead of a refusal); ``_active`` holds the containers being
    walked."""
    from .._canonical import exact_hash, typed_sha256
    if exact_hash(v):
        # dict keys sorted (no order in the digest): identities without a tuple or a NumPy
        # scalar keep the digest that existing checkpoints hold
        return {"data": typed_sha256(v, ordered=False)}
    if isinstance(v, types.ModuleType):
        return {"module": v.__name__, "version": _version(v.__name__)}
    import enum
    if isinstance(v, enum.Enum):                       # an immutable member: by class and value
        return {"enum": f"{type(v).__module__}:{type(v).__qualname__}.{v.name}",
                "value": value_identity(v.value, f"{what}.value", seen, _active)}
    import functools
    if isinstance(v, (types.FunctionType, types.MethodType, types.BuiltinFunctionType,
                      np.ufunc, functools.partial, type)) or (
            callable(v) and callable(getattr(v, "__wrapped__", None))):
        return callable_identity(v, what, seen)
    if type(v) in (list, tuple) or (type(v) is dict and all(type(k) is str for k in v)):
        _active = set() if _active is None else _active
        if id(v) in _active:
            raise Undeclared(f"{what} contains itself (a recursive container has no content hash)")
        _active.add(id(v))
        try:
            if isinstance(v, dict):
                return {k: value_identity(x, f"{what}[{k!r}]", seen, _active)
                        for k, x in sorted(v.items())}
            items = [value_identity(x, f"{what}[{i}]", seen, _active) for i, x in enumerate(v)]
            return items if type(v) is list else {"tuple": items}
        finally:
            _active.discard(id(v))
    raise Undeclared(f"{what} is a {type(v).__name__}, which has no content hash")


_EXTERNAL: list[tuple[Any, str]] | None = None


def _external_readers() -> list[tuple[Any, str]]:
    """(callable, what it reads) for library and conatus callables whose result depends on the
    file system, the run registry or the state of the process. Compared by object,
    so an alias (``from os.path import getsize as size``, ``import scipy.io as sio``) is caught
    where the name scan sees another name. Built once; modules not yet imported are skipped and
    looked up again at the next call."""
    import glob
    import pathlib
    import shutil
    fs, proc = "the file system", "the state of the process"
    out: list[tuple[Any, str]] = []

    def add(objs: Iterable[Any], what: str) -> None:
        out.extend((getattr(o, "__func__", o), what) for o in objs if o is not None)
    p = os.path
    add((os.stat, os.lstat, os.listdir, os.scandir, os.walk, os.access, os.readlink,
         p.getsize, p.getmtime, p.getatime, p.getctime, p.exists, p.lexists, p.isfile, p.isdir,
         p.islink, p.ismount, p.samefile, p.realpath, p.abspath, p.expanduser,
         glob.glob, glob.iglob, shutil.disk_usage, np.memmap, np.fromregex),
        fs)
    P = pathlib.Path
    add((getattr(P, n, None) for n in ("stat", "lstat", "exists", "is_file", "is_dir",
                                       "is_symlink", "iterdir", "glob", "rglob", "walk",
                                       "read_text", "read_bytes", "open", "resolve", "absolute",
                                       "cwd", "home", "samefile", "readlink", "owner", "group",
                                       "expanduser")), fs)
    add((os.getcwd, os.getcwdb, os.getpid, os.getppid, getattr(os, "sched_getaffinity", None),
         os.cpu_count, getattr(os, "process_cpu_count", None), os.getlogin,
         getattr(os, "getuid", None), getattr(os, "uname", None)), proc)
    for mod, names, what in (("scipy.io", ("loadmat", "whosmat", "mmread", "readsav"), fs),
                             ("socket", ("gethostname",), proc), ("platform", ("node", "uname"), proc),
                             ("conatus.io", ("read", "latest", "read_checkpoint", "explain",
                                             "CheckpointSeries", "AnalysisFile"), fs),
                             ("conatus.runs", ("find", "get", "compare", "lineage",
                                               "to_dataframe", "reproduce", "Registry", "Run",
                                               "load_return"), "the run registry")):
        m = sys.modules.get(mod)
        if m is not None:
            add((getattr(m, n, None) for n in names), what)
    return out


_OPTIONAL_READER_MODULES = ("scipy.io", "socket", "platform", "conatus.io", "conatus.runs")
_EXTERNAL_LOADED: tuple[bool, ...] = ()


def _external_reader(fn: Any) -> str | None:
    """What ``fn`` reads when it is one of :func:`_external_readers` (None otherwise)."""
    global _EXTERNAL, _EXTERNAL_LOADED
    loaded = tuple(m in sys.modules for m in _OPTIONAL_READER_MODULES)
    if _EXTERNAL is None or loaded != _EXTERNAL_LOADED:  # a module imported since: rebuilt
        _EXTERNAL, _EXTERNAL_LOADED = _external_readers(), loaded
    f = getattr(fn, "__func__", fn)
    return next((what for obj, what in _EXTERNAL if f is obj), None)


def _resolved_reads(code: types.CodeType, g: Mapping | None) -> list[str]:
    """The attribute chains of ``code`` rooted at a global (``cn.runs.find``, ``sio.loadmat``,
    ``sys.argv``) that resolve, through modules and classes, to a reader of external state
    (:func:`_external_readers`, :data:`DYNAMIC_READS`). The name scan sees ``find``, a name too
    common to refuse; the object it names is a registry query."""
    import dis
    g = {} if g is None else g
    out: set[str] = set()
    ins = [x for x in dis.get_instructions(code) if x.opname not in _SKIP]
    for i, x in enumerate(ins):
        if x.opname not in ("LOAD_GLOBAL", "LOAD_NAME") or not isinstance(x.argval, str) \
                or x.argval not in g:
            continue
        obj, chain = g[x.argval], [x.argval]
        j = i + 1
        while (isinstance(obj, (types.ModuleType, type)) and j < len(ins)
               and ins[j].opname in ("LOAD_ATTR", "LOAD_METHOD")
               and isinstance(ins[j].argval, str)):
            try:
                obj = getattr(obj, ins[j].argval)
            except Exception:  # noqa: BLE001 -- an attribute that cannot be read: stop there
                break
            chain.append(ins[j].argval)
            j += 1
            what = (_external_reader(obj) if callable(obj) else
                    "the command line" if any(obj is a for a in (sys.argv, getattr(sys, "orig_argv", None))) else None)
            if what:
                out.add(f"{'.'.join(chain)} (reads {what})")
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            out |= set(_resolved_reads(c, g))
    return sorted(out)


def _state_reader(fn: Any) -> str | None:
    """What the library callable ``fn`` itself reads, whatever name the code calls it by (an alias
    such as ``from os import getenv as lookup`` has no name the code scan can see)."""
    ext = _external_reader(fn)
    if ext:
        return ext
    owner = getattr(fn, "__self__", None)
    if owner is np.random.mtrand._rand or owner is _random_module._inst:
        return "the state of a global random generator"
    if owner is os.environ or fn is os.getenv:
        return "the environment"
    if any(fn is f for f in (builtins.open, np.load, np.loadtxt, np.genfromtxt, np.fromfile)):
        return "a file"
    if getattr(fn, "__module__", None) == "subprocess" or any(
            fn is getattr(os, n, None) for n in ("system", "popen", "posix_spawn", "posix_spawnp")):
        return "an external process"
    if getattr(fn, "__module__", None) in ("time", "secrets", "uuid") or fn is os.urandom:
        if getattr(fn, "__name__", None) in HIDDEN_STATE_READS:
            return "the clock or the entropy of the system"
    return None


def callable_identity(fn: Any, what: str | None = None, seen: set[int] | None = None) -> dict:
    """Identity of a callable a computation depends on: a library function or class (numpy,
    scipy, the standard library, anything installed) by module, name and version; a user function
    by its code and by the content of every value it reads: its closure cells and the module
    globals its code names (followed into the user functions it calls). Two closures of one
    factory (``make(1)``, ``make(2)``) are two identities. Raises
    :class:`Undeclared` when one of those values has no content hash (an object, an empty cell):
    the computation then has an undeclared dynamic dependency."""
    seen = set() if seen is None else seen
    import functools
    # a Python wrapper (functools.wraps) is identified by its own code and closure, which hold
    # the function it wraps: unwrapping it dropped the decorator's parameters (``@scale(2)`` and
    # ``@scale(3)`` had one identity, identity review); a wrapper object without code
    # (functools.lru_cache) is identified by the function it wraps
    while (not isinstance(fn, (types.FunctionType, types.MethodType))
           and callable(getattr(fn, "__wrapped__", None))):
        fn = fn.__wrapped__
    name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or type(fn).__name__
    what = what or name
    reads = _state_reader(fn)
    if reads:
        raise Undeclared(f"{what}: {name} reads {reads}, which has no content hash; pass the "
                         "value or the seed as an argument")
    if isinstance(fn, functools.partial):
        return {"partial": callable_identity(fn.func, what, seen),
                "args": value_identity(list(fn.args), f"{what} (partial args)", seen),
                "keywords": value_identity(dict(fn.keywords), f"{what} (partial keywords)", seen)}
    module = getattr(fn, "__module__", None)
    if isinstance(fn, np.ufunc):
        return {"library": f"numpy.{fn.__name__}", "version": np.__version__}
    owner = getattr(fn, "__self__", None)
    if (isinstance(fn, (types.MethodType, types.BuiltinMethodType)) and owner is not None
            and not isinstance(owner, (types.ModuleType, type))):
        # a bound method reads its receiver (``data.sum``, ``spline.__call__``): the receiver's
        # content is part of the identity, whatever the library of the method (GPT review GL11:
        # library methods were identified by name alone, so a changed array or interpolant kept
        # the cache key); a receiver without a content hash makes the call uncacheable
        if isinstance(fn, types.MethodType):
            meth = callable_identity(fn.__func__, what, seen)
        else:
            cls = type(owner)
            meth = {"library": f"{cls.__module__}:{cls.__qualname__}.{fn.__name__}",
                    "version": _version(cls.__module__)}
        return {"method": meth, "self": value_identity(owner, f"{what} (bound object)", seen)}
    if isinstance(fn, type) or isinstance(fn, types.BuiltinFunctionType) or _is_library(module):
        if isinstance(fn, type) and not _is_library(module):
            # a user class: by the code of its methods (its state is not hashed: declared)
            try:
                return {"class": f"{module}:{name}",
                        "source_sha256": _sha(inspect.getsource(fn).encode())}
            except (OSError, TypeError):
                raise Undeclared(f"{what}: class {name} without source code") from None
        return {"library": f"{module}:{name}", "version": _version(module)}
    if isinstance(fn, types.MethodType):
        return {"method": callable_identity(fn.__func__, what, seen),
                "self": value_identity(fn.__self__, f"{what} (bound object)", seen)}
    code = getattr(fn, "__code__", None)
    if not isinstance(code, types.CodeType):
        raise Undeclared(f"{what} is a callable {type(fn).__name__} object, whose state has no "
                         "content hash")
    dyn = _dynamic_reads(code)
    if dyn:
        raise Undeclared(
            f"{what}: its code uses {', '.join(dyn)}, a read whose target is chosen at run time "
            "(a computed attribute or name, the environment or a file): what it reads has no "
            "content hash")
    resolved = _resolved_reads(code, getattr(fn, "__globals__", None))
    if resolved:
        raise Undeclared(
            f"{what}: its code calls {', '.join(resolved)}: what it reads has no content hash "
            "and can change while the code and its values do not; pass the data as an argument")
    hidden = _hidden_state_reads(code, getattr(fn, "__globals__", None))
    if hidden:
        raise Undeclared(
            f"{what}: its code uses {', '.join(hidden)}, which reads the hidden state of a "
            "library (a global random generator, the clock or the system's entropy): the result "
            "can change while the code and its values do not; pass the seed as an argument and "
            "build the generator from it (np.random.default_rng(seed))")
    out: dict[str, Any] = {"function": f"{module}:{name}", "code_sha256": _code_digest(code)}
    if id(fn) in seen:                                  # recursion: its code is enough
        return out
    seen.add(id(fn))
    cells = {}
    for var, cell in zip(code.co_freevars, fn.__closure__ or (), strict=False):
        try:
            v = cell.cell_contents
        except ValueError:
            raise Undeclared(f"{what}: closure variable {var!r} is not set yet") from None
        cells[var] = value_identity(v, f"{what}: closure variable {var!r}", seen)
        attrs = _user_reads(v, global_names(code), f"{what}: closure variable {var!r}", seen)
        if attrs:
            cells[var]["attributes"] = attrs
    if cells:
        out["closure"] = cells
    g = getattr(fn, "__globals__", {}) or {}
    names = global_names(code)
    reads = {}
    for n in sorted(names):
        # a module global that shadows a builtin (``max = 3.0``) is read like any other global
        # (identity review: every builtin NAME was skipped, so changing the shadowing value kept
        # the key); only the builtin object itself is left out
        if n in g and not (n in vars(builtins) and g[n] is vars(builtins)[n]):
            reads[n] = value_identity(g[n], f"{what}: global {n!r}", seen)
            attrs = _user_reads(g[n], names, f"{what}: global {n!r}", seen)
            if attrs:
                reads[n]["attributes"] = attrs
    if reads:
        out["globals"] = reads
    if getattr(fn, "__defaults__", None):
        out["defaults"] = value_identity(list(fn.__defaults__), f"{what}: default values", seen)
    if getattr(fn, "__kwdefaults__", None):
        out["kwdefaults"] = value_identity(dict(fn.__kwdefaults__), f"{what}: default values",
                                           seen)
    return out


def _user_reads(v: Any, names: set[str], what: str, seen: set[int]) -> dict:
    """Attributes a code object may read from ``v`` when ``v`` is mutable user state identified
    otherwise by name or source only: a user module (:func:`_module_reads`) or a user class
    (:func:`_class_reads`). Empty for anything else."""
    if isinstance(v, types.ModuleType) and not _is_library(v.__name__):
        return _module_reads(v, names, what, seen)
    if isinstance(v, type) and not _is_library(getattr(v, "__module__", None)):
        return _class_reads(v, names, what, seen)
    return {}


def _class_reads(cls: type, names: set[str], what: str, seen: set[int]) -> dict:
    """Content identity of the attributes of a USER class that a code object may read
    (``Cfg.A``: ``A`` is among the code's names). A class is identified by its source, which
    holds the values it was defined with, not the ones assigned later: ``Cfg.A = 3`` after
    ``Cfg.A = 1`` kept the key (a stale cache hit, the hole of :func:`_module_reads` for a class
    used as a namespace; identity review). Attributes are looked up along the user classes of
    the MRO; methods by :func:`callable_identity` (their code and the globals they read),
    properties by their accessors."""
    out: dict[str, Any] = {}
    mro = [k for k in cls.__mro__ if not _is_library(getattr(k, "__module__", None))]
    for a in sorted(names):
        if a.startswith("__"):
            continue
        members = getattr(cls, "__members__", None)        # an Enum: its members by name
        if isinstance(members, Mapping) and a in members:
            v = members[a]
        else:
            owner = next((k for k in mro if a in vars(k)), None)
            if owner is None:
                continue
            v = vars(owner)[a]
        where = f"{what}.{a}"
        if isinstance(v, (staticmethod, classmethod)):
            out[a] = callable_identity(v.__func__, where, seen)
        elif isinstance(v, property):
            out[a] = {"property": [None if f is None else callable_identity(f, where, seen)
                                   for f in (v.fget, v.fset, v.fdel)]}
        else:
            out[a] = value_identity(v, where, seen)
            sub = _user_reads(v, names, where, seen) if isinstance(v, type) and v is not cls \
                else {}
            if sub:
                out[a]["attributes"] = sub
    return out


def _module_reads(mod: types.ModuleType, names: set[str], what: str, seen: set[int],
                  depth: int = 0) -> dict:
    """Content identity of the attributes of a USER module that a code object may read
    (``cfg.A``: ``A`` is among the code's names). A user module is mutable state, not a library
    identified by its version: identifying it by name only let ``cfg.A = 3`` keep the key of
    ``cfg.A = 1`` (a stale cache hit, critic review of the identity lot). Every attribute of the
    module whose name the code uses is hashed (conservative: a name used for another purpose is
    hashed too); sub-modules of the user package are followed."""
    out: dict[str, Any] = {}
    for a in sorted(names):
        if a.startswith("__") or a not in vars(mod):
            continue
        v = vars(mod)[a]
        if isinstance(v, types.ModuleType):
            if _is_library(v.__name__) or depth >= 4:
                out[a] = value_identity(v, f"{what}.{a}", seen)
            else:
                out[a] = {"module": v.__name__,
                          "attributes": _module_reads(v, names, f"{what}.{a}", seen, depth + 1)}
        else:
            out[a] = value_identity(v, f"{what}.{a}", seen)
            if isinstance(v, type) and not _is_library(getattr(v, "__module__", None)):
                attrs = _class_reads(v, names, f"{what}.{a}", seen)
                if attrs:
                    out[a]["attributes"] = attrs
    return out


def digest(obj: Any) -> str:
    """sha256 of the canonical encoding of an identity (or of any part of one)."""
    from .._canonical import sha256_of
    return sha256_of(obj)


# --------------------------------------------------------------------------------- the parts
def equations_hash(problem: Any) -> str:
    """Hash of the equations as compiled: kind, unknown names and tensor signatures (in order:
    they lay out the state), both sides of every equation (in any order) and the symmetry
    subspace. Stable across processes, platforms and Python versions (sha256 of canonical
    structural keys; whitespace and the order of terms or equations do not change it). Parameter
    values are not part of it (``Parameter``'s structural key has the name only); the domains of
    the fields enter through the structural keys (size, bounds, dealiasing factor), which is why
    it is compared only at equal resolution and geometry, and why a change of the dealiasing
    factor shows as an equations change. The coefficient that the compiler gives the divergence tau
    (discretize/divergence_tau.py) is no part of the equations: it is read as 1 here, and compared by
    :func:`divergence_tau`."""
    h = hashlib.sha256()
    h.update(str(getattr(problem, "kind", "")).encode())
    for v in getattr(problem, "variables", ()):
        h.update(f"var:{v.name}:{len(v.tensorsig)}".encode())
    # the equations as a set: declaring them in another order is the same system (the state is
    # laid out by the unknowns, hashed in order above); each side's structural hash is a sha256 of
    # the canonical expression (sums and products sorted), never Python's salted hash()
    plain = getattr(problem, "plain_divergence_tau", {})
    for e in sorted(f"{plain.get(eq.lhs.structural_hash, eq.lhs).structural_hash}={eq.rhs.structural_hash}"
                    for eq in getattr(problem, "equations", ())):
        h.update(e.encode())
    sym = getattr(problem, "symmetry", None)
    if sym is not None:
        h.update(repr(sym).encode())
    return h.hexdigest()[:16]


def divergence_tau(problem: Any) -> str:
    """Digest of the left sides whose divergence tau has a coefficient other than 1, "" without any."""
    changed = sorted(getattr(problem, "plain_divergence_tau", {}))
    return digest(changed)[:16] if changed else ""


def _bases(plan: Any) -> list:
    dom = getattr(plan, "domain", None)
    return list(getattr(dom, "bases", ()) or ())


def given_data(plan: Any) -> tuple[dict, list[str]]:
    """(``{name: {domain, rank, shape, dtype, sha256}}``, undeclared) of every given field /
    bound coefficient of ``plan``: the data the plan uses (``_ncc_data``: grid values evaluated
    once by the plan, or coefficients on curvilinear plans; ``_ncc_src`` on a mapped plan, where a
    data function is identified by :func:`callable_identity`). An entry that cannot be hashed by
    content is listed in ``undeclared`` (and its entry says why)."""
    from ..reference.evaluate import FieldData
    src = getattr(plan, "_ncc_data", None)
    if src is None:
        src = getattr(plan, "_ncc_src", None) or {}
    out: dict[str, Any] = {}
    undeclared: list[str] = []
    for f, d in sorted(src.items(), key=lambda kv: getattr(kv[0], "name", str(kv[0]))):
        name = getattr(f, "name", str(f))
        dom = getattr(f, "domain", None)
        entry: dict[str, Any] = {
            "domain": _sha(repr(getattr(dom, "key", None)).encode())[:16],
            "rank": len(getattr(f, "tensorsig", ()) or ())}
        try:
            if isinstance(d, FieldData):
                entry.update(array_digest(d.data), layout=d.layout)
            elif callable(d) and not isinstance(d, np.ndarray) and not hasattr(d, "__array__"):
                entry["function"] = callable_identity(d, f"data of the given field {name}")
            else:
                entry.update(array_digest(d))
        except Undeclared as why:
            entry["undeclared"] = str(why)
            undeclared.append(f"given field {name}: {why}")
        out[name] = entry
    return out, undeclared


def user_functions(problem: Any) -> tuple[dict, list[str]]:
    """(``{name: identity}``, undeclared) of the user pointwise functions (``m.function``,
    ``conatus.ir.pointwise``) the equations call: their Python code is a dependency of the
    computation that the structural hash (the name only) does not see."""
    from ..ir import expr_algebra as A
    names = set()
    for eq in getattr(problem, "equations", ()):
        for side in (eq.lhs, eq.rhs):
            for e in side.walk():
                if isinstance(e, A.UnaryFunction) and A.is_user_function(e.func):
                    names.add(e.func)
    out: dict[str, Any] = {}
    undeclared: list[str] = []
    for key in sorted(names, key=lambda k: (A.display_name(k), k)):
        # by the user's name, not the registry key (g__2 depends on what the process declared
        # before: F105); the code below tells two functions named g apart
        f, deriv, parity = A._USER_FUNCS[key]
        n = A.display_name(key)
        try:
            out[n] = {"f": callable_identity(f, f"function {n}"), "parity": parity,
                      "derivative": None if deriv is None
                      else callable_identity(deriv, f"derivative of function {n}")}
        except Undeclared as why:
            out[n] = {"undeclared": str(why)}
            undeclared.append(f"function {n}: {why}")
    return out, undeclared


def _sparse_digest(A: Any) -> str | None:
    """Content hash of a sparse operator, or None when the system has none to read."""
    if A is None:
        return None
    try:
        A = A.tocsr(copy=True)
        A.sum_duplicates()
        A.eliminate_zeros()
        A.sort_indices()
    except AttributeError:
        return None
    return _sha(b"".join(np.ascontiguousarray(a).tobytes() for a in (A.indptr, A.indices, A.data)))


def history_operators(solver: Any) -> dict:
    """What the multistep history of ``solver`` is a history of: the mass matrix (M X), the linear
    operator (L X, CN family), the explicit right-hand side (F: its expressions in row order and
    the parameters, data and functions they read), and the row order of the equations."""
    system = getattr(solver, "system", None)
    host = getattr(system, "host", system)
    plan = getattr(solver, "plan", None)
    problem = getattr(plan, "problem", None)
    eqs = list(getattr(problem, "equations", ()))
    names = {f.name for eq in eqs for f in eq.rhs.free_fields()}
    pars = {p.name for eq in eqs for p in eq.rhs.free_parameters()}
    from ._describe import parameters_of
    values = parameters_of(solver)
    data, _ = given_data(plan)
    funcs, _ = user_functions(problem)
    rhs = {"rhs": [eq.rhs.structural_hash for eq in eqs],
           "parameters": {k: v for k, v in values.items() if k in pars},
           "data": {k: v for k, v in data.items() if k in names}, "functions": funcs}
    return {"M": _sparse_digest(getattr(host, "M", None)),
            "L": _sparse_digest(getattr(host, "L", None)), "F": digest(rhs),
            "rows": [f"{eq.lhs.structural_hash}={eq.rhs.structural_hash}" for eq in eqs]}


def _attr(obj: Any, name: str) -> Any:
    """``getattr`` that records a failure instead of raising (identity is read, never fails)."""
    try:
        return getattr(obj, name, None)
    except Exception as err:  # noqa: BLE001 -- a property that cannot be read is recorded
        return f"unreadable: {type(err).__name__}: {err}"


def stepping(solver: Any) -> dict:
    """The numerical choices of a time stepper that change its numbers: scheme, dt, start-up,
    time parameter, boundary-data convention (``bc_time`` as resolved), the backends of the
    solve and of F, dtype, ordering, reduced space, complexify / decouple, and the pivoting of a
    device system (the record called complete omitted several)."""
    system = getattr(solver, "system", None)
    host = getattr(system, "host", system)
    # the start convention (r051c2 item 1): recorded only when not the default, so
    # that records and cache keys of 'auto' runs keep their digest while 'as_given' and 'auto'
    # runs never share one (CNAB2 quench: 0.78 apart)
    start = _attr(solver, "start")
    extra = {"start": start} if start not in (None, "auto") else {}
    return {**extra, "scheme": _attr(solver, "scheme"), "dt": _attr(solver, "dt"),
            "startup": _attr(solver, "startup"),
            "startup_substeps": _attr(solver, "startup_substeps"),
            "time_parameter": _attr(solver, "time_parameter"),
            "bc_time": _attr(solver, "bc_time"),
            "backend": _attr(solver, "backend"), "f_backend": _attr(solver, "f_backend"),
            "ordering": _attr(host, "ordering"), "reduced_space": _attr(host, "reduced"),
            "complexify": _attr(host, "complexify"), "decouple": _attr(host, "decouple"),
            "pivot": _attr(system, "pivot"),
            "dtype": str(np.dtype(getattr(system, "dtype", np.float64)))}


def checkpoint_identity(solver: Any) -> dict:
    """The identity record a checkpoint carries: :func:`computation_identity` without the
    numerics (compared by the solver at restart; a CPU state may continue on a GPU) and without
    the list of undeclared dependencies."""
    ident = computation_identity(solver)
    return {k: v for k, v in ident.items() if k not in ("numerics", "undeclared")}


def computation_identity(obj: Any) -> dict:
    """The canonical identity of the computation of ``obj`` (a solver, or a plan): module
    docstring. JSON-safe; :func:`digest` gives its hash."""
    from ._describe import parameters_of
    solver = obj if hasattr(obj, "plan") and hasattr(obj, "scheme") else None
    plan = solver.plan if solver is not None else obj
    problem = getattr(plan, "problem", None)
    res, geo = {}, {}
    for b in _bases(plan):
        c = b.coord.name
        res[c] = int(b.size) if not isinstance(b.size, tuple) else [int(s) for s in b.size]
        g = [type(b).__name__]
        bounds = getattr(b, "bounds", None)
        if bounds is not None:
            g.append([float(x) for x in bounds])
        radius = getattr(b, "radius", None)
        if radius is not None and not callable(radius):
            g.append(float(radius))
        geo[c] = g
    data, und_d = given_data(plan)
    funcs, und_f = user_functions(problem)
    out = {"version": IDENTITY_VERSION,
           "model": str(getattr(problem, "name", "") or ""),
           "equations": equations_hash(problem),
           "parameters": parameters_of(solver if solver is not None else _PlanView(plan)),
           "resolution": res,
           "geometry": geo,
           "data": data,
           "functions": funcs,
           "undeclared": und_d + und_f}
    scaled = divergence_tau(problem)
    if scaled:                          # absent with coefficient 1: the record of earlier versions
        out["divergence_tau"] = scaled
    if solver is not None:
        out["numerics"] = stepping(solver)
    return out


class _PlanView:
    """A plan seen as a solver by :func:`conatus.io._describe.parameters_of` (``.plan``)."""

    def __init__(self, plan: Any) -> None:
        self.plan = plan


def allowable_names(solver: Any) -> list[str]:
    """Names ``allow=`` accepts besides the categories: parameters, given fields, functions."""
    from ._describe import parameters_of
    data, _ = given_data(solver.plan)
    funcs, _ = user_functions(getattr(solver.plan, "problem", None))
    return [*parameters_of(solver), *data, *funcs]


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"{complex(v[0], v[1]):g}"
    return repr(v)


def _data_text(name: str, a: dict | None, b: dict | None, there: str) -> str:
    """One line naming how the data of a given field differ (content, shape, dtype, domain)."""
    if a is None or b is None:
        return (f"given field {name}: {'absent' if a is None else 'present'} {there}, "
                f"{'absent' if b is None else 'present'} now")
    what = [k for k in ("domain", "rank", "shape", "dtype", "layout") if a.get(k) != b.get(k)]
    if what:
        return (f"given field {name}: its data differ ({', '.join(what)}: "
                + "; ".join(f"{a.get(k)!r} {there}, {b.get(k)!r} now" for k in what) + ")")
    if "sha256" in a and "sha256" in b:
        return (f"given field {name}: its data differ (same shape and dtype, other values: "
                f"sha256 {str(a['sha256'])[:12]} {there}, {str(b['sha256'])[:12]} now)")
    return f"given field {name}: its data differ (the data function or the values it reads)"


def _undeclared(entry: Any) -> str | None:
    """Why an identity entry of a given field or a function has no content hash, or None."""
    if not isinstance(entry, dict):
        return None
    why = entry.get("undeclared")
    if why is None and isinstance(entry.get("f"), dict):
        why = entry["f"].get("undeclared")
    return None if why is None else str(why)


#: Marker of an incomparable entry in the texts of :func:`_differences`.
INCOMPARABLE = "cannot be compared"


def _differences(old: dict, new: dict, there: str = "in the checkpoint", *,
                 incomparable: bool = True) -> list[tuple[str, str, str]]:
    """(allow key, category, text) of every difference between two identity records (``there``:
    where the old one comes from, for the texts).

    A given field or a user function has three outcomes: equal, different, or incomparable
    (either side reads a value without a content hash: the same record on both sides says
    nothing about the value read). An incomparable entry is listed like a difference (its text
    holds :data:`INCOMPARABLE` and does not depend on ``there``), so a restart refuses it unless
    ``allow=`` names it; earlier versions treated it as equal (review G13: a function closing
    over ``cfg.rate`` restarted with another rate and no word). ``incomparable=False`` leaves
    those entries out (used where the comparison that needed the allow was already made)."""
    out = []
    same_layout = old.get("resolution") == new.get("resolution") and \
        old.get("geometry") == new.get("geometry")
    for key in IDENTITY_KEYS:
        if key not in old or key not in new:
            continue
        a, b = old[key], new[key]
        if key == "parameters":
            for p in sorted(set(a) | set(b)):
                if a.get(p) != b.get(p):
                    out.append((p, "parameters", f"parameter {p}: {_fmt(a.get(p)) if p in a else '(absent)'}"
                                f" {there}, {_fmt(b.get(p)) if p in b else '(absent)'} now"))
        elif key in ("data", "functions"):
            word = "given field" if key == "data" else "function"
            for n in sorted(set(a) | set(b)):
                why = _undeclared(a.get(n)) or _undeclared(b.get(n))
                if why is not None and n in a and n in b:
                    if incomparable:
                        out.append((n, key, f"{word} {n}: {INCOMPARABLE} ({why}), so whether it "
                                    "changed is unknown"))
                    continue
                if a.get(n) == b.get(n):
                    continue
                if key == "data":
                    out.append((n, "data", _data_text(n, a.get(n), b.get(n), there)))
                else:
                    out.append((n, "functions", f"function {n}: its code or the values it reads "
                                "differ" if n in a and n in b else
                                f"function {n}: {'absent' if n not in a else 'present'} {there}, "
                                f"{'absent' if n not in b else 'present'} now"))
        elif key == "equations":
            if same_layout and a != b:
                out.append(("equations", "equations", f"equations: hash {a} {there}, "
                            f"{b} now (another equation, term or sign, or another dealiasing "
                            "factor)"))
        elif key in ("resolution", "geometry"):
            for c in sorted(set(a) | set(b)):
                if a.get(c) != b.get(c):
                    out.append((key, key, f"{key} along {c}: {a.get(c)!r} {there}, "
                                f"{b.get(c)!r} now"))
        elif a != b:
            out.append((key, key, f"{key}: {a!r} {there}, {b!r} now"))
    return out


def unrecorded(old: dict, new: dict) -> list[str]:
    """The parts of ``new`` an older identity record does not hold (so not compared), when they
    are not empty: e.g. the given-field data of a 0.1.0 checkpoint."""
    return [k for k in IDENTITY_KEYS if k not in old and new.get(k)]


def check_allow(allow: Any, params: Iterable[str], where: str) -> tuple[str, ...]:
    """``allow=`` as a tuple of names: parameter, given-field or function names
    (``params``: :func:`allowable_names`) or the categories of ALLOWABLE."""
    if allow is None or allow == ():
        return ()
    if isinstance(allow, str):
        allow = (allow,)
    try:
        names = tuple(str(a) for a in allow)
    except TypeError:
        raise OptionError(f"{where}(allow={allow!r})",
                          why="allow= lists what may differ between the checkpoint and this run",
                          fix="allow=('kappa',) (a parameter) or allow=('parameters',)",
                          doc=_DOC) from None
    params = list(params)
    for n in names:
        if n == "resolution":
            raise OptionError(f"{where}(allow=('resolution',))",
                              why="the state is a vector of spectral coefficients laid out for one "
                                  "resolution: read at another one it would be another state",
                              fix="restart at the resolution of the checkpoint, then interpolate "
                                  "explicitly (sim.grid(...) / initial(...) at the new N)", doc=_DOC)
        if n not in params and n not in ALLOWABLE:
            raise OptionError(f"{where}(allow=({n!r},)): {n!r} is neither a parameter, a "
                              "given field or a function of this run nor one of " + ", ".join(repr(a) for a in ALLOWABLE)
                              + "." + did_you_mean(n, [*params, *ALLOWABLE]),
                              why="allow= names what may differ between the checkpoint and this "
                                  "run; an unknown name would allow nothing and hide the typo",
                              fix="names of this run: " + (", ".join(params) or "(none)"),
                              doc=_DOC)
    return names


def compare_identity(meta: dict, solver: Any, allow: tuple[str, ...], where: str,
                     path: Any = None) -> list[str]:
    """Compare a checkpoint's identity with ``solver``; refuse what ``allow`` does not name.
    Returns the allowed differences (text, recorded by the caller)."""
    mine = checkpoint_identity(solver)
    old = meta.get("identity")
    src = f" {path}" if path is not None else ""
    if old is None:
        prob = meta.get("problem")
        if prob is not None and prob != mine["model"] and "model" not in allow:
            raise OptionError(
                f"{where}: the checkpoint{src} is a state of '{prob}', this run solves "
                f"'{mine['model']}'",
                why="a restart continues the state of the same problem; another model would "
                    "start from a state that is not its own",
                fix="restart from a checkpoint of this model, or allow=('model',) to continue this "
                    "state deliberately (recorded by explain())", doc=_DOC)
        warnings.warn(
            f"{where}: the checkpoint{src} was written before checkpoints recorded their model, "
            "equations, parameters, resolution and geometry: only the problem name and the "
            "numerics (scheme, dt, size of the state) were compared. Re-save it (sim.save(...)) "
            "after the restart to record them.", CheckpointWarning, stacklevel=4)
        return []
    missing = unrecorded(old, mine)
    if missing:
        warnings.warn(
            f"{where}: the checkpoint{src} was written before checkpoints recorded "
            + " and ".join({"data": "the data of the given fields",
                            "functions": "the user functions"}.get(k, k) for k in missing)
            + ": those were not compared (" + ", ".join(sorted(
                n for k in missing for n in mine[k])) + "). Re-save it (sim.save(...)) after "
            "the restart to record them.", CheckpointWarning, stacklevel=4)
    diffs = _differences(old, mine)
    refused = [t for key, cat, t in diffs if key not in allow and cat not in allow]
    if refused:
        moved = ""
        if any(key == "equations" and key not in allow for key, _c, _t in diffs):
            from ..ir.bases import AnnulusBasis
            from ..ir.tau_family import concerned_lifts
            if any(t.lam == level and level > (2 if isinstance(t.basis, AnnulusBasis) else 0) for t, level, _ in concerned_lifts(solver.plan.problem)):
                moved = (". The equations written by the user may be the same: Conatus 0.5.3 changed the "
                         "tau terms it adds to fourth-order equations such as dt(lap(q)) - "
                         "lap(lap(q)), because the earlier ones created false growing modes. If the "
                         "checkpoint comes from an earlier version, allow=('equations',) continues "
                         "it; a state that those modes had already spoiled is not repaired")
        raise OptionError(
            f"{where}: the checkpoint{src} is not a state of this run: " + "; ".join(refused),
            why="a restart continues the same problem; a checkpoint of another model, other "
                "equations, other parameters, other given data, another resolution or another "
                "box would continue silently as if it were this run's own state" + moved,
            fix=_fix(diffs, allow), doc=_DOC)
    changes = [t for _k, _c, t in diffs]
    if not changes and old.get("divergence_tau") != mine.get("divergence_tau"):
        # the equations agree and the state is theirs: continued, said once
        said = "the coefficient of the divergence tau differs (a choice of the discretization)"
        warnings.warn(
            f"{where}: the checkpoint{src} was written with another coefficient of the divergence tau, "
            "the discretization term that closes the continuity equation in the last wall mode. The "
            "equations are the same and the run continues; its numbers move at truncation level.",
            CheckpointWarning, stacklevel=4)
        changes.append(said)
    return changes


def _fix(diffs: list, allow: tuple[str, ...]) -> str:
    """The fix line of a refused restart: what to rebuild, or what ``allow=`` would name."""
    cats = [c for k, c, _ in diffs if k not in allow and c not in allow]
    if "resolution" in cats:
        return ("build the run at the resolution of the checkpoint (a state cannot be read at "
                "another N; interpolate explicitly with sim.grid(...) and initial(...))")
    keys = list(dict.fromkeys(k for k, c, _ in diffs if k not in allow and c not in allow))
    return ("rebuild the run with the model, equations, parameters, given data and box of the "
            "checkpoint, "
            "or name what may change deliberately: allow=(" + ", ".join(repr(k) for k in keys)
            + ("," if len(keys) == 1 else "") + ") (recorded by explain() and in every later "
            "checkpoint)")
