"""Reuse of assembled operators between two ``simulate()`` of the same model (P1).

Building a simulation is dominated by the assembly of the implicit operators: the sparse ``L`` and
``M`` of every Fourier group (``Plan.matrices``; about 1.3 s for Rayleigh-Benard at 64 x 32, more
than the compile, the factorisation or a few hundred steps). A parameter sweep or a notebook cell
run twice paid it each time (P1). ``Model.simulate`` now keeps the assembled
group matrices of its last :data:`PLAN_CACHE_SIZE` builds and copies them into the next plan
when nothing that enters them changed.

What is reused, and what is not:

* reused: the full-space ``GroupMatrices`` (``L``, ``M``, row and column labels) of each group,
  copied (never shared: a solver may scale its own copy), and the NCC expansion reports;
* reused: the group assembled again with its variable coefficients at rounding distance
  (``Plan._at_rounding_distance``; read, never modified, so shared). What it says about the answer
  is computed again, with its warning: it depends on ``dt``;
* always rebuilt: the compiled IR problem (cheap, and it evaluates every data callable again),
  the plan object, the time-stepper factorisation (it depends on ``scheme`` and ``dt``), the
  explicit right-hand side, the state.

Reuse is decided in two steps.

1. The key (:func:`plan_key`): the compiled left-hand sides themselves (structure, constants,
   domains, resolution, dealiasing and the declaration behind every user function name), the values
   the plan holds for its parameters (bit-exact: ``float.hex``, with the type), its NCC options, a
   SHA-256 digest of every given-field data array as evaluated by *this* compilation, and the model
   as written (geometry object, unknowns, equations, operators, conditions, declared values).
2. The coefficients (:func:`_coefficients`): no key can describe what a function will return (its
   closure, a global variable, an attribute of an object, a default argument, a random number). So
   every coefficient that entered the stored matrices is kept with them, and a build with the same
   key evaluates each of them again on its own grids: the matrices are reused only when all are
   equal bit for bit. A function that returns something else, whatever the reason, is a new build;
   one that differs at every call (random, time of day) is never reused.

Anything that cannot be digested (a data function kept unevaluated, a non-Cartesian plan, a mapped
domain) disables the reuse for that build, and ``sim.explain()`` says why. ``CN_PLAN_CACHE=0`` disables it
everywhere. Nothing is ever reused silently: ``sim.explain()`` prints whether the operators were
built or reused, and from which key.

Backends and dtypes: what is kept is the host (SciPy) assembly of the plan, before any backend or
precision choice (``IVPSolver`` builds its own CPU or GPU system from copies), so one entry serves
CPU and GPU runs alike and is never a device array. A declared callable enters the key by identity
and the key holds a reference to it, so a collected function's ``id`` cannot be reused by another.
The store of a model is guarded by a lock (two threads may build simulations of one model).
"""
from __future__ import annotations

import dataclasses
import hashlib
import numbers
import os
import threading
from collections import OrderedDict
from typing import Any

import numpy as np

from .._arrays import value_key
from ..ir.expr_base import Expr

__all__ = ["PLAN_CACHE_SIZE", "plan_key", "plan_for", "remember", "clear"]

PLAN_CACHE_SIZE = 2      # operator sets kept per model (LRU); each holds a copy of every L and M
_LOCK = threading.RLock()  # guards every model's store (OrderedDict moves are not thread-safe)


class _Uncacheable(Exception):
    """Raised by the key builder: this build is not reused (the message says why)."""


def _num(v: Any) -> Any:
    """Bit-exact, hashable form of a number (``float.hex``), or the value itself."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v).hex()
    if isinstance(v, (complex, np.complexfloating)):
        return (complex(v).real.hex(), complex(v).imag.hex())
    return None


def _values(params: Any, what: str) -> tuple:
    """Hashable form of parameter values: name, type (a float32 multiplies in its own precision)
    and exact value; a value without an exact form is refused."""
    out = []
    for k, v in sorted(dict(params or {}).items()):
        n = _num(v)
        if n is None and v is not None:
            if not isinstance(v, numbers.Rational):      # repr() of an array rounds its entries
                raise _Uncacheable(f"{what} {k} of type {type(v).__name__} cannot be compared")
            n = (int(v.numerator), int(v.denominator))
        out.append((k, type(v).__name__, n))
    return tuple(out)


def _digest(v: Any, what: str) -> Any:
    """Hashable digest of a declared value or of evaluated data."""
    n = _num(v)
    if n is not None or v is None or isinstance(v, bool):
        return ("n", n)
    if isinstance(v, str):
        return ("s", v)
    if isinstance(v, (tuple, list)):
        return ("t", tuple(_digest(x, what) for x in v))
    data = getattr(v, "data", None) if not isinstance(v, np.ndarray) else v
    if isinstance(data, np.ndarray) or isinstance(v, np.ndarray):
        a = np.ascontiguousarray(data if data is not None else v)
        if a.dtype.hasobject:
            raise _Uncacheable(f"{what} holds Python objects")
        h = hashlib.sha256(a.view(np.uint8).reshape(-1).tobytes() if a.size else b"").hexdigest()
        return ("a", a.shape, a.dtype.str, getattr(v, "layout", None), h)
    if callable(v):                       # declared callables: identity; their data is digested
        try:                              # from the compiled NCC data (see plan_key). The object
            hash(v)                       # itself, not id(v): the key keeps it alive, so its id
        except TypeError:                 # cannot be recycled by another function
            raise _Uncacheable(f"{what} is an unhashable callable") from None
        return ("f", v)
    raise _Uncacheable(f"{what} of type {type(v).__name__} cannot be compared")


def plan_key(comp: Any, plan: Any, ncc_kw: dict) -> tuple:
    """Key of the operators of ``comp`` (a ``Compiled``) discretized as ``plan``: see the module
    docstring. The data of the given fields is digested as the plan evaluated it on its grids
    (``plan._ncc_data``: callables are called again by every build). Raises ``_Uncacheable`` with
    the reason when the build cannot be compared."""
    m = comp.model
    if getattr(m.geometry, "terrain", None) is not None:
        raise _Uncacheable("mapped domain (terrain)")
    pb = plan.problem
    held = {p.name: p.value for eq in pb.equations for p in eq.lhs.free_parameters()}
    operators = (type(pb).__name__, tuple(v._key for v in pb.variables),
                 tuple((eq.lhs._key, None if eq.domain is None else eq.domain.key)
                       for eq in pb.equations),
                 _values(held, "parameter"), _values(plan.params, "parameter"),
                 repr(plan.ncc_cutoff), repr(plan.ncc_tail_tol), plan.assembly)
    ncc = []
    data = getattr(plan, "_ncc_data", None)
    if data is None:
        raise _Uncacheable("the plan keeps no evaluated given-field data")
    for f, d in sorted(data.items(), key=lambda kv: str(kv[0])):
        if callable(d):
            raise _Uncacheable(f"the data of {f} is a function evaluated lazily")
        ncc.append((str(f), _digest(d, f"data of {f}")))
    conds = tuple((c.boundary, c.text, c.unknown, _digest(c.value, f"value at {c.boundary}"),
                   _digest(c.into, "into")) for c in m.conditions)
    givens = tuple((g.name, getattr(g, "rank", 0), _digest(g.value, f"given {g.name}"))
                   for g in m.givens)
    return (operators, id(m.geometry),
            tuple((u.name, u.rank, u.role) for u in m.unknowns),
            tuple(m.eqs), tuple(x[3] for x in m.macros), tuple(sorted(m.functions)),
            conds, givens, m.eig, repr(m.eig_growth),
            _values(m.params, "parameter"), _values(comp.overrides, "parameter"),
            tuple(sorted((str(k), repr(v)) for k, v in comp.N.items())),
            tuple(sorted((str(k), repr(v)) for k, v in comp.dealias.items())),
            tuple(sorted((k, repr(v)) for k, v in ncc_kw.items())),
            tuple(ncc))


def _coefficients(plan: Any) -> tuple:
    """((expression, component), bits) of every non-constant coefficient that ``plan`` evaluated
    while it assembled its matrices (``Plan._ncc_coeffs`` evaluates each once and keeps it, and
    every coefficient of the operators goes through it): what the matrices were built from."""
    return tuple((k, value_key(v)) for k, v in plan._cache.items()
                 if isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], Expr))


def _same_coefficients(plan: Any, coeffs: tuple) -> bool:
    """True when every stored coefficient, evaluated again by ``plan``, has the same bits. The
    values stay in ``plan``: if they differ, its assembly uses these, not a second evaluation. An
    evaluation that fails is left to the assembly, which refuses it with its own message."""
    for (f, comp), bits in coeffs:
        try:
            if value_key(plan._ncc_coeffs(f, comp)) != bits:
                return False
        except Exception:  # noqa: BLE001 -- raised again, in its place, by the assembly
            return False
    return True


def _store(model: Any) -> OrderedDict:
    with _LOCK:
        st = model.__dict__.get("_plan_cache")
        if st is None:
            st = OrderedDict()
            object.__setattr__(model, "_plan_cache", st)
        return st


def _copy(gm: Any) -> Any:
    return dataclasses.replace(gm, L=gm.L.copy(), M=gm.M.copy())


def plan_for(comp: Any, ncc_kw: dict) -> tuple[Any, str, Any]:
    """``(plan, note, key)``: a fresh plan of ``comp``, seeded with the operators of an earlier
    identical build when there is one. ``note`` is the ``explain()`` line; ``key`` is None when
    the build is not cacheable."""
    from ..discretize.plan import Plan
    plan = comp.discretize(**ncc_kw)
    if os.environ.get("CN_PLAN_CACHE", "1") == "0":
        return plan, "operators assembled (reuse disabled: CN_PLAN_CACHE=0)", None
    if type(plan) is not Plan:
        return plan, (f"operators assembled (not kept for reuse: {type(plan).__name__}; "
                      "Cartesian plans only)"), None
    try:
        key = plan_key(comp, plan, ncc_kw)
    except _Uncacheable as why:
        return plan, f"operators assembled (not kept for reuse: {why})", None
    with _LOCK:
        st = _store(comp.model)
        near = [(k, e) for k, e in reversed(st.items())
                if k[0] == key and e["geometry"] is comp.model.geometry]
    # user code runs here, outside the lock
    hit = next(((k, e) for k, e in near if _same_coefficients(plan, k[1])), None)
    if hit is None:
        why = ("a coefficient has new values since the last one with this text; " if near else "")
        return plan, (f"operators assembled ({why}kept for reuse by the next identical simulate(); "
                      f"cache of {PLAN_CACHE_SIZE} per model)"), key
    entry = hit[1]
    with _LOCK:
        if hit[0] in st:
            st.move_to_end(hit[0])
        entry["hits"] += 1
    for k, gm in entry["groups"].items():  # the entry's matrices are never modified: copy outside
        plan._cache[k] = _copy(gm)
    plan._cache.update(entry["rounded"])
    plan.ncc_reports.update(entry["ncc_reports"])
    return plan, (f"operators reused from an earlier simulate() of this model ({len(entry['groups'])}"
                  f" groups, {entry['mib']:.1f} MiB; same equations, conditions, data, parameters, "
                  "functions, N and dealiasing; the factorisation for this scheme and dt is new)"), key


def _rounded(plan: Any) -> dict:
    """The matrices of ``plan`` with its coefficients at rounding distance."""
    return {k: v for k, v in plan._cache.items() if isinstance(k, tuple) and k[0] == "rounded"}


def remember(comp: Any, plan: Any, key: Any) -> None:
    """Keep a copy of the assembled group matrices of ``plan`` under ``key`` and the coefficients
    they were built from (LRU)."""
    if key is None:
        return
    key = (key, _coefficients(plan))
    with _LOCK:
        st = _store(comp.model)
        if key in st:
            st.move_to_end(key)
            # judged again with another reduced=, or with a warning at this dt
            st[key]["rounded"] = {**st[key]["rounded"], **_rounded(plan)}
            return
    groups = {k: _copy(v) for k, v in plan._cache.items()
              if isinstance(k, tuple) and len(k) == 2 and k[0] == "full"}
    if not groups:
        return
    mib = sum(g.L.data.nbytes + g.L.indices.nbytes + g.M.data.nbytes + g.M.indices.nbytes
              for g in groups.values()) / 2 ** 20
    with _LOCK:
        st[key] = {"geometry": comp.model.geometry, "groups": groups, "rounded": _rounded(plan),
                   "ncc_reports": dict(plan.ncc_reports), "mib": mib, "hits": 0}
        while len(st) > PLAN_CACHE_SIZE:
            st.popitem(last=False)


def clear(model: Any) -> None:
    """Drop the operators kept by ``model`` (they are also dropped with the model)."""
    with _LOCK:
        _store(model).clear()
