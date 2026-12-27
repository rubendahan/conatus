"""One version of every user callable per computation.

What a user function returns can change for reasons no key can see: its closure, a global variable,
an attribute, a random generator. The callables that enter a discretized problem (the data of the
given fields, right-hand sides and conditions, the functions of ``m.function``) are therefore called
through this module, which knows their values:

* a :class:`Session` lasts one computation (``plan.solve()``). Each function is evaluated once per
  argument and the value is used wherever that call appears again, so the matrix and the right-hand
  side of one solve cannot hold two versions of a function, random ones included;
* a :class:`Record` stays with what was built (the operators of a plan, the steady residual of a
  base) and holds the calls that entered it. ``record.same(session)`` evaluates each of them again
  and compares the results bit for bit: what was built is used again only when all are equal.

Outside a session and a record a callable is called directly (time stepping).
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

from ._arrays import is_device, value_key

__all__ = ["Held", "Record", "Session", "call", "one_session", "recorded", "shared", "sourced"]

_SOURCE: ContextVar[Any] = ContextVar("conatus_call_source", default=None)


def call(f: Callable, *args: Any) -> Any:
    """``f(*args)``, from the current session or record when there is one."""
    source = _SOURCE.get()
    return f(*args) if source is None else source.value(f, args)


def sourced(f: Callable) -> Callable:
    """``f`` itself outside a session or a record, else the function that goes through it."""
    return f if _SOURCE.get() is None else functools.partial(call, f)


def _copy(v: Any) -> Any:
    """A private copy of an argument or a result (the caller, or the function, may write in it)."""
    if isinstance(v, (tuple, list)):
        return type(v)(_copy(x) for x in v) if type(v) in (tuple, list) else v
    if isinstance(v, np.ndarray) or is_device(v):
        return v.copy(order="K")                     # same memory layout
    if isinstance(v, np.generic) or not hasattr(v, "__array__"):
        return v
    # another container (pandas, xarray, ...): its own copy, which takes no ``order``
    return v.copy() if callable(getattr(v, "copy", None)) else np.array(v)


def _bits(v: Any) -> Any:
    """Hashable exact form of an argument or a result. Python objects have none: never equal."""
    if isinstance(v, (tuple, list)):
        return tuple(_bits(x) for x in v)
    a = v if is_device(v) else np.asarray(v)     # not host_array: a pandas Series has a get() too
    return object() if a.dtype.hasobject else value_key(a)


def _identity(f: Callable) -> tuple:
    """The object, or the object and function of a bound method (a new object at each access). By
    ``id``: the entry keeps ``f`` alive, and a user's ``__eq__`` is not asked."""
    me, func = getattr(f, "__self__", None), getattr(f, "__func__", None)
    return (id(f),) if me is None or func is None else (id(me), id(func))


def _evaluate(f: Callable, args: tuple) -> Any:
    token = _SOURCE.set(None)                    # a computation inside f is another one
    try:
        return f(*_copy(args))
    finally:
        _SOURCE.reset(token)


class Session:
    """The calls of one computation: each made once."""

    def __init__(self) -> None:
        self._calls: dict[tuple, tuple] = {}         # key -> (f, arguments, result)

    def value(self, f: Callable, args: tuple, source: Any = None) -> Any:
        """The result of ``f(*args)`` in this computation (a copy); a call it does not hold is made
        now, or taken from ``source``."""
        key = (_identity(f), _bits(args))
        hit = self._calls.get(key)
        if hit is None or _identity(hit[0]) != key[0]:     # a copied record: ids of other objects
            out = _evaluate(f, args) if source is None else source.value(f, args)
            hit = self._calls[key] = (f, _copy(args), _copy(out))
        return _copy(hit[2])

    @contextmanager
    def use(self) -> Iterator[Session]:
        """Callables go through this object in the ``with`` block."""
        token = _SOURCE.set(self)
        try:
            yield self
        finally:
            _SOURCE.reset(token)


class _Recording:
    """The calls made while a record is filled: from the record, else from the source in use
    around it, and kept."""

    def __init__(self, record: Record, around: Any) -> None:
        self.record, self._around = record, around

    def value(self, f: Callable, args: tuple) -> Any:
        return self.record.value(f, args, self._around)


class Record(Session):
    """The calls whose results entered something that is kept. A call it does not hold is taken from
    the session (or the record) in use around :meth:`recording`."""

    @contextmanager
    def recording(self) -> Iterator[Record]:
        """Callables go through this record in the ``with`` block."""
        source = _SOURCE.get()
        if getattr(source, "record", None) is self:
            yield self
            return
        token = _SOURCE.set(_Recording(self, source))
        try:
            yield self
        finally:
            _SOURCE.reset(token)

    def same(self, session: Session) -> bool:
        """True when every recorded call returns the same bits in ``session``. A function that
        raises has changed: what is built again raises in its place."""
        for f, args, out in list(self._calls.values()):
            try:
                if _bits(session.value(f, args)) != _bits(out):
                    return False
            except Exception:  # noqa: BLE001 -- raised again by the build that follows
                return False
        return True


class Held:
    """The calls of a record, for arguments at rounding distance: the value of the nearest call of the same
    function, which is not called again. What a function returns is data, known to its own rounding; a
    random one has only the values already drawn. Nothing is added to the record."""

    def __init__(self, record: Record) -> None:
        self._record = record

    def value(self, f: Callable, args: tuple) -> Any:
        """The recorded result of ``f`` for the arguments nearest to ``args``; ``f(*args)`` when it has none."""
        near = [(_distance(old, args), i, out) for i, (g, old, out) in enumerate(self._record._calls.values())
                if _identity(g) == _identity(f)]
        best = min(near, default=(math.inf, 0, None), key=lambda x: x[:2])
        return _copy(best[2]) if best[0] < math.inf else _evaluate(f, args)

    @contextmanager
    def recording(self) -> Iterator[Held]:
        """Callables go through this object in the ``with`` block."""
        token = _SOURCE.set(self)
        try:
            yield self
        finally:
            _SOURCE.reset(token)


def _distance(a: tuple, b: tuple) -> float:
    """Largest difference between two lists of arguments; inf when they do not compare."""
    if len(a) != len(b):
        return math.inf
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        try:
            if np.shape(x) != np.shape(y):
                return math.inf
            d = float(np.max(np.abs(np.asarray(x) - np.asarray(y)), initial=0.0))
        except (TypeError, ValueError):
            return math.inf
        if not math.isfinite(d):
            return math.inf
        worst = max(worst, d)
    return worst


@contextmanager
def shared() -> Iterator[Session]:
    """The session in use, else a new one, for the ``with`` block: a discretization and the solve that
    follows it are one computation when a caller has opened the session around both."""
    source = _SOURCE.get()
    if isinstance(source, Session):
        yield source
    else:
        with Session().use() as session:
            yield session


def one_session(f: Callable) -> Callable:
    """The whole call is one computation: a random right-hand side is drawn once by ``m.solve()``."""
    @functools.wraps(f)
    def run(*args: Any, **kw: Any) -> Any:
        with shared():
            return f(*args, **kw)
    return run


def recorded(method: Callable) -> Callable:
    """Method of a plan that evaluates its operator: the calls go to ``self._calls``."""
    @functools.wraps(method)
    def run(self: Any, *args: Any, **kw: Any) -> Any:
        with self._calls.recording():
            return method(self, *args, **kw)
    return run
