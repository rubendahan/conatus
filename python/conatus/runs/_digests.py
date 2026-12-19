"""Second comparison of :func:`conatus.runs.reproduce`: digests of the outputs read from the files.

``reproduce()`` decides "bit-for-bit identical" with ``_same`` on the value given back by the
loader of the record (``load_return``, ``npz_arrays``). That verdict came from the same code that
stores and reloads the outputs (health map 09/12: "reproduce() judges its own result"). This module
compares again by another route, and ``reproduce()`` reports identical only when both agree:

* each array is reduced to (dtype, shape, sha256 of its C-order bytes), read straight from the
  stored file (the HDF5 dataset of ``data.h5``, the arrays of ``state_end.npz`` with
  ``numpy.load``) and taken from the new output in memory;
* a scalar result is reduced to (type name, repr) of its value;
* a container contributes its type and its keys, in order.

The digests do not use ``load_return``, ``_same`` or ``_max_abs_diff``. With ``record=True`` the new
run's own files are compared with the original's in the same way (file against file).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from .._canonical import from_jsonable

__all__ = ["value_digests", "stored_return_digests", "npz_digests", "compare_digests",
           "array_digest_tuple", "ReproduceDisagreementWarning"]


class ReproduceDisagreementWarning(UserWarning):
    """The two comparisons of ``reproduce()`` (loaded values, digests of the stored files)
    disagree: the report says not identical and names both results."""


def array_digest_tuple(a: Any) -> tuple:
    """("array", dtype, shape, sha256 of the C-order bytes) of an array (host arrays only)."""
    return _array(a)


def _array(a: Any) -> tuple:
    a = np.asarray(a)
    return ("array", a.dtype.str, tuple(int(s) for s in a.shape),
            hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())


def _scalar(v: Any) -> tuple:
    return ("value", type(v).__name__, repr(v))


def value_digests(value: Any) -> dict[str, tuple]:
    """{path: digest} of a return value as a decorated call produced it (in memory)."""
    out: dict[str, tuple] = {}

    def walk(path: str, v: Any) -> None:
        if isinstance(v, dict):
            out[path + "#"] = ("dict", tuple(str(k) for k in v))
            for k, x in v.items():
                walk(f"{path}/{k}", x)
        elif isinstance(v, (list, tuple)):
            out[path + "#"] = (type(v).__name__, len(v))
            for i, x in enumerate(v):
                walk(f"{path}/{i}", x)
        elif isinstance(v, (np.ndarray, np.generic)):
            out[path] = _array(v)
        elif v is None:
            out[path] = ("none",)
        else:
            out[path] = _scalar(v)
    walk("", value)
    return out


def stored_return_digests(run: Any) -> dict[str, tuple] | str:
    """{path: digest} of the return value stored by ``run`` (``rec["returns"]``), arrays read from
    the datasets of ``data.h5``; or why it cannot be read (a string)."""
    layout = run.rec.get("returns") or {}
    kind = layout.get("kind")
    results = run.rec.get("results") or {}
    out: dict[str, tuple] = {}
    try:
        h5 = run._h5() if kind not in ("none", None) and _needs_h5(layout) else None
    except Exception as err:  # noqa: BLE001 -- reported as the reason, never raised
        return f"data.h5 unreadable ({type(err).__name__}: {err})"
    try:
        def one(path: str, item: dict) -> None:
            if "result" in item:
                out[path] = _scalar(from_jsonable(results[item["result"]]))
                return
            g = h5[f"fields/{item['field']}"]
            keys = sorted(g.keys(), key=int)
            out[path] = _array(g[keys[-1]][()])
        if kind == "none":
            out[""] = ("none",)
        elif kind == "value":
            one("", layout["item"])
        elif kind == "dict":
            order = layout.get("order", list(layout["items"]))
            out["#"] = ("dict", tuple(order))
            for k in order:
                one(f"/{k}", layout["items"][k])
        elif kind in ("tuple", "list"):
            out["#"] = (kind, len(layout["items"]))
            for i, item in enumerate(layout["items"]):
                one(f"/{i}", item)
        else:
            return f"return value not stored ({layout.get('why', kind)})"
    except Exception as err:  # noqa: BLE001 -- a missing dataset or result: reported
        return f"stored return unreadable ({type(err).__name__}: {err})"
    finally:
        if h5 is not None:
            h5.close()
    return out


def _needs_h5(layout: dict) -> bool:
    items = ([layout.get("item")] if layout.get("kind") == "value"
             else list((layout.get("items") or {}).values()) if layout.get("kind") == "dict"
             else list(layout.get("items") or []))
    return any(i and "field" in i for i in items)


def npz_digests(path: Any) -> dict[str, tuple] | str:
    """{array name: digest} of a stored state (``state_end.npz``) read with ``numpy.load``
    (no pickled objects), its ``meta`` entry reduced to t and iteration; or why it cannot be read."""
    try:
        with np.load(path, allow_pickle=False) as d:
            out = {}
            for k in d.files:
                if k == "meta":
                    meta = json.loads(str(d[k]))
                    out["meta"] = ("meta", repr(meta.get("t")), repr(meta.get("iteration")))
                else:
                    out[k] = _array(d[k])
            return out
    except Exception as err:  # noqa: BLE001 -- reported as the reason
        return f"{path} unreadable ({type(err).__name__}: {err})"


def compare_digests(a: dict | str, b: dict | str, what: str) -> tuple[bool, str]:
    """(identical, one line saying what differs) of two digest maps (a string: unreadable)."""
    if isinstance(a, str) or isinstance(b, str):
        return False, f"{what}: not compared ({a if isinstance(a, str) else b})"
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    if not diff:
        return True, f"{what}: identical ({len(a)} entries, sha256 of the bytes of every array)"
    shown = ", ".join(k or "(value)" for k in diff[:6]) + (", ..." if len(diff) > 6 else "")
    return False, f"{what}: DIFFERENT in {shown}"
