"""Helpers of the run registry: file digests, atomic writes, file locks, dict diffs. The JSON-safe
encoding and the canonical hashing of values are in ``conatus._canonical``.

Nothing here touches the computation: these functions only transform values that the caller has
already handed to the registry, and every conversion is lossless or declared (a value that cannot
be stored exactly is stored as a tagged summary, never silently rounded).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# The value encoding and hashing moved to the base layer (conatus._canonical); importable from
# here as before, for the registry modules and the branches written against this path.
from .._canonical import (INLINE_ARRAY_MAX, array_sha256, canonical, from_jsonable,  # noqa: F401
                          from_typed, is_exact, is_typed_exact, jsonable, sha256_of, typed_jsonable,
                          typed_sha256)


def file_sha256(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def slug(name: str) -> str:
    """File-name-safe short form of a run name (the id keeps it readable)."""
    s = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return (s or "run")[:40]


def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON next to ``path`` then ``os.replace`` (atomic on POSIX, also on CephFS): a reader
    sees the old file or the new one, never a half-written one."""
    # O_EXCL with a random name: a link planted at a predictable name is never followed
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(obj, indent=1, sort_keys=True, default=str))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


class FileLock:
    """Exclusive advisory lock (``fcntl.flock``) on ``path`` for read-modify-write of one run's
    record by several processes (status changes). Blocking, but only ever taken outside the
    computation (status changes after a run, or by the writer thread)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fd: int | None = None

    def __enter__(self) -> FileLock:
        import fcntl
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc: Any) -> None:
        import fcntl
        if self.fd is not None:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"a": {"b": 1}} -> {"a.b": 1} (lists kept as values). Used by diffs of nested records."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping) and v and not ({"complex"} == set(v) or "ndarray" in v
                                                 or {"str"} == set(v)):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def diff_dicts(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """{changed: {k: [a, b]}, only_a: {k: a}, only_b: {k: b}} on flattened mappings."""
    fa, fb = flatten(a), flatten(b)
    return {"changed": {k: [fa[k], fb[k]] for k in sorted(fa.keys() & fb.keys()) if fa[k] != fb[k]},
            "only_a": {k: fa[k] for k in sorted(fa.keys() - fb.keys())},
            "only_b": {k: fb[k] for k in sorted(fb.keys() - fa.keys())}}
