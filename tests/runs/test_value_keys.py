"""Identity keys of arrays (cleanliness audit 11/11, item 7).

* In-memory cache keys: ``conatus._arrays.value_key`` holds shape, dtype and bytes. The raw
  ``tobytes()`` keys it replaces (ImexIntegrator history guard, ECS and pipe flow-map caches,
  shooting stage cache, sphere NCC memo) gave the same key to a reshaped array and to a complex
  vector and the real vector of its interleaved parts.
* Persisted digests (stored runs, checkpoints, cache keys on disk) must not change when the helpers
  are merged later: golden values, with the expected bytes written out here.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from conatus._arrays import value_key
from conatus.io._identity import array_digest

A = np.arange(6, dtype=np.float64).reshape(2, 3)
A_SHA = "84a6e8b7afdd286a48ab0aab2c72227fff91a935b0489e633018914bd01693cd"   # sha256 of A's bytes


def test_value_key_separates_shape_dtype_and_reinterpretation():
    z = np.array([1 + 2j, 3 - 4j])
    r = np.array([1.0, 2.0, 3.0, -4.0])
    assert z.tobytes() == r.tobytes()                 # the collision of the raw keys
    assert value_key(z) != value_key(r)
    assert A.tobytes() == A.reshape(3, 2).tobytes()
    assert value_key(A) != value_key(A.reshape(3, 2)) != value_key(A.ravel())
    i = np.arange(4, dtype=np.int64)
    assert value_key(i) != value_key(i.view(np.float64))
    assert value_key(np.asfortranarray(A)) == value_key(A)          # same numbers, same key
    assert value_key(A.copy()) == value_key(A)


def test_persisted_array_digests_are_unchanged():
    from conatus.adjoint.checkpoints import array_digest as adj_digest
    from conatus._canonical import array_sha256
    assert hashlib.sha256(A.tobytes()).hexdigest() == A_SHA
    assert array_digest(A) == {"shape": [2, 3], "dtype": "<f8", "sha256": A_SHA}
    assert array_sha256(A) == A_SHA
    assert array_sha256(np.asfortranarray(A)) == A_SHA
    assert adj_digest(A) == A_SHA


def test_persisted_typed_digest_is_unchanged():
    from conatus._canonical import typed_sha256
    v = (1, 2.5, np.float32(3))
    expected = json.dumps({"t": [1, {"f": "0x1.4000000000000p+1"},
                                 {"n": ["float32", {"f": "0x1.8000000000000p+1"}]}]},
                          sort_keys=True, separators=(",", ":")).encode()
    assert typed_sha256(v) == hashlib.sha256(expected).hexdigest() \
        == "73437cf86106cb38e555a7017520248b10c4b2006e7c7489fa1ca5310e3fafec"


def test_persisted_state_digest_is_unchanged():
    from conatus.runs.keys import state_digest
    X, m1, f1 = A[0].copy(), A[1].copy(), 2 * A[1]
    s = SimpleNamespace(X=X, _MXh=[m1], _Fh=[f1], t=0.25, iteration=3, _t0=0.0, _it0=0)
    h = hashlib.sha256()
    for a in (X, m1, f1):
        h.update(b"(3,)float64")
        h.update(a.tobytes())
    h.update(repr(((0.25).hex(), 3, (0.0).hex(), 0, 1)).encode())
    assert state_digest(s) == h.hexdigest()
