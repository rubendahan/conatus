"""Primitive-period check shared by the orbit finders (one rule since 0.5.1).

An orbit found at period T may be k laps of an orbit of period T/k: the state at T/k then equals
the state at 0 (up to the symmetry the finder allows). Three finders asked that question with three
scales: the collocation orbits divided the distance by the excursion of the orbit about its mean,
the 1-D ECS and the shooting finders by the norm of the state. With the norm of the state, an orbit
of small excursion about a large state (a mean of 1e9, or a residual of 1e-10 relative to the state)
read as repeated: its distance at T/k, compared with the size of the state, was below the accuracy
of the solve whatever k.

The rule here, used by the three finders:

* ``excursion`` = max_j ‖u_j − ū‖ over samples u_j of the period, ū their mean: the size of what
  changes along the orbit (a shift of the origin of the state does not change it);
* ``band``: the absolute accuracy of the states (the accuracy of the solve times the size it is
  relative to);
* the orbit is k laps when d_k, the aligned distance between the state at T/k and the state at 0,
  is below ``band``; when the excursion itself is not above ``band`` the question cannot be answered
  at this accuracy and the answer is "not judged" (k = 1, said in the note), never "repeated".
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

__all__ = ["excursion", "repetitions"]


def excursion(states: Sequence[Any], active: Callable[[Any], Any] | None = None) -> float:
    """max_j ‖u_j − ū‖ of the samples (``active``: the entries that count, e.g. a subspace)."""
    U = np.array([np.asarray(active(u) if active is not None else u) for u in states])
    if U.shape[0] == 0:
        return 0.0
    U = U.reshape(U.shape[0], -1)
    return float(np.linalg.norm(U - U.mean(axis=0), axis=1).max())


def repetitions(distance: Callable[[int], tuple[float, Any]], ks: Iterable[int], *,
                excursion: float, band: float) -> tuple[int, Any, list[tuple[int, float]], str]:
    """(k, info of k, [(k, d_k / excursion)], note).

    ``distance(k)`` -> (d_k, info): the aligned distance between the state at T/k and the state at
    0 (absolute, same norm as ``excursion``) and what the alignment found (e.g. a reflection).
    k is the largest of ``ks`` with d_k < ``band``, 1 when there is none or when the excursion is
    not above ``band`` (not judged)."""
    ks = list(ks)
    if not ks:
        return 1, None, [], "primitive-period check: no k to test"
    if not excursion > band:
        return 1, None, [], (f"primitive-period check: NOT JUDGED: the excursion of the orbit about "
                             f"its mean, {excursion:.3e}, is not above the accuracy of the states, "
                             f"{band:.3e} (a repetition cannot be told from one lap)")
    found, info_found, meas = 1, None, []
    for k in ks:
        d, info = distance(k)
        meas.append((k, d / excursion))
        if d < band:
            found, info_found = k, info
    note = ("primitive-period check: d_k / excursion = "
            + ", ".join(f"k = {k}: {r:.1e}" for k, r in meas)
            + f" vs accuracy / excursion = {band / excursion:.1e} (excursion {excursion:.3e} "
            "about the mean of the orbit)")
    return found, info_found, meas, note
