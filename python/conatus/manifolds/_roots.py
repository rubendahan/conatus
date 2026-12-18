"""Sign-change brackets of a sampled scalar function, with the two-roots-per-interval check.
Shared by :func:`~conatus.manifolds.poincare_crossings` and
:func:`~conatus.manifolds.scan_connection`.

A test of the signs at the two ends of an interval misses two roots inside it. For every
interval without a sign change, the parabolas through the samples at three neighbouring points
(the interval and the point before it, the interval and the point after it) are formed. When a
vertex lies inside the interval and the parabola bends towards zero there, the function is
evaluated at the vertex and, while it keeps the sign of the ends, at up to ``PAIR_SEARCH`` further
vertices of successive parabolic interpolation towards its extremum. A value of the other sign
splits the interval into two brackets. When the first parabola predicted the other sign and no
evaluation confirmed it, the interval is reported to the caller. The sign tests compare signs,
never a product (a product of two values below 1e-154 underflows to 0).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Scan:
    """``brackets``: (a, b, g(a), g(b)) with a sign change or a zero at b, in increasing order;
    ``pairs``: intervals where two roots were found at a confirmed vertex; ``unconfirmed``:
    intervals where a predicted pair was not confirmed."""
    brackets: list = field(default_factory=list)
    pairs: list = field(default_factory=list)
    unconfirmed: list = field(default_factory=list)


def changes_sign(a: float, b: float) -> bool:
    """[a, b] holds a root for the end-sign test: a != 0 and (b = 0 or the signs differ). A zero
    at the left end belongs to the previous interval."""
    return a != 0.0 and (b == 0.0 or (a < 0) != (b < 0))


#: evaluations of successive parabolic interpolation towards an extremum inside one interval
PAIR_SEARCH = 4


def _vertex(x3, g3):
    """Abscissa, value and curvature c2 of the vertex of the parabola through three points
    (None if they are on a line)."""
    x0, x1, x2 = x3
    g0, g1, g2 = g3
    d01, d12 = (g1 - g0) / (x1 - x0), (g2 - g1) / (x2 - x1)
    c2 = (d12 - d01) / (x2 - x0)
    if c2 == 0 or not np.isfinite(c2):
        return None
    c1 = d01 - c2 * (x0 + x1)                     # g = g0 + d01 (x - x0) + c2 (x - x0)(x - x1)
    xv = -c1 / (2 * c2)
    gv = g0 + d01 * (xv - x0) + c2 * (xv - x0) * (xv - x1)
    return float(xv), float(gv), float(c2)


def _other_sign(v: float, side: float) -> bool:
    return v == 0.0 or (v < 0) != (side < 0)


def _search(evaluate, i, lo, mid, hi, side):
    """Successive parabolic interpolation towards the extremum of g between lo and hi (points
    (x, g); mid is the first vertex, evaluated). Returns a point of the other sign, or None."""
    for _ in range(PAIR_SEARCH):
        if not np.isfinite(mid[1]):
            return None
        if _other_sign(mid[1], side):
            return mid
        v = _vertex((lo[0], mid[0], hi[0]), (lo[1], mid[1], hi[1]))
        if v is None or not lo[0] < v[0] < hi[0] or v[2] * side <= 0 or v[0] == mid[0]:
            return None
        new = (v[0], evaluate(i, v[0]))
        if not np.isfinite(new[1]):
            return None
        if abs(new[1]) < abs(mid[1]) or _other_sign(new[1], side):
            if new[0] < mid[0]:
                hi = mid
            else:
                lo = mid
            mid = new
        elif new[0] < mid[0]:
            lo = new
        else:
            hi = new
    return mid if np.isfinite(mid[1]) and _other_sign(mid[1], side) else None


def sign_brackets(x, g, evaluate: Callable[[int, float], float] | None = None, *,
                  valid=None) -> Scan:
    """Brackets of a sign change of g between consecutive samples x (increasing), plus the pairs
    of roots inside one interval found by evaluating ``evaluate(i, x)`` (the function at x inside
    interval i) at parabola vertices (module doc). Without ``evaluate`` every pair a parabola
    predicts is unconfirmed. ``valid`` (bool per sample): intervals and parabolas use valid
    samples only."""
    x = np.asarray(x, float)
    g = np.asarray(g, float)
    ok = np.ones(len(x), bool) if valid is None else np.asarray(valid, bool)
    out = Scan()
    for i in range(len(x) - 1):
        if not (ok[i] and ok[i + 1]):
            continue
        a, b = g[i], g[i + 1]
        if changes_sign(a, b):
            out.brackets.append((x[i], x[i + 1], a, b))
            continue
        if a == 0.0 or b == 0.0:
            continue
        best = None
        for k in (i - 1, i):                      # triples (i-1, i, i+1) and (i, i+1, i+2)
            if k < 0 or k + 2 >= len(x) or not ok[k:k + 3].all():
                continue
            v = _vertex(x[k:k + 3], g[k:k + 3])
            # a vertex inside the interval, the parabola bending towards zero there
            if v is None or not x[i] < v[0] < x[i + 1] or v[2] * a <= 0:
                continue
            if best is None or np.sign(a) * v[1] < np.sign(a) * best[1]:   # furthest towards 0
                best = v
        if best is None:
            continue
        predicted = _other_sign(best[1], a)
        hit = None
        if evaluate is not None:
            first = (best[0], evaluate(i, best[0]))
            hit = _search(evaluate, i, (x[i], a), first, (x[i + 1], b), a)
        if hit is None:
            if predicted:
                out.unconfirmed.append((x[i], x[i + 1]))
            continue
        out.pairs.append((x[i], x[i + 1]))
        out.brackets.append((x[i], hit[0], a, hit[1]))
        if hit[1] != 0.0:                         # a zero vertex is one (double) root
            out.brackets.append((hit[0], x[i + 1], hit[1], b))
    return out
