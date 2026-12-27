"""How far apart the sizes of the equations of a group are, whatever the time step (0.5.3).

The bordered elimination of an implicit solve (core/include/conatus/banded.hpp) sets the boundary rows apart. When an
unknown is written in an extreme unit, the equations that hold it have coefficients of very different sizes, and
solves with some right-hand sides can then lose digits that row pivoting over the whole system often keeps, the transposed ones
most. The check solves do not see it: their two right-hand sides come out right. The spread says which groups to look at
(``SPREAD_LIMIT``, runtime/banded.py), before any solve; timestep/spread_probe.py then measures them.

Measure. The largest entry of each (equation, unknown) block of |M| + s |L| is fitted by 1 / (r_equation c_unknown),
least squares on the logarithms. A unit changes one c and an equation multiplied by a factor changes one r, but r also
holds the time step, which weighs the equations without a time derivative: the spread of r is therefore the least over s, read
on a grid of powers of two: it is too large by up to 0.55 decades, by an amount that changes with the unit of time. The exact least
value leaves out groups that do lose digits (``SPREAD_LIMIT`` was set on this one). A
derivative brings a factor N at most to the blocks of ordinary equations: log10 N is taken off. One number per group,
from M and L alone, computed once: whether a group is looked at does not depend on the time steps."""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["equation_spread"]

#: The weights s of L beside M over which the spread is the least: every power of two of 1e-21 to 1e21.
WEIGHTS = np.exp2(np.arange(-70, 71))
#: Groups fitted together: bounds the memory (one array of groups x blocks x weights).
TOGETHER = 512


def _blocks(A: Any, group: np.ndarray, equation: np.ndarray, unknown: np.ndarray, shape: tuple) -> np.ndarray:
    """Largest |entry| of every (group, equation, unknown) block of the block-diagonal matrix ``A``."""
    A = A.tocoo()
    out = np.zeros(int(np.prod(shape)))
    np.maximum.at(out, np.ravel_multi_index((group[A.row], equation[A.row], unknown[A.col]), shape), np.abs(A.data))
    return out.reshape(shape[0], -1)


def equation_spread(M: Any, L: Any, group: np.ndarray, equation: np.ndarray, unknown: np.ndarray, n_wall: int) -> np.ndarray:
    """Per group, the spread of the sizes of its equations in decades, least over the time step, less log10 of the
    number of modes ``n_wall`` (module docstring). ``M``, ``L``: the block-diagonal matrices of all groups; ``group``,
    ``equation``: of each row; ``unknown``: of each column."""
    n_groups, ne, nv = (int(k.max(initial=-1)) + 1 for k in (group, equation, unknown))
    m, l = (_blocks(X, group, equation, unknown, (n_groups, ne, nv)) for X in (M, L))
    out = np.zeros(n_groups)
    patterns, of = np.unique((m > 0) | (l > 0), axis=0, return_inverse=True)
    for k, pattern in enumerate(patterns):
        at = np.flatnonzero(pattern)
        if not at.size:
            continue
        eq, rows = np.unique(at // nv, return_inverse=True)
        cols = np.unique(at % nv, return_inverse=True)[1]
        E = np.zeros((at.size, eq.size + int(cols.max()) + 1))
        E[np.arange(at.size), rows] = E[np.arange(at.size), eq.size + cols] = 1.0
        fit = -np.linalg.pinv(E)[:eq.size]                       # log10 of the blocks -> log10 r
        members = np.flatnonzero(of.reshape(-1) == k)
        for some in np.split(members, range(TOGETHER, members.size, TOGETHER)):
            size = np.log10(np.maximum(m[np.ix_(some, at)][:, :, None], l[np.ix_(some, at)][:, :, None] * WEIGHTS))
            r = np.einsum("eb,gbw->gew", fit, size)
            out[some] = np.ptp(r, axis=1).min(axis=1)
    return out - np.log10(max(1, n_wall))
