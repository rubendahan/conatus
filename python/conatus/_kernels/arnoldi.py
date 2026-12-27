"""Reproducible Arnoldi (ARPACK) calls: a fixed start vector and an order of the eigenvalues that
rounding does not decide.

``scipy.sparse.linalg.eigs`` without ``v0`` draws its start vector from the operating system's
entropy: two identical calls then differ in the last bits, and eigenvalues equal up to rounding in
the sorting key (a conjugate pair about a real target, a double eigenvalue) came back in another
order, so an index chosen from one call named another mode in the next."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["TIE_TOL", "start_vector", "tie_order", "nearest_first", "largest_first"]

#: Two sorting keys closer than TIE_TOL times the largest |eigenvalue| tie: their difference is the
#: rounding of the eigenvalue solve, and the next key decides. Fixed, not the Arnoldi tolerance: a
#: loose one would tie eigenvalues that differ.
TIE_TOL = 1e-12


def start_vector(n: int, dtype: Any = float) -> np.ndarray:
    """Start vector of every Arnoldi call of size ``n``: normal deviates of a fixed seed (complex
    for a complex operator). Random, not constant: a constant vector is orthogonal to the odd
    modes of a problem symmetric under reflection, which would then not be found."""
    rng = np.random.default_rng(0)
    v = rng.standard_normal(n)
    return v + 1j * rng.standard_normal(n) if np.issubdtype(dtype, np.complexfloating) else v


def tie_order(keys: Sequence[np.ndarray], width: float) -> np.ndarray:
    """Indices that sort by ``keys[0]`` (increasing); entries closer than ``width`` to their
    neighbour tie, and ties are sorted by ``keys[1]``, then by the next key."""
    def part(idx: np.ndarray, level: int) -> np.ndarray:
        if level == len(keys) or idx.size < 2:
            return idx
        k = np.asarray(keys[level], dtype=float)
        idx = idx[np.argsort(k[idx], kind="stable")]
        cuts = np.flatnonzero(np.diff(k[idx]) > width) + 1
        return np.concatenate([part(p, level + 1) for p in np.split(idx, cuts)])
    return part(np.arange(np.asarray(keys[0]).size), 0)


def nearest_first(w: np.ndarray, target: complex) -> np.ndarray:
    """Order of the eigenvalues ``w`` by distance to ``target``; at equal distance the larger
    imaginary part first, then the larger real part."""
    w = np.asarray(w)
    return tie_order((np.abs(w - target), -w.imag, -w.real),
                     TIE_TOL * max(abs(target), float(np.abs(w).max(initial=0.0))))


def largest_first(w: np.ndarray, rank: np.ndarray) -> np.ndarray:
    """Order of the eigenvalues ``w`` by decreasing ``rank`` (their real part, their modulus); at
    equal rank the larger imaginary part first, then the larger real part."""
    w = np.asarray(w)
    return tie_order((-np.asarray(rank), -w.imag, -w.real),
                     TIE_TOL * float(np.abs(w).max(initial=0.0)))
