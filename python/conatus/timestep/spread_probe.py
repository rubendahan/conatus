"""Which elimination solves a group whose equations are of very different sizes (0.5.3).

The bordered elimination can lose the digits of some right-hand sides of such a group (timestep/equation_spread.py) while its
two check solves come out right. A group whose spread reaches ``SPREAD_LIMIT`` is therefore probed at each factorisation:
six more solves in each direction (plain and transposed), whose solutions, of size 1 in balanced units, are known. When one of
them is off by more than ``PROBE_LIMIT``, the group is also factored with row pivoting over the whole system, and the
elimination of smaller probe error is kept. That one can lose digits too: from ``PROBE_WARNED`` on the user is warned
(runtime/banded.py, ``warn_probed``). A group that the check solves already gave to row pivoting is probed for this warning
only, and keeps its elimination. The groups of smaller spread are not touched and cost nothing more.

Measured on random systems drawn anew after the constants were set. Of 40 390 that the bordered elimination keeps, 432 had a
solve off by more than 1e-6 and ten times the error of a dense pivoted elimination; 56 are left; the choice, which serves both directions, made one solve of a run wrong (1.5e-4, warned) for an
adjoint that it repaired. Of 7148 of spread 3 or more already pivoted, 199 are wrong. All those left have a probe error above ``PROBE_WARNED``; most systems
above it are right. In an independent sample of other models, 79 of the 422 solves of a run that still failed had no warning: the
probes take the largest error over all unknowns together, and one much smaller than the others can be lost. To let the pivoted ones change back was tried: it repaired one system and spoilt one, of 2299."""
from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import numpy as np

from ..discretize.equation_scale import equilibration_factors
from ..runtime.banded import PROBE_LIMIT, SPREAD_LIMIT, BorderedBandedBatch, Probed, max_scaling

__all__ = ["bordered_probes", "settle"]

#: Seed and number of the draws of the fixed solutions (those of the measurements above; two of the eight are used).
SEED, DRAWS, USED = 7, 8, 2


@functools.lru_cache(maxsize=32)
def _solutions(n: int, complex_: bool) -> np.ndarray:
    """The six solutions of size ``n``, one per row: two normal, two of random signs, the first two decaying with the row."""
    rng = np.random.default_rng(SEED)
    normal, signs = rng.standard_normal((DRAWS, n)), np.sign(rng.standard_normal((DRAWS, n)))
    if complex_:
        normal = normal + 1j * rng.standard_normal((DRAWS, n))
    x = np.concatenate([normal[:USED], signs[:USED], normal[:USED] * (1.0 + 20.0 * np.arange(n) / n)**-4])
    x.flags.writeable = False
    return x


class _Probes:
    """The right-hand sides of the systems ``at`` of a batch of matrices, and the errors of a solver on them."""

    def __init__(self, mats: Sequence, at: Sequence[int], dtype) -> None:
        self.at, self.shape, self.dtype = np.asarray(at, int), (len(mats), mats[0].shape[0]), dtype
        self.x = _solutions(self.shape[1], np.dtype(dtype).kind == "c")
        self.size = np.abs(self.x).max(1)
        self.sides = []
        factors = [equilibration_factors(mats[i], max_scaling) for i in at]
        for transpose in (False, True):
            c = np.stack([d if transpose else c for d, c in factors])               # units of the solution
            b = np.stack([(mats[i].T if transpose else mats[i]) @ (u * self.x).T for i, u in zip(at, c, strict=True)])
            self.sides.append((transpose, c, b))

    def errors(self, solve: Callable) -> np.ndarray:
        """Per system, the largest error over the six solves: (plain, transposed)."""
        out = np.zeros((self.at.size, 2))
        for side, (transpose, c, b) in enumerate(self.sides):
            for k, x in enumerate(self.x):
                rhs = np.zeros(self.shape, dtype=self.dtype)
                rhs[self.at] = b[:, :, k]
                off = np.abs(solve(rhs, transpose=transpose)[self.at] / c - x).max(1) / self.size[k]
                out[:, side] = np.maximum(out[:, side], np.where(np.isfinite(off), off, np.inf))
        return out


def settle(batch: BorderedBandedBatch, mats: Sequence, spreads: Sequence[float], solve: Callable | None = None,
           factored: Sequence | None = None) -> None:
    """Probe the systems of ``batch`` whose spread reaches ``SPREAD_LIMIT``, and give each the elimination that does better
    (module docstring); ``batch.probed`` says what was found. ``mats``: the matrices; ``solve``: the solver in use when it does more
    than ``batch.solve`` (it calls it); ``factored``: the matrices that ``batch`` factors, when they are scaled ones."""
    at = [i for i, s in enumerate(spreads) if s >= SPREAD_LIMIT]
    if not at:
        return
    checked = np.array([batch.verdicts[i].pivoted for i in at])         # by the check solves: warned, not moved
    solve, factored = solve or batch.solve, mats if factored is None else factored
    probes = _Probes(mats, at, batch.dtype)
    bordered = kept = probes.errors(solve)
    moved = np.zeros(len(at), bool)
    doubtful = ~checked & (bordered.max(1) > PROBE_LIMIT)
    if doubtful.any():
        first = batch.factors
        whole = np.zeros(len(mats), bool)
        whole[probes.at[doubtful]] = True
        batch.factors = batch.factorise(factored, whole)
        pivoted = probes.errors(solve)
        moved = doubtful & (pivoted.max(1) < bordered.max(1))
        kept = np.where(moved[:, None], pivoted, bordered)
        if not moved.any():
            batch.factors = first
        elif (moved != doubtful).any():
            whole[:] = False
            whole[probes.at[moved]] = True
            batch.factors = batch.factorise(factored, whole)
    batch.probed = [Probed(batch.labels[i], float(spreads[i]), bool(m), *map(float, k), *map(float, b), bool(c))
                    for i, m, k, b, c in zip(at, moved, kept, bordered, checked, strict=True)]


def bordered_probes(mats: Sequence, spreads: Sequence[float], border_rows: Sequence[int], dtype, col_border: bool,
                    labels: Sequence[str]) -> list[Probed]:
    """What the bordered elimination, the only one of the GPU kernels, loses in the systems of too large a spread,
    measured on the CPU. Not of the systems that the check solves give to row pivoting here: ``DeviceAccuracy.judge`` has them."""
    some = [i for i, s in enumerate(spreads) if s >= SPREAD_LIMIT]
    if not some:
        return []
    mats, spreads = [mats[i] for i in some], [float(spreads[i]) for i in some]
    batch = BorderedBandedBatch(mats, border_rows, dtype=dtype, col_border=col_border, labels=[labels[i] for i in some],
                                judge=False)
    at = [i for i, v in enumerate(batch.verdicts) if not v.pivoted]
    if not at:
        return []
    errors = _Probes(mats, at, batch.dtype).errors(batch.solve)
    return [Probed(batch.labels[i], spreads[i], False, *map(float, e), *map(float, e)) for i, e in zip(at, errors, strict=True)]
