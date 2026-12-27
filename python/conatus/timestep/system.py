"""Global IVP system: all Fourier groups stacked, gather/scatter maps, batched banded solves.

The state is one vector ``X`` = concatenation of the group vectors (full space, or the
symmetry subspace if the problem declares one). Every map between ``X`` and the variable
coefficient arrays is a precomputed integer gather/scatter (no Python loop over groups
at run time). Linear solves go to the C++ bordered banded solver, batched over all groups
that share one sparsity structure (``BorderedBandedBatch``).

Ordering (point 6): the plan stores each group "variable-major" (all Chebyshev modes
of one variable, then the next), so coupled systems have a band ~N wide. ``ordering=
"interleaved"`` permutes rows and columns inside each group by Chebyshev index (all
variables at mode n, then n+1, ...), boundary/constraint rows first, with the columns they
pin (lowest modes of the variables they constrain) in front: the band becomes
~ (number of blocks) x (operator bandwidth). The permutation is public (``explain()``).

Complexified solves (opt-in ``complexify=True``): with one RealFourier direction, a group
k > 0 holds a (cos, -sin) pair of every object and d/dx couples them, so its real system is
[[A, -B], [B, A]] of size 2m. That structure is checked numerically for M and L (exactly, up
to rounding; any mismatch is refused, never silently skipped) and the group is then solved as
the complex system (A + iB) z = r_c + i r_s of size m, with x_c = Re z, x_s = Im z: half the
unknowns and roughly half the band. The real path stays the oracle (``complexify=False``).
With **two or more** RealFourier directions (e.g. the channel in x and z), a group
k_x > 0, k_z > 0 holds the 4 products cos/sin x cos/sin of every object; it is the real form of
the two complex modes exp(i(k_x x +- k_z z)). Writing each basis function as
Re((i)^p e^{i theta}) (p = 0: cos, 1: -sin), the complex amplitudes are
C_s = sum_p w_s(p) a_p, w_s(p) = prod_j (i s_j)^{p_j}, s in {+1} x {+-1}^{d-1}, and
a_p = 2^{1-d} sum_s Re(conj(w_s(p)) C_s). Each group is then solved as 2^{d-1} complex systems
of the size of one mode (the matrices are extracted and their complex linearity is checked
numerically, refused otherwise). Its transpose is the same map with A_s^H.

Decoupled blocks (``decouple=True``, opt-in): a group whose system is block-diagonal
after a permutation (e.g. poloidal and toroidal potentials of the channel) is split into its
connected components, each solved as its own (smaller, narrower-band) system. Exact: same
equations, no pivoting across blocks is possible. Declared in ``explain()``.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import structural_rank

from ..discretize.compiler import _comps
from ..discretize.conditioning import WEAK_COLUMN, coefficient_error_said, datum_scale, judge_weak_level, weak_columns
from ..discretize.equation_scale import equilibration_factors
from ..discretize.plan import Plan, RankError
from ..ir.expr_calculus import Lift
from ..runtime import BorderedBandedBatch
from ..runtime.banded import Said, max_scaling, maxima_within, neighbour, pivoted_text, unit_scalings, warn_probed
from .border_order import _banded_order, _BorderPinner, _compound_pinning, _piece_quotas
from .equation_spread import equation_spread
from .spread_probe import settle
from .shared_factors import SharedFactor
from ..errors import DtypeError, OptionError, SymmetryError
from .._repr import compact_repr

__all__ = ["GlobalSystem", "GroupSlot", "ORDERINGS", "band_of"]

ORDERINGS = ("interleaved", "variable-major")

#: Factorizations of a M + b L kept per system (distinct (a, b) keys; the least recently used is
#: dropped first). Every (a, b) used to be kept forever: an adaptive step (EmbeddedError with
#: adapt=True: a new dt at every step) held two more factor sets per step, 406 after 200 steps
#: (audit state). Above the keys one run uses (SBDF start-up orders, the
#: diagonals of an IMEX Runge-Kutta tableau, a transposed solve shares its key), so a
#: constant-step run never factors twice.
FACTOR_CACHE_SIZE = 16
#: ``GlobalSystem._no_weak_level``: how far below ``WEAK_COLUMN`` the columns must stay at the neighbouring step, and
#: the band [1 / WEAK_BAND, WEAK_BAND] that its factors must keep the largest entry of each row and column in ([1/2, 2] there).
WEAK_MARGIN = 1e3
WEAK_BAND = 8.0


class FactorCache(OrderedDict):
    """The ``_factors`` store of a system: a dict bounded to :data:`FACTOR_CACHE_SIZE` entries,
    least recently used first out (``get`` and assignment count as a use)."""

    def __init__(self) -> None:
        super().__init__()
        self._said = Said()

    def said(self, *plans: Plan) -> Said:
        """The error of which the user was warned: by the factorisations of this store, or for the coefficients of
        its ``plans``, which make such systems ill conditioned."""
        self._said.error = max([self._said.error, *map(coefficient_error_said, plans)])
        return self._said

    def get(self, key, default=None):
        """The factors of ``key`` (marked most recently used), or ``default``."""
        if key in self:
            self.move_to_end(key)
            return self[key]
        return default

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > FACTOR_CACHE_SIZE:
            self.popitem(last=False)


class Pencil:
    """M and L of one group in the order of its solver, their values on the pattern of the two together: a M + b L at a new
    time step is then one sum of arrays, with the bits of the sum of the sparse matrices."""

    def __init__(self, slot, dtype) -> None:
        M, L = (X.tocsr()[slot.rperm][:, slot.cperm].astype(dtype) for X in (slot.M, slot.L))
        n = M.shape[1]
        for X in (M, L):
            X.sum_duplicates()
        at_m, at_l = (np.repeat(np.arange(X.shape[0]), np.diff(X.indptr)) * n + X.indices for X in (M, L))
        at = np.union1d(at_m, at_l)
        self.m, self.l = np.zeros(at.size, dtype), np.zeros(at.size, dtype)
        self.m[np.searchsorted(at, at_m)], self.l[np.searchsorted(at, at_l)] = M.data, L.data
        self.indices = (at % n).astype(np.int32)
        self.indptr = np.searchsorted(at, np.arange(M.shape[0] + 1) * n).astype(np.int32)
        self.shape = M.shape

    def at(self, a: float, b: float) -> sp.csr_matrix:
        """a M + b L, columns in order in each row."""
        A = sp.csr_matrix((a * self.m + b * self.l, self.indices, self.indptr), shape=self.shape)
        A.has_canonical_format = True              # also marks the indices as sorted
        return A


@dataclass
class GroupSlot:
    """One group inside the global vector."""
    __repr__ = compact_repr   # one line, arrays by shape

    group: tuple
    label: str
    offset: int
    size: int
    M: sp.csr_matrix
    L: sp.csr_matrix
    row_kind: list[str]
    rperm: np.ndarray          # permuted position -> group row
    cperm: np.ndarray          # permuted position -> group column
    n_border: int
    block: str = ""            # decouple=True: which connected component of the group
    col_border: int = 0        # dense columns moved to the border (column border, timestep/colborder.py)


def _meta(plan: Plan, group, layouts, shapes, comps_of) -> list[tuple[int, int, int | None]]:
    """For each entry of a full group vector: (object index, flat index in the object's
    coefficient array, Chebyshev index or None)."""
    L = plan.layout
    coords = plan.domain.coordsys.coords
    zc = L.zcoord
    fax = [coords.index(d.coord) for d in L.fdirs]
    out: list = []
    for k, (ol, shape, comps) in enumerate(zip(layouts, shapes, comps_of, strict=True)):
        fidx = L.fourier_indices(ol.fdep, group)
        rank = len(comps[0]) if comps and comps[0] else 0
        for _ci, c in enumerate(comps):
            for fi in fidx:
                idx = list(c) + [0] * len(coords)
                for a, j in zip(fax, fi, strict=True):
                    idx[rank + a] = j
                if ol.zdep:
                    for n in range(ol.nz):
                        idx[rank + coords.index(zc)] = n
                        out.append((k, int(np.ravel_multi_index(idx, shape)), n))
                else:
                    out.append((k, int(np.ravel_multi_index(idx, shape)), None))
    return out


def _fpos_multi(plan: Plan, group, layouts, comps_of) -> list[tuple]:
    """Per entry of a full group vector, the position in each Fourier direction: 0 (cos) or 1
    (-sin) where the object holds a RealFourier pair in that direction, None otherwise (object
    constant along it, zero mode or complex direction). Same order as ``_meta``."""
    L = plan.layout
    out: list = []
    for ol, comps in zip(layouts, comps_of, strict=True):
        fidx = L.fourier_indices(ol.fdep, group)
        per = [len(it.indices) == 2 and dep for dep, it in zip(ol.fdep, group, strict=True)]
        for _c in comps:
            for fi in fidx:
                pos = tuple((j % 2) if pair else None for j, pair in zip(fi, per, strict=True))
                out.extend([pos] * (ol.nz if ol.zdep else 1))
    return out


def _spreads(system) -> np.ndarray:
    """:meth:`GlobalSystem.spreads`, for the curved systems too."""
    if system._spreads is None:
        slot = np.repeat(np.arange(len(system.slots)), [s.size for s in system.slots])
        system._spreads = equation_spread(system.M, system.L, slot, system.rows_equation, system.cols_obj, system.n_wall)
    return system._spreads


def tell_probed(factors: list, said: Said, step: tuple[float, float], adjoint: bool = False) -> None:
    """Warn of the groups that may lose digits at the ``step`` (a, b) (runtime/banded.py, ``warn_probed``)."""
    host = [f for f in (getattr(f, "batch", f) for f in factors) if isinstance(f, BorderedBandedBatch)]
    probed = [p for f in host for p in f.probed]
    said.note(probed, step)
    warn_probed(probed, sum(len(f) for f in host), said, adjoint)


def _components(gm) -> list[tuple[np.ndarray, np.ndarray]]:
    """Connected components (rows, cols) of the bipartite graph of |L| + |M| of one group."""
    from scipy.sparse.csgraph import connected_components
    n = gm.L.shape[0]
    pat = sp.csr_matrix((abs(gm.L) + abs(gm.M)) > 0, dtype=np.int8)
    big = sp.bmat([[None, pat], [pat.T, None]], format="csr")
    nc, lab = connected_components(big, directed=False)
    out = []
    for c in range(nc):
        ri = np.nonzero(lab[:n] == c)[0]
        ci = np.nonzero(lab[n:] == c)[0]
        if len(ri) != len(ci):
            raise RankError(f"[{gm.label}] decoupled block with {len(ri)} rows and {len(ci)} "
                            "columns: not square (structurally singular)")
        out.append((ri, ci))
    out.sort(key=lambda rc: rc[1][0])
    return out


#: (system, groups, reduced) of a parallel build, set in each forked worker by the pool
#: initializer and never in the parent: a parent-side global was read by the workers at fork time,
#: so two threads building systems at once could fork with each other's groups (review of the
#: state audit). The initializer's arguments reach a forked worker by the fork itself (no
#: pickling): each pool carries its own build.
_BUILD_SELF = None


def _build_worker_init(state: tuple) -> None:
    global _BUILD_SELF
    _BUILD_SELF = state


def _build_group_worker(i: int) -> list:
    sysm, groups, reduced = _BUILD_SELF
    return sysm._build_group(groups[i], reduced)


class GlobalSystem:
    """Stacked groups of an IVP plan, with gather/scatter maps and batched solvers."""

    def __init__(self, plan: Plan, reduced: bool | None = None,
                 ordering: str = "interleaved", complexify: bool = False,
                 decouple: bool = False, build_workers: int | None = None) -> None:
        if ordering not in ORDERINGS:
            raise OptionError(f"ordering must be one of {ORDERINGS}",
                              fix="ordering='interleaved' or ordering='variable-major'")
        # switches are True/False, never the truth value of another object (audit inputs,
        # reduced="no" or complexify="no" switched them on)
        from ..errors import check_flag
        if reduced is None:
            reduced = plan.problem.symmetry is not None
        reduced = check_flag(reduced, "reduced", "IVPSolver")
        self.plan, self.reduced, self.ordering = plan, reduced, ordering
        self.complexify = check_flag(complexify, "complexify", "IVPSolver")
        self.decouple = check_flag(decouple, "decouple", "IVPSolver")
        # worker processes of the group assembly: argument, else $CONATUS_BUILD_WORKERS, else
        # serial (a performance setting only: the system is the same; declared in explain())
        if build_workers is None:
            import os
            env = os.environ.get("CONATUS_BUILD_WORKERS", "")
            build_workers = int(env) if env.strip() else None
        if build_workers is not None and int(build_workers) < 1:
            raise OptionError(f"build_workers must be >= 1, got {build_workers!r}",
                              fix="build_workers=1 (or more)")
        self.build_workers = None if build_workers is None else int(build_workers)
        pb = plan.problem
        self.variables = plan.variables
        self.var_shapes = [plan._grid_shape(v.domain, v.tensorsig) for v in self.variables]
        self.eq_shapes = [plan._grid_shape(eq.domain, eq.lhs.tensorsig) for eq in pb.equations]
        var_comps = [_comps(v.tensorsig) for v in self.variables]
        eq_comps = [_comps(eq.lhs.tensorsig) for eq in pb.equations]
        self.slots: list[GroupSlot] = []
        cols_obj, cols_flat, rows_obj, rows_flat, rows_n, rows_lam = [], [], [], [], [], []
        self._var_comps, self._eq_comps = var_comps, eq_comps
        off = n_wall = 0
        for parts in self._build_groups(plan.groups, reduced):
            for slot, cpart, rpart in parts:
                slot.offset = off
                n_wall = max([n_wall, *(n + 1 for _, _, n in cpart if n is not None)])
                for (k, fl, _) in cpart:
                    cols_obj.append(k)
                    cols_flat.append(fl)
                for k, fl, n, lam in rpart:
                    rows_obj.append(k)
                    rows_flat.append(fl)
                    rows_n.append(n)
                    rows_lam.append(lam)
                self.slots.append(slot)
                off += slot.size
        self.n = off
        self.cols_obj = np.array(cols_obj, int)
        self.cols_flat = np.array(cols_flat, int)
        self.rows_obj = np.array(rows_obj, int)
        self.rows_equation, self.n_wall = self.rows_obj, n_wall
        self.rows_flat = np.array(rows_flat, int)
        self.rows_lam = np.array(rows_lam, int)
        # Common dtype of the system: complex as soon as the layout, a matrix
        # block or a declared variable is complex. An equation with complex coefficients on
        # variables that are all declared real has no real solution: refused here rather than
        # dropping the imaginary part at every gather.
        var_complex = any(np.dtype(v.dtype).kind == "c" for v in self.variables)
        eq_complex = [k for k, eq in enumerate(pb.equations)
                      if any(np.dtype(side.dtype).kind == "c" for side in (eq.lhs, eq.rhs))]
        if eq_complex and not var_complex and not plan.layout.complex:
            raise DtypeError(f"equation(s) {eq_complex} have complex coefficients but every variable "
                             f"({', '.join(v.name for v in self.variables)}) is declared real: the "
                             "imaginary part would be dropped",
                             fix="declare the unknowns complex (Field(..., dtype=complex)) or make the "
                                 "equations real")
        self.complex = plan.layout.complex or var_complex or any(
            np.iscomplexobj(s.L.data) or np.iscomplexobj(s.M.data) for s in self.slots)
        self.dtype = np.complex128 if self.complex else np.float64
        self.M = sp.block_diag([s.M for s in self.slots], format="csr").astype(self.dtype)
        self.L = sp.block_diag([s.L for s in self.slots], format="csr").astype(self.dtype)
        self._check_structure()
        self._buckets, self._cbuckets = self._make_buckets()
        self._zbuckets = self._make_zbuckets()
        self._factors = FactorCache()
        self._near = FactorCache()         # _scalings, _no_weak_level: factors at steps rounded to powers of two
        self._near_weak = FactorCache()
        self._pencils: dict[int, Pencil] = {}
        self._spreads: np.ndarray | None = None          # spreads
        self._weak_note = ""               # check_weak_levels
        # complex-mode buckets equal up to signs share one factorization (exact, checked at
        # factor time; timestep/shared_factors.py). False: every bucket factors its own matrices.
        self.share_factors = True
        self._zpartners: list | None = None
        self._conv: dict = {}
        # per-object gather/scatter selectors (vectorized)
        self._col_sel = [np.nonzero(self.cols_obj == k)[0] for k in range(len(self.variables))]
        self._row_sel = {}
        for k in range(len(pb.equations)):
            idx = np.nonzero(self.rows_obj == k)[0]
            for lam in np.unique(self.rows_lam[idx]):
                self._row_sel[(k, int(lam))] = idx[self.rows_lam[idx] == lam]

    build_workers: int | None = None

    def _build_groups(self, groups, reduced):
        """Per group, the list of (slot without offset, column meta, row meta) of its blocks, in
        group order; serially or on ``build_workers`` forked processes (same results)."""
        groups = list(groups)
        w = int(self.build_workers or 1)
        if w <= 1 or len(groups) < 2 * w:
            return [self._build_group(g, reduced) for g in groups]
        import multiprocessing as mp
        ctx = mp.get_context("fork")
        chunk = max(1, len(groups) // (8 * w))
        with ctx.Pool(w, initializer=_build_worker_init, initargs=((self, groups, reduced),)) as pool:
            return pool.map(_build_group_worker, range(len(groups)), chunksize=chunk)

    def _build_group(self, g, reduced) -> list:
        plan = self.plan
        var_comps, eq_comps = self._var_comps, self._eq_comps
        out: list = []
        gm = plan.matrices(g, reduced)
        if gm.L.shape[0] == 0:
            return out
        if gm.L.shape[0] != gm.L.shape[1]:
            raise RankError(f"[{gm.label}] non-square group system {gm.L.shape}")
        cmeta = _meta(plan, g, plan.var_layouts(g), self.var_shapes, var_comps)
        rmeta = _meta(plan, g, plan.eq_layouts(g), self.eq_shapes, eq_comps)
        cm_g = [cmeta[j] for j in gm.col_index]
        rm_g = [rmeta[i] for i in gm.row_index]
        parts = (_components(gm) if self.decouple else
                 [(np.arange(gm.L.shape[0]), np.arange(gm.L.shape[1]))])
        for bi, (ri, ci) in enumerate(parts):
            block = ""
            sub = gm
            if len(parts) > 1:
                names = sorted({gm.cols[j][0] for j in ci if gm.cols[j][2] != "tau"})
                block = f"block {bi + 1}/{len(parts)}: {', '.join(names)}"
                sub = SimpleNamespace(L=gm.L[ri][:, ci].tocsr(), M=gm.M[ri][:, ci].tocsr(),
                                      label=f"{gm.label} [{block}]",
                                      rows=[gm.rows[i] for i in ri],
                                      cols=[gm.cols[j] for j in ci],
                                      lam=gm.lam, row_index=gm.row_index[ri],
                                      col_index=gm.col_index[ci])
            cm = [cm_g[j] for j in ci]
            rm = [rm_g[i] for i in ri]
            rpart = []
            for (k, fl, n), (ei, c, _) in zip(rm, sub.rows, strict=True):
                lam = sub.lam.get((ei, c))
                rpart.append((k, fl, -1 if n is None else n, -1 if lam is None else lam))
            kinds = [r[2] for r in sub.rows]
            rperm, cperm, nb = self._ordering(sub, cm, rm, kinds, retry=True)
            slot = GroupSlot(g, sub.label, 0, sub.L.shape[0], sub.M.tocsr(),
                             sub.L.tocsr(), kinds, rperm, cperm, nb, block)
            # In a reflection subspace each object keeps only cos or only -sin: the group is
            # already real and half size, so there is no pair to complexify (declared in explain()).
            if self.complexify and not self.reduced:
                cpos = _fpos_multi(plan, g, plan.var_layouts(g), var_comps)
                rpos = _fpos_multi(plan, g, plan.eq_layouts(g), eq_comps)
                cpos = [cpos[j] for j in sub.col_index]
                rpos = [rpos[i] for i in sub.row_index]
                # directions where this block holds both cos and -sin (a decoupled block may
                # hold a single product, e.g. cos x cos z only: already real and minimal)
                # (a block may also pair cos of one object with -sin of another: then it is
                # a real system of one mode's size, nothing to complexify either)
                nd = len(cpos[0]) if cpos else 0

                def paired(pos, meta, j):
                    per: dict = {}
                    for p, m in zip(pos, meta, strict=True):
                        per.setdefault(m[0], set()).add(p[j])
                    return bool(per) and all(v == {0, 1} for v in per.values())
                act = [j for j in range(nd) if paired(cpos, cm, j) and paired(rpos, rm, j)]
                cpos = [tuple(p[j] if j in act else None for j in range(nd)) for p in cpos]
                rpos = [tuple(p[j] if j in act else None for j in range(nd)) for p in rpos]
                if len(act) >= 2:
                    slot.zs = self._multi_complex_views(sub, cm, rm, kinds, cpos, rpos)
                elif len(act) == 1:
                    j = act[0]
                    slot.cz = self._complex_view(sub, cm, rm, kinds, [p[j] for p in cpos],
                                                 [p[j] for p in rpos])
            out.append((slot, cm, rpart))
        return out

    def _ordering(self, gm, cm, rm, kinds, retry: bool = False):
        n = gm.L.shape[0]
        border = [i for i, k in enumerate(kinds) if k != "bulk"]
        if not border:
            return np.arange(n), np.arange(n), 0
        pat = (abs(gm.L) + abs(gm.M)).tocsr()
        patc = pat.tocsc()
        col_n = [c[2] for c in cm]
        col_kind = [c[2] for c in gm.cols]
        pinner = _BorderPinner(gm.label, pat, cm, kinds, col_n, col_kind,
                               _piece_quotas(self.plan, n, patc, col_n, col_kind, rm, kinds))
        border = pinner.initial_order(border)
        pinner.pin(border)
        # retry: only on the Cartesian groups of this class (the polar/spherical solvers and the
        # column-border layouts call this ordering too; they keep it exactly, and the structural
        # check is not paid on their many groups)
        if retry and pinner.piece is None and pinner.gaps() and pinner.bulk_singular():
            border = pinner.retry_most_constrained_first(border)
        pinned, taken = pinner.pinned, pinner.taken
        if pinner.piece is not None:
            pinned = _compound_pinning(pat, border, pinned, kinds, col_n, col_kind, pinner.piece,
                                       pinner.offs, gm.label)
            taken[:] = False
            taken[pinned] = True
        if self.ordering == "variable-major":      # plan order, border rows + pinned columns first
            bulk = [i for i in range(n) if kinds[i] == "bulk"]
            rest = [j for j in range(n) if not taken[j]]
            return np.array(border + bulk, int), np.array(pinned + rest, int), len(border)
        bulk, rest = _banded_order(n, kinds, rm, col_n, col_kind, patc, taken)
        return np.array(border + bulk, int), np.array(pinned + rest, int), len(border)

    # ------------------------------------------------------------------ checks
    def _check_structure(self) -> None:
        for s in self.slots:
            pat = sp.csr_matrix((abs(s.M) + abs(s.L)) > 0, dtype=float)
            r = structural_rank(pat)
            if r != s.size:
                raise RankError(f"[{s.label}] structurally singular IVP pencil M + dt L "
                                f"(rank {r} / {s.size}): refused before factorization")

    def _make_buckets(self):
        """Real buckets (idx, rows, cols) and complexified buckets
        (idx, rows_c, rows_s, cols_c, cols_s), grouping slots with one sparsity pattern."""
        buckets: dict = {}
        cbuckets: dict = {}
        for i, s in enumerate(self.slots):
            if getattr(s, "zs", None) is not None:
                continue                      # d >= 2 directions: _make_zbuckets
            cz = getattr(s, "cz", None)
            if cz is not None:
                pat = sp.csr_matrix((abs(cz.M) + abs(cz.L)) > 0, dtype=np.int8)[cz.rperm][:, cz.cperm]
                key = (cz.size, cz.n_border, pat.indptr.tobytes(), pat.indices.tobytes())
                cbuckets.setdefault(key, []).append(i)
                continue
            pat = sp.csr_matrix((abs(s.M) + abs(s.L)) > 0, dtype=np.int8)[s.rperm][:, s.cperm]
            key = (s.size, s.n_border, pat.indptr.tobytes(), pat.indices.tobytes())
            buckets.setdefault(key, []).append(i)
        out = []
        for idx in buckets.values():
            slots = [self.slots[i] for i in idx]
            rows = np.stack([s.offset + s.rperm for s in slots])
            cols = np.stack([s.offset + s.cperm for s in slots])
            out.append((idx, rows, cols))
        cout = []
        for idx in cbuckets.values():
            slots = [self.slots[i] for i in idx]
            g = [(s.offset, s.cz) for s in slots]
            cout.append((idx,
                         np.stack([o + cz.rc[cz.rperm] for o, cz in g]),
                         np.stack([o + cz.rs[cz.rperm] for o, cz in g]),
                         np.stack([o + cz.cc[cz.cperm] for o, cz in g]),
                         np.stack([o + cz.cs[cz.cperm] for o, cz in g])))
        return out, cout

    def _make_zbuckets(self) -> list:
        """Buckets of complex views of groups with pairs in >= 2 directions, keyed by (sparsity
        pattern, sign vector s): (keys [(slot, view)], rows (P, batch, m), cols (P, batch, m),
        wr (P,), wc (P,)), global indices. One s per bucket, so the scatter-add of the 2^{d-1}
        views of a group into x never has duplicate indices within one statement."""
        buckets: dict = {}
        for i, sl in enumerate(self.slots):
            for vi, v in enumerate(getattr(sl, "zs", None) or []):
                pat = sp.csr_matrix((abs(v.M) + abs(v.L)) > 0, dtype=np.int8)[v.rperm][:, v.cperm]
                key = (v.size, v.n_border, v.s, pat.indptr.tobytes(), pat.indices.tobytes())
                buckets.setdefault(key, []).append((i, vi))
        out = []
        for keys in buckets.values():
            vs = [(self.slots[i], self.slots[i].zs[vi]) for i, vi in keys]
            rows = np.stack([np.stack([sl.offset + v.rows[p][v.rperm] for sl, v in vs])
                             for p in range(len(vs[0][1].rows))])
            cols = np.stack([np.stack([sl.offset + v.cols[p][v.cperm] for sl, v in vs])
                             for p in range(len(vs[0][1].cols))])
            out.append((keys, rows, cols, vs[0][1].wr, vs[0][1].wc))
        return out

    # ------------------------------------------------------------------ complexification
    def _complex_view(self, gm, cm, rm, kinds, cpos, rpos):
        """Complex half-size view of a RealFourier (cos, -sin) group, or None for groups without
        a pair (k = 0). Raises if the pair exists but [[A, -B], [B, A]] does not hold."""
        if not any(p == 1 for p in cpos):
            return None

        # partner key = (object, Chebyshev index, rank among same-(object, n, position) entries):
        # _meta lists cos entries then sin entries per component, so ranks line up.
        def keyed(meta, pos):
            count: dict = {}
            keys = []
            for m, p in zip(meta, pos, strict=True):
                k = (m[0], m[2], p)
                c = count.get(k, 0)
                count[k] = c + 1
                keys.append((m[0], m[2], c))
            return keys

        def pairs2(meta, pos, what):
            keys = keyed(meta, pos)
            first = {keys[i]: i for i, p in enumerate(pos) if p == 0}
            c_idx, s_idx = [], []
            for i, p in enumerate(pos):
                if p == 1:
                    j = first.pop(keys[i], None)
                    if j is None:
                        raise RankError(f"[{gm.label}] complexify: {what} {i} (sin) has no cos partner")
                    c_idx.append(j)
                    s_idx.append(i)
            if first or any(p is None for p in pos):
                raise RankError(f"[{gm.label}] complexify: {what}s are not all in (cos, -sin) pairs")
            return np.array(c_idx, int), np.array(s_idx, int)

        cc, cs = pairs2(cm, cpos, "column")
        rc, rs = pairs2(rm, rpos, "row")
        mats = {}
        for name, X in (("M", gm.M.tocsr()), ("L", gm.L.tocsr())):
            P, Q = X[rc][:, cc], X[rc][:, cs]
            S, T = X[rs][:, cc], X[rs][:, cs]
            scale = abs(X).max()          # relative (critic review: max(1, .) was absolute for small operators)
            e1 = abs(P - T).max() if (P - T).nnz else 0.0
            e2 = abs(S + Q).max() if (S + Q).nnz else 0.0
            if max(e1, e2) > 1e-13 * scale:
                raise RankError(
                    f"[{gm.label}] complexify refused: {name} is not [[A, -B], [B, A]] in the "
                    f"(cos, -sin) pair (mismatch {max(e1, e2):.1e}); use complexify=False")
            mats[name] = (P + 1j * S).tocsr()
        ckinds = [kinds[i] for i in rc]
        fake = SimpleNamespace(L=mats["L"], M=mats["M"], label=gm.label,
                               cols=[gm.cols[j] for j in cc])
        rperm, cperm, nb = self._ordering(fake, [cm[j] for j in cc], [rm[i] for i in rc], ckinds)
        return SimpleNamespace(M=mats["M"], L=mats["L"], rc=rc, rs=rs, cc=cc, cs=cs,
                               rperm=rperm, cperm=cperm, n_border=nb, size=len(rc))

    def _multi_complex_views(self, gm, cm, rm, kinds, cpos, rpos) -> list:
        """Complex systems of a group with pairs in d >= 2 RealFourier directions (module
        docstring): one per sign vector s = (+1, s_2, .., s_d). Each view carries its matrices,
        ordering, and for each position p in {0,1}^d the group-local row/column indices and
        weights: r_s = sum_p wr[p] r[rows[p]], x[cols[p]] += Re(wc[p] z_s)."""
        from itertools import product as _prod
        d = len(next(p for p in cpos if p is not None and any(v is not None for v in p)))
        act = sorted({j for p in cpos for j, v in enumerate(p) if v is not None})
        for pos, what in ((cpos, "column"), (rpos, "row")):
            if any(tuple(j for j, v in enumerate(p) if v is not None) != tuple(act) for p in pos):
                raise RankError(f"[{gm.label}] complexify: {what}s do not all hold pairs in the "
                                "same Fourier directions")
        d = len(act)
        P = list(_prod((0, 1), repeat=d))

        def split(meta, pos, what):
            """{p: indices}, entries matched by (object, Chebyshev index, rank) across p."""
            count: dict = {}
            table: dict = {}
            for i, (m, q) in enumerate(zip(meta, pos, strict=True)):
                pq = tuple(q[j] for j in act)
                key = (m[0], m[2], pq)
                c = count.get(key, 0)
                count[key] = c + 1
                table.setdefault(pq, {})[(m[0], m[2], c)] = i
            keys = list(table.get(P[0], {}))
            if any(set(table.get(q, {})) != set(keys) for q in P):
                raise RankError(f"[{gm.label}] complexify: {what}s are not complete 2^{d} "
                                "cos/sin sets")
            return {q: np.array([table[q][k] for k in keys], int) for q in P}

        ci, ri = split(cm, cpos, "column"), split(rm, rpos, "row")
        views = []
        for s in _prod((1,), *[(1, -1)] * (d - 1)):
            w = {q: complex(np.prod([(1j * sj) ** qj for sj, qj in zip(s, q, strict=True)])) for q in P}
            mats = {}
            for name, X in (("M", gm.M.tocsr()), ("L", gm.L.tocsr())):
                A = B = None
                for q in P:                        # rows
                    Xq = X[ri[q]]
                    for q2 in P:                   # columns: z = 1 and z = i
                        blk = Xq[:, ci[q2]]
                        if not blk.nnz:
                            continue
                        f1 = w[q] * np.real(np.conj(w[q2])) / 2 ** (d - 1)
                        f2 = w[q] * np.real(1j * np.conj(w[q2])) / 2 ** (d - 1)
                        if f1:
                            A = blk * f1 if A is None else A + blk * f1
                        if f2:
                            B = blk * f2 if B is None else B + blk * f2
                m = len(ri[P[0]])
                A = sp.csr_matrix((m, m), dtype=complex) if A is None else sp.csr_matrix(A, dtype=complex)
                B = sp.csr_matrix((m, m), dtype=complex) if B is None else sp.csr_matrix(B, dtype=complex)
                scale = abs(X).max() if X.nnz else 0.0   # relative (critic review)
                err = abs(B - 1j * A).max() if (B - 1j * A).nnz else 0.0
                if err > 1e-13 * scale:
                    raise RankError(
                        f"[{gm.label}] complexify refused: {name} is not complex-linear in the "
                        f"cos/sin products of {d} directions (mismatch {err:.1e}); "
                        "use complexify=False")
                A.eliminate_zeros()
                mats[name] = A.tocsr()
            ckinds = [kinds[i] for i in ri[P[0]]]
            fake = SimpleNamespace(L=mats["L"], M=mats["M"], label=gm.label,
                                   cols=[gm.cols[j] for j in ci[P[0]]])
            rperm, cperm, nb = self._ordering(fake, [cm[j] for j in ci[P[0]]],
                                              [rm[i] for i in ri[P[0]]], ckinds)
            views.append(SimpleNamespace(
                s=s, M=mats["M"], L=mats["L"], rperm=rperm, cperm=cperm, n_border=nb,
                size=len(ri[P[0]]), rows=[ri[q] for q in P], cols=[ci[q] for q in P],
                wr=np.array([w[q] for q in P]),
                wc=np.array([np.conj(w[q]) / 2 ** (d - 1) for q in P])))
        return views

    # ------------------------------------------------------------------ solves
    def factor(self, a: float, b: float):
        """Factorizations of a M + b L for every group (cached by (a, b)): real buckets first,
        then complexified buckets (complex128)."""
        key = (float(a), float(b))
        f = self._factors.get(key)
        if f is None:
            f, said = [], self._factors.said(self.plan)
            for bucket, near, spreads in zip(self._assembled(a, b), self._scalings(a, b), self.bucket_spreads(), strict=True):
                mats, nb, dtype, labels, cols, shared = bucket
                if shared is not None:
                    f.append(shared)
                    continue
                batch = BorderedBandedBatch(mats, list(range(nb)), dtype=dtype, labels=labels,
                                            unknowns=self.column_unknowns(cols), said=said, scalings=near, judge=False)
                settle(batch, mats, spreads)
                batch.judge()
                f.append(batch)
            tell_probed(f, said, key)
            self._share_log(key, f[len(self._buckets) + len(self._cbuckets):])
            self._factors[key] = f
            try:
                self.check_weak_levels(*key)
            except RankError:
                self._factors.pop(key, None)
                raise
        return f

    def spreads(self) -> np.ndarray:
        """Per slot, the spread of the sizes of its equations (timestep/equation_spread.py), computed once."""
        return _spreads(self)

    def bucket_spreads(self) -> list[np.ndarray]:
        """:meth:`spreads` of the systems of each solver bucket, in the order of :meth:`factor`."""
        s = self.spreads()
        return [s[idx] for idx in (*(b[0] for b in self._buckets), *(b[0] for b in self._cbuckets),
                                   *([i for i, _ in b[0]] for b in self._zbuckets))]

    def _assembled(self, a: float, b: float) -> Iterator[tuple]:
        """Per solver bucket, in the order of :meth:`factor`: (matrices a M + b L in permuted order, number of border rows,
        dtype, labels, columns, None), or a SharedFactor last and no matrix (:meth:`_zbucket_matrices`)."""
        for idx, _, cols in self._buckets:
            slots = [self.slots[i] for i in idx]
            yield ([self._pencil(i, s, self.dtype).at(a, b) for i, s in zip(idx, slots, strict=True)],
                   slots[0].n_border, self.dtype, [s.label for s in slots], cols, None)
        for idx, _rc, _rs, cc, _cs in self._cbuckets:
            slots = [self.slots[i] for i in idx]
            yield ([self._pencil(i, s.cz, np.complex128).at(a, b) for i, s in zip(idx, slots, strict=True)],
                   slots[0].cz.n_border, np.complex128, [s.label for s in slots], cc, None)
        for (keys, _rows, cols, *_), (mats, nb, shared) in zip(self._zbuckets, self._zbucket_matrices(a, b), strict=True):
            yield mats, nb, np.complex128, [self.slots[i].label for i, _ in keys], cols[0], shared

    def _pencil(self, i: int, slot, dtype) -> Pencil:
        """Of the slot number ``i`` (in one bucket only), assembled once."""
        if i not in self._pencils:
            self._pencils[i] = Pencil(slot, dtype)
        return self._pencils[i]

    def _scalings(self, a: float, b: float) -> list:
        """Per solver bucket, the factors that its checks may read (BorderedBandedBatch, ``scalings``): those of the
        matrices at the step rounded to a power of two, kept for the steps of its octave. None: a bucket without."""
        near = neighbour(a, b)
        if near is None:
            return [None] * (len(self._buckets) + len(self._cbuckets) + len(self._zbuckets))
        pair, size = near[:2], near[2]
        kept = self._near.get(pair)
        if kept is None:
            kept = self._near[pair] = [None if mats is None else unit_scalings(mats, dtype)
                                       for mats, _nb, dtype, *_ in self._assembled(*pair)]
        return [k and [(d / size, c) for d, c in k] for k in kept]

    def _no_weak_level(self, a: float, b: float, slot: np.ndarray, among: list[int]) -> bool:
        """True when the factors of a M + b L at the step rounded to a power of two (kept for its octave) show no weak
        column by a margin ``WEAK_MARGIN``, and still bring every row and column of a M + b L near 1. False
        says nothing."""
        near = neighbour(a, b)
        if near is None:
            return False
        pair, size = near[:2], near[2]
        kept = self._near_weak.get(pair)
        if kept is None:
            dr, dc = equilibration_factors(abs(pair[0] * self.M + pair[1] * self.L).tocsr(), max_scaling)
            clear = not weak_columns(dc, slot, self.cols_obj, among, WEAK_COLUMN / WEAK_MARGIN).size
            kept = self._near_weak[pair] = (dr, dc) if clear else ()
        return bool(kept) and maxima_within(self.M, self.L, a, b, kept[0] / size, kept[1], WEAK_BAND)

    def check_weak_levels(self, a: float, b: float) -> None:
        """Refuse a coefficient of an unknown that a M + b L holds by rounding only, or keep a sentence
        for :meth:`explain`: the check of the curved steppers (timestep/polar.py), on all groups at once
        (the matrix is block diagonal). The factors are used when a coefficient is weakly held, not
        otherwise."""
        slot = np.repeat(np.arange(len(self.slots)), [s.size for s in self.slots])
        among = [self.variables.index(v) for v in self.variables if v.name not in self._tau_names()]
        if self._no_weak_level(a, b, slot, among):
            return
        A = abs(a * self.M + b * self.L).tocsr()
        dr, dc = equilibration_factors(A, max_scaling)
        weak = weak_columns(dc, slot, self.cols_obj, among)
        if not weak.size:
            return
        rng = np.random.default_rng(12345)
        r = rng.standard_normal(self.n)
        if np.dtype(self.dtype).kind == "c":
            r = r + 1j * rng.standard_normal(self.n)
        size = datum_scale(A, dc, weak)            # rows that only a weak column fills keep 1 / dr
        r = (r * np.where(size > 0, np.minimum(size, 1 / dr), 1 / dr)).astype(self.dtype)
        x = np.abs(self.solve(a, b, r))
        size = A @ x + np.abs(r)
        turn = np.zeros(weak.size, int)            # one column of each group per solve
        for s in np.unique(slot[weak]):
            hit = slot[weak] == s
            turn[hit] = np.arange(int(hit.sum()))
        others = np.ones(self.n, bool)
        others[weak] = False
        for t in range(int(turn.max()) + 1):
            js = weak[turn == t]
            e = np.zeros(self.n, dtype=self.dtype)
            e[js] = 1.0
            moved = np.finfo(float).eps * np.abs(self._solve_transpose(a, b, e)) * size
            total = np.bincount(slot, weights=moved, minlength=len(self.slots))
            for j in js:
                same = others & (slot == slot[j]) & (self.cols_obj == self.cols_obj[j])
                level = float(x[same].max(initial=0.0))
                note = judge_weak_level(self.slots[slot[j]].label, (a, b), self.variables[self.cols_obj[j]].name,
                                        float(dc[j] / np.median(dc[same])), float(total[slot[j]]) / level
                                        if level else np.inf)
                self._weak_note = self._weak_note or note

    def column_unknowns(self, cols: np.ndarray) -> np.ndarray:
        """The number of the variable of each global column, -1 for a lifted tau: the solves are judged unknown by
        unknown (runtime/banded.py), and the error of such a tau does not count. A bare constant is judged
        like a field: it may be an unknown of the user's (a pressure gradient that holds a flow rate)."""
        taus = self._lifted()
        number = np.array([-1 if v.name in taus else k for k, v in enumerate(self.variables)])
        return number[self.cols_obj[cols]]

    def _tau_names(self) -> set[str]:
        """The names of the taus: unknowns with no equation of their own, whose level is not looked at."""
        return self._lifted() | {v.name for v in self.variables if not v.domain.bases}

    def _lifted(self) -> set[str]:
        return {f.name for eq in self.plan.problem.equations for n in eq.lhs.walk() if isinstance(n, Lift)
                for f in n.free_fields()}

    def _zbucket_matrices(self, a: float, b: float):
        """For each complex-mode bucket, in order: (matrices a M + b L in permuted order, border
        rows, SharedFactor or None). A SharedFactor (index in the full factor list) replaces the
        matrices (None then) when the bucket equals an earlier one up to signs and
        ``share_factors`` is on (timestep/shared_factors.py). Used by the CPU and GPU systems."""
        from .shared_factors import SharedFactor, compact, sign_similarity, zbucket_partners
        if self._zpartners is None:
            self._zpartners = zbucket_partners(self) if self._zbuckets else []
        base = len(self._buckets) + len(self._cbuckets)
        pending: dict = {}                 # primary bucket -> its matrices, until its partner
        users = {p for p in self._zpartners if p is not None}
        for j, (keys, *_rest) in enumerate(self._zbuckets):
            vs = [self.slots[i].zs[vi] for i, vi in keys]
            mats = [(a * v.M + b * v.L).tocsr()[v.rperm][:, v.cperm].astype(np.complex128)
                    for v in vs]
            for A in mats:                 # canonical CSR (the factorization sorts in place)
                A.sort_indices()
            p = self._zpartners[j]
            if self.share_factors and p is not None and p in pending:
                rel = sign_similarity(pending.pop(p), mats, vs[0].n_border)
                if rel is not None:
                    yield None, vs[0].n_border, SharedFactor(base + p, *compact(*rel))
                    continue
            if self.share_factors and j in users:
                pending[j] = mats
            yield mats, vs[0].n_border, None

    def _share_log(self, key, entries) -> None:
        """Record which complex-mode buckets share factors (explain())."""
        from .shared_factors import SharedFactor
        n_sh = sum(isinstance(e, SharedFactor) for e in entries)
        n_cand = sum(p is not None for p in (self._zpartners or []))
        if getattr(self, "_share_stats", None) is None:
            # bounded like the factors (earlier versions: one entry per (a, b) grew
            # with every adaptive step although the factors themselves were bounded)
            self._share_stats = FactorCache()
        self._share_stats[key] = (n_sh, n_cand)

    def solve(self, a: float, b: float, rhs: np.ndarray) -> np.ndarray:
        """X such that (a M + b L) X = rhs (all groups)."""
        f = self.factor(a, b)
        x = (np.zeros if self._zbuckets else np.empty)(self.n, dtype=self.dtype)
        nr, nc = len(self._buckets), len(self._cbuckets)
        for (_idx, rows, cols), batch in zip(self._buckets, f[:nr], strict=True):
            x[cols] = batch.solve(rhs[rows])
        for (_idx, rc, rs, cc, cs), batch in zip(self._cbuckets, f[nr:nr + nc], strict=True):
            z = batch.solve(rhs[rc] + 1j * rhs[rs])
            x[cc] = z.real
            x[cs] = z.imag
        for (_keys, rows, cols, wr, wc), batch in zip(self._zbuckets, f[nr + nc:], strict=True):
            zr = sum(w * rhs[r] for w, r in zip(wr, rows, strict=True))
            if isinstance(batch, SharedFactor):          # B = D_r A D_c: x = D_c A^{-1} D_r b
                z = f[batch.primary].solve(zr * batch.dr) * batch.dc
            else:
                z = batch.solve(zr)
            for w, c in zip(wc, cols, strict=True):
                x[c] += (w * z).real
        return x

    def solve_transpose(self, a: float, b: float, rhs: np.ndarray) -> np.ndarray:
        """X such that (a M + b L)^T X = rhs (plain transpose, no conjugation), with the same
        factors as :meth:`solve`. Per group A = G[rows][:, cols], so G^T x = r reads
        A^T x[rows] = r[cols]. A complexified bucket stores C = A + iB for the real block
        [[A, -B], [B, A]]; its real transpose is the complex C^H, solved as conj(C^{-T} conj(w))."""
        tell_probed(self.factor(a, b), self._factors.said(self.plan), (a, b), adjoint=True)
        return self._solve_transpose(a, b, rhs)

    def _solve_transpose(self, a: float, b: float, rhs: np.ndarray) -> np.ndarray:
        """:meth:`solve_transpose`, for the checks of the solver itself: nothing is told to the user."""
        f = self.factor(a, b)
        x = (np.zeros if self._zbuckets else np.empty)(self.n, dtype=self.dtype)
        nr, nc = len(self._buckets), len(self._cbuckets)
        for (_idx, rows, cols), batch in zip(self._buckets, f[:nr], strict=True):
            x[rows] = batch.solve(rhs[cols], transpose=True)
        for (_idx, rc, rs, cc, cs), batch in zip(self._cbuckets, f[nr:nr + nc], strict=True):
            z = np.conj(batch.solve(np.conj(rhs[cc] + 1j * rhs[cs]), transpose=True))
            x[rc] = z.real
            x[rs] = z.imag
        # d >= 2 directions: R^T = E A^H T (module docstring), rows and columns swap roles
        for (_keys, rows, cols, wr, wc), batch in zip(self._zbuckets, f[nr + nc:], strict=True):
            r = sum(w * rhs[c] for w, c in zip(wr, cols, strict=True))
            if isinstance(batch, SharedFactor):          # B^T = D_c A^T D_r: x = D_r A^{-T} D_c b
                z = np.conj(f[batch.primary].solve(np.conj(r) * batch.dc, transpose=True) * batch.dr)
            else:
                z = np.conj(batch.solve(np.conj(r), transpose=True))
            for w, rr in zip(wc, rows, strict=True):
                x[rr] += (w * z).real
        return x

    @property
    def n_factorizations(self) -> int:
        """Number of cached factorizations."""
        return len(self._factors)

    def bands(self) -> list[tuple[str, int, int, int, int]]:
        """(label, n, border, kl, ku) of the first group of each bucket (for the first factor);
        complexified buckets are labelled '(complex)'.

        The bandwidths are read off the sparsity pattern of |M| + |L| (rows and columns in the
        solver order, the border rows first), as the C++ factor measures the band of its bulk
        rows, without factorizing anything (factoring ``M + L``
        with dt = 1 only to read kl and ku would fail on a valid run whose step matrix is singular at
        dt = 1, e.g. Allen--Cahn ``dt(T) - eps*lap(T) = T - T**3`` with ``-T`` implicit, where
        ``explain()`` would raise "banded part is singular"). |M| + |L| has the union of the two
        patterns, so no cancellation can narrow the band reported for a step a M + b L."""
        out = []
        for idx, _, _ in self._buckets:
            s = self.slots[idx[0]]
            kl, ku = band_of(s.M, s.L, s.rperm, s.cperm, s.n_border)
            out.append((s.label, s.size, s.n_border, kl, ku))
        for idx, *_ in self._cbuckets:
            s = self.slots[idx[0]]
            cz = s.cz
            kl, ku = band_of(cz.M, cz.L, cz.rperm, cz.cperm, cz.n_border)
            out.append((s.label + " (complex)", cz.size, cz.n_border, kl, ku))
        for keys, *_ in self._zbuckets:
            s = self.slots[keys[0][0]]
            v = s.zs[keys[0][1]]
            kl, ku = band_of(v.M, v.L, v.rperm, v.cperm, v.n_border)
            sgn = "".join("+" if t > 0 else "-" for t in v.s)
            out.append((f"{s.label} (complex, s={sgn})", v.size, v.n_border, kl, ku))
        return out

    # ------------------------------------------------------------------ gather / scatter
    def scatter(self, X: np.ndarray, only: frozenset | None = None) -> list:
        """Global vector -> coefficient arrays of the variables (zeros outside the subspace).
        ``only``: names of the variables actually needed; the others come back as ``None``."""
        out = []
        for k, shape in enumerate(self.var_shapes):
            if only is not None and self.variables[k].name not in only:
                out.append(None)
                continue
            a = np.zeros(int(np.prod(shape)), dtype=self.dtype)
            sel = self._col_sel[k]
            a[self.cols_flat[sel]] = X[sel]
            a = a.reshape(shape)
            out.append(a if self.complex else a.real)
        return out

    def gather_state(self, coeffs: Sequence[np.ndarray], check_subspace: bool = True) -> np.ndarray:
        """Coefficient arrays -> global vector; refuses data outside the symmetry subspace."""
        X = np.zeros(self.n, dtype=self.dtype)
        for k, a in enumerate(coeffs):
            a = np.asarray(a).reshape(-1)
            a = self._refuse_lossy(a, f"initial data for {self.variables[k].name}")
            sel = self._col_sel[k]
            X[sel] = a[self.cols_flat[sel]]
            if check_subspace and self.reduced:
                kept = np.zeros(a.size, bool)
                kept[self.cols_flat[sel]] = True
                lost = np.abs(a[~kept])
                if lost.size and lost.max() > 1e-12 * np.abs(a).max():   # relative to the data (critic review)
                    raise SymmetryError(f"initial data for {self.variables[k].name} has components outside the "
                                        f"symmetry subspace (max {lost.max():.2e})",
                                        fix="project the data on the subspace (solver.symmetrize_state(X)) "
                                            "or drop the symmetry")
        return X

    def gather_rhs(self, eq_coeffs: Sequence[np.ndarray | None]) -> np.ndarray:
        """Equation RHS coefficients (Chebyshev T along z) -> global row vector, each row
        converted to its equation's C^(lam) space."""
        b = np.zeros(self.n, dtype=self.dtype)
        zc = self.plan.layout.zcoord
        coords = self.plan.domain.coordsys.coords
        for (k, lam), sel in self._row_sel.items():
            c = eq_coeffs[k]
            if c is None:
                continue
            if lam > 0:
                eq = self.plan.problem.equations[k]
                ax = eq.lhs.rank + coords.index(zc)
                if c.shape[ax] > 1:
                    S = self._conv.get(lam)
                    if S is None:
                        S = self._conv[lam] = self.plan.layout.zconv(lam).tocsr()
                    cm = np.moveaxis(c, ax, 0)
                    c = np.moveaxis((S @ cm.reshape(cm.shape[0], -1)).reshape(cm.shape), 0, ax)
            c = self._refuse_lossy(np.asarray(c), f"right-hand side of equation {k}")
            b[sel] = c.reshape(-1)[self.rows_flat[sel]]
        return b

    def _refuse_lossy(self, a: np.ndarray, what: str) -> np.ndarray:
        """``a`` ready for this system's dtype: complex data with a non-zero imaginary part is
        refused in a real system (the cast would drop it silently); an exactly
        zero imaginary part is exact and its real part is returned."""
        if self.complex or not np.iscomplexobj(a) or a.size == 0:
            return a
        im = float(np.max(np.abs(a.imag)))
        if im != 0.0:
            raise DtypeError(f"{what} is complex (max |imag| = {im:.3e}) but the system is real: "
                             "the imaginary part would be dropped",
                             fix="declare the unknowns complex (Field(..., dtype=complex)) or pass "
                                 "real data")
        return a.real

    def explain(self) -> str:
        """Groups, unknowns, space, dtype, ordering and solver buckets of the system."""
        lines = [f"GlobalSystem: {len(self.slots)} group(s), {self.n} unknowns "
                 f"({'symmetry subspace' if self.reduced else 'full space'}), dtype "
                 f"{np.dtype(self.dtype).name}, ordering={self.ordering}, complexify="
                 f"{self.complexify}" + ((" (symmetry subspace: groups already real with one of "
                 "cos/-sin per object, nothing to complexify)" if self.reduced else
                 " (RealFourier cos/-sin pairs solved as A + iB, structure checked)")
                 if self.complexify else ""),
                 *([f"  groups assembled on {self.build_workers} worker processes (forked; same "
                    "system as the serial assembly)"] if (self.build_workers or 1) > 1 else []),
                 f"  {len(self._buckets)} solver bucket(s) (groups sharing one sparsity pattern, "
                 "batched C++ bordered banded solves)"]
        for label, n, r, kl, ku in self.bands():
            lines.append(f"  [{label}] n={n}, border rows={r}, band kl={kl} ku={ku}")
        lines.append(f"  {len(self._cbuckets)} complexified bucket(s)")
        if self._zbuckets:
            lines.append(f"  {len(self._zbuckets)} bucket(s) of complex modes exp(i(k.x)) from "
                         "cos/sin products in >= 2 RealFourier directions (complex linearity "
                         "checked per group)")
            stats = getattr(self, "_share_stats", {})
            if not self.share_factors:
                lines.append("  shared factors off (share_factors=False): every bucket factors its own matrices")
            elif stats:
                n_sh, n_cand = max(stats.values())
                lines.append(f"  {n_sh} of {n_cand} candidate complex-mode bucket(s) solved with the factors of "
                             "their other sign vector (B = D_r A D_c, D = diag(+-1), checked entry by "
                             "entry: same pivots, bit-identical solves, half their factor memory)")
        if self.decouple:
            nb = sum(1 for s in self.slots if s.block)
            lines.append(f"  decouple=True: {nb} slot(s) are decoupled blocks of their group "
                         "(connected components of |L| + |M|, solved separately; exact)")
        if self._weak_note:
            lines.append("  " + self._weak_note)
        if note := pivoted_text(self._factors):
            lines.append("  " + note)
        return "\n".join(lines)


def band_of(M, L, rperm, cperm, n_border: int) -> tuple[int, int]:
    """(kl, ku) of the bulk rows (all but the first ``n_border`` rows, the border) of the
    permuted pattern of |M| + |L|: the measure of ``measure_band`` in
    core/include/conatus/banded.hpp, structural (no factorization; System.bands)."""
    A = (abs(sp.csr_matrix(M)) + abs(sp.csr_matrix(L))).tocsr()[rperm][:, cperm].tocoo()
    keep = (A.row >= n_border) & (A.data != 0)
    if not keep.any():
        return 0, 0
    d = A.row[keep].astype(np.int64) - A.col[keep].astype(np.int64)
    return max(int(d.max()), 0), max(int(-d.min()), 0)

