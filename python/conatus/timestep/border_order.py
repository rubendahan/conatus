"""Border ordering of one group of the global IVP system (``GlobalSystem._ordering``).

The interleaved ordering puts each boundary / constraint row first, with the column it pins
(a low Chebyshev mode of the variable it constrains), and sorts the remaining rows and columns
by Chebyshev index so that the bulk is banded. This module holds the pairing of border rows
with columns (``_BorderPinner``, its retry most-constrained-first, the compound-interval
quotas per piece) and the sort of the bulk (``_banded_order``); ``GlobalSystem`` assembles the
permutations from them. Kept apart from the stacking and solving of the groups because it is a
self-contained combinatorial problem on one sparsity pattern.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import structural_rank

from ..discretize.plan import RankError


def _piece_quotas(plan, n, patc, col_n, col_kind, rm, kinds):
    """Compound Chebyshev axis: (piece of a z-index, tau columns per piece, zero counters, piece
    offsets); (None, {}, {}, None) for any other plan (polar and spherical systems share the
    ordering code and have no compound axis). A tau column belongs to the piece of the bulk rows
    it is lifted into (median z-index of its rows)."""
    fam = getattr(getattr(plan, "layout", None), "zfam", None)
    offs = getattr(fam, "offsets", None)
    if offs is None:
        return None, {}, {}, None
    offs = np.asarray(offs)

    def piece(nn: int) -> int:
        return int(np.searchsorted(offs, nn, side="right") - 1)

    quota: dict[int, int] = {}
    for j in range(n):
        if col_kind[j] == "field" and col_n[j] is not None:
            continue
        rows = [r for r in patc.indices[patc.indptr[j]:patc.indptr[j + 1]]
                if kinds[r] == "bulk" and rm[r][2] is not None]
        if rows:
            p = piece(int(np.median([rm[r][2] for r in rows])))
            quota[p] = quota.get(p, 0) + 1
    return piece, quota, {p: 0 for p in range(len(offs))}, offs


def _compound_pinning(pat, border, pinned, kinds, col_n, col_kind, piece, offs, label):
    """Pinned columns on a compound interval such that the banded part stays square on every
    piece and every decoupled block within it (cos/sin halves of a real Fourier group, ...).

    The greedy per-piece quota above is kept when it works (structural rank of the banded part);
    with two or more interfaces it can hand a piece's last interface row to the wrong piece or
    the wrong cos/sin half (Fourier x 3 pieces, "banded part is singular").
    Then the columns are those that the border rows take in a perfect matching of the whole
    pattern of minimal weight (weight 1 + mode within its piece for a field column of a border
    row, 10^6 for any other column of a border row, 1 for a bulk row): a perfect matching exists
    (structural rank checked by the caller's system), and the bulk rows are then matched inside
    the remaining columns, so the banded part is structurally nonsingular."""
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    n = pat.shape[0]
    is_border = np.zeros(n, bool)
    is_border[border] = True
    rest = np.setdiff1d(np.arange(n), pinned)
    bulk = np.nonzero(~is_border)[0]
    if structural_rank(sp.csr_matrix(pat[bulk][:, rest])) == len(bulk):
        return pinned
    P = sp.csr_matrix(pat, dtype=float, copy=True)
    P.data[:] = 1.0
    for i in border:
        lo, hi = P.indptr[i], P.indptr[i + 1]
        for t in range(lo, hi):
            j = P.indices[t]
            P.data[t] = (1.0 + col_n[j] - offs[piece(col_n[j])]
                         if col_kind[j] == "field" and col_n[j] is not None else 1e6)
    try:
        _rows, cols = min_weight_full_bipartite_matching(P)
    except ValueError as err:
        raise RankError(f"[{label}] compound interval: no ordering keeps the banded part square "
                        f"({err})") from None
    return [int(cols[i]) for i in border]


class _BorderPinner:
    """Pairing of the border (boundary / constraint) rows of one group with z-mode columns:
    each border row pins one column, removed from the banded part."""

    def __init__(self, label, pat, cm, kinds, col_n, col_kind, quotas) -> None:
        self.label, self.pat, self.cm, self.kinds = label, pat, cm, kinds
        self.col_n, self.col_kind = col_n, col_kind
        self.piece, self.quota, self.used, self.offs = quotas
        self.n = pat.shape[0]
        self.pinned: list[int] = []
        self.taken = np.zeros(self.n, bool)

    def _row_cols(self, i):
        """Column indices of the nonzeros of row i."""
        pat = self.pat
        return pat.indices[pat.indptr[i]:pat.indptr[i + 1]]

    def initial_order(self, border: list) -> list:
        """On a compound interval, rows confined to one piece (wall conditions) first, interface
        rows after: each then takes a column in the piece with the most pinned columns still
        owed (see ``key``); elsewhere the plan order."""
        if self.piece is None:
            return border
        col_n, piece = self.col_n, self.piece

        def npieces(i):
            cols = self._row_cols(i)
            return len({piece(col_n[j]) for j in cols if col_n[j] is not None})
        return sorted(border, key=lambda i: (npieces(i), i))

    def key(self, j):
        """Lowest z-mode first; on a compound interval, first the piece owing the most
        pinned columns, then the lowest mode of that piece."""
        col_n, piece = self.col_n, self.piece
        if piece is None:
            return (col_n[j] if col_n[j] is not None else 10 ** 9, j)
        if col_n[j] is None:
            return (1, 0, 10 ** 9, j)
        p = piece(col_n[j])
        return (0, -(self.quota.get(p, 0) - self.used[p]), col_n[j] - self.offs[p], j)

    def pin(self, rows) -> None:
        """Greedy: each border row takes its lowest free z-mode column."""
        col_n, col_kind, piece, taken = self.col_n, self.col_kind, self.piece, self.taken
        used, quota = self.used, self.quota
        for i in rows:
            nz = self._row_cols(i)
            cand = [j for j in nz if not taken[j] and col_kind[j] == "field" and col_n[j] is not None]
            if piece is not None:
                # compound interval: the pinned columns of each piece must match its tau columns,
                # or the banded part splits into non-square diagonal blocks (singular)
                inq = [j for j in cand if used[piece(col_n[j])] < quota.get(piece(col_n[j]), 0)]
                cand = inq or cand
            if not cand:
                cand = [j for j in nz if not taken[j]]
            if not cand:
                raise RankError(f"[{self.label}] boundary/constraint row {i} has no free column")
            j = min(cand, key=self.key)
            if piece is not None and col_n[j] is not None:
                used[piece(col_n[j])] += 1
            self.pinned.append(j)
            taken[j] = True

    def gaps(self) -> bool:
        """Some unknown has pinned z-modes that are not its lowest ones (0, 1, ..., k-1)."""
        col_n, col_kind, cm = self.col_n, self.col_kind, self.cm
        per: dict = {}
        for j in self.pinned:
            if col_kind[j] == "field" and col_n[j] is not None:
                per.setdefault((cm[j][0], cm[j][1]), []).append(col_n[j])
        return any(sorted(v) != list(range(len(v))) for v in per.values())

    def bulk_singular(self) -> bool:
        """The bulk rows on the free columns are structurally rank deficient."""
        n, taken, kinds = self.n, self.taken, self.kinds
        rest = [j for j in range(n) if not taken[j]]
        bulk = [i for i in range(n) if kinds[i] == "bulk"]
        return structural_rank(sp.csr_matrix(self.pat[bulk][:, rest])) < len(bulk)

    def retry_most_constrained_first(self, border: list) -> list:
        """Pin again with the most constrained rows first; returns the new border order.

        An integral constraint int(u) = c has zero coefficients on the odd Chebyshev modes;
        taken after a Dirichlet row (which took T_0) it pinned T_2 and left the odd modes one
        column short in the banded part (structurally singular: "banded part is singular" from
        the C++ solver). Retry with the most constrained rows first (fewest candidate columns).
        Only reached when some pinned modes are not the lowest ones AND the banded part is
        singular: Dirichlet / Neumann / Robin rows never get here, so their ordering and their
        numbers are unchanged."""
        col_n, col_kind = self.col_n, self.col_kind

        def ncand(i):
            nz = self._row_cols(i)
            return sum(1 for j in nz if col_kind[j] == "field" and col_n[j] is not None)
        self.pinned.clear()
        self.taken[:] = False
        border = sorted(border, key=lambda i: (ncand(i), i))
        self.pin(border)
        if self.bulk_singular():                         # not fixed by the retry: say why
            raise RankError(
                f"[{self.label}] the boundary/constraint rows cannot be paired with z-modes so "
                "that the remaining (banded) system is invertible",
                fix="check the conditions with plan.rank_report(group); an integral or "
                    "nonlocal constraint must leave a condition on each mode the operator "
                    "annihilates")
        return border


def _banded_order(n, kinds, rm, col_n, col_kind, patc, taken) -> tuple[list, list]:
    """(bulk rows, free columns) sorted by z-mode, so that the banded part has a narrow band."""
    row_key = np.array([rm[i][2] if rm[i][2] is not None else -1 for i in range(n)], float)
    bulk = [i for i in range(n) if kinds[i] == "bulk"]
    bulk.sort(key=lambda i: (row_key[i], i))
    is_bulk = np.zeros(n, bool)
    is_bulk[bulk] = True
    ckey = np.empty(n)
    for j in range(n):
        if col_n[j] is not None and col_kind[j] == "field":
            ckey[j] = col_n[j]
        else:
            rows = patc.indices[patc.indptr[j]:patc.indptr[j + 1]]
            rows = rows[is_bulk[rows]]
            # a lifted tau spreads over a few rows (T_{N+n} converted to C^(lam)): centring it
            # on their median key halves the band compared to either end
            ckey[j] = float(np.median(row_key[rows])) if rows.size else np.inf
    rest = [j for j in range(n) if not taken[j]]
    rest.sort(key=lambda j: (ckey[j], j))
    return bulk, rest
