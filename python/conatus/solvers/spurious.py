"""Spectral-tail test of eigenvectors: the cheap spurious-mode flag of every eigenvalue result.

. A tau discretization of a problem with walls has finite
eigenvalues that belong to no physical mode (Gardner, Trogdon & Douglass 1989 for Orr-Sommerfeld):
OS at N = 64 without a filter put c = 0.0174 + 1470 i first, with a backward residual of 3e-17, so
the residual (the project's proof of a mode) cannot catch them. Their eigenvectors can: the
energy of such a mode sits in the last coefficients of the non-periodic axis (relative tail
energy 0.96..1.0 measured), while a resolved mode has a tail of 1e-17..1e-7 there.

Test (declared in :mod:`conatus.tolerances`): for each unknown of the mode (tau variables left out)
that depends on the non-periodic coordinate, the energy sum |c_n|^2 of its coefficients in the
last ``SPURIOUS_TAIL_FRACTION`` of that axis (at least two coefficients; per piece of a compound
axis), divided by its total energy; the mode's tail is the largest of these ratios over the
unknowns that carry at least ``SPURIOUS_SIGNIFICANT`` of the energy of the most excited one (a
field that the mode does not excite is round-off, never judged). A tail above
``SPURIOUS_TAIL_TOL`` flags the mode: it stays in the result (``values``, ``mode(i)``), is listed
by ``explain()``, and is ranked after every mode that passes by ``order()``; ``least_stable`` and
``critical`` never select it. It is a detection, not a filter: the drift test
(``drift=N2, drift_tol=``) stays the stronger opt-in filter that removes modes. ``spurious="none"``
switches the flag off (declared in the result).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._scales import spectral_scale
from ..ir.tails import energy_tails as spectral_tails
from ..tolerances import SPURIOUS_TAIL_FRACTION, SPURIOUS_TAIL_TOL

__all__ = ["SPURIOUS_MODES", "check_spurious", "tail_layout", "spectral_tails", "check_selected",
           "check_conditioning", "check_drift_modes", "check_variation",
           "unresolved_sentence"]

#: Accepted values of ``spurious=`` (default ``"tail"``).
SPURIOUS_MODES = ("tail", "none")


def check_spurious(spurious: Any, where: str) -> str:
    """``spurious`` validated (``"tail"`` or ``"none"``), else :class:`OptionError`."""
    if spurious not in SPURIOUS_MODES:
        from ..errors import OptionError, did_you_mean
        raise OptionError(f"{where}(spurious={spurious!r})",
                          why="'tail' flags the modes whose eigenvector has its energy in the last "
                              "coefficients (spurious tau modes) and ranks them last; 'none' "
                              "switches the flag off",
                          fix="spurious='tail' (default) or spurious='none'"
                              + did_you_mean(str(spurious), SPURIOUS_MODES),
                          doc="docs/site/guide/dynamics/eigenvalues.md")
    return spurious


def _pieces(basis: Any, nz: int) -> list[tuple[int, int]]:
    """(start, stop) of each piece of the non-periodic axis (one piece unless compound)."""
    sizes = getattr(basis, "sizes", None)
    if sizes and sum(sizes) == nz:
        out, s = [], 0
        for n in sizes:
            out.append((s, s + int(n)))
            s += int(n)
        return out
    return [(0, nz)]


class PiecesHigh(list):
    """The layout of :func:`tail_layout` for an equation of order four or more on an interval in pieces."""


def tail_level(layout: Any) -> tuple[str, float]:
    """(name, value) of the declared level above which the tail of a selected mode makes it under-resolved."""
    from .. import tolerances as T
    name = "UNRESOLVED_TAIL_TOL_PIECES" if isinstance(layout, PiecesHigh) else "UNRESOLVED_TAIL_TOL"
    return name, getattr(T, name)


def tail_layout(plan: Any, group: Any, reduced: bool, *,
                require_tau: bool = True) -> tuple[list, str] | tuple[None, str]:
    """([(unknown, index array (rows, nz), pieces)], note) of the vectors of ``group`` of
    ``plan``, or (None, why) when the test does not apply (no tau unless ``require_tau`` is
    false, no non-periodic axis, a plan without the Cartesian layout). Mapped plans
    are read along the mapped axis only, not along their Fourier axes. Polar and spherical plans
    get the layout of :func:`conatus.discretize.curvilinear_tails.eigen_layout` (radial and
    degree-l lines, mean-free). Indices are into the
    vector the solver returns (reduced or full), -1 where a coefficient is outside the symmetry
    subspace. Each row is one (component, Fourier index) line along the non-periodic axis;
    ``pieces`` are the (start, stop) of the pieces of a compound basis along that line."""
    from .evp_modes import _tau_names, _unpack
    from ..discretize.curvilinear_tails import eigen_layout, is_curvilinear
    if is_curvilinear(plan):
        # polar and spherical plans: radial lines, and degree-l lines in a
        # spherical group holding several degrees; mean-free energy ratio. Judged with or
        # without taus: it is the resolution check of these plans, not only the tau-mode flag
        return eigen_layout(plan, group, reduced)
    if hasattr(plan, "wall_lines"):          # a mapped domain: every Fourier mode in one group
        lines = [(v.name, idx, [(0, plan.Nz)]) for v, idx in plan.wall_lines()]
        return (lines or None) if plan.taus or not require_tau else None, ""
    if not hasattr(plan, "var_layouts") or not hasattr(getattr(plan, "layout", None),
                                                         "fourier_indices"):
        return None, ("spectral-tail test not available for this plan "
                      f"({type(plan).__name__}): no spurious-mode flag")
    try:
        taus = _tau_names(plan)
    except AttributeError:                   # a plan without the IR layout has no tau to report
        taus = set()
    except Exception as err:  # noqa: BLE001 -- reported on the result, not hidden (audit 0.1.2, F37)
        return None, ("spectral-tail test unavailable: the tau variables could not be identified "
                      f"({type(err).__name__}: {err}); no spurious-mode flag")
    if not taus and require_tau:
        return None, ""                      # no tau: no spurious tau mode to flag
    zc = plan.layout.zcoord
    if zc is None:
        return None, ""
    coords = plan.domain.coordsys.coords
    gm = plan.matrices(group, reduced) if reduced else None
    n_full = plan.matrices(group, False).L.shape[1]
    probe = _unpack(plan, group, np.arange(1, n_full + 1, dtype=float))
    if reduced:                              # full index -> position in the reduced vector
        pos = np.full(n_full + 1, -1, dtype=np.int64)
        pos[np.asarray(gm.col_index) + 1] = np.arange(len(gm.col_index))
    out = []
    basis = plan.domain.basis(zc)
    for v in plan.variables:
        if v.name in taus:
            continue
        arr = np.asarray(probe[v.name]).real.astype(np.int64)
        za = arr.ndim - len(coords) + coords.index(zc)
        idx = np.moveaxis(arr, za, -1).reshape(-1, arr.shape[za])
        idx = idx[np.any(idx > 0, axis=1)]
        if idx.size == 0 or idx.shape[1] < 4:
            continue                         # no dependence on the wall coordinate
        idx = (pos[idx] if reduced else idx - 1)
        out.append((v.name, idx, _pieces(basis, idx.shape[1])))
    if not out:
        return None, ""
    if any(len(pieces) > 1 for _, _, pieces in out) and any(
            eq.lhs.order_in(zc, plan.variables) >= 4 for eq in plan.problem.equations):
        return PiecesHigh(out), ""
    return out, ""


def flag(res: Any, layout: list | None, note: str, scale: np.ndarray | None = None) -> None:
    """Set ``res.tails``, ``res.spurious`` and ``res.spurious_note`` (in place). ``scale``: unit
    factor of each vector entry (:func:`unit_scale`), so the unknowns are compared in their own
    units."""
    if layout is None or res.vectors is None or res.values.size == 0:
        res.tails, res.spurious = None, None
        res.spurious_note = note
        return
    res.tails = spectral_tails(layout, res.vectors, scale)
    res._tail_axes, res._tail_level = _axes(layout), tail_level(layout)
    res.spurious = res.tails > SPURIOUS_TAIL_TOL
    res.spurious_note = (
        f"spectral-tail test (default, spurious='tail'): {int(res.spurious.sum())} of "
        f"{res.values.size} modes flagged as spurious tau or unresolved modes (relative energy in the last "
        f"{SPURIOUS_TAIL_FRACTION:g} of the {_axes(layout)} coefficients above SPURIOUS_TAIL_TOL = "
        f"{SPURIOUS_TAIL_TOL:g}); they are kept and ranked last by order()")


#: Reach of the one-to-one count of the drift test, in drift tolerances: a kept mode may be paired
#: with any finer eigenvalue within it. One tolerance is enough on every right spectrum measured
#: (convection Pr 0.01 to 100, Hartmann flow, Taylor-Couette, pipe, Orr-Sommerfeld, double and
#: defective eigenvalues); the factor leaves room for rounding, and a wrong mode nearer than this to an
#: eigenvalue of its own is not seen.
DRIFT_COUNT_REACH = 10.0
#: Tie-break inside a group of kept modes that outnumbers its finer eigenvalues: part of an unknown
#: of a mode outside the finer eigenvectors there (relative to the unknown, the largest over the
#: unknowns) above which that mode is the one named; when the vectors do not decide, the whole group
#: is. It decides nothing alone: right modes reach 50 (convection at small Prandtl number, an unknown
#: driven at a scale N does not hold while the eigenvalue is set by another).
DRIFT_VECTOR_TOL = 0.3


def _on_finer(layout: Any, finer: Any, V: np.ndarray, n_fine: int, scale: np.ndarray | None
              ) -> tuple[np.ndarray, list, np.ndarray] | str:
    """The columns of ``V`` (vectors of the coarse group, lines ``layout``) written with the
    coefficients of the finer group (lines ``finer``, vectors of length ``n_fine``), zero beyond the
    coarse ones: (the padded vectors, the entries of the finer vector that each unknown's lines
    hold, the unit factor of each unknown). A sentence when the coarse coefficients are not a
    subset of the finer ones. Each unknown is taken once (a spherical group lists it
    twice, along r and along l)."""
    out = np.zeros((n_fine, V.shape[1]), dtype=complex)
    entries, weights, seen = [], [], set()
    if len(layout) != len(finer):
        return "the two resolutions do not hold the same unknowns"
    for (name, ia, pa), (nb, ib, pb) in zip(layout, finer, strict=True):
        if name in seen:
            continue
        seen.add(name)
        if name != nb or ia.shape[0] != ib.shape[0] or len(pa) != len(pb):
            return f"the coefficient lines of {name!r} differ in number between the resolutions"
        for (a0, a1), (b0, b1) in zip(pa, pb, strict=True):
            if b1 - b0 < a1 - a0:
                return f"{name!r} has fewer coefficients on a piece of the finer axis"
            ja, jb = ia[:, a0:a1].ravel(), ib[:, b0:b0 + a1 - a0].ravel()
            held = ja >= 0
            if np.any(jb[held] < 0):
                return f"the coefficients of {name!r} are not a subset of the finer ones"
            out[jb[held]] = V[ja[held]]
        w = 1.0 if scale is None or not np.any(ia >= 0) else float(np.median(scale[ia[ia >= 0]]))
        if np.any(ib >= 0):
            entries.append(ib[ib >= 0])
            weights.append(w)
    return out, entries, np.array(weights)


def _outside(x: np.ndarray, B: np.ndarray) -> np.ndarray:
    """The part of ``x`` outside the span of the columns of ``B``."""
    q, sv, _ = np.linalg.svd(B, full_matrices=False)
    q = q[:, sv > np.sqrt(np.finfo(float).eps) * sv[0]]
    return x - q @ (q.conj().T @ x)


def _largest_share(rest: np.ndarray, x: np.ndarray, cuts: np.ndarray) -> float:
    """Largest over the unknowns (entries ``cuts[k]:cuts[k + 1]``) of ||rest|| / ||x||, an unknown the
    mode does not excite (SPURIOUS_SIGNIFICANT) left out. Per unknown: the wrong part of a mode
    may be small beside another unknown it drives."""
    from ..tolerances import SPURIOUS_SIGNIFICANT
    size, left = (np.add.reduceat(np.abs(v) ** 2, cuts[:-1]) for v in (x, rest))
    on = (size > 0) & (size >= SPURIOUS_SIGNIFICANT * size.max())
    return float(np.sqrt((left[on] / size[on]).max())) if on.any() else 0.0


def _outnumbered(dist: np.ndarray, width: float) -> list[tuple[list[int], int]]:
    """Groups of rows (kept modes) that cannot each have a column (finer eigenvalue) of their own
    within ``width``: [(rows, how many too many)], from a maximum one-to-one matching. The rows of a
    group are those that could be the one left over (alternating paths from an unpaired row)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    near = dist <= width
    column = maximum_bipartite_matching(csr_matrix(near), perm_type="column")
    owner = {int(c): row for row, c in enumerate(column) if c >= 0}
    groups: list[tuple[set, int]] = []
    for start in np.flatnonzero(column < 0):
        rows, todo = {int(start)}, [int(start)]
        while todo:
            for c in np.flatnonzero(near[todo.pop()]):
                row = owner[int(c)]                  # an unowned column would have been matched
                if row not in rows:
                    rows.add(row)
                    todo.append(row)
        extra = 1
        for old in [g for g in groups if g[0] & rows]:
            groups.remove(old)
            rows, extra = rows | old[0], extra + old[1]
        groups.append((rows, extra))
    return [(sorted(rows), extra) for rows, extra in groups]


def _shares_outside(res: Any, hi: Any, compared: tuple, near: np.ndarray, rows: list[int]
                    ) -> np.ndarray | None:
    """For the modes ``rows`` of ``res``: the largest part of an unknown outside the finer eigenvectors
    ``near`` them. None when the two resolutions cannot be compared coefficient by coefficient."""
    layout, finer, scale, _ = compared
    padded = _on_finer(layout, finer, res.vectors[:, rows], hi.vectors.shape[0], scale)
    if isinstance(padded, str):
        return None
    X, parts, w = padded
    cuts = np.cumsum([0] + [e.size for e in parts])
    entries, w = np.concatenate(parts), np.repeat(w, np.diff(cuts))
    out = []
    for x, columns in zip(X.T, near, strict=True):
        a, B = x[entries] * w, hi.vectors[np.ix_(entries, np.flatnonzero(columns))] * w[:, None]
        nb = np.linalg.norm(B, axis=0)
        out.append(_largest_share(_outside(a, B / np.where(nb > 0, nb, 1.0)), a, cuts))
    return np.array(out)


def check_drift_modes(res: Any, hi: Any, compared: tuple | None, tol: float,
                      complete: bool, warn: bool = True) -> None:
    """What the drift test cannot see by taking the nearest finer eigenvalue, whoever has it. ``res``:
    the kept modes; ``hi``: the finer result; ``compared``: (lines, finer lines, unit factors, finer
    ones) of their vectors, or None.

    * ``res.drift_unconfirmed``: more kept modes than finer eigenvalues at one place, so one of them has
      no eigenvalue of its own there. An unresolved mode of one unknown whose wrong eigenvalue falls
      on a resolved eigenvalue of another has a drift of 1e-13 (u'' - A u = s u beside v'' = s v,
      N = 32, A = -928.262: the u mode is 4 % off its own eigenvalue). The kept modes are paired one
      to one with the finer eigenvalues within DRIFT_COUNT_REACH ``tol``; in a group with too few, the
      eigenvector names the mode (DRIFT_VECTOR_TOL) or, when it does not (a wrong mode that drives the
      resonant unknown has the vector of the right one to 1e-9), the whole group is marked. Marked and
      warned, never removed. ``complete``: ``hi`` holds every eigenvalue (dense); otherwise there is
      nothing to count, and the log says so.
    * ``res.drift_tails``: the spectral tail of the finer mode matched (the smallest over the modes
      within ``tol``), read by :func:`check_selected`.

    ``warn=False``: the marks and the note only, for a caller that judges the mode it selects."""
    from .evp import drift_references
    size, floor = drift_references(res.values, hi.values)
    ref = np.maximum(np.maximum(size, floor), np.finfo(float).tiny)
    dist = np.abs(np.asarray(hi.values)[None, :] - np.asarray(res.values)[:, None]) / ref[:, None]
    if res.tails is not None and compared is not None:
        fine = spectral_tails(compared[1], hi.vectors, compared[3])
        res.drift_tails = np.where(dist <= tol, fine[None, :], np.inf).min(axis=1)
    if not complete:
        res.log.append("one-to-one count of the kept modes against the finer eigenvalues skipped: "
                       "only method='dense' returns every finer eigenvalue, so a mode standing on "
                       "the eigenvalue of another one is not seen")
        return
    near = dist <= DRIFT_COUNT_REACH * tol
    groups = _outnumbered(dist, DRIFT_COUNT_REACH * tol)
    res.drift_unconfirmed = bad = np.zeros(res.values.size, dtype=bool)
    res._drift_crowded = crowded = np.zeros(res.values.size, dtype=bool)   # every mode of a group in excess
    res.log.append(f"kept modes paired one to one with the finer eigenvalues within "
                   f"{DRIFT_COUNT_REACH * tol:.0e}: {sum(extra for _, extra in groups)} without one")
    if not groups:
        return
    for rows, extra in groups:
        named = np.array(rows)
        part = None if compared is None else _shares_outside(res, hi, compared, near[rows], rows)
        if part is not None and np.count_nonzero(part > DRIFT_VECTOR_TOL) == extra:
            named = named[part > DRIFT_VECTOR_TOL]
        bad[named] = True
        crowded[rows] = True
    order = res.order()
    j = int(order[bad[order]][0])
    rows, extra = next(g for g in groups if j in g[0])
    res.drift_note = (
        f"{int(bad.sum())} mode(s) kept by the drift test are in doubt"
        + (", the mode reported first (order()[0]) among them" if bad[int(order[0])] else "")
        + f": at {res.eigenvalue} = {complex(res.values[j]):.10g} (index {j}) stand {len(rows)} modes, "
        f"and the finer resolution has {len(rows) - extra} eigenvalue(s) there. {extra} of them is "
        "an unresolved mode that fell on the eigenvalue of another one: its own eigenvalue is "
        "elsewhere. Kept and marked in drift_unconfirmed; raise N (and the drift resolution) to "
        "separate them")
    if warn:
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(res.drift_note, CorrectnessWarning)


def _inverse_step(L: Any, M: Any, s: complex, offset: float, x: np.ndarray) -> np.ndarray | None:
    """(s' - s)(L + s' M)^-1 M x with s' = ``s`` moved by ``offset`` off the real axis: ``x`` itself
    when it is an eigenvector at ``s``, almost nothing of an eigenvector of an eigenvalue farther than
    ``offset``. None when the factorisation fails."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from .evp import SHIFT_GUARD_DIRECTION
    M = sp.csc_matrix(M, dtype=complex)
    d = offset * SHIFT_GUARD_DIRECTION
    try:
        y = d * spla.splu((sp.csc_matrix(L, dtype=complex) + (s + d) * M).tocsc()).solve(M @ x)
    except RuntimeError:                       # exactly singular: nothing to add to the first test
        return None
    return y if np.all(np.isfinite(y)) and np.any(y) else None


#: The coefficients of the last tenth of a line count as reproduced by one step of inverse iteration
#: when they change by less than this fraction; the rounding of the eigensolver does not reproduce.
REPRODUCED = 0.1


def _unresolved_variations(layout: Any, x: np.ndarray, scale: np.ndarray | None) -> dict:
    """{unknown: (tail over variation, variation over the unknown, tail entries of ``x``)} of the
    unknowns of the vector ``x`` whose variation along the lines is unresolved: the amplitude of the
    last SPURIOUS_TAIL_FRACTION of the coefficients, less the rounding of the constant
    (OFFSET_ROUNDING eps times the unknown), above sqrt(UNRESOLVED_TAIL_TOL) of the amplitude above
    the constant function (the first coefficient of each piece). Unknowns that the mode does not
    excite (SPURIOUS_SIGNIFICANT) are not judged."""
    from ..tolerances import OFFSET_ROUNDING, SPURIOUS_SIGNIFICANT, UNRESOLVED_TAIL_TOL
    parts, top = [], 0.0
    for name, idx, pieces in layout:
        C = np.abs(np.where(idx >= 0, x[np.maximum(idx, 0)], 0.0))
        size = float(np.linalg.norm(C))
        w = 1.0 if scale is None or not np.any(idx >= 0) else float(np.median(scale[idx[idx >= 0]]))
        top = max(top, w * size)
        last = [c for a, b in pieces
                for c in range(b - max(2, int(np.ceil(SPURIOUS_TAIL_FRACTION * (b - a)))), b)]
        above = [c for a, b in pieces for c in range(a + 1, b)]
        held = idx[:, last]
        parts.append((name, w * size, size, float(np.linalg.norm(C[:, last])),
                      float(np.linalg.norm(C[:, above])), held[held >= 0]))
    out = {}
    for name, units, size, tail, variation, entries in parts:
        if units < np.sqrt(SPURIOUS_SIGNIFICANT) * top or not variation > 0:
            continue
        rounding = OFFSET_ROUNDING * np.finfo(float).eps * size
        if tail - rounding > np.sqrt(UNRESOLVED_TAIL_TOL) * variation:
            out[name] = (tail / variation, variation / size, entries)
    return out


def check_variation(res: Any, layout: Any, finer: Any, scale: np.ndarray | None,
                    hi_scale: np.ndarray | None, L: Any, M: Any, hi: Any = None) -> None:
    """Second resolution check of the mode reported first, about its constant part. The spectral tail
    is an energy over the whole unknown, so an unresolved layer of amplitude J beside a constant 1 has
    a tail of J^2 and passed below J = 1e-5: u = 1 - J cosh(z / d) / cosh(1 / d), J = 1e-8, was off by
    110 J at the centre, without a word. Here the tail is compared with the variation alone. Its
    eigenvalue may be exact (it is in that example), so the sentence speaks of the eigenfunction.

    A tail that is the rounding of the eigensolver is not a layer: one step of inverse iteration must
    reproduce it (REPRODUCED). With a drift test (``hi``, lines ``finer``) the variation must be
    unresolved at both resolutions. Polar and spherical lines are not judged here: their
    spectral tail already leaves the constant out."""
    if (res.unresolved_note or layout is None or getattr(layout, "mean_rows", None) is not None
            or not res.values.size):
        return
    i = int(res.order()[0])
    x = np.asarray(res.vectors[:, i], complex)
    found = _unresolved_variations(layout, x, scale)
    if found and hi is not None:
        j = int(np.argmin(np.abs(np.asarray(hi.values) - res.values[i])))
        fine = _unresolved_variations(finer, np.asarray(hi.vectors[:, j], complex), hi_scale)
        found = {n: f for n, f in found.items() if n in fine}
    if not found:
        return
    from .._scales import spectral_floor
    from .evp import SHIFT_GUARD
    offset = SHIFT_GUARD * max(abs(res.values[i]), spectral_floor(np.asarray(res.values)))
    y = _inverse_step(L, M, complex(res.values[i]), offset, x)
    if y is not None:
        y = y * (np.vdot(y, x) / np.vdot(y, y))
        found = {n: f for n, f in found.items()
                 if np.linalg.norm(x[f[2]] - y[f[2]]) <= REPRODUCED * np.linalg.norm(x[f[2]])}
    if not found:
        return
    name = max(found, key=lambda n: found[n][0])
    ratio, part, _ = found[name]
    res.unresolved_note = (
        f"the variation of {name!r} in the mode {res.eigenvalue} = {res.values[i]:.10g} (order()[0], "
        f"index {i}) is not resolved: it is {part:.1e} of the unknown, beside a constant, and its last "
        f"{SPURIOUS_TAIL_FRACTION:g} of the coefficients hold {ratio:.1e} of it in amplitude; the "
        "eigenvalue may still be right, the shape of the eigenfunction about its constant is not; "
        "raise N")
    from ..errors import ResolutionWarning, _warn_user
    _warn_user(res.unresolved_note, ResolutionWarning)


def _axes(layout: Any) -> str:
    """What the tail lines of ``layout`` run along, for the sentences (Cartesian: wall-normal)."""
    return getattr(layout, "axes", "wall-normal")


def unit_scale(L: Any, M: Any, groups: Any, n: int) -> np.ndarray | None:
    """Unit factor of each column of the pencil L + s M (every=True: no band), the scale of
    :func:`flag` and ``spectral_tails``; None when it cannot be computed or does not match the
    ``n`` entries of the vectors (the energies are then compared unscaled, as before)."""
    from .._kernels.pencil import unit_column_factors
    try:
        f = unit_column_factors(L, M, groups, every=True)
    except Exception:  # noqa: BLE001 -- a scale that cannot be fitted falls back to raw units
        return None
    f = np.asarray(f, dtype=float)
    return f if f.shape == (n,) and np.all(np.isfinite(f)) and np.all(f > 0) else None


def tail_amplitude(tail: float) -> float:
    """Size of the last coefficients of a mode relative to the mode, for the spectral tail ``tail`` (an *energy*
    fraction): sqrt(tail). It is no estimate of the error of the eigenvalue: Orr-Sommerfeld at N = 32, tail 1e-8,
    eigenvalue right to 4e-5; plane Couette flow at Re = 300, N = 16, tail 1e-6, eigenvalue wrong by 3.5e-2."""
    return float(np.sqrt(max(tail, 0.0)))


def unresolved_sentence(what: str, tail: float, axes: str = "wall-normal",
                        level: tuple[str, float] | None = None) -> str:
    """The one sentence of an under-resolved selected mode; ``level``: that of :func:`tail_level`."""
    from ..tolerances import SPURIOUS_TAIL_FRACTION
    name, value = level or tail_level(None)
    return (f"selected mode under-resolved: {what} has a spectral tail {tail:.1e} > "
            f"{name} = {value:g} (relative energy in the last "
            f"{SPURIOUS_TAIL_FRACTION:g} of its {axes} coefficients), so its value is not "
            f"converged in N: its last coefficients are about sqrt(tail) = {tail_amplitude(tail):.0e} of the "
            "mode, which is no estimate of the error of the eigenvalue (it can be tens of times larger, in shear "
            "flows above all); to measure that error, use drift=N2, drift_tol=1e-6 (only modes found again at N2 are kept) or a larger N")


#: A mode set aside is "less stable" than the mode reported first when its growth exceeds that
#: mode's by more than SET_ASIDE_TOL times the spectral scale of the result. Below that, and above SET_ASIDE_TOL times
#: its own size, the matrices decide (:func:`rounding_errors`): beside fast modes the slowest ones differ by less.
SET_ASIDE_TOL = 1e-8
#: Two growths differ when they are apart by more than this many times the errors that rounding allows on them.
ROUNDING_MARGIN = 10.0
#: Modes of one spectrum, the fastest first, for which those errors are computed (one factorization each).
ROUNDING_ASKED = 4


@dataclass
class Faster:
    """The modes that grow faster than the mode reported (:func:`faster_modes`). ``aside`` and ``finer``: masks over
    the modes set aside and over the finer spectrum, of those to name in a warning. ``far`` and
    ``far_finer``: the ones of the two spectra that are far outside the kept modes and that nothing shows to be a
    mode of the problem: counted (:func:`far_sentence`), not compared; ``resized``: the far modes were compared with
    a coarser grid. ``rounded`` and ``rounded_finer``: infinite eigenvalues of the pencil made finite by rounding,
    counted too (:func:`rounded_sentence`). ``by_tail``: how many of the far ones were left out by the tail and the
    other grid alone, the matrices being too large to be asked (:func:`by_tail_sentence`)."""
    aside: Any
    finer: Any
    far: Any
    far_finer: Any
    rounded: Any
    rounded_finer: Any
    resized: bool = False
    by_tail: int = 0


def faster_modes(kept: Any, g_lead: float, aside: Any, g_aside: Any, tails: Callable | None = None,
                 finer: Any = (), g_finer: Any = (), finer_tails: Callable | None = None, tol: float | None = None,
                 tau_growth: float | None = None, coarser: Callable | None = None,
                 rounded: Callable | None = None, finer_rounded: Callable | None = None,
                 errors: Callable | None = None, finer_errors: Callable | None = None) -> Faster:
    """Which modes grow faster than the mode reported, of growth ``g_lead``, by more than SET_ASIDE_TOL times the
    size of the spectrum, or by less but more than rounding allows (``errors``, ``finer_errors``: the errors allowed
    on the modes whose indices they are given, that of the mode reported included; None: not asked): among the modes ``aside`` that a filter set aside (growth ``g_aside``), and in the
    ``finer`` spectrum of a drift test, where a mode counts when it passes the tail test there and no ``kept``
    mode reproduces it within ``tol``. ``tails``, ``finer_tails``: the spectral tails of the modes whose indices
    they are given (None: not measured); ``rounded``, ``finer_rounded``: which of them are
    infinite eigenvalues that rounding made finite (:func:`no_eigenvalue_near`), asked only of modes about to be named.

    A mode set aside is an under-resolved mode of the problem or a tau mode of the discretization. Up to
    SET_ASIDE_FAR times the largest kept eigenvalue the two are not told apart, and it is named. Beyond, its
    size alone proves nothing: beside a slowly diffusing scalar the kept modes can all be slow ones, and the
    convective modes are far. It is left unnamed only on evidence that it is no mode of the problem:
    almost all its energy sits in the last coefficients (tail above FAR_TAIL_TOL), or it moves with the grid as a
    tau mode does. A tau mode grows by the factor 1 + ``tau_growth`` at least from this grid to the finer one
    (:func:`tau_growth`), a mode of the problem converges. With a finer grid the mode has moved when no finer mode lies
    within FAR_MOVE_SHARE times that growth (FAR_MOVE_TOL at most). Without one, or with one too close to this grid to
    tell, ``coarser()`` is called when a far mode is in doubt: it solves on a coarser grid and
    returns (values, growths, tau_growth from there to this grid), or None. The mode has moved when it is larger, by
    1 + FAR_MOVE_SHARE times that growth, than every mode there that grows faster than the mode reported; a coarser grid
    without such a mode proves nothing. A finer mode within FAR_PAIR_TOL overrules the tail and the move.

    Without ``rounded`` (``finer_rounded``), a far eigenvalue with a tail below GHOST_TAIL_TOL and nothing within
    FAR_MOVE_TOL of it on the other grid is unnamed too. With it the question is put to the matrices: a mode of a flow
    at Peclet 50 is that well resolved at N = 36 and leaves no trace at N = 24."""
    kept, aside, finer = (np.asarray(v, complex) for v in (kept, aside, finer))
    span = float(np.abs(kept).max()) if kept.size else np.inf
    reach = SET_ASIDE_FAR * span

    def grows(values: Any, g: Any, allowed: Callable | None = None) -> Any:
        floor = SET_ASIDE_TOL * max(spectral_scale(np.concatenate([kept, values])), np.finfo(float).tiny)
        ahead = np.asarray(g, float) - g_lead
        out = np.isfinite(values) & (ahead > floor)
        if allowed is not None and np.isfinite(g_lead):
            close = np.flatnonzero(np.isfinite(values) & ~out & (ahead > SET_ASIDE_TOL * np.maximum(np.abs(values), abs(g_lead))))
            close = close[np.argsort(-ahead[close], kind="stable")][:ROUNDING_ASKED]
            if close.size:
                out[close] = ahead[close] > ROUNDING_MARGIN * np.asarray(allowed(close), float)
        return out

    def nearest(values: Any, others: Any) -> Any:
        return np.abs(others[None, :] - values[:, None]).min(axis=1) / np.abs(values) if others.size else (
            np.full(values.size, np.inf))

    def measure(which: Callable | None, js: Any) -> Any:
        return np.full(js.size, np.nan) if which is None or not js.size else np.asarray(which(js))

    def drop_rounded(mask: Any, t: Any, js: Any, test: Callable | None) -> Any:
        """Those of ``mask`` that pass the tail test and are rounding; taken out of ``mask``."""
        out = np.zeros(mask.size, bool)
        ask = js[(t <= SPURIOUS_TAIL_TOL) & mask[js]]
        if test is not None and ask.size:
            out[ask] = np.asarray(test(ask), bool)
            mask &= ~out
        return out

    worse = grows(aside, g_aside, errors)
    every = np.flatnonzero(worse)
    t = measure(tails, every)
    js = np.abs(aside[every]) > reach
    far, resized, by_tail = np.zeros(aside.size, bool), False, 0
    if js.any():
        ts, values = t[js], aside[every[js]]
        near = nearest(values, finer[np.isfinite(finer)])
        move, pair = FAR_MOVE_TOL, FAR_PAIR_TOL
        if tau_growth is not None:
            move = min(move, FAR_MOVE_SHARE * tau_growth)
            pair = min(pair, move) if move > 0 else pair
        moved = np.zeros(ts.size, bool)
        if finer.size and move > 0:
            moved = (near > move) & ~((ts <= SPURIOUS_TAIL_TOL) & ((ts > GHOST_TAIL_TOL) | (rounded is not None)))
        elif coarser is not None and not (ts > FAR_TAIL_TOL).all():
            there = coarser()
            if there is not None:
                other, g_other, growth = there
                faster = np.asarray(other, complex)[grows(np.asarray(other, complex), g_other)]
                resized = bool(faster.size)
                if resized:
                    moved = (np.abs(values) >= (1 + FAR_MOVE_SHARE * growth) * np.abs(faster).max()) & ~(
                        ts <= SPURIOUS_TAIL_TOL)
        far[every[js]] = ((ts > FAR_TAIL_TOL) | moved) & (near > pair)
        by_tail = int((far[every[js]] & (ts <= GHOST_TAIL_TOL)).sum())
    named = worse & ~far
    ghosts = drop_rounded(named, t, every, rounded)
    unseen = grows(finer, g_finer, finer_errors) & finer_without_partner(kept, finer, tol or 0.0)
    ks = np.flatnonzero(unseen)
    t = measure(finer_tails, ks)
    coarse = np.concatenate([kept, aside[np.isfinite(aside)]])
    ghost = (np.abs(finer[ks]) > reach) & (t <= GHOST_TAIL_TOL) & (nearest(finer[ks], coarse) > FAR_MOVE_TOL)
    ghost &= finer_rounded is None
    resolved = (t <= SPURIOUS_TAIL_TOL) & ~ghost
    unseen[ks] = resolved
    far_finer = np.zeros(finer.size, bool)
    far_finer[ks] = ~resolved & (np.abs(finer[ks]) > reach)
    ghosts_finer = drop_rounded(unseen, t, ks, finer_rounded)
    return Faster(named, unseen, far, far_finer, ghosts, ghosts_finer, resized, by_tail + int(ghost.sum()))


def grid_sizes(layout: Any) -> tuple[int, ...]:
    """Coefficients of each piece of the non-periodic axis, read off a layout of :func:`tail_layout`."""
    return tuple(stop - start for start, stop in layout[0][2]) if layout else ()


def tau_growth(plan: Any, here: Any, finer: Any, lowest: bool = False) -> float | None:
    """Relative growth, at least, of a tau mode of the problem of ``plan`` from the grid of sizes ``here`` to
    the grid ``finer`` (:func:`grid_sizes`): (N2 / (N + 1))^p - 1. The points next to a wall are 1/N^2 apart, so
    an operator of net order q (its derivatives across the walls less those under the time derivative) has
    eigenvalues that grow like
    N^(2 q): p = 2 q, 4 for diffusion and for the fourth-order streamfunction or Orr-Sommerfeld equation. N + 1 and
    not N: the even and the odd modes of N coefficients are those of N and of N + 1. Two equations
    may differ in q (a streamfunction with a hyperdiffusive scalar: 2 and 4), and either may hold the tau modes. The
    highest q is taken: a mode in doubt is then named. ``lowest``: the lowest q, not under DIFFUSION_ORDER, for the
    comparison with a coarser grid, where a mode has to be larger than every growing one there: no far mode of the
    problem was (convection with and without hyperdiffusion, Ra 1e6 to 1e10, N 12 to 28), and the tau modes of a
    streamfunction are not asked to grow like N^8. None when the sizes cannot be compared."""
    if not here or len(here) != len(finer):
        return None
    moves = [b / (a + 1) for a, b in zip(here, finer, strict=True) if b > a]
    return max(min(moves) ** (2 * _net_order(plan, lowest)) - 1, 0.0) if moves else 0.0


def _net_order(plan: Any, lowest: bool = False) -> int:
    """Order across the walls of an equation of ``plan`` with the eigenvalue, less the order of the terms that the
    eigenvalue multiplies: the highest over the equations, or the ``lowest`` one that is not under DIFFUSION_ORDER;
    DIFFUSION_ORDER when it cannot be read off the equations."""
    from .evp_modes import _tau_names
    problem, coord = plan.problem, getattr(getattr(plan, "layout", None), "zcoord", None)
    coord = getattr(plan, "zc", None) if coord is None else coord            # zc: a mapped plan
    eig = getattr(problem, "eigenvalue", None)
    if coord is None or eig is None:
        return DIFFUSION_ORDER
    from ..ir.problem import _terms
    out, taus = [], _tau_names(plan)
    fields = [v for v in problem.variables if v.name not in taus]
    for eq in problem.equations:
        terms = list(_terms(eq.lhs))
        mass = [q.order_in(coord, fields) for q in terms if eig in q.free_parameters()]
        rest = [q.order_in(coord, fields) for q in terms if eig not in q.free_parameters()]
        if mass and rest:
            out.append(max(rest) - max(mass))
    if lowest:
        return min((q for q in out if q >= DIFFUSION_ORDER), default=DIFFUSION_ORDER)
    return max(out, default=0) or DIFFUSION_ORDER


def rounding_test(L: Any, M: Any, res: Any, groups: Any) -> Callable:
    """Function of an index array: for which of these eigenpairs of ``res`` the relative error that rounding allows
    (:func:`eigenvalue_error`) exceeds ROUNDED_TOL (bool array). True for an infinite eigenvalue of the pencil that
    QZ returns finite, but also for equal modes with one eigenvector: a reason to warn, not to leave a mode out."""
    def test(js: Any) -> Any:
        if L.shape[0] > CONDITION_MAX_SIZE:
            return np.zeros(len(js), bool)
        errors = [eigenvalue_error(L, M, res.values[j], res.vectors[:, j], res.values, groups) for j in js]
        return np.array([e is not None and e[2] > ROUNDED_TOL for e in errors], bool)
    return test


def rounding_errors(L: Any, M: Any, res: Any, groups: Any) -> Callable | None:
    """Function of an index array: the error, in the unit of the eigenvalue, that rounding allows on each of these
    eigenpairs of ``res`` (:func:`eigenvalue_error`; inf when it cannot be had). None above CONDITION_MAX_SIZE unknowns
    or without eigenvectors."""
    if L.shape[0] > CONDITION_MAX_SIZE or res.vectors is None:
        return None

    def error(j: int) -> float:
        s = complex(res.values[j])
        found = eigenvalue_error(L, M, s, res.vectors[:, j], res.values, groups)
        return np.inf if found is None else found[0] * max(found[1], np.finfo(float).eps) * abs(s)
    return lambda js: np.array([error(int(j)) for j in js], float)


def no_eigenvalue_near(L: Any, M: Any, values: Any) -> Callable | None:
    """Function of an index array: which of these ``values`` are no eigenvalue of the pencil L + s M at all (bool
    array): the nearest one is farther than NEAR_SHARE times |s|. An infinite eigenvalue that QZ returns finite is
    one: the finite eigenvalues nearest to it are the slow ones, at the distance |s|. None above CONDITION_MAX_SIZE
    unknowns: the matrices are not asked, and :func:`faster_modes` goes by the tail.

    The distance to the nearest eigenvalue is 1/rho((L + s M)^-1 M), with rho the largest modulus of an eigenvalue,
    taken from the growth of the powers of that matrix on a vector. The rows and columns of L + s M are scaled to
    size one at each s, so small coefficients keep their digits; QZ, which has one scaling for the whole spectrum, loses
    them. No sensitivity enters: equal modes with one eigenvector are near an eigenvalue like the others.

    The growth is an estimate from NEAR_STEPS powers, and it can err on both sides. Too large, the value is kept as a
    mode. Too small, a value 24 to 67 % off a true eigenvalue can be called none: 102 of 12824 for random matrices, and
    some eigenvalues of strongly non-normal ones; none of 665 modes of flows and diffusion problems (N 24 to 128)."""
    import warnings

    import scipy.linalg as sl
    import scipy.sparse as sp
    if L.shape[0] > CONDITION_MAX_SIZE:
        return None

    def far(s: complex, Ld: Any, Md: Any, start: Any) -> bool:
        size = np.abs(Ld) + abs(s) * np.abs(Md)
        rows = size.max(axis=1)
        rows = 1.0 / np.where(rows > 0, rows, 1.0)
        cols = (rows[:, None] * size).max(axis=0)
        cols = 1.0 / np.where(cols > 0, cols, 1.0)
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", sl.LinAlgWarning)      # an exact zero pivot: s is an eigenvalue
            lu = sl.lu_factor(rows[:, None] * (Ld + s * Md) * cols, check_finite=False)
            x, growth = start, []
            for _ in range(NEAR_STEPS):
                y = sl.lu_solve(lu, rows * (Md @ (cols * x)), check_finite=False)
                size_y = float(np.linalg.norm(y))
                if not np.isfinite(size_y):
                    return False
                if size_y == 0.0:                                  # no finite eigenvalue is seen from the start vector
                    return True
                growth.append(np.log(size_y))
                x = y / size_y
        return bool(abs(s) * np.exp(np.mean(growth[NEAR_STEPS // 2:])) < 1.0 / NEAR_SHARE)

    def test(js: Any) -> Any:
        Ld, Md = (A.toarray() if sp.issparse(A) else np.asarray(A) for A in (L, M))
        start = np.random.default_rng(0).standard_normal(Ld.shape[0]).astype(complex)
        start /= np.linalg.norm(start)
        return np.array([far(complex(values[j]), Ld, Md, start) for j in js], bool)
    return test


def rounded_sentence(name: str, values: Any) -> str:
    """The line of the note on the eigenvalues that :func:`no_eigenvalue_near` finds."""
    top = complex(values[int(np.argmax(np.abs(values)))])
    return (f"{len(values)} eigenvalue(s) of larger growth not compared: the pencil has no eigenvalue within "
            f"NEAR_SHARE = {NEAR_SHARE:g} of their size; they are infinite eigenvalues that rounding made finite (the largest {name} = {top:.4g})")


def by_tail_sentence(count: int) -> str:
    """The line of the note on the far modes that :func:`faster_modes` left out without asking the matrices."""
    return (f"{count} of the far mode(s) are resolved (tail under GHOST_TAIL_TOL = {GHOST_TAIL_TOL:g}) and have no trace on "
            "the other grid: taken for infinite eigenvalues that rounding made finite, without the check on the matrices "
            f"(more than CONDITION_MAX_SIZE = {CONDITION_MAX_SIZE} unknowns)")


def far_sentence(name: str, far: Any, g_far: Any, where: str) -> str:
    """The line of the note on the far modes that :func:`faster_modes` counts. ``where``: which grid has them."""
    k = int(np.argmax(g_far))
    return (f"{len(far)} far mode(s) of larger growth, {where} "
            f"(the fastest {name} = {complex(far[k]):.4g}, growth {float(g_far[k]):.4g}; beyond SET_ASIDE_FAR = {SET_ASIDE_FAR:g} "
            f"times the largest kept |{name}|): not compared")


def finer_without_partner(kept: Any, finer: Any, tol: float) -> Any:
    """Mask of the ``finer`` eigenvalues that no ``kept`` mode of the coarser grid reproduces within the drift
    tolerance ``tol`` (measured as the drift test measures it)."""
    import numpy as np

    from .evp import drift_references
    kept, finer = np.asarray(kept), np.asarray(finer)
    if not kept.size or not finer.size:
        return np.ones(finer.size, bool)
    size, floor = drift_references(kept, finer)
    ref = np.maximum(np.maximum(size, floor), np.finfo(float).tiny)
    return (np.abs(finer[None, :] - kept[:, None]) > tol * ref[:, None]).all(axis=0)


def faster_sentence(name: str, what: str, lead: complex | None, g_lead: float, aside: Any, g_aside: Any,
                    how: str, finer: Any, g_finer: Any) -> str:
    """What to say when faster modes were set aside: first what to do, then which modes and why. ``aside``: the
    faster modes of the grid solved that a filter set aside (``how``: why the fastest was); ``finer``:
    the faster modes resolved on the finer grid that no kept mode reproduces."""
    import numpy as np
    aside, finer = np.asarray(aside), np.asarray(finer)
    first = "every mode of this grid was set aside" if lead is None else (
        f"{what}, {name} = {lead:.10g} (growth {g_lead:.6g}), "
        + ("is not the leading one" if finer.size else "cannot be taken as the leading one"))
    parts = []
    if finer.size:
        k = int(np.argmax(g_finer))
        parts.append(f"the finer resolution has {finer.size} resolved mode(s) of larger growth that this one does "
                     f"not reproduce, the fastest {name} = {finer[k]:.10g} (growth {float(g_finer[k]):.6g})")
    if aside.size:
        k = int(np.argmax(g_aside))
        parts.append(f"{aside.size} mode(s) set aside by the spurious-mode filters "
                     + ("are the least stable of all" if lead is None else "are less stable")
                     + f", the fastest {name} = {aside[k]:.10g} (growth {float(g_aside[k]):.6g}), which {how}"
                     + ("" if finer.size else "; an under-resolved physical mode is set aside as a spurious "
                        "one is, so stability is not established"))
    return (f"raise N by half at least (and the drift resolution) until the leading mode no longer changes; {first}: "
            + "; ".join(parts))


def check_set_aside(res: Any) -> None:
    """Never report stability while a less stable mode was set aside:
    the modes removed by the drift test (``res.set_aside``) and the modes flagged by the tail test
    (ranked last) are compared with ``order()[0]`` by the declared growth; when one is less stable,
    the sentence goes to ``res.set_aside_note`` (repr, explain()) and one CorrectnessWarning is
    raised. An unconverged physical mode moves between resolutions as a spurious one does, so the
    filters cannot tell which it is. With a dense drift test the resolved modes of the finer grid that no kept
    mode reproduces are compared too: the coarse grid can put a growing mode below the one it
    reports. The rule is :func:`faster_modes`; ``res._faster_with``, set by ``plan_evp``: what it reads."""
    res.set_aside_note = ""
    vals = np.asarray(res.values)
    bad = np.zeros(vals.size, bool) if res.spurious is None else np.asarray(res.spurious)
    removed = np.asarray(getattr(res, "set_aside", vals[:0]), complex)
    aside = np.concatenate([removed, vals[bad]])
    how = dict(getattr(res, "_faster_with", None) or {})
    tails, finer, coarser = how.pop("tails", None), how.pop("finer", vals[:0]), how.pop("coarser", None)
    if not aside.size and not finer.size:
        return
    if tails is None and res.tails is not None and not removed.size:
        flagged = res.tails[bad]
        tails = flagged.__getitem__
    g = res._growth_fn()
    kept = vals[~bad]
    if kept.size:
        lead = complex(vals[int(res.order()[0])])
        g_lead = float(g(np.array([lead]))[0])
    else:
        lead, g_lead = None, -np.inf
    ga, gf = (np.asarray(g(v), float) if v.size else np.zeros(0) for v in (aside, finer))
    # a far mode that neither grid resolves (Orszag's Poiseuille benchmark, N = 64: c = 0.017 + 1470i, tail 1.0,
    # beside kept modes |c| < 0.97, warned on the correct answer) is counted, not compared

    def there() -> tuple | None:
        found = coarser()
        return None if found is None else (found[0], np.asarray(g(found[0]), float), found[1])
    f = faster_modes(kept, g_lead, aside, ga, tails, finer, gf, coarser=there if coarser is not None else None, **how)
    if f.far.any() or f.far_finer.any():
        far, g_far = (aside[f.far], ga[f.far]) if f.far.any() else (finer[f.far_finer], gf[f.far_finer])
        where = (FAR_FINER if not f.far.any() else FAR_RESIZED if f.resized else FAR_BOTH if finer.size else FAR_ONE)
        res.log.append(far_sentence(res.eigenvalue, far, g_far, where))
    if f.by_tail:
        res.log.append(by_tail_sentence(f.by_tail))
    if f.rounded.any() or f.rounded_finer.any():
        res.log.append(rounded_sentence(res.eigenvalue, np.concatenate([aside[f.rounded], finer[f.rounded_finer]])))
    if not f.aside.any() and not f.finer.any():
        return
    j = int(np.argmax(np.where(f.aside, ga, -np.inf))) if f.aside.any() else -1
    res.set_aside_note = faster_sentence(
        res.eigenvalue, "the mode reported first", lead, g_lead, aside[f.aside], ga[f.aside],
        "was removed by the drift test" if j < removed.size else "was flagged by the spectral-tail test",
        finer[f.finer], gf[f.finer])
    res.log.append(res.set_aside_note)
    from ..errors import CorrectnessWarning, _warn_user
    _warn_user(res.set_aside_note, CorrectnessWarning)


#: Beyond this multiple of the largest kept |eigenvalue| a mode set aside is judged by the tests of
#: :func:`faster_modes` instead of being named at once.
SET_ASIDE_FAR = 1e2
#: Tail (energy fraction) above which a far mode is taken for a tau mode of the discretization. Measured: far modes of
#: the problem up to 0.45 (convection beside a slow scalar, N 12 to 24); tau modes 0.78 to 1.0 from N = 32 on
#: (clamped Orr-Sommerfeld and streamfunction forms), but 0.08 to 0.12 for some at N 12 to 28.
FAR_TAIL_TOL = 0.75
#: Share of the growth of a tau mode (:func:`tau_growth`) beyond which a far mode has moved as one does. Measured: tau
#: modes 1.02 times that growth and more (N 16 to 128, finer grids N + 2 to 2N); far modes of the problem 0.32 at most
#: (N = 12 against 14), 0.08 from N = 14 on.
FAR_MOVE_SHARE = 0.5
#: Upper bound of that distance to the finer modes, relative: beyond it a mode has moved, however coarse the first
#: grid. Measured: far modes of the problem up to 0.11.
FAR_MOVE_TOL = 0.5
#: Relative distance to a finer mode under which a far mode is one of the problem whatever its tail.
FAR_PAIR_TOL = 1e-2
#: Net order of a diffusion equation, taken by :func:`tau_growth` when the equations do not give one.
DIFFUSION_ORDER = 2
#: Relative error allowed by rounding above which the eigenvalue reported first is not established
#: (:func:`rounding_test`).
#: Measured: 9e3 and more for infinite eigenvalues of Hartmann flow (Pm 1e-7 to 1e-10), 1e-7 and less for the modes
#: of shear flows (Re to 1e6), Hartmann flow and convection beside a slow scalar.
ROUNDED_TOL = 1e-2
#: A value of QZ with no eigenvalue of the pencil within this share of its size is none (:func:`no_eigenvalue_near`).
#: Measured on the distance over the size: 1.0 for infinite eigenvalues of Hartmann flow (Pm 1e-10 to 1e-12), 0.3 at
#: most for 4 to 7 equal modes, 1e-6 and less for the fast modes of small magnetic diffusion times.
NEAR_SHARE = 0.8
#: Powers taken for that distance; the first half is left out.
NEAR_STEPS = 24
#: Tail under which an eigenvalue without a trace on the other grid is rounding. For coefficients that decay
#: geometrically, an energy 1e-12 at the end of 2N coefficients is an amplitude of about 1e-3 at N.
GHOST_TAIL_TOL = 1e-12
#: Where the far modes that are counted were found (:func:`far_sentence`).
FAR_BOTH, FAR_ONE, FAR_FINER = ("resolved on neither grid", "not resolved on this grid",
                                "on the finer grid only")
#: The same after the extra solve on a coarser grid.
FAR_RESIZED = "not resolved on this grid, growing with N as no mode of the problem does (one more solve, at 2N/3)"

#: The eigenvalue reported first is called ill-conditioned when its backward residual times its
#: relative condition number (an estimate of its relative forward error) exceeds this.
ACCURACY_WARN_TOL = 1e-6
#: Largest pencil on which the condition number of the selected eigenvalue is estimated.
CONDITION_MAX_SIZE = 4000


def eigenvalue_error(L: Any, M: Any, s: complex, x: Any, values: Any, groups: Any = None) -> tuple | None:
    """(kappa, backward residual, relative forward error they allow) of the eigenpair (``s``, ``x``) of the pencil, on
    the balanced pencil: no unit enters (:func:`check_conditioning`). ``values``: the spectrum, for the size under
    which an eigenvalue counts as zero. None when the left vector or y^H M x cannot be had."""
    import numpy as np
    import scipy.linalg as sl
    import scipy.sparse as sp

    from .._kernels.pencil import balance_pencil
    from .._scales import spectral_floor
    n = L.shape[0]
    Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
    Md = M.toarray() if sp.issparse(M) else np.asarray(M)
    # on the fully balanced pencil (the condition number depends on the scaling of rows and
    # columns: in SI units the O(1) tau rows beside rows of size 1e-7 gave kappa 1e13 for a
    # well-conditioned diffusion eigenvalue): s = mu sigma, x_balanced = C x
    Ld, Md, mu, dc, _r = balance_pencil(Ld, Md, free=1.0, groups=groups)
    s = complex(s) / mu
    x = np.asarray(x, complex) * dc
    A = (Ld + s * Md).astype(complex)
    nrm = np.abs(Ld).sum(axis=0).max() + abs(s) * np.abs(Md).sum(axis=0).max()
    eps = np.finfo(float).eps
    try:
        lu = sl.lu_factor(A.conj().T + (eps * max(nrm, eps)) * np.eye(n), check_finite=False)
        y = np.random.default_rng(0).standard_normal(n).astype(complex)
        for _ in range(2):
            y = sl.lu_solve(lu, y, check_finite=False)
            y = y / np.linalg.norm(y)
    except (np.linalg.LinAlgError, ValueError):
        return None
    yMx = abs(np.vdot(y, Md @ x))
    if not np.isfinite(yMx) or yMx == 0 or s == 0:
        return None
    kappa = float(np.linalg.norm(y) * np.linalg.norm(x) * nrm / (abs(s) * yMx))
    # the backward residual on the same balanced pencil (the stored residual mixes in a normwise
    # residual in the given units, which moves with them)
    bres = float(np.linalg.norm(A @ x) / (nrm * max(np.linalg.norm(x), np.finfo(float).tiny)))
    # the forward error relative to max(|s|, floor), floor in the unit of the spectrum (an exact
    # zero eigenvalue computed as 1e-13 has a huge relative condition number and no error)
    floor = spectral_floor(np.asarray(values) / mu)
    return kappa, bres, kappa * max(bres, eps) * abs(s) / max(abs(s), floor)


def check_conditioning(res: Any, L: Any, M: Any, groups: Any = None) -> None:
    """Condition number of the eigenvalue reported first (``order()[0]``) and the forward error it
    allows (a backward residual of 1e-15 stood beside eigenvalues wrong by 1 to 18 %
    for s u = u'' + Pe u' at Pe >= 80, whose left and right eigenfunctions, exp(+-Pe z / 2)
    sin(n pi z), make the eigenvalue condition number grow like exp(Pe / 2)).

    kappa = ||y|| ||x|| (||L|| + |s| ||M||) / (|s| |y^H M x|) with the left vector y from two
    steps of inverse iteration; kappa times the backward residual is logged and, above
    ACCURACY_WARN_TOL, said in ``res.accuracy_note`` (repr, explain()) with a CorrectnessWarning.
    The residual alone measures the discrete pair, not the eigenvalue's digits.

    Both kappa and the backward residual are measured on the same pencil balanced with every
    factor and the column groups of the unknowns (``groups``, :func:`~conatus.solvers.evp.
    pencil_groups`), so the estimate does not depend on the units (without the groups two
    unknowns that both carry M were not balanced, and Orr-Sommerfeld-Squire with V = 1e-12 v gave
    kappa 2e25 and a false warning on a mode certified at unit 1)."""
    res.accuracy_note, res.accuracy_off = "", 0.0
    if res.values.size == 0 or res.vectors is None:
        return
    n = L.shape[0]
    if n > CONDITION_MAX_SIZE:
        res.log.append(f"condition number of the reported eigenvalue not estimated (size {n} > "
                       f"CONDITION_MAX_SIZE = {CONDITION_MAX_SIZE})")
        return
    i = int(res.order()[0])
    s = complex(res.values[i])
    found = eigenvalue_error(L, M, s, res.vectors[:, i], res.values, groups)
    if found is None:
        res.log.append("condition number of the reported eigenvalue not estimated "
                       "(y^H M x = 0 or s = 0: defective or zero eigenvalue)")
        return
    kappa, bres, err = found
    res.accuracy_off = err * abs(s)
    res.log.append(f"reported eigenvalue {s:.10g}: relative condition number {kappa:.1e}, backward "
                   f"residual {bres:.1e} (balanced pencil): relative error up to about {err:.1e}")
    if err > ACCURACY_WARN_TOL:
        res.accuracy_note = (
            f"{res.eigenvalue} = {s:.10g} (order()[0]) is ill-conditioned: condition number "
            f"{kappa:.1e} times its backward residual {bres:.1e} allows a "
            f"relative error of about {err:.1e} (above ACCURACY_WARN_TOL = {ACCURACY_WARN_TOL:g}); "
            "the small residual does not certify its digits (a strongly non-normal operator: "
            "advection or shear dominated); compare with drift=3N/2, drift_tol=1e-6")
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user(res.accuracy_note, CorrectnessWarning)


def check_selected(res: Any) -> None:
    """Resolution of the mode ``res.order()[0]`` of a result without a drift test: above ``UNRESOLVED_TAIL_TOL`` the sentence goes to
    ``res.unresolved_note`` (repr, explain()) and one :class:`~conatus.errors.ResolutionWarning`
    is raised. With a drift test the drift is the evidence; without a tail test (a Cartesian
    plan without tau) there is nothing to measure (said by ``spurious_note``)."""
    from ..tolerances import UNRESOLVED_TAIL_TOL
    res.unresolved_note = ""
    check_set_aside(res)
    if res.values.size == 0:
        return
    if res.drift is not None:
        # the drift is the evidence, unless the mode reported first passed only on the floor of
        # the drift ratio while moving by more than the tolerance times its own size (GPT
        # numerical review GL3: a coarse +0.0018 for the exact -0.001 was returned as resolved,
        # with the sign of its growth not established)
        fl = getattr(res, "drift_floored", None)
        i = int(res.order()[0])
        if fl is not None and fl.size == res.values.size and bool(fl[i]):
            res.unresolved_note = (
                f"{res.eigenvalue} = {res.values[i]:.10g} (order()[0], index {i}) passed the "
                f"drift test only on its floor (drift ratio {float(res.drift[i]):.2e} relative to "
                "the scale of the nearby spectrum), while it moved between the two resolutions "
                "by more than the drift tolerance times its own size: its value, and the sign of "
                "its growth, are not established; raise N and the drift resolution")
            from ..errors import ResolutionWarning, _warn_user
            _warn_user(res.unresolved_note, ResolutionWarning)
            return
        # the drift is no evidence for a mode unresolved at both resolutions: the discrete values of
        # a continuous spectrum repeat when the two grids share a node (inviscid Couette flow U = y:
        # the roots of T_(N-2), so c = +-0.7071 at every N divisible by 4)
        ft, name, level = getattr(res, "drift_tails", None), "UNRESOLVED_TAIL_TOL", UNRESOLVED_TAIL_TOL
        if (ft is not None and res.tails is not None and np.isfinite(ft[i])
                and min(float(ft[i]), float(res.tails[i])) > level):
            res.unresolved_note = (
                f"{res.eigenvalue} = {res.values[i]:.10g} (order()[0], index {i}) passed the drift "
                "test, but its eigenfunction is resolved at neither resolution (spectral tails "
                f"{float(res.tails[i]):.1e} and {float(ft[i]):.1e} > {name} = {level:g}): the agreement "
                "of the two eigenvalues proves less than usual. It may be a right value that "
                "converges faster than its eigenfunction, or a point of a continuous spectrum that "
                "the two grids share; raise N until the tail falls, with a drift resolution that is "
                "not a simple multiple of N")
            from ..errors import ResolutionWarning, _warn_user
            _warn_user(res.unresolved_note, ResolutionWarning)
        return
    if res.tails is None:
        return
    i = int(res.order()[0])            # flagged modes come last: flagged here = all are
    t = float(res.tails[i])
    own = getattr(res, "_tail_level", None) or tail_level(None)
    if t > own[1]:
        res.unresolved_note = unresolved_sentence(
            f"{res.eigenvalue} = {res.values[i]:.10g} (order()[0], index {i})", t,
            getattr(res, "_tail_axes", "wall-normal"), own)
        from ..errors import ResolutionWarning, _warn_user
        _warn_user(res.unresolved_note, ResolutionWarning)
