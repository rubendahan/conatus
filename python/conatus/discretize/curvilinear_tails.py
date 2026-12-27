"""Spectral-tail layouts of the polar and spherical plans: the resolution check of their eigenvectors
and time-stepper states (before them, an under-resolved polar or spherical answer came back
without a warning).

Before this module the tail tests were Cartesian only: an eigenvalue of a disk, annulus, cylinder,
shell or ball problem, or a time-stepper state on one, came back without any resolution check
(``spectral-tail test not available for this plan``). Measured on the official Dedalus examples:
the rotating-shell onset EVP at Nr = 32 returned a critical growth rate 18 times the converged one,
and the disk libration IVP at Nr = 32 a velocity 11 % off its converged value, both without a word.

Two consumers, the same contracts as the Cartesian checks:

* :func:`eigen_layout` gives the coefficient lines of one group's vector in the format of
  :func:`conatus.solvers.spurious.tail_layout` (``[(unknown, index array (rows, n), pieces)]``,
  -1 outside the symmetry subspace or outside the line), so that the energy tail of every mode
  (``SPURIOUS_TAIL_TOL`` flag, ``UNRESOLVED_TAIL_TOL`` on the mode reported first) is measured by
  :func:`conatus.ir.tails.energy_tails` unchanged. Lines run along the radial index (every
  component of every degree l in the group) and, in a spherical group that holds several degrees,
  along l (one line per component and radial index; S2: per component). A polar group holds one
  azimuthal wavenumber m (and one k_z): an eigenvector has no m (or k_z) tail.
  The energy ratio is mean-free: where the first coefficient of a line is the
  constant function along it (Chebyshev T_0 of the annulus, the cylinder annulus and the shell;
  the disk's j = 0 at effective wavenumber k = 0; the ball's n = 0 at l = 0 for a scalar; l = 0
  along a degree line), its energy is left out of the denominator, so that a large mean cannot
  hide an unresolved variation (:data:`CurvilinearLayout.mean_rows`).
* :func:`state_axes` gives, for a time-stepper state, the directions of each unknown's full
  coefficient array with their mode numbers (|m|, radial index, l, |k_z|), as
  for the direct solves of these plans (``conatus.resolution.solution_tails``), so the run-time
  envelope tail (``RUN_TAIL_TOL``) is measured as on a Cartesian state. The radial lines of the
  disk and the ball are ragged: a disk row of wavenumber m holds N - |m|//2 coefficients, a ball
  row of degree l holds N - l//2 (``DiskOps.size``, ``BallOps.size``), the rest of the full array
  is zero padding. Their radial tail is measured row by row, each row's window over its own
  length (:class:`RaggedRows`, :func:`ragged_tail`): with one window at the top of the full array
  (0.5.0 to the 0.5.2 candidate) a row whose padding covered the window was never
  measured, and a disk run 57 % off its converged value reported a tail of 2e-15.

Scales (never unit 1): the unknowns are compared with each other only in their own
units, the column factors of the group pencil (:func:`unit_factors`), and only those whose units the
left-hand side ties together (:attr:`UnitFactors.cls`); an unknown without a factor (the pencil
gives it no unit: coupled to the others only on the right-hand side, or not at all) is judged on
its own size, never against another unknown's.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import ConatusError

__all__ = ["CurvilinearLayout", "CurvilinearAxis", "RaggedRows", "UnitFactors", "is_curvilinear",
           "eigen_layout", "array_axes", "radial_rows", "ragged_tail", "short_rows_text", "state_axes",
           "ForcingTerms", "mode_ties", "run_units",
           "unit_factors"]

#: Fewer coefficients than this along a line: the line is not a tail to judge (the Cartesian
#: layout's rule: a direction with fewer than 4 coefficients is not measured).
MIN_LINE = 4


class CurvilinearLayout(list):
    """A tail layout (list of ``(unknown, index array (rows, n), pieces)``) of a curvilinear group,
    with ``mean_rows[i]`` (bool per row of entry i: the line's first coefficient is the constant
    function along it, left out of the denominator of the energy ratio) and ``axes`` (what the
    lines run along, for the sentences)."""

    mean_rows: list
    axes: str = "radial"


class RaggedRows:
    """Rows of different lengths along the radial axis of a curvilinear coefficient array (disk:
    one row per m, N - |m|//2 coefficients; ball: one row per l, N - l//2): ``axis`` the array axis
    that indexes the rows, ``lengths`` the number of radial coefficients of each row (the rest is
    zero padding), ``keys`` the m or l of each row, ``label`` "|m|" or "l"."""

    __slots__ = ("axis", "lengths", "keys", "label")

    def __init__(self, axis: int, lengths: np.ndarray, keys: np.ndarray, label: str) -> None:
        self.axis, self.label = int(axis), str(label)
        self.lengths, self.keys = np.asarray(lengths, dtype=int), np.asarray(keys, dtype=int)


class CurvilinearAxis:
    """Mode numbers of one direction of a curvilinear coefficient array (``mnum`` per index, -1 =
    excluded; ``M`` mode numbers; ``size`` coefficients), the stand-in of a basis for the run-time
    check; ``rows``: the :class:`RaggedRows` of a radial axis whose rows differ in length (None
    otherwise: one window for the whole axis); ``chebyshev``: the radial axis of a shell or an
    annulus, Chebyshev between two walls (measured by the wall tail too)."""

    __slots__ = ("mnum", "M", "size", "rows", "chebyshev")

    def __init__(self, mnum: np.ndarray, M: int, size: int, rows: RaggedRows | None = None,
                 chebyshev: bool = False) -> None:
        self.mnum, self.M, self.size = np.asarray(mnum, dtype=int), int(M), int(size)
        self.rows, self.chebyshev = rows, bool(chebyshev)


def is_curvilinear(plan: Any) -> bool:
    """A polar (disk, annulus, cylinder) or spherical (S2, shell, ball) plan."""
    return bool(getattr(plan, "is_polar", False) or getattr(plan, "is_sphere", False))


def _positions(plan: Any, group: Any, reduced: bool) -> np.ndarray:
    """Position of each full-group column in the solver's vector (reduced or full), -1 if absent."""
    n_full = plan.matrices(group, False).L.shape[1]
    if not reduced:
        return np.arange(n_full, dtype=np.int64)
    gm = plan.matrices(group, True)
    pos = np.full(n_full, -1, dtype=np.int64)
    pos[np.asarray(gm.col_index, dtype=np.int64)] = np.arange(len(gm.col_index))
    return pos


def _radial_mean(plan: Any, group: Any, comp: tuple, rank: int, ell: int | None) -> bool:
    """Is the first radial coefficient of this line the constant function of r? From the radial
    functions of each basis: Chebyshev T_0 on the shell and the annulus (every line); on the disk
    r^|k| Q_0 with k = m + spin (constant at k = 0); on the ball rho^k Q_0 with the regularity
    index k = l + spin (``BallOps``: constant at k = 0, i.e. the scalar l = 0 and the l - 1
    regularity component of a vector at l = 1, which holds a constant vector such as e_z; before
    only the scalar line was marked, and a vector mean of 1e6 hid an unresolved
    variation of that line). ``tests/resolution/test_r052l_ragged_units.py`` checks this against
    the values of the first radial function of every line."""
    S = plan.space
    if getattr(plan, "is_sphere", False):
        if S.shell:
            return True                        # Chebyshev T_0 of the shell, every l
        if not S.ball or ell is None:
            return False
        from .spin import spin_of
        return ell + spin_of(comp) == 0        # ball: n = 0 is rho^k Q_0, k = l + spin
    if S.ops.kind == "annulus":
        return True                            # Chebyshev T_0 in t
    from .polar_eval import spin_k
    return group.m + spin_k(comp) == 0         # disk: j = 0 is r^|k| P_0


def eigen_layout(plan: Any, group: Any, reduced: bool) -> tuple[CurvilinearLayout | None, str]:
    """Tail layout of ``group`` of a curvilinear ``plan`` (see the module docstring), or (None, why)
    when no unknown has a line of at least :data:`MIN_LINE` coefficients."""
    sphere = bool(getattr(plan, "is_sphere", False))
    taus = frozenset(getattr(plan, "taus", ()) or ())
    pos = _positions(plan, group, reduced)
    out = CurvilinearLayout()
    out.mean_rows = []
    along_l = False
    slots: dict = {}
    for vi, c, off, n in plan.var_slots(group):
        slots.setdefault(vi, []).append((c, off, n))
    for vi, comps in slots.items():
        v = plan.variables[vi]
        if v in taus:
            continue
        rad, rad_mean = [], []
        deg: dict = {}                         # (comp, radial index) -> {l: position}
        for c, off, n in comps:
            if n == 0:
                continue
            if not sphere:
                if n >= MIN_LINE:
                    rad.append(pos[off:off + n])
                    rad_mean.append(_radial_mean(plan, group, c, v.rank, None))
                continue
            o = off
            for ell, nl in plan.obj_layout(v.domain, c, group):
                if nl >= MIN_LINE:
                    rad.append(pos[o:o + nl])
                    rad_mean.append(_radial_mean(plan, group, c, v.rank, ell))
                if len(group.ells) >= MIN_LINE:
                    for j in range(nl):
                        deg.setdefault((c, j), {})[ell] = pos[o + j]
                o += nl
        if rad:
            width = max(len(r) for r in rad)
            idx = np.full((len(rad), width), -1, dtype=np.int64)
            # a line shorter than the others (ball group of several l: N - l//2 coefficients) is
            # aligned on its end, so that the window of the last coefficients holds its last
            # ones (left-aligned, its padding filled the window: never measured). Its
            # first coefficient is then not in column 0: only full-length lines may be mean rows
            # (the constant lines, l + spin = 0 on the ball, are full length: l <= 1)
            for i, r in enumerate(rad):
                idx[i, width - len(r):] = r
                if len(r) < width:
                    rad_mean[i] = False
            if np.any(idx >= 0):
                out.append((v.name, idx, [(0, width)]))
                out.mean_rows.append(np.array(rad_mean, dtype=bool))
        if deg:
            l0 = group.ells[0]
            width = len(group.ells)
            idx = np.full((len(deg), width), -1, dtype=np.int64)
            mean = np.zeros(len(deg), dtype=bool)
            for i, (_key, by_l) in enumerate(deg.items()):
                for ell, p in by_l.items():
                    idx[i, ell - l0] = p
                mean[i] = l0 == 0 and 0 in by_l      # l = 0: the mean over the sphere
            if np.any(idx >= 0):
                out.append((v.name, idx, [(0, width)]))
                out.mean_rows.append(mean)
                along_l = True
    if not out:
        return None, ""
    out.axes = "radial and degree-l" if along_l else "radial"
    return out, ""


class UnitFactors(dict):
    """Unit factor of each unknown whose unit the left-hand side ties to another unknown's
    (name -> factor), with ``cls`` (name -> class): two unknowns are compared only in the same
    class (their columns are joined by rows of the group pencil). ``mass``, ``feeds``, ``push``: see :func:`run_units`."""

    cls: dict
    mass: dict
    feeds: dict
    push: dict


def _lhs_classes(gm: Any, columns: bool = False) -> dict:
    """Class of each unknown of the group matrices ``gm``: the connected component of its columns
    in the graph of the pencil's (row group, column group) blocks with an entry of L or M, tau and
    lift columns left out (the blocks the unit fit of ``unit_column_factors`` uses). The fit fixes
    the units of the unknowns of one component relative to each other and nothing across two
    components (each can be rescaled alone without changing the fit). An unknown whose columns
    lie in several components gets a class of its own. ``columns``: instead, {unknown: {component: its columns}}."""
    import scipy.sparse as sp

    from .._kernels.pencil import _lift_columns, pencil_groups
    aL = abs(sp.csc_matrix(gm.L))
    aM = abs(sp.csc_matrix(gm.M))
    lift = _lift_columns(aL, aM)
    rg, cg = pencil_groups(gm)
    _, rg = np.unique(rg, return_inverse=True)
    _, cg = np.unique(cg, return_inverse=True)
    nr = int(rg.max(initial=-1)) + 1
    parent = list(range(nr + int(cg.max(initial=-1)) + 1))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    A = (aL + aM).tocoo()
    keep = (A.data > 0) & ~lift[A.col]
    for r, c in set(zip(rg[A.row[keep]].tolist(), cg[A.col[keep]].tolist(), strict=True)):
        a, b = find(r), find(nr + c)
        if a != b:
            parent[a] = b
    comps: dict = {}
    for i, col in enumerate(gm.cols):
        if col[2] != "tau" and not lift[i]:
            comps.setdefault(col[0], {}).setdefault(find(nr + int(cg[i])), []).append(i)
    if columns:
        return comps
    out, alone = {}, -1
    for name, cs in comps.items():
        if len(cs) == 1:
            out[name] = next(iter(cs))
        else:
            out[name], alone = alone, alone - 1
    return out


def _mode_kind(group: Any) -> tuple:
    """What decides which unknowns a mode ties, never its size or its place in the list: the wavenumbers that are zero
    (Fourier), m = 0, 1 or more with the axial wavenumber or the degree (disk, cylinder, sphere, ball)."""
    if isinstance(group, tuple):
        return tuple(getattr(g, "k", 1.0) == 0 for g in group)
    ells = getattr(group, "ells", None) or (2,)
    return (min(abs(int(getattr(group, "m", 0))), 2), getattr(group, "kz", 0.0) == 0, min(int(ells[0]), 2))


def _influences(gm: Any) -> dict | None:
    """{name: names whose columns enter the equations that determine it} for one mode, taus included; None when the pattern
    of the matrices gives no equation to each unknown. Each column is paired with a row (a structural matching), and that
    row names what the unknown depends on. A tie may go one way only: in dt(b) = .., dt(c) + b = .. the size of c says
    nothing about b. What is reached through chains of these links does not depend on the matching chosen."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import maximum_bipartite_matching
    A = sp.csr_matrix(abs(sp.csr_matrix(gm.L)) + abs(sp.csr_matrix(gm.M)))
    A.eliminate_zeros()
    if A.shape[0] != A.shape[1]:
        return None
    row = maximum_bipartite_matching(A, perm_type="row")
    if np.any(row < 0):
        return None
    names = [c[0] for c in gm.cols]
    out: dict = {n: set() for n in names}
    for j, r in enumerate(row):
        out[names[j]].update(names[c] for c in A.indices[A.indptr[r]:A.indptr[r + 1]])
    return out


def _pushes(gm: Any, comps: dict) -> dict:
    """{(n, m): largest coefficient of m on the left-hand side of the equation of dt(n)} for one mode."""
    import scipy.sparse as sp
    L, M = abs(sp.csr_matrix(gm.L)), abs(sp.csr_matrix(gm.M)).tocsc()
    cols = {n: [i for c in cs.values() for i in c] for n, cs in comps.items()}
    out = {}
    for n, own in cols.items():
        rows = np.unique(M[:, own].tocoo().row)
        if rows.size:
            block = L[rows].tocsc()
            out.update({(n, m): float(block[:, other].max()) for m, other in cols.items() if m != n and block[:, other].nnz})
    return out


def mode_ties(plan: Any) -> tuple[list, dict, list, dict]:
    """([(place of the kind, {unknown: log factor})], mass): for the first mode of each kind, one entry per set of two
    unknowns or more that the left-hand sides tie, with their units relative to each other. Then the directions of the
    ties of each mode (:func:`_influences`) and the largest coefficients (:func:`_pushes`)."""
    from .._kernels.pencil import pencil_groups, unit_column_factors
    first: dict = {}
    for g in plan.groups:
        first.setdefault(_mode_kind(g), g)
    ties, mass, ways, push = [], {}, [], {}
    for k, kind in enumerate(sorted(first)):            # the general mode (no zero wavenumber) comes first on a box
        try:
            gm = plan.matrices(first[kind], False)
            if gm.L.shape[1] == 0:
                continue
            comps = _lhs_classes(gm, columns=True)
            f = np.asarray(unit_column_factors(gm.L, gm.M, pencil_groups(gm), every=True), float)
        except (ConatusError, np.linalg.LinAlgError):   # a group refused by the assembly, or no fit
            continue
        M = abs(gm.M).tocsc()
        together: dict = {}
        for name, cs in comps.items():
            for c, cols in cs.items():
                together.setdefault(c, {})[name] = cols
                mass[name] = max(mass.get(name, 0.0), float(M[:, cols].max()) if M.nnz else 0.0)
        ways.append(_influences(gm))
        for pair, x in _pushes(gm, comps).items():
            push[pair] = max(push.get(pair, 0.0), x)
        if f.shape != (gm.L.shape[1],) or not np.all(np.isfinite(f)) or not np.all(f > 0):
            continue
        ties += [(k, {n: float(np.log(np.median(f[c]))) for n, c in names.items()})
                 for names in together.values() if len(names) > 1]
    return ties, mass, ways, push


def run_units(plan: Any) -> UnitFactors:
    """The units of the unknowns for the check of a run: the union of the ties of every kind of mode (:func:`mode_ties`).
    One mode is not enough: the mean mode of a channel ties the pressure to the wall-normal velocity only, and a tie may
    exist in the modes of one direction alone. The components of a vector share one unit, so ties that hold the same
    unknown are one class. Largest ties first; a later one only adds the unknowns that are not yet in the class.
    ``mass``: largest coefficient of the time derivative of each unknown (an equation may be written times any constant).
    ``feeds``: for each unknown, those its own equations depend on, through any chain; all of its class when no mode tells."""
    out = UnitFactors()
    ties, out.mass, ways, out.push = mode_ties(plan)
    logs: dict = {}
    out.cls = {}
    for _k, tie in sorted(ties, key=lambda q: (-len(q[1]), q[0], sorted(q[1]))):
        new = dict(tie)
        for c in sorted({out.cls[n] for n in tie if n in out.cls}):       # the classes this tie joins, brought to its unit
            held = [n for n in out.cls if out.cls[n] == c]
            shift = float(np.median([tie[n] - logs[n] for n in held if n in tie]))
            new.update({n: logs[n] + shift for n in held})
        logs.update(new)
        label = min(new)
        out.cls.update(dict.fromkeys(new, label))
    out.update({n: float(np.exp(v)) for n, v in logs.items()})
    links: dict = {}
    for way in ways:
        for n, on in (way or {}).items():
            links.setdefault(n, set()).update(on)
    out.feeds = {}
    for n in out:
        if n not in links:
            out.feeds[n] = {m for m in out if out.cls[m] == out.cls[n]}
            continue
        seen, todo = set(), [n]
        while todo:
            new = links.get(todo.pop(), set()) - seen
            seen |= new
            todo += new
        out.feeds[n] = seen
    return out


def unit_factors(plan: Any) -> UnitFactors:
    """Unit factor of each unknown (its scale, never unit 1): the column factors of the group pencil
    that holds the most unknowns (``conatus._kernels.pencil.unit_column_factors``, every factor), median
    over the unknown's columns, for the unknowns whose unit that pencil ties to another unknown's
    (``UnitFactors.cls``: compared only within one class). An unknown absent from that group, alone
    in its class (coupled to the others only on the right-hand side, or not at all: the fit gives
    it no unit: its factor was 1.0 at any amplitude, and an unknown of size 1e-14 beside
    one of size 1 went unjudged), or a pencil whose factors cannot be fitted, has no factor: it is
    judged on its own size, never against another unknown's."""
    best, best_n = None, -1
    out = UnitFactors()
    out.cls = {}
    for g in plan.groups:
        try:
            gm = plan.matrices(g, False)
        except (ConatusError, np.linalg.LinAlgError):       # a group refused by the assembly is not the reference
            continue
        names = {c[0] for c in gm.cols if c[2] != "tau"}
        if len(names) > best_n:
            best, best_n = gm, len(names)
        if best_n == len(plan.variables):
            break
    if best is None or best.L.shape[1] == 0:
        return out
    from .._kernels.pencil import pencil_groups, unit_column_factors
    try:
        f = np.asarray(unit_column_factors(best.L, best.M, pencil_groups(best), every=True), float)
        classes = _lhs_classes(best)
    except (ConatusError, np.linalg.LinAlgError):           # no factor: the unknowns are judged on their own only
        return out
    if f.shape != (best.L.shape[1],) or not np.all(np.isfinite(f)) or not np.all(f > 0):
        return out
    count: dict = {}
    for c in classes.values():
        count[c] = count.get(c, 0) + 1
    for name in {c[0] for c in best.cols}:
        if name not in classes or count[classes[name]] < 2:
            continue                    # no unit from the left-hand side: judged on its own
        sel = [i for i, c in enumerate(best.cols) if c[0] == name]
        out[name] = float(np.median(f[sel]))
        out.cls[name] = classes[name]
    return out


def array_axes(plan: Any, rank: int, shape: tuple) -> list[tuple[str, int, np.ndarray, int, int]]:
    """(direction name, axis, mode number per index (-1 = excluded), number of mode numbers, size)
    of each direction of a full coefficient array of shape ``shape`` of a rank-``rank`` object of a
    curvilinear plan, in the layout of ``plan.space.coeff_shape``: components first, then
    (m, radial[, k_z]) for polar plans and (m, l[, radial]) for spherical ones. Mode numbers: |m|,
    the radial index, l, |k_z| with the Nyquist entry excluded. Also the axes of the direct-solve
    check of these plans (``conatus.resolution.solution_tails``). The radial axis of the disk and
    the ball holds rows of different lengths: measure it with :func:`radial_rows` and
    :func:`ragged_tail`, not with one window over the full array."""
    s = plan.space
    axes = []
    mm = np.abs(np.asarray(s.ms, dtype=int))
    if shape[rank] == mm.size:
        axes.append(("phi", rank, mm, int(mm.max()) + 1 if mm.size else 0, shape[rank]))
    rest = shape[rank + 1:]
    if getattr(plan, "is_sphere", False):
        names = ("theta", "r")
    else:
        names = ("r", "z") if getattr(s, "cyl", False) else ("r",)  # layout: m, radial[, k_z]
    for i, (name, size) in enumerate(zip(names, rest, strict=False)):
        if name == "z":              # Fourier in z: |n|, the Nyquist entry excluded
            m = np.abs(np.asarray(s.zfreq)).copy()
            if m.size != size:
                continue
            m[size // 2] = -1
            axes.append((name, rank + 1 + i, m, int(m.max()) + 1, size))
        else:
            axes.append((name, rank + 1 + i, np.arange(size), size, size))
    return axes


def radial_rows(plan: Any, rank: int, shape: tuple) -> RaggedRows | None:
    """The rows of the radial axis of a full coefficient array (shape ``shape``, rank ``rank``) of
    a curvilinear plan when they differ in length, from the radial basis itself
    (``ops.size``: disk N - |m|//2 per m, ball N - l//2 per l; annulus, cylinder annulus and shell
    N for every row: None); None as well when the array has no radial axis or a single row."""
    s = plan.space
    sphere = bool(getattr(plan, "is_sphere", False))
    if sphere and getattr(s, "s2", False):
        return None                  # S2: no radial axis
    ops = getattr(s, "ops", None)
    if ops is None or len(shape) < rank + 2:
        return None
    if sphere:                       # (m, l, radial): the rows are the degrees l
        row_axis, rad_axis, label = rank + 1, rank + 2, "l"
        if len(shape) <= rad_axis:
            return None
        keys = np.arange(shape[row_axis]) if shape[row_axis] == s.L + 1 else np.zeros(1, int)
    else:                            # (m, radial[, k_z]): the rows are the wavenumbers m
        row_axis, rad_axis, label = rank, rank + 1, "|m|"
        keys = (np.abs(np.asarray(s.ms, dtype=int)) if shape[row_axis] == len(s.ms)
                else np.zeros(1, int))
    if keys.size != shape[row_axis]:
        return None
    size = shape[rad_axis]
    lengths = np.array([min(int(ops.size(int(k))), size) for k in keys], dtype=int)
    if keys.size < 2 or np.all(lengths == size):
        return None
    return RaggedRows(row_axis, lengths, keys, label)


def ragged_tail(H: np.ndarray, rows: RaggedRows, judged: Any, threshold: float) -> tuple[Any, list[int]]:
    """Radial envelope tail of a ragged axis: ``H`` (rows, radial size) is the largest |c| of each
    (row, radial index) over the other axes. Each row is measured over its own length n (the last
    ``tail_window(n)`` of its coefficients), against the variation of the whole array (the largest
    coefficient above radial index 0); with rows of equal length this is the tail of one window over
    the full axis. ``judged(n)``: does a row of n coefficients have a window to judge (the caller's
    rule for a direction of n modes). Returns (the ``conatus.ir.tails.TailJudgement`` of the largest
    row tail against ``threshold``, under the rounding of the index-0 coefficients, with its row in
    ``at``; None when no row holds a variation to judge; the indices of the rows holding
    coefficients that are too short to judge). A variation not above that rounding is not judged
    (before, such an array returned "nothing to judge" and an unresolved row under an offset of 1e14
    was silent)."""
    from ..ir.tails import judge_tails, offset_rounding, tail_window
    H = np.asarray(H, dtype=float)
    if H.ndim != 2 or H.shape[1] < 2:
        return None, []
    ref, rnd = float(H[:, 1:].max()), offset_rounding(float(H[:, 0].max()))
    if not ref > 0:
        return None, []                          # a constant: nothing to judge
    raw, at, short = 0.0, None, []
    for i, n in enumerate(rows.lengths):
        n = int(min(n, H.shape[1]))
        if n < 1 or not float(H[i, :n].max()) > 0:
            continue
        if not judged(n):
            short.append(i)
            continue
        x = float(H[i, n - tail_window(n):n].max()) / ref
        if at is None or x > raw:
            raw, at = x, i
    if at is None:
        return None, short
    return judge_tails(raw, ref, rnd, threshold, at), short


class ForcingTerms:
    """The additive terms of the right-hand sides at one check of a run, evaluated by the solver's own ``evaluator`` on its
    own ``data`` (NCC and state coefficients, {Field: array}, on the solver's device: a user function sees the array type of
    the solve, and only the scalar maxima come back to the host) and ``params``. Each term is read once per check, and again
    only when an unknown it holds has been found to be round-off since: the cost stays that of a few right-hand sides,
    whatever the number of unknowns. Only maxima are kept, never the arrays."""

    def __init__(self, plan: Any, data: dict, evaluator: Any, params: dict) -> None:
        self.plan, self.data, self.evaluator, self.params = plan, data, evaluator, params
        self._sizes: dict = {}        # (equation, term) -> max |coefficient|
        self._changes: dict = {}      # (equation, term, round-off unknowns it holds) -> its largest change without them
        self._of: dict = {}           # unknown -> its terms

    def _terms(self, name: str) -> list:
        from ..ir import expr as E
        from ..ir.expr_calculus import TimeDerivative
        if name not in self._of:
            out = []
            for i, eq in enumerate(self.plan.problem.equations):
                if any(isinstance(n, TimeDerivative) and any(getattr(f, "name", None) == name for f in n.free_fields())
                       for n in eq.lhs.walk()):
                    terms = eq.rhs.args if isinstance(eq.rhs, E.Add) else (eq.rhs,)
                    out += [(i, k, t, frozenset(getattr(f, "name", None) for f in t.free_fields())
                             if isinstance(t, E.Expr) else frozenset()) for k, t in enumerate(terms)]
            self._of[name] = out
        return self._of[name]

    def _value(self, i: int, term: Any, data: dict) -> Any:
        rpow = getattr(self.plan, "rhs_rpow", None)
        more = (rpow[i],) if getattr(self.plan, "is_sphere", False) and rpow is not None else ()
        return self.evaluator.evaluate(term, data, self.params, *more)

    def read(self, name: str, noise: frozenset = frozenset()) -> tuple[float, float] | None:
        """(largest term, max |coefficient|, of the equations that hold ``dt(name)``; largest change of a term when the unknowns
        ``noise``, known to be round-off, are set to zero: what they feed is round-off too). None when no equation holds
        dt(name) (an algebraic unknown) or a term cannot be evaluated. In the units of dt(name): an unknown driven only by
        these terms, over a time tau, is at most about their size x tau, and their rounding accumulates to at most
        OFFSET_ROUNDING eps x that size. It is never compared with another unknown."""
        largest, fed, terms = 0.0, 0.0, self._terms(name)
        if not terms:
            return None
        for i, k, term, held in terms:
            try:
                if (i, k) not in self._sizes:
                    v = self._value(i, term, self.data)
                    # on the device array itself: one scalar to the host
                    self._sizes[i, k] = float(abs(v).max()) if getattr(v, "size", 1) else 0.0
                size = self._sizes[i, k]
                quiet = held & noise
                if quiet and size > 0:
                    if (i, k, quiet) not in self._changes:
                        still = {f: a * 0.0 if getattr(f, "name", None) in quiet else a for f, a in self.data.items()}
                        change = self._value(i, term, self.data) - self._value(i, term, still)
                        self._changes[i, k, quiet] = float(abs(change).max())
                    fed = max(fed, self._changes[i, k, quiet])
            except Exception:  # noqa: BLE001 -- a refinement only: without it, judged as before
                return None
            largest = max(largest, size)
        return largest, fed


def short_rows_text(rows: RaggedRows, short: list[int]) -> str:
    """The rows of a ragged axis too short to judge, for the explain() line (``|m| >= 56 (at most
    20 coefficients)``)."""
    keys = rows.keys[short]
    return (f"{rows.label} = {int(keys.min())}" if keys.size == 1 else
            f"{rows.label} in [{int(keys.min())}, {int(keys.max())}]") + \
        f" (at most {int(rows.lengths[short].max())} radial coefficients)"


def state_axes(plan: Any, v: Any, shape: tuple) -> list[tuple[str, int, CurvilinearAxis]]:
    """(direction name, axis, :class:`CurvilinearAxis`) of each direction of the full coefficient
    array (shape ``shape``) of unknown ``v`` of a curvilinear plan (:func:`array_axes`); the
    radial axis of the disk and the ball carries its :class:`RaggedRows`."""
    rank = int(getattr(v, "rank", 0) or 0)
    rows = radial_rows(plan, rank, tuple(shape))
    S = plan.space
    cheb = (bool(getattr(S, "shell", False)) if getattr(plan, "is_sphere", False)
            else getattr(getattr(S, "ops", None), "kind", "") == "annulus")
    return [(name, axis, CurvilinearAxis(mnum, M, size, rows if name == "r" else None,
                                         cheb and name == "r"))
            for name, axis, mnum, M, size in array_axes(plan, rank, tuple(shape))]
