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

from typing import Any

import numpy as np

from ..ir.tails import energy_tails as spectral_tails
from ..tolerances import SPURIOUS_TAIL_FRACTION, SPURIOUS_TAIL_TOL

__all__ = ["SPURIOUS_MODES", "check_spurious", "tail_layout", "spectral_tails", "check_selected",
           "check_conditioning",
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


def tail_layout(plan: Any, group: Any, reduced: bool, *,
                require_tau: bool = True) -> tuple[list, str] | tuple[None, str]:
    """([(unknown, index array (rows, nz), pieces)], note) of the vectors of ``group`` of
    ``plan``, or (None, why) when the test does not apply (no tau unless ``require_tau`` is
    false, no non-periodic axis, a plan without the Cartesian layout). Polar and spherical plans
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
    res._tail_axes = _axes(layout)
    res.spurious = res.tails > SPURIOUS_TAIL_TOL
    res.spurious_note = (
        f"spectral-tail test (default, spurious='tail'): {int(res.spurious.sum())} of "
        f"{res.values.size} modes flagged as spurious tau or unresolved modes (relative energy in the last "
        f"{SPURIOUS_TAIL_FRACTION:g} of the {_axes(layout)} coefficients above SPURIOUS_TAIL_TOL = "
        f"{SPURIOUS_TAIL_TOL:g}); they are kept and ranked last by order()")


def _axes(layout: Any) -> str:
    """What the tail lines of ``layout`` run along, for the sentences (Cartesian: wall-normal)."""
    return getattr(layout, "axes", "wall-normal")


def unit_scale(L: Any, M: Any, groups: Any, n: int) -> np.ndarray | None:
    """Unit factor of each column of the pencil L + s M (every=True: no band), the scale of
    :func:`flag` and ``spectral_tails``; None when it cannot be computed or does not match the
    ``n`` entries of the vectors (the energies are then compared unscaled, as before)."""
    from .evp import unit_column_factors
    try:
        f = unit_column_factors(L, M, groups, every=True)
    except Exception:  # noqa: BLE001 -- a scale that cannot be fitted falls back to raw units
        return None
    f = np.asarray(f, dtype=float)
    return f if f.shape == (n,) and np.all(np.isfinite(f)) and np.all(f > 0) else None


def expected_accuracy(tail: float) -> float:
    """Relative accuracy to expect of an eigenvalue whose mode has the spectral tail ``tail``
   : the tail is an *energy* fraction, so the truncated coefficients are
    about sqrt(tail) of the mode in amplitude, and the eigenvalue error is of that order (an order
    of magnitude, not a bound: Orr-Sommerfeld at N = 32, tail 1e-8, eigenvalue right to 4e-5)."""
    return float(np.sqrt(max(tail, 0.0)))


def unresolved_sentence(what: str, tail: float, axes: str = "wall-normal") -> str:
    """The one sentence of an under-resolved selected mode (the expected accuracy)."""
    from ..tolerances import SPURIOUS_TAIL_FRACTION, UNRESOLVED_TAIL_TOL
    return (f"selected mode under-resolved: {what} has a spectral tail {tail:.1e} > "
            f"UNRESOLVED_TAIL_TOL = {UNRESOLVED_TAIL_TOL:g} (relative energy in the last "
            f"{SPURIOUS_TAIL_FRACTION:g} of its {axes} coefficients), so its value is not "
            f"converged in N: expect a relative eigenvalue accuracy of about sqrt(tail) = "
            f"{expected_accuracy(tail):.0e} (an order of magnitude, not a bound); to measure it, use "
            "drift=N2, drift_tol=1e-6 (only modes found again at N2 are kept) or a larger N")


#: A mode set aside is "less stable" than the mode reported first when its growth exceeds that
#: mode's by more than SET_ASIDE_TOL times the spectral scale of the result.
SET_ASIDE_TOL = 1e-8


def check_set_aside(res: Any) -> None:
    """Never report stability while a less stable mode was set aside:
    the modes removed by the drift test (``res.set_aside``) and the modes flagged by the tail test
    (ranked last) are compared with ``order()[0]`` by the declared growth; when one is less stable,
    the sentence goes to ``res.set_aside_note`` (repr, explain()) and one CorrectnessWarning is
    raised. An unconverged physical mode moves between resolutions as a spurious one does, so the
    filters cannot tell which it is."""
    import numpy as np

    from .._scales import spectral_scale
    res.set_aside_note = ""
    vals = np.asarray(res.values)
    flagged = vals[res.spurious] if res.spurious is not None and res.spurious.any() else vals[:0]
    aside = np.concatenate([np.asarray(getattr(res, "set_aside", vals[:0]), complex),
                            np.asarray(flagged, complex)])
    if not aside.size:
        return
    g = res._growth_fn()
    kept = vals[~res.spurious] if res.spurious is not None else vals
    if kept.size:
        lead = complex(vals[int(res.order()[0])])
        g_lead = float(g(np.array([lead]))[0])
    else:
        lead, g_lead = None, -np.inf
    ga = np.asarray(g(aside), float)
    scale = spectral_scale(np.concatenate([vals, aside]))
    worse = ga > g_lead + SET_ASIDE_TOL * max(scale, np.finfo(float).tiny)
    # modes far outside the kept spectrum are the tau modes of the discretization (Orszag's
    # Poiseuille benchmark, N = 64: c = 0.017 + 1470i, tail 1.0, beside kept modes |c| < 0.97, warned
    # on the correct answer), not an under-resolved physical mode: logged, not compared
    if kept.size:
        far = np.abs(aside) > SET_ASIDE_FAR * float(np.abs(kept).max())
        if (worse & far).any():
            res.log.append(f"{int((worse & far).sum())} set-aside mode(s) of larger growth lie "
                           f"beyond SET_ASIDE_FAR = {SET_ASIDE_FAR:g} times the largest kept "
                           f"|{res.eigenvalue}| (tau modes of the discretization): not compared")
        worse = worse & ~far
    if not worse.any():
        return
    j = int(np.argmax(np.where(worse, ga, -np.inf)))
    n_d = int(np.asarray(getattr(res, "set_aside", [])).size)
    how = "removed by the drift test" if j < n_d else "flagged by the spectral-tail test"
    res.set_aside_note = (
        f"{int(worse.sum())} mode(s) set aside by the spurious-mode filters are less stable than "
        + (f"the mode reported first ({res.eigenvalue} = {lead:.10g}, growth {g_lead:.6g})"
           if lead is not None else "every mode kept")
        + f": the least stable, {res.eigenvalue} = {aside[j]:.10g} (growth {ga[j]:.6g}), was {how}; "
        "an under-resolved physical mode is removed by these filters as a spurious one is, so "
        "stability is not established: raise N (and the drift resolution) until the mode either "
        "converges or moves away")
    res.log.append(res.set_aside_note)
    from ..errors import CorrectnessWarning, _warn_user
    _warn_user(res.set_aside_note, CorrectnessWarning)


#: A set-aside mode beyond this multiple of the largest kept |eigenvalue| is a tau mode of the
#: discretization, not compared with the mode reported first (check_set_aside).
SET_ASIDE_FAR = 1e2

#: The eigenvalue reported first is called ill-conditioned when its backward residual times its
#: relative condition number (an estimate of its relative forward error) exceeds this.
ACCURACY_WARN_TOL = 1e-6
#: Largest pencil on which the condition number of the selected eigenvalue is estimated.
CONDITION_MAX_SIZE = 4000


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
    import numpy as np
    import scipy.linalg as sl
    import scipy.sparse as sp
    res.accuracy_note = ""
    if res.values.size == 0 or res.vectors is None:
        return
    n = L.shape[0]
    if n > CONDITION_MAX_SIZE:
        res.log.append(f"condition number of the reported eigenvalue not estimated (size {n} > "
                       f"CONDITION_MAX_SIZE = {CONDITION_MAX_SIZE})")
        return
    Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
    Md = M.toarray() if sp.issparse(M) else np.asarray(M)
    i = int(res.order()[0])
    # on the fully balanced pencil (the condition number depends on the scaling of rows and
    # columns: in SI units the O(1) tau rows beside rows of size 1e-7 gave kappa 1e13 for a
    # well-conditioned diffusion eigenvalue): s = mu sigma, x_balanced = C x
    from .evp import balance_pencil
    Ld, Md, mu, dc, _r = balance_pencil(Ld, Md, free=1.0, groups=groups)
    s = complex(res.values[i]) / mu
    x = np.asarray(res.vectors[:, i], complex) * dc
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
        return
    yMx = abs(np.vdot(y, Md @ x))
    if not np.isfinite(yMx) or yMx == 0 or s == 0:
        res.log.append("condition number of the reported eigenvalue not estimated "
                       "(y^H M x = 0 or s = 0: defective or zero eigenvalue)")
        return
    kappa = float(np.linalg.norm(y) * np.linalg.norm(x) * nrm / (abs(s) * yMx))
    # the backward residual on the same balanced pencil (the stored residual mixes in a normwise
    # residual in the given units, which moves with them)
    bres = float(np.linalg.norm(A @ x) / (nrm * max(np.linalg.norm(x), np.finfo(float).tiny)))
    # the forward error relative to max(|s|, floor), floor in the unit of the spectrum (an exact
    # zero eigenvalue computed as 1e-13 has a huge relative condition number and no error)
    from .._scales import spectral_floor
    floor = spectral_floor(np.asarray(res.values) / mu)
    err = kappa * max(bres, eps) * abs(s) / max(abs(s), floor)
    s = s * mu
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
    if res.tails is None:
        return
    i = int(res.order()[0])            # flagged modes come last: flagged here = all are
    t = float(res.tails[i])
    if t > UNRESOLVED_TAIL_TOL:
        res.unresolved_note = unresolved_sentence(
            f"{res.eigenvalue} = {res.values[i]:.10g} (order()[0], index {i})", t,
            getattr(res, "_tail_axes", "wall-normal"))
        from ..errors import ResolutionWarning, _warn_user
        _warn_user(res.unresolved_note, ResolutionWarning)
