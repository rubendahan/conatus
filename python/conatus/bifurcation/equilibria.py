"""Equilibrium branches G(x; p) = 0 with fold, branch-point and Hopf test functions.

Test functions (evaluated at every accepted point, located by secant):

* ``fold``: the parameter component t_p of the unit tangent (limit point);
* ``branch point``: det [G_x G_p ; t^T] (the bordered Jacobian stays regular at a fold and is
  singular at a branch point, where it changes sign), as the factors of its eigenvalues with the
  Jacobian rows divided by max|[G_x G_p]| at the start point (same sign, independent of the time
  unit);
* ``hopf``: Π_{i<j} (λ_i + λ_j) over the finite generalized eigenvalues of (J, M), as factors
  (the bialternate-product test written with eigenvalues; declared ``n_eigs``: the pairs are
  formed from the ``n_eigs`` eigenvalues of largest real part). A zero is
  a Hopf point if the pair summing to ~0 is complex, otherwise a *neutral saddle* (λ, −λ real),
  rejected with that reason (kept in ``Curve.rejected``).

Both are located on their sign bracket (:mod:`.driver`); factors at rounding level (exactly
neutral modes) are left out of the sign. Every point stores its eigenvalues (sorted by decreasing
real part), the number of unstable ones and ``crossing_count`` (Re λ above rounding level), which
the driver compares with the located events. The corrector residual divides each |G_i| by the
size of its terms, Σ_j |G_x,ij| (|x_j| + u_j) + |G_p,i| |p| (u_j: |x_j| at the start point, the
largest |x_j| for a component at rounding level of the state, the step bound ds_max for a state
that is zero up to rounding), so a time unit (G -> e G), a state unit (x -> x / k), a parameter
unit or a stiff decoupled equation changes nothing.
"""
from __future__ import annotations

import numbers
from collections.abc import Mapping

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from ..continuation.core import ContinuationSettings
from ..errors import ConvergenceError, InputTypeError, OptionError
from ._neutral import always_neutral
from .driver import ArclengthDriver, Curve, CurvePoint, Factors, flipped, state_units
from .system import DynamicalSystem
from .._deprecation import renames

#: Two roots closer than this, relative to their size, count as a conjugate pair in an event check.
_CONJUGATE_TOL = 1e-6

__all__ = ["continue_equilibria", "newton_equilibrium", "generalized_eigenvalues",
           "pencil_spectrum", "PencilSpectrum", "INF_EIG"]

#: Former threshold of the finite/infinite split, kept for code that imports the name. It decides
#: nothing since 0.2.4: :func:`pencil_spectrum` uses the rank rule of dense QZ.
INF_EIG = 1e10

# a root of the QZ at unit size within this relative distance of a root already found is the same
# root (pencil_spectrum, values recomputed for pairs deflated to beta = 0): the two QZ
# agree to far better on a root both resolve, and distinct roots of a pencil this close would be
# one root to the accuracy of either
AMBIGUOUS_MATCH_REL = 1e-6


@dataclass
class PencilSpectrum:
    """Finite spectrum of J v = λ M v with what was left out of it.

    ``values`` (sorted by decreasing real part), ``right`` and ``left`` (unit vectors, or None)
    hold the finite eigenvalues. ``infinite`` counts the pairs removed as infinite.
    ``ambiguous_removed`` holds the moduli of the removed pairs that only the numerical rank of M
    calls infinite: a finite root that large cannot be told from an infinite one in double
    precision. ``ambiguous_kept`` holds the moduli of the kept pairs the same test cannot settle.
    ``undetermined`` counts the pairs with α and β both at rounding level (a singular pencil),
    which define no eigenvalue and are not in ``values``. ``ambiguous_values`` holds the values of
    the removed ambiguous pairs whose modulus is finite, refined by Newton in their own unit: they
    are not in ``values`` (not counted as eigenvalues), but a bifurcation test function, whose sign
    must not jump when a fast root crosses the 1/(n eps) limit of the slowest rate, uses them
    (``_event_eigenvalues``), each with its own rounding level. ``values_ambiguous`` marks the
    entries of ``values`` that are kept ambiguous pairs. ``ambiguous`` is the number of roots whose
    finite or infinite status is unresolved; :meth:`count_range` gives a count over the spectrum
    as the range those roots allow (exact when its two ends agree). With M nonsingular on the
    balanced pencil no root is removed. ``note`` states the rule that was applied."""

    values: np.ndarray
    right: np.ndarray | None
    left: np.ndarray | None
    infinite: int
    ambiguous_removed: np.ndarray
    ambiguous_kept: np.ndarray
    undetermined: int
    note: str
    ambiguous_values: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    values_ambiguous: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    # rows of M that may be rounding noise beside a slow row of their equation
    noise_rows: int = 0
    # a constraint whose Jordan chain at infinity is not proved to end at size 2 (a constraint on a
    # position): the number of infinite roots is not established
    chains_open: bool = False

    @property
    def ambiguous(self) -> int:
        """Number of roots whose finite or infinite status is unresolved."""
        return int(self.ambiguous_removed.size + self.ambiguous_kept.size + self.undetermined)

    @property
    def unknown(self) -> int:
        """Roots whose value is not known at all: removed pairs whose value could not be
        recomputed, and the undetermined pairs of a singular pencil."""
        return int(max(self.ambiguous_removed.size - self.ambiguous_values.size, 0)
                   + self.undetermined)

    def count_range(self, tol: float) -> tuple[int, int]:
        """(lo, hi): the number of roots with Re λ > tol as the range the unsettled roots allow.
        ``lo`` counts the settled entries of ``values``; ``hi`` adds the kept ambiguous entries
        above tol, the removed ambiguous roots above tol and above their own rounding level
        (``ambiguous_values``), and every root of unknown value. ``lo == hi``: the count is exact
        (a plain count beside an ambiguous unstable root said 0 for an exact 1).
        With ``chains_open`` the number of infinite roots is not established, and rounding decides
        the sign of the real part of every ambiguous root: ``hi`` adds them all."""
        v = np.asarray(self.values)
        am = np.asarray(self.values_ambiguous, bool)
        if am.size != v.size:
            am = np.zeros(v.size, bool)
        lo = int(np.sum((v.real > tol) & ~am))
        if self.chains_open:
            return lo, lo + int(np.sum(am)) + int(self.ambiguous_removed.size) + self.undetermined
        hi = lo + int(np.sum((v.real > tol) & am))
        a = np.asarray(self.ambiguous_values, complex)
        own = 10 * max(v.size + a.size, 1) * np.finfo(float).eps * np.abs(a)
        hi += int(np.sum(a.real > np.maximum(tol, own))) + self.unknown
        return lo, hi


def pencil_spectrum(J: np.ndarray, M, *, vectors: bool = False, row_groups=None,
                    col_groups=None) -> PencilSpectrum:
    """Finite eigenvalues of J v = λ M v, classified as dense QZ classifies them.

    Each row of the pencil is divided by its largest entry in J or M. A nonsingular M (numerical
    rank n of those rows, singular values above n eps) has no infinite eigenvalue:
    J = diag(1, -1), M = diag(1e-12, 1) keeps 1e12. A singular M has at
    least n - rank(M) infinite ones, removed by the rule of ``solve_dense``.
    The split is that of ``solve_dense`` (one rule for every dense solve): the rank of M on
    the fully balanced pencil in the unit of the slowest row, so it does not depend on the scale
    of any equation or on the time unit. A row of M at rounding level beside its row of J counts
    as a zero row (J = -I, M = diag(1, 1e-17)), and a root more than 1/(n eps) times the slowest
    rate cannot be told from an infinite one: such roots are removed and reported in
    ``ambiguous_removed`` with their moduli (``ambiguous`` counts them, so an unstable count read
    from ``values`` is exact only when it is 0).

    ``row_groups`` (one integer per row: the equation, and component, each row belongs to; a
    ``DynamicalSystem`` built from a model holds them as ``system.row_groups``): within a group, a
    row whose rate is below UNIT_FLOOR times the group's median does not set the unit, as in
    ``solve_dense`` for a model's pencil. The median is over the rows whose M is
    above rounding, and a group with fewer than UNIT_FLOOR_MIN_ROWS such rows follows the bare
    rule: a noise row of M in a small group cannot set the unit. Lot r052h4: at the Swift-Hohenberg
    bifurcation the rate of the critical mode is the rounding residue 1e-16 of (1 - k^2)^2 at
    k = 1; as the unit it left M numerically singular and removed the seven exact roots
    -(1 - k^2)^2 of the other modes as ambiguous. A bare pencil (``row_groups`` None) keeps the
    rule above: its rows share no rate, and J = diag(-1, 1e-16), M = I is the same pencil, up to
    the scale of each equation, as J = -I, M = diag(1, 1e-16).

    ``col_groups`` (one integer per column: the unknown, and component, each column belongs to;
    ``system.col_groups``), with ``row_groups``: the split is decided with every unknown in its
    own unit (``unit_column_factors``), so that it does not depend on the unit of any of them.

    An infinite root is ambiguous only when rounding decides that it is infinite. A constraint
    whose multiplier it does not contain (div u = 0 and the pressure, a boundary condition and its
    tau) gives two infinite roots, a Jordan block of size 2 known from the exact zero rows and
    columns of M: when that count is clear, both are infinite and settled, however far rounding
    moved the second one."""
    # M as given (audit inputs: a complex M was cast to float, its imaginary part
    # dropped with a ComplexWarning); square matrices of one shape, finite (bare SciPy errors)
    Jd = np.asarray(J.toarray() if hasattr(J, "toarray") else J)
    Md = np.asarray(M.toarray() if hasattr(M, "toarray") else M)
    Md = Md.astype(complex if np.iscomplexobj(Md) else float)
    if Jd.ndim != 2 or Jd.shape != Md.shape or Jd.shape[0] != Jd.shape[1]:
        from ..errors import InputTypeError
        raise InputTypeError(f"generalized_eigenvalues: J {Jd.shape} and M {Md.shape} must be "
                             "square matrices of one shape", fix="M of the size of J (identity: "
                                                                 "np.eye(n))")
    if not (np.all(np.isfinite(Jd)) and np.all(np.isfinite(Md))):
        from ..errors import InputTypeError
        raise InputTypeError("generalized_eigenvalues: non-finite entries in J or M",
                             fix="check the state and parameters the Jacobian was built at")
    from .._kernels.pencil import (balance_pencil, finite_split, qz, refine_pairs, row_residual,
                                   undecided, unit_column_factors, unit_size, unsettled_mass_rows)
    # J and M each at unit size first (QZ balances them separately): QZ runs on the balanced pencil
    # of solve_dense, so that the stability eigenvalues of an equilibrium with a
    # mass matrix in SI units keep their digits (s u = kappa u'' at kappa = 1e-12 gave -1.05 for -1)
    J1, M1, nJ, nM = unit_size(Jd, Md)
    groups = None if row_groups is None else (np.asarray(row_groups), None)
    unit = np.ones(Jd.shape[0])             # unit of each unknown, for the split only
    if groups is not None and col_groups is not None:
        unit = unit_column_factors(Jd, Md, (groups[0], np.asarray(col_groups)), every=True)
    # the pencil -J + λ M (L + s M with L = -J): vectors back on the unknowns (x = C^-1 y) and,
    # with left vectors, y^H (J - λ M) = 0  <=>  (D^-1 y)^H D (J - λ M) = 0, with D = 1/r
    q = qz(-J1, M1, left=vectors, groups=groups)
    Je, Me, mu = -q.Le, q.Me, q.mu
    vr, vl = q.right, q.left
    if vectors:
        vl = vl / np.maximum(np.linalg.norm(vl, axis=0), np.finfo(float).tiny)
    alpha, beta = q.alpha, q.beta
    # the finite/infinite split of solve_dense (the r051s2 exception withdrawn by lot
    #): the numerical rank of M on the fully balanced pencil, in the unit of the slowest
    # row. It is invariant under the scaling of each equation and the time unit (D7): the 0.5.0
    # split on J and M at unit size depended on the largest entry of J anywhere (review
    # r051s2_adv, C2: the noise root 1e17 of the test_f7 pencil was kept, and removed when an
    # unrelated equation was scaled by 1e-12). A root beyond 1/(n eps) of the slowest rate (a
    # spectator 1e8 faster than a rate passing through zero) is removed and reported in
    # ambiguous_removed with its modulus and value, never dropped silently. The rank of M on that
    # pencil decides: M nonsingular there removes nothing (pairs QZ deflated to
    # beta = 0 are recomputed and kept); M numerically singular leaves roots ambiguous, and every
    # count over the spectrum is then a range (count_range). M = I beside J = diag(-2e-9, 1e8)
    # is numerically singular on that pencil (its fast row of M at 2e-17 of its row of J): the
    # root 1e8 is ambiguous there, as in the equivalent pencil J = diag(-1, 1), M = diag(1, 2e-17)
    # (review r052h_adv, 4b; equation-scale invariance, F603, F733)
    Lf, Mf, muf, dcf, rf = balance_pencil(-Jd / unit, Md / unit, free=1.0, groups=groups)
    dcf = dcf * unit
    lam_unit = mu * nJ / nM                                # alpha/beta x lam_unit = λ
    split: dict = {}
    unsettled = None if groups is None else unsettled_mass_rows(Lf * rf, Mf * rf, groups[0])
    finite, note, removed, kept = finite_split(alpha * lam_unit / muf, beta, Lf, Mf, Md,
                                               unit=muf, info=split, unsettled=unsettled)
    # the removed pairs that the structure of the pencil makes infinite are settled: the constraints
    # of an incompressible flow are zero rows and columns of M, each with a second infinite root.
    # Reported as ambiguous, they left every count of Rayleigh-Benard with a pressure unknown a
    # range (118 roots at every point, no stability verdict, no event at the onset)
    removed = undecided(removed, split, int(np.count_nonzero(~finite)))
    nonsingular = bool(split.get("nonsingular", False))
    n = alpha.size
    level = n * np.finfo(float).eps
    both = (np.abs(alpha) <= level * max(np.abs(Je).max(initial=0.0), np.finfo(float).tiny)) & \
        (np.abs(beta) <= level * max(np.abs(Me).max(initial=0.0), np.finfo(float).tiny))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = alpha / beta * lam_unit
    keep = finite & ~both & np.isfinite(w)
    # the kept pairs the split could not settle (ambiguous_kept holds their moduli): marked, so
    # that a count over values can be given as a range
    amb_kept = np.zeros(n, bool)
    if kept.size and not nonsingular:
        with np.errstate(divide="ignore", invalid="ignore"):
            mods = np.abs(w)
        for k_ in kept:
            cand_ = np.flatnonzero(keep & ~amb_kept & np.isclose(mods, k_, rtol=AMBIGUOUS_MATCH_REL, atol=0))
            if cand_.size:
                amb_kept[cand_[0]] = True
    # the finite roots far from the unit of the QZ keep their digits by Newton in their own unit
    # (as solve_dense): a fast mode beside a slow one
    ik = np.flatnonzero(keep)
    if ik.size:
        Vk = vr[:, ik]
        res = row_residual(Lf, Mf, w[ik] / muf, Vk * dcf[:, None])
        wk, Vk, _res, rnote = refine_pairs(-Jd, Md, Lf, Mf, muf, dcf, w[ik], Vk, res)
        w = w.astype(complex)
        w[ik] = wk
        vr = vr.astype(complex)
        vr[:, ik] = Vk
        if rnote:
            note += "; " + rnote
    # the removed ambiguous pairs of finite modulus: the smallest moduli among the pairs removed
    # (as finite_split picks them), refined in their own unit: a
    # spectator 1e8 faster than a vanishing rate is removed from the eigenvalues, but the test
    # functions of bifurcation and codim-2 curves keep it, so that its crossing of the 1/(n eps)
    # limit near a zero-Hopf point does not change their sign (F928 gl5_foldhopf)
    amb_values = np.zeros(0, complex)
    n_amb = int(np.count_nonzero(np.isfinite(removed)))
    cand = np.flatnonzero(~finite & ~both & np.isfinite(w))
    if n_amb and cand.size:
        ia = cand[np.argsort(np.abs(w[cand]), kind="stable")[:n_amb]]
        Va = vr[:, ia].astype(complex)
        res = row_residual(Lf, Mf, w[ia] / muf, Va * dcf[:, None])
        amb_values, _Va, _res, _note = refine_pairs(-Jd, Md, Lf, Mf, muf, dcf,
                                                    w[ia].astype(complex), Va, res)
        amb_values = np.asarray(amb_values, complex)
    # pairs QZ deflated to beta = 0 exactly (modulus unknown, inf in ambiguous_removed): their
    # values are recomputed, not reclassified, by a QZ on J and M at unit size, where the fast
    # rows are not scaled out (r051s3 B: K/x = 1e20 gives beta = 0 in the slowest unit); the
    # roots of that QZ that are not already among the finite ones, largest first, refined as above
    n_inf = int(removed.size - n_amb)
    resolved = 0
    if n_inf:
        if vectors:
            ab2, vl2, vr2 = sla.eig(J1, M1, left=True, right=True, homogeneous_eigvals=True)
        else:
            ab2, vr2 = sla.eig(J1, M1, right=True, homogeneous_eigvals=True)
            vl2 = None
        a2, b2 = ab2[0], ab2[1]
        ok = np.abs(b2) > n * np.finfo(float).eps * np.abs(a2)
        with np.errstate(divide="ignore", invalid="ignore"):
            w2 = np.where(ok, a2 / np.where(ok, b2, 1.0), np.inf) * (nJ / nM)
        known = np.concatenate([w[keep], amb_values])
        new = [i for i in np.argsort(-np.abs(w2), kind="stable") if np.isfinite(w2[i])
               and not np.any(np.abs(known - w2[i]) <= AMBIGUOUS_MATCH_REL * abs(w2[i]))][:n_inf]
        if new:
            new = np.asarray(new)
            V2 = vr2[:, new].astype(complex)
            res = row_residual(Lf, Mf, w2[new] / muf, V2 * dcf[:, None])
            w2n, V2, _res, _note = refine_pairs(-Jd, Md, Lf, Mf, muf, dcf,
                                                w2[new].astype(complex), V2, res)
            if nonsingular:
                # M nonsingular on the balanced pencil: these pairs are finite (QZ in the slowest
                # unit deflated their beta to 0); eigenvalues, recomputed at unit size (lot
                # r051s3, r052h2)
                k2 = len(new)
                w = np.concatenate([w.astype(complex), np.asarray(w2n, complex)])
                vr = np.concatenate([vr.astype(complex), np.asarray(V2, complex)], axis=1)
                if vectors:
                    vl2n = vl2[:, new] / np.maximum(np.linalg.norm(vl2[:, new], axis=0),
                                                    np.finfo(float).tiny)
                    vl = np.concatenate([vl.astype(complex), vl2n.astype(complex)], axis=1)
                keep = np.concatenate([keep, np.ones(k2, bool)])
                amb_kept = np.concatenate([amb_kept, np.zeros(k2, bool)])
                resolved = k2
                note += (f"; {k2} root(s) with beta = 0 recomputed by QZ on J and M at unit size "
                         f"(modulus {np.abs(w2n).min():.3e} .. {np.abs(w2n).max():.3e}) and kept: "
                         "M is nonsingular")
            else:
                amb_values = np.concatenate([amb_values, np.asarray(w2n, complex)])
    if resolved:
        fin_mod = removed[np.isfinite(removed)]
        removed = np.concatenate([fin_mod, np.full(n_inf - resolved, np.inf)])
    vr = vr / np.maximum(np.linalg.norm(vr, axis=0), np.finfo(float).tiny)
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(-w[idx].real, kind="stable")]
    undetermined = int(both.sum())
    if undetermined:
        note += (f"; {undetermined} pair(s) with alpha and beta both at rounding level define no "
                 "eigenvalue (singular pencil) and are left out")
    return PencilSpectrum(w[idx], vr[:, idx] if vectors else None, vl[:, idx] if vectors else None,
                          int(max(n - idx.size - undetermined, 0)), removed, kept, undetermined,
                          note, amb_values, amb_kept[idx],
                          0 if unsettled is None else int(np.count_nonzero(unsettled)),
                          bool(split.get("chains_open", False)))


def _event_eigenvalues(spec: PencilSpectrum) -> np.ndarray:
    """The eigenvalues a bifurcation test function uses: ``values`` and the removed ambiguous
    roots (``ambiguous_values``), sorted by decreasing real part. Both sides of a fast root that
    crosses the 1/(n eps) limit of a vanishing slowest rate then give one sign."""
    return _event_spectrum(spec.values, spec.ambiguous_values)[0]


def _event_spectrum(values, ambiguous) -> tuple[np.ndarray, np.ndarray, float]:
    """(eigenvalues, rounding level of each, rounding level of the settled ones): ``values`` and
    the removed ambiguous roots sorted by decreasing real part. The settled band is that of 0.5.1,
    10 n eps max|λ| over ``values`` alone; an ambiguous root has its own band, 10 n eps |λ| (lot
    r052h2; review r052h_adv, 4a: with the ambiguous spectator -1e16 in max|λ| the band was 66.6
    and the Hopf factor 2p = +-0.04 never left it, so no Hopf point was found)."""
    v = np.asarray(values)
    a = np.asarray(ambiguous, complex)
    settled = _rounding(v)
    own = 10 * max(v.size + a.size, 1) * np.finfo(float).eps * np.abs(a)
    ev = np.concatenate([v.astype(complex), a])
    band = np.concatenate([np.full(v.size, settled), own])
    order = np.argsort(-ev.real, kind="stable")
    return ev[order], band[order], settled


def _band_factors(f: np.ndarray, fb: np.ndarray, settled: float) -> Factors:
    """Factors with the settled rounding band; a factor that involves an ambiguous root and lies
    within its own band (fb above the settled band) is set to 0, i.e. at rounding level. A factor
    is real when |Im f| is within its rounding band (``Factors.imag_tol`` = fb), the level the
    imaginary part of a real factor can carry. The former test, |Im f| <= 1e-8 of the largest
    factor, was 1 beside a stiff spectator 1e8: the complex factor λ_Hopf + λ_slow
    (Im 1) was taken for real and its real part, through 0 at p = 1e-5, located as the Hopf
    point; the Hopf pair ±0.12i of a fold-Hopf test taken for real gave a zero-Hopf event at the
    Bogdanov-Takens point."""
    f = np.asarray(f, complex)
    fb = np.asarray(fb, float)
    return Factors(np.where((fb > settled) & (np.abs(f) <= fb), 0.0, f), settled, imag_tol=fb.copy())


def _pair_factors(ev: np.ndarray, band: np.ndarray, settled: float) -> Factors:
    """Factors λ_i + λ_j (i < j) with the bands of :func:`_band_factors`."""
    iu = np.triu_indices(ev.size, 1)
    return _band_factors((ev[:, None] + ev[None, :])[iu],
                         np.maximum(band[:, None], band[None, :])[iu], settled)


def generalized_eigenvalues(J: np.ndarray, M, *, vectors: bool = False, left: bool = False,
                            row_groups=None, col_groups=None):
    """Finite eigenvalues of J v = λ M v, sorted by decreasing real part. The split between finite
    and infinite roots is that of :func:`pencil_spectrum`, which also reports the roots it could
    not settle: use it when a count of unstable roots is read from the result. Scaling J, M or
    both does not change the result: the eigenvalues 1e12 of (1e12 I, I) and of (I, 1e-12 I) are
    treated alike. Roots left out as ambiguous (finite or infinite cannot be told: M numerically
    singular) or undetermined are not silent: a CorrectnessWarning names them with their values
    where known (review r052h_adv, 4b; ``pencil_spectrum`` returns them). ``row_groups``,
    ``col_groups``: as in :func:`pencil_spectrum` (``system.row_groups``, ``system.col_groups``)."""
    s = pencil_spectrum(J, M, vectors=vectors, row_groups=row_groups, col_groups=col_groups)
    if s.ambiguous_removed.size or s.undetermined:
        from ..errors import CorrectnessWarning, _warn_user
        known = ", ".join(f"{complex(v):.6g}" for v in s.ambiguous_values)
        _warn_user(f"generalized_eigenvalues: {s.ambiguous_removed.size + s.undetermined} root(s) "
                   "of (J, M) left out of the result: finite or infinite cannot be told in double "
                   "precision (M is numerically singular with the rows equilibrated)"
                   + (f"; their values if finite: {known}" if known else "")
                   + "; a count of unstable roots read from this array leaves them out "
                   "(pencil_spectrum(J, M).count_range(tol) gives the range)", CorrectnessWarning)
    if s.noise_rows and s.values_ambiguous.any():
        from ..errors import CorrectnessWarning, _warn_user
        kept = ", ".join(f"{complex(v):.6g}" for v in np.asarray(s.values)[s.values_ambiguous])
        _warn_user(f"generalized_eigenvalues: {int(s.values_ambiguous.sum())} root(s) of (J, M) in "
                   f"the result may be infinite: {kept} (their row of M is at rounding level, or a "
                   "very small mass; double precision cannot tell); a count of unstable roots read "
                   "from this array includes them (pencil_spectrum(J, M).count_range(tol) gives the "
                   "range)", CorrectnessWarning)
    return (s.values, s.right, s.left) if vectors else s.values


@renames("conatus.bifurcation.equilibria:newton_equilibrium")
def newton_equilibrium(system: DynamicalSystem, x0: np.ndarray, *, tol: float,
                       max_iterations: int = 50, par: Mapping[str, float] | None = None
                       ) -> tuple[np.ndarray, float, int]:
    """Plain Newton on G(x; p) = 0 at fixed p; returns (x, max|G|, iterations) or raises.
    ``tol`` (max|G|) is required; ``max_iterations`` is a budget with a declared default:
    reaching it raises ConvergenceError, never returns an unconverged point."""
    from ..errors import check_count
    check_count(max_iterations, "max_iterations", "newton_equilibrium", minimum=0)
    x = system._state(x0, "newton_equilibrium(x0)").copy()
    for k in range(max_iterations + 1):
        g = system.G(x, par)
        r = float(np.max(np.abs(g)))
        if r <= tol:
            return x, r, k
        if k == max_iterations:
            break
        x = x - np.linalg.solve(system.J(x, par), g)
    raise ConvergenceError(f"newton_equilibrium: max|G| = {r:.2e} > tol = {tol:g} after {max_iterations} its")


def _rounding(ev: np.ndarray) -> float:
    """Rounding level of eigenvalues (and their sums): 10 n eps max|λ|."""
    return 10 * max(ev.size, 1) * np.finfo(float).eps * float(np.abs(ev).max(initial=0.0))


def _event_eigenvalues_of(data: dict) -> np.ndarray:
    """``_event_eigenvalues`` from the data of a curve point (``eigenvalues`` and
    ``eigenvalues_ambiguous``)."""
    return _event_spectrum_of(data)[0]


def _event_spectrum_of(data: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """:func:`_event_spectrum` from the data of a curve point."""
    return _event_spectrum(data["eigenvalues"],
                           data.get("eigenvalues_ambiguous", np.zeros(0, complex)))


def _hopf_test(ev: np.ndarray, n_eigs: int, band: np.ndarray | None = None,
               settled: float | None = None) -> Factors | float:
    """The factors λ_i + λ_j (i < j) of the bialternate product. Its sign is that of the product of
    the factors above rounding level; the product itself shrinks with every stable eigenvalue
    added (below crossing_tol at an ordinary point from dimension 8, zero by underflow at 24).
    ``band``/``settled``: rounding levels of :func:`_event_spectrum` (default: one band,
    10 n eps max|λ|)."""
    if band is None:
        settled = _rounding(ev)
        band = np.full(ev.size, settled)
    ev, band = ev[:n_eigs], band[:n_eigs]
    if ev.size < 2:
        return 1.0
    return _pair_factors(ev, band, float(settled))


def continue_equilibria(system: DynamicalSystem, x0: np.ndarray, parameter: str,
                        settings: ContinuationSettings, *, direction: float = 1.0,
                        bounds: tuple[float, float] | None = None, n_eigs: int | None = None,
                        marginal_tol: float, tests: tuple[str, ...] = ("fold", "branch point", "hopf"),
                        par: Mapping[str, float] | None = None,
                        weights: np.ndarray | None = None,
                        tangent: np.ndarray | None = None) -> Curve:
    """Pseudo-arclength branch of equilibria in ``parameter`` from a converged x0.

    ``marginal_tol`` (required): eigenvalues with |Re λ| <= marginal_tol are marginal (not counted
    as unstable). ``n_eigs``: eigenvalues used by the Hopf test (default: all finite ones; for
    large systems give it explicitly). ``tests``: which test functions are active. ``tangent``:
    initial direction in z = (x, p) (default: ``direction`` along p), used by ``branch_switch``.
    """
    if isinstance(direction, bool) or not isinstance(direction, numbers.Real) \
            or not np.isfinite(float(direction)) or float(direction) == 0:
        # review H15: an array gave a bare ValueError deep in the start-up
        raise InputTypeError(
            f"continue_equilibria(direction={direction!r}): a nonzero real number",
            why="direction is the sign of the first step along the parameter",
            fix="direction=1.0 or -1.0; a vector in z = (x, p) goes in tangent= "
                "(continue_orbits takes it as direction=)")
    if not marginal_tol > 0:
        raise OptionError("continue_equilibria: marginal_tol > 0 is required (declared)")
    unknown = set(tests) - {"fold", "branch point", "hopf"}
    if unknown:
        raise OptionError(f"unknown test(s) {sorted(unknown)}", fix="fold, branch point, hopf")
    system._check_parameter(parameter, "continue_equilibria")
    base = system._full(par)
    n = system.n
    M = system.M
    groups = {"row_groups": getattr(system, "row_groups", None),
              "col_groups": getattr(system, "col_groups", None)}

    def pars(z):
        q = dict(base)
        q[parameter] = float(z[-1])
        return q

    def H(z):
        return system.G(z[:-1], pars(z))

    def Hz(z):
        q = pars(z)
        return np.hstack([system.J(z[:-1], q), system.Gp(z[:-1], parameter, q)[:, None]])

    ref = {}

    def data(z):
        q = pars(z)
        J = system.J(z[:-1], q)
        spec = pencil_spectrum(J, M, **groups)
        ev = spec.values
        # counts as ranges when unsettled roots could change them: a plain number
        # only when the range is one number, else None with the range beside it
        lo, hi = spec.count_range(marginal_tol)
        clo, chi = spec.count_range(_rounding(ev))
        out = {"eigenvalues": ev, "unstable": lo if lo == hi else None, "unstable_range": (lo, hi),
               "crossing_count": clo if clo == chi else None, "crossing_range": (clo, chi),
               "ambiguous": spec.ambiguous, "eigenvalues_ambiguous": spec.ambiguous_values,
               "parameters": q}
        if spec.ambiguous and not ref.get("warned"):
            ref["warned"] = True
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user(f"continue_equilibria: {spec.ambiguous} root(s) of (J, M) cannot be told "
                       "finite or infinite in double precision (M is numerically singular at "
                       "rounding level); where they could change the unstable count, "
                       "data['unstable'] is None and data['unstable_range'] gives the range "
                       f"(data['ambiguous'] on each point): {spec.note}", CorrectnessWarning)
        return out

    ne = n if n_eigs is None else int(n_eigs)

    def t_fold(pt: CurvePoint) -> float:
        return float(pt.tangent[-1])

    def t_bp(pt: CurvePoint) -> Factors:
        # det A as the product of the eigenvalues of A, with the Jacobian rows divided by their
        # common size (a positive factor: same sign of det A, the time unit drops out). An exactly
        # neutral decoupled mode gives a zero row, hence an eigenvalue at rounding level, left out
        # (it made det A = 0 everywhere and the SVD of a NaN tangent raised)
        B = Hz(pt.z)
        if "bp_scale" not in ref:     # one scale per curve (the start point): continuous factors
            nb = float(np.abs(B).max(initial=0.0))
            ref["bp_scale"] = nb if nb > 0 else 1.0
        A = np.vstack([B / ref["bp_scale"], pt.tangent[None, :]])
        lam = np.linalg.eigvals(A)
        return Factors(lam, 10 * A.shape[0] * np.finfo(float).eps * max(1.0, float(np.abs(lam).max())))

    def t_hopf(pt: CurvePoint) -> float:
        ev, band, settled = _event_spectrum_of(pt.data)
        return _hopf_test(ev, ne, band, settled)

    all_tests = {"fold": t_fold, "branch point": t_bp, "hopf": t_hopf}

    def classify(name, ev):
        if name != "hopf":
            return name, None
        lam, lam_band, _settled = _event_spectrum_of(ev.point.data)
        # the pair whose sum is closest to 0, leaving out pairs of two eigenvalues at rounding
        # level (exactly neutral modes: their sum 0 is no crossing, and it called a Hopf point
        # with two neutral spectators a neutral saddle)
        s = np.abs(lam[:, None] + lam[None, :]) + np.diag(np.full(lam.size, np.inf))
        neutral = np.abs(lam) <= lam_band
        s[np.ix_(neutral, neutral)] = np.inf
        if not np.isfinite(s).any():
            return None, "every eigenvalue is at rounding level"
        # among the sums that changed sign across the bracket (sibling)
        f = flipped(ev, lam, "eigenvalues", lambda v: v[:, None] + v[None, :])
        if f is not None and (f & np.isfinite(s)).any():
            s = np.where(f, s, np.inf)
        elif ev.converged:
            # no identified crossing pair: the class rests on the closest sum (GP3 sibling)
            ev.converged = False
            ev.reason = ("no eigenvalue sum changed sign across the bracket: the class rests on "
                         "the sum closest to 0, which may be a spectator")
        i, j = np.unravel_index(np.argmin(s), s.shape)
        pair = lam[[i, j]]
        # the declared threshold of the split, in the result
        ev.data["classification"] = (f"Hopf if |Im λ| > hopf_imag_tol = {settings.hopf_imag_tol:g}"
                                     " x max(|λ|, 1e-3 x the median |λ| of the spectrum) for the "
                                     "pair whose sum changed sign across the bracket (closest to 0 "
                                     "among them), else neutral saddle")
        from .._scales import spectral_floor
        ev.data["critical_distance"] = float(np.abs(pair.real).max())
        size = float(np.abs(pair).max())
        if abs(pair[0] - np.conj(pair[1])) > _CONJUGATE_TOL * max(size, np.finfo(float).tiny):
            # λ and -λ of a real matrix with their conjugates: the sum vanishes off the axis
            word = "saddle-focus" if np.abs(pair.imag).max() > _CONJUGATE_TOL * size else "saddle"
            return None, (f"neutral {word} (pair {pair[0]:.4g}, {pair[1]:.4g} has sum 0 and "
                          "is not conjugate)")
        if np.all(np.abs(pair.imag) > settings.hopf_imag_tol * max(np.abs(pair).max(),
                                                                     spectral_floor(lam))):
            ev.data.update(omega=float(abs(pair[0].imag)), pair=pair)
            ev.detail = f"λ = {pair[0].real:+.2e} ± {abs(pair[0].imag):.12g} i"
            return "hopf", None
        return None, f"neutral saddle (real pair {pair[0].real:.4g}, {pair[1].real:.4g})"

    # a fold is reported by the fold test; the bordered determinant does not change sign there
    # state units of the curve: |x0_j| per component. One unit for all components
    # let a state of size 1 loosen the equation of a state of size 1e-4 (y = sqrt(p) off by 9e-7,
    # f823). driver.state_units, as the codim-2 and orbit correctors: a component at rounding
    # level of the state takes the largest |x0_j|, a zero state takes the step scale ds_max (D7),
    # a state at rounding level of p too unless the start converges in its own size. |x0_j| taken with no rounding guard made a
    # decoupled w = 1e-23 its own unit and refused the start (|H|/scale = 8e6)
    z0 = np.concatenate([np.asarray(x0, float), [base[parameter]]])
    x_unit = state_units(z0, n, n_par=1, par_floor=settings.ds_max,
                         check=(H, Hz, 10 * settings.tolerance))[:n]

    def scale(z):
        # relative residual, equation by equation: |G_i| / s_i with s_i the size of the terms of
        # equation i, Σ_j |∂G_i/∂x_j| |x_j| + |∂G_i/∂p| |p|, plus Σ_j |∂G_i/∂x_j| u_j with the state
        # units u_j of the curve (so that a branch through x = 0 has a scale). H5: a scale of 1 made
        # the tolerance absolute. 0.3.1 review: one scale for all rows let a stiff row loosen the
        # others. (C1): max_j |[G_x G_p]_ij| max(1, max|z|) floored the state at 1 and
        # mixed in the parameter, so a small state (Lorenz divided by 1e8) or a large parameter
        # accepted Euler-predicted points uncorrected (a Hopf point at r = 24.726, truth 24.737).
        # A row with no derivative at z takes the largest row's scale.
        B = np.abs(np.asarray(Hz(z)))
        Bx, Bp = B[:, :-1], B[:, -1]
        rows = (Bx @ np.abs(z[:-1]) + Bp * abs(float(z[-1]))
                + Bx @ x_unit)
        top = float(rows.max(initial=0.0))
        return np.where(rows > 0, rows, top if top > 0 else 1.0)

    drv = ArclengthDriver(H, Hz, settings, tests={k: all_tests[k] for k in tests}, data=data,
                          classify=classify, weights=None if weights is None else
                          np.concatenate([weights, [1.0]]), scale=scale,
                          scale_text="(Σ_j |G_x,ij| (|x_j| + u_j) + |G_p,i| |p|, row by row)",
                          count_check={"fold", "branch point", "hopf"} <= set(tests))
    if tangent is None:
        t0 = np.zeros(n + 1)
        t0[-1] = np.sign(direction) or 1.0
    else:
        t0 = np.asarray(tangent, float)
    cv = drv.run(z0, t0, kind="equilibrium", names={parameter: n},
                 bounds=None if bounds is None else {parameter: bounds})
    cv.context = {"system": system, "parameter": parameter, "base": base, "driver": drv,
                  "marginal_tol": marginal_tol}
    cv.notes += [f"equilibria of {system.origin} in {parameter}",
                 f"stability: #Re λ > {marginal_tol:g} (generalized eigenvalues of (J, M); roots "
                 "are infinite only when M is numerically singular, and data['ambiguous'] counts "
                 "the roots that test cannot settle)",
                 f"tests: {', '.join(tests)}; Hopf test over {ne} eigenvalue(s)",
                 "corrector residual max_i |G_i| / (Σ_j |G_x,ij| (|x_j| + u_j) + |G_p,i| |p|) <= "
                 "tolerance, u_j = |x_j| at the start point (the largest |x_j| for a component "
                 "at rounding level of the state, ds_max for a state zero up to rounding)"]
    if always_neutral(system, cv.points, pars):
        from ..errors import CorrectnessWarning, _warn_user
        _warn_user("continue_equilibria: an eigenvalue stays zero on the whole curve. The equations probably "
                   "have a continuous symmetry (a free phase or position) or a conserved quantity; a rate too "
                   "slow for double precision beside the others looks the same. Events of this curve can be "
                   "false, even with converged = True, or missing. Remove the free direction and run again: "
                   "add a term that brings the phase, or the quantity, back to its start value (a phase: the same "
                   "one in the equations of every unknown that the symmetry moves, times m for a pair that turns m "
                   "times as fast; otherwise true events can be lost), then check that your own right side is zero at the "
                   "points. A subspace without the free direction shows only the events inside it (see the guide, Continuation and bifurcations)",
                   CorrectnessWarning)
    return cv
