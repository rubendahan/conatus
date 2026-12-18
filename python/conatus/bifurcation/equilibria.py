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

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from ..continuation.core import ContinuationSettings
from ..errors import ConvergenceError, InputTypeError, OptionError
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


@dataclass
class PencilSpectrum:
    """Finite spectrum of J v = λ M v with what was left out of it.

    ``values`` (sorted by decreasing real part), ``right`` and ``left`` (unit vectors, or None)
    hold the finite eigenvalues. ``infinite`` counts the pairs removed as infinite.
    ``ambiguous_removed`` holds the moduli of the removed pairs that only the numerical rank of M
    calls infinite: a finite root that large cannot be told from an infinite one in double
    precision. ``ambiguous_kept`` holds the moduli of the kept pairs the same test cannot settle.
    ``undetermined`` counts the pairs with α and β both at rounding level (a singular pencil),
    which define no eigenvalue and are not in ``values``. ``ambiguous`` is the number of roots whose
    finite or infinite status is unresolved, so an unstable count from ``values`` is exact only
    when it is 0. ``note`` states the rule that was applied."""

    values: np.ndarray
    right: np.ndarray | None
    left: np.ndarray | None
    infinite: int
    ambiguous_removed: np.ndarray
    ambiguous_kept: np.ndarray
    undetermined: int
    note: str

    @property
    def ambiguous(self) -> int:
        """Number of roots whose finite or infinite status is unresolved."""
        return int(self.ambiguous_removed.size + self.ambiguous_kept.size + self.undetermined)


def pencil_spectrum(J: np.ndarray, M, *, vectors: bool = False) -> PencilSpectrum:
    """Finite eigenvalues of J v = λ M v, classified as dense QZ classifies them.

    Each row of the pencil is divided by its largest entry in J or M. A nonsingular M (numerical
    rank n of those rows, singular values above n eps) has no infinite eigenvalue, however large
    its finite roots are: J = diag(1, -1), M = diag(1e-12, 1) keeps 1e12. A singular M has at
    least n - rank(M) infinite ones, removed by the rule of ``solvers.evp._finite_eigenvalues``.
    A row of M at rounding level beside its row of J counts as a zero row (J = -I,
    M = diag(1, 1e-17)): its root is removed and reported in ``ambiguous_removed``."""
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
    from ..solvers.evp import _finite_eigenvalues
    # J and M each at unit size first (QZ balances them separately): the rows then mix them in a
    # proportion that scaling J or M does not change, and λ scales exactly as nJ / nM
    nJ, nM = float(np.abs(Jd).max(initial=0.0)), float(np.abs(Md).max(initial=0.0))
    nJ, nM = nJ if nJ > 0 else 1.0, nM if nM > 0 else 1.0
    J1, M1 = Jd / nJ, Md / nM
    from ..solvers.evp import balance_pencil
    # the balanced pencil of solve_dense: rows, the eigenvalue unit, the lift columns
    # and the units of the unknowns, so that the stability eigenvalues of an equilibrium with a
    # mass matrix in SI units keep their digits (s u = kappa u'' at kappa = 1e-12 gave -1.05 for -1)
    Le, Me, mu, dc, r = balance_pencil(-J1, M1)
    Je = -Le
    if vectors:
        ab, vl, vr = sla.eig(Je, Me, left=True, right=True, homogeneous_eigvals=True)
        # y^H (J - λ M) = 0  <=>  (D^-1 y)^H D (J - λ M) = 0, with D = 1/r; x = C^-1 y
        vl = vl / r
        vl = vl / np.maximum(np.linalg.norm(vl, axis=0), np.finfo(float).tiny)
        vr = vr / dc[:, None]
        vr = vr / np.maximum(np.linalg.norm(vr, axis=0), np.finfo(float).tiny)
    else:
        ab = sla.eigvals(Je, Me, homogeneous_eigvals=True)
        vl = vr = None
    alpha, beta = ab[0], ab[1]
    # the split on J and M at unit size with the rows equilibrated (the rule of 0.5.0, the
    # contract of this docstring), not in the unit of the slowest row as solve_dense judges it: a
    # Jacobian has a rate that goes through zero at every fold, and as the unit the vanishing rate
    # pushed every other eigenvalue beyond 1/(n eps) of it (zero-Hopf point, spectator -c K at
    # K = 1e8: removed as infinite near x = 0, the zh event did not converge, F928).
    # The moduli it reports are in the unit of the caller (0.3.1 review)
    rs = np.maximum(np.abs(J1).max(axis=1, initial=0.0), np.abs(M1).max(axis=1, initial=0.0))
    rs = np.where(rs > 0, rs, 1.0)[:, None]
    Jr, Mr = J1 / rs, M1 / rs
    finite, note, removed, kept = _finite_eigenvalues(alpha * mu, beta, Jr, Mr, Md, unit=nJ / nM)
    n = alpha.size
    level = n * np.finfo(float).eps
    both = (np.abs(alpha) <= level * max(np.abs(Je).max(initial=0.0), np.finfo(float).tiny)) & \
        (np.abs(beta) <= level * max(np.abs(Me).max(initial=0.0), np.finfo(float).tiny))
    with np.errstate(divide="ignore", invalid="ignore"):
        w = alpha / beta * (mu * nJ / nM)
    keep = finite & ~both & np.isfinite(w)
    if mu != 1.0 or np.any(dc != 1.0):
        # QZ in the unit of the slowest row resolves the slow modes, but when the
        # fast rows are more than about 1/eps faster, LAPACK deflates their beta to exactly 0:
        # four fast modes (one unstable, +1.26e8) were dropped as infinite with M = I and nothing
        # said (review r051s2_adv, B; an offset of 1e-12 deleted the eigenvalue 1e8, C1). QZ on
        # J and M at unit size (0.5.0) resolves the fast ones: the roots that it finds finite
        # beyond the count of the first QZ are taken from it, the largest in modulus
        if vectors:
            abu, vlu, vru = sla.eig(Jr, Mr, left=True, right=True, homogeneous_eigvals=True)
            vlu = vlu / rs
            vlu = vlu / np.maximum(np.linalg.norm(vlu, axis=0), np.finfo(float).tiny)
            vru = vru / np.maximum(np.linalg.norm(vru, axis=0), np.finfo(float).tiny)
        else:
            abu = sla.eigvals(Jr, Mr, homogeneous_eigvals=True)
        fin_u, note_u, removed_u, kept_u = _finite_eigenvalues(abu[0], abu[1], Jr, Mr, Md,
                                                               unit=nJ / nM)
        both_u = (np.abs(abu[0]) <= level * max(np.abs(Jr).max(initial=0.0), np.finfo(float).tiny)) \
            & (np.abs(abu[1]) <= level * max(np.abs(Mr).max(initial=0.0), np.finfo(float).tiny))
        with np.errstate(divide="ignore", invalid="ignore"):
            wu = abu[0] / abu[1] * (nJ / nM)
        keep_u = fin_u & ~both_u & np.isfinite(wu)
        # only pairs the first QZ set to beta = 0 exactly are replaced: a noise row of M keeps the
        # answer of the rule (test_f7)
        extra = min(int(keep_u.sum()) - int(keep.sum()), int(np.sum((beta == 0) & ~both)))
        if extra > 0:
            iu = np.flatnonzero(keep_u)
            iu = iu[np.argsort(-np.abs(wu[iu]), kind="stable")][:extra]
            w = np.concatenate([w, wu[iu]])
            keep = np.concatenate([keep, np.ones(extra, bool)])
            both = np.concatenate([both, np.zeros(extra, bool)])
            if vectors:
                vr = np.concatenate([vr, vru[:, iu]], axis=1)
                vl = np.concatenate([vl, vlu[:, iu]], axis=1)
            removed, kept = removed_u, kept_u
            note = (note_u + f"; {extra} root(s) of modulus {np.abs(wu[iu]).min():.3e} .. "
                    f"{np.abs(wu[iu]).max():.3e} from QZ on J, M at unit size (QZ in the unit of "
                    "the slowest row set their beta to 0), the others from the QZ in that unit")
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(-w[idx].real, kind="stable")]
    undetermined = int(both.sum())
    if undetermined:
        note += (f"; {undetermined} pair(s) with alpha and beta both at rounding level define no "
                 "eigenvalue (singular pencil) and are left out")
    return PencilSpectrum(w[idx], vr[:, idx] if vectors else None, vl[:, idx] if vectors else None,
                          int(n - idx.size - undetermined), removed, kept, undetermined, note)


def generalized_eigenvalues(J: np.ndarray, M, *, vectors: bool = False, left: bool = False):
    """Finite eigenvalues of J v = λ M v, sorted by decreasing real part. The split between finite
    and infinite roots is that of :func:`pencil_spectrum`, which also reports the roots it could
    not settle: use it when a count of unstable roots is read from the result. Scaling J, M or
    both does not change the result: the eigenvalues 1e12 of (1e12 I, I) and of (I, 1e-12 I) are
    treated alike."""
    s = pencil_spectrum(J, M, vectors=vectors)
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


def _hopf_test(ev: np.ndarray, n_eigs: int) -> Factors | float:
    """The factors λ_i + λ_j (i < j) of the bialternate product. Its sign is that of the product of
    the factors above rounding level; the product itself shrinks with every stable eigenvalue
    added (below crossing_tol at an ordinary point from dimension 8, zero by underflow at 24)."""
    ev = ev[:n_eigs]
    if ev.size < 2:
        return 1.0
    return Factors((ev[:, None] + ev[None, :])[np.triu_indices(ev.size, 1)], _rounding(ev))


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
        spec = pencil_spectrum(J, M)
        ev = spec.values
        out = {"eigenvalues": ev, "unstable": int(np.sum(ev.real > marginal_tol)),
               "crossing_count": int(np.sum(ev.real > _rounding(ev))),
               "ambiguous": spec.ambiguous, "parameters": q}
        if spec.ambiguous and not ref.get("warned"):
            ref["warned"] = True
            from ..errors import CorrectnessWarning, _warn_user
            _warn_user(f"continue_equilibria: {spec.ambiguous} root(s) of (J, M) cannot be told "
                       "finite or infinite in double precision (M is numerically singular at "
                       "rounding level), so the unstable count is a count of the settled roots "
                       f"only (data['ambiguous'] on each point): {spec.note}", CorrectnessWarning)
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
        return _hopf_test(pt.data["eigenvalues"], ne)

    all_tests = {"fold": t_fold, "branch point": t_bp, "hopf": t_hopf}

    def classify(name, ev):
        if name != "hopf":
            return name, None
        lam = ev.point.data["eigenvalues"]
        # the pair whose sum is closest to 0, leaving out pairs of two eigenvalues at rounding
        # level (exactly neutral modes: their sum 0 is no crossing, and it called a Hopf point
        # with two neutral spectators a neutral saddle)
        s = np.abs(lam[:, None] + lam[None, :]) + np.diag(np.full(lam.size, np.inf))
        neutral = np.abs(lam) <= _rounding(lam)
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
    return cv
