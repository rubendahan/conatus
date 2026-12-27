"""Transient growth and abscissae in the declared energy norm.

All quantities are 2-norms of the generator Ã in energy-orthonormal coordinates
(``StateSpace``), so they are norms in the physical energy ½ Σ w_i ∫|s_i|² with the exact
Gram: ``exp_norm`` = ‖exp(t Ã)‖, ``energy_growth`` = G(t) = ‖exp(t Ã)‖², ``max_growth`` =
max over t of G(t), the numerical and spectral abscissae.
"""
from __future__ import annotations


import numpy as np
import scipy.linalg as sla
import scipy.optimize as so

from ..errors import ConatusError, ConvergenceError, CorrectnessWarning, OptionError, _warn_user
from .statespace import StateSpace
from .._deprecation import renames

__all__ = ["restrict", "galerkin_numerical_abscissa", "exp_norm", "energy_growth",
           "max_growth", "numerical_abscissa", "spectral_abscissa"]










# ---------------------------------------------------------------- exponential, growth, abscissae
def exp_norm(ss: StateSpace, t: float) -> float:
    """‖e^{tA}‖_E = ‖e^{tÃ}‖₂ (scaling and squaring on the Schur factor)."""
    T, _ = ss.schur()
    return float(np.linalg.norm(sla.expm(t * T), 2))


def energy_growth(ss: StateSpace, t: float) -> float:
    """G(t) = max over initial states of E(t)/E(0) = ‖e^{tA}‖²_E. On a tau generator
    (``state_space(generator="tau")``) the value is compared with the energy-method bound
    exp(2 ω t) (:func:`energy_bound_check`) and a value above it is warned."""
    g = exp_norm(ss, t) ** 2
    energy_bound_check(ss, g, t)
    return g


#: energy_bound_check: relative excess of G(t) over exp(2 ω_Galerkin t) that is warned.
ENERGY_BOUND_TOL = 1e-6


def has_equations(desc) -> bool:
    """Whether ``desc`` holds the operators of its equations, from which the energy-method bound is
    taken. False for a problem given by its matrices alone: it has no bound, and nothing to correct."""
    return hasattr(getattr(desc, "system", None), "A")


def energy_bound_missing(exc: Exception) -> str:
    """The sentence of a growth that could not be compared with the energy-method bound."""
    why = (str(exc).splitlines() or ["no message"])[0][:160]
    return (f"energy bound not computed ({type(exc).__name__}: {why}): G(t) at "
            "short times may include the spurious growth of the tau generator, and was not checked for it")


def energy_bound_check(ss: StateSpace, g: float, t: float) -> str:
    """Compare G(t) of a tau generator with the energy-method bound exp(2 ω t), ω the Galerkin
    numerical abscissa of the descriptor (computed once per state space): no admissible state of
    the problem grows faster (Reynolds-Orr). The tau rows are not energy-consistent, so the tau
    generator has a numerical range far in the right half plane and grows spuriously at short
    times (plane Poiseuille Re = 20, kz = 5, max_growth on (0, 10) gave G = 30.7 at
    t = 2.7e-6 at N = 96, where G <= 1 for all t). Above the bound by more than
    ENERGY_BOUND_TOL: a CorrectnessWarning, the sentence returned. "" for a Galerkin generator
    (the bound holds by construction), when the bound holds, or when it cannot be computed (the
    reason in ``ss.energy_bound_note``, warned once per state space; a state space given by its matrix
    alone, ``descriptor`` None or missing, has no bound and no warning). Lot wrote the first version (0.5.1)."""
    if getattr(ss, "generator", "tau") != "tau":
        return ""
    om = getattr(ss, "_galerkin_omega", None)
    if om is None and not has_equations(getattr(ss, "descriptor", None)):
        ss.energy_bound_note = ("no energy bound: this state space is given by its matrix, without equations to take "
                                "one from")
        ss._galerkin_omega = om = np.nan
    if om is None:
        om = np.nan
        ss.energy_bound_note = ""
        try:
            om = galerkin_numerical_abscissa(ss.descriptor)
        except (ConatusError, np.linalg.LinAlgError) as exc:     # said, not fatal
            ss.energy_bound_note = energy_bound_missing(exc)
            _warn_user(ss.energy_bound_note, CorrectnessWarning)
        ss._galerkin_omega = om
    if not np.isfinite(om) or not t > 0:
        return ""
    bound = float(np.exp(min(2.0 * om * t, 700.0)))
    if g <= bound * (1.0 + ENERGY_BOUND_TOL):
        return ""
    msg = (f"G(t = {t:.4g}) = {g:.6g} exceeds the energy-method bound exp(2 omega t) = "
           f"{bound:.6g} (omega = {om:.6g}, Galerkin numerical abscissa of the descriptor): no "
           "state of the problem grows that fast; the excess is the short-time growth of the "
           "tau generator (its numerical range lies far in the right half plane), not physics. "
           "Use state_space(desc) (generator='galerkin', energy-consistent)")
    _warn_user(msg, CorrectnessWarning)
    return msg


#: Declared default of ``max_growth(n_scan=)``: points of the
#: uniform scan that brackets the maximum before Brent refines it to ``xtol``. An algorithm
#: control: the precision of t_max is ``xtol``; a scan too coarse for a narrow peak is a
#: resolution choice the caller states with ``n_scan=``.
MAX_GROWTH_N_SCAN = 64


@renames("conatus.nonmodal.energy:max_growth")
def max_growth(ss: StateSpace, t_bounds: tuple[float, float], *, xtol: float,
               n_scan: int = MAX_GROWTH_N_SCAN) -> tuple[float, float]:
    """(G_max, t_max) over t in ``t_bounds``: scan of ``n_scan`` points (declared default
    :data:`MAX_GROWTH_N_SCAN` = 64), then bounded Brent to ``xtol`` (required) around the best
    scan point. The answer is the best of the two interval ends, the best scan point and the
    refined candidate, so a maximum at an end of the interval is found; an optimiser failure
    raises."""
    t0, t1 = (float(t) for t in t_bounds)
    if not (np.isfinite(t0) and np.isfinite(t1) and 0 <= t0 < t1):
        raise OptionError(f"max_growth: t_bounds = {t_bounds!r} must satisfy 0 <= t0 < t1 < inf",
                          fix="t_bounds=(0.0, 10.0)")
    if isinstance(n_scan, bool) or not isinstance(n_scan, (int, np.integer)) or n_scan < 3:
        raise OptionError(f"max_growth: n_scan = {n_scan!r} must be an integer >= 3",
                          fix=f"n_scan={MAX_GROWTH_N_SCAN}")
    ts = np.linspace(t0, t1, int(n_scan))
    g = np.array([exp_norm(ss, t) ** 2 for t in ts])
    i = int(np.argmax(g))
    lo, hi = ts[max(i - 1, 0)], ts[min(i + 1, n_scan - 1)]
    r = so.minimize_scalar(lambda t: -exp_norm(ss, t) ** 2, bounds=(lo, hi), method="bounded",
                           options={"xatol": xtol})
    if not r.success:
        raise ConvergenceError(f"max_growth: bounded Brent failed on [{lo:g}, {hi:g}]: {r.message}",
                               fix="raise n_scan or loosen xtol")
    # candidates: both ends (already in the scan), the best scan point, the refined point
    cands = [(float(g[0]), float(ts[0])), (float(g[-1]), float(ts[-1])),
             (float(g[i]), float(ts[i])), (float(-r.fun), float(r.x))]
    best = max(cands, key=lambda c: c[0])
    # the whole scan against the energy-method bound on a tau generator (PH6), warned once
    for gi, ti in [best] + list(zip(g.tolist(), ts.tolist(), strict=True)):
        if energy_bound_check(ss, gi, ti):
            break
    return best


def numerical_abscissa(ss: StateSpace) -> float:
    """ω(Ã) = max eig((Ã + Ãᴴ)/2) = d/dt ‖e^{tÃ}‖ at t = 0⁺, of *this matrix*.

    On the Galerkin generator (the default of ``state_space``) this is the energy-method rate of
    the discretized states and converges with N. On a tau generator it is dominated by the
    unresolved top modes (the tau rows are not energy-consistent: measured ω grows with N); use
    ``galerkin_numerical_abscissa`` for the physical value there."""
    return float(np.linalg.eigvalsh(0.5 * (ss.A + ss.A.conj().T))[-1])


def restrict(ss: StateSpace, *, cutoff: float) -> StateSpace:
    """Restriction to the invariant subspace of the eigenvalues with Re λ > ``cutoff``.

    Ordered Schur form of Ã: the kept Schur vectors are energy-orthonormal, so the restricted
    generator is T₁₁ and its 2-norms are energy norms on that subspace. This is the truncated
    eigenfunction expansion of Reddy, Schmid & Henningson (1993) done with unitary vectors;
    ``cutoff`` is mandatory and reported (``explain``)."""
    T, U, kept = sla.schur(ss.A, output="complex", sort=lambda lam: lam.real > cutoff)
    if kept == 0:
        raise OptionError(f"restrict: no eigenvalue with Re λ > {cutoff}")
    out = StateSpace(T[:kept, :kept], ss.to_state @ U[:, :kept], ss.descriptor, ss.n_infinite,
                     ss.gap, ss.cond_Re, ss.infinite_tol, ss.generator, ss.note)
    out.restricted = (float(cutoff), int(kept), int(ss.k))
    return out


def galerkin_numerical_abscissa(desc, *, quad_points: int | None = None) -> float:
    """sup Re⟨u, A u⟩_E / ⟨u, u⟩_E over admissible polynomial states (continuity + BCs), with the
    operator applied *exactly* in weak form (Gauss–Legendre with ``quad_points`` nodes: exact for
    polynomial coefficients once quad_points ≥ N + deg c / 2 + 1; default: exact for polynomial
    coefficients, refined until converged otherwise). The multiplier (pressure) term is checked to
    vanish on admissible states (⟨u, G p⟩ = ⟨C u, p⟩ = 0), else refused. This is the
    energy-method rate (Reynolds–Orr) of the discretized mode, variational, converging in N: the
    numerical abscissa of the Galerkin generator (``nonmodal.galerkin``)."""
    from .galerkin import galerkin_generator
    A = galerkin_generator(desc, quad_points=quad_points).A
    return float(np.linalg.eigvalsh(0.5 * (A + A.conj().T))[-1])


def spectral_abscissa(ss: StateSpace) -> float:
    return float(np.max(ss.eigenvalues().real))




