"""Transformations that leave the Orr-Sommerfeld spectrum unchanged, or change it in a known way.

Oracle: exact properties of the continuous equation.

* A uniform speed V added to the flow and to both walls shifts every wave speed by V.
* The mirrored profile U(-y) has the same spectrum.
* The wavenumber -alpha gives the complex conjugate spectrum.
* The equation multiplied by a constant (1e6, 1e-6, i) has the same spectrum.
* The equation with its derivatives written out has the same spectrum as with a named operator.
* Squire's transformation: an oblique wave (alpha, beta) at Reynolds number Re has the wave speeds
  of the plane wave (k, 0) at Re alpha / k, with k^2 = alpha^2 + beta^2. The oblique problem is
  solved in velocity and pressure (u, v, w, p), so its spectrum also holds the wall-normal
  vorticity modes; these are compared with the Squire equation solved by NumPy collocation
  (oracles.py). Every mode of the oblique problem must be one or the other.

The reference is the dimensionless fourth-order equation for an asymmetric Couette-Poiseuille flow
(Re = 5000, alpha = 1.1), 96 Chebyshev modes, modes kept when found again with 128.

Run: python examples/validation/check_invariance.py
"""
import numpy as np

from _report import Report, main
from models import gaps, kept, leading, primitive, scalar
from oracles import squire_spectrum

PROFILE, RE, ALPHA = "couette-poiseuille", 5000.0, 1.1
N, DRIFT, N_LEAD = 96, 128, 10
TOL = 1e-8
TOL_SQUIRE_ORACLE = 1e-7     # the collocation oracle of the Squire equation (second derivatives only)


def both_ways(ref_all: np.ndarray, c: np.ndarray) -> float:
    return max(gaps(leading(ref_all, N_LEAD), c).max(), gaps(leading(c, N_LEAD), ref_all).max())


def run() -> int:
    rep = Report("invariance", "transformations of the Orr-Sommerfeld problem with a known effect")
    ref = kept(scalar(PROFILE, RE, ALPHA), N, DRIFT)
    rep.section(f"{PROFILE}, Re = {RE:g}, alpha = {ALPHA:g}: the {N_LEAD} least stable modes "
                f"(reference c = {leading(ref, 1)[0]:.10f})")
    for V in (0.37, -25.0):
        c = kept(scalar(PROFILE, RE, ALPHA, shift=V), N, DRIFT, shift=V)
        rep.row(f"uniform speed {V:g} added: c - {V:g}", both_ways(ref, c), TOL)
    rep.row("mirrored profile U(-y)", both_ways(ref, kept(scalar(PROFILE, RE, ALPHA, flip=True), N, DRIFT)), TOL)
    conj = np.conj(kept(scalar(PROFILE, RE, -ALPHA), N, DRIFT))
    rep.row("wavenumber -alpha: conjugate spectrum", both_ways(ref, conj), TOL)
    for factor in ("1e6", "1e-6", "1j"):
        c = kept(scalar(PROFILE, RE, ALPHA, prefactor=factor), N, DRIFT)
        rep.row(f"equation multiplied by {factor}", both_ways(ref, c), TOL)
    rep.row("derivatives written out", both_ways(ref, kept(scalar(PROFILE, RE, ALPHA, expanded=True), N, DRIFT)), TOL)

    # Squire: oblique wave (0.88, 0.66), k = 1.1, at Re = 5000 * 1.1 / 0.88 = 6250
    a3, b3 = 0.8 * ALPHA, 0.6 * ALPHA
    Re3 = RE * ALPHA / a3
    rep.section(f"Squire's transformation: oblique wave alpha = {a3:g}, beta = {b3:g} at Re = {Re3:g}, in (u, v, w, p)")
    c3 = kept(primitive(PROFILE, Re3, a3, beta=b3), N, DRIFT)
    sq_fine = squire_spectrum(PROFILE, Re3, a3, ALPHA**2, 128)
    sq_own = gaps(leading(sq_fine, N_LEAD), squire_spectrum(PROFILE, Re3, a3, ALPHA**2, 96)).max()
    rep.info(f"oblique problem: {c3.size} modes kept; Squire oracle: change of its {N_LEAD} least stable modes "
             f"from 97 to 129 points {sq_own:.1e}")
    rep.row(f"{N_LEAD} least stable plane-wave modes found in the oblique spectrum", gaps(leading(ref, N_LEAD), c3).max(), TOL)
    rep.row(f"{N_LEAD} least stable Squire modes (oracle) found in the oblique spectrum",
            gaps(leading(sq_fine, N_LEAD), c3).max(), TOL_SQUIRE_ORACLE)
    lead3 = leading(c3, 2 * N_LEAD)
    rep.row(f"{2 * N_LEAD} least stable oblique modes are plane-wave or Squire modes",
            np.minimum(gaps(lead3, ref), gaps(lead3, sq_fine)).max(), TOL_SQUIRE_ORACLE)
    return rep.finish()


if __name__ == "__main__":
    main(run)
