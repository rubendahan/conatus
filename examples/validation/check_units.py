"""The same Orr-Sommerfeld problem under changed normalisations and units.

The dimensionless spectrum c / U0 of a channel flow depends only on Re = U0 h / nu, alpha = a h and
the profile shape. This script writes one problem (plane Poiseuille flow at Re = 8000, alpha = 1,
then an asymmetric Couette-Poiseuille flow at Re = 5000, alpha = 1.1) in physical units of very
different sizes, with the walls at other positions, with another velocity scale, with the
frequency or the growth rate as the eigenvalue instead of the wave speed, and as the linearised
Navier-Stokes equations in velocity and pressure. Every version must return the reference spectrum
(the dimensionless fourth-order equation) once its eigenvalues are converted back.

Oracle: the exact scaling law of the equation, not a number from Conatus. The reference spectrum
itself is checked against independent methods by check_reference.py.

Two parts. With the second resolution the documentation recommends (drift=), the 10 least stable
modes are compared. Without it, only the mode that the result ranks first is compared: this is
where the limitation stated in the changelog of 0.3.1 (velocity and pressure with a velocity scale
of 1e-3 or less) appears.

Run: python examples/validation/check_units.py
"""
import numpy as np

from _report import Report, main
from models import gaps, kept, leading, primitive, scalar, to_c

N, DRIFT, N_LEAD = 96, 128, 10
TOL = 1e-8
# label, builder, keyword arguments of the builder
VARIANTS = [
    ("v equation, h = 0.02, U0 = 0.15", scalar, {"h": 0.02, "U0": 0.15}),
    ("v equation, h = 1e-3, U0 = 1e-3", scalar, {"h": 1e-3, "U0": 1e-3}),
    ("v equation, h = 250, U0 = 40", scalar, {"h": 250.0, "U0": 40.0}),
    ("v equation, h = 1e-4, U0 = 3e3", scalar, {"h": 1e-4, "U0": 3e3}),
    ("v equation, walls at y = 0 and y = 2", scalar, {"y_mid": 1.0}),
    ("v equation, walls at y = 0 and y = 1", scalar, {"h": 0.5, "y_mid": 0.5}),
    ("v equation, velocity unit U0 = 1.5", scalar, {"U0": 1.5}),
    ("v equation, eigenvalue omega = a c", scalar, {"eig": "omega"}),
    ("v equation, omega, h = 0.02, U0 = 0.15", scalar, {"eig": "omega", "h": 0.02, "U0": 0.15}),
    ("v equation, eigenvalue s = -i a c", scalar, {"eig": "s"}),
    ("v equation, s, h = 250, U0 = 40", scalar, {"eig": "s", "h": 250.0, "U0": 40.0}),
    ("(u, v, p), dimensionless", primitive, {}),
    ("(u, v, p), h = 0.02, U0 = 0.15", primitive, {"h": 0.02, "U0": 0.15}),
    ("(u, v, p), h = 250, U0 = 40", primitive, {"h": 250.0, "U0": 40.0}),
    ("(u, v, p), h = 10, U0 = 1e-3", primitive, {"h": 10.0, "U0": 1e-3}),
]
KNOWN = {"(u, v, p), h = 10, U0 = 1e-3": "changelog 0.3.1"}


def scale_of(kw: dict, alpha: float) -> dict:
    return {"eig": kw.get("eig", "c"), "alpha": alpha, "h": kw.get("h", 1.0), "U0": kw.get("U0", 1.0)}


def run() -> int:
    rep = Report("units", "one Orr-Sommerfeld problem under changed normalisations and units")
    for profile, Re, alpha in [("poiseuille", 8000.0, 1.0), ("couette-poiseuille", 5000.0, 1.1)]:
        ref_all = kept(scalar(profile, Re, alpha), N, DRIFT)
        ref = leading(ref_all, N_LEAD)
        rep.section(f"{profile}, Re = {Re:g}, alpha = {alpha:g}: with drift={DRIFT}, the {N_LEAD} least stable modes "
                    f"(reference c = {ref[0]:.10f})")
        for label, build, kw in VARIANTS:
            c = kept(build(profile, Re, alpha, **kw), N, DRIFT, **scale_of(kw, alpha))
            # both ways: no reference mode is lost, and no other mode appears among the least stable
            rep.row(f"{label} ({c.size} kept)", max(gaps(ref, c).max(), gaps(leading(c, N_LEAD), ref_all).max()), TOL)
        rep.section(f"{profile}: without drift=, the mode ranked first by the result")
        for label, build, kw in VARIANTS:
            res = build(profile, Re, alpha, **kw).eigenvalues(N=N)
            c = to_c(res.values, **scale_of(kw, alpha))
            first = c[int(res.order()[0])]
            above = int(np.sum(c.imag > ref[0].imag + 1e-6))
            ok = rep.row(f"{label}", abs(first - ref[0]), TOL, known=KNOWN.get(label, ""))
            if not ok or above:
                flagged = set(np.asarray(res.flagged).tolist())
                wrong = [i for i in np.flatnonzero(c.imag > ref[0].imag + 1e-6)]
                rep.info(f"   ranked first: c = {first:.8f}; {above} value(s) above the reference growth, "
                         f"{sum(i in flagged for i in wrong)} of them flagged by the spectral-tail test")
    return rep.finish()


if __name__ == "__main__":
    main(run)
