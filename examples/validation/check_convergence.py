"""Convergence of the least stable Orr-Sommerfeld eigenvalue with the resolution.

For five problems (the four flows of check_reference.py and the published case Re = 10^4,
alpha = 1), the eigenvalue is computed with N = 24 to 256 Chebyshev modes, with no filter, and the
value nearest the oracle is compared with it.

Oracle: the root of the dispersion relation obtained by integrating the equation across the channel
(oracles.shooting_eigenvalue: compound matrices, Runge-Kutta of order 8, no discretisation matrix),
started from the collocation value of oracles.py. It is good to about 1e-11.

What must hold: the error falls to the level of the oracle once the mode is resolved, and stays
there when N grows further (rounding does not build up with the size of the matrices). The printed
table is the result; the two rows per problem only guard the plateau.

Run: python examples/validation/check_convergence.py
"""
import numpy as np

from _report import Report, main
from models import gaps, leading, scalar, to_c
from oracles import collocation_spectrum, shooting_eigenvalue

CASES = [("poiseuille", 1e4, 1.0), ("poiseuille", 8000.0, 1.0), ("couette", 1000.0, 1.2),
         ("couette-poiseuille", 5000.0, 1.1), ("cosine", 4000.0, 1.0)]
SIZES = (24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256)
RESOLVED = 96               # every case is resolved from this size on (see the table)
TOL_PLATEAU = 1e-9


def run() -> int:
    rep = Report("convergence", "least stable Orr-Sommerfeld eigenvalue against the resolution")
    for profile, Re, alpha in CASES:
        guess = leading(collocation_spectrum(profile, Re, alpha, 128), 1)[0]
        c_ref, its, step = shooting_eigenvalue(profile, Re, alpha, guess)
        rep.section(f"{profile}, Re = {Re:g}, alpha = {alpha:g}: oracle c = {c_ref:.12f} "
                    f"({its} secant steps, last step {step:.1e})")
        err = {}
        for n in SIZES:
            res = scalar(profile, Re, alpha).eigenvalues(N=n)
            err[n] = float(gaps([c_ref], to_c(res.values))[0])
        rep.info("N        " + " ".join(f"{n:8d}" for n in SIZES))
        rep.info("|c - c*| " + " ".join(f"{err[n]:8.1e}" for n in SIZES))
        first = next((n for n in SIZES if err[n] <= TOL_PLATEAU), None)
        rep.info(f"first size with an error below {TOL_PLATEAU:g}: N = {first}")
        rep.row(f"largest error for N from {RESOLVED} to {SIZES[-1]}", max(err[n] for n in SIZES if n >= RESOLVED),
                TOL_PLATEAU)
        coarse = [n for n in SIZES if first is not None and n <= first]
        ratio = max((err[b] / err[a] for a, b in zip(coarse, coarse[1:], strict=False)), default=np.nan)
        rep.row("largest ratio of successive errors before the plateau", ratio, 1.0)
    return rep.finish()


if __name__ == "__main__":
    main(run)
