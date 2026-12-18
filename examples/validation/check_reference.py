"""Orr-Sommerfeld spectra outside the shipped examples, against two independent methods.

Four flows that no example, tutorial or test of the repository uses: plane Poiseuille flow at
Re = 8000 (unstable), plane Couette flow, an asymmetric Couette-Poiseuille flow, and a cosine
profile (a coefficient that is not a polynomial). For each, the spectrum computed by Conatus
(128 Chebyshev modes, modes kept when found again with 160) is compared with

* the spectrum of a Chebyshev collocation code written in oracles.py with NumPy (the 12 least
  stable modes, both ways: every Conatus mode has a collocation neighbour, and every collocation
  mode has a Conatus neighbour, so a missing or an extra mode would show);
* the root of the dispersion relation obtained by integrating the equation across the channel
  (compound matrices, Runge-Kutta of order 8), for the least stable mode (started from the
  collocation value) and for each of the six least stable Conatus modes (started from the Conatus
  value: a wrong value would move by more than the tolerance).

The collocation oracle loses digits to rounding; its own change between 129 and 161 points is
measured for each flow, and the collocation rows use the larger of 1e-6 and ten times that change
(printed). The shooting rows keep 1e-9 whatever the flow.

Both oracles are first checked on the value printed by Orszag (1971) for Re = 10^4, alpha = 1,
c = 0.23752649 + 0.00373967i (doi:10.1017/S0022112071002842).

Run: python examples/validation/check_reference.py
"""
from _report import Report, main
from models import gaps, kept, leading, scalar
from oracles import collocation_spectrum, shooting_eigenvalue

CASES = [("poiseuille", 8000.0, 1.0), ("couette", 1000.0, 1.2), ("couette-poiseuille", 5000.0, 1.1),
         ("cosine", 4000.0, 1.0)]
ORSZAG = 0.23752649 + 0.00373967j
N_LEAD = 12
TOL_COLLOCATION = 1e-6      # the collocation oracle itself is good to about 1e-7 (printed below)
N_SHOOT = 6                 # Conatus modes refined one by one by the shooting oracle
TOL_SHOOTING = 1e-9         # the shooting oracle is good to about 1e-11 (printed below)


def run() -> int:
    rep = Report("reference", "Orr-Sommerfeld outside the shipped examples, two independent methods")
    rep.section("the oracles on the published value (Orszag 1971, Re = 1e4, alpha = 1)")
    coll = collocation_spectrum("poiseuille", 1e4, 1.0, 128)
    rep.row("collocation, 129 points: |c - c_Orszag|", gaps([ORSZAG], coll)[0], 1e-7)
    c_shoot, its, step = shooting_eigenvalue("poiseuille", 1e4, 1.0, 0.24 + 0.004j)
    rep.row(f"shooting ({its} secant steps): |c - c_Orszag|", abs(c_shoot - ORSZAG), 7.1e-9)
    rep.info(f"shooting value {c_shoot:.12f}, last secant step {step:.1e}")

    for profile, Re, alpha in CASES:
        rep.section(f"{profile}, Re = {Re:g}, alpha = {alpha:g}")
        c = kept(scalar(profile, Re, alpha), 128, 160)
        lead = leading(c, N_LEAD)
        fine, coarse = collocation_spectrum(profile, Re, alpha, 160), collocation_spectrum(profile, Re, alpha, 128)
        own = gaps(leading(fine, N_LEAD), coarse).max()
        rep.info(f"Conatus keeps {c.size} modes; least stable c = {lead[0]:.10f}")
        rep.info(f"collocation oracle: change of its {N_LEAD} least stable modes from 129 to 161 points {own:.1e}")
        tol = max(TOL_COLLOCATION, 10.0 * own)       # never tighter than the oracle can tell
        rep.row(f"{N_LEAD} least stable Conatus modes found by collocation", gaps(lead, fine).max(), tol)
        rep.row(f"{N_LEAD} least stable collocation modes found by Conatus", gaps(leading(fine, N_LEAD), c).max(),
                tol)
        moved = 0.0
        for c_con in lead[:N_SHOOT]:
            root, _, _ = shooting_eigenvalue(profile, Re, alpha, c_con)
            moved = max(moved, abs(root - c_con))
        rep.row(f"{N_SHOOT} least stable Conatus modes: shooting from each moves it by", moved, TOL_SHOOTING)
        guess = leading(fine, 1)[0]                   # the starting guess comes from the other oracle
        c_shoot, its, step = shooting_eigenvalue(profile, Re, alpha, guess)
        loose, _, _ = shooting_eigenvalue(profile, Re, alpha, guess, rtol=1e-11)
        rep.info(f"shooting oracle: c = {c_shoot:.12f} ({its} secant steps, last step {step:.1e}; "
                 f"change with a 100 times looser integration {abs(c_shoot - loose):.1e})")
        rep.row("least stable mode: |c_Conatus - c_shooting|", gaps([c_shoot], c)[0], TOL_SHOOTING)
    return rep.finish()


if __name__ == "__main__":
    main(run)
