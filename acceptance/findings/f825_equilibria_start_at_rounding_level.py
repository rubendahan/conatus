"""F825 (hunt 7G finding 4): continue_equilibria accepts a start point whose state is zero
only up to rounding, and finds the fold and the branch point at p = 0.

The 0.5.1 integration (r051b's per-row corrector scale) took |x0_j| as the unit of component j with
no rounding guard: a decoupled w = 1e-23 beside x = 1 was its own unit and the start was refused
("starting point is not converged: |H|/scale = 8.33e+06"; 8.3 at w0 = 1e-17, 0.16 at 1.8e-16), and
a pitchfork start x = 1e-20 at p = -1 by 0.33. 0.5.0 accepted them. Fix: the units come from
driver.state_units, the one implementation of the codim-2 and orbit correctors (D7: a state zero up
to rounding takes the step scale ds_max, never 1, never its own noise).

Oracles, closed form: x' = p - x^2 has its fold at p = 0; x' = p x - x^3 its branch point at p = 0;
r(x) = (x + 0.1)^2 - x^2 - 0.2 x - 0.01 is 0 in exact arithmetic (1.75e-16 in floats at x = 1).
Sweep: w0 in {0, 1e-23, 1e-17, r(1)}, x0 in {0, 1e-20, 1e-30}, time units 1 and 1e6. Pass: every
start accepted, a converged event within 1e-8 of p = 0. Control: w0 = 1e-3 (r = 0), a genuine
unconverged start, is refused; a small genuine state beside a large parameter (x = 1e-6, p = 1e10) keeps its own
units (branch x = k sqrt(p / P0) within 1e-8).
"""
import numpy as np
from _acceptance import check, passed, start

start(825, "continue_equilibria: a state zero up to rounding is accepted and the events are at p = 0")
import conatus.expert as X  # noqa: E402
from conatus.bifurcation import continue_equilibria, ir_system, ode_problem  # noqa: E402
from conatus.errors import ConvergenceError  # noqa: E402

cfg = X.ContinuationSettings(ds=0.05, ds_min=1e-8, ds_max=0.2, tolerance=1e-10, max_points=80)
r = lambda x: (x + 0.1) * (x + 0.1) - x * x - 0.2 * x - 0.01  # noqa: E731


def at_zero(cv, kind, where):
    got = [e for e in cv.events_of(kind) if e.converged]
    check(bool(got), f"{where}: no converged {kind} ({[(e.kind, e.converged) for e in cv.events]})")
    p = max(abs(float(e.point.z[-1])) for e in got)
    check(p <= 1e-8, f"{where}: {kind} at |p| = {p:.2e}, oracle 0")


runs = 0
for e in (1.0, 1e6):
    for w0 in (0.0, 1e-23, 1e-17, r(1.0)):
        pb = ode_problem(["x", "w"], {"p": 1.0}, lambda V, P, e=e: [e * (P["p"] - V["x"] * V["x"]),
                                                                    e * (-V["w"] + r(V["x"]))], "fold+w")
        where = f"fold, time unit {e:g}, w0 = {w0:.2e}"
        try:
            cv = continue_equilibria(ir_system(pb, ["p"]), np.array([1.0, w0]), "p", cfg, direction=-1,
                                     marginal_tol=e * 1e-9, bounds=(-0.5, 2.0))
        except ConvergenceError as ex:
            check(False, f"{where}: start refused: {str(ex).splitlines()[0]}")
        at_zero(cv, "fold", where)
        runs += 1
    for x0 in (0.0, 1e-20, 1e-30):
        pb = ode_problem(["x", "y"], {"p": -1.0}, lambda V, P, e=e: [e * (P["p"] * V["x"] - V["x"] ** 3),
                                                                     -e * V["y"]], "pitch")
        where = f"pitchfork, time unit {e:g}, x0 = {x0:.0e}"
        try:
            cv = continue_equilibria(ir_system(pb, ["p"]), np.array([x0, 0.0]), "p", cfg, direction=1,
                                     marginal_tol=e * 1e-9, bounds=(-1.5, 1.0))
        except ConvergenceError as ex:
            check(False, f"{where}: start refused: {str(ex).splitlines()[0]}")
        at_zero(cv, "branch point", where)
        runs += 1

# a small genuine state beside a large parameter (at rounding level of p) keeps its own size:
# x' = p - P0 (x / k)^2, x = k sqrt(p / P0) (a ds_max unit there accepted uncorrected points, 4e-3)
for P0, k in ((1e10, 1e-6), (1e14, 1.0), (1e6, 1e-12)):
    cfgp = X.ContinuationSettings(ds=0.02 * P0, ds_min=1e-8 * P0, ds_max=0.1 * P0, tolerance=1e-10,
                                  max_points=200)
    pb = ode_problem(["x"], {"p": P0}, lambda V, P, P0=P0, k=k: [P["p"] - P0 * (V["x"] / k) ** 2], "fold")
    cv = continue_equilibria(ir_system(pb, ["p"]), np.array([k]), "p", cfgp, marginal_tol=1e-30,
                             bounds=(0.5 * P0, 6.0 * P0))
    p = cv.column("p")
    err = float(np.abs(np.array([q.z[0] for q in cv.points]) / (k * np.sqrt(p / P0)) - 1).max())
    check(p.max() > 5 * P0 and err <= 1e-8, f"P0 = {P0:g}, k = {k:g}: branch relative error {err:.2e}")
    runs += 1

pb = ode_problem(["x", "w"], {"p": 1.0}, lambda V, P: [P["p"] - V["x"] * V["x"], -V["w"]], "fold+w0")
try:
    continue_equilibria(ir_system(pb, ["p"]), np.array([1.0, 1e-3]), "p", cfg, direction=-1,
                        marginal_tol=1e-9, bounds=(-0.5, 2.0))
    check(False, "control w0 = 1e-3 (w' = -w): an unconverged start was accepted")
except ConvergenceError:
    pass
passed(f"{runs} curves: starts at rounding level accepted, fold and branch point within 1e-8 of p = 0; "
       "genuine small states beside p to 1e14 corrected; unconverged control refused")
