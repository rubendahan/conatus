"""F821 (GPT review of 0.5.0, GP3 sibling in the equilibrium driver): a branch point or Hopf point
is placed at the zero of its own critical factor, or reported unresolved; never converged where
that factor enters the rounding band set by a stiff spectator while another factor is neutral.

Oracle, closed form. Branch point: x' = e (eps p x - x^2), trivial branch x = 0 crosses x = eps p at
p = 0. Hopf: a' = e (eps p a - b - a r^2), b' = e (a + eps p b - b r^2), eigenvalues e (eps p +- i).
Decoupled spectators y_k' = e sigma_k y_k, one or two of: stable (-1), slow (-1e-10), exactly
neutral (0), stiff (-1e8), unstable (+2.4). Parameter scalings eps = 1, 1e-5, 1e-7, 1e-12; time
units e = 1e-12, 1, 1e12. The stiff spectator sets a rounding level 10 n eps_mach 1e8 ~ 1e-6 on
the eigenvalues, a band |p| < 0.1 for eps = 1e-5; with a neutral spectator beside it, 0.5.0 left
the band entry as the converged event (the tracking of the critical factor declined).

Pass: every converged event lies at p = 0 within 1e-6 with its crossing factor of opposite signs
at the bracket ends, classified on the critical pair (Hopf: omega = 1 in the time unit); for eps
>= 1e-5 exactly one converged event."""
import numpy as np
from _acceptance import check, passed, start

start(821, "equilibrium events at the zero of their own critical factor, or unresolved")
import conatus.expert as C  # noqa: E402
from conatus.bifurcation import continue_equilibria  # noqa: E402

SPEC = {"stable": -1.0, "slow": -1e-10, "neutral": 0.0, "stiff": -1e8, "unstable": 2.4}
COMBOS = [("stiff", "neutral"), ("stiff", "slow"), ("stiff",), ("neutral",), ("unstable", "neutral"),
          ("stable",)]


def system(kind, eps, specs, e):
    sig = [SPEC[s] for s in specs]
    ys = [f"y{k}" for k in range(len(sig))]

    def rhs(X, P):
        a = eps * P["p"]
        if kind == "branch point":
            out = [e * (a * X["x"] - X["x"] ** 2)]
        else:
            x, w = X["x"], X["w"]
            r2 = x * x + w * w
            out = [e * (a * x - w - x * r2), e * (x + a * w - w * r2)]
        return out + [e * s * X[y] for s, y in zip(sig, ys, strict=True)]
    names = (["x"] if kind == "branch point" else ["x", "w"]) + ys
    return C.ir_system(C.ode_problem(names, {"p": -0.3}, rhs), ["p"])


runs = 0
for kind in ("branch point", "hopf"):
    for e in (1.0, 1e-12, 1e12):
        for eps in ((1.0, 1e-5, 1e-7, 1e-12) if e == 1.0 else (1e-5,)):
            # e = 1e12 with the stiff spectator is a rate 1e20: not in this check (listed in the
            # 0.5.1 records as a separate refusal gap)
            for specs in (COMBOS if e == 1.0 else COMBOS[:2] if e < 1 else COMBOS[3:5]):
                ds = system(kind, eps, specs, e)
                cfg = C.ContinuationSettings(ds=0.07, ds_min=1e-9, ds_max=0.07, tolerance=1e-10,
                                             max_points=12)
                cv = continue_equilibria(ds, np.zeros(ds.n), "p", cfg,
                                         marginal_tol=abs(e) * eps * 1e-9, bounds=(-0.3, 0.3))
                where = f"{kind}, eps = {eps:g}, e = {e:g}, spectators {specs}"
                good = [v for v in cv.events_of(kind) if v.converged]
                for ev in good:
                    p = float(ev.point.z[-1])
                    f0, f1 = ev.data.get("crossing_factor", (np.nan, np.nan))
                    check(abs(p) <= 1e-6, f"{where}: converged at p = {p:.3e}, factor {f0:.2e} -> {f1:.2e}")
                    check(f0 * f1 <= 0, f"{where}: crossing factor {f0:.2e} -> {f1:.2e} has one sign")
                    if kind == "hopf":
                        check(abs(ev.data["omega"] / e - 1) <= 1e-6, f"{where}: omega {ev.data['omega']}")
                if eps >= 1e-5:
                    check(len(good) == 1, f"{where}: events "
                          f"{[(v.kind, float(v.point.z[-1]), v.converged, v.reason) for v in cv.events]}"
                          f", rejected {[(v.kind, w) for v, w in cv.rejected]}")
                runs += 1
passed(f"{runs} continuations: branch point and Hopf at p = 0 or unresolved, beside stiff, neutral, "
       "slow and unstable spectators, eps 1 to 1e-12, time units 1e-12 to 1e12")
