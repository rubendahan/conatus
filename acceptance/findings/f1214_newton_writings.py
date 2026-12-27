"""F1214: v'' - v^p = F for U = v + c sin 3z, written in terms of v, expanded by hand, nested, times 1e6, or over several unknowns.

A cubic expanded by hand was "converged" up to 30 off, a quadratic 8e-3 off, without a warning. Anchor: the
manufactured v. Every converged solution is within the absolute error it states, and within 10 tol or warned; those written in v all converge."""
import warnings

import numpy as np
from _acceptance import check, passed, start

from conatus.errors import ConatusError, CorrectnessWarning
from conatus.ir import NLBVP, CartesianCoordinates, Chebyshev, Domain, Field, Parameter, diff, interp, lift
from conatus.solvers import NewtonSolver

start(1214, "a converged Newton solve is right however its equation is written")
N = 48
zz = np.cos(np.pi * (np.arange(N) + 0.5) / N)


def v_(z):
    return np.cos(2 * z) + z / 2


def w_(z):
    return np.sin(3 * z)


def solve(p, c, tol, how):
    """(converged, warned, error of v, stated absolute error or None)"""
    cs = CartesianCoordinates("z")
    z = cs["z"]
    b = Chebyshev(z, N, (-1, 1), dealias=3 / 2)
    D = Domain(cs, [b])
    U, W, F, t1, t2 = Field("U", D), Field("W", D), Field("F", D), Field("t1", D.without(z)), Field("t2", D.without(z))
    k = Parameter("c", c)
    v = U - k * W
    ex = (U * U * U - 3 * k * W * U * U + 3 * k * k * W * W * U - k * k * k * W * W * W) if p == 3 else (
        U * U - 2 * k * W * U + k * k * W * W)
    gr = v * v * v if p == 3 else v * v
    e = {"in v": lambda: diff(diff(v, z), z) - gr - F, "times 1e6": lambda: 1e6 * (diff(diff(v, z), z) - gr - F),
         "nested": lambda: diff(diff(U, z) - k * diff(W, z), z) - (v * (v * v) if p == 3 else v * (U - k * W)) - F,
         "expanded": lambda: diff(diff(v, z), z) - ex - F}
    guess = {U: lambda q: c * w_(q) + v_(q) + 0.2 * (1 - q * q)}
    unknowns, more = [U, t1, t2], []
    if how in ("two unknowns", "powers as unknowns"):
        S, R = Field("S", D), Field("R", D)
        if how == "two unknowns":
            unknowns, more, d = [U, S, t1, t2], [S - k * W], U - S
            guess[S] = lambda q: c * w_(q)
            e = diff(diff(d, z), z) - (d * d * d if p == 3 else d * d) - F
        else:
            unknowns, more = [U, S, t1, t2], [S - U * U]
            guess[S] = lambda q: guess[U](q) ** 2
            e = diff(diff(v, z), z) - (S - 2 * k * W * U + k * k * W * W) - F
            if p == 3:
                unknowns, more = [U, S, R, t1, t2], [S - U * U, R - S * U]
                guess[R] = lambda q: guess[U](q) ** 3
                e = diff(diff(v, z), z) - (R - 3 * k * W * S + 3 * k * k * W * W * U - k * k * k * W * W * W) - F
    else:
        e = e[how]()
    pb = NLBVP(unknowns)
    for q in more:
        pb.add_equation((q, 0))
    pb.add_equation((e + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(U, z, -1), float(c * w_(-1.0) + v_(-1.0))))
    pb.add_equation((interp(U, z, 1), float(c * w_(1.0) + v_(1.0))))
    s = NewtonSolver(pb, tol=tol, max_iterations=30, ncc={W: w_, F: lambda q: -4 * np.cos(2 * q) - v_(q) ** p})
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sol = s.solve(guess, require_convergence=False)
    err = np.abs(np.polynomial.chebyshev.chebval(zz, np.asarray(sol.coeffs["U"]).ravel()) - c * w_(zz) - v_(zz)).max()
    return sol.converged, any(issubclass(q.category, CorrectnessWarning) for q in rec), float(err), \
        getattr(sol, "accuracy", {}).get("U")


n, hard = 0, ("expanded", "powers as unknowns")
for p in (2, 3):
    for c, tol in ((0.0, 1e-10), (1e4, 1e-4), (1e4, 1e-6), (1e6, 1e-4), (1e6, 1e-6)):
        for how in ("in v", "times 1e6", "nested", "two unknowns", "expanded", "powers as unknowns"):
            tag = f"power {p}, c = {c:g}, tol {tol:g}, {how}"
            try:
                ok, warned, err, known = solve(p, c, tol, how)
            except ConatusError as exc:
                check(how in hard and c > 0, f"{tag}: refused, {type(exc).__name__}")
                continue
            check(ok or (how in hard and c > 0), f"{tag}: not converged, error {err:.1e}")
            check(warned or err <= 10 * tol, f"{tag}: converged={ok}, no warning, error {err:.1e}")
            check(not ok or (known is not None and err <= known.error), f"{tag}: error {err:.1e} above the stated {known}")
            n += 1
passed(f"{n} solves: within the stated error, c = 0 to 1e6, the writings in v all converged")
