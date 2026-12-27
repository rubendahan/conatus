"""F1222 (sibling of F1220): on Hermite and Laguerre axes the coefficients of a polynomial below 1e-10 of the
largest one, constant included, were dropped without a word: lap(u) - (1e10 + x^2/4) u lost its well (the
eigenvalues 2.1 off after removing 1e10), and 1e8 + tanh(x), refused without its constant, was accepted.
Oracle: closed form, -u'' + x^2/4 u = (n + 1/2) u on the line, odd n on the half line with u(0) = 0; for the
boundary-value problem and the time step, their eigenfunctions.
Contract: x^2/4 is right at every U0; tanh(x) is refused or warned at every U0. Control: U0 = 0 and 1e4."""
from _acceptance import check, passed, refused, start
start(1222, "a large constant does not remove the rest of a coefficient on an unbounded axis")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402


def model(ax, eq, U0, V, **params):
    m = cn.Model(cn.Box(x=cn.line(scale=1.4) if ax == "line" else cn.half_line(scale=0.5)), **params)
    m.scalar("u")
    m.given(c=lambda x: U0 + V(x))
    if eq.startswith("s*u"):
        m.eigenvalue("s", growth="real")
    if eq.endswith("= f"):
        k, e = (0, 0.5) if ax == "line" else (1, 1.5)
        m.given(f=lambda x: -e * x ** k * np.exp(-x ** 2 / 4))
    m.equations(eq)
    if ax == "half":
        m.at("wall", u=0)
    return m


def spectrum(ax, V, U0):
    values = np.asarray(model(ax, "s*u = lap(u) - c*u", U0, V).eigenvalues(N=48).values)
    return np.sort(np.real(values) + U0)[::-1][:3]


def errors(ax, U0):
    """Errors with c = U0 + x^2/4 of the eigenvalues, of a boundary-value problem and of a time step."""
    k, e = (0, 0.5) if ax == "line" else (1, 1.5)

    def V(x):
        return x ** 2 / 4

    def ex(x):
        return x ** k * np.exp(-x ** 2 / 4)

    s = model(ax, "lap(u) - c*u + B*u = f", U0, V, B=U0).solve(48)
    sim = model(ax, "dt(u) - lap(u) + c*u - B*u = 0", U0, V, B=U0).simulate(N=48, scheme="CNAB2", dt=1e-3)
    sim.initial(u=ex)
    sim.run(until=0.2)
    return {"eigenvalues": np.abs(spectrum(ax, V, U0) + e + np.arange(3) * (1 + k)).max(),
            "boundary value": np.abs(np.asarray(s.grid("u")) - ex(np.asarray(s.coordinate("x")))).max(),
            "time step": np.abs(np.asarray(sim.grid("u"))
                                - np.exp(-0.2 * e) * ex(np.asarray(sim.coordinate("x")))).max()}


bad, silent = [], []
for ax in ("line", "half"):
    for U0 in (0.0, 1e4, 1e8, 1e10, 1e11):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            err = errors(ax, U0)
        wrong = [f"{ax} {what} U0 {U0:.0e}: {v:.1e}" for what, v in err.items() if not v < 1e-6 + 2.2e-13 * U0]
        check(U0 > 1e4 or not wrong, "control: " + "; ".join(wrong))
        bad += wrong
    check(refused(spectrum, ax, np.tanh, 0.0)[0], f"{ax}: tanh(x) is accepted at U0 = 0")
    for U0 in (1e4, 1e6, 1e8, 1e9, 1e10, 1e12):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            no = refused(spectrum, ax, np.tanh, U0)[0]
        if not no and not any("cannot be judged" in str(v.message) for v in w):
            silent.append(f"{ax} U0 {U0:.0e}")
check(not bad and not silent, f"{len(bad)} wrong with x^2/4 under a constant: " + "; ".join(bad)
      + f". tanh(x) accepted silently: {', '.join(silent) or 'none'}")
passed("U0 + x^2/4 right to the rounding of U0 in eigenvalue, boundary-value and time-dependent problems")
