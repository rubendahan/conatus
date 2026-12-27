"""F1220 (review r051r2 R4, review p53_adv N1): a coefficient U0 + tanh((r - 1/2) / 0.05) that N does not
resolve is refused at U0 = 0 and was accepted silently once U0 was large enough: from 1e2 (pipe, e_z
component, N = 96) to 1e8 (box), with eigenvalues up to 2e-3 off.
Oracle: a constant U0 only shifts the spectrum by -i U0, and the pipe spectrum itself is computed by a
Bessel-Galerkin method (SciPy only). Contract: at every U0 the call is refused, or warned ("cannot be
judged"), or right. Controls: U0 + exp(-r^2) is accepted on every geometry at U0 = 0, 1e4, 1e8, without a
warning up to 1e4."""
from _acceptance import check, passed, refused, start
start(1220, "a large constant does not hide an unresolved non-constant coefficient")
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import scipy.special as sc  # noqa: E402

import conatus as cn  # noqa: E402

K = 1e-2


def st(*c):
    return np.stack(np.broadcast_arrays(*c))


def run(geom, f, N):
    vec = {"annulus": (cn.Annulus, (1.0, 2.0), lambda phi, r: st(f(r) + 0 * phi, 0 * (r + phi)), dict(N=(4, N), m=1)),
           "pipe": (cn.Pipe, (1.0, 2 * np.pi), lambda phi, r, z: st(0 * (phi + r + z), 0 * (phi + r + z), f(r) + 0 * (phi + z)),
                    dict(N=(8, N, 4), m=1, kz=1.0))}
    sca = {"disk": (cn.Disk, (1.0,), dict(N=(4, N), m=0)), "ball": (cn.Ball, (1.0,), dict(N=(8, 6, N), m=0, ell=0)),
           "box": (cn.Box, (), dict(N=N))}
    if geom in vec:
        cls, a, W, kw = vec[geom]
        m = cn.Model(cls(*a), kappa=K)
        m.given("W", W, rank=1)
        eq = "s*u + W@grad(u) = kappa*lap(u)"
    else:
        cls, a, kw = sca[geom]
        m = cn.Model(cn.Box(z=cn.walls(0, 1)) if geom == "box" else cls(*a), kappa=K)
        m.given(U=(lambda z: f(z)) if geom == "box" else (lambda r: f(r)))
        eq = "s*u + 1j*U*u = kappa*lap(u)"
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.equations(eq)
    m.at("walls" if geom in ("box", "annulus") else "wall", u=0)
    return m.eigenvalues(**kw)


def outcome(geom, f, N):
    """(refused, warned, eigenvalues or None)"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        no, res = refused(run, geom, f, N)
    return no, any("cannot be judged" in str(x.message) for x in w), None if no else np.asarray(res.values)


j = sc.jn_zeros(1, 100)
x, w = np.polynomial.legendre.leggauss(1000)
r, w = (x + 1) / 2, w * (x + 1) / 4
B = sc.jv(1, np.outer(r, j)) * np.sqrt(2) / np.abs(sc.jv(2, j))
ref = sla.eigvals(-K * np.diag(j ** 2 + 1.0) - 1j * (B.T @ (B * (w * np.tanh((r - 0.5) / 0.05))[:, None])))
ref = ref[np.argsort(-ref.real)][:4]

bad, seen = [], []
for geom, rc in (("box", 0.5), ("annulus", 1.5), ("disk", 0.5), ("pipe", 0.5), ("ball", 0.5)):
    for N in (24, 48, 96):
        no0, _, _ = outcome(geom, lambda r, rc=rc: np.tanh((r - rc) / 0.05), N)
        check(no0, f"{geom} N = {N}: the unresolved layer is accepted at U0 = 0")
        for U0 in (1e2, 1e4, 1e6, 1e8, 1e10, 1e11):
            no, said, s = outcome(geom, lambda r, rc=rc, U0=U0: U0 + np.tanh((r - rc) / 0.05), N)
            if not no and not said:
                e = ""
                if geom == "pipe":
                    s = s + 1j * U0
                    s = s[np.argsort(-s.real)][:4]
                    e = f" (error {max(np.abs(ref - v).min() for v in s):.0e})"
                bad.append(f"{geom} N {N} U0 {U0:.0e}{e}")
            seen.append(no)
    for U0 in (0.0, 1e4, 1e8):
        no, said, _ = outcome(geom, lambda r, U0=U0: U0 + np.exp(-r ** 2), 24)
        check(not no, f"control {geom}: U0 + exp(-r^2) refused at U0 = {U0:.0e}")
        check(not said or U0 > 1e4, f"control {geom}: U0 + exp(-r^2) warned at U0 = {U0:.0e}")
check(not bad, f"{len(bad)} unresolved coefficients accepted silently: " + ", ".join(bad[:12]))
no, said, s = outcome("pipe", lambda r: 1e4 + np.tanh((r - 0.5) / 0.05), 192)
s = s + 1e4j
err = max(np.abs(ref - v).min() for v in s[np.argsort(-s.real)][:4])
check(not no and err < 1e-6, f"pipe N = 192, U0 = 1e4: {err:.1e} off the Bessel-Galerkin spectrum")
passed(f"{sum(seen)} of {len(seen)} refused, the others warned; resolved pipe spectrum {err:.0e} off the oracle")
