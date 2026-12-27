"""F1223: the rounding of a coefficient that differentiates its data. (1) On a compound interval dz(U),
U = U0 + 0.05 tanh((z - 0.2) / 0.01), was accepted silently from U0 = 1e8 (first piece not resolved at N = 48):
only the last piece was looked at. Eigenvalues of s u - U' u = u'' / 100 against a Chebyshev collocation
(NumPy). (2) lap(U) of U = z or 300 + z^2 in a box was refused at N = 96, dz(dz(U)) accepted.
Contract: (1) refused, warned or right; (2) every spelling accepted and the solution sin(3 z) right."""
from _acceptance import check, passed, refused, start
start(1223, "the rounding of a derivative coefficient is measured, on every piece and in every spelling")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

K = 320


def collocation():
    q = np.cos(np.pi * np.arange(K + 1) / K)
    w = np.r_[2.0, np.ones(K - 1), 2.0] * (-1.0) ** np.arange(K + 1)
    D = np.outer(w, 1 / w) / (q[:, None] - q + np.eye(K + 1))
    D -= np.diag(D.sum(1))
    D *= 2
    a = (((q + 1) / 2) - 0.2) / 0.01
    A = 0.01 * D @ D + np.diag(5.0 / np.cosh(np.clip(a, -300, 300)) ** 2)
    s = np.linalg.eigvals(A[1:-1, 1:-1])
    return s[np.argsort(-s.real)][:4]


def spectrum(U0, N):
    m = cn.Model(cn.Box(z=cn.walls(0, 0.4, 1)), kappa=1e-2)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    m.given(U=lambda z: U0 + 0.05 * np.where(z < 0.4, np.tanh((z - 0.2) / 0.01), 1.0))
    m.equations("s*u - dz(U)*u = kappa*lap(u)")
    m.at("walls", u=0)
    return np.asarray(m.eigenvalues(N=(N, N)).values)


def solution(U, term, second, N):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)))
    m.scalar("u")
    m.given(U=U, f=lambda z: -(9 + second) * np.sin(3 * z))
    m.equations(f"lap(u) - {term}*u = f")
    m.at("z=0", u=0)
    m.at("z=1", u=float(np.sin(3.0)))
    s = m.solve(N)
    return np.abs(s.grid("u") - np.sin(3 * s.coordinate("z"))).max()


def call(fn, *a):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        no, v = refused(fn, *a)
    return no, any("cannot be judged" in str(x.message) for x in w), v


ref = collocation()
bad = []
for N in (32, 48, 64):
    for U0 in (0.0, 1e6, 1e8, 1e10):
        no, said, s = call(spectrum, U0, N)
        if not no and not said:
            err = max(np.abs(s - r).min() for r in ref) / abs(ref[0])
            if err > 1e-6:
                bad.append(f"compound N {N} U0 {U0:.0e} (eigenvalues {err:.0e} off)")
for N in (24, 48, 96, 128):
    for name, U, second in (("z", lambda z: z, 0.0), ("300 + z^2", lambda z: 300 + z ** 2, 2.0)):
        for term in ("dz(dz(U))", "lap(U)", "div(grad(U))"):
            no, said, e = call(solution, U, term, second, N)
            if no or said or e > 1e-9:
                bad.append(f"{term} of {name}, N {N}: {'refused' if no else 'warned' if said else f'error {e:.0e}'}")
check(not bad, f"{len(bad)} cases: " + ", ".join(bad))
passed("no unresolved piece accepted silently; three spellings of a second derivative accepted and right")
