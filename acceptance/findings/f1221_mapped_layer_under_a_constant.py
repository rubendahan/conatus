"""F1221 (sibling of F1220): on a mapped domain c = U0 + tanh((z - 1/2) / 0.05) is refused at Nz = 24 and 48
when U0 = 0 and was accepted silently from U0 = 1e6: the tail was relative to the largest coefficient,
constant included. The solution of lap(u) - c u + U0 u = 1 (U0 cancels) is compared with a Fourier x
Chebyshev collocation on the mapped grid (NumPy only).
Contract: at every U0 the call is refused, or warned ("cannot be judged"), or right. Control: a coefficient
linear in z is accepted at every U0 and right."""
from _acceptance import check, passed, refused, start
start(1221, "a large constant does not hide an unresolved coefficient on a mapped domain")
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import conatus as cn  # noqa: E402

M, K = 16, 96


def layer(x, z):
    return np.tanh((z - 0.5) / 0.05) + 0 * x


def linear(x, z):
    return 1 + 0.5 * np.sin(x) * z


def oracle(c):
    """u on the (x, q) grid, z = b(x) + (q + 1) / 2 (1 - b), b = 0.1 cos x."""
    q = np.cos(np.pi * np.arange(K + 1) / K)
    w = np.r_[2.0, np.ones(K - 1), 2.0] * (-1.0) ** np.arange(K + 1)
    Dq = np.outer(w, 1 / w) / (q[:, None] - q + np.eye(K + 1))
    Dq -= np.diag(Dq.sum(1))
    k = np.arange(1, M)
    row = np.r_[0.0, 0.5 * (-1.0) ** k / np.tan(k * np.pi / M)]
    x = 2 * np.pi * np.arange(M) / M
    Dx = np.array([[row[(i - j) % M] for j in range(M)] for i in range(M)])
    X, Q = np.meshgrid(x, q, indexing="ij")
    b = 0.1 * np.cos(X)
    Z = b + (Q + 1) / 2 * (1 - b)
    dq = np.kron(np.eye(M), Dq)
    dz = (2 / (1 - b)).ravel()[:, None] * dq
    dx = np.kron(Dx, np.eye(K + 1)) - ((Q - 1) * 0.1 * np.sin(X) / (1 - b)).ravel()[:, None] * dq
    A = dx @ dx + dz @ dz - np.diag(c(X, Z).ravel())
    f = np.ones(A.shape[0])
    wall = (np.abs(Q) == 1).ravel()
    A[wall] = 0
    A[wall, wall] = 1
    f[wall] = 0
    return np.linalg.solve(A, f).reshape(M, K + 1), q


def at(u, q, xs, zs):
    """The collocation solution at (xs, zs): trigonometric in x, barycentric in q."""
    w = (-1.0) ** np.arange(K + 1)
    w[[0, -1]] *= 0.5
    uh = np.fft.fft(u, axis=0) / M
    k = np.fft.fftfreq(M, 1 / M)
    out = []
    for a, z in zip(xs.ravel(), zs.ravel(), strict=True):
        b = 0.1 * np.cos(a)
        d = 2 * (z - b) / (1 - b) - 1 - q
        e = np.exp(1j * k * a)
        e[M // 2] = np.cos(M // 2 * a)
        col = (e @ uh).real
        i = np.argmin(np.abs(d))
        out.append(col[i] if abs(d[i]) < 1e-13 else (w / d) @ col / np.sum(w / d))
    return np.array(out).reshape(xs.shape)


def solve(c, U0, Nz):
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(bottom=lambda x: 0.1 * np.cos(x), top=1.0)), B=U0)
    m.scalar("u")
    m.given("c", lambda x, z: U0 + c(x, z))
    m.given("f", lambda x, z: 1.0 + 0 * x * z)
    m.equations("lap(u) - c*u + B*u = f")
    m.at("bottom", u=0)
    m.at("top", u=0)
    return m.solve((32, Nz))


def outcome(c, U0, Nz, ref):
    """(refused, warned, relative error or None)"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        no, s = refused(solve, c, U0, Nz)
    if no:
        return True, False, None
    x, z = np.broadcast_arrays(np.asarray(s.coordinate("x")), np.asarray(s.coordinate("z")))
    e = np.abs(np.asarray(s.grid("u")) - at(*ref, x, z)).max() / np.abs(ref[0]).max()
    return False, any("cannot be judged" in str(v.message) for v in w), e


ref_layer, ref_linear = oracle(layer), oracle(linear)
bad = []
for Nz in (24, 48):
    check(outcome(layer, 0.0, Nz, ref_layer)[0], f"Nz = {Nz}: the unresolved layer is accepted at U0 = 0")
    for U0 in (1e2, 1e4, 1e6, 1e8, 1e10):
        no, said, e = outcome(layer, U0, Nz, ref_layer)
        if not no and not said:
            bad.append(f"Nz {Nz} U0 {U0:.0e} (error {e:.0e})")
worst = 0.0
for U0 in (0.0, 1e2, 1e4, 1e6, 1e8):
    no, said, e = outcome(linear, U0, 24, ref_linear)
    check(not no, f"control: 1 + sin(x) z / 2 refused at U0 = {U0:.0e}")
    check(e < 1e-9 + 1e-12 * U0, f"control: error {e:.1e} at U0 = {U0:.0e}")
    check(not said or U0 > 1e6, f"control: warned at U0 = {U0:.0e}")
    worst = max(worst, e)
check(not bad, f"{len(bad)} unresolved coefficients accepted silently: " + ", ".join(bad))
passed(f"the layer is refused or warned at every U0; the linear coefficient is right to {worst:.0e}")
