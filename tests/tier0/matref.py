"""Dense matrices of a linear problem in one bounded coordinate, built from the equations written by hand,
NumPy and SciPy only (nothing of conatus): what the assembled matrices of a native model are compared with.

An unknown is a polynomial of degree below N on each piece of the axis, a term of an equation is an array
``A[part, j, column]``: coefficient of T_j of the polynomial that multiplies each column, for ``part`` 0 (L)
and 1 (M, what stands under a time derivative). A term keeps ``lam``, the number of derivatives along the
axis: the space C^(lam) where a product by a given function is cut.

Two uses:

* ``taus=True, K=N``: the discrete problem of the library, row by row. Products are cut at degree N in
  C^(lam) and each condition adds one polynomial T_(N-j) to an equation. With ``whole=True`` no product is
  cut: the equation holds up to polynomials T_n, n >= N, and the taus, that is on the first N coefficients
  T_n of the whole products (equations whose highest derivative has a varying coefficient);
* ``taus=False, K=2N``: the equations and the conditions alone, more rows than columns, solved by least
  squares. No tau, no choice: the residual says whether the solution is resolved."""
from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.special import eval_gegenbauer


def cut_product(a, K, lam):
    """Matrix (T coefficients to T coefficients) of v -> a v, cut at degree K in C^(lam) (T for lam = 0).
    ``a``: function on [-1, 1]. The weight of C^(lam) is that of T times (1 - x^2)^lam, a polynomial, so that
    the Chebyshev quadrature on 4K points is exact for it too."""
    n = np.arange(K)
    x, w = C.chebgauss(4 * K)
    w = w * (1 - x * x)**lam
    G = eval_gegenbauer(n[None, :], lam, x[:, None]) if lam else C.chebvander(x, K - 1)
    size = np.sqrt(w @ G**2)
    G = G / size
    cut = (G * w[:, None]).T @ (np.broadcast_to(a(x), x.shape)[:, None] * C.chebvander(x, K - 1))
    y, _ = C.chebgauss(K)                                    # C^(lam) back to T, exact below degree K
    back = eval_gegenbauer(n[None, :], lam, y[:, None]) if lam else C.chebvander(y, K - 1)
    return np.linalg.solve(C.chebvander(y, K - 1), back / size @ cut)


def coefficients(f, K):
    """T coefficients below degree K of a function on [-1, 1], by interpolation."""
    x, _ = C.chebgauss(K)
    return np.linalg.solve(C.chebvander(x, K - 1), np.broadcast_to(f(x), x.shape) + 0j)


class Term:
    __array_ufunc__ = None                                   # a NumPy number times a Term calls __rmul__

    def __init__(self, piece, A, lam=0):
        self.piece, self.A, self.lam = piece, A, lam

    def __add__(self, other):
        return Term(self.piece, self.A + other.A, max(self.lam, other.lam))

    def __rmul__(self, number):
        return Term(self.piece, number * self.A, self.lam)

    def __neg__(self):
        return -1.0 * self

    def __sub__(self, other):
        return self + -other

    def d(self, order=1):
        """Derivative along the axis."""
        A, half = self.A, (self.piece.b - self.piece.a) / 2
        for _ in range(order):
            D = C.chebder(np.eye(A.shape[1]), axis=0)
            A = np.einsum("ij,pjc->pic", np.vstack([D, 0 * D[:1]]), A) / half
        return Term(self.piece, A, self.lam + order)

    def times(self, a):
        """Product by the function ``a`` of the physical coordinate."""
        P = cut_product(lambda x: a(self.piece.physical(x)), self.A.shape[1], self.lam if self.piece.ref.cut else 0)
        return Term(self.piece, np.einsum("ij,pjc->pic", P, self.A), self.lam)

    def dt(self):
        assert not self.A[1].any()
        return Term(self.piece, np.stack([0 * self.A[0], self.A[0]]), self.lam)

    def at(self, z):
        """Value at the point z: one row (part, column)."""
        x = (2 * z - self.piece.a - self.piece.b) / (self.piece.b - self.piece.a)
        return np.einsum("j,pjc->pc", C.chebvander(np.array([x]), self.A.shape[1] - 1)[0], self.A)

    def integral(self, start=None):
        """Integral from ``start`` (the end a by default) to b: one row."""
        half = (self.piece.b - self.piece.a) / 2
        x = -1.0 if start is None else (start - self.piece.a) / half - 1
        V = C.chebvander(np.array([x, 1.0]), self.A.shape[1])
        return np.einsum("j,pjc->pc", (V[1] - V[0]) @ C.chebint(np.eye(self.A.shape[1]), axis=0) * half, self.A)


class Piece:
    """One interval [a, b] of the axis. ``piece(name)`` is the unknown, ``piece.tau(name, j, lam)`` a constant
    times the polynomial of degree N-j of C^(lam) in its usual scale (T for lam = 0), ``piece.constant(name)`` a
    constant (zero when the reference has no taus)."""

    def __init__(self, ref, index, a, b):
        self.ref, self.index, self.a, self.b = ref, index, a, b

    def physical(self, x):
        return self.a + (self.b - self.a) * (x + 1) / 2

    def zero(self):
        return Term(self, np.zeros((2, self.ref.K, self.ref.n), complex))

    def __call__(self, name):
        t = self.zero()
        for c, degree in enumerate(self.ref.degrees[name]):
            t.A[0, degree, self.ref.where[name, self.index] + c] = 1
        return t

    def tau(self, name, j, lam=0):
        t = self.zero()
        if self.ref.taus:
            degree = max(self.ref.N - j - self.ref.shift, 0)
            c = coefficients(lambda x: eval_gegenbauer(degree, lam, x), self.ref.K) if lam else np.eye(self.ref.K)[degree]
            t.A[0, :, self.ref.where[name, None]] = c
        return t

    def constant(self, name):
        return self.tau(name, self.ref.N)


class Reference:
    """``unknowns``: names; ``parity``: {name: 0 or 1} for those that are even or odd in the coordinate (a
    radius on [-R, R]); ``extra``: names of the taus. ``write(pieces)`` returns the equations, a list of
    (Term, function of the coordinate or None), and the rows of the conditions, (row, value). ``shift``: a
    fault planted on purpose, every tau so many degrees too low."""

    def __init__(self, write, unknowns, axis, N, extra=(), taus=False, parity=None, shift=0,
                 whole=False):
        self.N, self.taus, self.shift, self.cut = N, taus, shift, taus and not whole
        self.K = N if self.cut else 4 * N if taus else 2 * N        # whole: up to three coefficients multiplied
        kept = N if taus else self.K
        self.unknowns, self.where, self.degrees, n = list(unknowns), {}, {}, 0
        for name in unknowns:
            p = (parity or {}).get(name)
            self.degrees[name] = np.arange(N) if p is None else np.arange(int(p) % 2, N, 2)
            for i in range(len(axis) - 1):
                self.where[name, i] = n
                n += len(self.degrees[name])
        for name in extra if taus else ():
            self.where[name, None] = n
            n += 1
        self.n = n
        self.pieces = [Piece(self, i, a, b) for i, (a, b) in enumerate(zip(axis[:-1], axis[1:], strict=True))]
        equations, conditions = write(self.pieces)
        rows, data = [], []
        for term, f in equations:
            rows.append(term.A[:, :kept])
            data.append(0j * np.zeros(kept) if f is None else
                        coefficients(lambda x, f=f, p=term.piece: f(p.physical(x)), kept))
        for row, value in conditions:
            rows.append(row[:, None, :])
            data.append(np.array([value + 0j]))
        A = np.concatenate(rows, axis=1)
        self.L, self.M, self.F = A[0], A[1], np.concatenate(data)
        self.start = np.cumsum([0, *(a.shape[1] for a in rows)])[:-1]

    def row_size(self, A):
        """Largest entry of the equation, or condition, of each row: the rows of high degree of a product hold
        rounding only, and a scale of their own would make them count."""
        top = np.maximum.reduceat(np.abs(A).max(1), self.start)
        top[top == 0] = 1
        return np.repeat(top, np.diff([*self.start, len(A)]))

    def columns(self, name):
        """Columns of an unknown (piece after piece) or of a tau."""
        if name in self.unknowns:
            m = len(self.degrees[name])
            return np.concatenate([np.arange(m) + self.where[name, p.index] for p in self.pieces])
        return np.array([self.where[name, None]])

    def solve(self, s):
        """(solution of (L + s M) x = F, residual relative to F and the terms)."""
        A = self.L + s * self.M
        r = self.row_size(A)
        A, b = A / r[:, None], self.F / r
        c = np.abs(A).max(0)
        x = np.linalg.lstsq(A / c, b, rcond=1e-15)[0] / c
        size = max(np.max(np.abs(A) @ np.abs(x) + np.abs(b)), 1e-6)       # a mode without data: x is rounding
        return x, np.abs(A @ x - b).max() / size

    def values(self, x, name, z):
        """Values at the points z of the unknown ``name`` of the solution x."""
        z, out = np.asarray(z, float), np.zeros(np.shape(z), complex)
        m = len(self.degrees[name])
        for p in self.pieces:
            c = np.zeros(self.N, complex)
            c[self.degrees[name]] = x[self.where[name, p.index]:][:m]
            inside = (z >= p.a - 1e-12) & (z <= p.b + 1e-12)
            out[inside] = C.chebval((2 * z[inside] - p.a - p.b) / (p.b - p.a), c)
        return out

    def dip(self, w):
        """Smallest singular value of the equations at the rate w over the one at 1 % from it: near rounding
        when w is an eigenvalue of the equations with their conditions, about 1 otherwise."""
        def least(w):
            size = np.abs(self.L) + (1 + abs(w)) * np.abs(self.M)         # of the terms, before they cancel
            r = self.row_size(size)
            return np.linalg.svd((self.L + w * self.M) / r[:, None] / np.linalg.norm(size / r[:, None], axis=0),
                                 compute_uv=False)[-1]
        return least(w) / least(w + 1e-2 * (1 + abs(w)) * np.exp(0.7j))


def real_pair(A):
    """Matrix on (a, b) of the matrix A on a + i b, both parts of the result."""
    return np.block([[A.real, -A.imag], [A.imag, A.real]])


def outside(A, B):
    """For each row of A, the part (relative) that is not a combination of the rows of B. The size of a
    column is the same for both."""
    c = np.maximum(np.abs(A).max(0), np.abs(B).max(0))
    c[c == 0] = 1
    A, B = A / c, B / c
    A, B = (X / np.maximum(np.linalg.norm(X, axis=1), 1e-300)[:, None] for X in (A, B))
    _, sv, V = np.linalg.svd(B, full_matrices=False)
    V = V[sv > 1e-13 * sv[0]]
    return np.linalg.norm(A - (A @ V.conj().T) @ V, axis=1)


def scaled_solve(A, b):
    """Solution of A x = b (b: a vector or a matrix), rows and columns scaled, refined once."""
    one, b = b.ndim == 1, b.reshape(len(b), -1)
    r = np.abs(A).max(1)[:, None]
    A, b = A / r, b / r
    c = np.abs(A).max(0)
    A = A / c
    x = np.linalg.solve(A, b)
    x = (x + np.linalg.solve(A, b - A @ x)) / c[:, None]
    return x[:, 0] if one else x


def finite_rates(L, M):
    """Finite w with (L + w M) x = 0, the smallest first, by a shift: the infinite ones are at 0 in the
    spectrum of (L + s M)^-1 M."""
    s = 3.7 * np.exp(0.4j)
    e = np.linalg.eigvals(scaled_solve(L + s * M, M.astype(complex)))
    e = e[np.abs(e) > 1e-9 * np.abs(e).max()]
    w = s - 1 / e
    return w[np.argsort(np.abs(w))]
