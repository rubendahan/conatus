"""Reference for long linear runs that shares no code with the solver it checks.

Only the assembled matrices are read (``M dx/dt + L x = E x``, one block per wavenumber); the scheme
tables, the solve and the pressure are written here again. The unknowns are split in ``y`` (with a time
derivative) and ``q`` (pressure, taus). Rows without a time derivative, ``C y + D q = 0``, hold at all
times, and so do their time derivatives: ``q`` and ``dy/dt`` are functions of ``y`` alone."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sl
from scipy.sparse.csgraph import connected_components

G = 1 - 1 / np.sqrt(2)
AL, BE = (29 / 96, -3 / 40, 1 / 6), (37 / 160, 5 / 24, 1 / 6)
GA, ZE = (8 / 15, 5 / 12, 3 / 4), (0, -17 / 60, -5 / 12)

#: sum_j a_j/dt M x(n+1-j) + b_j L x(n+1-j) = sum_j c_j E x(n+1-j): Ascher, Ruuth and Wetton (1995),
#: Wang and Ruuth (2008).
MULTISTEP = {
    "SBDF1": ([1, -1], [1, 0], [0, 1]),
    "SBDF2": ([3 / 2, -2, 1 / 2], [1, 0, 0], [0, 2, -1]),
    "SBDF3": ([11 / 6, -3, 3 / 2, -1 / 3], [1, 0, 0, 0], [0, 3, -3, 1]),
    "SBDF4": ([25 / 12, -4, 3, -4 / 3, 1 / 4], [1, 0, 0, 0, 0], [0, 4, -6, 4, -1]),
    "CNAB1": ([1, -1], [1 / 2, 1 / 2], [0, 1]),
    "CNAB2": ([1, -1, 0], [1 / 2, 1 / 2, 0], [0, 3 / 2, -1 / 2]),
    "MCNAB2": ([1, -1, 0], [9 / 16, 3 / 8, 1 / 16], [0, 3 / 2, -1 / 2]),
    "CNLF2": ([1 / 2, 0, -1 / 2], [1 / 2, 0, 1 / 2], [0, 1, 0]),
}
#: M X_i = M X_0 + dt sum_j (A_ij E - H_ij L) X_j: Ascher, Ruuth and Spiteri (1997), sections 2.1, 2.6
#: and 2.8; Spalart, Moser and Rogers (1991), appendix; Crank-Nicolson with Heun.
STAGES = {
    "RK111": ([[0, 0], [1, 0]], [[0, 0], [0, 1]]),
    "RK222": ([[0, 0, 0], [G, 0, 0], [1 - 1 / (2 * G), 1 / (2 * G), 0]],
              [[0, 0, 0], [0, G, 0], [0, 1 - G, G]]),
    "RK443": ([[0] * 5, [1 / 2, 0, 0, 0, 0], [11 / 18, 1 / 18, 0, 0, 0], [5 / 6, -5 / 6, 1 / 2, 0, 0],
               [1 / 4, 7 / 4, 3 / 4, -7 / 4, 0]],
              [[0] * 5, [0, 1 / 2, 0, 0, 0], [0, 1 / 6, 1 / 2, 0, 0], [0, -1 / 2, 1 / 2, 1 / 2, 0],
               [0, 3 / 2, -3 / 2, 1 / 2, 1 / 2]]),
    "RKSMR": ([[sum(GA[m] * (m == j) + ZE[m] * (m == j + 1) for m in range(i)) for j in range(4)]
               for i in range(4)],
              [[sum(AL[m] * (m == j) + BE[m] * (m + 1 == j) for m in range(i)) for j in range(4)]
               for i in range(4)]),
    "RKGFY": ([[0, 0, 0], [1, 0, 0], [1 / 2, 1 / 2, 0]], [[0, 0, 0], [1 / 2, 1 / 2, 0], [1 / 2, 0, 1 / 2]]),
}
SCHEMES = (*MULTISTEP, *STAGES)
#: the schemes of the first steps
FIRST = {"SBDF2": ("SBDF1",), "SBDF3": ("SBDF1", "SBDF2"), "SBDF4": ("SBDF1", "SBDF2", "SBDF3"),
         "CNAB2": ("CNAB1",), "MCNAB2": ("CNAB1",), "CNLF2": ("CNAB1",)}


def longer(a):
    return np.asarray(a, np.clongdouble if np.iscomplexobj(a) else np.longdouble)


class Solve:
    """LU of the matrix with scaled rows and columns, three refinements in extended precision."""

    def __init__(self, K):
        self.K = longer(K)
        K = np.asarray(K, complex if np.iscomplexobj(K) else float)
        self.r = 1 / np.abs(K).max(1)
        self.c = 1 / np.abs(K * self.r[:, None]).max(0)
        self.lu = sl.lu_factor(K * self.r[:, None] * self.c)

    def __call__(self, B):
        x = 0 * B
        for _ in range(4):
            R = B - self.K @ x
            R = np.asarray(R, complex if np.iscomplexobj(R) else float)
            x = x + self.c[:, None] * sl.lu_solve(self.lu, self.r[:, None] * R)
        return x


def centre(scheme):
    """Time from the centre of the implicit part of a step to its end, over dt."""
    if scheme in STAGES:
        H = np.array(STAGES[scheme][1], float)
        return 1 - H[-1] @ H.sum(1)
    return sum(j * v for j, v in enumerate(MULTISTEP[scheme][1]))


@dataclass
class Block:
    """One block of the system: ``index`` places it in the state vector of the solver."""
    M: np.ndarray
    L: np.ndarray
    E: np.ndarray
    index: np.ndarray
    names: np.ndarray
    label: str
    y: np.ndarray = field(init=False)

    def __post_init__(self):
        self.y = np.abs(self.M).max(0) > 0
        rows = np.abs(self.M).max(1) > 0
        n, ny = len(self.M), int(self.y.sum())
        self.rows, self.X = rows, None
        if not ny:
            return
        C, D = self.L[~rows][:, self.y], self.L[~rows][:, ~self.y]
        size = np.maximum(np.abs(C).max(1, initial=0), np.abs(D).max(1, initial=0))[:, None]
        U, s = np.eye(len(D)), np.zeros(0)
        if D.size:
            U, s, _ = np.linalg.svd(D / size, full_matrices=True)
        rank = int((s > 1e-9).sum())
        U = U.conj().T / size.T
        A = self.L - self.E
        self.K = np.zeros((n, n), self.L.dtype)              # (dy/dt, q)
        self.B = np.zeros((n, ny), self.L.dtype)             # times y
        d, m = int(rows.sum()), n - int(rows.sum()) - rank   # m conditions on y alone
        self.K[:d, :ny], self.K[:d, ny:] = self.M[rows][:, self.y], A[rows][:, ~self.y]
        self.B[:d] = -A[rows][:, self.y]
        self.K[d:d + m, :ny] = U[rank:] @ C
        self.K[d + m:, ny:], self.B[d + m:] = U[:rank] @ D, -U[:rank] @ C
        self.solve, self.d, self.m = Solve(self.K), d, m
        W = self.solve(longer(self.B))
        self.F = np.asarray(W[:ny], self.B.dtype)            # dy/dt = F y
        self.X = longer(np.zeros((n, ny), self.L.dtype))     # y -> (y, q)
        self.X[self.y] = np.eye(ny)
        self.X[~self.y] = W[ny:]

    def project(self, y):
        """The state nearest to ``y`` (in the equations) that satisfies the conditions."""
        b = np.zeros((len(self.M), 1), np.result_type(self.B, y))
        b[:self.d, 0] = self.M[self.rows][:, self.y] @ y
        return np.asarray(self.solve(longer(b))[:len(y), 0], b.dtype)

    def full(self, y):
        return np.asarray(self.X @ y, np.result_type(self.B, y))

    def steps(self, scheme, dt):
        """Matrices on the history (y_n, y_n-1, ...), those of the first steps, then the scheme's: (new
        history, what the step determines of the other unknowns). The second is their mean over the step
        with the implicit weights, the only part that acts on y, whatever values are stored for them."""
        M, L, E, X = longer(self.M), longer(self.L), longer(self.E), self.X
        alg = ~self.rows

        def solve(a, b, R):
            R = R.copy()
            R[alg] = 0
            return Solve(a * M + b * L)(R)

        if scheme in STAGES:
            A, H = STAGES[scheme]
            x = [X]
            for i in range(1, len(A)):
                R = M @ X
                for j in range(i):
                    if H[i][j]:
                        R = R - dt * H[i][j] * (L @ x[j])
                    if A[i][j]:
                        R = R + dt * A[i][j] * (E @ x[j])
                x.append(solve(1.0, dt * H[i][i], R))
            mean = sum(w * v[~self.y] for w, v in zip(H[-1], x, strict=True))
            return [(np.asarray(x[-1][self.y], self.B.dtype), np.asarray(mean, self.B.dtype))]
        first = FIRST.get(scheme, ())
        depth, ny, out = len(MULTISTEP[scheme][0]) - 1, X.shape[1], []
        for name in (*first, scheme):
            a, b, c = MULTISTEP[name]
            T = np.zeros((depth * ny,) * 2, self.B.dtype)
            T[ny:, :-ny] = np.eye((depth - 1) * ny)
            Q = np.zeros((len(M) - ny, depth * ny), self.B.dtype)
            for j in range(1, len(a)):
                R = -(a[j] / dt) * (M @ X) - b[j] * (L @ X) + c[j] * (E @ X)
                x = solve(a[0] / dt, b[0], R)
                T[:ny, (j - 1) * ny:j * ny] = x[self.y]
                Q[:, (j - 1) * ny:j * ny] = b[0] * x[~self.y] + b[j] * X[~self.y]
            out.append((T, Q))
        return out

    def march(self, y, scheme, dt, marks):
        """(y, other unknowns) at the steps ``marks`` (increasing), by powers of the step. Pressure and taus
        at the time of y: the line through the means of the last two steps, each at the centre of its step.
        Coefficients without a time derivative of an unknown that has others with one (the mean and the
        slope of a streamfunction): those that the conditions give for y."""
        *first, (T, Q) = self.steps(scheme, dt)
        late, own = centre(scheme), np.isin(self.names, self.names[self.y])[~self.y]
        h, n, out = np.zeros(len(T), np.result_type(T, y)), 0, []
        h[:len(y)] = y
        P = {1: T}

        def go(h, n, end):
            while n < end:
                if n < len(first):
                    h, n = first[n][0] @ h, n + 1
                    continue
                m = 1
                while n % (10 * m) == 0 and n + 10 * m <= end:
                    m *= 10
                    if m not in P:
                        A = P[m // 10]
                        A2 = A @ A
                        A4 = A2 @ A2
                        P[m] = A4 @ A4 @ A2
                h, n = P[m] @ h, n + m
            return h, n

        for mark in marks:
            h, n = go(h, n, mark - 2)
            q0, h = Q @ h, T @ h
            q1, h, n = Q @ h, T @ h, mark
            now = h[:len(y)].copy()
            out.append((now, np.where(own, self.full(now)[~self.y], q1 + late * (q1 - q0))))
        return out

    def march_double(self, x, scheme, dt, marks):
        """The state at the steps ``marks``, one step after the other in double precision, each solve by LU
        with row exchanges (rows and columns scaled, no refinement): what that precision can give. Pressure
        and taus are those of the last solve, not carried to the end of the step."""
        M, L, E, dtype = self.M, self.L, self.E, self.K.dtype
        alg, lu, out, x = ~self.rows, {}, [], np.asarray(x).astype(dtype)

        def solve(a, b, R):
            if (a, b) not in lu:
                K = a * M + b * L
                r = 1 / np.abs(K).max(1)
                c = 1 / np.abs(K * r[:, None]).max(0)
                lu[a, b] = sl.lu_factor(K * r[:, None] * c), r, c
            f, r, c = lu[a, b]
            R[alg] = 0
            return c * sl.lu_solve(f, r * R, check_finite=False)

        first, h = FIRST.get(scheme, ()), [x]
        for n in range(marks[-1]):
            if scheme in STAGES:
                A, H = STAGES[scheme]
                X = [h[0]]
                for i in range(1, len(A)):
                    R = M @ h[0]
                    for j in range(i):
                        R = R - dt * H[i][j] * (L @ X[j]) + dt * A[i][j] * (E @ X[j])
                    X.append(solve(1.0, dt * H[i][i], R))
                h = [X[-1]]
            else:
                a, b, c = MULTISTEP[first[n] if n < len(first) else scheme]
                R = np.zeros_like(x)
                for j in range(1, len(a)):
                    R = R - (a[j] / dt) * (M @ h[j - 1]) - b[j] * (L @ h[j - 1]) + c[j] * (E @ h[j - 1])
                h = [solve(a[0] / dt, b[0], R), *h[:4]]
            if n + 1 in marks:
                out.append(h[0])
        return out

    def rates(self, unit):
        """Eigenvalues of dy/dt = F y on the states that satisfy the conditions, the slowest first.
        A positive one counts when inverse iteration on (M, L) finds it again."""
        J = self.K[self.d:self.d + self.m, :len(self.F)]
        if self.m:
            J = J / np.abs(J).max(1)[:, None]
            Z = np.linalg.qr(J.conj().T, mode="complete")[0][:, self.m:]
        else:
            Z = np.eye(len(self.F))
        w, V = np.linalg.eig(Z.conj().T @ self.F @ Z)
        o = np.argsort(-w.real)
        w, V = w[o], V[:, o]
        keep = np.ones(len(w), bool)
        for i in np.nonzero(w.real > 1e-6 * unit)[0]:
            w[i], keep[i] = self.confirm(w[i], self.full(Z @ V[:, i]))
        w, V = w[keep], V[:, keep]
        if len(w) and w[0].real < -1e-6 * unit:              # the slowest one, to more digits
            better, _ = self.confirm(w[0], self.full(Z @ V[:, 0]))
            if abs(better - w[0]) < 1e-2 * abs(w[0]):
                w[0] = better
        return w

    def confirm(self, w, v):
        A, s = self.L - self.E, w * (1 + 1e-7)
        lu, last = Solve(A + s * self.M), w
        v = (v / np.abs(v).max()).astype(complex)
        for _ in range(4):
            x = np.asarray(lu(longer((self.M @ v)[:, None])), complex)[:, 0]
            last, w = w, s - np.vdot(v, v) / np.vdot(v, x)
            v = x / np.abs(x).max()
        return w, abs(w - last) < 1e-4 * abs(w) and w.real > 0


def blocks(solver, explicit=None):
    """Connected blocks of the matrices of ``solver``. ``explicit``: solver of the same model with the
    explicit terms written on the left."""
    s = solver.system
    names = np.array([v.name for v in s.variables])[np.asarray(s.cols_obj)]
    out = []
    for slot in s.slots:
        i = np.arange(slot.offset, slot.offset + slot.size)
        M, L = slot.M.toarray(), slot.L.toarray()
        E = 0 * L if explicit is None else L - explicit.system.L.tocsr()[i][:, i].toarray()
        if np.iscomplexobj(L) and not (M.imag.any() or L.imag.any() or E.imag.any()):
            M, L, E = M.real, L.real, E.real
        n = len(i)
        P = (M != 0) | (L != 0) | (E != 0)
        graph = np.block([[np.zeros((n, n)), P], [P.T, np.zeros((n, n))]])
        k, lab = connected_components(graph, directed=False)
        parts = [(np.nonzero(lab[:n] == j)[0], np.nonzero(lab[n:] == j)[0]) for j in range(k)]
        if any(len(r) != len(c) for r, c in parts):
            parts = [(np.arange(n), np.arange(n))]
        for r, c in parts:
            pick = np.ix_(r, c)
            out.append(Block(M[pick], L[pick], E[pick], i[c], names[i[c]], slot.label))
    return out
