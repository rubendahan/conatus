"""Accuracy of the answer of a nearly singular direct solve.

The rank check of a direct solve (``plan.check``) asks whether a matrix is singular, from its
singular values. Two systems need a second question, how accurate the answer is:

* **refused although the answer is good.** On a rational map of a half line the singular values
  fall below rounding from N = 60: the coefficients of u'' vanish at infinity like (1 - y)^4, so
  the rows of the matrix are graded, and the combinations that carry the small singular values
  are not reached by data that decay. The answer is accurate to 1e-10;
* **accepted although the answer is noise.** u'' + e u = f with Neumann conditions and e = 1e-17 is
  regular, and its columns can be scaled to read so; its mean is <f>/e, the rounding of f over
  1e-17.

Both are settled by the forward error of the answer. The matrix and the data are known to eps
relative, componentwise; besides, the N values an equation's data are transformed from carry
independent errors of eps times their size, which their N coefficients share as n / sqrt(N):

    |dx| = eps |A^-1| (|A| |x| + |b|) + |A^-1 n| / sqrt(N),  n random in +- eps max|b| (fixed seed).

(The worst case over the signs of n overstates the second term a thousandfold on a graded matrix.)
"Known to eps, componentwise" is false of a matrix with variable coefficients: in dz(rho)/rho u the
rounding of dz(rho) is that of the largest rho, and 1/rho multiplies it (rho = exp(-34 z): entries
that should be 34 off by 1e11). That error is measured, not modelled: the group is assembled again
from coefficients whose sampled values are changed by eps relative (``at_rounding_distance``), and
|A^-1 (A' - A) x| is added (``coefficient_error``, which the curved time steppers use too).
It uses the data of the problem, and no unit of an unknown nor scale of an equation changes it.
It is the rounding error only: what the truncation at N leaves is not in it.
What the series of the data lose by stopping at N acts in the same way: a derivative and a division by small
values amplify it, and at N = 32 it is above rounding (exp(-34 z): 6e-3 stated, 1.3 true). So the final verdicts
(``judge_solve``, ``judge_coefficients``, ``judge_rates``) move the last coefficients of every series too.
A matrix singular to rounding has a meaningless inverse; it is recognized by its condition
number minimized over all row and column scalings, which is the spectral radius of |A^-1| |A|.
"""
# Provenance: findings 7E-3 (round 7) and U53RR-N4 (0.5.3);
# tests/discretize/test_gu53_near_singular.py, acceptance F1194 and F1195.
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any
from weakref import WeakKeyDictionary, WeakSet

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import linear_sum_assignment

from .._calls import Held, Record
from ..errors import CorrectnessWarning, DiscretizationError, OptionError, RankError, _warn_user
from ..ir import expr as E
from ..tolerances import ROUNDING_SAFETY
from .equation_scale import equilibration_factors

__all__ = ["SCALED_CONDITION_MAX", "FORWARD_ERROR_MAX", "FORWARD_ERROR_WARN", "scaled_condition",
           "weakly_determined", "weak_columns", "datum_scale", "judge_weak_level", "forward_error", "judge_answer"]

#: a matrix with a scaled condition above this is singular to rounding (1e14 eps = 2 %)
SCALED_CONDITION_MAX = 1e14
#: a group that the singular values call deficient is solved when its answer is this accurate
FORWARD_ERROR_MAX = 3e-6
#: an unknown whose level is held by a coefficient near rounding is warned above this error
FORWARD_ERROR_WARN = 1e-4
#: a coefficient of an unknown is weakly held when every equation contains it this many times
#: less than the other coefficients of the unknown (medians, after the rows are scaled)
WEAK_COLUMN = 1e10
#: power iterations for the spectral radius of a nonnegative matrix (an order of magnitude is enough)
POWER_STEPS = 60

#: draws of the rounding of the data, and their seed (the statement must not change between runs)
NOISE_DRAWS = 8
NOISE_SEED = 12345
#: assemblies of a judged group with its variable coefficients at rounding distance (one more costs what
#: the first did; the largest of two, x ROUNDING_SAFETY, was 4 to 40 times the error on closed forms)
COEFFICIENT_DRAWS = 2

#: relative error of an unknown, from the rounding of the variable coefficients alone, above which it is said
COEFFICIENT_ERROR_WARN = 1e-8
#: the same error above which the answer is refused. A direct solve: from here the answers were 4e-5 off and
#: more (rho = exp(-D z), D = 24 to 40, N = 32 to 128)
SOLVE_REFUSED = 3e-4
#: a run: its error grows with its length, which is not known when the solver is built, and short runs with this
#: figure were still right to a few per cent; every run that blew up was above
RUN_REFUSED = 1e-1
#: an eigenvalue, relative to the largest of those judged together: a rate is known to 1 % or it is not given
RATE_REFUSED = 1e-2
#: share of a series in its last coefficients above which what it loses by stopping there is told from rounding
TAIL_SEEN = 1e-14
#: an unknown smaller than this share of what the source of one equation alone gives it is zero to rounding
CANCELLED = 1e-12
#: eigenvalues judged together, those computed around them, and the largest matrix whose spectrum is computed whole
RATES, RATES_NEAR, RATES_DENSE = 3, 8, 300
#: when the left vectors of a judged eigenvalue are not among those computed: this many around it, then the
#: whole spectrum up to this size
RATES_WIDER, RATES_DENSE_LAST = 24, 2000
#: relative error of every coefficient at its worst point under which the eigenvalues are not judged: the error of a
#: rate can be larger than that of the coefficient, by a factor that this leaves room for (100 to the warning)
WELL_KNOWN = 1e-10
#: length of the run, in steps, over which a time-stepped plan is judged
JUDGED_STEPS = 1e4
#: the plans judged (kept here: a solver changes nothing in its plan)
_JUDGED: WeakSet = WeakSet()
#: plan -> the error that its user was told of
_SAID: WeakKeyDictionary = WeakKeyDictionary()

_EPS = float(np.finfo(float).eps)


def scaled_condition(A: np.ndarray) -> float:
    """Smallest condition number (max norm) of D_r A D_c over the positive diagonal D_r, D_c: the
    spectral radius of |A^-1| |A|; inf for a singular matrix."""
    dr, dc = equilibration_factors(A)
    B = dr[:, None] * A * dc[None, :]
    try:
        G = np.abs(np.linalg.inv(B)) @ np.abs(B)
    except np.linalg.LinAlgError:
        return float("inf")
    v, rho = np.ones(len(G)), float("inf")
    for _ in range(POWER_STEPS):
        w = G @ v
        rho = float(w.max(initial=0.0))
        if not np.isfinite(rho) or rho == 0.0:
            return float("inf")
        v = w / rho
    return rho


def weakly_determined(cs: np.ndarray, var: np.ndarray | None) -> np.ndarray:
    """The columns that their equations hold ``WEAK_COLUMN`` times less than the other columns of
    the same unknown: ``cs`` the column factors of a scaled matrix, ``var`` the unknown of each."""
    if var is None:
        return np.zeros(0, dtype=int)
    out = [np.nonzero((var == v) & (cs > WEAK_COLUMN * np.median(cs[var == v])))[0]
           for v in np.unique(var)]
    return np.concatenate(out) if out else np.zeros(0, dtype=int)


class Moved(list):
    """The matrices of :func:`at_rounding_distance`; ``lost``: the largest share of a series in its last
    coefficients (0 when it was not asked for). ``judged``: what a direct solve needs of them again at its
    next right-hand side (:func:`answer_error`)."""

    lost = 0.0
    judged: tuple | None = None


def at_rounding_distance(perturbed: Callable[[int, Held, list | None], Any], group: Any, reduced: bool, calls: Record,
                         tail: bool = False) -> Moved:
    """(L, M) of ``group`` assembled again, ``COEFFICIENT_DRAWS`` times: ``perturbed(seed, held, lost)`` is the
    plan with its variable coefficients at rounding distance. None when they cannot be evaluated so. The user functions
    are not called again: their values are those that the plan recorded (``calls``). ``tail``: every series is
    changed besides by what it loses in stopping at N (``Perturbation.stopped``)."""
    held = Held(calls)
    out, lost = Moved(), [0.0] if tail else None
    for seed in range(COEFFICIENT_DRAWS):
        try:
            with held.recording(), np.errstate(all="ignore"):
                gm = perturbed(seed, held, lost).matrices(group, reduced)
            out.append((gm.L, gm.M))
        except (DiscretizationError, OptionError):
            out.append(None)
    if lost is not None:
        out.lost = lost[0]
    return out


def coefficient_error(solve: Callable, A: Any, moved: Iterable[Any], x: np.ndarray) -> np.ndarray:
    """Error that the rounding of the variable coefficients leaves in the solution ``x`` of a system ``A``:
    ROUNDING_SAFETY x the largest |A^-1 (B - A) x| over the matrices ``moved`` (None: infinite), with
    ``solve(r)`` = A^-1 r."""
    held = np.zeros(len(x))
    for B in moved:
        held = np.maximum(held, np.inf if B is None else np.abs(solve((B - A) @ x)))
    return ROUNDING_SAFETY * held


def weak_columns(cs: np.ndarray, group: np.ndarray, var: np.ndarray, among: list[int],
                 ratio: float = WEAK_COLUMN) -> np.ndarray:
    """:func:`weakly_determined` in every group of a block-diagonal matrix: the columns whose factor is
    more than ``ratio`` times the median over the columns of the same group and unknown, for the
    unknowns ``among``."""
    at = np.nonzero(np.isin(var, among))[0]
    if not at.size or float(cs[at].max()) <= ratio * float(cs[at].min()):
        return np.zeros(0, dtype=int)
    at = at[np.lexsort((cs[at], var[at], group[at]))]
    new = np.append(True, (np.diff(group[at]) != 0) | (np.diff(var[at]) != 0))
    start = np.nonzero(new)[0]
    count = np.diff(np.append(start, at.size))
    middle = 0.5 * (cs[at[start + (count - 1) // 2]] + cs[at[start + count // 2]])
    return at[cs[at] > ratio * np.repeat(middle, count)]


def datum_scale(A: Any, dc: np.ndarray, weak: np.ndarray) -> np.ndarray:
    """Per row of the sparse matrix ``A``, the size of a datum that suits the unknowns' own scales ``dc``:
    max |A_ij| dc_j over the columns that are not ``weak``; 0 for a row without such a column. The factor
    of a weak column says nothing of the size of its unknown: in the gauge integ(p) = 0 of a gap l, only
    that row holds the mean of p, and a datum of the size its factor gives is a mean 1 / l^2 times the
    other coefficients of p, which depends on the unit of length."""
    strong = dc.copy()
    strong[weak] = 0.0
    return np.asarray((abs(A) @ sp.diags(strong)).max(axis=1).todense()).ravel()


# (why, fix) of a refusal caused by the rounding of the variable coefficients
LOST_COEFFICIENT = (
    "a derivative of given data is known to the rounding of their largest value only: lap(rho)/rho is lost "
    "where rho is small", "give the ratio itself as data, or fix the level with a gauge (integ(q) = 0)")


def judge_weak_level(where: str, key: Any, name: str, held: float, moved: float, lost: bool = False) -> str:
    """The verdict of a time stepper, on every geometry, on a coefficient of ``name`` that its
    equations hold ``held`` times less than the others, when rounding moves it by ``moved`` of the
    others: refused above ``FORWARD_ERROR_WARN`` (the level at which a direct solve warns of the same
    thing), a sentence for ``explain()`` above ``FORWARD_ERROR_MAX``, else "". ``lost``: most of it is the
    rounding of the variable coefficients."""
    if not moved <= FORWARD_ERROR_WARN:
        why, fix = LOST_COEFFICIENT if lost else (
            "a level that only a coefficient near rounding fixes, as in lap(q) - 1e-14*q = S with "
            "Neumann conditions, is the rounding of the data divided by that coefficient",
            "drop the small coefficient and fix the level with a gauge (integ(q) = 0)")
        raise RankError(
            f"[{where}] the IVP system a M + b L (a, b = {key}) is numerically singular: a coefficient of "
            f"{name} (usually its mean) is held {held:.0e} times less than its others, so rounding moves it "
            f"by about {moved:.0e} of them", why=why, fix=fix)
    return (f"[{where}] a coefficient of {name} (usually its mean) is held {held:.0e} times less than its "
            f"others: rounding moves it by about {moved:.0e} of them" if moved > FORWARD_ERROR_MAX else "")


def _names(gm: Any) -> np.ndarray:
    """The unknown of each column of a group; "" for a tau or a constant."""
    return np.array([c[0] if c[2] not in ("tau", "constant") else "" for c in gm.cols])


def _places(gm: Any) -> dict:
    """{unknown: its columns} of a group, kept with its matrices: read again at every solve."""
    kept = gm.__dict__.get("_places")
    if kept is None:
        names = _names(gm)
        kept = gm.__dict__["_places"] = {n: np.nonzero(names == n)[0] for n in sorted(set(names.tolist()) - {""})}
    return kept


class LargestAnswer:
    """For each unknown of a direct solve, the group in which it is largest, and the solution there: the group that
    is judged for this unknown."""

    def __init__(self) -> None:
        self.held: dict = {}                # unknown -> (size, group, matrices, solution)

    def see(self, group: Any, gm: Any, x: np.ndarray) -> None:
        """Keep the solution ``x`` of this group for the unknowns that are larger here than in the groups seen before."""
        size_of = np.abs(x)
        for n, at in _places(gm).items():
            size = float(size_of[at].max())
            if size > self.held.get(n, (0.0,))[0]:
                self.held[n] = (size, group, gm, x)

    def groups(self) -> list:
        """(group, matrices, solution, unknowns) of each group that is judged."""
        out: dict = {}
        for n in sorted(self.held):
            _, group, gm, x = self.held[n]
            out.setdefault(id(gm), (group, gm, x, []))[3].append(n)
        return list(out.values())


class _System:
    """LU of a scaled square matrix: ``solve`` (A^-1 r) and ``adjoint`` (A^-H r); a RuntimeError when it is singular."""

    def __init__(self, A: Any) -> None:
        self.A = A.tocsr()
        self.dr, self.dc = equilibration_factors(self.A)
        self.lu = spla.splu((sp.diags(self.dr) @ self.A @ sp.diags(self.dc)).tocsc())

    def _apply(self, before: np.ndarray, r: np.ndarray, after: np.ndarray, trans: str) -> np.ndarray:
        shape = (-1,) + (1,) * (np.ndim(r) - 1)
        r = before.reshape(shape) * r
        if np.iscomplexobj(r) and self.A.dtype.kind != "c":
            x = self.lu.solve(r.real, trans) + 1j * self.lu.solve(r.imag, trans)
        else:
            x = self.lu.solve(r.astype(self.A.dtype), trans)
        return after.reshape(shape) * x

    def solve(self, r: np.ndarray) -> np.ndarray:
        return self._apply(self.dr, r, self.dc, "N")

    def adjoint(self, r: np.ndarray) -> np.ndarray:
        return self._apply(self.dc, r, self.dr, "H")

    def random(self, equation: np.ndarray) -> np.ndarray:
        """The solutions of random right-hand sides (fixed seed) of the size of the rows, one for each equation, zero in
        the others (``equation``: that of each row). A side in every equation at once would hide an unknown
        driven by the others only."""
        r = np.random.default_rng(NOISE_SEED).standard_normal(len(equation)) / self.dr
        return self.solve(r[:, None] * (equation[:, None] == np.unique(equation)))


def _equation(gm: Any) -> np.ndarray:
    """The equation of each row of a group."""
    return np.array([r[0] for r in gm.rows], dtype=int)


def _shares(system: _System, change: list, x: np.ndarray, places: Mapping[str, np.ndarray],
            equation: np.ndarray | None = None) -> dict:
    """{unknown: the error that the changes ``change`` of the matrix (None: unknown) leave in the solution ``x``,
    x ROUNDING_SAFETY, over the size of the unknown}; the largest over the columns of ``x``. ``equation`` (that of each
    row, for one column): the solution is the sum of those that the source of each equation gives alone. An
    unknown smaller than ``CANCELLED`` times the largest of these parts is zero, known to rounding: its error
    is then taken over the size of that part."""
    x = x.reshape(len(x), -1)
    dx = np.zeros(x.shape)
    for d in change:
        dx = np.maximum(dx, np.inf if d is None else np.abs(system.solve(d @ x)))
    parts = np.zeros((len(x), 1)) if equation is None else np.abs(
        system.solve((system.A @ x) * (equation[:, None] == np.unique(equation))))
    out = {}
    for n, at in places.items():
        size, off, most = np.abs(x[at]).max(axis=0), ROUNDING_SAFETY * dx[at].max(axis=0), parts[at].max()
        size = np.where(size > CANCELLED * most, size, most)
        out[n] = max(float(o / s) if s > 0 and np.isfinite(o) else 0.0 if o == 0 else np.inf
                     for o, s in zip(off, size, strict=True))
    return out


def answer_error(gm: Any, moved: Moved, x: np.ndarray) -> dict:
    """:func:`_shares` of the answer ``x`` of a group. The factorization is kept in ``moved``. A RuntimeError when
    the matrix is singular."""
    if moved.judged is None:
        moved.judged = _System(gm.L), [m and (m[0] - gm.L).tocsr() for m in moved]
    return _shares(*moved.judged, x, _places(gm), _equation(gm))


def _pairs(system: _System, M: Any, near: int) -> tuple | None:
    """(w, X, Y, of, held, sure): the ``near`` largest eigenvalues w of A^-1 M (0: all of them), with A the matrix of ``system``, their
    right vectors X, and left vectors Y, Y[:, of] being those of the same eigenvalues; ``held``: those whose left vector was found; ``sure``: those of
    them whose two vectors are not orthogonal in M, to rounding (a doubt, or an eigenvalue that any change moves). The
    two sides are computed apart, and of values at the same distance each may find others: their vectors, put together,
    gave an error of 9 for eigenvalues that moved by 4e-13. None when they cannot be had."""
    n = M.shape[0]
    try:
        if not near:
            w, Y, X = sla.eig(system.solve(M.toarray()), left=True)
            return w, X, system.adjoint(Y), np.arange(w.size), np.ones(w.size, bool), np.ones(w.size, bool)

        def real(f):
            return f if system.A.dtype.kind == "c" or M.dtype.kind == "c" else lambda v: f(v).real
        start, H = np.random.default_rng(NOISE_SEED).standard_normal(n), M.conj().T.tocsr()
        kind = np.result_type(system.A.dtype, M.dtype, float)
        w, X = spla.eigs(spla.LinearOperator((n, n), real(lambda v: system.solve(M @ np.ravel(v))), dtype=kind),
                         near, v0=start)
        z, Y = spla.eigs(spla.LinearOperator((n, n), real(lambda v: system.adjoint(H @ np.ravel(v))), dtype=kind),
                         near, v0=start)
        if z.size < w.size:                 # some left vectors are missing, not known which: none is matched
            none = np.zeros(w.size, bool)
            return w, X, Y, np.zeros(w.size, int), none, none
        apart = np.abs(w[:, None] - z.conj())
        of = linear_sum_assignment(apart)[1]
    except (np.linalg.LinAlgError, ValueError, spla.ArpackError):
        return None
    Z, MX = Y[:, of], M @ X
    held = apart[np.arange(w.size), of] <= 1e-6 * np.abs(w)
    angle = np.abs(np.sum(Z.conj() * MX, axis=0))
    return w, X, Y, of, held, held & (angle > 1e-8 * np.linalg.norm(Z, axis=0) * np.linalg.norm(MX, axis=0))


def _largest_move(M: Any, moved: Iterable[Any], s: np.ndarray, X: np.ndarray, Y: np.ndarray, judged: np.ndarray,
                  held: np.ndarray | None) -> tuple | None:
    """:func:`rates_error` from the vectors. ``held``: X and Y correspond, and those of the judged eigenvalues are used,
    where a left vector was found; None: they may not, and all of them are used together."""
    size = float(np.max(np.abs(s[judged])))
    same = np.abs(s[:, None] - s[judged]) <= 1e-6 * size        # (every value, a judged one)
    if held is not None:
        keep = np.nonzero(same.any(axis=1) & held)[0]
        s, X, Y, same = s[keep], X[:, keep], Y[:, keep], same[keep]
    X, Y = X / np.linalg.norm(X, axis=0), Y / np.linalg.norm(Y, axis=0)
    off = np.zeros(same.shape[1])
    try:
        G = np.linalg.pinv(Y.conj().T @ (M @ X), rcond=1e-15)
        for d in moved:
            if d is None:
                return np.inf, size, complex(s[np.nonzero(same[:, 0])[0][0]])
            E = np.abs(G @ (Y.conj().T @ (d[0] @ X + d[1] @ (X * s))))
            off = np.maximum(off, [max(E[np.ix_(a, a)].sum(axis=1)) for a in same.T])
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(off)):
        return None
    worst = int(np.argmax(off))
    return ROUNDING_SAFETY * float(off[worst]), size, complex(s[np.nonzero(same[:, worst])[0][0]])


def rates_error(system: _System, M: Any, moved: Iterable[Any], shift: complex, wanted: Any = None) -> tuple | None:
    """(largest error, largest size, value) of a few eigenvalues s of (L + s M) x = 0 when the coefficients move, the
    first of them given: ``system`` is L + ``shift`` M, ``moved`` the pairs (L', M') less (L, M). ``wanted``: the
    eigenvalues judged (those found among the ones nearest to ``shift``); None: the ``RATES`` nearest with the
    largest real part. To first order, ds = -y^H (dL + s dM) x / y^H M x, with all the vectors at once: a
    repeated eigenvalue has no vectors of its own. None when the eigenvectors cannot be had.

    Above ``RATES_DENSE`` unknowns, matched vectors that give an error too small to be said are believed. Otherwise
    the vectors of the ``RATES_NEAR`` values are also taken all together, and the larger error is returned: with a strong
    drift a single pair said 0.7 % where the coefficient had moved the eigenvalue by 19 %.

    Nearly defective eigenvalues are not covered: for four values 8e-12 apart, coupled by 10, in a matrix of 700 rows,
    the matched vectors said 1.3e-10 and all of them together 7e-7, where the eigenvalue moved by 4.2e-5. The rounding
    of the matrix itself moves such a value as much."""
    n, first, found = M.shape[0], None, None
    for near in (0,) if n <= RATES_DENSE else (RATES_NEAR, RATES_WIDER, 0) if n <= RATES_DENSE_LAST else (RATES_NEAR, RATES_WIDER):
        pairs = _pairs(system, M, near)
        if pairs is None:
            if first is None:
                return None
            continue
        w, X, Y, of, held, sure = pairs
        ok = np.isfinite(w) & (np.abs(w) > 1e-13 * np.max(np.abs(w), initial=0.0))
        w, X, of, held, sure = w[ok], X[:, ok], of[ok], held[ok], sure[ok]
        if not w.size:
            break
        s = shift - 1 / w
        if wanted is None:
            nearest = np.argsort(np.abs(s - shift), kind="stable")[:RATES_NEAR]
            judged = nearest[np.argsort(-s[nearest].real, kind="stable")[:RATES]]
        else:
            reach = 1e-3 * max(np.abs(wanted))
            judged = np.unique([i for v in wanted if abs(s[i := int(np.argmin(np.abs(s - v)))] - v) <= reach]).astype(int)
        if not judged.size:
            break
        if first is None:
            first = s, X, Y, judged
        if held[judged].all():
            found = s, X, Y[:, of], judged, held
            if sure[judged].all():
                break
    if first is None:
        return None
    moved = list(moved)
    one = _largest_move(M, moved, *found) if found else None
    if n <= RATES_DENSE or (one and one[0] <= COEFFICIENT_ERROR_WARN * one[1]):
        return one
    together = _largest_move(M, moved, *first, None)
    return max((f for f in (one, together) if f), key=lambda f: f[0] / f[1] if f[1] > 0 else 0.0, default=None)


def _figure(x: float) -> str:
    """``x`` with one digit, rounded up: the figure said is not below the one measured."""
    if not np.isfinite(x):
        return "all"
    ten = 10.0 ** np.floor(np.log10(x))
    return f"{np.ceil(x / ten * (1 - 1e-6)) * ten:.0e}"


#: what the figures of a message are, what to write instead, and why
_NOT_IN_IT = ("This is an estimate, not a bound, of the rounding of the coefficients and of what their series lose "
              "by stopping at this N. The error of a solution that is not resolved is not in it: on a grid too coarse for the "
              "solution that error can be the larger one, so compare with more modes")
_REMEDY = ("in a box write dz(log(rho)) for dz(rho)/rho; in any geometry, give the ratio itself as data (m.given)")
_CAUSE = ("The derivatives of given data are known to the rounding of their largest value, and a division amplifies it "
          "where the data are small (density ratios above about 1e9 in a box, 1e4 in a curved geometry)")
_CAUSE_CUT = ("The series of a given coefficient is cut at N, and a derivative or a division amplifies what is left out, as it "
              "does the rounding")


def _source(draws: Any) -> str:
    """What moves an answer: rounding alone when every series reaches it at N, the cut as well otherwise."""
    return "the rounding of a coefficient" + (", or its series cut at this N," if getattr(draws, "lost", 0.0) > TAIL_SEEN else "")


def _said(plan: Any, worst: Any, mapped: bool) -> str:
    """The terms that hold the coefficient ``worst``, and where it is known worst."""
    terms = [str(t) for eq in plan.problem.equations for t in (eq.lhs.args if isinstance(eq.lhs, E.Add) else (eq.lhs,))
             if any(n == worst for n in t.walk())]
    place = getattr(plan, "_worst_known", None)
    return (f": {' and '.join(terms) or worst}{place(worst) if place else ''}. {_NOT_IN_IT}"
            + (", and on a mapped domain it can be ten times too small or more" if mapped else ""))


def _verdict(plan: Any, said: str, worst: Callable, refused: bool) -> None:
    """Refuse, or warn, with the coefficient that moves the answer most (``worst(f)``: its share)."""
    f = max(plan._coefficients(), key=lambda c: (worst(c), str(c)))
    cut = said.startswith("the rounding of a coefficient, or")
    cause, remedy = (_CAUSE_CUT, "raise N; " + _REMEDY) if cut else (_CAUSE, _REMEDY)
    said += _said(plan, f, hasattr(plan, "_assemble_operator"))
    if refused:
        raise RankError(said, why=cause, fix=remedy)
    _warn_user(f"{said}. {cause}. {remedy[0].upper()}{remedy[1:]}", CorrectnessWarning)


def judge_solve(plan: Any, reduced: bool, seen: LargestAnswer) -> None:
    """Refuse the answer of a direct solve when the rounding of the variable coefficients, or what their series lose
    by stopping at N, moves an unknown by ``SOLVE_REFUSED`` of its size; warn above ``COEFFICIENT_ERROR_WARN``.
    Judged at every solve, for each unknown in the group where it is largest. Nothing is assembled
    without variable coefficients.

    A regular matrix is judged too: in dz(rho)/rho u the entries are wrong by eps max(rho) / rho, and no
    singular value shows it."""
    error, at, cut = 0.0, None, None
    for group, gm, x, unknowns in seen.groups():
        draws = plan._at_rounding_distance(group, reduced, tail=True)
        if not draws:
            return
        try:
            found = answer_error(gm, draws, x)
        except RuntimeError:                # singular: the checks of the rank speak
            continue
        n = max(unknowns, key=lambda k: found[k])
        if found[n] > error:
            error, at, cut = found[n], (n, group, gm, x), draws
    if at is None or error <= COEFFICIENT_ERROR_WARN:
        return
    unknown, group, gm, x = at

    def worst(f):
        return answer_error(gm, plan._at_rounding_distance(group, reduced, f, tail=True), x)[unknown]
    _verdict(plan, f"{_source(cut)} moves {unknown} by about {_figure(error)} of its size", worst,
             error >= SOLVE_REFUSED)


def _less(moved: Iterable[Any], gm: Any) -> list:
    return [m and (m[0] - gm.L, m[1] - gm.M) for m in moved]


def judge_coefficients(plan: Any, reduced: bool, rate: float = 0.0) -> None:
    """The same for a time stepper, on the first group with an unknown, for the system rate M + L,
    ``rate`` = 1 / (JUDGED_STEPS dt): the share of an unknown for random right-hand sides, one per equation (fixed
    seed), and the error of the growth rates, both refused above ``RUN_REFUSED``. A plan is warned about once; a warning
    turned into an error, and a refusal, come at every call."""
    if plan in _JUDGED:
        return
    _JUDGED.add(plan)
    group = next((g for g in plan.groups if np.any(_names(plan.matrices(g, reduced)) != "")), None)
    if group is None:
        return
    gm = plan.matrices(group, reduced)
    draws = plan._at_rounding_distance(group, reduced, tail=True)
    if not draws:
        return
    try:
        system = _System(rate * gm.M + gm.L)
    except RuntimeError:                # singular: the checks of the rank speak
        return
    x = system.random(_equation(gm))

    def largest(matrices):
        """(relative error, name) of the unknown that the coefficients move most."""
        change = [m and rate * m[1] + m[0] for m in _less(matrices, gm)]
        return max((e, n) for n, e in _shares(system, change, x, _places(gm)).items())
    error, unknown = largest(draws)
    if error <= COEFFICIENT_ERROR_WARN:
        return
    if getattr(draws, "lost", 0.0) > TAIL_SEEN:         # what the series lose acts on the rates below
        error, unknown = largest(plan._at_rounding_distance(group, reduced))
    found = rates_error(system, gm.M.tocsr(), _less(draws, gm), rate)
    off, size = found[:2] if found else (0.0, 0.0)
    share = off / size if size > 0 else 0.0
    if max(error, share) <= COEFFICIENT_ERROR_WARN:
        return
    much = f"{_figure(error)} of its size" if np.isfinite(error) else "all its size"
    said = f"{_source(draws)} moves {unknown} by about {much} over a run of {JUDGED_STEPS:.0e} steps"
    if off > 0:
        said += (f", and the growth rates by about {_figure(off)} per unit of time (after a time t, that times t of "
                 "the solution)")

    def worst(f):
        moved = plan._at_rounding_distance(group, reduced, f, tail=True)
        rates = rates_error(system, gm.M.tocsr(), _less(moved, gm), rate) if share > error else None
        return rates[0] if rates else largest(moved)[0]
    try:
        _verdict(plan, said, worst, max(error, share) >= RUN_REFUSED)
    except (CorrectnessWarning, RankError):
        _JUDGED.discard(plan)
        raise
    _SAID[plan] = error


def coefficient_error_said(plan: Any) -> float:
    """The relative error of which :func:`judge_coefficients` has warned for ``plan``, 0 if it has not."""
    return _SAID.get(plan, 0.0)


def judge_rates(plan: Any, group: Any, gm: Any, values: Any = None, own: float = 0.0) -> str:
    """The same for the eigenvalues ``values`` of a group, the first of them given (None: the ones nearest to
    zero, for a pencil judged before it is used): refused when one is moved by ``RATE_REFUSED`` of the largest of them.
    ``own``: the error of the first one that its residual allows, said instead when it is larger. The sentence
    for the log."""
    if not hasattr(plan, "_at_rounding_distance") or gm.L.shape[0] == 0:
        return ""
    reduced = bool(getattr(gm, "reduced", False))
    if hasattr(plan, "_known_to"):              # ordinary coefficients: seen on their values, without other matrices
        known = [plan._known_to(f, 0.0) for f in plan._coefficients()]
        if all(k is not None and k[0] <= WELL_KNOWN for k in known):
            return ""
    draws = plan._at_rounding_distance(group, reduced, tail=True)
    if not draws:
        return ""
    shift = 0.0
    if values is not None:
        values = np.asarray(values)[np.isfinite(values)][:RATES]
        size = float(np.max(np.abs(values), initial=0.0))
        if not size > 0:
            return ""
        shift = complex(values[0]) + 1e-3 * size
        shift = shift.real if abs(shift.imag) <= 1e-12 * size else shift
    M = gm.M.tocsr()
    try:
        system = _System(gm.L + shift * M)
    except RuntimeError:
        return "rounding of the coefficients: not measured (singular pencil at the eigenvalue reported first)"
    found = rates_error(system, M, _less(draws, gm), shift, values)
    if found is None:
        return "rounding of the coefficients: not measured (no eigenvectors)"
    off, size, value = found
    share = off / size if size > 0 else 0.0
    line = f"rounding of the coefficients: moves the eigenvalues by about {off:.1e}, {share:.1e} of the largest judged"
    if share <= COEFFICIENT_ERROR_WARN:
        return line

    def worst(f):
        moved = _less(plan._at_rounding_distance(group, reduced, f, tail=True), gm)
        rates = rates_error(system, M, moved, shift, values)
        return rates[0] if rates else 0.0
    value = value.real if abs(value.imag) <= 1e-12 * size else value
    _verdict(plan, f"{_source(draws)} moves the eigenvalue {value:.6g} by about {_figure(max(off, own))}, "
             f"{_figure(max(off, own) / size)} of the size of the largest one judged", worst, share >= RATE_REFUSED)
    return line


def forward_error(gm: Any, x: np.ndarray, b: np.ndarray, data: np.ndarray, moved: Iterable[Any] = ()) -> dict:
    """Per unknown (taus and constants left out) the largest forward error of the solution ``x`` of
    the group ``gm`` (module docstring). ``data``: per equation, its largest datum over all groups,
    whose rounding every group receives. ``moved``: as in ``coefficient_error``."""
    A = gm.L.toarray()
    dr, dc = equilibration_factors(A)
    eq = np.array([r[0] for r in gm.rows], dtype=int)
    try:
        inv = np.linalg.inv(dr[:, None] * A * dc[None, :])
    except np.linalg.LinAlgError:
        inv = np.full(A.shape, np.inf)
    own = np.abs(inv) @ (dr * (np.abs(A) @ np.abs(x) + np.abs(b)))
    sign = np.random.default_rng(NOISE_SEED).uniform(-1.0, 1.0, (len(eq), NOISE_DRAWS))
    values = np.sqrt(np.bincount(eq))[eq]           # coefficients of each equation in the group
    spread = np.abs(inv @ ((dr * data[eq] / values)[:, None] * sign)).max(axis=1, initial=0.0)
    dx = _EPS * dc * (own + spread) + coefficient_error(lambda r: dc * (inv @ (dr * r)), gm.L, moved, x)
    out: dict = {}
    for j, c in enumerate(gm.cols):
        if c[2] not in ("tau", "constant"):
            out[c[0]] = max(out.get(c[0], 0.0), float(dx[j]))
    return out


def judge_answer(judged: Mapping[str, Any], errors: Mapping[str, dict], coeffs: Mapping[str, np.ndarray],
                 refuse: Callable) -> str:
    """The verdict on the groups the rank check left open, after the solve: the line for
    ``explain()``. ``judged``: label -> the refused rank report (``refuse``d when the forward error
    is above ``FORWARD_ERROR_MAX`` of an unknown) or the set of weakly held unknowns of a full-rank
    group (warned above ``FORWARD_ERROR_WARN``)."""
    size = {n: float(np.abs(np.asarray(c)).max(initial=0.0)) for n, c in coeffs.items()}
    lines, worst = [], {}
    for label, what in judged.items():
        rel = {n: e / size[n] if size[n] > 0 else 0.0 for n, e in errors.get(label, {}).items()}
        if not isinstance(what, frozenset):
            if not rel or not all(e <= FORWARD_ERROR_MAX for e in rel.values()):
                refuse(what)
            lines.append(f"[{label}] has small singular values ({what.numerical}), not reached by these "
                         "data: rounding error about " + _listed(rel) + ". The error of a "
                         "truncation at this N is not in it")
        else:
            for n in what & rel.keys():
                if not rel[n] <= FORWARD_ERROR_WARN:
                    worst[n] = max(rel[n], worst.get(n, 0.0))
    if worst:
        text = (f"close to singular: the level of {', '.join(sorted(worst))} is held only by a "
                "coefficient near rounding, and the rounding of the data moves the answer by about "
                f"{_listed(worst)} (a pure Neumann problem, or a pressure level). The answer is not "
                "determined to better than that: drop the coefficient and fix the level with a gauge "
                "(integ(u) = 0)")
        _warn_user("nearly singular system, " + text, CorrectnessWarning)
        lines.append(text)
    return "\n  ".join("conditioning check: " + t for t in lines)


def _listed(rel: Mapping[str, float]) -> str:
    return ", ".join(f"{e:.1e} of {n}" for n, e in sorted(rel.items()))
