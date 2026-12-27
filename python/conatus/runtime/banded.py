"""Bordered banded solvers (C++): P A = B + U V^T, B banded, rank-r border = boundary rows.

``col_border=True`` (opt-in) also takes the first r columns out of the band: every entry of a bulk
row in those columns goes to a sparse column border X, solved exactly around the band factors
(core/include/conatus/banded.hpp, "Column border"). Used when a few columns are dense, e.g. the
lifted gradient tau of the first-order spherical shell."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp

from ._loader import _core
from ..errors import CorrectnessWarning, DtypeError, InputTypeError, NumericalError, OptionError

__all__ = ["BorderedBanded", "BorderedBandedBatch", "DeviceAccuracy", "csr_args", "max_scaling", "maxima_within",
           "neighbour", "pivoted_text", "solver_errors", "solve_operand", "solve_threads", "threads_for", "unit_scalings"]

#: Unknowns per batched solve call per thread squared (measured for 0.4.0 on one AMD EPYC
#: 9654 node): a call costs about 30 ns per
#: unknown (systems x n) whatever the band (kl = ku = 3 to 12), and each thread a call starts costs
#: about 27 us. t threads then take about T1 / t + 27 us x t with T1 = 30 ns x B n: best near
#: t = sqrt(B n / 900), and a gain only from t = 2 on (B n >= 3600 unknowns). The 200 000 band
#: entries of the first threaded version were a fixed guess; in band entries this rule starts 3 to 15 times lower.
SOLVE_THREAD_UNKNOWNS = 900


def threads_for(batch: int, n: int, threads: int) -> int:
    """Threads for one batched solve of ``batch`` systems of size ``n`` when ``threads`` are
    allowed: min(threads, batch, isqrt(batch n / SOLVE_THREAD_UNKNOWNS)), or 1 below 2."""
    import math
    t = min(threads, batch, math.isqrt(batch * n // SOLVE_THREAD_UNKNOWNS))
    return t if t >= 2 else 1


def solve_threads() -> int:
    """Threads of the batched CPU banded solves: ``$CONATUS_SOLVE_THREADS`` if set, else
    ``$OMP_NUM_THREADS`` if set, else 1; capped by the CPUs this process may use. Each system of a
    batch is solved by one thread with the serial arithmetic, so the solution does not depend on
    this number (bit for bit)."""
    import os
    for name in ("CONATUS_SOLVE_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(name, "").strip()
        if raw:
            try:
                t = int(raw)
            except ValueError:
                raise OptionError(f"{name} = {raw!r}: expected a whole number of threads",
                                  fix=f"export {name}=4 (a whole number), or unset it") from None
            if t < 1:
                raise OptionError(f"{name} = {t}: at least one thread", fix=f"export {name}=1")
            break
    else:
        return 1
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:                       # not on Linux
        cpus = os.cpu_count() or 1
    return max(1, min(t, cpus))


def _kind(dtype) -> str:
    return "Z" if np.issubdtype(np.dtype(dtype), np.complexfloating) else "D"


def _factor_dtype(mats: Sequence, dtype=None):
    """complex128 if ``dtype`` (when given) or any of ``mats`` is complex, else float64. Every
    matrix counts (the batch looked at its first matrix only)."""
    if dtype is not None:
        return np.complex128 if _kind(dtype) == "Z" else np.float64
    return np.complex128 if any(_kind(m.dtype) == "Z" for m in mats) else np.float64


def solve_operand(b, dtype, where: str, xp=np):
    """Right-hand side ``b`` of a solve with factors of ``dtype``, contiguous, on array module
    ``xp``. An exact widening (float32 -> float64, real -> complex) is done; a narrowing (complex
    data into real factors) is refused: it dropped the imaginary part with only a
    ComplexWarning on the CPU, and the GPU kernels, which read raw pointers, read complex memory
    as real numbers. The single check of every banded solve entry point."""
    b = xp.asarray(b)
    dtype = np.dtype(dtype)
    if b.dtype != dtype:
        if not np.can_cast(b.dtype, dtype, "safe"):
            raise DtypeError(f"{where}: right-hand side of dtype {b.dtype} for {dtype.name} factors",
                             why="the conversion would lose information (e.g. the imaginary part)",
                             fix=f"pass a {dtype.name} right-hand side (take .real explicitly if "
                                 "the imaginary part is known to vanish)")
        b = b.astype(dtype)
    return xp.ascontiguousarray(b)


def csr_args(A, dtype=None, where: str = "csr_args") -> tuple:
    """(n, indptr, indices, data) contiguous arrays for the C++ side. Refused: a non-square or
    non-finite matrix (a NaN/Inf entry factored with cond_1 = 0) and complex
    entries with a non-zero imaginary part for real factors (``dtype`` real: the cast dropped it). A complex-typed matrix whose entries are all real converts exactly."""
    A = sp.csr_matrix(A)
    if A.shape[0] != A.shape[1]:
        raise OptionError(f"square matrix required, got {A.shape}", fix='a square matrix')
    A.sum_duplicates()
    A.sort_indices()
    if not np.all(np.isfinite(A.data)):
        k = int(np.flatnonzero(~np.isfinite(A.data))[0])
        row = int(np.searchsorted(A.indptr, k, side="right") - 1)
        raise NumericalError(f"{where}: non-finite matrix entry {A.data[k]!r} at "
                             f"({row}, {int(A.indices[k])})",
                             why="a factorization of a matrix with NaN/Inf has no meaning (it used "
                                 "to report a capacitance condition number of 0)",
                             fix="find where the NaN/Inf enters the operator (a coefficient, a "
                                 "parameter, a division by zero in a non-constant coefficient)")
    dt = np.complex128 if _kind(dtype or A.dtype) == "Z" else np.float64
    if dt == np.float64 and np.iscomplexobj(A.data) and np.any(A.data.imag != 0):
        raise DtypeError(f"{where}: complex matrix for real (float64) factors",
                         why="the conversion would drop the imaginary part of the entries",
                         fix="pass dtype=np.complex128 (or no dtype: it follows the matrices)")
    return (A.shape[0], np.ascontiguousarray(A.indptr, dtype=np.int32),
            np.ascontiguousarray(A.indices, dtype=np.int32),
            np.ascontiguousarray(A.data.real if dt == np.float64 else A.data, dtype=dt))


#: A mantissa of [1/2, 1) below this is nearer to 1/2 than to 1 in ratio: the edge between two octaves of the time step.
OCTAVE_EDGE = 0.5**0.5


def neighbour(a: float, b: float) -> tuple[float, float, float] | None:
    """(a0, b0, s): a M + b L is within a factor sqrt(2) of s (a0 M + b0 L), entry by entry where M and L do not
    cancel. a0 = 1 and b0 is b / a rounded to a power of two: the steps of an octave share one pair, and the pair depends on
    (a, b) alone, not on the steps taken before. (0, 1) without M; None when b / a is out of range."""
    import math
    if a == 0.0:
        return (0.0, 1.0, abs(b)) if b else None
    mantissa, power = math.frexp(b / a)
    if mantissa == 0.0:
        return (1.0, 0.0, abs(a)) if b == 0.0 else None
    if not math.isfinite(mantissa) or not -1000 < power < 1000:
        return None
    return 1.0, math.copysign(math.ldexp(1.0, power - (abs(mantissa) < OCTAVE_EDGE)), mantissa), abs(a)


def unit_scalings(mats: Sequence, dtype) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per matrix, the row and column factors that give each of its rows and columns a 2-norm near 1, whatever
    the units (core/include/conatus/pivoted.hpp, unit_scaling)."""
    scaling = _core.unit_scalingZ if _kind(dtype) == "Z" else _core.unit_scalingD
    return [scaling(*csr_args(A, dtype, "unit_scalings")) for A in mats]


def max_scaling(A, sweeps: int, band: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The compiled loop of ``conatus.discretize.equation_scale.equilibration_factors`` for a sparse ``A``, which takes it
    as an argument; None for indices beyond 32 bits."""
    A = sp.csr_matrix(A)
    if A.nnz > np.iinfo(np.int32).max:
        return None
    pattern = (np.ascontiguousarray(i, dtype=np.int32) for i in (A.indptr, A.indices))
    return _core.max_scaling(*A.shape, *pattern, np.abs(A.data).astype(float), sweeps, band)


def maxima_within(M, L, a: float, b: float, rows: np.ndarray, cols: np.ndarray, band: float) -> bool:
    """Does the largest entry of every row and column of a M + b L, scaled by the factors ``rows`` and ``cols``, lie in
    [1 / band, band]? False also for indices beyond 32 bits."""
    if max(M.nnz, L.nnz) > np.iinfo(np.int32).max:
        return False
    test = _core.maxima_withinZ if _kind(M.dtype) == "Z" else _core.maxima_withinD
    mats = [(X.shape[0], *(np.ascontiguousarray(i, dtype=np.int32) for i in (X.indptr, X.indices)),
             np.ascontiguousarray(X.data)) for X in (M, L)]
    return test(*mats, float(a), float(b), rows, cols, band)


def _check_rhs_shape(b, expected: tuple, where: str, what: str) -> None:
    """Refuse a right-hand side whose shape is not ``expected`` (None = any extent); a reshape
    used to reinterpret a wrong shape as another valid one."""
    ok = b.ndim == len(expected) and all(e is None or s == e for s, e in zip(b.shape, expected, strict=True))
    if not ok:
        raise InputTypeError(f"{where}: right-hand side of shape {tuple(b.shape)}, expected {what}",
                             why="any other shape would be reinterpreted, not solved",
                             fix=f"pass an array of shape {what}")


class Verdict(NamedTuple):
    """What the factorisation of one system says of its accuracy (core/include/conatus/banded.hpp, "Verdict").
    The errors are those of two solves whose solution is known, the largest over the unknowns."""

    pivoted: bool           # solved by row pivoting over the whole system
    growth: float           # of the interior block, beside the system
    backward: float         # backward error, row by row
    error: float            # by the elimination in use
    lost: float             # by the bordered elimination, over the unknowns that the pivoted one gives much better
    bordered: float         # by the bordered elimination, whatever the reason


#: Relative error of the check solves (known solution) from which explain() gives it.
CHECK_ERROR_TOLD = 1e-10
#: The one from which it warns: 0 of 1188 calibration systems (672 with ordinary coefficients and steps) reach it.
CHECK_ERROR_WARNED = 1e-6
#: A solver warns again only when the error is this many times the one it has told (each new time step has its own).
SAID_AGAIN = 10.0
#: Backward error up to which an error is put down to the system's conditioning (REFUSED_BACKWARD in banded.hpp).
CHECK_BACKWARD_SMALL = 1e-12
ILL_CAUSES = ("a time step far too small, or a coefficient or an unknown of very different sizes, or two conditions "
              "that nearly repeat each other")


def check_text(error: float, backward: float | None = None) -> str:
    """The error of a check solve from ``CHECK_ERROR_TOLD`` ("" below), and its cause when ``backward`` shows it."""
    if error < CHECK_ERROR_TOLD:
        return ""
    text = f"known to a relative {error:.1e} only (measured on a solve whose solution is known)"
    if backward is None:
        return text
    if backward <= CHECK_BACKWARD_SMALL:
        return text + f". The system itself is ill conditioned there; likely causes: {ILL_CAUSES}"
    return text + f". Rounding in the elimination adds to it (relative residual {backward:.1e})"


class Said:
    """The largest error of which the user of one solver was warned: the same cause is not told twice, unless it is ``SAID_AGAIN``
    times as large. ``probed``: the same for the estimates of the probes (:func:`warn_probed`), for the solves of a run (False) and for
    the transposed ones (True). ``worst``: the largest estimates found, told or not: (error, group, spread, b / a of a M + b L)."""

    def __init__(self, error: float = 0.0):
        self.error = error
        self.probed: dict[bool, float] = {}
        self.worst: dict[bool, tuple[float, str, float, float]] = {}

    def note(self, probed: Sequence[Probed], step: tuple[float, float], gpu: bool = False) -> None:
        """Remember the largest estimates of the ``probed`` groups at the ``step`` (a, b). ``gpu``: as :func:`warn_probed`."""
        for p in probed:
            if gpu and p.checked:
                continue
            for adjoint, error in enumerate((p.bordered_plain, p.bordered_transposed) if gpu else (p.plain, p.transposed)):
                if error > self.worst.get(bool(adjoint), (0.0,))[0]:
                    ratio = abs(step[1] / step[0]) if step[0] else float("inf")
                    self.worst[bool(adjoint)] = (error, p.label, p.spread, ratio)

    def again(self, error: float) -> bool:
        """Is ``error`` large enough to be told, and ``SAID_AGAIN`` times the one already told?"""
        return error >= CHECK_ERROR_WARNED and error >= SAID_AGAIN * self.error


def ill_conditioned_warning(error: float, group: str, backward: float = 0.0) -> str:
    """The warning from ``CHECK_ERROR_WARNED``. One digit, so that a step that keeps changing does not repeat
    it for a new figure."""
    cause = (f"the system is ill conditioned. Likely causes: {ILL_CAUSES}" if backward <= CHECK_BACKWARD_SMALL else
             f"the system is close to singular, and rounding in the elimination adds to it (relative residual {backward:.0e})")
    return (f"implicit solves: the solution of group [{group}] is known to a relative {error:.0e} only, "
            f"although it is solved with row pivoting where that helps: {cause}. "
            "What to do: compare two runs whose time steps differ by a "
            "factor 10; the digits they share are the right ones.")


#: A group whose equations are of sizes further apart than this (timestep/equation_spread.py: decades beyond a factor N, least
#: over the time step) is probed at each factorisation (timestep/spread_probe.py, which has the measurements). It is factored with row
#: pivoting over the whole system too when a probe of the bordered elimination is off by more than ``PROBE_LIMIT``; the user is
#: warned when one of the elimination kept is off by more than ``PROBE_WARNED``. Set on 37 780 random systems: of the 294 with a
#: solve off by more than 1e-6, the least spread was 3.9 and the least probe error 1.6e-7, and with every unit 1 no probe
#: error from the spread 3 on exceeded 1.1e-9; where the elimination kept was still off by 1e-6, 2.3e-7 at least. The groups that
#: the check solves had already given to row pivoting are probed for the warning only. Not every loss is warned: the estimate is of the
#: whole solution, and an unknown much smaller than the others can be lost without a warning (79 of 422 failing solves of a run in an
#: independent sample); below ``SPREAD_LIMIT`` nothing is probed, and about 1 solve of a run in 3000 failed there.
SPREAD_LIMIT = 3.0
PROBE_LIMIT = 1e-8
PROBE_WARNED = 1e-7


class Probed(NamedTuple):
    """What the probes of one group found: is it solved by row pivoting for that, and the largest error of a plain and of a
    transposed solve, with the elimination kept and with the first one: the bordered elimination, or (``checked``) the row
    pivoting that the check solves had already chosen, which is kept."""
    label: str
    spread: float
    moved: bool
    plain: float
    transposed: float
    bordered_plain: float
    bordered_transposed: float
    checked: bool = False


def spread_text(spread: float) -> str:
    """What such a spread is, and what the user can do."""
    return (f"the sizes of its equations differ by a factor {10.0**min(spread, 300.0):.0e} x N at every time step. Two causes are "
            "known. Unknowns in units far apart: write them in units that bring them to similar sizes. Lengths far apart (walls "
            "at a great distance in the unit of length, a thin gap at a large radius): measure lengths in the distance between "
            "the walls, or in the radius for the gap; this mostly lowers the error, but does not always remove it")


def warn_probed(probed: Sequence[Probed], groups: int, said: Said, adjoint: bool, gpu: bool = False) -> None:
    """Warn when some of the ``probed`` groups, of ``groups`` in all, may lose digits: in the solves of a run, or in the transposed
    ones once an adjoint asks for them. Said again, per solver and direction, when the estimate is ``SAID_AGAIN`` times the one told
    (an estimate above 1 counts as 1: no digit is right). ``gpu``: only the bordered elimination exists there, and
    says nothing of the ``checked`` groups. Nothing is added to a warning of the check solves (``said.error``) that gives a larger
    error for the same solves."""
    off = [((p.bordered_transposed if adjoint else p.bordered_plain) if gpu else (p.transposed if adjoint else p.plain), p)
           for p in probed if not (gpu and p.checked)]
    bad = [(e, p.label, p.spread) for e, p in off if e > PROBE_WARNED]
    if not bad:
        return
    error, label, spread = max(bad)
    told = said.probed.get(adjoint, 0.0)
    if (not adjoint and error <= said.error) or min(error, 1.0) < SAID_AGAIN * told:
        return
    import warnings
    said.probed[adjoint] = min(error, 1.0)
    kind, where = "adjoint (transposed)" if adjoint else "implicit", " on the GPU" if gpu else ""
    warnings.warn(f"{kind} solves{where}: {len(bad)} of {groups} group system(s) may lose digits. Estimated error: "
                  f"{error:.0e} of the size of the solution, in group [{label}]. This is an estimate, from solves whose answer is "
                  f"known: the solves of the run can be better, and an unknown much smaller than the others can be worse. In this group {spread_text(spread)}. "
                  + ("" if adjoint else "Adjoint solves are the most exposed. ")
                  + f"Said again if the estimate becomes {SAID_AGAIN:g} times as large; explain(full=True) gives the largest. "
                  + ("The CPU solver can take a second elimination for such groups (backend='cpu'). " if gpu else ""),
                  CorrectnessWarning, stacklevel=3)


def worst_text(said: Said) -> str:
    """explain(full=True): the largest estimates of the probes at every time step met, and where."""
    found = [(name, *said.worst[adjoint]) for adjoint, name in ((False, "solve"), (True, "transposed solve")) if adjoint in said.worst]
    if not found:
        return ""
    where = "; ".join(f"{error:.0e} in a {name}, in group [{label}] at dt x (coefficient of the scheme) = {ratio:.3g}"
                      for name, error, label, _spread, ratio in found)
    return (f"Largest estimates of the error at the time steps so far: {where}. They are of the whole solution: an unknown much "
            f"smaller than the others can lose more. In group [{found[0][2]}] {spread_text(found[0][3])}")


def probed_text(probed: Sequence[Probed], groups: int, said: Said) -> str:
    """explain(full=True): the groups that are probed, those that changed elimination, and why; ``said``: with the largest estimates."""
    if not probed:
        return ""
    moved, checked = sum(p.moved for p in probed), sum(p.checked for p in probed)
    return (f"{len(probed)} of {groups} group system(s) probed at each factorisation, because their equations are of very different "
            f"sizes: {moved} of them solved by row pivoting over the whole system, where the elimination that sets the boundary rows "
            f"apart lost more digits, {checked} by row pivoting already, the others with the first elimination. "
            + worst_text(said))


def pivoted_text(factors: Any) -> str:
    """explain() text on the accuracy of the factorisations in use ("" when there is nothing to say): the
    systems solved by row pivoting over the whole system, and the largest error of a check solve from
    ``CHECK_ERROR_TOLD``. ``factors``: the ``_factors`` store (``FactorCache``), (a, b) -> list of batches."""
    worst: tuple[int, int] = (0, 0)
    probes: tuple[int, int, list[Probed]] = (0, 0, [])
    off, group, backward = 0.0, "", 0.0
    for batches in factors.values():
        host = [getattr(f, "batch", f) for f in batches]      # an equilibrated batch wraps its own
        host = [f for f in host if isinstance(f, BorderedBandedBatch)]
        probed, groups = [p for f in host for p in f.probed], sum(len(f) for f in host)
        moved = sum(p.moved for p in probed)
        worst = max(worst, (sum(f.n_pivoted for f in host) - moved, groups))
        if probed and (moved, len(probed)) >= (probes[0], len(probes[2])):
            probes = (moved, groups, probed)
        off, group, backward = max([(off, group, backward), *(f.worst_check() for f in host)])
    text = []
    if off >= CHECK_ERROR_TOLD:
        text.append(f"implicit solves: the solution of group [{group}] is {check_text(off, backward)}")
    if worst[0]:
        text.append(f"{worst[0]} of {worst[1]} group system(s) solved by row pivoting over the whole system: at this time "
                    "step the elimination that sets the boundary rows apart would lose digits there (checked at "
                    "each factorisation)")
    if probes[2]:
        text.append(probed_text(probes[2], probes[1], factors.said()))
    return "; ".join(text)


@contextmanager
def solver_errors(where: str) -> Iterator[None]:
    """The refusal of the C++ solvers (a system that no elimination solves to rounding) as a Conatus error."""
    try:
        yield
    except getattr(_core, "InaccurateSolve", ()) as err:
        raise not_solved(where, err) from err


def not_solved(where: str, what) -> NumericalError:
    """The refusal of a system that neither elimination solves to rounding; ``where``: the solve, ``what``: the check."""
    return NumericalError(f"{where}: {what}",
                          why="the solution would carry an error much larger than rounding, silently",
                          fix="look for a coefficient or an unknown whose size is extreme beside the others, "
                              "and check that the boundary conditions determine every unknown")


#: What the GPU kernels, which have the bordered elimination only, may do with a system that needs row
#: pivoting over the whole system: relative error of one solve whose solution is known, the largest over the
#: unknowns, each in its own size, measured on the CPU. Up to the first bound nothing is said, up to the second
#: explain() describes the run, up to the third it warns, beyond it is refused. Set on 298 groups run for
#: 12000 steps with that elimination on the CPU. Errors of the fields at the end: at most 1e-5 up to 1e-8
#: (25 groups); from 1e-8 to 1e-5 none of 96 groups more than 1 % off, 6e-3 at the worst; from 1e-5 to 1e-4 6 of 48,
#: 7e-2 at the worst; above 1e-4 77 of 129, some without bound.
GPU_ERROR_TOLD = 1e-12
GPU_ERROR_QUIET = 1e-8
GPU_ERROR_MAX = 1e-5
#: A pair (a, b) of a M + b L is judged by its ratio b / a (the time step). One judged within this factor
#: of it already is not judged again: the error follows the step smoothly, and each judgement costs
#: one CPU factorisation per group.
GPU_STEP_FACTOR = 2.0


class DeviceAccuracy:
    """The accuracy of the GPU solves of one system, judged on the CPU (``GPU_ERROR_TOLD``, ``GPU_ERROR_QUIET``,
    ``GPU_ERROR_MAX``, ``GPU_STEP_FACTOR``). Two figures per group: what the GPU elimination loses and the CPU
    keeps, and its whole error, large also when the system is ill conditioned (the CPU then has it too).
    ``lost`` and ``ill``: the largest of each, (error, group label), or None."""

    def __init__(self) -> None:
        self.ratios: list[float] = []
        self.lost: tuple[float, str] | None = None
        self.ill: tuple[float, str] | None = None
        self.counts = (0, 0)
        self.probed: list[Probed] = []     # the groups whose equations are of too different sizes, at the step judged last
        self.groups = 0
        self._said = Said()
        self._warned = False

    @staticmethod
    def _ratio(a: float, b: float) -> float:
        return abs(b / a) if a else float("inf")

    def due(self, a: float, b: float) -> bool:
        """True when no step judged so far is within ``GPU_STEP_FACTOR`` of b / a (:meth:`judge` notes it)."""
        r = self._ratio(a, b)
        return not any(r == q or (0 < q < float("inf") and 1 / GPU_STEP_FACTOR <= r / q <= GPU_STEP_FACTOR)
                       for q in self.ratios)

    def tell_probed(self, probed: Sequence[Probed] | None = None, groups: int = 0, adjoint: bool = False,
                    step: tuple[float, float] = (0.0, 1.0)) -> None:
        """Warn of the ``probed`` groups (None: those of the last call) whose digits the bordered
        elimination of the GPU may lose (:func:`warn_probed`). ``step``: (a, b) of the matrices a M + b L."""
        if probed is not None:
            self.probed, self.groups = [p for p in probed if not p.checked], groups
            self._said.note(self.probed, step, gpu=True)
        warn_probed(self.probed, self.groups, self._said, adjoint, gpu=True)

    def factor_errors(self, mats: Sequence, border_rows: Sequence[int], dtype, col_border: bool = False,
                      unknowns: Sequence | None = None, labels: Sequence[str] | None = None,
                      pivot: bool = True) -> list[tuple[float, float]]:
        """Per matrix, the two errors of the bordered elimination (lost, whole), one matrix at a time. ``pivot``:
        as given to the GPU kernel (False: no row exchange in the band either)."""
        out = []
        for k, A in enumerate(mats):
            f = BorderedBanded(A, border_rows, dtype=dtype, col_border=col_border, pivot=pivot,
                               unknown=None if unknowns is None else unknowns[k],
                               label=None if labels is None else labels[k])
            out.append((f.border_error, max(0.0, f.error_bordered)))
        return out

    def judge(self, errors: Sequence[tuple[float, float]], labels: Sequence[str], a: float = 1.0,
              b: float | None = None) -> None:
        """Keep, warn or refuse, from the errors (:meth:`factor_errors`) of the groups of a M + b L. The pair
        (a, b) counts as judged once this returns."""
        import warnings
        inf = float("inf")
        rows = [(x if x == x else inf, y if y == y else inf, str(lab))          # not a number: worst
                for (x, y), lab in zip(errors, labels, strict=True)]
        lost, lost_group = max(((x, lab) for x, _, lab in rows), default=(0.0, ""))
        ill, ill_group = max(((y, lab) for _, y, lab in rows), default=(0.0, ""))
        if lost > GPU_ERROR_TOLD and (self.lost is None or lost > self.lost[0]):
            self.lost, self.counts = (lost, lost_group), (sum(x > GPU_ERROR_TOLD for x, *_ in rows), len(rows))
        if ill >= CHECK_ERROR_TOLD and (self.ill is None or ill > self.ill[0]):
            self.ill = (ill, ill_group)
        remedy = ("run on the CPU (backend='cpu'), which eliminates such a group with row pivoting over the whole "
                  "system; or use a larger time step, or more points across the walls")
        text = f"group [{lost_group}]: one implicit solve on the GPU has a relative error of {lost:.1e}"
        if not lost <= GPU_ERROR_MAX:
            raise NumericalError(text, where="implicit solve, backend='cuda'",
                                 why="diffusivity times time step is small there (or a coefficient nearly vanishes): "
                                     "the elimination of the GPU kernels, which sets the boundary rows apart, loses "
                                     "its digits",
                                 fix=remedy)
        if not ill < inf:
            raise NumericalError(f"group [{ill_group}]: no elimination solves this system",
                                 where="implicit solve, backend='cuda'",
                                 fix="check that the equations and the boundary conditions determine every unknown")
        if not self._warned and (lost > GPU_ERROR_QUIET or ill >= CHECK_ERROR_WARNED):
            if lost > GPU_ERROR_QUIET:
                warnings.warn(f"{text}, and this error adds up over the run: runs with such "
                              f"an error ended up to 1 % off in our tests (12000 steps). Compare with a CPU run "
                              f"before trusting the result. What to do: {remedy}.", CorrectnessWarning, stacklevel=2)
            if ill >= CHECK_ERROR_WARNED:
                warnings.warn(ill_conditioned_warning(ill, ill_group), CorrectnessWarning, stacklevel=2)
            self._warned = True
        if b is not None:
            self.ratios.append(self._ratio(a, b))

    def explain(self) -> str:
        """What was found, or "" when every group keeps its digits."""
        text = []
        if self.lost is not None:
            text.append(f"{self.counts[0]} of {self.counts[1]} group system(s) lose digits, one solve is off by up "
                        f"to {self.lost[0]:.1e} (group [{self.lost[1]}]); the CPU solver does not lose them")
        if self.ill is not None and (self.lost is None or self.ill[0] > self.lost[0]):
            text.append(f"the solution of group [{self.ill[1]}] is {check_text(self.ill[0])}, on the CPU too: the "
                        f"system is ill conditioned there; likely causes: {ILL_CAUSES}")
        text = [] if not text else [f"GPU accuracy (checked on the CPU at the first time step and when it changes by more than "
                                    f"a factor {GPU_STEP_FACTOR:g}): " + "; ".join(text)]
        if self.probed:
            text.append(f"{len(self.probed)} of {self.groups} group system(s) probed on the CPU, because their equations are of very "
                        f"different sizes, solved by the elimination of the GPU. {worst_text(self._said)}")
        return "; ".join(text)


def _numbers(unknown) -> list[int]:
    return [] if unknown is None else [int(u) for u in unknown]


class BorderedBanded:
    """Factor A once; ``border_rows`` are the rows that break the band (boundary conditions)."""

    def __init__(self, A, border_rows: Sequence[int], dtype=None, col_border: bool = False, unknown=None,
                 pivot: bool = True, label: str | None = None):
        """``unknown``: the number of the unknown of each column, -1 for one whose error does not count (accuracy is
        judged unknown by unknown; None: one unknown). ``pivot=False``: no row exchange in the band, as the
        GPU kernels when asked so. ``label``: the name given in a refusal."""
        A = sp.csr_matrix(A)
        self.dtype = _factor_dtype([A], dtype)
        self.border_rows = [int(i) for i in border_rows]
        cls = _core.BorderedBandedZ if self.dtype == np.complex128 else _core.BorderedBandedD
        with solver_errors("BorderedBanded" if label is None else f"group [{label}]"):
            self._s = cls(*csr_args(A, self.dtype, "BorderedBanded"), self.border_rows, bool(col_border),
                          _numbers(unknown), bool(pivot))

    n = property(lambda self: self._s.n)
    kl = property(lambda self: self._s.kl)
    ku = property(lambda self: self._s.ku)
    rank = property(lambda self: self._s.rank)
    capacitance_cond = property(lambda self: self._s.capacitance_cond)
    col_border = property(lambda self: self._s.col_border)
    # True: solved by row pivoting over the whole system (banded.hpp, "Verdict"); the growth of the
    # interior block and the backward error of the check solves
    pivoted = property(lambda self: self._s.pivoted)
    border_growth = property(lambda self: self._s.border_growth)
    check_backward = property(lambda self: self._s.check_backward)
    border_error = property(lambda self: self._s.border_error)
    check_error = property(lambda self: self._s.check_error)
    # error of the check solves (known solution) by either elimination (-1: not computed), and per unknown
    error_bordered = property(lambda self: self._s.error_bordered)
    error_pivoted = property(lambda self: self._s.error_pivoted)
    errors_bordered = property(lambda self: self._s.errors_bordered)
    errors_pivoted = property(lambda self: self._s.errors_pivoted)

    def solve(self, b: np.ndarray, transpose: bool = False) -> np.ndarray:
        """Solve A x = b (or A^T x = b, no conjugation). b: (n,) or (n, nrhs)."""
        b = solve_operand(b, self.dtype, "BorderedBanded.solve")
        if b.ndim == 1:
            _check_rhs_shape(b, (self.n,), "BorderedBanded.solve", f"({self.n},) or ({self.n}, nrhs)")
        else:
            _check_rhs_shape(b, (self.n, None), "BorderedBanded.solve",
                             f"({self.n},) or ({self.n}, nrhs)")
        cols = b.reshape(self.n, -1).T.copy()          # (nrhs, n) C-order = column vectors
        x = self._s.solve(cols, transpose).T
        return x.reshape(b.shape)

    def explain(self) -> str:
        """Size, band, border rank, capacitance conditioning and algorithm of the system, one
        line."""
        return (f"BorderedBanded(n={self.n}, band kl={self.kl} ku={self.ku}, border rank={self.rank}, "
                f"capacitance cond_1={self.capacitance_cond:.3g}, dtype={np.dtype(self.dtype).name}); "
                + ("row pivoting over the whole system (the interior block is much worse conditioned than it)"
                   if self.pivoted else "LAPACK gbtrf + Woodbury/Schur on the boundary rows")
                + (f" and a column border on the first {self.rank} columns ({self._s.col_border_nnz} "
                   "entries out of the band, exact)" if self.col_border else "")
                + (f"; its solution is {text}" if (text := check_text(self.check_error, self.check_backward)) else ""))


class BorderedBandedBatch:
    """One factorization per mode/group (same size n), solves looped in C++."""

    def __init__(self, mats: Sequence, border_rows: Sequence[int], dtype=None, col_border: bool = False,
                 labels: Sequence[str] | None = None, unknowns: Sequence | None = None, judge: bool = True,
                 said: Said | None = None, scalings: Sequence[tuple[np.ndarray, np.ndarray]] | None = None):
        """``scalings``: per system, the factors (:func:`unit_scalings`) of a neighbour of its matrix (:func:`neighbour`).
        The checks read them where they are far from their limits, and compute those of the matrix elsewhere.
        ``labels``: the name of each system in messages. ``said``: what the caller's solver has already warned of. ``unknowns``: per system, as ``unknown`` of
        :class:`BorderedBanded`. ``judge=False``: the caller calls :meth:`judge` after checks of its own."""
        mats = [sp.csr_matrix(A) for A in mats]
        if not mats:
            raise InputTypeError("BorderedBandedBatch: no matrix given",
                                 fix="pass at least one matrix (one per mode/group)")
        self.dtype = _factor_dtype(mats, dtype)
        self.col_border = bool(col_border)
        self._setup = ([int(i) for i in border_rows], self.col_border,
                       [] if unknowns is None else [np.ascontiguousarray(u, dtype=np.int32) for u in unknowns],
                       [] if scalings is None else [tuple(np.ascontiguousarray(f, dtype=float) for f in pair)
                                                    for pair in scalings])
        self.probed: list[Probed] = []            # timestep/spread_probe.py
        self.factors = self.factorise(mats)
        self.labels = [str(s) for s in labels] if labels is not None else [str(k) for k in range(len(mats))]
        self.n = mats[0].shape[0]
        self.threads = solve_threads()            # read once per batch (declared by explain)
        self._B = len(self._s)
        self._call_threads = threads_for(self._B, self.n, self.threads)   # threads of one call
        self.said = Said() if said is None else said
        if judge:
            self.judge()

    def factorise(self, mats: Sequence, whole: Sequence[bool] = ()) -> Any:
        """The C++ factors of ``mats`` with the options of this batch (:attr:`factors` takes them). ``whole``: the systems to
        solve by row pivoting over the whole system without a comparison."""
        cls = _core.BorderedBandedBatchZ if self.dtype == np.complex128 else _core.BorderedBandedBatchD
        with solver_errors("BorderedBandedBatch"):
            return cls([csr_args(sp.csr_matrix(A), self.dtype, f"BorderedBandedBatch (matrix {k})") for k, A in enumerate(mats)],
                       *self._setup, [bool(w) for w in whole])

    @property
    def factors(self) -> Any:
        """The C++ factors in use."""
        return self._s

    @factors.setter
    def factors(self, factors: Any) -> None:
        """Take these factors, and their verdicts."""
        self._s = factors
        self.verdicts = [Verdict(*v) for v in factors.verdicts()]
        self.n_pivoted = sum(v.pivoted for v in self.verdicts)
        self.n_rescaled = factors.rescaled()      # systems judged with the factors of their own matrix

    def judge(self, measured: Sequence[tuple[float, float]] | None = None) -> None:
        """Refuse a system that is not solved to rounding, warn of an ill-conditioned one. ``measured``: per system, the
        error and the backward error of the caller's own solve, when it does more than :meth:`solve`."""
        if measured is None:
            with solver_errors("implicit solve"):
                self._s.check_accuracy(self.labels)
        else:
            self.verdicts = [v._replace(error=e, backward=w) for v, (e, w) in zip(self.verdicts, measured, strict=True)]
            for v, name in zip(self.verdicts, self.labels, strict=True):
                if not v.error <= CHECK_ERROR_WARNED and not v.backward <= CHECK_BACKWARD_SMALL:
                    raise not_solved("implicit solve", f"group [{name}]: a system of size {self.n} is not solved to "
                                     "rounding, not even with row pivoting over the whole system and one refinement "
                                     f"(check solve: relative error {v.error:.1e}, relative residual {v.backward:.1e})")
        off, group, backward = self.worst_check()
        if self.said.again(off):
            import warnings
            warnings.warn(ill_conditioned_warning(off, group, backward), CorrectnessWarning, stacklevel=2)
            self.said.error = off

    kl = property(lambda self: self._s.kl)        # common band (max over the systems)
    ku = property(lambda self: self._s.ku)

    def __len__(self) -> int:
        return self._B

    def worst_check(self) -> tuple[float, str, float]:
        """Largest error of a check solve, the label of its system and its backward error."""
        return max((v.error, name, v.backward) for v, name in zip(self.verdicts, self.labels, strict=True))

    def explain(self) -> str:
        """Batch size, dtype and algorithm of the bordered banded systems, one line."""
        kind = "complex" if self.dtype == np.complex128 else "real"
        return (f"BorderedBandedBatch: {len(self)} {kind} bordered-banded systems (one per mode/group), "
                "each factorized once: boundary rows first, LAPACK gbtrf on the band "
                f"(kl={self.kl}, ku={self.ku}), Woodbury/Schur on the border"
                + (" (rows and columns: column border, exact)" if self.col_border else "")
                + (f"; {self.n_pivoted} of them by row pivoting over the whole system" if self.n_pivoted else "")
                + "; solves looped in C++"
                + (f" on {self._call_threads} of {self.threads} allowed threads (GIL released; "
                   "same bits as one thread)" if self._call_threads > 1 else
                   f" on one thread ({self.threads} allowed; {len(self)} x {self.n} unknowns is "
                   "below the threading threshold)" if self.threads > 1 else ""))

    def solve(self, b: np.ndarray, transpose: bool = False) -> np.ndarray:
        """b: (batch, n) -> x: (batch, n); ``transpose=True`` solves A_k^T x = b_k (plain
        transpose, no conjugation, same factors: the discrete adjoint path)."""
        b = solve_operand(b, self.dtype, "BorderedBandedBatch.solve")
        _check_rhs_shape(b, (len(self), self.n), "BorderedBandedBatch.solve", f"({len(self)}, {self.n})")
        if self._call_threads > 1:
            return self._s.solve(b, bool(transpose), self._call_threads)
        return self._s.solve(b, bool(transpose))
