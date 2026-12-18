"""Spectral-tail measures of coefficient arrays: the one place where each tail is
defined. Three measures are in use, each for its own question; they are not
interchangeable, and every message that prints a tail names its measure.

* **coefficient tail** (:func:`coefficient_tail`), an *amplitude*: ``max |a[-k:]| / max |a|``,
  the largest of the last ``k`` coefficients over the largest one; ``mean_free=True``: over the
  largest one above the constant ``a[0]`` (a mean does not hide the tail). Used for sampled
  non-constant coefficients (NCC, ``NCC_TAIL_TOL``, k = 3), coordinate-map metrics (k = 3) and the
  a-posteriori check of a verification report (k = 4).
* **envelope tail** (:func:`envelope_tail`), an *amplitude*: ``E[M - n_tail] / E[1]`` with
  ``E`` the monotone envelope of ``|c|`` over the mode numbers of one direction (``E[1]``: the
  largest coefficient above mode 0, so a constant offset leaves the tail unchanged)
  (:func:`mode_envelope`) and ``n_tail = max(TAIL_MIN_MODES, ceil(TAIL_FRACTION M))``
  (:func:`tail_window`). Used by ``conatus.resolution`` (``TAIL_TARGET``, ``TAIL_MARGINAL``) and
  by the run-time check of the time steppers (``RUN_TAIL_TOL``).
* **energy tail** (:func:`energy_tails`), an *energy fraction*: the energy of the last
  ``SPURIOUS_TAIL_FRACTION`` of the wall-normal coefficients of an eigenvector over its energy
  (``SPURIOUS_TAIL_TOL``, ``UNRESOLVED_TAIL_TOL``). An energy tail t corresponds to an amplitude of
  about sqrt(t).

Mode numbers (:func:`mode_numbers`): the polynomial degree for Chebyshev/Legendre/Jacobi;
``|n|`` for Fourier (RealFourier pair index; ComplexFourier ``|fftfreq|`` with the always-zero
Nyquist entry excluded).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..errors import UnsupportedError
from ..tolerances import SPURIOUS_SIGNIFICANT, SPURIOUS_TAIL_FRACTION

__all__ = ["coefficient_tail", "mode_numbers", "mode_envelope", "tail_window", "envelope_tail",
           "VARIATION_FLOOR",
           "energy_tails", "TAIL_FRACTION", "TAIL_MIN_MODES"]

TAIL_FRACTION = 0.10       # the envelope-tail window is the last 10 % of the mode numbers ...
TAIL_MIN_MODES = 2         # ... and at least 2 mode numbers


def coefficient_tail(a: Any, k: int = 3, *, mean_free: bool = False) -> float:
    """Coefficient tail (an amplitude): ``max |a[-k:]| / max |a|`` of the 1-D array ``a``; 0.0 for
    an empty or identically zero array (no tail to measure).

    ``mean_free=True`` (``a[0]`` the coefficient of the constant function: Chebyshev, Legendre,
    Jacobi): ``max |a[-k:]| / max |a[1:]|``, the tail relative to the variation, so that adding a
    constant does not change it (U = 1e8 + tanh(z / 0.05) at N = 32 had
    a tail of 1e-11 against max |a| and was accepted; the same profile without its mean is refused
    at 1e-3). The window never holds ``a[0]``. A variation below :data:`VARIATION_FLOOR` of
    ``|a[0]|`` is a constant to rounding: 0.0, as in :func:`envelope_tail`."""
    a = np.abs(np.asarray(a))
    if not mean_free:
        amax = float(a.max()) if a.size else 0.0
        return float(a[-k:].max()) / amax if amax > 0 else 0.0
    if a.size < 2:
        return 0.0
    ref = float(a[1:].max())
    if not (ref > 0 and ref > VARIATION_FLOOR * float(a[0])):
        return 0.0
    return float(a[max(1, a.size - k):].max()) / ref


def basis_family(basis: Any) -> str:
    """'poly' (degree = index), 'rfourier' or 'cfourier'; UnsupportedError otherwise."""
    from .bases import ComplexFourier, Jacobi, RealFourier
    if isinstance(basis, RealFourier):
        return "rfourier"
    if isinstance(basis, ComplexFourier):
        return "cfourier"
    if isinstance(basis, Jacobi):
        return "poly"
    raise UnsupportedError(
        f"resolution report: basis {type(basis).__name__} is not supported",
        where=f"direction {basis.coord.name}",
        why="only Chebyshev/Legendre/Jacobi (degree) and Fourier (|wavenumber|) coefficients have "
            "a mode number this module interprets; guessing one would give a wrong tail",
        fix="inspect the coefficients yourself (solver.coeffs(name)) for this basis")


def mode_numbers(basis: Any) -> tuple[np.ndarray, int]:
    """Mode number of every coefficient index (-1 = excluded) and the number of mode numbers."""
    N, fam = basis.size, basis_family(basis)
    if fam == "poly":
        return np.arange(N), N
    if fam == "rfourier":
        return np.arange(N) // 2, N // 2
    m = np.abs(np.rint(np.fft.fftfreq(N) * N)).astype(int)
    if N % 2 == 0:
        m[N // 2] = -1                 # Nyquist entry, always zero by convention
    return m, (N + 1) // 2


def mode_envelope(a: np.ndarray, mnum: np.ndarray, M: int) -> np.ndarray:
    """Monotone envelope ``E[m] = max_{m' >= m} e[m']`` with ``e[m]`` the largest of the host values
    ``a[i]`` (one per coefficient index, already a max of |c| over the other axes) whose mode number
    ``mnum[i]`` is m; indices of mode number -1 are excluded. Spectra with zero odd or even modes
    (by symmetry) do not fool the tail."""
    e = np.zeros(M)
    for i, m in enumerate(mnum):
        if m >= 0:
            e[m] = max(e[m], a[i])
    return np.maximum.accumulate(e[::-1])[::-1]


def tail_window(M: int) -> int:
    """Number of mode numbers in the envelope-tail window: max(TAIL_MIN_MODES, ceil(TAIL_FRACTION
    M)), at most M."""
    return min(M, max(TAIL_MIN_MODES, math.ceil(TAIL_FRACTION * M)))


#: Variation (largest coefficient above mode 0) below which a field is a constant to rounding:
#: relative to the mean (mode 0). Its envelope tail is 0 (nothing to resolve).
VARIATION_FLOOR = 1e-12


def envelope_tail(E: np.ndarray, emax: float | None = None) -> float:
    """Envelope tail (an amplitude): ``E[M - n_tail] / E[1]`` for the monotone envelope ``E`` of M
    mode numbers, ``E[1]`` being the largest coefficient above mode 0 (the variation). The mean
    (mode 0) is left out of the reference: a constant offset does not change the tail (with the largest coefficient as reference, adding 1e4 to an unresolved boundary layer
    turned "UNDER-RESOLVED" into "below SOLVE_TAIL_TOL", and adding 1e7 to an unresolved front
    gave the verdict "resolved"). A variation below :data:`VARIATION_FLOOR` of the mean is a
    constant to rounding: tail 0. The caller checks that the window leaves the mean out
    (``M - tail_window(M) >= 1``). ``emax`` is accepted for older callers and not used."""
    M = E.size
    if M < 2:
        return 0.0
    ref = float(E[1])
    if not ref > VARIATION_FLOOR * float(E[0]):
        return 0.0
    return float(E[M - tail_window(M)] / ref)


def energy_tails(layout: list, V: np.ndarray, scale: np.ndarray | None = None) -> np.ndarray:
    """Energy tail (an energy fraction) of each column of ``V``: for every unknown of ``layout``
    (``(name, index array (rows, nz), pieces)``, -1 = outside the symmetry subspace), the energy in
    the last ``max(2, ceil(SPURIOUS_TAIL_FRACTION n))`` coefficients of each wall-normal piece of n
    coefficients over the unknown's energy; the largest over the unknowns whose energy is at least
    ``SPURIOUS_SIGNIFICANT`` of the largest one.

    ``scale``: factor of each row of ``V`` that puts the unknowns in comparable units (the column
    factors of the pencil, :func:`conatus.solvers.evp.unit_column_factors` with every=True).
    The energies of different unknowns are compared on ``scale * V`` only (decision D-scales: never
    across variables in their raw units). Without it, the rounding noise of an unknown that is
    exactly zero in a mode (v of a Squire mode) counted as significant once that unknown was
    written in a large unit (V = 1e7 v) or the other in a small one (E = 1e-12 eta), and its noise
    tail flagged the true least-stable mode (r06). The tail ratios are per unknown, so the
    scale (constant on each unknown) does not change them."""
    V = np.asarray(V)
    Vs = V if scale is None else np.asarray(scale)[:, None] * V
    m = V.shape[1]
    ratios, energies = [], []
    for _name, idx, pieces in layout:
        C = np.where((idx >= 0)[..., None], V[np.maximum(idx, 0)], 0.0)   # (rows, nz, m)
        E = np.abs(C) ** 2
        tot = E.sum(axis=(0, 1))
        Cs = C if scale is None else np.where((idx >= 0)[..., None], Vs[np.maximum(idx, 0)], 0.0)
        tot_s = tot if scale is None else (np.abs(Cs) ** 2).sum(axis=(0, 1))
        tail = np.zeros(m)
        for a, b in pieces:
            k = max(2, int(np.ceil(SPURIOUS_TAIL_FRACTION * (b - a))))
            tail = tail + E[:, b - k:b, :].sum(axis=(0, 1))
        energies.append(tot_s)
        ratios.append(np.where(tot > 0, tail / np.where(tot > 0, tot, 1.0), 0.0))
    energies = np.array(energies)
    ratios = np.array(ratios)
    top = energies.max(axis=0)
    significant = energies >= SPURIOUS_SIGNIFICANT * np.where(top > 0, top, 1.0)
    return np.where(significant, ratios, 0.0).max(axis=0)
