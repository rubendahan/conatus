"""Eigenfunctions on the grid: ``res.mode(i)`` of an eigenvalue result.

An eigenvector of ``eigenvalues(plan, group)`` is one column of the group system: the
coefficients of every variable of the problem, tau variables included, interleaved as the plan
lays them out. :class:`EVPMode` unpacks it into the named unknowns (tau variables left out),
on the physical (non-dealiased) grid of the plan, with the coordinates, under one declared
normalisation:

* **normalisation** (``NORMALIZATION``): the eigenvector is scaled so that the first unknown in
  declaration order that is not zero (largest |coefficient| above ``NORMALIZATION_ZERO_REL``
  times that of the whole eigenvector) has max |q| = 1 over the domain, real and positive at the
  point where |q| is largest. That maximum is the maximum of the spectral expansion of q, found
  between the grid points (Newton on |q|^2 from the largest grid values, exact evaluation of the
  expansion and of its derivatives, walls included), not the largest grid value: the grid maximum
  misses it by the sampling error of the grid, so the same converged mode at N and N + 1 differed
  by that factor (5e-3 at N = 24, 2e-4 at N = 128 on the first heat mode, falling like 1/N^2).
  When |q| has several maxima of equal height (within ``PEAK_TIE_REL`` = 1e-6: an odd mode, the
  heat mode cos(3 pi z / 2)), the phase is set at the one of smallest coordinate (first axis
  first), so the sign does not follow rounding. Along a periodic axis where |q| is constant (a
  single travelling wave exp(+-i k x): one complex Fourier wavenumber, or one cos/sin pair whose
  exp(i k x) or exp(-i k x) part is below ``PEAK_TIE_REL`` of the other), the phase is that of q
  at the start of the period, at the maximum over the other axes; there max |q| = 1 holds to
  ``PEAK_TIE_REL``. Normalised this way, two resolutions or two codes give the same mode to the
  accuracy of the eigenvector, provided that accuracy is better than ``PEAK_TIE_REL`` and the mode
  has at most ``PEAK_CANDIDATES`` maxima of equal height; two maxima whose heights differ by about
  ``PEAK_TIE_REL`` may still be decided differently at two resolutions. The other unknowns get the
  same complex factor (the relative amplitudes and phases of the mode are unchanged). On a basis
  without an exact point evaluation the largest grid value is used, and ``norm_field`` (printed by
  ``explain()``) says so.
* the **values are complex**: for a mode exp(s t) (or exp(i alpha (x - c t))) the physical field
  is the real part of q(x) times the time factor. Along a real Fourier axis (cos/sin pairs) the
  group holds the cos and sin coefficients of one wavenumber, so the grid values already carry
  the x dependence; along a complex Fourier axis the grid values are q(z) exp(i k x).

Supported: plans of Cartesian geometries (Fourier and Chebyshev/Legendre/... axes, the native
``m.eigenvalues``, ``lin.eigenvalues`` and expert ``conatus.eigenvalues(plan, ...)``). Other
plans (disk, sphere, sine/cosine axes) refuse with the reason.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import InputTypeError, OptionError, UnsupportedError, did_you_mean

__all__ = ["EVPMode", "NORMALIZATION", "NORMALIZATION_ZERO_REL", "mode_of"]

_DOC = "docs/site/guide/dynamics/eigenvalues.md"

#: The declared normalisation of :meth:`EVPResult.mode` (printed by ``EVPMode.explain()``).
NORMALIZATION = ("max |q| = 1 for the first non-zero unknown (declaration order), the maximum of "
                 "its spectral expansion over the domain (between the grid points), real and "
                 "positive there (equal maxima: the one of smallest coordinate; a periodic axis "
                 "along which |q| is constant: the start of the period); the other unknowns "
                 "scaled by the same complex factor")
#: An unknown counts as zero for the normalisation when the largest |coefficient| it holds is
#: at most this fraction of the largest |coefficient| of the eigenvector (round-off of a field
#: that the mode does not excite, e.g. by symmetry: a 1e-17 residue was scaled to 1).
NORMALIZATION_ZERO_REL = 1e-10


class EVPMode:
    """One eigenfunction on the grid: ``mode["v"]`` / ``mode.grid("v")`` (complex grid values),
    ``mode.coeffs("v")``, ``mode.coordinate("y")``, ``mode.at("v", y=points)`` (exact
    spectral evaluation, walls included), ``mode.value``, ``mode.residual``, ``mode.names``,
    ``mode.explain()``."""

    def __init__(self, value: complex, residual: float, coeffs: dict[str, np.ndarray],
                 grids: dict[str, np.ndarray], coords: dict[str, np.ndarray], label: str,
                 norm_field: str, index: int) -> None:
        self.value = complex(value)
        self.residual = float(residual)
        self._coeffs, self._grids, self._coords = coeffs, grids, coords
        self.label, self.norm_field, self.index = label, norm_field, index
        self._bases: dict[str, Any] = {}           # coordinate name -> basis (set by mode_of)

    @property
    def names(self) -> list[str]:
        """The unknowns of the mode (tau variables left out)."""
        return list(self._grids)

    def _check(self, name: str) -> None:
        if name not in self._grids:
            raise InputTypeError(f"mode: {name!r} is not an unknown of this problem."
                                 + did_you_mean(name, self._grids),
                                 fix="unknowns: " + ", ".join(self._grids), doc=_DOC)

    def grid(self, name: str) -> np.ndarray:
        """Complex grid values of unknown ``name`` (components first for a vector); like every
        accessor of the mode, the caller's own array (review of the state audit: the mode's
        arrays were handed out, and the coordinates are shared by the modes of one result)."""
        self._check(name)
        return self._grids[name].copy()

    __getitem__ = grid

    def coeffs(self, name: str) -> np.ndarray:
        """Spectral coefficients of unknown ``name`` (the plan's layout, same normalisation)."""
        self._check(name)
        return self._coeffs[name].copy()

    def coordinate(self, name: str) -> np.ndarray:
        """Grid points of coordinate ``name`` matching :meth:`grid`."""
        if name not in self._coords:
            raise InputTypeError(f"mode.coordinate({name!r}): not a coordinate with a basis."
                                 + did_you_mean(name, self._coords),
                                 fix="coordinates: " + ", ".join(self._coords), doc=_DOC)
        return np.array(self._coords[name], copy=True)

    def at(self, name: str, **points: Any) -> np.ndarray:
        """Values of unknown ``name`` at chosen points of the non-periodic coordinate, by exact
        evaluation of its spectral expansion (the grid points of a
        Chebyshev axis do not reach the walls): ``mode.at("w", z=np.linspace(-0.5, 0.5, 101))``.
        The other coordinates stay on the grid of :meth:`grid` (same normalisation, same layout:
        components first, then the coordinates in order)."""
        from ..reference import transforms as T
        self._check(name)
        c = np.asarray(self._coeffs[name])
        names = list(self._coords)
        bad = [k for k in points if k not in names]
        if bad or not points:
            raise InputTypeError(f"mode.at({name!r}, {', '.join(f'{k}=...' for k in points)}): "
                                 "name the non-periodic coordinate" + (did_you_mean(bad[0], names)
                                                                       if bad else ""),
                                 fix=f"mode.at({name!r}, {names[-1]}=np.linspace(a, b, 101))",
                                 doc=_DOC)
        off = c.ndim - len(names)
        for ax, cname in enumerate(names):
            b = self._bases.get(cname)
            if cname in points:
                c = np.moveaxis(np.tensordot(_evaluation_matrix(b, np.atleast_1d(
                    np.asarray(points[cname], dtype=float)), cname), c, axes=(1, off + ax)),
                    0, off + ax)
            else:
                c = T.backward(c, b, axis=off + ax, dealias=False)
        return c

    def explain(self) -> str:
        """Eigenvalue, residual, unknowns, grid sizes and the normalisation."""
        sizes = ", ".join(f"{c}: {g.size}" for c, g in self._coords.items())
        return (f"EVPMode {self.index} [{self.label}]: eigenvalue {self.value:.12g}, residual "
                f"{self.residual:.1e}\n  unknowns: {', '.join(self.names)} (complex grid values "
                f"on the non-dealiased grid, {sizes}; tau variables left out)\n"
                f"  normalisation: {NORMALIZATION} (here: {self.norm_field})")

    def __repr__(self) -> str:
        return f"<EVPMode {self.index}: {self.value:.6g}, unknowns {', '.join(self.names)}>"


def _evaluation_matrix(b: Any, pts: np.ndarray, cname: str) -> np.ndarray:
    """Rows evaluating the expansion of basis ``b`` at the points ``pts`` (exact)."""
    from ..discretize.families import family_of
    from ..ir.bases import Chebyshev
    a, L = b.bounds[0], b.length
    if np.any(pts < a - 1e-12 * abs(L)) or np.any(pts > a + L + 1e-12 * abs(L)):
        raise OptionError(f"mode.at({cname}=...): points outside [{a:g}, {a + L:g}]",
                          fix=f"points in [{a:g}, {a + L:g}]", doc=_DOC)
    fam = family_of(b)
    if fam is not None and hasattr(fam, "interp_row"):
        return np.array([fam.interp_row(float(p)) for p in pts])
    if isinstance(b, Chebyshev) and getattr(b, "map", None) is None:
        t = np.clip(2 * (pts - a) / L - 1, -1.0, 1.0)
        return np.polynomial.chebyshev.chebvander(t, b.size - 1)
    raise UnsupportedError(f"mode.at({cname}=...) on a {type(b).__name__} axis",
                           why="exact evaluation is implemented for the non-periodic bases "
                               "(Chebyshev, Legendre, Jacobi, compound, Hermite, Laguerre)",
                           fix=f"mode.grid(name) and mode.coordinate({cname!r}) (grid values)",
                           doc=_DOC)


def _tau_names(plan: Any) -> set[str]:
    """Names of the tau variables of the plan's problem: every field lifted by a ``lift(...)``
    term of an equation (structural: expert taus may have any name), and the native layer's
    reserved ``tau_*`` names (its gauge taus enter without a lift; ``dtau_*`` once linearized;
    a native unknown cannot take these names)."""
    from ..ir.expr_calculus import Lift
    out = set()
    for eq in getattr(plan.problem, "equations", ()):
        for side in (eq.lhs, eq.rhs):
            for e in side.walk():
                if isinstance(e, Lift):
                    out |= {f.name for f in e.args[0].free_fields()}
    out |= {v.name for v in plan.variables
            if v.name.startswith("tau_") or v.name.startswith("dtau_")}
    return out


def _unpack(plan: Any, group: Any, x: np.ndarray) -> dict[str, np.ndarray]:
    """Full coefficient arrays of every variable from one group vector (full space)."""
    from ..discretize.plan import _comps
    coords = plan.domain.coordsys.coords
    zc = plan.layout.zcoord
    fax = [coords.index(d.coord) for d in plan.layout.fdirs]
    out = {}
    for v, vl in zip(plan.variables, plan.var_layouts(group), strict=True):
        arr = np.zeros(plan._grid_shape(v.domain, v.tensorsig), dtype=complex)
        fidx = plan.layout.fourier_indices(vl.fdep, group)
        for ci, c in enumerate(_comps(v.tensorsig)):
            r0 = vl.offset + ci * vl.block
            for fj, fi in enumerate(fidx):
                idx = list(c) + [0] * len(coords)
                for a, j in zip(fax, fi, strict=True):
                    idx[len(c) + a] = j
                if vl.zdep:
                    idx[len(c) + coords.index(zc)] = slice(None)
                    arr[tuple(idx)] = x[r0 + fj * vl.nz: r0 + (fj + 1) * vl.nz]
                else:
                    arr[tuple(idx)] = x[r0 + fj]
        out[v.name] = arr
    return out


def mode_of(res: Any, i: int) -> EVPMode:
    """The :class:`EVPMode` of mode ``i`` of the result ``res`` (see the module docstring)."""
    ctx = getattr(res, "context", None)
    if res.vectors is None or ctx is None:
        raise UnsupportedError(
            f"mode({i}): this eigenvalue result carries no eigenvectors with their layout",
            why="the eigenfunctions are unpacked from the group system of the plan that produced "
                "them; results gathered over several groups (sine/cosine axes) or built by hand "
                "keep only the eigenvalues",
            fix="m.eigenvalues(N, ...) / lin.eigenvalues(N, k=...) on a Cartesian geometry, or "
                "the expert conatus.eigenvalues(plan, group)", doc=_DOC)
    if not isinstance(i, (int, np.integer)) or isinstance(i, bool):
        raise InputTypeError(f"mode({i!r}): an integer index into res.values",
                             fix="i = int(res.values.imag.argmax())", doc=_DOC)
    n = res.values.size
    if not -n <= i < n:
        raise OptionError(f"mode({i}): the result has {n} mode(s)", fix=f"0 <= i < {n}",
                          doc=_DOC)
    plan, group, reduced, rename = ctx
    if not hasattr(plan, "var_layouts") or not hasattr(plan.layout, "fourier_indices"):
        raise UnsupportedError(f"mode({i}) on a {type(plan).__name__}",
                               why="the eigenfunction unpacking is implemented for Cartesian "
                                   "plans (Fourier x one non-periodic axis)",
                               fix="res.vectors[:, i] holds the raw coefficient column", doc=_DOC)
    x = np.asarray(res.vectors[:, i])
    if reduced:                                    # symmetry subspace -> full group vector
        x = plan.embed(x, group)
    coeffs = {}
    taus = _tau_names(plan)
    for name, c in _unpack(plan, group, x).items():
        if name in taus:
            continue                               # tau variables are not part of the mode
        coeffs[rename.get(name, name)] = c
    inv = {rename.get(n_, n_): n_ for n_ in (v.name for v in plan.variables)}
    grids = {k: plan.to_grid(inv[k], c) for k, c in coeffs.items()}
    # declared normalisation (NORMALIZATION)
    norm_field, scale = "all unknowns zero", 1.0 + 0j
    cmax = max((float(np.abs(c).max()) for c in coeffs.values() if c.size), default=0.0)
    bases = [plan.domain.basis(c) for c in plan.domain.coordsys.coords]
    for k, g in grids.items():
        j = int(np.argmax(np.abs(g)))
        peak = g.flat[j]
        if abs(peak) > 0 and float(np.abs(coeffs[k]).max()) > NORMALIZATION_ZERO_REL * cmax:
            found, amp, why = _continuous_peak(coeffs[k], g, bases)
            # amp is the maximum of the expansion (at or above every grid value; on a flat
            # periodic axis to PEAK_TIE_REL, where the phase point is the start of the period)
            if found is not None and abs(found) > 0 and amp >= abs(peak) * (1 - PEAK_TIE_REL):
                norm_field, scale = (f"{k}, max |{k}| = 1 at the maximum of its expansion "
                                     "(between the grid points), phase there (ties by position, "
                                     "flat periodic axes at their start)"), \
                    1.0 / (amp * found / abs(found))
            else:
                norm_field, scale = (f"{k}, max |{k}| = 1 at its largest grid value ({why})",
                                     1.0 / peak)
            break
    coeffs = {k: c * scale for k, c in coeffs.items()}
    grids = {k: g * scale for k, g in grids.items()}
    coords = {}
    from ..reference import transforms as T
    for c in plan.domain.coordsys.coords:
        b = plan.domain.basis(c)
        if b is not None:
            coords[c.name] = np.asarray(T.grid(b, dealias=False))
    md = EVPMode(res.values[i], res.residuals[i], coeffs, grids, coords, res.label,
                 norm_field, int(i))
    md._bases = {c.name: plan.domain.basis(c) for c in plan.domain.coordsys.coords
                 if plan.domain.basis(c) is not None}
    return md



# ------------------------------------------------------------------------------------------------
# the maximum of |q| between the grid points (7C-1)
# ------------------------------------------------------------------------------------------------

#: Largest number of grid local maxima of |q| refined by Newton (those within PEAK_CANDIDATE_REL of
#: the largest grid value, largest first). Up to this many maxima of equal height are told apart
#: by position; a mode with more equal maxima may pick among them by its grid values.
PEAK_CANDIDATES = 16
#: Grid local maxima below this fraction of the largest grid value are not refined.
PEAK_CANDIDATE_REL = 0.5
#: The point evaluation must reproduce the grid value at the starting point to this relative
#: accuracy, else the grid maximum is kept (a basis whose layout is not the one assumed here).
PEAK_CHECK_REL = 1e-9
#: Two refined maxima within this relative amount of the largest are a tie, decided by position
#: (smallest coordinate, first axis first), not by rounding: above the accuracy of an eigenvector
#: (review r052h_adv, 1a: at 1e-12 the odd Orr-Sommerfeld modes and the heat modes n = 3, 4
#: flipped sign between resolutions, following which of two equal maxima won by rounding). The
#: same bound says when a periodic axis carries a single travelling wave (|q| constant along it).
PEAK_TIE_REL = 1e-6
#: Two maxima closer than this fraction of the length of an axis have the same coordinate on it
#: (the position of a maximum is known to about the square root of the rounding of |q|).
PEAK_COORD_REL = 1e-6
#: A grid maximum whose grid value is below (1 - this) times the best refined maximum is not
#: refined: between two grid points |q| exceeds its grid values by far less on any resolved mode
#: (cos(pi / 4) = 0.71 would need two points per half-wavelength).
PEAK_SKIP_REL = 0.25
#: Newton stops when its step is below this fraction of the local grid spacing on every axis: the
#: value at a maximum is second order in the position, so 1e-8 leaves |q| exact to rounding.
PEAK_STEP_REL = 1e-8


class _Axis:
    """Exact evaluation of one axis of a mode: rows(s, d) of the d-th derivative in the axis
    parameter s, the grid of s, its bounds (None: periodic), and whether |q| varies along it."""

    def __init__(self, b: Any, n: int) -> None:
        from ..discretize.families import family_of
        from ..ir.bases import Chebyshev, ComplexFourier, RealFourier
        from ..reference import transforms as T
        self.n, self.kind = n, None
        fam = family_of(b)
        if fam is not None and hasattr(fam, "evaluation_row"):
            g = np.asarray(T.grid(b, dealias=False), dtype=float)
            a, L = (float(b.bounds[0]), float(b.length)) if getattr(b, "bounds", None) is not None \
                and np.isfinite(float(b.length)) else (float(g.min()), float(g.max() - g.min()))
            self.kind, self.fam, self.grid, self.lo, self.hi = "family", fam, g, a, a + L
            self.a, self.L = a, L
        elif isinstance(b, (RealFourier, ComplexFourier)):
            self.kind = "complex" if isinstance(b, ComplexFourier) else "real"
            self.a, self.L = float(b.bounds[0]), float(b.length)
            self.grid = np.asarray(T.grid(b, dealias=False), dtype=float)
            self.lo = self.hi = None
        elif isinstance(b, Chebyshev):
            M = b.size
            self.kind = "cheb"
            self.grid = -np.cos(np.pi * (np.arange(M) + 0.5) / M)     # s = t in [-1, 1], maps too
            self.lo, self.hi = -1.0, 1.0
            self.a, self.L = -1.0, 2.0
        self.ok = self.kind is not None and self.grid.size == n

    def rows(self, s: float, d: int) -> np.ndarray:
        n = self.n
        if self.kind == "family":
            return np.asarray(self.fam.evaluation_row(0, float(s), d), dtype=float)
        if self.kind == "cheb":
            from ..discretize.ultraspherical import basis_values
            return np.asarray(basis_values(n, 0, float(np.clip(s, -1.0, 1.0)), d), dtype=float)
        w = 2 * np.pi / self.L
        x = float(s) - self.a
        K = n // 2
        if self.kind == "complex":
            k = np.zeros(n)
            k[:K] = np.arange(K)
            k[K + 1:] = np.arange(K + 1, n) - n
            r = (1j * k * w) ** d * np.exp(1j * k * w * x)
            r[K] = 0.0
            return r
        r = np.zeros(n, dtype=complex)
        r[0] = 1.0 if d == 0 else 0.0
        j = np.arange(1, K)
        e = (1j * j * w) ** d * np.exp(1j * j * w * x)       # d^d/dx^d of exp(i k x)
        r[2:n:2][:j.size] = e.real                           # cos
        r[3:n:2][:j.size] = -e.imag                          # -sin
        return r.real

    def flat(self, c: np.ndarray, axis: int) -> bool:
        """|q| does not depend on this coordinate (to PEAK_TIE_REL): only the constant coefficient
        along it, or a single travelling wave exp(+-i k x) on a periodic axis (one complex Fourier
        wavenumber; on a real Fourier axis one cos/sin pair whose exp(i k x) or exp(-i k x) part
        is below PEAK_TIE_REL of the other)."""
        C = np.moveaxis(c, axis, 0).reshape(c.shape[axis], -1)
        A = np.abs(C).max(axis=1)
        top = float(A.max(initial=0.0))
        if not top > 0:
            return True
        used = np.flatnonzero(A > PEAK_TIE_REL * top)
        if used.size == 1 and used[0] == 0:
            return True
        if self.kind == "complex":
            return used.size == 1
        if self.kind == "real":
            waves = {int(u) // 2 for u in used}
            if len(waves) != 1 or 0 in waves:
                return False
            k = waves.pop()
            al, be = C[2 * k], C[2 * k + 1] if 2 * k + 1 < C.shape[0] else np.zeros_like(C[0])
            up, dn = float(np.abs(al + 1j * be).max()), float(np.abs(al - 1j * be).max())
            return min(up, dn) <= PEAK_TIE_REL * max(up, dn)
        return False

    def position(self, s: float) -> float:
        """The coordinate s, on a periodic axis brought into [a, a + L) (a point within
        PEAK_COORD_REL L of a + L is a)."""
        if self.lo is not None:
            return float(s)
        x = (float(s) - self.a) % self.L
        if self.L - x <= PEAK_COORD_REL * self.L:
            x = 0.0
        return self.a + x


def _contract(c: np.ndarray, rows: list[np.ndarray]) -> complex:
    v = c
    for r in reversed(rows):
        v = v @ r
    return complex(v)


def _continuous_peak(c: np.ndarray, g: np.ndarray, bases: list
                     ) -> tuple[complex | None, float, str]:
    """(value of q at the phase point, max |q| over the domain, "") by Newton on |q|^2 from the
    largest grid local maxima, with exact evaluation of the expansion; (None, nan, reason) when
    an axis has no exact point evaluation here (the caller keeps the grid maximum).

    The phase point is the maximum of |q|; maxima of equal height (within PEAK_TIE_REL) are told
    apart by position, the smallest coordinate on the first axis where they differ (by more than
    PEAK_COORD_REL of its length), so the choice does not follow rounding. Along an axis where
    |q| is constant (:meth:`_Axis.flat`) the phase point is at the start of the axis (the left
    end of a period), not wherever Newton stops on a flat |q|."""
    nd = len(bases)
    if any(b is None for b in bases) or c.ndim < nd:
        return None, float("nan"), "no exact point evaluation on an axis without a basis"
    off = c.ndim - nd
    axes = [_Axis(b, c.shape[off + a]) for a, b in enumerate(bases)]
    if not all(ax.ok for ax in axes):
        return None, float("nan"), "no exact point evaluation on this basis"
    A = np.abs(g)
    m = float(A.max())
    # grid local maxima (periodic wrap on Fourier axes), largest first, ties by grid order
    loc = A >= PEAK_CANDIDATE_REL * m
    for a, ax in enumerate(axes):
        ia = off + a
        for sh in (1, -1):
            nb = np.roll(A, sh, axis=ia)
            if ax.lo is not None:                       # no wrap across the walls
                idx = [slice(None)] * A.ndim
                idx[ia] = 0 if sh == 1 else -1
                nb[tuple(idx)] = -np.inf
            loc &= A >= nb
    cand = np.flatnonzero(loc)
    order = np.lexsort((cand, -np.round(A.flat[cand] / m, 12)))
    found = []                                          # (|q|, position, q)
    seen = set()
    flat_of: dict = {}
    for fi in cand[order]:
        if len(found) >= PEAK_CANDIDATES:
            break
        ix = np.unravel_index(int(fi), A.shape)
        if found and A[ix] < (1 - PEAK_SKIP_REL) * max(f[0] for f in found):
            # candidates come by decreasing grid value: one this far below the best maximum
            # cannot reach it between the grid points
            break
        comp = c[ix[:off]] if off else c
        key_c = ix[:off]
        if key_c not in flat_of:
            flat_of[key_c] = [axes[a].flat(comp, a) for a in range(nd)]
        frozen = flat_of[key_c]
        # one candidate per position on the axes that are not flat
        key = key_c + tuple(ix[off + a] for a in range(nd) if not frozen[a])
        if key in seen:
            continue
        seen.add(key)
        s0 = np.array([axes[a].grid[ix[off + a]] for a in range(nd)], dtype=float)
        q0 = _contract(comp, [axes[a].rows(s0[a], 0) for a in range(nd)])
        if abs(q0 - g[ix]) > PEAK_CHECK_REL * m:
            return None, float("nan"), "the point evaluation does not reproduce the grid values"
        if any(frozen):                                 # flat axes: the start of the axis
            s0 = np.array([axes[a].a if frozen[a] else s0[a] for a in range(nd)], dtype=float)
            q0 = _contract(comp, [axes[a].rows(s0[a], 0) for a in range(nd)])
        s, q = _newton_peak(comp, axes, s0, q0, frozen)
        found.append((abs(q), tuple(ix[:off]) + tuple(axes[a].position(s[a]) for a in range(nd)),
                      q))
    if not found:
        return None, float("nan"), "no grid maximum"
    amp = max(f[0] for f in found)
    tied = [f for f in found if f[0] >= amp * (1 - PEAK_TIE_REL)]

    def before(u, v):
        """u comes before v: component index first, then the first coordinate that differs."""
        for k, (x, y) in enumerate(zip(u[1], v[1], strict=True)):
            if k < off:
                if x != y:
                    return x < y
                continue
            ax = axes[k - off]
            if abs(x - y) > PEAK_COORD_REL * abs(ax.L):
                return x < y
        return False
    best = tied[0]
    for f in tied[1:]:
        if before(f, best):
            best = f
    return best[2], float(amp), ""


def _newton_peak(comp: np.ndarray, axes: list, s0: np.ndarray, q0: complex,
                 frozen: list[bool]) -> tuple[np.ndarray, complex]:
    """Maximum of F = |q(s)|^2 near s0: Newton with the exact gradient and Hessian on the axes
    that are not frozen, steps limited to the local grid spacing, kept only when F grows, bounded
    axes clamped to their ends (a maximum at a wall is found there)."""
    nd = len(axes)
    free0 = [a for a in range(nd) if not frozen[a]]
    if not free0:
        return s0, q0
    hs = []
    for a in range(nd):
        gr = axes[a].grid
        j = int(np.argmin(np.abs(gr - s0[a])))
        nb = [abs(gr[k] - gr[j]) for k in (j - 1, j + 1) if 0 <= k < gr.size]
        hs.append(max(nb) if nb else 1.0)
    hs = np.array(hs)

    def value(s):
        return _contract(comp, [axes[a].rows(s[a], 0) for a in range(nd)])

    def derivs(s):
        R = [[axes[a].rows(s[a], d) for d in range(3)] for a in range(nd)]
        def q(alpha):
            return _contract(comp, [R[a][alpha[a]] for a in range(nd)])
        z = [0] * nd
        q_ = q(z)
        g1 = np.zeros(nd, dtype=complex)
        H2 = np.zeros((nd, nd), dtype=complex)
        for a in free0:
            al = list(z)
            al[a] = 1
            g1[a] = q(al)
        for i, a in enumerate(free0):
            for b in free0[i:]:
                al = list(z)
                al[a] += 1
                al[b] += 1
                H2[a, b] = H2[b, a] = q(al)
        grad = 2 * (np.conj(q_) * g1).real
        H = 2 * (np.conj(g1)[:, None] * g1[None, :] + np.conj(q_) * H2).real
        return q_, grad, H

    s, q = s0.astype(float).copy(), q0
    F = abs(q) ** 2
    for _it in range(60):
        q, grad, H = derivs(s)
        F = abs(q) ** 2
        free = [a for a in free0 if not (axes[a].lo is not None and (
            (s[a] <= axes[a].lo and grad[a] < 0) or (s[a] >= axes[a].hi and grad[a] > 0)))]
        if not free:
            break
        g_f = grad[free]
        H_f = H[np.ix_(free, free)]
        try:
            ev = np.linalg.eigvalsh(H_f)
            step = -np.linalg.solve(H_f, g_f) if ev.max() < 0 else None
        except np.linalg.LinAlgError:
            step = None
        if step is None:                                 # not concave here: a short climb
            step = 0.25 * np.sign(g_f) * hs[free]
        lim = np.abs(step) / hs[free]
        if lim.max() > 1:
            step = step / lim.max()
        t = 1.0
        improved = False
        if (np.abs(step) / hs[free]).max() <= PEAK_STEP_REL:
            break                                        # converged: the step is below the bound
        for _ in range(40):
            sn = s.copy()
            sn[free] += t * step
            for a in free:
                if axes[a].lo is not None:
                    sn[a] = min(max(sn[a], axes[a].lo), axes[a].hi)
            qn = value(sn)
            if abs(qn) ** 2 >= F:
                improved = True
                break
            t *= 0.5
            if t * (np.abs(step) / hs[free]).max() <= PEAK_STEP_REL:
                break
        if not improved:
            break
        moved = np.abs(sn - s)[free] / hs[free]
        s, q = sn, qn
        if moved.max() <= PEAK_STEP_REL:
            break
    return s, q
