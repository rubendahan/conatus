"""NumPy reference evaluator (embryo of the reference backend, ROADMAP strategy 3).

Evaluates an IR expression on the collocation grid of its domain, with dense,
obviously-correct operations (FFT for Fourier, Vandermonde solves for
Chebyshev). It is an **oracle for tests**, not a solver: no dealiasing, no
sparsity, O(N^3) Chebyshev transforms. Supported bases: RealFourier,
ComplexFourier, Chebyshev (also mapped), and the bases of ``discretize.families`` (Legendre,
Jacobi, Gegenbauer, Hermite, Laguerre, compound Chebyshev) through their own N-point transforms.

Array convention: tensor component axes first, then one axis per coordinate of
the coordinate system, of length N if the domain has a basis there and 1
otherwise (so reduced domains broadcast naturally).
"""
from __future__ import annotations

import linecache
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial import chebyshev as C

from ..ir import expr as E
from ..ir.bases import Basis, Chebyshev, ComplexFourier, RealFourier
from ..ir.coords import Coordinate
from ..ir.domain import Domain
from ..errors import EquationError, InputTypeError, OptionError
from .._repr import compact_repr
from .transforms import _family as _fam

__all__ = ["FieldData", "ReferenceEvaluator", "evaluate"]

LAYOUTS = ("grid", "coeff")


def _inexact(a):
    """``a`` as float (complex if it holds complex values) when it is an integer, boolean or object
    value: int64 sums, products and powers wrap around silently (5e18 + 5e18, 10**10 squared), and
    a Python int of 2**63 or more or a Fraction gives an object array that ``np.isfinite`` cannot
    test. Applied where a number enters an evaluation (field data, parameters, the values of a
    user function), so no integer arithmetic runs after it. Float and complex values are returned
    unchanged, scalars stay scalars."""
    arr = np.asarray(a)
    if arr.dtype.kind not in "biuO":
        return a
    try:
        try:
            out = arr.astype(float)
        except TypeError:                   # an object array holding complex values
            out = arr.astype(complex)
    except OverflowError:                   # a Python int beyond the float range (10**400)
        raise OptionError("a number of the expression is beyond the float range: refused, not clipped",
                          fix="rescale the parameter or the data (values are never clipped)") from None
    return out if isinstance(a, np.ndarray) else out[()]


def _exponent(p):
    """The exponent of a Power as a Python int (exact integer powers, below 2**53) or float/complex:
    a Fraction or an object exponent would make an object array."""
    if isinstance(p, numbers.Integral) and abs(int(p)) < 2 ** 53:
        return int(p)
    if isinstance(p, numbers.Real):
        return float(p)
    return complex(p)


@dataclass(frozen=True)
class FieldData:
    """Numerical values of a Field, with an explicit layout (never an implicit state)."""
    __repr__ = compact_repr   # one line, arrays by shape

    field: E.Field
    data: np.ndarray
    layout: str = "grid"

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise OptionError(f"layout must be one of {LAYOUTS}", fix="layout='grid' or layout='coeff'")

    def explain(self) -> str:
        """Field name, array shape and dtype, declared layout."""
        return (f"FieldData of '{self.field.name}': array {tuple(np.shape(self.data))} "
                f"{np.asarray(self.data).dtype}, layout '{self.layout}' (declared, never inferred)")


def stacked(raw: Any) -> np.ndarray:
    """What a function of the grid gave as one array: the components of a list, ``[r*sin(theta), 0, 0]``, broadcast together."""
    return np.stack(np.broadcast_arrays(*raw)) if isinstance(raw, (tuple, list)) and len(raw) else np.asarray(raw)


def _written(f: Any) -> tuple[str, str] | None:
    """(arguments, value) of the function ``f`` as the user wrote it: the body of a lambda, the call of a named function. None
    when this cannot be read (a function typed in an interpreter that keeps no text, one with bound arguments)."""
    if getattr(f, "__qualname__", "").startswith("_on_all_grids."):      # lambda z: ... of a box in (x, z)
        f = next((c.cell_contents for c in f.__closure__ or () if callable(c.cell_contents)), None)
    code = getattr(f, "__code__", None)
    if code is None or code.co_flags & 0x0C or getattr(f, "__self__", None) is not None:       # *args, **kwargs, a method
        return None
    names = ", ".join(code.co_varnames[:code.co_argcount])
    if f.__name__ != "<lambda>":
        return names, f"{f.__name__}({names})"
    places = [p for p in code.co_positions() if None not in p and p[1] > 0 and p[3] > 0]
    lines = {p[0] for p in places} | {p[1] for p in places}
    if len(lines) != 1:                          # over several lines, or without positions
        return None
    line = linecache.getline(code.co_filename, lines.pop()).encode()
    text = line[min(p[2] for p in places):max(p[3] for p in places)].decode(errors="replace").strip()
    return (names, text) if text else None


def on_grid(raw: Any, rank: int, shape: tuple, what: Any, source: Any = None, layout: str = "grid") -> np.ndarray:
    """What the function ``source`` of the given field ``what`` (or its name), or its array of values, gave, on
    ``shape`` (the components first). The components of a vector may have different shapes, ``[r*sin(theta), 0, 0]``: each is broadcast to the grid; an
    array that holds the components alone, ``np.array([1, 0])``, is a uniform vector. Another number of components is refused,
    one value for all of them included (it was copied into each); zero is zero for all. With one coordinate a vector has one
    component, and one value is that component. ``layout="coeff"``: coefficients, where a number is not a uniform field."""
    grid, points = shape[rank:], layout == "grid"
    if rank == 0:
        return np.broadcast_to(np.asarray(raw), shape)
    if rank == 1 and isinstance(raw, (tuple, list)):
        if len(raw) == shape[0]:
            return np.stack([np.broadcast_to(np.asarray(c), grid) for c in raw])
        got = f"{len(raw)} component{'s' if len(raw) > 1 else ''}"
    else:
        a = np.asarray(raw)
        if a.ndim == len(shape) and a.shape[:rank] == shape[:rank]:
            return np.broadcast_to(a, shape)
        if points and a.shape == shape[:rank]:
            return np.broadcast_to(a.reshape(a.shape + (1,) * len(grid)), shape)
        if points and all(n == 1 for n in shape[:rank]) and a.ndim <= len(grid):
            return np.broadcast_to(a, shape)
        if a.dtype.kind in "biufc" and not np.any(a):
            return np.zeros(shape, dtype=a.dtype)
        number = a.ndim == 0 and a.dtype.kind in "biufc"
        got = f"an array of shape {a.shape}" if a.ndim else "one number" if number else f"a {type(raw).__name__}"
    name, coords = (what, None) if isinstance(what, str) else (f"data for {what.name}", ", ".join(what.tensorsig[0].names))
    parts, own = [f"f{i + 1}" for i in range(shape[0])], None
    if rank == 1 and not isinstance(raw, (tuple, list)) and (number or a.ndim == len(grid)):
        own = (coords, repr(a[()].item())) if number else _written(source)
    if own:
        parts = [own[1]] + ["0"] * (shape[0] - 1)
    writing = (f"lambda {own[0]}: " if own and own[0] else "") + f"[{', '.join(parts)}]"
    count = " x ".join(str(n) for n in shape[:rank])
    raise InputTypeError(
        f"{name}: {count} components are needed, {got} given",
        why="one value for all the components would be copied into each of them, which is rarely the field meant",
        fix=(f"one value per component, zeros included: {writing}" + (" for the first component alone" if own else "") if rank == 1 else
             f"an array whose first axes are the components, of shape {shape}"))


def _is_fourier(b: Basis) -> bool:
    return isinstance(b, (RealFourier, ComplexFourier))


def _nodes(b: Basis) -> np.ndarray:
    a, L, N = b.bounds[0], b.length, b.size
    fam = _fam(b)
    if fam is not None:             # Hermite / Laguerre / compound: their N-point Gauss grid
        return fam.grid(dealias=False)
    if _is_fourier(b):
        return a + L * np.arange(N) / N
    if isinstance(b, Chebyshev):
        t = -np.cos(np.pi * (np.arange(N) + 0.5) / N)  # Gauss–Chebyshev, ascending
        if getattr(b, "map", None) is not None:        # mapped basis: physical y = m(xi)
            return b.map.y(t)
        return a + (t + 1) * L / 2
    raise NotImplementedError(f"reference evaluator: {type(b).__name__} not supported yet")


def _tnodes(b: Basis) -> np.ndarray:
    """Chebyshev nodes in the computational coordinate t in [-1, 1] (xi for a mapped basis)."""
    if getattr(b, "map", None) is not None:
        return -np.cos(np.pi * (np.arange(b.size) + 0.5) / b.size)
    return 2 * (_nodes(b) - b.bounds[0]) / b.length - 1


class ReferenceEvaluator:
    """Grid evaluator over a global domain (union of all node domains)."""

    def __init__(self, domain: Domain, perturb: Callable | None = None) -> None:
        self.domain = domain
        #: ``perturb(values, rank)`` applied to every node (discretize.rounding), or None
        self.perturb = perturb
        self.coords = domain.coordsys.coords
        self.ndim = len(self.coords)

    def explain(self) -> str:
        """The basis of each coordinate and how it is evaluated."""
        parts = []
        for c in self.coords:
            b = self.domain.basis(c) if self.domain.has(c) else None
            parts.append(f"{c.name}: " + ("constant" if b is None else
                                          f"{type(b).__name__}(N={b.size}) on {b.bounds}"))
        return ("ReferenceEvaluator (dense NumPy oracle, test use only; Fourier by FFT, Chebyshev "
                "by Vandermonde on Gauss–Chebyshev nodes): " + "; ".join(parts))

    def _basis(self, coord: Coordinate) -> Basis:
        """The basis of the evaluation domain along ``coord``; a typed refusal when it has none (an
        expression on a larger domain than the one given: integ(b, z) evaluated on a domain without
        z raised a bare AttributeError)."""
        b = self.domain.basis(coord) if self.domain.has(coord) else None
        if b is None:
            raise EquationError(
                f"the evaluation domain has no basis along {coord.name}",
                why="the expression has a term along this coordinate (a field, an integral, a trace "
                    "or a derivative): its grid is not known on this domain",
                fix="evaluate on a domain that holds every coordinate of the expression (by default "
                    "the union of the domains of its terms: evaluate(e, data) without domain=)")
        return b

    # grids ------------------------------------------------------------------
    def grid(self, coord: Coordinate) -> np.ndarray:
        """Nodes of ``coord``, shaped to broadcast along its axis."""
        b = self._basis(coord)
        i = self.coords.index(coord)
        shape = [1] * self.ndim
        shape[i] = b.size
        return _nodes(b).reshape(shape)

    def shape_of(self, e: E.Expr) -> tuple[int, ...]:
        """Array shape of ``e``: tensor component axes, then one axis per coordinate (1 if absent)."""
        comps = tuple(cs.dim for cs in e.tensorsig)
        grid = tuple(self._basis(c).size if (e.domain is not None and e.domain.has(c))
                     else 1 for c in self.coords)
        return comps + grid

    # 1D kernels along an axis --------------------------------------------------
    def _axis(self, coord: Coordinate, rank: int) -> int:
        return rank + self.coords.index(coord)

    def _cheb_coeffs(self, f: np.ndarray, b: Basis, axis: int) -> np.ndarray:
        t = _tnodes(b)
        V = C.chebvander(t, b.size - 1)
        fm = np.moveaxis(f, axis, 0)
        c = np.linalg.solve(V, fm.reshape(b.size, -1)).reshape(fm.shape)
        return c  # coefficient axis first

    def _cheb_eval(self, c: np.ndarray, b: Basis, axis: int) -> np.ndarray:
        t = _tnodes(b)
        V = C.chebvander(t, c.shape[0] - 1)
        out = (V @ c.reshape(c.shape[0], -1)).reshape((b.size,) + c.shape[1:])
        return np.moveaxis(out, 0, axis)

    def _fourier_coeffs(self, f: np.ndarray, b: Basis, axis: int) -> tuple[np.ndarray, np.ndarray]:
        N = b.size
        fh = np.fft.fft(f, axis=axis) / N
        k = np.fft.fftfreq(N, 1.0 / N) * 2 * np.pi / b.length
        if N % 2 == 0:
            k[N // 2] = 0.0
            sl = [slice(None)] * f.ndim
            sl[axis] = N // 2
            fh[tuple(sl)] = 0.0  # drop the Nyquist mode (ambiguous derivative)
        return fh, k

    def _bshape(self, v: np.ndarray, axis: int, ndim: int) -> np.ndarray:
        shape = [1] * ndim
        shape[axis] = v.size
        return v.reshape(shape)

    def _stopped(self, c: np.ndarray, pieces: tuple | None = None) -> np.ndarray:
        """The series of a value to differentiate, with what it loses by stopping there when that is asked for."""
        return c if self.perturb is None else self.perturb.stopped(c, pieces=pieces)

    def _diff(self, f: np.ndarray, coord: Coordinate, rank: int, order: int = 1) -> np.ndarray:
        axis = self._axis(coord, rank)
        if f.shape[axis] == 1:
            return np.zeros_like(f)
        b = self._basis(coord)
        if _is_fourier(b):
            fh, k = self._fourier_coeffs(f, b, axis)
            out = np.fft.ifft(fh * self._bshape((1j * k) ** order, axis, f.ndim), axis=axis)
            out = out * b.size
            return out.real if np.isrealobj(f) else out
        fam = _fam(b)
        if fam is not None:
            c = fam.forward(f, axis, dealias=False)
            c = self._stopped(np.moveaxis(c, axis, 0), getattr(fam, "sizes", None))
            for _ in range(order):
                c = fam.diff_coeffs(c)
            return fam.backward(np.moveaxis(c, 0, axis), axis, dealias=False)
        if getattr(b, "map", None) is not None:       # chain rule d/dy = mu(xi) d/dxi, per order
            mu = self._bshape(b.map.metric(_tnodes(b)), axis, f.ndim)
            for _ in range(order):
                f = mu * self._cheb_eval(C.chebder(self._stopped(self._cheb_coeffs(f, b, axis)), axis=0), b, axis)
            return f
        c = self._stopped(self._cheb_coeffs(f, b, axis))
        for _ in range(order):
            c = C.chebder(c, axis=0) * (2 / b.length)
        return self._cheb_eval(c, b, axis)

    def _integrate(self, f: np.ndarray, coord: Coordinate, rank: int) -> np.ndarray:
        axis = self._axis(coord, rank)
        b = self._basis(coord)
        if _is_fourier(b):
            return f.mean(axis=axis, keepdims=True) * b.length
        fam = _fam(b)
        if fam is not None:
            c = np.moveaxis(fam.forward(f, axis, dealias=False), axis, 0)
            return np.expand_dims(np.tensordot(fam.integ_weights(), c, axes=(0, 0)), axis)
        if getattr(b, "map", None) is not None:
            raise NotImplementedError(f"integration along the mapped interval {b.bounds}: not implemented")
        c = self._cheb_coeffs(f, b, axis)
        ci = C.chebint(c, axis=0)
        val = (C.chebval(1.0, ci) - C.chebval(-1.0, ci)) * b.length / 2
        return np.expand_dims(val, axis)

    def _interp(self, f: np.ndarray, coord: Coordinate, pos: float, rank: int,
                side: str | None = None) -> np.ndarray:
        axis = self._axis(coord, rank)
        b = self._basis(coord)
        fam = _fam(b)
        if fam is not None:
            c = np.moveaxis(fam.forward(f, axis, dealias=False), axis, 0)
            return np.expand_dims(np.tensordot(fam.interp_row(pos, side), c, axes=(0, 0)), axis)
        if _is_fourier(b):
            fh, k = self._fourier_coeffs(f, b, axis)
            ph = self._bshape(np.exp(1j * k * (pos - b.bounds[0])), axis, f.ndim)
            val = (fh * ph).sum(axis=axis, keepdims=True)
            return val.real if np.isrealobj(f) else val
        c = self._cheb_coeffs(f, b, axis)
        t = (b.map.xi_of(pos) if getattr(b, "map", None) is not None
             else 2 * (pos - b.bounds[0]) / b.length - 1)
        return np.expand_dims(C.chebval(t, c), axis)

    # evaluation -----------------------------------------------------------------
    def evaluate(self, e: E.Expr, bindings: Mapping[E.Field, Any],
                 params: Mapping[str, Any] | None = None) -> np.ndarray:
        """Grid values of ``e`` with the fields bound to arrays or FieldData (parameters by name)."""
        params = dict(params or {})
        cache: dict[E.Expr, np.ndarray] = {}

        def ev(x: E.Expr) -> np.ndarray:
            if x in cache:
                return cache[x]
            r = self._eval_node(x, ev, bindings, params)
            if self.perturb is not None:
                r = self.perturb(r, x.rank)
            cache[x] = r
            return r

        return ev(e)

    def _eval_node(self, x: E.Expr, ev, bindings, params) -> np.ndarray:
        r = x.rank
        if isinstance(x, E.Field):
            if x not in bindings:
                raise KeyError(f"no data bound for field {x.name}")
            d = bindings[x]
            if isinstance(d, FieldData):
                if d.layout != "grid":
                    raise NotImplementedError("reference evaluator takes grid-layout data only")
                d = d.data
            d = np.asarray(_inexact(np.asarray(d)))
            try:
                return np.broadcast_to(d, self.shape_of(x))
            except ValueError:
                raise OptionError(f"data for {x.name} has shape {d.shape}, not broadcastable to "
                                  f"{self.shape_of(x)}",
                                  fix="give the data on the field's grid (shape_of(field)) or a "
                                      "broadcastable array") from None
        if isinstance(x, E.Parameter):
            v = params.get(x.name, x.value)
            if v is None:
                from ..errors import ParameterError
                raise ParameterError(f"no value for parameter {x.name}",
                                     where=f"Parameter('{x.name}') in the evaluated expression",
                                     why="expressions are evaluated with numbers",
                                     fix=f"give it a value, Parameter('{x.name}', ...), or pass "
                                         f"params={{'{x.name}': ...}}")
            return np.asarray(_inexact(v))
        if isinstance(x, E.UnitVector):
            out = np.zeros((x.coordsys.dim,) + (1,) * self.ndim)
            out[x.index] = 1.0
            return out
        if isinstance(x, E.Constant):
            if x.rank:
                return np.zeros(tuple(cs.dim for cs in x.tensorsig) + (1,) * self.ndim)
            return np.asarray(x.value)
        if isinstance(x, E.Add):
            out = ev(x.args[0])
            for a in x.args[1:]:
                out = out + ev(a)
            return out
        if isinstance(x, E.Mul):
            out = np.asarray(1.0)
            for a in x.args:
                out = out * ev(a)
            return out
        if isinstance(x, E.Power):
            # as UnaryFunction below: a power that leaves the reals or overflows ((-1)**0.5, 0**-1)
            # is refused, not returned as NaN with a RuntimeWarning
            a = ev(x.args[0])           # float or complex: numbers are converted where they enter
            with np.errstate(all="ignore"):
                out = a ** _exponent(x.exponent)
            if not np.all(np.isfinite(out) | ~np.isfinite(a)):
                raise OptionError(f"{x}: non-finite values (a fractional power of a negative "
                                  "number, a negative power of zero, or overflow): refused, "
                                  "not clipped",
                                  fix="check the range of the base of the power in the expression "
                                      "(values are never clipped)")
            return out
        if isinstance(x, E.UnaryFunction):
            a = ev(x.args[0])
            with np.errstate(all="ignore"):
                out = _inexact(x.numpy_func(a))    # a user function may return integers or booleans
            if not np.all(np.isfinite(out)):
                raise OptionError(f"{x}: non-finite values (e.g. log/sqrt of a non-positive "
                                  "argument or overflow) — refused, not clipped",
                                  fix="check the argument range of log/sqrt/power in the expression (values "
                                      "are never clipped)")
            return out
        if isinstance(x, E.Conj):
            return np.conj(ev(x.args[0]))
        if isinstance(x, E.Component):
            return ev(x.args[0])[x.index]
        if isinstance(x, (E.Dot, E.Outer)):
            a, b = x.args
            A, B = ev(a), ev(b)
            if isinstance(x, E.Outer):
                return self._outer(A, a.rank, B, b.rank)
            dim = a.tensorsig[-1].dim
            out = 0
            for i in range(dim):
                out = out + self._outer(np.take(A, i, axis=a.rank - 1), a.rank - 1, B[i], b.rank - 1)
            return out
        if isinstance(x, E.Differentiate):
            return self._diff(ev(x.args[0]), x.coord, r)
        if isinstance(x, E.Gradient):
            f = ev(x.args[0])
            f = np.broadcast_to(f, self._full(f, x.args[0].rank))
            return np.stack([self._diff(f, c, x.args[0].rank) for c in x.coordsys.coords])
        if isinstance(x, E.Divergence):
            f = ev(x.args[0])
            cs = x.args[0].tensorsig[0]
            return sum(self._diff(f[i], c, r) for i, c in enumerate(cs.coords))
        if isinstance(x, E.Laplacian):
            f = ev(x.args[0])
            return sum(self._diff(f, c, r, order=2) for c in x.coordsys.coords)
        if isinstance(x, E.Curl):
            return self._curl(x, ev(x.args[0]))
        if isinstance(x, E.Integrate):
            f = ev(x.args[0])
            for c in x.coords:
                f = self._integrate(f, c, r)
            return f
        if isinstance(x, E.Interpolate):
            return self._interp(ev(x.args[0]), x.coord, x.position, r, getattr(x, "side", None))
        if isinstance(x, E.Lift):
            f = ev(x.args[0])
            b = x.basis
            axis = self._axis(b.coord, r)
            t = _tnodes(b)
            if getattr(x, "lam", 0):          # C^(lam)_{N+n}, standard Gegenbauer normalization
                from scipy.special import eval_gegenbauer
                vals = eval_gegenbauer(b.size + x.n, float(x.lam), t)
            else:
                coeffs = np.zeros(b.size + x.n + 1)
                coeffs[-1] = 1.0
                vals = C.chebval(t, coeffs)
            poly = self._bshape(vals, axis, max(f.ndim, r + self.ndim))
            return f * poly
        if isinstance(x, E.Cross):
            # an LBVP right-hand side with cross() raised NotImplementedError;
            # the frame is the one of the IR (cartesian_cross_table), as in the discretization
            from ..ir.expr_algebra import cartesian_cross_table
            a, b = ev(x.args[0]), ev(x.args[1])
            tab = cartesian_cross_table(x.tensorsig[0])
            shape = np.broadcast_shapes(a.shape[1:], b.shape[1:])
            out = np.zeros((3,) + shape, dtype=np.result_type(a, b))
            for (i, j), (k, sign) in tab.items():
                out[k] += sign * a[i] * b[j]
            return out
        if isinstance(x, E.TimeDerivative):
            raise NotImplementedError("dt() cannot be evaluated pointwise; it is a solver concept")
        raise NotImplementedError(f"reference evaluator: {type(x).__name__}")

    def _full(self, f: np.ndarray, rank: int) -> tuple[int, ...]:
        comps = f.shape[:rank]
        grid = tuple(max(f.shape[rank + i] if f.ndim > rank + i else 1, 1)
                     for i in range(self.ndim))
        return comps + grid

    def _outer(self, A: np.ndarray, ra: int, B: np.ndarray, rb: int) -> np.ndarray:
        A = np.asarray(A)
        B = np.asarray(B)
        A2 = A.reshape(A.shape[:ra] + (1,) * rb + A.shape[ra:])
        B2 = B.reshape((1,) * ra + B.shape)
        return A2 * B2

    def _curl(self, x: E.Curl, f: np.ndarray) -> np.ndarray:
        cs = x.coordsys.coords
        rin = x.args[0].rank
        if len(cs) == 2 and rin == 0:
            return np.stack([self._diff(f, cs[1], 0), -self._diff(f, cs[0], 0)])
        if len(cs) == 2 and rin == 1:
            return self._diff(f[1], cs[0], 0) - self._diff(f[0], cs[1], 0)
        d = lambda i, j: self._diff(f[i], cs[j], 0)  # noqa: E731  d_j f_i
        # physical frame of cross (cartesian_frame_sign), not the order of declaration
        from ..ir.expr_algebra import cartesian_frame_sign
        s = cartesian_frame_sign(x.coordsys)
        return s * np.stack([d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)])


def _global_domain(e: E.Expr) -> Domain:
    dom = None
    for x in e.walk():
        dom = Domain.union(dom, x.domain)
    if dom is None:
        raise EquationError("expression has no domain",
                            fix="evaluate an expression that contains at least one field (a pure constant "
                                "has no grid)")
    return dom


def evaluate(e: E.Expr, bindings: Mapping[E.Field, Any], params: Mapping[str, Any] | None = None,
             domain: Domain | None = None) -> np.ndarray:
    """Evaluate ``e`` on the grid of ``domain`` (default: union of all node domains)."""
    dom = domain or _global_domain(e)
    return ReferenceEvaluator(dom).evaluate(e, bindings, params)
