"""Helpers shared by the polar and spherical discretizations (one implementation for both
geometries).

* :func:`spin_dot`: the dot product of two tensor fields stored in a spin basis, contracted with the
  geometry's metric ``G`` (polar: e_- . e_+ = 1/2, e_z . e_z = 1; spherical: its own ``G``). The
  geometry enters only through ``G``.
* :func:`const_value`: the value of a field-free expression built from constants, parameters,
  powers and products, or ``None`` when it is not of that form.
* :class:`EvaluatorCommon`: the methods the polar and spherical right-hand-side evaluators share
  (fold of an expression, real check of pointwise functions, refusal of a value that is not finite).
"""
from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np

from ..ir import expr as E
from ._xp import array_module
from .compiler import DiscretizationError
from .real_fields import checked_real

__all__ = ["spin_dot", "const_value", "EvaluatorCommon"]


def spin_dot(a: np.ndarray, ra: int, b: np.ndarray, rb: int, G: np.ndarray) -> np.ndarray:
    """Contract the last index of ``a`` (rank ``ra``) with the first of ``b`` (rank ``rb``) with the
    spin-basis metric ``G``; grid axes pointwise (broadcast)."""
    if ra == 0 or rb == 0:
        raise DiscretizationError("dot of a scalar")
    A = array_module(a).moveaxis(a, ra - 1, 0)    # (nc, a_rest..., grid)
    ar, br = ra - 1, rb - 1

    def outer(x, y):                              # tensor axes outer, grid axes pointwise
        gx, gy = x.shape[ar:], y.shape[br:]
        x = x.reshape(x.shape[:ar] + (1,) * br + gx)
        y = y.reshape((1,) * ar + y.shape[:br] + gy)
        return x * y
    out = 0
    for s in range(G.shape[0]):
        for t in range(G.shape[1]):
            if G[s, t]:
                out = out + G[s, t] * outer(A[s], b[t])
    return out


def const_value(f: E.Expr, param: Callable[[E.Parameter], Any]) -> Any:
    """Value of a field-free scalar expression (constants, parameters through ``param``, powers,
    products), or ``None`` if ``f`` is not of that form."""
    if isinstance(f, E.Constant) and f.rank == 0:
        return f.value
    if isinstance(f, E.Parameter):
        return param(f)
    if isinstance(f, E.Power) and not f.free_fields():
        b = const_value(f.args[0], param)
        return None if b is None else b ** f.exponent
    if isinstance(f, E.Mul) and not f.free_fields():
        v = 1.0
        for a in f.args:
            w = const_value(a, param)
            if w is None:
                return None
            v = v * w
        return v
    return None


class EvaluatorCommon:
    """Methods shared by ``PolarEvaluator`` and ``SphereEvaluator``. The host class sets ``S`` (its
    space, with ``real`` and ``func_real_tol``) and ``fold`` (an active ``FoldSpec`` or ``None``)."""

    S: Any
    fold: Any

    def _fold_of(self, x):
        return None if self.fold is None else self.fold.fold(x)

    def _real_scalar(self, g: np.ndarray, x: E.Expr) -> np.ndarray:
        """Pointwise functions of real fields act on real values (imaginary part checked)."""
        if self.S.real:
            return checked_real(g, f"'{x}'", self.S.func_real_tol, "func_real_tol")
        return g

    def finite(self, what: str, c: Any, e: E.Expr, coeffs: Any, params: Any) -> Any:
        """``c``, the coefficients of ``e``; refused when a value is NaN or infinite. A comparison with NaN is
        false, so a coefficient that was NaN counted as zero and its term left the equations without a word."""
        if np.all(np.isfinite(c)):
            return c
        bad = [f.name for f in e.free_fields() if f in coeffs and not np.all(np.isfinite(coeffs[f]))]
        if bad:
            raise DiscretizationError(f"{what} is not finite: the data of {', '.join(sorted(bad))} have NaN or "
                                      "infinite values")
        raise DiscretizationError(
            f"{what} is not finite{self._where_not_finite(e, coeffs, params)}: its data take there a value where it is "
            "not defined (the logarithm or the square root of a negative number, a division by zero). The data are "
            "replaced by their interpolant, which can reach such a value where the function given does not, and "
            "rounded, which can bring a small difference of large numbers to zero. Give the result itself "
            "(m.given), or its data without the large constant, or use more points")

    def _where_not_finite(self, e: E.Expr, coeffs: Any, params: Any) -> str:
        """The points along the last bounded axis (r; theta on a sphere surface) where the first operation of
        ``e`` that is not finite is so; empty when no single range can be named."""
        first: list = []

        def look(v: Any, rank: int, series: bool = False) -> Any:
            if not series and not first and not np.all(np.isfinite(v)):
                first.append(~np.isfinite(v))
            return v
        ev = copy.copy(self)
        ev.perturb = look
        with np.errstate(all="ignore"):
            ev.evaluate(e, coeffs, params)
        grids = self.S.grids(True)
        polar = hasattr(self.S, "cyl")
        axis, name = (1, "r") if polar else (1, "theta") if self.S.s2 else (2, "r")
        x = grids[axis]
        for bad in first:
            grid = bad.ndim - len(grids) + axis
            if grid < 0 or bad.shape[grid] != len(x):              # a constant, a value on the boundary
                return ""
            at = x[np.any(bad, axis=tuple(i for i in range(bad.ndim) if i != grid))]
            return (f" at {name} = {at[0]:.4g}" if len(at) == 1 else
                    f" at {len(at)} of {len(x)} points, {name} = {at[0]:.4g} to {at[-1]:.4g}")
        return ""


