"""Expression compiler of the terrain-following discretization (``TerrainPlan``).

An expression of the problem is compiled, tensor component by tensor component, into ``Ent``
entries: sparse operators on the unknowns' coefficients (modes ``"L"`` and ``"M"``) or known
coefficient vectors (mode ``"V"``: data and explicit terms evaluated on the current state). The
chain rule of the map and the coupled Fourier operators live in the plan
(:mod:`conatus.discretize.terrain_plan`); this module only walks the expression tree, so the walk
can be read apart from the operators it calls.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..errors import DiscretizationError, UnsupportedError
from ..ir import expr as E
from .compiler import _comps
from .projection import WholeProducts

__all__ = ["DATA", "Ent"]

DATA = "data"                  # pseudo-key of a known coefficient column (data, state)
_DOC = "docs/site/guide/mapped.md"


@dataclass
class Ent:
    """One tensor component of a compiled expression: lam (None: constant along xi), f (False:
    constant in the horizontal directions, only the mean mode), and its blocks: sparse matrices
    acting on the unknowns' coefficients, or a vector under DATA (known values)."""

    lam: int | None
    f: bool
    blocks: dict

    @property
    def empty(self) -> bool:
        """True for the zero operator (no block)."""
        return not self.blocks

    @property
    def is_data(self) -> bool:
        """True when the component holds only known values (no operator on the unknowns)."""
        return bool(self.blocks) and set(self.blocks) == {DATA}

    @property
    def is_scalar(self) -> bool:
        """True for a known constant: data independent of every coordinate."""
        return self.is_data and self.lam is None and not self.f


def _zero() -> Ent:
    return Ent(None, False, {})


def _scalar(v: complex) -> Ent:
    return Ent(None, False, {DATA: np.array([v], dtype=complex)})


class _TerrainExpressionCompiler(WholeProducts):
    """Walk of the expression tree for ``TerrainPlan`` (mixin: the operators ``add``, ``pdiff``,
    ``lift``, ``interp_side``, ``integ_z``, ``integ_f``, ``scale``, ``ncc_mul``, the data
    readers ``_given``, ``_param``, ``_pointwise``, ``_check_ncc_aliasing`` and the caches are
    the plan's)."""

    def _sub(self, x: E.Expr, mode: str) -> dict:
        if mode == "V":
            return self._value(x)
        if not (x.free_fields() & self.V):
            self._check_ncc_aliasing(x)   # a coefficient (NCC) operand of an implicit term
            return self._data(x)
        return self._c(x, mode)

    def _data(self, x: E.Expr) -> dict:
        """Value of an expression without unknowns (cached for the current parameter values: one
        entry per expression, recomputed when a value it uses changes, e.g. the time t)."""
        pk = tuple(sorted((p.name, self.params.get(p.name)) for p in x.free_parameters()
                          if p != self.eigenvalue))
        hit = self._dcache.get(("data", x))
        if hit is None or hit[0] != pk:
            hit = (pk, self._c(x, "V"))
            self._dcache[("data", x)] = hit
        return hit[1]

    def _value(self, x: E.Expr) -> dict:
        unk = x.free_fields() & self.V
        if not unk:
            return self._data(x)
        if x.degrees(self.V) == frozenset({1}) and not any(
                isinstance(n, E.TimeDerivative) for n in x.walk()):
            ents = self._c(x, "L")
            out = {}
            for c, e in ents.items():
                acc = None
                for k, blk in e.blocks.items():
                    v = blk @ self._state[k]
                    acc = v if acc is None else acc + v
                out[c] = Ent(e.lam, e.f, {DATA: acc} if acc is not None else {})
            return out
        return self._c(x, "V")

    def _c(self, x: E.Expr, mode: str) -> dict:
        if mode != "V":
            key = (x, mode, self._nr, self.cut, self._inside > 0)      # rows kept along xi (projection.py)
            if key in self._ccache:
                return self._ccache[key]
            out = self._c_raw(x, mode)
            self._ccache[key] = out
            return out
        out = self._c_raw(x, mode)
        if self._perturb is None:
            return out
        # every node perturbed by its own rounding (discretize.rounding)
        return {c: Ent(e.lam, e.f, {DATA: self._perturb(e.blocks[DATA])}) if e.is_data else e
                for c, e in out.items()}

    #: node kind -> handler, tried in this order with isinstance (the order of the former chain
    #: of tests is kept, so a subclass is still caught by the first rule that names a base)
    _NODE_RULES = (
        (E.Field, "_c_field"),
        (E.Parameter, "_c_parameter"),
        (E.Constant, "_c_constant"),
        (E.UnitVector, "_c_unit_vector"),
        (E.Add, "_c_add"),
        (E.Mul, "_mul"),
        (E.Dot, "_c_dot"),
        (E.Component, "_c_component"),
        (E.Differentiate, "_c_differentiate"),
        (E.Gradient, "_c_gradient"),
        (E.Divergence, "_c_divergence"),
        (E.Laplacian, "_c_laplacian"),
        (E.TimeDerivative, "_c_time_derivative"),
        (E.Lift, "_c_lift"),
        (E.Interpolate, "_c_interpolate"),
        (E.Integrate, "_c_integrate"),
    )

    def _c_raw(self, x: E.Expr, mode: str) -> dict:
        if mode in ("L", "M") and not (x.free_fields() & self.V):
            if isinstance(x, E.TimeDerivative):
                return {}
            raise DiscretizationError(f"term '{x}' does not depend on the unknowns: it belongs to "
                                      "the right-hand side")
        for kind, handler in self._NODE_RULES:
            if isinstance(x, kind):
                def rule(y, handler=handler):
                    return getattr(self, handler)(y, mode)
                return self._product_rule(x, rule) if mode != "V" and isinstance(x, (E.Mul, E.Dot)) else rule(x)
        if mode == "V" and isinstance(x, (E.Power, E.UnaryFunction)):
            return self._c_pointwise_function(x)
        raise UnsupportedError(f"'{type(x).__name__}' ({x}) on a mapped domain"
                               + (" in an implicit term" if mode != "V" else ""),
                               why="not implemented by the terrain-following discretizer",
                               fix="write it with grad/div/lap/diff and products, or move a "
                                   "nonlinear term to the right-hand side", doc=_DOC)

    # leaves ------------------------------------------------------------------------------------
    def _c_field(self, x: E.Field, mode: str) -> dict:
        """An unknown (identity block, its state in mode V, nothing in M) or a given field."""
        if x not in self.V:
            return self._given(x)
        if mode == "M":
            return {}
        if mode == "V":
            return {c: Ent(*self.var_space[(x, c)], {DATA: self._state[(x, c)]})
                    for c in _comps(x.tensorsig)}
        out = {}
        for c in _comps(x.tensorsig):
            lam, f = self.var_space[(x, c)]
            one = (sp.identity(self.rows(lam, f), format="csr") if lam is None or self._nr == self.Nz
                   else sp.kron(self._IF(f), sp.eye(self._nr, self.Nz), format="csr"))
            out[c] = Ent(lam, f, {(x, c): one})
        return out

    def _c_parameter(self, x: E.Parameter, mode: str) -> dict:
        return {(): _scalar(self._param(x))}

    def _c_constant(self, x: E.Constant, mode: str) -> dict:
        v = np.asarray(x.value)
        if x.rank == 0:
            return {(): _scalar(complex(v))} if v != 0 else {}
        return {c: _scalar(complex(v[c])) for c in _comps(x.tensorsig) if v[c] != 0}

    def _c_unit_vector(self, x: E.UnitVector, mode: str) -> dict:
        return {(x.index,): _scalar(1.0)}

    # algebra -----------------------------------------------------------------------------------
    def _c_add(self, x: E.Add, mode: str) -> dict:
        parts = [self._sub(t, mode) for t in x.args]
        comps = {c for p in parts for c in p}
        return {c: self.add([p[c] for p in parts if c in p]) for c in comps}

    def _c_dot(self, x: E.Dot, mode: str) -> dict:
        """Contraction of the last index of the left operand with the first of the right one."""
        a, b = (self._sub(t, mode) for t in x.args)
        out: dict = {}
        for ca, ea in a.items():
            for cb, eb in b.items():
                if ca[-1] != cb[0]:
                    continue
                c = ca[:-1] + cb[1:]
                out.setdefault(c, []).append(self._prod(ea, eb, mode, f"{x}{list(ca)}{list(cb)}"))
        return {c: self.add(v) for c, v in out.items()}

    def _c_component(self, x: E.Component, mode: str) -> dict:
        a = self._sub(x.args[0], mode)
        return {c[1:]: e for c, e in a.items() if c[0] == x.index}

    def _prod(self, a: Ent, b: Ent, mode: str, what: str) -> Ent:
        if a.empty or b.empty:
            return _zero()
        if a.is_scalar:
            return self.scale(b, a.blocks[DATA][0])
        if b.is_scalar:
            return self.scale(a, b.blocks[DATA][0])
        if a.is_data and b.is_data:
            return self._pointwise([a, b], lambda u, v: u * v)
        if a.is_data:
            return self.ncc_mul(b, a, what)
        if b.is_data:
            return self.ncc_mul(a, b, what)
        raise DiscretizationError(f"'{what}': product of two unknowns in an implicit term "
                                  "(nonlinear): move it to the right-hand side")

    def _mul(self, x: E.Mul, mode: str) -> dict:
        if mode == "V":
            return self._mul_values(x)
        lin = [f for f in x.args if f.free_fields() & self.V]
        if len(lin) != 1:
            raise DiscretizationError(f"'{x}': product of two unknowns in an implicit term "
                                      "(nonlinear): move it to the right-hand side")
        data = [f for f in x.args if f is not lin[0]]
        if data:
            self._check_ncc_aliasing(E.mul(*data))
        d = self._data(E.mul(*data)) if data else {(): _scalar(1.0)}
        e = self._c(lin[0], mode)
        out = {}
        name = str(E.mul(*data)) if data else "1"
        for cd, ed in d.items():
            for cl, el in e.items():
                out[cd + cl] = self._prod(ed, el, mode, name + (str(list(cd)) if cd else ""))
        return out

    def _mul_values(self, x: E.Mul) -> dict:
        """Value of a product (mode V): the factors multiplied one after the other."""
        acc = {(): _scalar(1.0)}
        for f in x.args:
            v = self._value(f)
            new = {}
            for ca, ea in acc.items():
                for cb, eb in v.items():
                    new[ca + cb] = self._prod(ea, eb, "V", str(x))
            acc = new
        return acc

    def _c_pointwise_function(self, x: E.Expr) -> dict:
        """A power or a NumPy function of a value (mode V only), evaluated on the grid."""
        a = self._value(x.args[0])
        if isinstance(x, E.Power):
            p = x.exponent
            fn, branch, root = (lambda u: u ** p), p != int(np.real(p)), np.real(p) > 0
        else:
            fn, branch, root = x.numpy_func, x.func in ("log", "sqrt"), x.func == "sqrt"
        real = x.args[0].dtype.kind != "c"

        def values(u):
            if real and (self._measuring or (branch and np.any(np.real(u) < 0))):
                # real up to the rounding of the transforms, whose sign must not choose the branch
                u = np.real(u) + 0j
                if branch:
                    self._refuse_negative(x, np.real(u), root)
            return fn(u)
        return {(): self._pointwise([a.get((), _zero())], values)}

    # derivatives -------------------------------------------------------------------------------
    def _c_differentiate(self, x: E.Differentiate, mode: str) -> dict:
        a = self._sub(x.args[0], mode)
        return {c: self.pdiff(e, x.coord) for c, e in a.items()}

    def _c_gradient(self, x: E.Gradient, mode: str) -> dict:
        a = self._sub(x.args[0], mode)
        return {(i,) + c: self.pdiff(e, q) for c, e in a.items()
                for i, q in enumerate(self.coords)}

    def _c_divergence(self, x: E.Divergence, mode: str) -> dict:
        a = self._sub(x.args[0], mode)
        out = {}
        for c, e in a.items():
            out.setdefault(c[1:], []).append(self.pdiff(e, self.coords[c[0]]))
        return {c: self.add(v) for c, v in out.items()}

    def _c_laplacian(self, x: E.Laplacian, mode: str) -> dict:
        a = self._sub(x.args[0], mode)
        return {c: self.add([self.pdiff(self.pdiff(e, q), q) for q in self.coords])
                for c, e in a.items()}

    def _c_time_derivative(self, x: E.TimeDerivative, mode: str) -> dict:
        """dt(u) is the mass operator of u (mode M), absent from L, refused in explicit terms."""
        if mode == "M":
            return self._c(x.args[0], "L")
        if mode == "L":
            return {}
        raise DiscretizationError(f"'{x}': a time derivative on the right-hand side")

    # boundaries and integrals ------------------------------------------------------------------
    def _c_lift(self, x: E.Lift, mode: str) -> dict:
        if x.basis.coord != self.zc:
            raise DiscretizationError("lift along a periodic direction")
        a = self._sub(x.args[0], mode)
        return {c: self.lift(e, x.n, x.lam) for c, e in a.items()}

    def _c_interpolate(self, x: E.Interpolate, mode: str) -> dict:
        if x.coord != self.zc or x.position not in (-1.0, 1.0) or x.side is not None:
            raise UnsupportedError(
                f"trace '{x}' on a mapped domain",
                why="xi = const is not a horizontal plane: only the traces at the two "
                    "surfaces (xi = -1: bottom, xi = +1: top) are defined",
                fix="conditions at 'bottom'/'top'/'walls' only", doc=_DOC)
        with self._whole(x.args[0], mode):
            a = self._sub(x.args[0], mode)
            return {c: self.interp_side(e, x.position) for c, e in a.items()}

    def _c_integrate(self, x: E.Integrate, mode: str) -> dict:
        fset = {c for c, _ in self.fdirs}
        got = set(x.coords)
        if got & fset and got & fset != fset:
            raise UnsupportedError(f"'{x}': integral along some periodic directions only",
                                   fix="integrate over all horizontal directions", doc=_DOC)
        with self._whole(x.args[0], mode):
            a = self._sub(x.args[0], mode)
            return {c: self._integrate_component(x, e, got, fset) for c, e in a.items()}

    def _integrate_component(self, x: E.Integrate, e: Ent, got: set, fset: set) -> Ent:
        """One component integrated along xi and/or over all the periodic directions; a
        horizontal integral at fixed height is refused (z = const is no coordinate surface)."""
        if self.zc in got:
            e = self.integ_z(e)
        elif got & fset and e.lam is not None:
            raise UnsupportedError(
                f"'{x}': horizontal integral at fixed {self.zc.name} on a mapped domain",
                why="the planes z = const are not coordinate surfaces; the integral is "
                    "not represented in the terrain-following coordinate",
                fix=f"integrate over the whole domain (integ(f)) or along {self.zc.name}",
                doc=_DOC)
        if got & fset:
            e = self.integ_f(e)
        return e
