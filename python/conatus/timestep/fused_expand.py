"""Symbolic expansion of explicit right-hand sides for the fused evaluator (the compile step of
:class:`~conatus.timestep.fused.FusedRHS`): the polynomial form (monomials of differentiated
field components) and the general form (post-operators applied to products of linear forms);
derivatives of products are kept on the projected product, never expanded by Leibniz. Split out
of :mod:`conatus.timestep.fused`, which re-exports every name."""
from __future__ import annotations

from itertools import product as iproduct
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np

from ..ir import expr as E
from .spectral import SpectralError


Factor = tuple  # (field, comp tuple, derivative counts per coordinate)
Mono = tuple    # (coef, tuple of Factor), factors sorted by key


def _comps(e: E.Expr) -> list[tuple[int, ...]]:
    return list(iproduct(*[range(cs.dim) for cs in e.tensorsig]))


def _fkey(f: Factor):
    return (f[0].name, f[1], f[2])


def _peel(a: tuple) -> list:
    """Derivative counts from 0 up to ``a``, one derivative at a time, peeling the last
    differentiated axis first (the order of the former recursive memo): [(prev, cur, axis)].
    Iterative on purpose: a recursive closure is a reference cycle that keeps its memo's arrays
    alive until the cyclic GC (+7 to 28 % peak memory)."""
    steps, cur = [], tuple(a)
    while any(cur):
        ax = max(i for i, n in enumerate(cur) if n)
        prev = tuple(n - (i == ax) for i, n in enumerate(cur))
        steps.append((prev, cur, ax))
        cur = prev
    return steps[::-1]


def _mul_monos(a: list, b: list) -> list:
    return [(ca * cb, tuple(sorted(fa + fb, key=_fkey))) for ca, fa in a for cb, fb in b]


def _cross_monos(x: E.Expr, ex, mul) -> dict:
    """Expansion of cross(a, b): out[(k,)] = sum sign A[(i,)] B[(j,)] with the frame of
    ``cartesian_cross_table``; ``mul`` multiplies two monomial lists of the expander."""
    from ..ir.expr_algebra import cartesian_cross_table
    a, b = x.args
    A, B = ex(a), ex(b)
    out: dict = {}
    for (i, j), (k, sg) in cartesian_cross_table(a.tensorsig[0]).items():
        if (i,) in A and (j,) in B:
            out.setdefault((k,), []).extend((m[0] * sg,) + tuple(m[1:]) for m in mul(A[(i,)], B[(j,)]))
    return out


def _add_into(dst: dict, src: dict) -> None:
    for k, v in src.items():
        dst.setdefault(k, []).extend(v)


def _constant_of(d: dict, is_const) -> Any:
    """The value of an expanded scalar that holds no field (a number, a parameter, a product or
    sum of them), or None."""
    if set(d) - {()} or not all(is_const(m) for m in d.get((), [])):
        return None
    return sum((m[0] for m in d.get((), [])), 0.0)


def _const_power(v, exponent):
    if v == 0 and exponent < 0:
        raise SpectralError("fused RHS: division by a coefficient that is zero")
    return v ** exponent


def _whole_power(x) -> int:
    """The exponent of a power of an expression with fields, when it is a whole number >= 0."""
    p = x.exponent
    if float(p) == int(p) and int(p) >= 0:
        return int(p)
    raise SpectralError(f"fused RHS: power {p!r} of an expression with fields ({x}) is not "
                        "polynomial; f_backend='evaluator' computes it on the grid")


class _Expander:
    """Walk of an explicit right-hand side shared by both forms. A subclass fixes the
    representation of an expanded term: the unit term ``one``, ``const``, ``field``, the product
    ``mul`` of two term lists, the derivative ``diff`` and the constant test ``is_const``. The
    expansion of a node is {component tuple: [terms]}."""

    #: node class -> rule, tried in this order; any other node is refused
    _RULES: tuple = ((E.Field, "_e_field"), (E.Parameter, "_e_parameter"),
                     (E.Constant, "_e_constant"), (E.UnitVector, "_e_unit"), (E.Add, "_e_add"),
                     (E.Mul, "_e_mul"), (E.Power, "_e_power"), (E.Dot, "_e_dot"),
                     (E.Cross, "_e_cross"), (E.Component, "_e_component"),
                     (E.Differentiate, "_e_differentiate"), (E.Gradient, "_e_gradient"),
                     (E.Divergence, "_e_divergence"), (E.Laplacian, "_e_laplacian"))
    one: tuple

    def __init__(self, coords: Sequence, params: Mapping[str, Any]) -> None:
        self.coords, self.params, self.nd = coords, params, len(coords)

    def expand(self, x: E.Expr) -> dict:
        """{component tuple: [terms]} of ``x``."""
        for cls, rule in self._RULES:
            if isinstance(x, cls):
                return getattr(self, rule)(x)
        raise SpectralError(f"fused RHS: node {type(x).__name__} not supported (in {x}); "
                            "f_backend='evaluator' computes every right-hand side")

    def _times(self, out: dict, p: dict) -> dict:
        """Componentwise product of two expansions (component tuples concatenated)."""
        new: dict = {}
        for ca, ma in out.items():
            for cb, mb in p.items():
                new.setdefault(ca + cb, []).extend(self.mul(ma, mb))
        return new

    def _product(self, parts) -> dict:
        """Product of the expansions ``parts``, from the unit term, left to right."""
        out = {(): [self.one]}
        for p in parts:
            out = self._times(out, p)
        return out

    def _e_field(self, x: E.Expr) -> dict:
        return self.field(x)

    def _e_parameter(self, x: E.Expr) -> dict:
        if x.rank:
            raise SpectralError("fused RHS: tensor parameter")
        v = self.params.get(x.name, x.value)
        if v is None:
            raise SpectralError(f"fused RHS: no value for parameter {x.name}")
        return self.const(v)

    def _e_constant(self, x: E.Expr) -> dict:
        return {} if x.rank else self.const(x.value)

    def _e_unit(self, x: E.Expr) -> dict:
        return {(x.index,): [self.one]}

    def _e_add(self, x: E.Expr) -> dict:
        out: dict = {}
        for a in x.args:
            _add_into(out, self.expand(a))
        return out

    def _e_mul(self, x: E.Expr) -> dict:
        # the rank test comes first; factors are expanded one at a time (lazily)
        if sum(1 for a in x.args if a.rank) > 1:
            raise SpectralError("fused RHS: product of two tensors (use dot/outer)")
        return self._product(self.expand(a) for a in x.args)

    def _e_power(self, x: E.Expr) -> dict:
        # (1/s)*..., (...)/c: a power of a field-free factor is a coefficient; u**2: a product
        B = self.expand(x.args[0])
        v = _constant_of(B, self.is_const)
        if v is not None:
            return self.const(_const_power(v, x.exponent))
        return self._product(B for _ in range(_whole_power(x)))

    def _e_dot(self, x: E.Expr) -> dict:
        a, b = x.args
        A, B = self.expand(a), self.expand(b)
        out: dict = {}
        for ca, ma in A.items():
            for cb, mb in B.items():
                if ca[-1] == cb[0]:
                    out.setdefault(ca[:-1] + cb[1:], []).extend(self.mul(ma, mb))
        return out

    def _e_cross(self, x: E.Expr) -> dict:
        return _cross_monos(x, self.expand, self.mul)

    def _e_component(self, x: E.Expr) -> dict:
        A = self.expand(x.args[0])
        return {c[1:]: m for c, m in A.items() if c[0] == x.index}

    def _e_differentiate(self, x: E.Expr) -> dict:
        return self.diff(self.expand(x.args[0]), x.coord)

    def _e_gradient(self, x: E.Expr) -> dict:
        A = self.expand(x.args[0])
        out: dict = {}
        for i, co in enumerate(x.coordsys.coords):
            for c, m in self.diff(A, co).items():
                out[(i,) + c] = m
        return out

    def _e_divergence(self, x: E.Expr) -> dict:
        A = self.expand(x.args[0])
        out: dict = {}
        for i, co in enumerate(x.args[0].tensorsig[0].coords):
            sub = {c[1:]: m for c, m in A.items() if c[0] == i}
            _add_into(out, self.diff(sub, co))
        return out

    def _e_laplacian(self, x: E.Expr) -> dict:
        A = self.expand(x.args[0])
        out: dict = {}
        for co in x.coordsys.coords:
            _add_into(out, self.diff(self.diff(A, co), co))
        return out


class _PolynomialExpander(_Expander):
    """Terms are monomials (coef, factors) of differentiated field components."""

    one = (1.0, ())

    def const(self, v) -> dict:
        """A number or parameter value as a constant monomial."""
        return {(): [(complex(v) if np.iscomplexobj(v) else float(v), ())]}

    def field(self, x: E.Expr) -> dict:
        """Each component of a field as one undifferentiated factor."""
        return {c: [(1.0, ((x, c, (0,) * self.nd),))] for c in _comps(x)}

    def mul(self, a: list, b: list) -> list:
        """Product of two monomial lists."""
        return _mul_monos(a, b)

    @staticmethod
    def is_const(m) -> bool:
        """A monomial without factor."""
        return m[1] == ()

    def diff(self, d: dict, coord) -> dict:
        """One derivative along ``coord`` of single-factor monomials (a product is refused)."""
        i = list(self.coords).index(coord)
        out: dict = {}
        for comp, monos in d.items():
            res = []
            for c, fs in monos:
                if len(fs) == 0:
                    continue                      # derivative of a constant
                if len(fs) > 1:
                    raise SpectralError("fused RHS: derivative of a product is not supported "
                                        "(Leibniz on the dealiased grid would change the numbers)")
                f, fc, a = fs[0]
                a = tuple(n + (1 if j == i else 0) for j, n in enumerate(a))
                res.append((c, ((f, fc, a),)))
            out[comp] = res
        return out

    def _e_mul(self, x: E.Expr) -> dict:
        # every factor is expanded before the rank test: a factor's own refusal comes first
        parts = [self.expand(a) for a in x.args]
        if sum(1 for a in x.args if a.rank) > 1:
            raise SpectralError("fused RHS: product of two tensors (use dot/outer)")
        return self._product(parts)


def expand_polynomial(e: E.Expr, coords: Sequence, params: Mapping[str, Any]) -> dict:
    """{component tuple: [monomials]} for ``e``; raises SpectralError if not polynomial in
    differentiated field components."""
    return _PolynomialExpander(coords, params).expand(e)


# ------------------------------------------------------------------------------------------------
# General form: sums of *post-operators* applied to products of *linear forms*,
#
#     F_(eq, comp) = sum_t  c_t  P_t [ prod_j  Lf_tj ],
#
# where a linear form Lf = sum_a c_a D^a f_a (+ constant) is computed in coefficient space (one
# backward transform per distinct form, however many fields and derivatives it combines), the
# products are formed on the dealiased grid, forward transformed, and the post-operator P_t (a
# product of spectral derivatives, then integrals along Fourier directions) is applied to the
# *projected* product in coefficient space. This is exactly what the evaluator does for
# ``diff(u * v, y)`` (product on the grid, projection, spectral derivative): no Leibniz rewrite.
# Example: the divergence form -d_j(u_i u_j) of Navier–Stokes, with u, v, w each a linear form of
# the poloidal/toroidal potentials, gives 3 forms and 6 products.
#
# Atom: (field, comp, derivative counts) or None (the constant 1).
# Form: tuple of (coef, atom) sorted by atom key, like atoms merged.
# Term: (coef, post, forms), post = (derivative counts, integrated flags) per coordinate.

def _akey(atom):
    return ("",) if atom is None else (atom[0].name, atom[1], atom[2])


def _form(pairs) -> tuple:
    acc: dict = {}
    for c, atom in pairs:
        k = _akey(atom)
        acc[k] = (acc[k][0] + c, atom) if k in acc else (c, atom)
    return tuple(sorted(((c, a) for c, a in acc.values() if c != 0), key=lambda p: _akey(p[1])))


def formkey(form) -> tuple:
    """Hashable key of a product form (shared by the fused, batched and adjoint evaluators)."""
    return tuple((_akey(a), complex(c).real, complex(c).imag) for c, a in form)


class _GeneralExpander(_Expander):
    """Terms are (coef, post, forms): post-operators applied to products of linear forms."""

    _RULES = _Expander._RULES + ((E.Integrate, "_e_integrate"),)

    def __init__(self, coords: Sequence, params: Mapping[str, Any],
                 fourier_axes: Sequence[int]) -> None:
        super().__init__(coords, params)
        self.fourier_axes = fourier_axes
        self.P0 = ((0,) * self.nd, (False,) * self.nd)
        self.one = (1.0, self.P0, ())

    def const(self, v) -> dict:
        """A number or parameter value as a constant term."""
        v = complex(v) if np.iscomplexobj(v) else float(v)
        return {(): [(v, self.P0, ())]}

    def field(self, x: E.Expr) -> dict:
        """Each component of a field as one term holding the one-atom form."""
        return {c: [(1.0, self.P0, (((1.0, (x, c, (0,) * self.nd)),),))] for c in _comps(x)}

    def is_const(self, m) -> bool:
        """A term without post-operator and without form."""
        return m[1] == self.P0 and m[2] == ()

    def _collapse(self, terms: list):
        """Terms of a product operand -> one affine linear form, if they all are (degree <= 1,
        no post-operator); None otherwise."""
        pairs = []
        for c, post, forms in terms:
            if post != self.P0 or len(forms) > 1:
                return None
            if not forms:
                pairs.append((c, None))
            else:
                pairs.extend((c * cf, a) for cf, a in forms[0])
        return _form(pairs)

    def _whole(self, A: list) -> list:
        """A linear (affine) operand as one term with one form (or a constant term)."""
        P0 = self.P0
        f = self._collapse(A)
        if f is None:
            return A
        if not f:
            return []
        if len(f) == 1 and f[0][1] is None:
            return [(f[0][0], P0, ())]
        c0 = f[0][0]                         # normalized: first coefficient 1 (u and -u: one form)
        return [(c0, P0, (tuple((c / c0, a) for c, a in f),))]

    def mul(self, A: list, B: list) -> list:
        """Product of two term lists; a factor that is itself a post-processed product is
        refused (nested products)."""
        P0 = self.P0
        out = []
        for c1, p1, f1 in self._whole(A):
            for c2, p2, f2 in self._whole(B):
                if not f1 and p1 == P0:
                    out.append((c1 * c2, p2, f2))          # constant x anything
                elif not f2 and p2 == P0:
                    out.append((c1 * c2, p1, f1))
                elif p1 == P0 and p2 == P0:
                    out.append((c1 * c2, P0, tuple(sorted(f1 + f2, key=formkey))))
                else:
                    raise SpectralError("fused RHS: product of a derivative/integral of a "
                                        "product (nested products) is not supported")
        return out

    def diff(self, d: dict, coord) -> dict:
        """One derivative along ``coord``."""
        return self._diff_axis(d, list(self.coords).index(coord))

    def _diff_axis(self, d: dict, i: int) -> dict:
        """One derivative along axis i: inside a linear form, else on the post-operator."""
        P0 = self.P0
        out: dict = {}
        for comp, terms in d.items():
            res = []
            for c, (dc, ig), forms in terms:
                if not forms:
                    continue                                   # constant
                if len(forms) == 1 and (dc, ig) == P0:          # linear: derivative inside
                    f = _form([(cf, None if a is None else
                                (a[0], a[1], tuple(n + (j == i) for j, n in enumerate(a[2]))))
                               for cf, a in forms[0] if a is not None])
                    if f:
                        res.append((c, P0, (f,)))
                    continue
                if ig[i]:
                    continue                                   # constant along i
                res.append((c, (tuple(n + (j == i) for j, n in enumerate(dc)), ig), forms))
            out[comp] = res
        return out

    def _integrate_axis(self, d: dict, i: int) -> dict:
        """Mark axis i as integrated; the interval length is applied when the post-operator is
        (a length argument here would never be read)."""
        out: dict = {}
        for comp, terms in d.items():
            res = []
            for c, (dc, ig), forms in terms:
                if not forms:
                    raise SpectralError("fused RHS: integral of a constant (length ambiguous)")
                if dc[i]:
                    if i in self.fourier_axes:
                        continue                               # periodic derivative: zero mean
                    raise SpectralError("fused RHS: integral of a derivative along a "
                                        "non-periodic direction is not supported")
                if ig[i]:
                    raise SpectralError("fused RHS: repeated integral")
                res.append((c, (dc, tuple(g or j == i for j, g in enumerate(ig))), forms))
            out[comp] = res
        return out

    def _e_integrate(self, x: E.Expr) -> dict:
        A = self.expand(x.args[0])
        for co in x.coords:
            A = self._integrate_axis(A, list(self.coords).index(co))
        return A


def _merge_like_terms(out: dict) -> dict:
    """Identical (post, forms) terms of each component merged; zero sums dropped."""
    merged: dict = {}
    for comp, terms in out.items():
        acc: dict = {}
        for c, post, forms in terms:
            k = (post, tuple(formkey(f) for f in forms))
            acc[k] = (acc[k][0] + c, post, forms) if k in acc else (c, post, forms)
        merged[comp] = [t for t in acc.values() if t[0] != 0]
    return merged


def expand_general(e: E.Expr, coords: Sequence, params: Mapping[str, Any],
                   fourier_axes: Sequence[int]) -> dict:
    """{component: [terms]} of ``e`` in the general form above. Refused (SpectralError): a
    product whose factor is itself a post-processed product (nested products), a derivative
    along y after an integral along y, non-polynomial nodes."""
    return _merge_like_terms(_GeneralExpander(coords, params, fourier_axes).expand(e))
