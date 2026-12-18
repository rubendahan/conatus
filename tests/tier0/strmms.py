"""Independent manufactured-solution oracle for the tier-0 suite (pyramid D0.2-D0.4).

The forcing and the boundary data are derived by SymPy **from the equation string the user
writes**, with operators implemented here from textbook formulas (orthogonal-coordinate grad,
div, Laplacian; Cartesian curl; integrals and traces by SymPy). Nothing here imports Conatus:
the oracle never sees the IR, ``to_sympy`` or ``conatus.verify.mms`` (which derive the forcing
from the same IR the solver discretises, a weaker oracle).

Representation: a scalar is a SymPy expression, a vector a column ``sp.Matrix`` (components in
coordinate order, orthonormal frame), a Cartesian tensor a square ``sp.Matrix`` T[i, j] = d_i v_j.

The string grammar read is the native one (``·`` or ``@`` contraction,
``dz(u)``, ``u(z=0)`` traces, ``interp``, ``integ``, ``lift`` = 0 for an exact solution). It is
parsed with Python's ``ast`` (the grammar is a subset of Python expressions once ``·`` -> ``@``).
"""
from __future__ import annotations

import ast
import inspect
import math

import mpmath
import numpy as np
import sympy as sp

T_SYM = sp.Symbol("t", real=True)


# ------------------------------------------------------------------------------------------------
# geometry: coordinates, scale factors, bounds, named boundaries
# ------------------------------------------------------------------------------------------------
class Geo:
    """kind: 'cart' (any Cartesian names), 'polar' (phi, r), 'cyl' (phi, r, z), 's2' (phi, theta)
    on the sphere of radius R, 'sph' (phi, theta, r). theta is the colatitude."""

    def __init__(self, kind, coords, bounds, boundaries=None, R=1):
        self.kind, self.names = kind, tuple(coords)
        self.sym = {c: sp.Symbol(c, real=True) for c in self.names}
        self.bounds = {c: tuple(sp.nsimplify(b) for b in bounds[c]) for c in self.names}
        self.boundaries = dict(boundaries or {})          # name -> (coord, value)
        self.R = sp.nsimplify(R)
        s = self.sym
        if kind == "cart":
            self.h = [sp.Integer(1)] * len(self.names)
        elif kind == "polar":
            self.h = [s["r"], sp.Integer(1)]
        elif kind == "cyl":
            self.h = [s["r"], sp.Integer(1), sp.Integer(1)]
        elif kind == "s2":
            self.h = [self.R * sp.sin(s["theta"]), self.R]
        elif kind == "sph":
            self.h = [s["r"] * sp.sin(s["theta"]), s["r"], sp.Integer(1)]
        else:
            raise ValueError(kind)
        self.H = sp.Mul(*self.h)

    @property
    def dim(self):
        return len(self.names)

    def cartesian(self):
        """x, y, z of the point as expressions of the coordinates (curved kinds)."""
        s = self.sym
        if self.kind in ("polar", "cyl"):
            out = {"x": s["r"] * sp.cos(s["phi"]), "y": s["r"] * sp.sin(s["phi"])}
            if self.kind == "cyl":
                out["z"] = s["z"]
            return out
        if self.kind in ("s2", "sph"):
            rr = self.R if self.kind == "s2" else s["r"]
            return {"x": rr * sp.sin(s["theta"]) * sp.cos(s["phi"]),
                    "y": rr * sp.sin(s["theta"]) * sp.sin(s["phi"]),
                    "z": rr * sp.cos(s["theta"])}
        return {c: s[c] for c in self.names}


# ------------------------------------------------------------------------------------------------
# operators (independent of Conatus)
# ------------------------------------------------------------------------------------------------
def _is_vec(a):
    return isinstance(a, sp.MatrixBase) and a.shape[1] == 1


def _is_ten(a):
    return isinstance(a, sp.MatrixBase) and a.shape[1] > 1


class Ops:
    def __init__(self, geo: Geo):
        self.g = geo

    def d(self, e, c):
        x = self.g.sym[c] if c != "t" else T_SYM
        return e.applyfunc(lambda a: sp.diff(a, x)) if isinstance(e, sp.MatrixBase) else sp.diff(e, x)

    def dt(self, e):
        return e.applyfunc(lambda a: sp.diff(a, T_SYM)) if isinstance(e, sp.MatrixBase) else sp.diff(e, T_SYM)

    def grad(self, e):
        g = self.g
        X = [g.sym[c] for c in g.names]
        if not isinstance(e, sp.MatrixBase):
            return sp.Matrix([sp.diff(e, X[i]) / g.h[i] for i in range(g.dim)])
        if g.kind != "cart" or not _is_vec(e):
            raise NotImplementedError("oracle: grad of a vector only in Cartesian coordinates")
        return sp.Matrix(g.dim, g.dim, lambda i, j: sp.diff(e[j], X[i]))

    def div(self, v):
        g = self.g
        X = [g.sym[c] for c in g.names]
        if _is_vec(v):
            return sp.Add(*[sp.diff(g.H / g.h[i] * v[i], X[i]) for i in range(g.dim)]) / g.H
        if _is_ten(v) and g.kind == "cart":
            return sp.Matrix([sp.Add(*[sp.diff(v[i, j], X[i]) for i in range(g.dim)])
                              for j in range(g.dim)])
        raise NotImplementedError("oracle: div of this operand")

    def lap(self, e):
        if isinstance(e, sp.MatrixBase):
            if self.g.kind != "cart":
                raise NotImplementedError("oracle: vector Laplacian only in Cartesian coordinates")
            return e.applyfunc(self.lap)
        return self.div(self.grad(e))

    def curl(self, v):
        g = self.g
        if g.kind != "cart" or g.dim != 3:
            raise NotImplementedError("oracle: curl only in 3-D Cartesian coordinates")
        x, y, z = (g.sym[c] for c in g.names)
        return sp.Matrix([sp.diff(v[2], y) - sp.diff(v[1], z),
                          sp.diff(v[0], z) - sp.diff(v[2], x),
                          sp.diff(v[1], x) - sp.diff(v[0], y)])

    @staticmethod
    def dot(a, b):
        if _is_vec(a) and _is_vec(b):
            return (a.T * b)[0, 0]
        if _is_vec(a) and _is_ten(b):            # a_i T_ij
            return (a.T * b).T
        if _is_ten(a) and _is_vec(b):            # T_ij b_j
            return a * b
        raise NotImplementedError("oracle: dot of these operands")

    def integ(self, e, *coords):
        g = self.g
        names = [c for c in coords] or list(g.names)
        weight = g.H if not coords else sp.Integer(1)
        if coords and g.kind != "cart":
            raise NotImplementedError("oracle: partial integral on a curved geometry")
        out = e * weight
        for c in names:
            a, b = g.bounds[c]
            res = sp.integrate(out, (g.sym[c], a, b))
            if res.has(sp.Integral):
                if len(names) != 1 and c != names[-1] or res.free_symbols - {T_SYM}:
                    raise NotImplementedError("oracle: integral not in closed form")
                f = sp.lambdify(g.sym[c], out, "mpmath")
                res = sp.Float(mpmath.quad(f, [float(a), float(b)]), 30)
            out = res
        return sp.simplify(out) if not isinstance(out, sp.Float) else out

    def trace(self, e, c, where):
        g = self.g
        if isinstance(where, str):
            where = g.bounds[c][0 if where == "left" else 1]
        sub = {g.sym[c]: sp.nsimplify(where)}
        return e.subs(sub) if not isinstance(e, sp.MatrixBase) else e.applyfunc(lambda a: a.subs(sub))


_FUNCS = {"sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "tanh": sp.tanh, "sqrt": sp.sqrt,
          "log": sp.log, "abs": sp.Abs, "sinh": sp.sinh, "cosh": sp.cosh}


class Evaluator(ast.NodeVisitor):
    """Evaluate one side of a string equation on SymPy values. ``names``: unknowns (their exact
    expressions), data (symbols), parameters (numbers) and givens (expressions)."""

    def __init__(self, geo: Geo, names: dict):
        self.geo, self.ops, self.names = geo, Ops(geo), dict(names)

    def __call__(self, text: str):
        text = text.replace("·", "@").replace("−", "-")
        return self.visit(ast.parse(text.strip(), mode="eval").body)

    # atoms
    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, str):
            return v
        if isinstance(v, bool):
            raise ValueError("bool")
        if isinstance(v, complex):
            return sp.nsimplify(v.real) + sp.I * sp.nsimplify(v.imag)
        return sp.Integer(v) if isinstance(v, int) else sp.nsimplify(repr(v), rational=True)

    def visit_Name(self, node):
        n = node.id
        if n in self.names:
            return self.names[n]
        if n in self.geo.sym:
            return self.geo.sym[n]
        if n == "t":
            return T_SYM
        if n == "pi":
            return sp.pi
        if self.geo.kind == "cart" and len(n) == 2 and n[0] == "e" and n[1] in self.geo.names:
            return sp.Matrix([1 if c == n[1] else 0 for c in self.geo.names])
        raise NameError(f"oracle: unknown name {n!r}")

    def visit_UnaryOp(self, node):
        v = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        raise NotImplementedError(ast.dump(node.op))

    def visit_BinOp(self, node):
        a, b = self.visit(node.left), self.visit(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            if isinstance(a, sp.MatrixBase) and isinstance(b, sp.MatrixBase):
                raise NotImplementedError("oracle: product of two tensors (write @ or ·)")
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Pow):
            return a ** b
        if isinstance(op, ast.MatMult):
            return Ops.dot(a, b)
        raise NotImplementedError(ast.dump(op))

    def visit_Subscript(self, node):
        v = self.visit(node.value)
        return v[int(self.visit(node.slice))]

    def _coord(self, node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        raise ValueError("oracle: a coordinate name")

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name):
            f = node.func.id
            args = node.args
            O = self.ops
            if f in ("lift",):
                return sp.Integer(0)
            if f in ("explicit", "implicit"):
                return self.visit(args[0])
            if f in _FUNCS:
                return _FUNCS[f](self.visit(args[0]))
            if f == "dt":
                return O.dt(self.visit(args[0]))
            if f in ("lap", "grad", "div", "curl"):
                return getattr(O, f)(self.visit(args[0]))
            if f == "dot":
                return O.dot(self.visit(args[0]), self.visit(args[1]))
            if f == "integ":
                return O.integ(self.visit(args[0]), *[self._coord(a) for a in args[1:]])
            if f == "interp":
                return O.trace(self.visit(args[0]), self._coord(args[1]), self.visit(args[2]))
            if f == "diff":
                return O.d(self.visit(args[0]), self._coord(args[1]))
            if f.startswith("d") and f[1:] in self.geo.sym:
                return O.d(self.visit(args[0]), f[1:])
        # a trace written u(z=0) / u(z='left')
        v = self.visit(node.func)
        if node.args or not node.keywords:
            raise NotImplementedError("oracle: call " + ast.dump(node))
        for kw in node.keywords:
            v = self.ops.trace(v, kw.arg, self.visit(kw.value))
        return v

    def generic_visit(self, node):
        raise NotImplementedError("oracle: " + type(node).__name__)


# ------------------------------------------------------------------------------------------------
# deriving the data of a string equation
# ------------------------------------------------------------------------------------------------
def split_eq(text):
    """lhs, rhs at the '=' outside every parenthesis (u(z=0) and dz(u)(z='left') are traces)."""
    depth = 0
    for i, ch in enumerate(text):
        depth += ch in "(["
        depth -= ch in ")]"
        if ch == "=" and depth == 0 and text[i - 1:i] not in ("=", "<", ">", "!") \
                and text[i + 1:i + 2] != "=":
            lhs, rhs = text[:i], text[i + 1:]
            break
    else:
        raise ValueError(f"oracle: no '=' in {text!r}")
    head = lhs.split("(")[0]
    if ":" in head:                                    # optional "label:" prefix
        lhs = lhs.split(":", 1)[1]
    return lhs, rhs


def derive(geo: Geo, text: str, exact: dict, data: dict, params=None, givens=None):
    """Value of each data name of ``data`` ({name: rank}) that appears in ``text``, such that the
    equation holds for the exact solution ``exact`` ({unknown: expr or Matrix})."""
    syms = {}
    for n, rank in data.items():
        syms[n] = (sp.Symbol(f"__{n}") if rank == 0 else
                   sp.Matrix([sp.Symbol(f"__{n}_{i}") for i in range(geo.dim)]))
    names = dict(params or {})
    names.update(givens or {})
    names.update(exact)
    names.update(syms)
    ev = Evaluator(geo, names)
    lhs, rhs = split_eq(text)
    res = ev(lhs) - ev(rhs)
    out = {}
    for n, s in syms.items():
        parts = [s] if data[n] == 0 else list(s)
        rv = [res] if not isinstance(res, sp.MatrixBase) else list(res)
        if not any(r.has(p) for r in rv for p in parts):
            continue
        vals = []
        for r, p in zip(rv, parts):
            r = sp.expand(r)
            coef = sp.diff(r, p)
            if coef.free_symbols & {q for q in parts}:
                raise ValueError(f"oracle: data {n} not linear in {text!r}")
            vals.append(sp.simplify(-r.subs({q: 0 for q in parts}) / coef))
        out[n] = vals[0] if data[n] == 0 else sp.Matrix(vals)
    return out


def check_exact(geo: Geo, text: str, exact: dict, values: dict, params=None, givens=None):
    """Residual of ``text`` with every data name replaced by its value (must be 0)."""
    names = dict(params or {})
    names.update(givens or {})
    names.update(exact)
    names.update(values)
    ev = Evaluator(geo, names)
    lhs, rhs = split_eq(text)
    r = ev(lhs) - ev(rhs)
    return sp.simplify(r) if not isinstance(r, sp.MatrixBase) else r.applyfunc(sp.simplify)


# ------------------------------------------------------------------------------------------------
# numerical evaluation helpers
# ------------------------------------------------------------------------------------------------
def _np_fun(expr, args):
    f = sp.lambdify([sp.Symbol(a, real=True) for a in args], expr, "numpy")
    return f


def native_callable(expr, geo: Geo, keep_all=False):
    """A callable whose argument names are the coordinates it depends on (native ``given``):
    a number when the expression is constant (unless keep_all)."""
    if isinstance(expr, sp.MatrixBase):
        comps = [native_callable(c, geo, keep_all=True) for c in expr]
        args = list(geo.names)
        src = f"def _g({', '.join(args)}):\n    return [_b(c({', '.join(args)}), {', '.join(args)}) for c in _comps]\n"
        ns = {"_comps": comps, "_b": _bcast}
        exec(src, ns)
        return ns["_g"]
    dep = [c for c in geo.names if geo.sym[c] in expr.free_symbols]
    if keep_all:
        dep = list(geo.names)
    if not dep:
        v = complex(expr)
        return v.real if v.imag == 0 else v
    f = _np_fun(expr, dep)
    src = f"def _g({', '.join(dep)}):\n    return _b(_f({', '.join(dep)}), {', '.join(dep)})\n"
    ns = {"_f": f, "_b": _bcast}
    exec(src, ns)
    return ns["_g"]


def _bcast(v, *grids):
    shape = np.broadcast_shapes(*[np.shape(x) for x in grids]) if grids else ()
    v = np.asarray(v)
    if np.iscomplexobj(v) and np.all(v.imag == 0):
        v = v.real
    return np.broadcast_to(v, shape).copy() if shape else v


def positional_callable(expr, coords):
    """Expert data: f(*grids) over the domain coordinates (broadcast)."""
    f = _np_fun(expr, coords)
    const = not (expr.free_symbols & {sp.Symbol(c, real=True) for c in coords})

    def g(*grids):
        if const:                                 # data of a field without the coordinate
            v = complex(expr)
            v = v.real if v.imag == 0 else v
            return _bcast(np.asarray(v), *grids) if grids else v
        return _bcast(f(*grids[:len(coords)]), *grids)
    return g


def mesh(coord_arrays):
    """Broadcastable grids from the arrays of sol.coordinate / sim.coordinate."""
    arrs = [np.asarray(a) for a in coord_arrays]
    if all(a.ndim <= 1 for a in arrs) and len(arrs) > 1:
        return np.meshgrid(*arrs, indexing="ij")
    return np.broadcast_arrays(*arrs)


def evaluate(expr, geo: Geo, grids, t=None):
    e = expr if t is None else expr.subs(T_SYM, t)
    if isinstance(e, sp.MatrixBase):
        return np.stack([evaluate(c, geo, grids) for c in e])
    f = _np_fun(e, list(geo.names))
    return _bcast(f(*grids), *grids)


def rel_err(num, exact):
    num, exact = np.asarray(num), np.asarray(exact)
    scale = max(np.max(np.abs(exact)), 1e-300)
    return float(np.max(np.abs(num - exact)) / scale)


def time_split(expr):
    """expr(x, t) = sum_k a_k(t) F_k(x) for the time functions of t found in expr; returns
    [(a_k as text, F_k)] with a_k a product of powers of sin/cos/exp of affine functions of t."""
    expr = sp.expand(expr)
    funcs = sorted({f for f in expr.atoms(sp.Function) if f.has(T_SYM)}, key=str)
    funcs += sorted({p for p in expr.atoms(sp.Pow) if p.base == sp.E and p.has(T_SYM)}, key=str)
    reps = {f: sp.Symbol(f"__T{i}") for i, f in enumerate(funcs)}
    e2 = sp.expand(expr.xreplace(reps))
    if e2.has(T_SYM):
        raise ValueError(f"oracle: {expr} is not separable in t")
    P = sp.Poly(e2, *reps.values()) if reps else None
    if P is None:
        return [("1", expr)]
    inv = {v: k for k, v in reps.items()}
    out = []
    for monom, coef in P.terms():
        a = sp.Mul(*[inv[s] ** k for s, k in zip(reps.values(), monom)])
        out.append((sp.sstr(a).replace("E**", "exp"), sp.simplify(coef)))
    return out


def observed_orders(errs):
    return [math.log2(errs[i] / errs[i + 1]) if errs[i + 1] > 0 else float("inf")
            for i in range(len(errs) - 1)]


def record(**row):
    """Append one result row (JSON) to $D02_RESULTS when set (xdist hides stdout)."""
    import json
    import os
    path = os.environ.get("D02_RESULTS")
    if path:
        with open(path, "a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")


def arg_names(f):
    return list(inspect.signature(f).parameters)
