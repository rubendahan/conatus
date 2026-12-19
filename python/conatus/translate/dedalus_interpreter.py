"""Dedalus translation, part 3: the restricted interpreter of a Dedalus script.

``_Interpreter`` walks the ``ast`` statement by statement (assignments, imports, ``add_equation``,
solver calls, the time loop, field data statements), evaluating only the understood expression
nodes and recording a status for every source line; ``_NpFunc`` and ``_DistMethod`` are the callables
it hands to the script. Nothing of the script is executed by Python (see ``conatus.translate.dedalus``).
"""
from __future__ import annotations

import ast
import copy
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import UnsupportedError
from ..ir import (EVP, IVP, LBVP, NLBVP, Coordinate, CoordinateSystem, Domain, Equation, Field, Parameter,
                  unit_vector)
from ..ir import expr as E
from ..ir.bases import Basis
from ..ir.parse import Namespace, LiftBasis, parse_equation, to_string
from .dedalus_objects import (ReportLine, _Bundle, _code_of, _DataAlias, _DataRead, _Dist,
                              _field_data_target, _FieldData, _Grid, _is_field_data, _is_num,
                              _is_main_guard, _Lambda, _Module, _MpiValue, _Opaque, _ProblemDecl,
                              _rewrite_div_outer, _Run, _Scheme, _Skip, _SolverDecl,
                              _trace, _Unsupported)
from .dedalus_effects import _StatementEffects
from .dedalus_loop import _TimeLoopReader
from .dedalus_public import _D3, _NP_ALLOWED, _NP_EXPR, _SCIPY_SPECIAL

__all__ = ["LITERAL_MAX_BITS", "LITERAL_MAX_ITEMS", "LiteralTooLargeError"]

# --------------------------------------------------------------------------- literal bounds
# The interpreter evaluates the script's arithmetic on Python numbers: `N = 10**10**10` used to
# hang the translation (killed by a 10 s alarm), and `[0]*10**12` or np.ones(10**11)
# would exhaust memory. Declared bounds, far above any resolution or parameter a script holds:
LITERAL_MAX_BITS = 4096              # an integer result of at most 4096 bits (about 1e1233)
LITERAL_MAX_ITEMS = 10**8            # a repeated sequence or a created array of at most 1e8 items


class LiteralTooLargeError(UnsupportedError):
    """A literal computation of the script exceeds the declared bounds (never evaluated)."""
    error_code = "CN221"


def _too_large(what: str, size: str) -> LiteralTooLargeError:
    return LiteralTooLargeError(
        f"from_dedalus: {what} would give {size}",
        why=f"the translator evaluates script arithmetic itself and refuses results beyond "
            f"{LITERAL_MAX_BITS}-bit integers or {LITERAL_MAX_ITEMS:.0e} items "
            "(conatus.translate.dedalus_interpreter.LITERAL_MAX_BITS / LITERAL_MAX_ITEMS) instead "
            "of hanging or exhausting memory",
        fix="check the expression (a typo such as 10**10**10?), or pass the intended value with "
            "from_dedalus(..., overrides={name: value})")


def _check_binop(op: ast.operator, a: Any, b: Any) -> None:
    """Refuse, before computing it, an integer power/product or a sequence repetition beyond
    the declared bounds (cheap estimates from bit lengths: nothing large is ever built)."""
    def is_int(x: Any) -> bool:
        return isinstance(x, int)                     # Python int (bool included)
    if isinstance(op, ast.Pow) and is_int(a) and is_int(b) and b > 0 and abs(a) > 1:
        bits = b * math.log2(abs(a))
        if bits > LITERAL_MAX_BITS:
            raise _too_large(f"the integer power {a}**{b}" if b.bit_length() < 64 else
                             f"an integer power with exponent of {b.bit_length()} bits",
                             f"about {bits:.3g} bits")
    if isinstance(op, ast.Mult):
        if is_int(a) and is_int(b) and a.bit_length() + b.bit_length() > LITERAL_MAX_BITS + 1:
            raise _too_large("an integer product", f"about {a.bit_length() + b.bit_length()} bits")
        for seq, n in ((a, b), (b, a)):
            # a NumPy integer repeats a sequence too (np.int64(10**12) * [0])
            if isinstance(seq, (str, bytes, list, tuple)) and isinstance(n, (int, np.integer)) \
                    and len(seq) * max(int(n), 0) > LITERAL_MAX_ITEMS:
                raise _too_large(f"a {type(seq).__name__} repeated {n} times",
                                 f"{len(seq) * n:.3g} items")


def _check_array_size(name: str, args: tuple, kw: dict) -> None:
    """Element count of a NumPy array creation, refused beyond LITERAL_MAX_ITEMS."""
    n = None
    if name in ("zeros", "ones") and (args or "shape" in kw):
        shape = args[0] if args else kw["shape"]
        dims = shape if isinstance(shape, (tuple, list)) else (shape,)
        if all(isinstance(d, (int, np.integer)) for d in dims):
            n = math.prod(int(d) for d in dims)
    elif name == "linspace":
        num = args[2] if len(args) > 2 else kw.get("num", 50)
        n = int(num) if isinstance(num, (int, np.integer)) else None
    elif name == "arange" and args and all(isinstance(x, (int, float, np.number)) for x in args):
        start, stop, step = (0, args[0], 1) if len(args) == 1 else \
            (args[0], args[1], args[2] if len(args) > 2 else kw.get("step", 1))
        if step:
            n = max(0, math.ceil((stop - start) / step))
    if n is not None and n > LITERAL_MAX_ITEMS:
        raise _too_large(f"numpy.{name}{args!r}", f"{n:.3g} elements")


# --------------------------------------------------------------------------- interpreter


@dataclass
class _GridAlias(_Opaque):
    """``x = r*np.cos(phi)`` (-5a): a NumPy expression of grids, numbers and
    whitelisted functions bound to a name. It is translated by substitution: each field-data
    statement that uses the name gets the expression inline (the same values, element by element),
    provided the names it reads still hold the same objects there. Any other use is refused."""
    node: Any = None                 # the expression, earlier grid aliases already inlined
    env: Any = None                  # name -> value read by the expression at its definition


@dataclass
class _OutputOnly(_Opaque):
    """Value of an untranslated top-level expression statement (``vort = -d3.div(d3.skew(u))``,
    ``CFL = d3.CFL(...)``-5b). Its report rows stay unsupported until the end
    of the translation; if no later statement but skipped output (file handlers, logging) reads
    the name, they become skipped "ignored: output-only" and the translation stays complete."""
    group: int = -1


#: the dedalus.public operator names read in equation strings (``_QUALIFIED_D3`` keys, at the end
#: of the module) that build an expression: output-only candidates may call them
_QUALIFIED_D3_KEYS = ("integ", "Integrate", "Differentiate", "grad", "Gradient", "div", "Divergence",
                      "lap", "Laplacian", "curl", "Curl", "dt", "TimeDerivative", "dot",
                      "DotProduct", "cross", "CrossProduct", "interp", "Interpolate", "lift",
                      "Lift", "trace", "Trace", "skew", "Skew", "transpose",
                      "TransposeComponents", "ave", "Average")


class _Interpreter(_StatementEffects, _TimeLoopReader):
    """Restricted interpreter of a Dedalus script (see the module docstring)."""

    def __init__(self, source: str, filename: str, overrides: dict | None) -> None:
        self.source, self.filename = source, filename
        self.lines = source.splitlines()
        self.overrides = dict(overrides or {})
        self.overrides_used: set[str] = set()    # an override that matches nothing is refused
        self.report: list[ReportLine] = []
        self.g: dict[str, Any] = {"__name__": "__main__", "True": True, "False": False,
                                  "None": None}
        self.d3 = _D3(self)
        self.problems: list[_ProblemDecl] = []
        self.solver: _SolverDecl | None = None
        self.timestep: Any = None
        self.stop_sim_time: Any = None
        self.stop_iteration: Any = None
        self.runs: list[_Run] = []               # stepping statements in order (steps())
        self.runs_ok = True                      # False once a stepping statement is refused
        self.skip_origin: dict[str, str] = {}    # skipped name -> the ignored module it came from
        self._scope_now: dict | None = None
        self.data: dict[Field, _FieldData] = {}
        self.grids: dict[str, Coordinate] = {}
        self.fields: dict[str, Field] = {}
        self.functions: dict[str, ast.FunctionDef] = {}
        self.evp_requests: list[str] = []
        self.code: list[tuple[int, str]] = []    # generated Conatus code, per source line
        self._notes: list[str] = []
        self._approx: list[str] = []
        self.line = 0
        self.seq = 0                             # data statements numbered in program order
        self.consumed: str | None = None         # the run / solve that reads the initial state
        self._oo_groups: list[dict] = []          # output-only candidates (_OutputOnly)
        self._oo_gid: int | None = None           # the candidate group being recorded

    # notes ------------------------------------------------------------------------------------
    def note(self, text: str) -> None:
        self._notes.append(text)

    @property
    def notes(self) -> list[str]:
        """The notes of the statement being translated (the Dedalus stand-ins append to it)."""
        return self._notes

    def approx(self, text: str) -> None:
        self._approx.append(text)

    def _record(self, node: ast.AST, status: str, note: str = "") -> None:
        src = ast.get_source_segment(self.source, node) or self.lines[node.lineno - 1]
        notes = [n for n in dict.fromkeys(self._notes)]
        approx = [n for n in dict.fromkeys(self._approx)]
        if status == "translated" and approx:
            status = "approximated"
        full = "; ".join(x for x in [note] + approx + notes if x)
        if self._oo_groups and (status != "skipped" or isinstance(node, ast.FunctionDef)):
            self._oo_use(node)
        self.report.append(ReportLine(node.lineno, src, status, full))
        self._notes, self._approx = [], []

    # statements -------------------------------------------------------------------------------
    def run(self, body: list[ast.stmt], scope: dict) -> None:
        for st in body:
            self.line = st.lineno
            try:
                self.stmt(st, scope)
            except _Skip as s:
                self._skipped(st, scope, s)
            except _Unsupported as u:
                self._unsupported(st, scope, u)
            except LiteralTooLargeError as err:      # refused, never recorded and continued
                seg = (ast.get_source_segment(self.source, st) or "").strip()[:80]
                err.where = f"{self.filename}, line {st.lineno}: {seg}"
                raise
            # noqa below: the translated statement is arbitrary user code (numpy, Dedalus API);
            # any failure is recorded in the translation report with its type, never hidden.
            except Exception as err:  # noqa: BLE001 -- arbitrary user code, recorded (see above)
                msg = f"{type(err).__name__}: {str(err).splitlines()[0] if str(err) else ''}"
                self._refuse(st, scope, self._data_changed(st, scope), msg)

    def _refuse(self, st: ast.stmt, scope: dict, changed, msg: str) -> None:
        """Report the statement unsupported: the data it changes is no longer known and the
        names it binds become opaque."""
        self._mark(changed, st, msg)
        self._poison(st, scope, msg)
        self._record(st, "unsupported", msg)

    def _skipped(self, st: ast.stmt, scope: dict, s: _Skip) -> None:
        """A statement read as output: skipped, unless it changes field data or hands a
        translated object to a module the translator does not read."""
        changed = self._data_changed(st, scope)
        if changed:
            # u['g'].fill(3), d = u['g']; d += 1, np.add(u['g'], 1, out=u['g']): the
            # statement reads like output but changes field data (review H6)
            msg = ("changes the grid data of " + ", ".join(sorted(f.name for f in changed))
                   + " in place (through a view of the data, a method or out=): not "
                     "translated; write the new value with f['g'] = ...")
            self._refuse(st, scope, changed, msg)
            return
        effect = self._untranslated_call_effect(st, scope)
        if effect:
            # add_bump(u, x) from a user module was skipped as output and
            # its change of u lost; only calls of known output modules are skipped
            self._refuse(st, scope, self._data_changed(st, scope), effect)
            return
        alias = self._alias_of(st, scope)
        if alias is not None:
            for t in st.targets:
                scope[t.id] = _DataAlias(f"a view of the grid data of {alias.name} "
                                         f"(line {st.lineno})", st.lineno, True, alias)
        else:
            self._poison(st, scope, f"output / post-processing (line {st.lineno}): {s}",
                         skip=True)
            origin = self._origin_of(st, scope)
            for t in getattr(st, "targets", None) or [getattr(st, "target", None)]:
                if isinstance(t, ast.Name) and origin:
                    self.skip_origin[t.id] = origin
        self._record(st, "skipped", str(s))

    def _unsupported(self, st: ast.stmt, scope: dict, u: _Unsupported) -> None:
        """A statement the translator cannot translate: post-processing after the solve is
        skipped, anything else is reported unsupported."""
        changed = self._data_changed(st, scope)
        if self._post_solve(st, str(u), changed):
            # 0.3.1 review: after the solve or the time loop, a statement that writes no
            # field data and does not solve again is post-processing (plots, set_state,
            # eigenvector loops): skipped with its reason, as 0.3.0 let it be
            note = (f"after {self.consumed}: post-processing, not translated ({u}); it "
                    "changes nothing the translation computes")
            self._poison(st, scope, note, skip=True)
            self._record(st, "skipped", note)
            return
        if self._defer_output_only(st, scope, str(u), changed):
            return                   # output-only candidate, settled by finish_output_only
        self._refuse(st, scope, changed, str(u))

    # output-only expressions (-5b) ------------------------------------------
    #: dedalus.public names whose call builds an expression or an output object and changes nothing
    #: (operators, averages, CFL / flow properties: they only add evaluator handlers)
    _OO_D3 = frozenset(set(_QUALIFIED_D3_KEYS) | {
        "Average", "average", "ave", "skew", "Skew", "CFL", "GlobalFlowProperty", "Integrate",
        "integ", "Interpolate", "interp", "Differentiate", "Gradient", "Divergence", "Curl",
        "Laplacian", "TransposeComponents", "transpose", "trace", "Trace", "dot", "cross"})

    def _pure_calls(self, value: ast.AST, scope: dict, group: int | None) -> bool:
        """True when ``value`` calls at least one function and every call is a whitelisted
        dedalus.public operator / output class (``_OO_D3``: they build an expression and change
        nothing; d3.CFL and d3.GlobalFlowProperty only add output handlers) or a whitelisted NumPy
        function, or, for ``group``, the outer public method call on that candidate's object
        (``CFL.add_velocity(u)``). Never an attribute that starts with '_' (the sandbox refusals
        of private names stay unsupported), never a value without a call (``leak = d3.tr``)."""
        calls = 0
        for n in ast.walk(value):
            if isinstance(n, (ast.NamedExpr, ast.Lambda, ast.Await, ast.Yield, ast.YieldFrom)):
                return False
            if isinstance(n, ast.Attribute) and n.attr.startswith("_"):
                return False
            if not isinstance(n, ast.Call):
                continue
            calls += 1
            fn = n.func
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                v = scope.get(fn.value.id, self.g.get(fn.value.id))
                if isinstance(v, _D3) and fn.attr in self._OO_D3:
                    continue
                if (isinstance(v, _Module) and v.name == "numpy"
                        and (fn.attr in _NP_EXPR or fn.attr in _NP_ALLOWED)):
                    continue
                if (group is not None and n is value and isinstance(v, _OutputOnly)
                        and v.group == group):
                    continue
                return False
            if isinstance(fn, ast.Name):
                v = scope.get(fn.id, self.g.get(fn.id))
                if (getattr(v, "__self__", None) is self.d3
                        and getattr(v, "__name__", "") in self._OO_D3):
                    continue
                if isinstance(v, _NpFunc) and v.module == "numpy" and v.name in _NP_ALLOWED:
                    continue
            return False
        return calls > 0

    def _defer_output_only(self, st: ast.stmt, scope: dict, msg: str, changed) -> bool:
        """An untranslated ``name = <d3 / NumPy expression>`` (or a method call on such a name)
        that changes no field data: recorded unsupported now, bound to an ``_OutputOnly`` value,
        and settled by ``finish_output_only`` (skipped if nothing but output reads it)."""
        if changed or msg.startswith("grid data written after"):
            return False
        gid = None
        if isinstance(st, ast.Assign) and all(isinstance(t, ast.Name) for t in st.targets):
            value = st.value
        elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
            root = st.value.func
            while isinstance(root, ast.Attribute):
                root = root.value
            v = scope.get(root.id, self.g.get(root.id)) if isinstance(root, ast.Name) else None
            if not isinstance(v, _OutputOnly):
                return False
            gid, value = v.group, st.value
        else:
            return False
        if not self._pure_calls(value, scope, gid):
            return False
        if gid is None:
            gid = len(self._oo_groups)
            self._oo_groups.append({"rows": [], "names": set(), "deps": set(), "used": False})
        grp = self._oo_groups[gid]
        if isinstance(st, ast.Assign):
            for t in st.targets:
                grp["names"].add(t.id)
                scope[t.id] = _OutputOnly(msg, st.lineno, False, group=gid)
        self._oo_gid = gid
        try:
            self._record(st, "unsupported", msg)
        finally:
            self._oo_gid = None
        grp["rows"].append(len(self.report) - 1)
        return True

    def _oo_use(self, node: ast.AST) -> None:
        """A recorded statement that is not skipped output reads these candidates (by name, or
        by a word of a string: an equation read in namespace=locals()): they are used, or, when
        the statement is itself a candidate, used if it is (conservative: any later binding of
        the same name counts as a use)."""
        words = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                words.add(n.id)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                words.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", n.value))
        for gid, grp in enumerate(self._oo_groups):
            if gid == self._oo_gid or not grp["names"] & words:
                continue
            if self._oo_gid is not None:
                self._oo_groups[self._oo_gid]["deps"].add(gid)
            else:
                grp["used"] = True

    def finish_output_only(self) -> None:
        """After the whole script: the candidates no statement used (directly, or through a
        used candidate) are output only, reported skipped; the others stay unsupported."""
        used = {g for g, grp in enumerate(self._oo_groups) if grp["used"]}
        stack = list(used)
        while stack:
            for h in self._oo_groups[stack.pop()]["deps"]:
                if h not in used:
                    used.add(h)
                    stack.append(h)
        for gid, grp in enumerate(self._oo_groups):
            if gid in used:
                continue
            for i in grp["rows"]:
                r = self.report[i]
                self.report[i] = ReportLine(
                    r.lineno, r.source, "skipped",
                    "ignored: output-only (not translated, and no statement of the problem, the "
                    f"data or the time loop uses it; analysis tasks are not written): {r.note}")

    def stmt(self, st: ast.stmt, scope: dict) -> None:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) \
                and isinstance(st.value.value, str):
            return                                            # docstring
        if isinstance(st, (ast.Import, ast.ImportFrom)):
            return self.imports(st, scope)
        if isinstance(st, ast.FunctionDef):
            self.functions[st.name] = st
            scope[st.name] = _Opaque(f"function {st.name} (translate its body with "
                                     f"from_dedalus(..., entry=('{st.name}', {{args}})))",
                                     st.lineno)
            return self._record(st, "skipped", f"function definition; its body is translated "
                                               f"only with entry=('{st.name}', {{...}})")
        if isinstance(st, ast.If):
            if _is_main_guard(st.test):
                return self.run(st.body, scope)
            if self._is_rank0_test(st.test, scope):
                # recognised by its structure (a rank of MPI.COMM_WORLD / dist.comm compared with
                # 0), never by its text: `if rank_threshold > 1:` is an ordinary condition (G8)
                effects = self._loop_effects(st.body, scope) + self._loop_effects(st.orelse, scope)
                if effects:
                    raise _Unsupported("MPI rank guard whose branches change the simulation (the "
                                       "translation is serial, Dedalus runs it on one rank of "
                                       "the distributed data): " + "; ".join(effects))
                self._record(st, "skipped", "MPI rank-0 guard: its body is read as serial code"
                             + (" (the else branch runs on the other ranks only)"
                                if st.orelse else ""))
                return self.run(st.body, scope)
            raise _Unsupported("conditional statement (the translator follows no branches)")
        if isinstance(st, ast.Try):
            self.run(st.body, scope)
            self.run(st.finalbody, scope)
            return
        if isinstance(st, ast.While):
            return self.time_loop(st, scope)
        if isinstance(st, ast.For):
            self.eval(st.iter, scope)         # raises _Skip for a loop over results / output
            raise _Unsupported("Python loop (parameter sweep or post-processing): write the loop "
                               "around Conatus calls (e.g. ParametricEVP for eigenvalue sweeps)")
        if isinstance(st, ast.With):
            raise _Unsupported("'with' block")
        if isinstance(st, ast.Assign):
            return self.assign(st, scope)
        if isinstance(st, ast.AugAssign):
            return self.augassign(st, scope)
        if isinstance(st, ast.Expr):
            return self.expr_stmt(st, scope)
        if isinstance(st, (ast.Pass, ast.Return)):
            return self._record(st, "skipped", "no effect on the problem")
        raise _Unsupported(f"statement {type(st).__name__}")

    def _mpi(self, node: ast.AST, scope: dict) -> str | None:
        """'comm' or 'rank' when ``node`` is an MPI communicator or its rank, by structure:
        ``MPI.COMM_WORLD``, ``dist.comm`` / ``dist.comm_cart``, ``<comm>.rank``,
        ``<comm>.Get_rank()`` or a name bound to one of these."""
        if isinstance(node, ast.Name):
            v = scope.get(node.id, self.g.get(node.id))
            if isinstance(v, _MpiValue):
                return v.what
            if isinstance(v, _Module) and v.name.startswith("ignored:mpi4py") \
                    and v.name.endswith((".COMM_WORLD", ".COMM_SELF")):
                return "comm"
            return None
        if isinstance(node, ast.Call):
            if (not node.args and not node.keywords and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "Get_rank"
                    and self._mpi(node.func.value, scope) == "comm"):
                return "rank"
            return None
        if isinstance(node, ast.Attribute):
            if node.attr == "rank" and self._mpi(node.value, scope) == "comm":
                return "rank"
            if node.attr in ("comm", "comm_cart") and isinstance(self._quiet(node.value, scope),
                                                                 _Dist):
                return "comm"
            if node.attr in ("COMM_WORLD", "COMM_SELF"):
                v = self._quiet(node.value, scope)
                if isinstance(v, _Module) and v.name.startswith("ignored:mpi4py"):
                    return "comm"
        return None

    def _is_rank0_test(self, test: ast.AST, scope: dict) -> bool:
        """``<rank> == 0`` (either order) or ``not <rank>``, with ``<rank>`` an MPI rank."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._mpi(test.operand, scope) == "rank"
        if isinstance(test, ast.Compare) and len(test.ops) == 1 \
                and isinstance(test.ops[0], ast.Eq):
            a, b = test.left, test.comparators[0]
            return any(self._mpi(p, scope) == "rank" and isinstance(q, ast.Constant)
                       and q.value == 0 and not isinstance(q.value, bool)
                       for p, q in ((a, b), (b, a)))
        return False

    def imports(self, st, scope) -> None:
        names = []
        if isinstance(st, ast.Import):
            for a in st.names:
                mod = a.name
                alias = a.asname or a.name.split(".")[0]
                if mod in ("dedalus.public", "dedalus.public as d3"):
                    scope[alias] = self.d3
                elif mod == "numpy":
                    scope[alias] = _Module("numpy")
                elif mod == "scipy.special":
                    scope[alias] = _Module("scipy.special")
                else:
                    scope[alias] = _Module(f"ignored:{mod}")
                names.append(mod)
        else:
            mod = st.module or ""
            for a in st.names:
                alias = a.asname or a.name
                if mod == "dedalus" and a.name == "public":
                    scope[alias] = self.d3
                elif mod == "scipy.special" and a.name in _SCIPY_SPECIAL:
                    scope[alias] = _NpFunc("scipy.special", a.name)
                elif mod == "dedalus.public":
                    scope[alias] = self.d3_name(a.name)
                else:
                    scope[alias] = _Module(f"ignored:{mod}.{a.name}")
            names.append(mod)
        used = any(n.startswith(("dedalus", "numpy", "scipy.special")) for n in names)
        self._record(st, "translated" if used else "skipped",
                     "" if used else "not needed by the problem (plots, logs, MPI, timing)")

    def assign(self, st: ast.Assign, scope: dict) -> None:
        # field data: u['g'] = ..., u['g'][0] = ...
        tgt = st.targets[0]
        if len(st.targets) == 1 and _is_field_data(tgt):
            return self.field_data(st, tgt, "=", scope)
        if len(st.targets) == 1 and isinstance(tgt, ast.Attribute):
            return self.set_attribute(st, tgt, scope)
        # overrides by the caller (declared in the report)
        if (len(st.targets) == 1 and isinstance(tgt, ast.Name) and tgt.id in self.overrides
                and scope is self.g):
            val = self.overrides[tgt.id]
            scope[tgt.id] = val
            self.overrides_used.add(tgt.id)
            self._code(st, f"{tgt.id} = {val!r}")
            return self._record(st, "translated", f"value overridden by the caller: "
                                                  f"{tgt.id} = {val!r}")
        if (len(st.targets) == 1 and isinstance(tgt, (ast.Tuple, ast.List)) and scope is self.g
                and any(isinstance(e, ast.Name) and e.id in self.overrides for e in tgt.elts)):
            return self._override_unpacking(st, tgt, scope)
        mpi = self._mpi(st.value, scope)
        if mpi is not None and all(isinstance(t, ast.Name) for t in st.targets):
            for t in st.targets:
                scope[t.id] = _MpiValue(mpi)
            return self._record(st, "skipped", f"MPI {mpi} (the translation is serial: rank 0)")
        try:
            val = self.eval(st.value, scope)
        except _Unsupported:
            alias = self._grid_alias(st, scope)
            if alias is None:
                raise
            scope[st.targets[0].id] = alias
            return self._record(st, "translated", "grid expression: substituted into the field "
                                                  "data that use it (f['g'] = ...)")
        for t in st.targets:
            self._bind(t, val, scope)
        status, note = self._describe(st, val, scope)
        self._record(st, status, note)

    def _grid_alias(self, st: ast.Assign, scope: dict) -> _GridAlias | None:
        """``x = r*np.cos(phi)``, ``xc = x - 2`` (-5a): a grid alias when the
        target is one name and the expression reads only grids, numbers, earlier grid aliases
        and whitelisted NumPy / SciPy functions (no field data, no arrays: their value could
        change before the use); else None (the statement stays unsupported)."""
        if len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name):
            return None
        try:
            node = self._inline_grid_aliases(st.value, scope)
        except _Unsupported:
            return None
        if any(isinstance(n, (ast.Subscript, ast.Lambda, ast.NamedExpr)) for n in ast.walk(node)):
            return None
        env = {}
        for n in ast.walk(node):
            if isinstance(n, ast.Name):
                v = scope.get(n.id, self.g.get(n.id))
                if isinstance(v, bool) or not isinstance(v, (_Grid, int, float, complex, np.number,
                                                             _Module, _NpFunc, _D3)):
                    return None
                env[n.id] = v
        if not any(isinstance(v, _Grid) for v in env.values()):
            return None
        try:
            self._check_data_rhs(node, scope, None)
        except _Unsupported:
            return None
        name = st.targets[0].id
        return _GridAlias(f"'{name} = {ast.unparse(st.value)[:50]}' is a grid expression: it is "
                          "translated only inside field data (f['g'] = ...), where it is "
                          "substituted; elsewhere declare a Field (for a coefficient) or write "
                          "the expression inline", st.lineno, False, node=node, env=env)

    def _inline_grid_aliases(self, node: ast.AST, scope: dict) -> ast.AST:
        """A copy of ``node`` with every name bound to a grid alias replaced by its expression;
        refused when a name the alias read was rebound since (the substitution would read the
        new value, the script read the old one)."""
        outer = self

        class _Sub(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                v = scope.get(n.id, outer.g.get(n.id))
                if not (isinstance(v, _GridAlias) and isinstance(n.ctx, ast.Load)):
                    return n
                for k, old in v.env.items():
                    if scope.get(k, outer.g.get(k)) is not old:
                        raise _Unsupported(
                            f"'{n.id}' (grid expression of line {v.line}) reads '{k}', rebound "
                            f"since: write the expression of '{n.id}' inline in the field data")
                return ast.copy_location(copy.deepcopy(v.node), n)

        return _Sub().visit(copy.deepcopy(node))

    def _override_unpacking(self, st: ast.Assign, tgt: ast.AST, scope: dict) -> None:
        """``Nx, Nz = 256, 64`` with ``overrides={'Nx': 64}``: the overridden names take the
        caller's values, the others the script's (the override of a name bound
        by tuple unpacking used to be ignored, silently)."""
        names = [e.id if isinstance(e, ast.Name) else None for e in tgt.elts]
        if any(n is None for n in names):
            raise _Unsupported("override of a name inside a nested unpacking target")
        if isinstance(st.value, (ast.Tuple, ast.List)) and len(st.value.elts) == len(names):
            vals = [self.overrides[n] if n in self.overrides else self.eval(v, scope)
                    for n, v in zip(names, st.value.elts, strict=True)]
        else:
            val = self.eval(st.value, scope)
            if not isinstance(val, (tuple, list)) or len(val) != len(names):
                raise _Unsupported("tuple unpacking of a value of another length")
            vals = [self.overrides.get(n, v) for n, v in zip(names, val, strict=True)]
        done = [n for n in names if n in self.overrides]
        for n, v in zip(names, vals, strict=True):
            self._bind(ast.Name(id=n), v, scope)
        self.overrides_used.update(done)
        text = ", ".join(f"{n} = {self.overrides[n]!r}" for n in done)
        self._code(st, "; ".join(f"{n} = {v!r}" for n, v in zip(names, vals, strict=True)))
        self._record(st, "translated", f"value overridden by the caller: {text}")

    def _bind(self, t: ast.AST, val: Any, scope: dict) -> None:
        if isinstance(t, ast.Name):
            if isinstance(val, Field) and val.name.startswith("_unnamed"):
                val = self._rename(val, t.id)
            scope[t.id] = val
            if isinstance(val, _Grid):
                self.grids[t.id] = val.coord
        elif isinstance(t, (ast.Tuple, ast.List)):
            if not isinstance(val, (tuple, list)) or len(val) != len(t.elts):
                raise _Unsupported("tuple unpacking of a value of another length")
            for tt, vv in zip(t.elts, val, strict=True):
                self._bind(tt, vv, scope)
        else:
            raise _Unsupported(f"assignment target {type(t).__name__}")

    def _rename(self, f: Field, name: str) -> Field:
        """``f = dist.Field(bases=...)`` without name=: Dedalus leaves it anonymous; Conatus
        fields have names: the assigned variable's name is used (declared)."""
        g = Field(name, f.domain, f.tensorsig, f.dtype)
        self.note(f"unnamed Dedalus field named '{name}' after its variable")
        self.fields[name] = g
        return g

    def _describe(self, st: ast.Assign, val: Any, scope: dict) -> tuple[str, str]:
        name = ast.unparse(st.targets[0])
        if isinstance(val, _Opaque):
            return "unsupported", f"depends on line {val.line}: {val.reason}"
        if isinstance(val, (tuple, list)) and any(isinstance(v, _Grid) for v in val):
            return "translated", "grid coordinates: used for initial / given data only"
        if isinstance(val, _Grid):
            return "translated", "grid coordinate: used for initial / given data only"
        if isinstance(val, _Module):
            return "skipped", "output only"
        if isinstance(val, _SolverDecl):
            s = val.scheme
            return "translated", (f"solver: IVPSolver(plan, '{s}', dt) (dt from the time loop)"
                                  if s else "solver of the problem")
        self._code(st, f"{name} = {_code_of(val, name)}")
        return "translated", ""

    def augassign(self, st: ast.AugAssign, scope: dict) -> None:
        if _is_field_data(st.target):
            op = {ast.Mult: "*=", ast.Add: "+=", ast.Sub: "-=", ast.Div: "/="}.get(type(st.op))
            if op is None:
                raise _Unsupported("in-place operation on field data")
            return self.field_data(st, st.target, op, scope)
        if isinstance(st.target, ast.Name):
            cur = self.eval(st.target, scope)
            rhs = self.eval(st.value, scope)
            if isinstance(cur, (np.ndarray, list)):
                # Python changes a mutable value in place: every name bound to the same array or
                # list sees the change (review H6: b = a; b += 1 left a unchanged)
                import operator
                fn = {ast.Add: operator.iadd, ast.Sub: operator.isub, ast.Mult: operator.imul,
                      ast.Div: operator.itruediv, ast.FloorDiv: operator.ifloordiv,
                      ast.Pow: operator.ipow, ast.Mod: operator.imod}.get(type(st.op))
                if fn is None or isinstance(rhs, (_Grid, E.Expr)):
                    raise _Unsupported("in-place operation on an array or list")
                _check_binop(st.op, cur, rhs)
                val = fn(cur, rhs)
            else:
                val = self._binop(st.op, cur, rhs)
            scope[st.target.id] = val
            return self._record(st, "translated")
        raise _Unsupported("augmented assignment")

    def set_attribute(self, st: ast.Assign, tgt: ast.Attribute, scope: dict) -> None:
        obj = self.eval(tgt.value, scope)
        try:
            val = self.eval(st.value, scope)
        except _Skip as s:
            if isinstance(obj, _SolverDecl):
                # solver.stop_iteration = args.n was skipped as output and the stop
                # rule dropped (Dedalus ran 10 steps, the translation 1000)
                raise _Unsupported(f"solver.{tgt.attr} from a value the translator does not "
                                   f"read ({s}): the run would stop elsewhere; write the "
                                   "number in the script (solver.stop_iteration = 10), or call "
                                   "run(steps=n) on the translated simulation") from None
            raise
        if isinstance(obj, _SolverDecl):
            if tgt.attr == "stop_sim_time":
                self.stop_sim_time = val
                return self._record(st, "translated", "run to this time: the steps Dedalus takes "
                                                      "to reach it on its float sim_time "
                                                      "(tr.steps())")
            if tgt.attr == "stop_iteration":
                self.stop_iteration = val
                return self._record(st, "translated", "number of steps: solver.run(n)")
            if tgt.attr == "stop_wall_time":
                # a stop rule too: the translation assumes the run ends before it (review P1)
                self.approx("stop_wall_time: the wall-clock limit is not reproduced; the run "
                            "is assumed to end on stop_iteration / stop_sim_time first")
                return self._record(st, "translated", "wall-clock limit")
            if tgt.attr == "sim_time":
                #-5d: say how to start at that time
                t0 = ast.unparse(st.value)
                raise _Unsupported(
                    f"solver.sim_time = {t0}: the start time is not translated (a Conatus run "
                    "starts at t = 0, and tr.steps() counts the steps to stop_sim_time from 0). "
                    f"To start at t = {t0}: s = tr.ivp_solver(allow_incomplete=True); "
                    f"s.set_state(tr.initial_state(allow_incomplete=True), t={t0}); then "
                    f"s.run(n) with n = round((stop_sim_time - {t0})/dt). If the equations do "
                    f"not depend on t, removing the line and lowering stop_sim_time by {t0} "
                    "gives the same run")
        raise _Unsupported(f"attribute assignment .{tgt.attr}")

    def expr_stmt(self, st: ast.Expr, scope: dict) -> None:
        v = st.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute):
            owner_node, meth = v.func.value, v.func.attr
            if isinstance(owner_node, ast.Name) and owner_node.id in ("logger", "plt", "print",
                                                                     "logging"):
                raise _Skip("logging / plotting")
            owner = self.eval(owner_node, scope)
            if isinstance(owner, _Module) and owner.name.startswith("ignored"):
                raise _Skip("output only")
            if isinstance(owner, _ProblemDecl) and meth in ("add_equation", "add_bc"):
                try:
                    return self.add_equation(st, owner, v, scope)
                except _Skip as s:          # an equation is never output: f-string, data read
                    raise _Unsupported(f"equation not translated ({s})") from None
            if isinstance(owner, _SolverDecl):
                return self.solver_call(st, owner, meth, v, scope)
            if isinstance(owner, Field):
                if meth == "fill_random":
                    self._mark([owner], st, "fill_random (Dedalus's random layout is not "
                                            "reproducible elsewhere)")
                    raise _Unsupported("fill_random: Dedalus's random field (its RNG and "
                                       "layout) cannot be reproduced; write an explicit "
                                       "initial condition")
                if meth in ("low_pass_filter", "high_pass_filter"):
                    self._mark([owner], st, meth)
                    raise _Unsupported(f"{meth}: spectral filtering of data (Dedalus-specific "
                                       "layout): not translated")
                if meth in ("change_scales", "require_scales", "require_grid_space",
                            "require_coeff_space"):
                    if (meth in ("change_scales", "require_scales") and v.args
                            and self.consumed is None):
                        sc = self.eval(v.args[0], scope)
                        if not all(x == 1 for x in np.atleast_1d(np.asarray(sc, float))):
                            self.approx(_SCALE_NOTE)
                            return self._record(st, "translated", "data scale of "
                                                f"{owner.name}")
                    raise _Skip("layout / output setting")
            if isinstance(owner, _Opaque):
                raise _Unsupported(f"depends on line {owner.line}: {owner.reason}")
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "print":
            raise _Skip("print")
        self.eval(v, scope)
        self._record(st, "translated")

    def add_equation(self, st, decl: _ProblemDecl, call: ast.Call, scope: dict) -> None:
        if len(call.args) != 1 or call.keywords:
            raise _Unsupported("add_equation with several arguments")
        arg = call.args[0]
        pb = decl.problem
        if isinstance(arg, ast.JoinedStr):
            arg = ast.Constant(self._fstring(arg, scope))
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            text = arg.value
            names = decl.namespace if decl.namespace is not None else scope
            text = self._qualified_names(text, names)
            text, extra = self._coordinate_subscripts(text, names)
            ns = self._namespace({**names, **extra} if extra else names)
            try:
                eq = parse_equation(text, ns)
            except Exception:
                # a grid alias named in the equation: say why it is not a symbol there
                for w in dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)):
                    v = names.get(w)
                    if isinstance(v, _GridAlias):
                        raise _Unsupported(f"'{w}' in an equation string: {v.reason}") from None
                raise
            self._notes += ns.notes
            if ns.shadowed:
                self.note("namespace functions used: " + ", ".join(sorted(ns.shadowed)))
        else:
            val = self.eval(arg, scope)
            if not isinstance(val, tuple) or len(val) != 2:
                raise _Unsupported("add_equation argument is neither a string nor (lhs, rhs)")
            eq = Equation(val[0], val[1])
        lhs = _rewrite_div_outer(eq.lhs, self._notes)
        rhs = _rewrite_div_outer(eq.rhs, self._notes)
        eq = Equation(lhs, rhs)
        pb.add_equation(eq)
        self._code(st, f"problem.add_equation({to_string(eq)!r})")
        self._record(st, "translated")

    def _qualified_names(self, text: str, names: dict) -> str:
        """Module-qualified names inside an equation string (r051d2, f976): Dedalus evaluates
        the string in the problem namespace, so ``d3.Integrate(b, x)`` or ``np.exp(b)`` are the
        operators of that module. Each is rewritten to the bare grammar name with the same
        meaning (``_QUALIFIED_D3``, the pointwise NumPy functions of ``_NP_EXPR``, the NumPy
        constants as numbers), and the rewrite is noted. A qualified name outside these tables,
        a module the namespace does not hold, or a bare name the namespace binds to something
        else (the rewrite would change its meaning) is refused naming the term."""
        import io
        import tokenize
        try:
            toks = [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
                    if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER,
                                      tokenize.INDENT, tokenize.DEDENT)]
        except (tokenize.TokenError, SyntaxError, IndentationError):
            return text                    # the equation parser reports the syntax error
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))

        def off(rc):
            return starts[rc[0] - 1] + rc[1]

        edits = []
        i = 0
        while i < len(toks):
            t = toks[i]
            chained = i > 0 and toks[i - 1].string == "."
            if (t.type == tokenize.NAME and not chained and i + 2 < len(toks)
                    and toks[i + 1].string == "." and toks[i + 2].type == tokenize.NAME):
                j = i + 2
                while j + 2 < len(toks) and toks[j + 1].string == "." \
                        and toks[j + 2].type == tokenize.NAME:
                    j += 2
                term = text[off(t.start):off(toks[j].end)]
                mod = names.get(t.string)
                if j != i + 2:
                    raise _Unsupported(f"'{term}' in an equation string: only one level of "
                                       "module attribute (d3.<name>, np.<name>) is translated")
                attr = toks[i + 2].string
                if isinstance(mod, _D3):
                    bare = _QUALIFIED_D3.get(attr)
                elif isinstance(mod, _Module) and mod.name == "numpy":
                    bare = attr if attr in _NP_EXPR else None
                    if attr in ("pi", "e", "inf"):
                        bare = repr(float(getattr(np, attr)))
                else:
                    raise _Unsupported(
                        f"'{term}' in an equation string: '{t.string}' is "
                        + ("not in the problem namespace" if mod is None else
                           f"not dedalus.public or numpy ({type(mod).__name__})"))
                if bare is None:
                    raise _Unsupported(f"'{term}' in an equation string has no Conatus "
                                       "translation (write the operator by its Dedalus "
                                       "short name, e.g. integ, lap, grad, interp)")
                if bare[0].isalpha() and bare in names and names[bare] is not None:
                    raise _Unsupported(f"'{term}' in an equation string: the namespace binds "
                                       f"'{bare}' to something else, so the bare name would not "
                                       "mean the same operator")
                edits.append((off(t.start), off(toks[j].end), bare, term))
                i = j + 1
                continue
            i += 1
        for a, b, bare, _ in reversed(edits):
            text = text[:a] + (f"({bare})" if not bare[0].isalpha() else bare) + text[b:]
        if edits:
            self.note("module-qualified names in the equation read as: " + ", ".join(
                f"{term} -> {bare}" for _, _, bare, term in edits))
        return text

    def _coordinate_subscripts(self, text: str, names: dict) -> tuple[str, dict]:
        """``coords['x']`` inside an equation string (-5c): Dedalus evaluates
        it to the coordinate, so ``d3.Differentiate(u, coords['x'])`` is d/dx. Each such term is
        replaced by a fresh name bound to that Coordinate (read as a coordinate by diff, integ,
        ...; as an operand it is refused, as in Dedalus). A subscript of a coordinate system that
        is not one of its coordinate names is refused naming the term (the grammar used to read
        it as a component index)."""
        import io
        import tokenize
        try:
            toks = [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
                    if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER,
                                      tokenize.INDENT, tokenize.DEDENT)]
        except (tokenize.TokenError, SyntaxError, IndentationError):
            return text, {}
        starts = [0]
        for line in text.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))

        def off(rc):
            return starts[rc[0] - 1] + rc[1]

        edits, extra = [], {}
        for i, t in enumerate(toks):
            if (t.type != tokenize.NAME or (i > 0 and toks[i - 1].string == ".")
                    or i + 1 >= len(toks) or toks[i + 1].string != "["):
                continue
            cs = names.get(t.string)
            if not isinstance(cs, CoordinateSystem):
                continue
            ok = (i + 3 < len(toks) and toks[i + 2].type == tokenize.STRING
                  and toks[i + 3].string == "]")
            end = toks[i + 3].end if ok else toks[i + 1].end
            term = text[off(t.start):off(end)]
            key = None
            if ok:
                try:
                    key = ast.literal_eval(toks[i + 2].string)
                except (ValueError, SyntaxError):
                    key = None
            coord = None
            if isinstance(key, str):
                try:
                    coord = cs[key]
                except (KeyError, IndexError, ValueError, TypeError):
                    coord = None
            if not isinstance(coord, Coordinate):
                raise _Unsupported(f"'{term}' in an equation string: a subscript of the "
                                   f"coordinate system '{t.string}' must be one of its "
                                   "coordinate names (coords['x']); or write the coordinate "
                                   "name itself (diff(u, x))")
            fresh = f"_coord_{t.string}_{key}"
            while fresh in names:
                fresh += "_"
            extra[fresh] = coord
            edits.append((off(t.start), off(end), fresh, term))
        for a, b, new, _ in reversed(edits):
            text = text[:a] + new + text[b:]
        if edits:
            self.note("coordinates in the equation read as: " + ", ".join(dict.fromkeys(
                f"{term} -> {extra[fresh].name}" for _, _, fresh, term in edits)))
        return text, extra

    def _fstring(self, node: ast.JoinedStr, scope: dict) -> str:
        """Text of an f-string equation; only numbers and strings are formatted (Python's own
        formatting, so the digits are the script's)."""
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
                continue
            val = self.eval(v.value, scope)
            if isinstance(val, bool) or not isinstance(val, (int, float, complex, np.number,
                                                              str)):
                raise _Unsupported(f"f-string equation formats a {type(val).__name__} "
                                   f"('{ast.unparse(v.value)}'): only numbers and strings")
            if v.conversion in (ord("r"), ord("a")):
                val = repr(val) if v.conversion == ord("r") else ascii(val)
            elif v.conversion == ord("s"):
                val = str(val)
            spec = self._fstring(v.format_spec, scope) if v.format_spec is not None else ""
            parts.append(format(val, spec))
        return "".join(parts)

    def _namespace(self, scope: dict) -> Namespace:
        vals: dict[str, Any] = {}
        for k, v in scope.items():
            if isinstance(v, (_Opaque, _Module, _D3, _ProblemDecl, _SolverDecl, _Dist, _Scheme)):
                continue
            if isinstance(v, _Bundle):
                continue
            vals[k] = v
        vals.setdefault("trace", lambda A: _trace(A, self._notes))
        return Namespace(vals, tensor_product="outer")

    def solver_call(self, st, solver: _SolverDecl, meth: str, call: ast.Call, scope) -> None:
        if meth in ("step", "solve", "solve_dense", "solve_sparse"):
            self.consumed = self.consumed or f"solver.{meth} (line {st.lineno})"
        if meth == "step":
            # a lone step outside the time loop: one step, no stop check (a small
            # first step before the loop was dropped and complete=True)
            e = self._step_dt(call)
            try:
                dt = self.eval(e, scope) if e is not None else None
            except _Skip as s:
                raise _Unsupported(f"time step {ast.unparse(e)}: {s}") from None
            if not _is_num(dt):
                self.runs_ok = False
                raise _Unsupported(f"time step {ast.unparse(e) if e is not None else '(none)'} "
                                   "is not a translated number")
            clash = self._add_run(dt, 0, st.lineno)
            if clash:
                raise _Unsupported(clash)
            return self._record(st, "translated", "one step of the fixed dt (counted in "
                                                  "tr.steps())")
        if meth == "solve":
            return self._record(st, "translated", "LBVP/NLBVP solve: plan.solve(...) / "
                                                  "NewtonSolver")
        if meth in ("solve_dense", "solve_sparse"):
            self.evp_requests.append(ast.unparse(call))
            return self._record(st, "approximated",
                                "eigenvalues(plan, group, method='dense'|'sparse', k=..., "
                                "target=...): the Dedalus subproblem index is not a Conatus "
                                "group index: select the group by its wavenumbers "
                                "(plan.group(m, k))")
        if meth in ("log_stats", "print_subproblem_ranks", "evaluate_handlers_now"):
            raise _Skip("run statistics / output")
        raise _Unsupported(f"solver.{meth}")


    def field_data(self, st, tgt, op: str, scope: dict) -> None:
        f, comp = _field_data_target(tgt, self, scope)
        if not isinstance(f, Field):
            raise _Unsupported("data of an object that is not a translated field")
        d = self.data.setdefault(f, _FieldData())
        if d.unsupported:
            raise _Unsupported(f"data of {f.name} already untranslatable ({d.unsupported})")
        if self.consumed:
            raise _Unsupported(f"grid data written after {self.consumed}: the translation "
                               "replays field data as the initial / given state only")
        late = self._late_lhs_write(f)
        if late:
            raise _Unsupported(late)
        self._check_component(f, comp)
        value = self._inline_grid_aliases(st.value, scope)      # grid aliases
        self._check_data_rhs(value, scope, f)
        # a copy of the scope, arrays and lists copied too: later rebinding of a grid name
        # (x = basis.global_grid(...) for plots) or an in-place change of an array (a += 1)
        # must not change the data statement written here (Dedalus copies the value)
        self.seq += 1
        d.ops.append((op, comp, value, _snapshot(scope), self.seq, st.lineno))
        self._record(st, "translated", f"grid data of {f.name}"
                                       + (f"[{comp}]" if comp is not None else "")
                                       + ": initial condition / given field (tr.data)")

    def _late_lhs_write(self, f: Field) -> str | None:
        """A reason when ``f`` is written after the IVP's ``build_solver`` and appears on the
        left-hand side of one of its equations, else None.

        Dedalus 3.0.5 builds an IVP's LHS matrices (M and L, NCCs included) once, in
        ``InitialValueSolver.__init__``: a later write keeps the old value in the implicit terms
        and takes the new one in the explicit right-hand side, evaluated at each step. The replay
        holds one value per field (the last), so an LHS field written late would run with the
        wrong value (3 % after 20 SBDF2 steps, reported complete): refused instead, and the
        two values are not emulated. RHS-only fields and the problem's variables (the initial
        state) keep the replay. LBVP and EVP solvers build their matrices at the first solve
        (after which data writes are refused anyway), NLBVP at each Newton iteration: not
        concerned."""
        s = self.solver
        if s is None or s.problem.kind != "IVP" or f in s.problem.problem.variables:
            return None
        eqs = [to_string(eq.lhs) for eq in s.problem.problem.equations
               if f in eq.lhs.free_fields()]
        if not eqs:
            return None
        first = eqs[0] if len(eqs[0]) <= 60 else eqs[0][:57] + "..."
        return (f"grid data of {f.name} written after build_solver (line {s.line}), and "
                f"{f.name} is on the left-hand side of {len(eqs)} equation(s) (e.g. '{first}'): "
                "Dedalus keeps the value at build_solver on the left-hand side (its implicit "
                "matrices are built there) and uses the new one only on the right-hand side; "
                "the translation holds one value per field, so it is not translated. Write the "
                "value before build_solver, or move the term to the right-hand side")

    def _check_component(self, f: Field, comp: Any) -> None:
        """``f['g'][i]``: a whole component of a vector field; any other index of grid data (a
        point, a slice, a component of a scalar field) is not translated (review H14)."""
        if comp is None:
            return
        dim = f.tensorsig[0].dim if f.rank == 1 else 0
        if not (isinstance(comp, (int, np.integer)) and not isinstance(comp, bool)
                and -dim <= comp < dim):
            raise _Unsupported(f"indexed grid data {f.name}['g'][{comp!r}]: only a whole "
                               "component of a vector field is translated")

    _DATA_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.FloorDiv, ast.Mod)

    def _check_data_rhs(self, node: ast.AST, scope: dict, target: Field) -> None:
        """Refuse, at the statement, a right-hand side of field data that the NumPy replay
        (``_GridEval``) cannot evaluate exactly as the script does (review H14: such statements
        used to be reported translated, then failed with a private or untyped error)."""
        def value(n: ast.AST) -> Any:
            try:
                return self.eval(n, scope)
            except _Skip as s:
                raise _Unsupported(f"'{ast.unparse(n)[:40]}' in field data: {s}") from None

        def check(n: ast.AST) -> None:
            if isinstance(n, ast.Subscript) and _is_field_data(n):
                g, comp = _field_data_target(n, self, scope)
                if not isinstance(g, Field):
                    raise _Unsupported("grid data of an object that is not a translated field")
                if g.domain.coordsys.key != target.domain.coordsys.key:
                    raise _Unsupported(f"grid data of {g.name} (another coordinate system)")
                self._check_component(g, comp)
                fd = self.data.get(g)
                if fd is not None and fd.unsupported:
                    raise _Unsupported(f"reads the grid data of {g.name}, not translated "
                                       f"({fd.unsupported})")
                return
            if isinstance(n, ast.Constant):
                return
            if isinstance(n, ast.Name):
                if n.id not in scope and n.id not in self.g:
                    raise _Unsupported(f"name '{n.id}' is not defined at this point")
                v = scope.get(n.id, self.g.get(n.id))
                if isinstance(v, _Opaque):
                    raise _Unsupported(f"'{n.id}' comes from line {v.line}: {v.reason}")
                if isinstance(v, (E.Expr, _Lambda)) or callable(v):
                    raise _Unsupported(f"'{n.id}' is a {type(v).__name__}, not a number, an "
                                       "array or a grid (write f['g'] for the data of a field)")
                return
            if isinstance(n, ast.BinOp):
                if not isinstance(n.op, self._DATA_BINOPS):
                    raise _Unsupported(f"operator {type(n.op).__name__} in field data")
                check(n.left)
                check(n.right)
                return
            if isinstance(n, ast.UnaryOp):
                if not isinstance(n.op, (ast.USub, ast.UAdd)):
                    raise _Unsupported(f"operator {type(n.op).__name__} in field data")
                check(n.operand)
                return
            if isinstance(n, ast.Call):
                if not isinstance(value(n.func), _NpFunc):
                    raise _Unsupported(f"call of {ast.unparse(n.func)[:40]} in field data (only "
                                       "the whitelisted NumPy / SciPy functions)")
                for a in n.args:
                    check(a.value if isinstance(a, ast.Starred) else a)
                for k in n.keywords:
                    if k.arg == "out":
                        raise _Unsupported("out= in field data")
                    check(k.value)
                return
            if isinstance(n, ast.Attribute):
                v = value(n)
                if not isinstance(v, (int, float, complex, np.number, type)):
                    raise _Unsupported(f"attribute '{ast.unparse(n)[:40]}' in field data")
                return
            if isinstance(n, ast.Tuple):
                for e in n.elts:
                    check(e)
                return
            raise _Unsupported(f"construct {type(n).__name__} ('{ast.unparse(n)[:40]}') in field "
                               "data")
        check(node)

    # problems ----------------------------------------------------------------------------------
    def make_problem(self, kind: str, variables, time=None, eigenvalue=None,
                     namespace=None) -> _ProblemDecl:
        vs = list(variables)
        for v in vs:
            if not isinstance(v, Field):
                raise _Unsupported(f"problem variable {v!r} is not a translated field")
        if namespace is not None:
            if not (isinstance(namespace, dict) and all(isinstance(k, str) for k in namespace)):
                raise _Unsupported("problem namespace that is neither locals() nor a mapping of "
                                   "names")
            namespace = dict(namespace)
            self.note("equations of this problem read with its own namespace "
                      f"({', '.join(repr(k) for k in sorted(namespace, key=str)) or 'empty'}), "
                      "not the script's names")
        extra = (namespace,) if namespace is not None else ()
        if kind == "EVP":
            s = self._to_parameter(eigenvalue, complex, extra)
            pb = EVP(vs, eigenvalue=s)
        elif kind == "IVP":
            pb = IVP(vs)
            if time is not None:
                self._to_parameter(time, float, extra)
                self.note(f"time field '{time.name}' -> Parameter, "
                          f"IVPSolver(..., time_parameter='{time.name}')")
        else:
            pb = {"LBVP": LBVP, "NLBVP": NLBVP}[kind](vs)
        decl = _ProblemDecl(pb, kind, time, namespace)
        self.problems.append(decl)
        return decl

    def _to_parameter(self, f: Any, dtype, extra: tuple = ()) -> Parameter:
        """A 0-dimensional Dedalus field used as eigenvalue / time -> a Parameter, everywhere
        (the script's scopes and ``extra``: a problem's own namespace)."""
        if isinstance(f, Parameter):
            return f
        if not isinstance(f, Field) or f.domain.bases:
            raise _Unsupported("eigenvalue / time must be a field without bases")
        p = Parameter(f.name, dtype=dtype)
        for scope in (self.g,) + tuple(self._scopes) + tuple(extra):
            for k, v in list(scope.items()):
                if v is f:
                    scope[k] = p
                elif isinstance(v, E.Expr) and f in v.free_fields():
                    scope[k] = v.substitute({f: p})
        self.note(f"0-dimensional field '{f.name}' -> Parameter('{f.name}', dtype="
                  f"{np.dtype(dtype).name})")
        return p

    _scopes: tuple = ()

    def set_outer_scopes(self, *scopes: dict) -> None:
        """Local scopes searched after the globals (the body of a script's entry function)."""
        self._scopes = scopes

    def build_solver(self, decl: _ProblemDecl, *args, **kw) -> _SolverDecl:
        """``problem.build_solver(timestepper, **options)``: the declared scheme."""
        scheme = None
        if args:
            s = args[0]
            if not isinstance(s, _Scheme):
                raise _Unsupported("time stepper is not a known Dedalus scheme")
            scheme = s.name
        for k in kw:
            if k == "entry_cutoff":
                self.note("entry_cutoff: Conatus does not zero matrix entries")
            elif k == "ncc_cutoff":
                self.approx(f"ncc_cutoff={kw[k]}: pass ncc_cutoff to discretize (Conatus "
                            "truncates NCC expansions only when declared)")
            elif k in ("matrix_coupling", "matsolver", "enforce_real_cadence",
                       "warmup_iterations"):
                self.note(f"{k}: internal Dedalus solver option, no Conatus equivalent needed")
            else:
                raise _Unsupported(f"build_solver option {k}")
        if decl.kind == "IVP" and scheme is None:
            raise _Unsupported("IVP solver without a time stepper")
        if self.consumed and self.solver is not None and self.solver.problem is not decl:
            # two IVPs in sequence on the same field were translated as the last
            # one alone ("approximated"), 170 % off: the first stage is not replayed
            raise _Unsupported(f"a second solver after {self.consumed}: the translation keeps "
                               "one problem and does not replay the earlier stage, whose final "
                               "state this one starts from; translate each stage as its own "
                               "script and pass the state with set_state")
        self.solver = _SolverDecl(decl, scheme, self.line)
        return self.solver

    def d3_name(self, name: str) -> Any:
        """A public name of ``dedalus.public``. Private and dunder names are refused (security
       ): ``d3.__dict__``, ``d3.tr`` or ``d3.__reduce_ex__(1)`` handed the script
        the translator's own interpreter and ``copyreg`` callables, a door out of the sandbox."""
        if name.startswith("_") or name == "tr":
            raise _Unsupported(f"dedalus.public.{name}: not a public name of Dedalus (private and "
                               "dunder attributes are never resolved by the translator)")
        return getattr(self.d3, name)

    # expressions ------------------------------------------------------------------------------
    def eval(self, node: ast.AST, scope: dict) -> Any:
        m = getattr(self, "_e_" + type(node).__name__, None)
        if m is None:
            raise _Unsupported(f"Python construct {type(node).__name__} "
                               f"('{ast.unparse(node)[:40]}')")
        return m(node, scope)

    def _e_Constant(self, n, scope):
        return n.value

    def _e_Name(self, n, scope):
        if n.id in scope:
            v = scope[n.id]
        elif n.id in self.g:
            v = self.g[n.id]
        elif n.id in ("abs", "min", "max", "float", "int", "complex", "len", "range", "round"):
            return _NpFunc("builtins", n.id)
        elif n.id in ("locals", "globals"):
            return lambda: None          # namespace=locals(): the translator's own scope is used
        else:
            raise _Unsupported(f"name '{n.id}' is not defined at this point")
        if isinstance(v, _Opaque):
            if v.skip:
                raise _Skip(f"uses '{n.id}' ({v.reason})")
            raise _Unsupported(f"'{n.id}' comes from line {v.line}: {v.reason}")
        return v

    def _e_Tuple(self, n, scope):
        return tuple(self.eval(e, scope) for e in n.elts)

    def _e_List(self, n, scope):
        return [self.eval(e, scope) for e in n.elts]

    def _e_Lambda(self, n, scope):
        return _Lambda(n, scope, self)

    def _e_UnaryOp(self, n, scope):
        v = self.eval(n.operand, scope)
        if isinstance(n.op, ast.USub):
            return -v
        if isinstance(n.op, ast.UAdd):
            return v
        if isinstance(n.op, ast.Not):
            return not v
        raise _Unsupported("unary operator")

    def _e_BinOp(self, n, scope):
        return self._binop(n.op, self.eval(n.left, scope), self.eval(n.right, scope))

    def _binop(self, op, a, b):
        if isinstance(a, _Grid) or isinstance(b, _Grid):
            raise _Unsupported("arithmetic on grids outside field data (a grid is not a "
                               "symbol; declare a Field for a coefficient)")
        _check_binop(op, a, b)
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            if isinstance(a, E.Expr) and isinstance(b, E.Expr) and a.rank and b.rank:
                self.note(f"'{a}*{b}' of two tensors -> outer (Dedalus convention)")
                return E.outer(a, b)
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Pow):
            return a ** b
        if isinstance(op, ast.MatMult):
            return E.dot(a, b)
        if isinstance(op, ast.FloorDiv):
            return a // b
        if isinstance(op, ast.Mod):
            return a % b
        raise _Unsupported("binary operator")

    def _e_Subscript(self, n, scope):
        obj = self.eval(n.value, scope)
        key = self.eval(n.slice, scope)
        if isinstance(obj, CoordinateSystem) and isinstance(key, str):
            return obj[key]
        if isinstance(obj, (tuple, list)) and isinstance(key, int):
            return obj[key]
        if isinstance(obj, dict):
            return obj[key]
        if isinstance(obj, Field) and (key in ("g", "c") or (isinstance(key, tuple) and key
                                                              and key[0] in ("g", "c"))):
            raise _DataRead(obj)
        if isinstance(obj, E.Expr) and isinstance(key, int):
            return E.comp(obj, key)
        if isinstance(obj, _SolverDecl):
            raise _Unsupported("solver internals")
        raise _Unsupported(f"subscript of {type(obj).__name__}")

    def _e_Attribute(self, n, scope):
        obj = self.eval(n.value, scope)
        a = n.attr
        if isinstance(obj, _D3):
            return self.d3_name(a)
        if isinstance(obj, _Module):
            if obj.name == "numpy":
                if a not in _NP_ALLOWED:
                    raise _Unsupported(f"numpy.{a} is not in the translator's whitelist")
                v = getattr(np, a)
                return v if not callable(v) or isinstance(v, type) else _NpFunc("numpy", a)
            if obj.name == "scipy.special":
                if a not in _SCIPY_SPECIAL:
                    raise _Unsupported(f"scipy.special.{a} is not in the whitelist")
                return _NpFunc("scipy.special", a)
            return _Module(f"{obj.name}.{a}")        # still ignored (e.g. MPI.COMM_SELF)
        if isinstance(obj, _Bundle):
            if a in ("edge", "radial_basis", "outer_edge", "inner_edge"):
                if a in ("outer_edge", "inner_edge"):
                    return obj.edge
                return getattr(obj, a)
            if a == "derivative_basis":
                return obj.derivative_basis
            raise _Unsupported(f"{obj.kind}.{a}")
        if isinstance(obj, Basis):
            if a == "derivative_basis":
                return lambda lam=1: LiftBasis(obj, int(lam))
            if a == "clone_with":
                raise _Unsupported("basis.clone_with")
            if a in ("global_grid", "local_grid"):
                raise _Skip("output grid")
            raise _Unsupported(f"basis attribute .{a}")
        if isinstance(obj, CoordinateSystem):
            if a == "unit_vector_fields":
                return lambda dist=None: tuple(unit_vector(c) for c in obj.coords)
            if a == "coords":
                return obj.coords
            if a == "cartesian":
                raise _Skip("output grid")
            raise _Unsupported(f"coordinate system attribute .{a}")
        if isinstance(obj, _Dist):
            if a not in _DIST_METHODS:       # refused here, not only when called
                raise _Unsupported(f"dist.{a}")
            return _DistMethod(self, obj, a)
        if isinstance(obj, _ProblemDecl):
            if a == "build_solver":
                return lambda *args, **kw: self.build_solver(obj, *args, **kw)
            raise _Unsupported(f"problem.{a} outside add_equation")
        if isinstance(obj, _SolverDecl):
            if a in ("sim_time", "iteration", "proceed"):
                raise _Skip("solver run-time state")
            if a in ("eigenvalues", "eigenvectors", "state", "subsystems"):
                raise _Skip("results read after the solve (post-processing)")
            if a == "evaluator":
                # file handlers and tasks read the state and write files: they do not change
                # the solution, so they are output only (skipped with this note), not a gap
                # that makes the translation incomplete (0.3.1 review)
                raise _Skip("analysis output (file handlers, tasks) is not written: use "
                            "conatus.runs.track / solver.run(record=...) and Studio telemetry")
            if a in ("subproblems", "subproblems_by_group"):
                # selecting the subproblem to solve changes nothing in the problem; the solve
                # line says how Conatus selects the group (0.3.1 review: unsupported refused
                # the official pipe-flow example)
                raise _Skip("Dedalus subproblem selection: select the Conatus group with "
                            "plan.group(m, k)")
            raise _Unsupported(f"solver.{a}")
        if isinstance(obj, E.Expr):
            if a in ("allgather_data", "gather_data", "change_scales", "copy", "data"):
                raise _Skip("field data for output")
            if a == "evaluate":
                raise _Skip("evaluation for output")
            raise _Unsupported(f"expression attribute .{a}")
        if isinstance(obj, (complex, float, int, np.number)) and a in ("real", "imag"):
            return getattr(obj, a)
        raise _Unsupported(f"attribute .{a} of {type(obj).__name__}")

    def _e_Call(self, n, scope):
        f = self.eval(n.func, scope)
        args = []
        for a in n.args:
            if isinstance(a, ast.Starred):
                args.extend(self.eval(a.value, scope))
            else:
                args.append(self.eval(a, scope))
        kw = self._keywords(n.keywords, scope)
        if isinstance(f, _Module):
            raise _Skip("output only")
        if isinstance(f, _Opaque):
            raise _Unsupported(f"call of an untranslated object (line {f.line}): {f.reason}")
        if not callable(f):
            raise _Unsupported(f"call of a {type(f).__name__}")
        # every callable here was created by the translator (or given by the caller in
        # overrides): d3 names, whitelisted NumPy/SciPy, script lambdas (interpreted), methods
        return f(*args, **kw)

    def _keywords(self, keywords: list[ast.keyword], scope: dict) -> dict:
        """Keyword arguments of a call, ``**mapping`` expanded (``**opts`` used to be dropped without a word, so ``RealFourier(..., **{'dealias': 1.5})``
        came back with dealias=1). A ``**`` value that is not a mapping of names is refused."""
        kw: dict = {}
        for k in keywords:
            val = self.eval(k.value, scope)
            if k.arg is not None:
                items = [(k.arg, val)]
            elif isinstance(val, dict) and all(isinstance(x, str) for x in val):
                items = list(val.items())
            else:
                raise _Unsupported(f"'**{ast.unparse(k.value)}' is not a mapping of argument "
                                   "names the translator can read")
            for name, v in items:
                if name in kw:
                    raise _Unsupported(f"keyword argument '{name}' given twice")
                kw[name] = v
        return kw

    def _e_JoinedStr(self, n, scope):
        raise _Skip("formatted string")

    def _e_Compare(self, n, scope):
        raise _Unsupported("comparison")

    def _e_Dict(self, n, scope):
        return {self.eval(k, scope): self.eval(v, scope) for k, v in zip(n.keys, n.values, strict=True)}

    def _e_Slice(self, n, scope):
        raise _Unsupported("slice")

    # code generation --------------------------------------------------------------------------
    def _code(self, st, text: str) -> None:
        self.code.append((st.lineno, text))


def _snapshot(scope: dict) -> dict:
    """A copy of a scope in which arrays and lists are copied as well (value at this point)."""
    def frozen(v: Any, depth: int = 0) -> Any:
        if isinstance(v, np.ndarray):
            return v.copy()
        if depth < 4 and isinstance(v, list):
            return [frozen(x, depth + 1) for x in v]
        if depth < 4 and isinstance(v, tuple) and type(v) is tuple:
            return tuple(frozen(x, depth + 1) for x in v)
        if depth < 4 and isinstance(v, dict) and type(v) is dict:
            return {k: frozen(x, depth + 1) for k, x in v.items()}
        return v
    return {k: frozen(v) for k, v in scope.items()}


@dataclass
class _NpFunc:
    """A whitelisted numerical function: NumPy / SciPy on numbers and arrays, IR node on Exprs."""
    module: str
    name: str

    def __call__(self, *args, **kw):
        if any(isinstance(a, E.Expr) for a in args):
            if self.name in _NP_EXPR and len(args) == 1 and not kw:
                return _NP_EXPR[self.name](args[0])
            raise _Unsupported(f"{self.module}.{self.name} of a symbolic expression")
        if any(isinstance(a, _Grid) for a in args):
            raise _Unsupported("function of a grid outside field data")
        if self.module == "numpy":
            _check_array_size(self.name, args, kw)
            return getattr(np, self.name)(*args, **kw)
        if self.module == "builtins":
            return {"abs": abs, "min": min, "max": max, "float": float, "int": int,
                    "complex": complex, "len": len, "range": range, "round": round}[self.name](
                *args, **kw)
        import scipy.special as sp
        return getattr(sp, self.name)(*args, **kw)


_SCALE_NOTE = ("grid data at a scale other than 1: Conatus samples the data on the grid of the "
               "basis size, Dedalus at this scale and then truncates (equal for data the basis "
               "resolves)")

#: the Distributor methods the translator knows (dist.<other> is unsupported)
_DIST_METHODS = ("Field", "VectorField", "TensorField", "local_grid", "local_grids")


class _DistMethod:
    """Methods of a Dedalus Distributor: fields and grids."""

    def __init__(self, tr: _Interpreter, dist: _Dist, name: str) -> None:
        self.tr, self.dist, self.name = tr, dist, name

    def _domain(self, bases) -> Domain:
        if bases is None:
            bases = ()
        if not isinstance(bases, (tuple, list)):
            bases = (bases,)
        out = []
        for b in bases:
            if isinstance(b, _Bundle):
                out += b.bases
            elif isinstance(b, Basis):
                out.append(b)
            else:
                raise _Unsupported(f"field basis {b!r}")
        return Domain(self.dist.coordsys, out)

    def __call__(self, *args, **kw):
        n = self.name
        dtype = kw.pop("dtype", self.dist.dtype)
        if n in ("Field", "VectorField", "TensorField"):
            if n == "Field" and args:
                raise _Unsupported("Field with positional arguments")
            if n != "Field":
                cs = args[0] if args else kw.pop("coordsys", None)
                if cs is not self.dist.coordsys and not (isinstance(cs, CoordinateSystem)
                                                         and cs.key == self.dist.coordsys.key):
                    raise _Unsupported("vector/tensor field on another coordinate system")
            name = kw.pop("name", None)
            D = self._domain(kw.pop("bases", None))
            tensorsig = kw.pop("tensorsig", None)
            if kw:
                raise _Unsupported(f"{n} options {sorted(kw)}")
            if tensorsig is not None:
                raise _Unsupported("explicit tensorsig")
            sig = {"Field": (), "VectorField": (self.dist.coordsys,)}.get(n)
            if sig is None:
                raise _Unsupported("TensorField")
            f = Field(name or f"_unnamed{len(self.tr.fields)}", D, sig, dtype)
            self.tr.fields[f.name] = f
            return f
        if n in ("local_grid", "local_grids"):
            # a grid at another scale (scale=3/2): the data are sampled on the Conatus grid of
            # the basis size; Dedalus samples them at that scale and then truncates, which is the
            # same for data the basis resolves only (declared, sibling of G4)
            sc = kw.pop("scale" if n == "local_grid" else "scales", None)
            if kw:
                raise _Unsupported(f"dist.{n} options {sorted(kw)}")
            if sc is not None and not all(x == 1 for x in np.atleast_1d(np.asarray(sc, float))):
                self.tr.approx(_SCALE_NOTE)
        if n == "local_grid":
            b = args[0]
            if isinstance(b, _Bundle):
                raise _Unsupported("local_grid of a curvilinear basis: use local_grids")
            return _Grid(b.coord)
        if n == "local_grids":
            coords = []
            for b in args:
                coords += [x.coord for x in (b.bases if isinstance(b, _Bundle) else [b])]
            return tuple(_Grid(c) for c in coords)
        raise _Unsupported(f"dist.{n}")

# dedalus.public names allowed module-qualified inside an equation string (r051d2, f976), and the
# bare grammar name each one is read as. Each pair has one meaning in both programs: the bare
# names are the ones Dedalus's own parser aliases to these operators, and the ones this translator
# already reads in unqualified equation strings. Names Conatus strings refuse (trace, skew, ...)
# keep their bare name so that the same refusal (or the translator's trace rewrite) applies.
_QUALIFIED_D3 = {
    "integ": "integ", "Integrate": "integ", "Differentiate": "diff",
    "grad": "grad", "Gradient": "grad", "div": "div", "Divergence": "div",
    "lap": "lap", "Laplacian": "lap", "curl": "curl", "Curl": "curl",
    "dt": "dt", "TimeDerivative": "dt", "dot": "dot", "DotProduct": "dot",
    "cross": "cross", "CrossProduct": "cross", "interp": "interp", "Interpolate": "interp",
    "lift": "lift", "Lift": "lift", "trace": "trace", "Trace": "trace",
    "skew": "skew", "Skew": "skew", "transpose": "transpose", "TransposeComponents": "transpose",
    "ave": "ave", "Average": "Average",
}
