"""Dedalus translation: what an untranslated statement of a Dedalus script may change.

When the interpreter cannot translate a statement it must still know whether skipping it is safe:
a statement that writes field data in place (through a view, a method, ``out=``), passes a
translated object to a module the translator does not read, or solves again changes the
simulation and is reported unsupported; one that only reads is skipped as output. The rules live
in ``_StatementEffects``, a part of ``_Interpreter`` (``dedalus_interpreter``) kept apart because
it is a separate question from translating a statement.
"""
from __future__ import annotations

import ast
from typing import Any

from ..ir import Field
from ..ir import expr as E
from .dedalus_objects import (_DataAlias, _FieldData, _Module, _Opaque, _ProblemDecl,
                              _SolverDecl)


class _StatementEffects:
    """Effects of a statement on field data and translated objects (a part of ``_Interpreter``:
    it reads the interpreter's scope, ``eval`` and records)."""

    # field data: views, in-place changes, program order (review H6, G4) -------------------------
    #: methods of a NumPy array that leave it unchanged (anything else may write in place)
    _ARRAY_READ_ONLY = frozenset({
        "max", "min", "mean", "sum", "std", "var", "copy", "any", "all", "argmax", "argmin",
        "conj", "conjugate", "round", "tolist", "item", "astype", "nonzero", "dot", "prod",
        "cumsum", "cumprod", "flatten", "ptp", "allgather_data", "gather_data"})
    #: NumPy functions that write into their first argument
    _NP_WRITERS = frozenset({"copyto", "put", "place", "putmask", "fill_diagonal"})

    def _quiet(self, node: ast.AST, scope: dict) -> Any:
        """Value of a name / attribute / subscript chain, or None (never a call: no effect)."""
        if any(isinstance(n, ast.Call) for n in ast.walk(node)):
            return None
        try:
            return self.eval(node, scope)
        except Exception:  # noqa: BLE001 -- a probe of user code: any failure means "unknown"
            return None

    def _data_root(self, node: ast.AST, scope: dict) -> Field | None:
        """The field whose grid data ``node`` is a view of (``u['g']``, ``u['g'][0][1:]``,
        ``u.data``, ``d`` after ``d = u['g']``, ``d.T``), else None."""
        while True:
            if isinstance(node, ast.Subscript):
                if isinstance(node.slice, ast.Constant) and node.slice.value in ("g", "c"):
                    f = self._quiet(node.value, scope)
                    return f if isinstance(f, Field) else None
                node = node.value
            elif isinstance(node, ast.Attribute):
                if node.attr == "data":
                    f = self._quiet(node.value, scope)
                    if isinstance(f, Field):
                        return f
                if node.attr not in ("T", "real", "imag", "flat", "data"):
                    return None
                node = node.value
            elif isinstance(node, ast.Name):
                v = scope.get(node.id, self.g.get(node.id))
                return v.field if isinstance(v, _DataAlias) else None
            else:
                return None

    def _alias_of(self, st: ast.stmt, scope: dict) -> Field | None:
        """``d = u['g']`` (plain names on the left): the field ``d`` is a view of."""
        if isinstance(st, ast.Assign) and all(isinstance(t, ast.Name) for t in st.targets):
            return self._data_root(st.value, scope)
        return None

    def _data_changed(self, st: ast.stmt, scope: dict) -> set:
        """Fields whose grid data the statement (or a statement nested in it) may change: a
        write through a view, an in-place operator on a view, a writing method or ``out=``, a
        NumPy writer, or a call of a function of the script (its body is not translated)."""
        out: set = set()

        def add(node: ast.AST) -> None:
            f = self._data_root(node, scope)
            if f is not None:
                out.add(f)
            elif isinstance(node, ast.Name):
                v = self._quiet(node, scope)
                if isinstance(v, Field):
                    out.add(v)

        for n in ast.walk(st):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For)):
                tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in tgts:
                    for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                        if isinstance(e, ast.Name):
                            if isinstance(n, ast.AugAssign):
                                v = scope.get(e.id, self.g.get(e.id))
                                if isinstance(v, _DataAlias):
                                    out.add(v.field)
                            continue              # rebinding a name changes no data
                        f = self._data_root(e, scope)
                        if f is not None:
                            out.add(f)
            elif isinstance(n, ast.Call):
                fn = n.func
                if isinstance(fn, ast.Attribute):
                    if fn.attr not in self._ARRAY_READ_ONLY:
                        f = self._data_root(fn.value, scope)
                        if f is not None:
                            out.add(f)
                    if fn.attr in self._NP_WRITERS and n.args:
                        add(n.args[0])
                for k in n.keywords:
                    if k.arg == "out":
                        for e in (k.value.elts if isinstance(k.value, ast.Tuple) else [k.value]):
                            add(e)
                if isinstance(fn, ast.Name) and fn.id in self.functions:
                    for a in list(n.args) + [k.value for k in n.keywords]:
                        add(a.value if isinstance(a, ast.Starred) else a)
                    for m in ast.walk(self.functions[fn.id]):
                        if isinstance(m, ast.Name) and isinstance(self.g.get(m.id), Field):
                            out.add(self.g[m.id])
        return out

    def _mark(self, fields, st: ast.stmt, reason: str) -> None:
        """The grid data of these fields is no longer known from this statement on."""
        for f in fields:
            d = self.data.setdefault(f, _FieldData())
            if d.unsupported is None:
                d.unsupported = f"line {st.lineno}: {reason}"
                d.unsupported_at = self.seq

    _RESOLVE = ("solve", "solve_dense", "solve_sparse", "step", "build_solver", "add_equation",
                "add_bc", "evolve", "run")

    def _post_solve(self, st: ast.stmt, msg: str, changed) -> bool:
        """True when an untranslated statement comes after the solve or the time loop and only
        reads: no field data written (in place or by assignment), no second solve or step, no
        change to the problem. Those stay unsupported (a sweep, a restart, data replayed)."""
        if not self.consumed or changed or msg.startswith("grid data written after"):
            return False
        for n in ast.walk(st):
            if isinstance(n, ast.Attribute) and n.attr in self._RESOLVE:
                return False
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store):
                return False
            if isinstance(n, ast.AugAssign):
                return False
        return True

    # calls the translator does not read -----------------------------------------
    #: modules whose calls only write output (logs, plots, files, timing, MPI bookkeeping, the
    #: Dedalus flow / plot tools): a field passed to them is read, never changed
    _OUTPUT_MODULES = ("matplotlib", "logging", "time", "os", "sys", "pathlib", "json", "pickle",
                       "h5py", "csv", "warnings", "pprint", "shutil", "datetime", "glob",
                       "mpi4py", "dedalus.extras", "tqdm", "IPython")

    def _origin(self, node: ast.AST) -> str | None:
        """The ignored module a callee or value comes from (``ignored:<module>``), following a
        chain of attributes and the names bound by earlier skipped statements, or None."""
        while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
            node = node.func if isinstance(node, ast.Call) else node.value
        if not isinstance(node, ast.Name):
            return None
        v = self._scope_now.get(node.id, self.g.get(node.id)) if self._scope_now is not None \
            else self.g.get(node.id)
        if isinstance(v, _Module) and v.name.startswith("ignored:"):
            return v.name
        return self.skip_origin.get(node.id) if isinstance(v, _Opaque) else None

    def _origin_of(self, st: ast.stmt, scope: dict) -> str | None:
        self._scope_now = scope
        value = getattr(st, "value", None)
        for n in ast.walk(value) if value is not None else ():
            if isinstance(n, (ast.Call, ast.Attribute, ast.Name)):
                o = self._origin(n)
                if o:
                    return o
        return None

    def _is_output_module(self, origin: str) -> bool:
        mod = origin.removeprefix("ignored:")
        return any(mod == m or mod.startswith(m + ".") for m in self._OUTPUT_MODULES)

    def _untranslated_call_effect(self, st: ast.stmt, scope: dict) -> str | None:
        """A reason when the statement passes a field, its data, the solver or a problem to a
        callable of a module the translator does not read (a user module, argparse, scipy...):
        that callable may change it, so the statement cannot be skipped as output."""
        self._scope_now = scope
        for c in ast.walk(st):
            if not isinstance(c, ast.Call):
                continue
            origin = self._origin(c.func)
            if origin is None or self._is_output_module(origin):
                continue
            for a in list(c.args) + [k.value for k in c.keywords]:
                for n in ast.walk(a):
                    if not isinstance(n, ast.Name):
                        continue
                    v = scope.get(n.id, self.g.get(n.id))
                    if isinstance(v, (E.Expr, _SolverDecl, _ProblemDecl, _DataAlias)):
                        what = ("the solver" if isinstance(v, _SolverDecl) else "a problem"
                                if isinstance(v, _ProblemDecl) else f"{n.id}")
                        return (f"passes {what} to {ast.unparse(c.func)} (module "
                                f"{origin.removeprefix('ignored:')}), which the translator does "
                                f"not read: it may change {what} (its data, equations or stop "
                                "rule); write the change in the script itself (equations, data or stop "
                                "rule set by plain statements), or build the model natively")
        return None

    def _poison(self, st: ast.stmt, scope: dict, reason: str, skip: bool = False) -> None:
        """Names assigned by an untranslated statement become opaque (their uses are reported)."""
        targets = []
        if isinstance(st, ast.Assign):
            targets = st.targets
        elif isinstance(st, (ast.AugAssign, ast.AnnAssign)):
            targets = [st.target]
        def names(t: ast.AST):
            # the names the statement binds: not the field of `u['g'] = ...` or the object of
            # `a.b = ...` (poisoning `u` there made every later use of the field unsupported)
            if isinstance(t, ast.Name):
                yield t.id
            elif isinstance(t, (ast.Tuple, ast.List)):
                for e in t.elts:
                    yield from names(e)
            elif isinstance(t, ast.Starred):
                yield from names(t.value)
        for t in targets:
            for n in names(t):
                scope[n] = _Opaque(reason, st.lineno, skip)
