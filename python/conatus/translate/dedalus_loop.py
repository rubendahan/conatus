"""Dedalus translation: the reading of the time loop of a Dedalus script.

``while solver.proceed:`` becomes ``solver.run(n)`` with one fixed dt only when every pass makes
the same steps with a dt no statement of the body changes, and when the body changes nothing
``solver.run`` would not (field data, the solver, a problem, the stop rule). The checks live in
``_TimeLoopReader``, a part of ``_Interpreter`` (``dedalus_interpreter``) kept apart because the
loop is read as a whole, not statement by statement.
"""
from __future__ import annotations

import ast
from typing import Any

from ..ir import CoordinateSystem
from ..ir import expr as E
from ..ir.bases import Basis
from .dedalus_objects import (_DataAlias, _is_field_data, _is_num, _Module, _Opaque,
                              _ProblemDecl, _Run, _Skip, _SolverDecl, _Unsupported)


class _TimeLoopReader:
    """Translation of the solver's time loop (a part of ``_Interpreter``: it reads the
    interpreter's scope, ``eval`` and records)."""

    def time_loop(self, st: ast.While, scope: dict) -> None:
        test = ast.unparse(st.test)
        if "proceed" not in test:
            raise _Unsupported("while loop that is not the solver's time loop")
        if not (isinstance(st.test, ast.Attribute) and st.test.attr == "proceed"
                and isinstance(self._quiet(st.test.value, scope), _SolverDecl)) or st.orelse:
            # recognised by structure: `while solver.proceed and solver.iteration < 8:` stops on
            # its own test too, which solver.run(n) would ignore (review P1)
            raise _Unsupported(f"time loop condition '{test}': only `while solver.proceed:` "
                               "is translated (Dedalus stops at the first of its limits; "
                               "write any other stop as stop_iteration / stop_sim_time)")
        self.consumed = self.consumed or f"the time loop (line {st.lineno})"
        try:
            dt, why = self._loop_dt(st, scope)
        finally:
            # names the body rebinds no longer hold their value before the loop (
            # a later loop or step reading `timestep` used the stale value)
            self._poison_loop_names(st, scope)
        if why is not None:
            self.timestep = None
            self.runs_ok = False
            return self._record(st, "unsupported", why)
        dt_value, per_pass, dt_name = dt
        if dt_name is not None:
            scope[dt_name] = dt_value           # `timestep = 2e-3` in the body: its value after
        effects = self._loop_effects(st.body, scope)
        if effects:
            # the loop body changes the state or the stop rule: solver.run(n) would compute
            # something else (u['g'] += 1 in the loop was ignored
            # and the loop still reported as translated)
            self.runs_ok = False
            return self._record(st, "unsupported",
                                "the time loop body changes the simulation, which solver.run(n) "
                                "would not do: " + "; ".join(effects)
                                + " (write that step by step around solver.step / solver.run)")
        clash = self._add_run(dt_value, per_pass, st.lineno)
        if clash:
            return self._record(st, "unsupported", clash)
        self._record(st, "translated", f"time loop -> solver.run(n) with a fixed dt = "
                                       f"{dt_value!r} (no Python loop); n replays Dedalus's "
                                       "stop rule on its float sim_time (tr.steps()); the loop "
                                       "body (logging, analysis) is not translated")

    def _add_run(self, dt: Any, per_pass: int, line: int) -> str | None:
        """Record a stepping statement; a reason (unsupported) when its dt differs from an
        earlier one: the translation runs one fixed dt (two loops with dt and dt/2,
        or a small first step, ran every step with the last dt and complete=True)."""
        self.timestep = dt
        for r in self.runs:
            if not (_is_num(r.dt) and _is_num(dt) and float(r.dt) == float(dt)):
                self.runs_ok = False
                return (f"time step {dt!r} differs from the step {r.dt!r} of line {r.line}: the "
                        "translation runs one fixed dt, and a changing dt (with the history of "
                        "a multistep scheme) is not reproduced; use one dt, or run the parts "
                        "with tr.ivp_solver(dt=...) yourself")
        self.runs.append(_Run(dt, per_pass, self.stop_sim_time, self.stop_iteration, line))
        return None

    def _step_calls(self, node: ast.AST, scope: dict) -> list[ast.Call]:
        return [n for n in ast.walk(node)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "step"
                and isinstance(self._quiet(n.func.value, scope), _SolverDecl)]

    @staticmethod
    def _step_dt(call: ast.Call) -> ast.AST | None:
        if call.args:
            return call.args[0]
        return next((k.value for k in call.keywords if k.arg == "dt"), None)

    def _loop_dt(self, st: ast.While, scope: dict):
        """((dt, steps per pass, name bound to dt in the body or None), None) for a loop whose
        every pass makes the same steps with one dt that no statement of the body changes;
        else (None, reason). `timestep *= 1.1`, `timestep = min(max_dt,
        1.5*timestep)`, a dt halved under an `if`, steps under if/else, dts[solver.iteration]
        were all run with the first dt and complete=True."""
        calls = self._step_calls(st, scope)
        if not calls:
            return None, "time loop without solver.step(dt)"
        dt_expr, why = self._loop_step_expr(st, calls)
        if why is not None:
            return None, why
        bound = self._loop_bound_names(st, scope)
        dt_name = None
        if isinstance(dt_expr, ast.Name) and dt_expr.id in bound:
            dt_name = dt_expr.id
            dt_expr, why = self._loop_dt_assignment(st, calls, dt_name, bound, scope)
            if why is not None:
                return None, why
        else:
            why = self._loop_varying(dt_expr, bound, scope)
            if why is not None:
                return None, f"time step {ast.unparse(dt_expr)} varies from pass to pass: {why}"
        dt, why = self._loop_dt_value(dt_expr, scope)
        if why is not None:
            return None, why
        return (dt, len(calls), dt_name), None

    def _loop_step_expr(self, st: ast.While, calls: list[ast.Call]):
        """(the dt expression shared by every solver.step of a pass, None), or (None, reason)
        when a step is nested (its count depends on the run), has no dt, or the dts differ."""
        top = {id(s.value) for s in st.body if isinstance(s, ast.Expr)}
        for c in calls:
            if id(c) not in top:
                return None, (f"solver.step inside a nested statement of the time loop (line "
                              f"{c.lineno}): the number or size of the steps depends on the "
                              "run; write one unconditional solver.step(dt) per pass")
        exprs = [self._step_dt(c) for c in calls]
        if any(e is None for e in exprs):
            return None, "solver.step without a time step"
        if len({ast.dump(e) for e in exprs}) > 1:
            return None, ("solver.step with different time steps in one pass: "
                          + ", ".join(ast.unparse(e) for e in exprs))
        return exprs[0], None

    def _loop_bound_names(self, st: ast.While, scope: dict) -> dict[str, list[ast.AST]]:
        """Names the loop body rebinds or mutates (assignment, deletion, item or attribute
        store, a mutating method call), each with the nodes that do it, in source order."""
        bound: dict[str, list[ast.AST]] = {}
        for n in ast.walk(ast.Module(body=st.body, type_ignores=[])):
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                bound.setdefault(n.id, []).append(n)
            elif isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(
                    n.ctx, (ast.Store, ast.Del)):
                r = n
                while isinstance(r, (ast.Subscript, ast.Attribute)):
                    r = r.value
                if isinstance(r, ast.Name):
                    bound.setdefault(r.id, []).append(n)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                r = n.func.value
                while isinstance(r, (ast.Subscript, ast.Attribute)):
                    r = r.value
                if isinstance(r, ast.Name) and not isinstance(
                        scope.get(r.id, self.g.get(r.id)), (_SolverDecl, _Module)) \
                        and n.func.attr not in self._LOOP_READ_ONLY:
                    bound.setdefault(r.id, []).append(n)      # dts.append(...), a.fill(...)
        return bound

    def _loop_varying(self, e: ast.AST, bound: dict, scope: dict) -> str | None:
        """Why the value of ``e`` may change from pass to pass (it reads the solver state or a
        name the body changes), or None."""
        for n in ast.walk(e):
            if isinstance(n, ast.Attribute) and isinstance(self._quiet(n.value, scope),
                                                           _SolverDecl):
                return f"it reads the solver state ({ast.unparse(n)})"
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in bound:
                w = bound[n.id][0]
                return f"{n.id} changes in the loop (line {w.lineno})"
        return None

    def _loop_dt_assignment(self, st: ast.While, calls: list[ast.Call], name: str,
                            bound: dict, scope: dict):
        """(value, None) when the dt name is bound once in the body, by a plain assignment
        before the step, to a value the loop does not change; else (None, reason)."""
        first_step = min(i for i, s in enumerate(st.body) if isinstance(s, ast.Expr)
                         and id(s.value) in {id(c) for c in calls})
        defs = [i for i, s in enumerate(st.body) if isinstance(s, ast.Assign)
                and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                and s.targets[0].id == name]
        # one plain `name = value` at the top of the body, before the step, with a value the
        # loop does not change: every pass steps with that value (timestep = 2e-3 in the
        # loop); anything else (timestep *= 1.1, under an if, depends on itself) varies
        if len(bound[name]) == 1 and len(defs) == 1 and defs[0] < first_step:
            value = st.body[defs[0]].value
            why = self._loop_varying(value, bound, scope)
            if why is not None:
                return None, f"time step {name} = {ast.unparse(value)} varies: {why}"
            return value, None
        w = bound[name][0]
        return None, (f"the time step {name} changes inside the time loop (line "
                      f"{w.lineno}: {ast.unparse(w)[:60]}): the translation runs one "
                      "fixed dt; Dedalus steps with each new value")

    def _loop_dt_value(self, dt_expr: ast.AST, scope: dict):
        """(the number dt_expr evaluates to, None), or (None, reason)."""
        try:
            dt = self.eval(dt_expr, scope)
        except (_Unsupported, _Skip) as u:
            # a _Skip (a value from an ignored module: args.dt) is not output here
            return None, f"time step {ast.unparse(dt_expr)}: {u}"
        if isinstance(dt, _Opaque):
            return None, f"time step {ast.unparse(dt_expr)}: {dt.reason}"
        if not _is_num(dt):
            return None, f"time step {ast.unparse(dt_expr)} is not a number ({type(dt).__name__})"
        return dt, None

    def _poison_loop_names(self, st: ast.While, scope: dict) -> None:
        for n in ast.walk(ast.Module(body=st.body, type_ignores=[])):
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                scope[n.id] = _Opaque(f"{n.id} is rebound in the time loop (line {n.lineno}): its "
                                      "value after the loop is not known", n.lineno, True)

    # methods that only read or report (time loop body): anything else on a field, the solver
    # or a problem is taken as a change of the simulation
    _LOOP_READ_ONLY = {"step", "log_stats", "print_subproblem_ranks", "evaluate_handlers_now",
                       "change_scales", "require_scales", "require_grid_space",
                       "require_coeff_space", "copy", "allgather_data", "gather_data",
                       "evaluate", "max", "min", "grid_average", "volume_average",
                       "compute_timestep"}

    def _loop_effects(self, body: list[ast.stmt], scope: dict) -> list[str]:
        """Statements of a time-loop body that change the simulation (field data, the solver,
        a problem, the stop rule), as ``line N: source`` strings; reads, logging, plots and the
        dt assignment are not effects. Conservative: an unknown write target that resolves to a
        translated object is an effect."""
        out: list[str] = []

        def where(n: ast.AST) -> str:
            src = (ast.get_source_segment(self.source, n) or "").strip().splitlines()
            return f"line {n.lineno}: {src[0][:60] if src else ''}"

        def root(t: ast.AST) -> Any:
            while isinstance(t, (ast.Subscript, ast.Attribute)):
                t = t.value
            if isinstance(t, ast.Name):
                v = scope.get(t.id, self.g.get(t.id))
                return v
            return None

        def physical(v: Any) -> bool:
            return isinstance(v, (E.Expr, _SolverDecl, _ProblemDecl, Basis, CoordinateSystem,
                                  _DataAlias))

        def target_effect(t: ast.AST) -> bool:
            if isinstance(t, (ast.Tuple, ast.List)):
                return any(target_effect(e) for e in t.elts)
            if isinstance(t, ast.Starred):
                return target_effect(t.value)
            if isinstance(t, ast.Name):           # a local name (dt, a diagnostic value), unless
                return isinstance(scope.get(t.id, self.g.get(t.id)), _DataAlias)  # a data view
            return _is_field_data(t) or physical(root(t))

        def visit(stmts: list[ast.stmt]) -> None:
            for n in stmts:
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                    tgts = n.targets if isinstance(n, ast.Assign) else [n.target]
                    if any(target_effect(t) for t in tgts):
                        out.append(where(n))
                        continue
                elif isinstance(n, ast.Break):
                    out.append(where(n) + " (stops the loop early on a condition)")
                    continue
                elif isinstance(n, ast.Delete):
                    out.append(where(n))
                    continue
                # calls anywhere in the statement: a mutating method of a physical object, an
                # in-place NumPy write (np.copyto, out=)
                for c in ast.walk(n) if not isinstance(n, (ast.If, ast.For, ast.While, ast.Try,
                                                            ast.With)) else ():
                    if not isinstance(c, ast.Call):
                        continue
                    f = c.func
                    if isinstance(f, ast.Attribute):
                        if f.attr == "copyto" or any(k.arg == "out" for k in c.keywords):
                            out.append(where(n))
                            break
                        if physical(root(f.value)) and f.attr not in self._LOOP_READ_ONLY:
                            out.append(where(n))
                            break
                for field_name in ("body", "orelse", "finalbody"):
                    visit(getattr(n, field_name, []) or [])
                for h in getattr(n, "handlers", []) or []:
                    visit(h.body)
        visit(body)
        return out
