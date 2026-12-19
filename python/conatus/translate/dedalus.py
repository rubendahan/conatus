"""``conatus.from_dedalus(script)``: assisted translation of a Dedalus 3 script (v0.1 UX).

How it works
------------
The script is parsed with Python's ``ast`` module and walked statement by statement by a
*restricted interpreter*: only literals, arithmetic, tuples, lambdas, the ``dedalus.public``
names listed in ``_D3``, a whitelist of NumPy / SciPy special functions (for constants and
initial data), attribute access on the objects the translator itself created, and the equation
strings (parsed by ``conatus.ir.parse``, never evaluated) are understood. Nothing is imported from
Dedalus and no statement of the script is executed by Python itself.

Every source line gets a status in the report:

* ``translated``    the Conatus object is the same mathematics and the same method (a declared
                     rewrite such as ``trace(grad(u)) -> div(u)`` or an explicit Dedalus default
                     such as ``dealias=1`` is listed in the note);
* ``approximated``  translated, but the Conatus method differs in a way that changes digits
                     (the note says how: e.g. disk radial basis, same trial space, other tau
                     projection) -- never silent;
* ``unsupported``   not translated (the note says why and what to write instead); nothing that
                     depends on it is translated either;
* ``skipped``       output only (logging, plots, file handlers are not simulation content).

The result, :class:`DedalusTranslation`, holds the Conatus ``problem``, the declared time stepping
(``scheme``, ``timestep``, ``stop_sim_time``), the initial / given data as grid functions
(``data``), the report, ``explain()``, ``_repr_html_()`` and ``to_script()`` (a runnable Conatus
program that replays the translation and solves the problem, with the Conatus form of each
statement and the report as comments).

Layout (pure split; every name importable from here as before): ``dedalus_objects`` (report
lines, stand-ins of the Dedalus objects, helpers), ``dedalus_public`` (the ``d3.<name>`` map),
``dedalus_interpreter`` (the restricted interpreter), ``dedalus_result``
(``DedalusTranslation``), this module (``from_dedalus``, the entry point).
"""
from __future__ import annotations

import ast
import os

from ..errors import InputTypeError, UnsupportedError
from .dedalus_objects import (  # noqa: F401  (re-exported: public face)
    STATUSES, _SCHEMES, _DEDALUS_ONLY_SCHEMES, ReportLine, _Unsupported, _Skip, _Opaque, _Module,
    _Dist, _Bundle, _Grid, _Scheme, _ProblemDecl, _SolverDecl, _Lambda, _FieldData, _is_num,
    _trace, _rewrite_div_outer, _outer_unit, _is_main_guard, _is_field_data, _field_data_target,
    _code_of)

from .dedalus_public import (  # noqa: F401  (re-exported: public face)
    _D3, _SPHERE_NOTE, _NP_EXPR, _NP_ALLOWED, _SCIPY_SPECIAL)

from .dedalus_interpreter import (  # noqa: F401  (re-exported: public face)
    _Interpreter, _NpFunc, _DistMethod)

from .dedalus_result import (  # noqa: F401  (re-exported: public face)
    DedalusTranslation, _data_function, _GridEval)

__all__ = ["from_dedalus", "DedalusTranslation", "ReportLine"]


# --------------------------------------------------------------------------- entry point


def from_dedalus(script: str | os.PathLike, *, entry: tuple[str, dict] | None = None,
                 overrides: dict | None = None) -> DedalusTranslation:
    """Translate a Dedalus 3 script (a path, or the source text) into Conatus.

    ``entry=('max_growth_rate', dict(Rayleigh=1710, ...))`` translates the body of that function
    with these arguments (scripts that build the problem inside a function). ``overrides``
    replaces top-level ``name = value`` assignments (e.g. a smaller resolution); each override
    is listed in the report. Nothing of the script is executed by Python: see the module doc.
    """
    source, name = _read_script(script)
    tree = ast.parse(source, filename=name)
    tr = _Interpreter(source, name, overrides)
    tr.run(tree.body, tr.g)
    scope = tr.g
    if entry is not None:
        scope = _run_entry(tr, entry, name)
    tr.finish_output_only()          # untranslated output-only expressions -> skipped
    _check_overrides_used(tr, tree, name)
    # data functions (replay the data statements with NumPy grids)
    data: dict = {}
    for f, fd in tr.data.items():
        data[f] = _data_function(fd, f, tr, data)
    decl = tr.problems[-1] if tr.problems else None
    if decl is None and not any(r.status in ("translated", "approximated") for r in tr.report):
        raise _nothing_translates(tr, name)
    if decl is not None and len(decl.problem.equations) != len(decl.problem.variables):
        _report_equation_count(tr, decl)
    if decl is not None and decl.kind == "LBVP":
        note = _lbvp_dealias_note(decl.problem)
        if note:
            tr.report.append(ReportLine(0, "", "approximated", note))
    if len(tr.problems) > 1:
        tr.report.append(ReportLine(0, "", "approximated",
                                    f"{len(tr.problems)} problems in the script: the last one is "
                                    "returned (tr.problem)"))
    scheme = None
    if tr.solver is not None:
        scheme = tr.solver.scheme
    time_param = decl.time.name if decl is not None and decl.time is not None else None
    tr.report.sort(key=lambda r: r.lineno)
    return DedalusTranslation(name, decl.problem if decl else None, decl.kind if decl else None,
                              scheme, tr.timestep, tr.stop_sim_time, tr.stop_iteration,
                              time_param, data, tr.report,
                              {k: v for k, v in scope.items() if not k.startswith("__")},
                              tr.evp_requests, tr.code, source=source,
                              overrides=dict(overrides) if overrides else None, entry=entry,
                              runs=tuple(tr.runs))


def _read_script(script) -> tuple[str, str]:
    """(source text, name for the report) of a script given as a path or as its text."""
    if isinstance(script, os.PathLike) or (isinstance(script, str) and "\n" not in script
                                           and script.endswith(".py")):
        path = os.fspath(script)
        with open(path) as fh:
            source = fh.read()
        return source, os.path.basename(path)
    if isinstance(script, str):
        return script, "<string>"
    raise InputTypeError("from_dedalus needs a path or the source text")


def _run_entry(tr: _Interpreter, entry: tuple[str, dict], name: str) -> dict:
    """Translate the body of the entry function with its arguments bound; its scope."""
    fname, args = entry
    fn = tr.functions.get(fname)
    if fn is None:
        raise InputTypeError(f"entry function '{fname}' not found in {name}",
                             fix="available: " + ", ".join(sorted(tr.functions)))
    scope = dict(tr.g)
    a = fn.args
    names = [x.arg for x in a.args]
    defaults = dict(zip(names[len(names) - len(a.defaults):], a.defaults, strict=True))
    for n in names:
        if n in args:
            scope[n] = args[n]
        elif n in defaults:
            scope[n] = tr.eval(defaults[n], tr.g)
        else:
            raise InputTypeError(f"entry: argument '{n}' of {fname} is required")
    tr._scopes = (scope,)
    tr.report.append(ReportLine(fn.lineno, f"def {fname}(...)", "translated",
                                f"body translated with {args}"))
    tr.run(fn.body, scope)
    return scope


def _check_overrides_used(tr: _Interpreter, tree: ast.Module, name: str) -> None:
    """Refuse an override that matches no top-level assignment: it would leave the script's
    value in place without a word."""

    unused = sorted(set(tr.overrides) - tr.overrides_used)
    if not unused:
        return
    top = sorted({t.id for st in tree.body if isinstance(st, ast.Assign) for tt in st.targets
                  for t in ([tt] if isinstance(tt, ast.Name) else getattr(tt, "elts", []))
                  if isinstance(t, ast.Name)})
    raise InputTypeError(f"from_dedalus(overrides=...): {unused} match no top-level "
                         f"assignment of {name}",
                         why="an override replaces the value of a top-level `name = value` "
                             "statement; nothing else is changed (arguments of an entry "
                             "function go in entry=(name, {...}))",
                         fix="top-level names of the script: " + ", ".join(top))


def _nothing_translates(tr: _Interpreter, name: str) -> UnsupportedError:
    """The refusal of a script of which nothing translates ("import os; os.system(...)" used to
    come back as an empty translation without a word; it is still never executed)."""

    shown = [f"line {r.lineno}: {r.source.strip()[:60]} ({r.status}: {r.note})"
             for r in sorted(tr.report, key=lambda r: r.lineno)[:5]]
    return UnsupportedError(
        f"from_dedalus({name}): nothing of the script translates (no Dedalus problem, no "
        f"statement translated; {len(tr.report)} statement(s) read)",
        where="\n".join(shown) if shown else "the script is empty",
        why="a Dedalus script declares a problem (d3.IVP, d3.EVP, d3.LBVP, d3.NLBVP) on "
            "fields of a distributor; the script was read, not run",
        fix="pass a Dedalus 3 script (a path ending in .py, or its text); the supported "
            "subset is listed in the guide",
        doc="docs/site/guide/dedalus.md")


def _report_equation_count(tr: _Interpreter, decl) -> None:
    """Report a problem whose equation count differs from its variable count.

    Counted here, before any build (a dropped equation used to reach the solver as a
    ValueError or a RankError, with complete=True when the drop was "skipped"). Dedalus itself
    checks squareness per subproblem on the valid modes (core/subsystems.py, build_matrices:
    valid_eqn.nnz != valid_var.nnz), not equations against variables: a constant tau field (no
    valid mode outside m = 0) in no equation is accepted, as in the official pipe-flow example.
    So the count is unsupported only when an equation line was not translated; otherwise it is
    a note and the discretization checks each group."""
    # review H14
    ne, nv = len(decl.problem.equations), len(decl.problem.variables)
    dropped = [r for r in tr.report if "add_equation" in r.source
               and r.status not in ("translated", "approximated")]
    if dropped:
        tr.report.append(ReportLine(0, "", "unsupported",
                                    f"{ne} equation(s) for {nv} variable(s): an equation "
                                    f"was not translated (line {dropped[0].lineno})"))
    else:
        tr.report.append(ReportLine(0, "", "translated",
                                    f"{ne} equation(s) for {nv} variable(s), every equation "
                                    "translated: as in Dedalus, squareness is checked per "
                                    "group on the modes each variable has there (a constant "
                                    "field has none outside m = 0), at discretization"))


def _lbvp_dealias_note(problem) -> str | None:
    """Dedalus evaluates an LBVP right-hand side on the dealias grid and truncates
    it; Conatus evaluates it on the scale-1 grid (``plan.solve``, ``dealias=False``). The two
    agree for a right-hand side affine in its data fields, and differ for a product or a
    function of them (abs(b): up to 6e-2) when a basis has dealias != 1: declared, not hidden."""
    for i, eq in enumerate(problem.equations):
        rhs = eq.rhs
        fields = rhs.free_fields()
        if not fields:
            continue
        try:
            affine = rhs.degrees(fields) <= frozenset({0, 1})
        except Exception:  # noqa: BLE001 -- an expression with no degree is not affine
            affine = False
        dom = eq.domain
        padded = [b for b in (dom.bases if dom is not None else ()) if b.dealias != 1]
        if not affine and padded:
            return (f"right-hand side of equation {i} is nonlinear in its data "
                    f"({', '.join(sorted(f.name for f in fields))}) with dealias "
                    f"{', '.join(f'{b.dealias:g}' for b in padded)}: Dedalus evaluates it on "
                    "the dealias grid and truncates, Conatus on the scale-1 grid; the results "
                    "differ by the aliasing of the data (resolve the data, or set dealias=1 "
                    "for the same digits)")
    return None

