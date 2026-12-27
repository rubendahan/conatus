"""Dedalus translation, part 4: the result, :class:`DedalusTranslation`.

The translated problem, declared time stepping, grid functions of the initial / given data (the data
statements replayed with NumPy grids by ``_GridEval``), the report, ``explain()``, ``_repr_html_()``
and ``to_script()``. Public face and entry point: ``conatus.translate.dedalus.from_dedalus``.
"""
from __future__ import annotations

import ast
import math
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..errors import CorrectnessWarning, UnsupportedError
from ..ir import (Field)
from .dedalus_interpreter import _NpFunc
from .dedalus_objects import (STATUSES, ReportLine, _field_data_target, _FieldData, _Grid,
                              _is_field_data, _is_num, _Opaque, _Run, _Skip, _Unsupported)

if TYPE_CHECKING:
    from .dedalus_interpreter import _Interpreter

__all__ = ["dedalus_clock", "DedalusTranslation"]


# --------------------------------------------------------------------------- Dedalus's clock
# Dedalus 3.0.5 (core/solvers.py, InitialValueSolver): ``proceed`` is False as soon as
# ``sim_time >= stop_sim_time`` or ``iteration >= stop_iteration``; each ``step(dt)`` adds dt to
# the float ``sim_time`` (multistep: ``sim_time += dt``; Runge-Kutta: ``sim_time_0 + dt*c[-1]``
# with ``c[-1] == 1``, the same sum) and 1 to ``iteration``. The number of steps is therefore that
# of an accumulated float sum, not ``round(stop_sim_time / dt)``: dt = 0.1 to 1 takes 11 steps
# (0.1 summed ten times is 0.9999999999999999). the translation ran 10.

_BINADE = 2 ** 53          # floats of one binade are the integers below 2**53 times its ulp


def _half_even(x) -> int:
    """Round a Fraction to the nearest integer, ties to even (IEEE round-to-nearest)."""
    from fractions import Fraction
    fl = x.numerator // x.denominator
    r = x - fl
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and fl % 2):
        return fl + 1
    return fl


def _jump(t: float, n: int, dt: float, k: int, T: float, I: float):
    """A multiple of k steps that can be taken at once from (t, n) without passing a stop check,
    and the time after them, or (0, t). Exact: inside a binade every float is m*u (u its ulp) and
    fl(m*u + dt) = (m + D)*u with D = round(m + dt/u) - m, the same for every step once a tie
    has made m even; the jump stays inside the binade and strictly before both limits."""
    from fractions import Fraction
    if not (t > 0 and np.isfinite(t)) or t < 2.0 ** -1000:
        return 0, t
    u = Fraction(math.ulp(t))
    m = Fraction(t) / u
    if m.denominator != 1:
        return 0, t
    m = int(m)
    q = Fraction(dt) / u
    if q - (q.numerator // q.denominator) == Fraction(1, 2) and m % 2:
        return 0, t                           # a tie from an odd m: one plain step first
    D = _half_even(m + q) - m
    if D <= 0:
        return 0, t
    lim = [(_BINADE - 1 - m - q) / D]        # m + j*D + dt/u stays below the binade's top
    if np.isfinite(T):
        lim.append((Fraction(T) / u - m) / D)  # m + j*D < T/u: no stop on sim_time
    j = min(math.ceil(x) - 1 for x in lim)
    if np.isfinite(I):
        j = min(j, int(I) - n - 1)            # n + j < I: no stop on iteration
    j -= j % k
    if j < k:
        return 0, t
    return j, float((m + j * D) * u)


def dedalus_clock(runs, t0: float = 0.0, i0: int = 0):
    """(sim_time, iteration) after the stepping statements ``runs`` (``_Run``), replayed with
    Dedalus's rule above; None when a loop never stops (no finite limit, or a dt too small to
    move sim_time with no iteration limit) or a dt is not a positive finite number."""
    t, n = float(t0), int(i0)
    for r in runs:
        try:
            dt = float(r.dt)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(dt) and dt > 0):
            return None
        if r.per_pass == 0:                    # a lone solver.step(dt): no proceed check
            t, n = t + dt, n + 1
            continue
        T = np.inf if r.stop_sim_time is None else float(r.stop_sim_time)
        I = np.inf if r.stop_iteration is None else float(r.stop_iteration)
        k = int(r.per_pass)
        while not (t >= T or n >= I):
            j, t_j = _jump(t, n, dt, k, T, I)
            if j:
                t, n = t_j, n + j
                continue
            t_prev = t
            for _ in range(k):
                t, n = t + dt, n + 1
            if t == t_prev and not np.isfinite(I):
                return None                    # sim_time no longer moves: Dedalus never stops
            if t == t_prev:                    # only the iteration limit can stop it
                n += k * max(0, math.ceil((I - n) / k))
    return t, n


# characters on which str.splitlines (and so a Python source line) can break
_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def _comment(text: str) -> str:
    """Text of the script made safe for one comment line of a generated program: every
    character a line can break on is written as its escape (security audit 0.5.0, N1)."""
    text = str(text)
    for c in _LINE_BREAKS:
        if c in text:
            text = text.replace(c, repr(c)[1:-1])
    return text


# --------------------------------------------------------------------------- result


@dataclass
class DedalusTranslation:
    """Result of :func:`from_dedalus`: the Conatus problem, declared settings, data, report."""

    source_name: str
    problem: Any
    kind: str | None
    scheme: str | None
    timestep: Any
    stop_sim_time: Any
    stop_iteration: Any
    time_parameter: str | None
    data: dict
    report: list[ReportLine]
    namespace: dict
    evp_requests: list[str]
    code: list[tuple[int, str]]
    # the translated source and the call's arguments: to_script() replays them
    source: str = ""
    overrides: dict | None = None
    entry: tuple | None = None
    # the stepping statements in program order (time loops and lone steps), see steps()
    runs: tuple = ()
    # incompatible data found by the last solve of the problem, linear or Newton (GaugeDefect)
    incompatible: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.problem is not None:
            self.problem._on_solve = self._record_defects

    # counts -----------------------------------------------------------------------------------
    def counts(self) -> dict[str, int]:
        return {s: sum(1 for r in self.report if r.status == s) for s in STATUSES}

    @property
    def complete(self) -> bool:
        """True when a problem was translated with no known semantic loss: no line unsupported
        and none approximated (an approximated line is a declared difference of method, e.g.
        a dropped Nyquist mode or another tau projection). ``discretize``, ``ivp_solver``,
        ``ncc`` and ``initial_state`` refuse a translation with an unsupported line unless
        ``allow_incomplete=True``.

        False too once a solve of its problem (a plan of ``discretize()``, or ``NewtonSolver``)
        has warned that the script's data miss the compatibility condition of the
        boundary-value problem (``incompatible``, listed by ``explain()``): a gauge constant then absorbs the defect, in Dedalus as here, and the
        result is not a solution of the equations with the data the script gives. The data are
        evaluated by the solve only: before it, this is the translation of the text alone."""
        c = self.counts()
        return (self.problem is not None and c["unsupported"] == 0 and c["approximated"] == 0
                and not self.incompatible)

    def lines(self, status: str) -> list[ReportLine]:
        return [r for r in self.report if r.status == status]

    # use --------------------------------------------------------------------------------------
    def numbers(self) -> dict:
        """The script's numeric names (kappa, nu, Lz, ...): a namespace for string equations."""
        return {k: v for k, v in self.namespace.items() if _is_num(v)}

    def ncc(self, *, allow_incomplete: bool = False) -> dict:
        """Grid functions of the non-variable fields that have translated data (NCC / RHS data).
        Refused on an incomplete translation unless ``allow_incomplete=True`` (see
        :meth:`discretize`)."""
        self._refuse_incomplete("ncc()", allow_incomplete)
        return self._ncc()

    def _ncc(self) -> dict:
        pv = set(self.problem.variables) if self.problem is not None else set()
        return {f: g for f, g in self.data.items() if f not in pv and g is not None}

    def initial_state(self, *, allow_incomplete: bool = False) -> dict:
        """Grid functions of the problem variables with translated data (for set_state).
        Refused on an incomplete translation unless ``allow_incomplete=True``."""
        self._refuse_incomplete("initial_state()", allow_incomplete)
        return self._initial_state()

    def _initial_state(self) -> dict:
        pv = set(self.problem.variables) if self.problem is not None else set()
        return {f: g for f, g in self.data.items() if f in pv and g is not None}

    def _refuse_incomplete(self, what: str, allow: bool) -> None:
        """An unsupported statement may change the problem or its data: the call is refused,
        naming the statements, unless the caller allows it (then it is warned). Review H8: the
        solver of an incomplete translation used to come back without a word."""
        bad = self.lines("unsupported")
        if not bad:
            return
        shown = "; ".join(
            f"line {r.lineno}: {(r.source.strip().splitlines() or [''])[0][:60]} ({r.note[:120]})"
            for r in bad[:3]) + (f"; and {len(bad) - 3} more" if len(bad) > 3 else "")
        if allow:
            warnings.warn(f"tr.{what} on an incomplete translation of {self.source_name} "
                          f"({len(bad)} statement(s) not translated): {shown}",
                          CorrectnessWarning, stacklevel=3)
            return
        raise UnsupportedError(
            f"tr.{what}: the translation of {self.source_name} is incomplete "
            f"({len(bad)} statement(s) not translated)",
            where=shown,
            why="a statement that is not translated may change the problem, its data or its "
                "initial state, so the result would not be the script's",
            fix=f"translate or remove these statements (tr.explain() lists them), or pass "
                f"allow_incomplete=True to {what.rstrip('()')} to accept the difference (it is "
                "then warned)")

    def _check_square(self) -> None:
        """One equation per variable (boundary conditions included), counted before the build:
        a dropped equation used to reach the solver as a ValueError (review H14)."""
        ne, nv = len(self.problem.equations), len(self.problem.variables)
        eqs = [r for r in self.report if r.status not in ("translated", "approximated")
               and "add_equation" in r.source]
        # only a dropped equation is refused here; otherwise Dedalus's rule applies (squareness
        # per group on the valid modes), checked by the discretization (0.3.1 review)
        if ne != nv and eqs:
            raise UnsupportedError(
                f"the translated problem has {ne} equation(s) for {nv} variable(s)",
                where="; ".join(f"line {r.lineno}: {r.source.strip()[:60]} ({r.status})"
                                for r in eqs[:4]) or f"{self.source_name}",
                why="a Dedalus problem has one equation per variable, boundary conditions "
                    "included; an equation that was not translated leaves the system non-square",
                fix="see tr.explain() for the equations that were not translated")

    def discretize(self, *, allow_incomplete: bool = False, **kw):
        """``discretize(problem, ncc=<translated data of the coefficient fields>, **kw)``.

        Refused (``UnsupportedError`` naming the statements) when a statement of the script was
        not translated, unless ``allow_incomplete=True`` (then a ``CorrectnessWarning`` names
        them); approximated statements are declared in the report and not refused. The
        equations are counted against the variables before the build."""
        if self.problem is None:
            raise UnsupportedError("no problem was translated", fix="see explain()")
        self._refuse_incomplete("discretize()", allow_incomplete)
        return self._discretize(**kw)

    def _discretize(self, **kw):
        from ..discretize import discretize
        self._check_square()
        ncc = self._ncc()
        ncc.update(kw.pop("ncc", {}) or {})
        return discretize(self.problem, ncc=ncc or None, **kw)

    def _record_defects(self, defects: list) -> None:
        """Called by each solve of the problem with the incompatible data it found (none: [])."""
        self.incompatible = list(defects)

    def ivp_solver(self, plan=None, *, dt: float | None = None, scheme: str | None = None,
                   allow_incomplete: bool = False, **kw):
        """IVPSolver with the scheme and fixed dt declared by the script (explicit arguments win,
        and are required when the script's dt was not translatable, e.g. an adaptive CFL).

        Time-dependent boundary data follow the Dedalus convention, ``bc_time="step"``: the translation reproduces the script, and the Conatus
        default (``"auto"`` = ``"rk"``, which keeps the order of the scheme) would change the
        digits of every scheme that loses order with moving boundary data. Pass
        ``bc_time="auto"`` (or ``"stage"``) to get a Conatus convention; ``explain()`` states
        which one is used. Likewise ``start="as_given"``: Dedalus steps from the initial state as
        given, carries the rows without time derivative in the scheme's combination and returns
        the multipliers as solved (the Conatus default ``start="auto"`` imposes the rows at every
        new time, takes damped first steps from data that violate them, and returns the pressure
        at the state's time: other digits when the script's initial data violate a boundary
        condition). A translation with an unsupported statement is refused unless
        ``allow_incomplete=True`` (see :meth:`discretize`)."""
        from ..timestep import IVPSolver
        if self.problem is None:
            raise UnsupportedError("no problem was translated", fix="see explain()")
        self._refuse_incomplete("ivp_solver()", allow_incomplete)
        scheme = scheme or self.scheme
        dt = dt if dt is not None else self.timestep
        if scheme is None or dt is None:
            raise UnsupportedError(
                "the script does not declare a translatable scheme and fixed dt",
                why="the time stepper and the time step are explicit choices",
                fix="tr.ivp_solver(dt=..., scheme='RK222')")
        plan = plan if plan is not None else self._discretize()
        if self.time_parameter:
            kw.setdefault("time_parameter", self.time_parameter)
        kw.setdefault("bc_time", "step")           # Dedalus convention (docstring)
        kw.setdefault("start", "as_given")         # Dedalus convention (docstring)
        s = IVPSolver(plan, scheme, float(dt), **kw)
        init = self._initial_state()
        if init:
            s.set_state(init)
        return s

    def steps(self) -> int | None:
        """Number of steps Dedalus takes: its stepping statements (each ``while solver.proceed:``
        loop and each lone ``solver.step``) replayed on its accumulated float ``sim_time``, every
        limit checked before each pass as ``solver.proceed`` does (``dedalus_clock``). None
        when the run never stops or has no positive dt. A script with stop rules and no loop
        counts as one loop. Review P1: the first limit reached wins: 0.5.0 and
        earlier rounded ``stop_sim_time / dt`` (dt = 0.1 to 1: 10 steps where Dedalus takes
        11) and returned None when it was not whole."""
        runs = self.runs or ((_Run(self.timestep, 1, self.stop_sim_time, self.stop_iteration, 0),)
                             if self.timestep is not None else ())
        if not runs:
            return None
        clock = dedalus_clock(runs)
        return None if clock is None else clock[1]

    def sim_time(self) -> float | None:
        """Dedalus's ``solver.sim_time`` at the end of the script's run (``steps()``)."""
        runs = self.runs or ((_Run(self.timestep, 1, self.stop_sim_time, self.stop_iteration, 0),)
                             if self.timestep is not None else ())
        clock = dedalus_clock(runs) if runs else None
        return None if clock is None else clock[0]

    # display ----------------------------------------------------------------------------------
    def explain(self) -> str:
        c = self.counts()
        lines = [f"Dedalus -> Conatus: {self.source_name}",
                 f"  {c['translated']} translated, {c['approximated']} approximated, "
                 f"{c['unsupported']} unsupported, {c['skipped']} skipped (output only)"]
        if self.problem is not None:
            lines.append(f"  problem: {self.kind} with {len(self.problem.equations)} equations, "
                         f"variables {', '.join(v.name for v in self.problem.variables)}")
        if self.scheme:
            lines.append(f"  time stepping: {self.scheme}, dt = {self.timestep!r}, "
                         f"stop_sim_time = {self.stop_sim_time!r}; ivp_solver() imposes "
                         "time-dependent boundary data as Dedalus does (bc_time='step'; "
                         "bc_time='auto' for the Conatus default, which keeps the order of "
                         "the scheme) and steps from the initial state as Dedalus does "
                         "(start='as_given': not checked against the boundary conditions; "
                         "pressure and taus as Dedalus returns them, the raw solve of the last "
                         "stage, which for CNAB/CNLF/RKGFY is not the pressure at the state's "
                         "time; start='auto' for the Conatus convention, which returns it)")
        if self.data:
            lines.append("  data: " + ", ".join(
                f"{f.name} ({'translated' if g is not None else 'untranslatable'})"
                for f, g in self.data.items()))
        lines += ["  data of the last solve: " + d.explain() for d in self.incompatible]
        lines.append("Line-by-line report:")
        lines += [str(r) for r in self.report]
        return "\n".join(lines)

    def __repr__(self) -> str:
        c = self.counts()
        return (f"<DedalusTranslation {self.source_name}: {c['translated']} translated, "
                f"{c['approximated']} approximated, {c['unsupported']} unsupported>")

    def _repr_html_(self) -> str:
        import html
        colors = {"translated": "#2e7d32", "approximated": "#b26a00", "unsupported": "#c62828",
                  "skipped": "#757575"}
        c = self.counts()
        rows = "".join(
            f"<tr><td style='text-align:right'>{r.lineno}</td>"
            f"<td style='color:{colors.get(r.status, 'inherit')};font-weight:600'>{html.escape(str(r.status))}</td>"
            f"<td><code>{html.escape(r.source.strip().splitlines()[0][:90] if r.source.strip() else '')}"
            f"</code></td><td>{html.escape(r.note)}</td></tr>" for r in self.report)
        head = (f"<b>Dedalus &rarr; Conatus</b>: {html.escape(self.source_name)} &mdash; "
                + ", ".join(f"{c[s]} {s}" for s in STATUSES))
        return (f"<div>{head}<table style='border-collapse:collapse;font-size:90%'>"
                f"<tr><th>line</th><th>status</th><th>Dedalus</th><th>note</th></tr>{rows}"
                "</table></div>")

    def to_script(self) -> str:
        """A runnable Conatus program for this translation (it
        used to be a skeleton that did not run).

        The program embeds the Dedalus source, replays ``conatus.from_dedalus`` on it (with the
        same ``overrides`` / ``entry``; nothing of the script is executed by Python), refuses to
        run if any line is unsupported, and then: IVP -> ``tr.ivp_solver()`` and
        ``solver.run(tr.steps())``; LBVP -> ``tr.discretize().solve()`` with its residual;
        EVP / NLBVP -> the discretized plan (choosing the eigenvalue group, or the Newton initial
        guess, is the user's decision, stated in the program). The Conatus form of each
        translated statement and the line-by-line report follow as comments, for reading."""
        import pprint
        for what, val in (("overrides", self.overrides), ("entry", self.entry)):
            if val is None:
                continue
            try:
                same = ast.literal_eval(repr(val)) == val
            except (ValueError, SyntaxError):
                same = False
            if not same:
                raise UnsupportedError(
                    f"to_script(): the {what} {val!r} have no literal form a program can hold",
                    fix=f"pass {what} made of numbers, strings, tuples, lists and dicts")
        call = "SOURCE"
        if self.overrides:
            call += f", overrides={self.overrides!r}"
        if self.entry is not None:
            call += f", entry={self.entry!r}"
        # a file name can hold quotes and newlines: repr() escapes the newlines and backslashes, and
        # the double quotes are escaped so that no name can close this docstring
        name = repr(str(self.source_name)).replace('"', '\\"')
        out = [f'"""Conatus program translated from {name} (conatus.from_dedalus).',
               "",
               "Runnable: the Dedalus source below is translated again (never executed) and the",
               "translated problem is solved with the settings the script declares. The program",
               "stops with UnsupportedError if a line of the script is not translated. The",
               "commented block at the end shows the Conatus form of each statement.",
               '"""',
               "import conatus as cn",
               "from conatus.errors import UnsupportedError",
               "",
               "SOURCE = " + pprint.pformat(self.source, width=96),
               "",
               f"tr = cn.from_dedalus({call})",
               "print(tr.explain())",
               "bad = tr.lines('unsupported')",
               "if bad:",
               "    raise UnsupportedError(",
               "        f'{len(bad)} line(s) of the Dedalus script are not translated',",
               "        where='; '.join(f'line {r.lineno}: {r.note}' for r in bad),",
               "        fix='adapt these lines (tr.explain() gives the reason of each)')",
               ""]
        if self.kind == "IVP":
            out += ["# time-dependent boundary data imposed as Dedalus does (bc_time='step') and "
                    "initial state used as Dedalus does (start='as_given'); pass bc_time='auto', "
                    "start='auto' for the Conatus conventions",
                    "solver = tr.ivp_solver()",
                    "steps = tr.steps()",
                    "if steps is None:",
                    "    raise UnsupportedError('the script declares no translatable number of "
                    "steps', fix='call solver.run(n) with your n')",
                    "solver.run(steps)",
                    "print(f'IVP: {steps} steps, t = {solver.t}')"]
        elif self.kind == "LBVP":
            out += ["solution = tr.discretize().solve()",
                    "print(f'LBVP solved: max residual {solution.max_residual:.3e}')"]
        elif self.kind in ("EVP", "NLBVP"):
            nxt = ("eigenvalues(plan, plan.group(...), ...) on the group of your choice"
                   if self.kind == "EVP" else
                   "a Newton solve from an initial guess of your choice")
            out += ["plan = tr.discretize()",
                    f"print('{self.kind} discretized: next step is {nxt} (the program stops "
                    "here: choose it explicitly)')"]
        out += ["", "# " + "-" * 94,
                "# Translation, line by line (Conatus form of each statement; not executed):", ""]
        program = "\n".join(out) + "\n"
        by_line: dict[int, list[str]] = {}
        for ln, text in self.code:
            by_line.setdefault(ln, []).append(text)
        for r in self.report:
            first = r.source.strip().splitlines()[0] if r.source.strip() else ""
            out.append(f"# [{r.lineno}] {r.status.upper()}: {_comment(first)}")
            if r.note:
                out.append(f"#     {_comment(r.note)}")
            if r.status in ("translated", "approximated"):
                out += [f"#   -> {_comment(t)}" for t in by_line.get(r.lineno, [])]
        text = "\n".join(out) + "\n"
        # security audit 0.5.0, N1: a namespace key holding a newline became a live line of the
        # program. Every comment is escaped above; the program is then checked structurally:
        # its statements must be exactly those of the code part, comments adding none
        if ast.dump(ast.parse(text)) != ast.dump(ast.parse(program)):
            raise UnsupportedError(
                "to_script(): the generated program has statements outside its template",
                why="text of the script reached the program as code",
                fix="report this script; translate it with from_dedalus and run the solver "
                    "yourself")
        return text

def _data_function(fd: _FieldData, field: Field, tr: _Interpreter, all_data: dict | None = None):
    """Grid function (one array per coordinate of the field's coordinate system, as Conatus
    passes them to set_state / ncc) that replays the script's data statements with NumPy, or
    None if untranslatable. ``all_data`` is kept for callers of the former signature."""
    del all_data
    if fd.unsupported or not fd.ops:
        return None

    def f(*grids):
        return _replay(tr, field, None, grids, {})
    return f


def _replay(tr: _Interpreter, field: Field, upto: int | None, grids: tuple, cache: dict):
    """Grid data of ``field`` after its data statements numbered below ``upto`` (all of them for
    None), in program order. A read ``g['g']`` inside statement ``s`` replays ``g`` up to ``s``:
    the value at that point of the script (review G4 / H6: reads used to see the final data, and
    a field that read itself recursed). A field with no statement yet is zero, as in Dedalus."""
    key = (field, upto)
    if key in cache:
        return cache[key].copy()
    fd = tr.data.get(field)
    if fd is not None and fd.unsupported and (fd.unsupported_at is None or upto is None
                                              or fd.unsupported_at < upto):
        raise UnsupportedError(f"the grid data of {field.name} is read but was not translated",
                               why=fd.unsupported)
    coords = field.domain.coordsys.coords
    arrays = {c: g for c, g in zip(coords, grids, strict=True)}
    shape = np.broadcast(*[np.asarray(g) for g in grids]).shape if grids else ()
    # a field without some coordinates is constant along them: evaluate on the full grid
    ncomp = field.tensorsig[0].dim if field.rank else None
    val = (np.zeros((ncomp,) + shape, dtype=field.dtype) if ncomp
           else np.zeros(shape, dtype=field.dtype))
    for op, comp, node, scope, seq, line in (fd.ops if fd is not None else ()):
        if upto is not None and seq >= upto:
            break
        local = dict(scope)
        for gname, c in tr.grids.items():
            if isinstance(local.get(gname), _Grid):
                local[gname] = arrays[c]
        src = (ast.get_source_segment(tr.source, node) or ast.unparse(node))[:60]
        try:
            rhs = _GridEval(tr, local, grids, seq, cache).eval(node)
            tgt = val if comp is None else val[comp]
            rhs = np.broadcast_to(rhs, tgt.shape) if np.ndim(rhs) else rhs
            if op == "=":
                tgt[...] = rhs
            elif op == "*=":
                tgt *= rhs
            elif op == "+=":
                tgt += rhs
            elif op == "-=":
                tgt -= rhs
            elif op == "/=":
                tgt /= rhs
        except (_Unsupported, _Skip) as err:      # never a private exception to the caller
            raise UnsupportedError(f"{tr.filename}, line {line}: grid data of {field.name} "
                                   f"({src}) not translated: {err}") from None
        except (ValueError, TypeError, IndexError, KeyError, ZeroDivisionError,
                FloatingPointError) as err:
            raise UnsupportedError(f"{tr.filename}, line {line}: grid data of {field.name} "
                                   f"({src}) cannot be evaluated on the Conatus grid: "
                                   f"{type(err).__name__}: {err}") from None
    cache[key] = val
    return val.copy()


_PY_BINOP = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
             ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
             ast.Pow: lambda a, b: a ** b, ast.FloorDiv: lambda a, b: a // b,
             ast.Mod: lambda a, b: a % b}


class _GridEval:
    """Evaluates a data statement with NumPy arrays for the grids (initial / given data)."""

    def __init__(self, tr: _Interpreter, scope: dict, grids: tuple, seq: int,
                 cache: dict) -> None:
        self.tr, self.scope, self.grids, self.seq, self.cache = tr, scope, grids, seq, cache

    def eval(self, node):
        if isinstance(node, ast.Subscript) and _is_field_data(node):
            f, comp = _field_data_target(node, self.tr, self.scope)
            v = _replay(self.tr, f, self.seq, self.grids, self.cache)    # value at this point
            return v if comp is None else v[comp]
        if isinstance(node, ast.Name):
            v = self.scope.get(node.id, self.tr.g.get(node.id))
            if isinstance(v, (_Opaque,)):
                raise UnsupportedError(f"'{node.id}': {v.reason}")
            return v
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            a, b = self.eval(node.left), self.eval(node.right)
            fn = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
                  ast.Div: np.divide, ast.Pow: np.power, ast.FloorDiv: np.floor_divide,
                  ast.Mod: np.mod}.get(type(node.op))
            if fn is None:
                raise UnsupportedError(f"operator {type(node.op).__name__} in field data")
            if all(isinstance(x, (int, float, complex)) for x in (a, b)):
                return _PY_BINOP[type(node.op)](a, b)     # Python numbers: Python's arithmetic
            return fn(a, b)
        if isinstance(node, ast.UnaryOp):
            v = self.eval(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.Call):
            f = self.tr.eval(node.func, self.scope)
            if not isinstance(f, _NpFunc):
                raise UnsupportedError(f"call of {ast.unparse(node.func)} in field data")
            # positional and keyword arguments, starred ones expanded: keywords used to be
            # dropped (np.linspace(0, 1, num=8) gave 50 points)
            args: list = []
            for a in node.args:
                if isinstance(a, ast.Starred):
                    args.extend(self.eval(a.value))
                else:
                    args.append(self.eval(a))
            kw: dict = {}
            for k in node.keywords:
                val = self.eval(k.value)
                if k.arg is None:
                    if not (isinstance(val, dict) and all(isinstance(x, str) for x in val)):
                        raise UnsupportedError(f"'**{ast.unparse(k.value)}' in field data is not "
                                               "a mapping of argument names")
                    kw.update(val)
                else:
                    kw[k.arg] = val
            return f(*args, **kw)
        if isinstance(node, ast.Attribute):
            return self.tr.eval(node, self.scope)
        if isinstance(node, ast.Tuple):
            return tuple(self.eval(e) for e in node.elts)
        raise UnsupportedError(f"construct {type(node).__name__} in field data")
