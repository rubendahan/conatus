"""D0.5 invariance harness for the tier-0 status words (pyramid D0.5).

A tier-0 problem (a ``tests/tier0/tier0_cases.Case``: native strings, exact solution, data derived
by the independent SymPy oracle ``strmms``) is solved as an LBVP, stepped as an IVP, solved by
Newton (NLBVP) or as an eigenproblem (EVP), then solved again after an equivalent rewriting:

  offset      a constant added to one unknown (1e3 .. 1e12)
  unit        one unknown, or time, in another unit (1e-12, 1e12)
  spectator   a decoupled unknown, stiff (lambda = 1e8) or stable (lambda = 1), of amplitude
              1, 1e12 or 1e-12
  refine      N against N + 1
  permute     declaration order of the unknowns, the equations and the conditions reversed
  eqscale     one equation multiplied by 1e-12 or 1e12 on both sides
  and pairs of these.

Each run records every status word and number the solver exposes (``WORDS``, ``NUMBERS``: residual,
drift, tail, resolved, converged, complete, the warnings InitialDataWarning and
UnderResolvedWarning, the assurance lines of explain() and its accuracy notes) and the answer in
physical units (the original unknowns and the original time unit). ``judge`` then states:

  * the answer is unchanged to the case's stated accuracy (plus the rounding of the offset);
  * every status word is unchanged, or the rewritten run emits a warning the base run did not.

Everything is a table: a new status word is one line of ``WORDS`` (or ``NUMBERS``), a new case one
line of ``CASES`` (tests/invariance/d05h_cases.py), a new transform one line of ``TRANSFORMS``,
a known failure one line of ``KNOWN`` (with its id in scratch/briefs/r051_pending.txt).
The oracle side reads public result objects only (explain(), warnings, grid(), values).
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import fnmatch
import io
import math
import os
import re
import sys
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import sympy as sp

_TIER0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tier0")
if _TIER0 not in sys.path:
    sys.path.insert(0, _TIER0)

import strmms as S                                   # noqa: E402  (tier-0 oracle)
from tier0_cases import Case, derive_all              # noqa: E402

EPS = float(np.finfo(float).eps)
#: name of the decoupled spectator unknown (one token that no case uses)
SPECT = "wsp"
#: rounding allowance of an offset c on an answer of variation A: ROUNDING_K * eps * |c| / A
#: (times sqrt(steps) for an IVP). Measured on wip/r052: the rows
#: that only round reach 45 eps |c| / A (annulus Robin IVP, offset 1e9 in unit 1e12), the known
#: findings 390 and more (7B-5, H8A-F1 at 1e12) and 1800 to 28000 at 1e9
ROUNDING_K = 50.0


# ================================================================================================
# the invariance case: a tier-0 Case plus how to run it
# ================================================================================================
@dataclass
class ICase:
    """One row of the campaign.

    ``case``: the tier-0 Case (geometry, unknowns with exact solutions, equations, conditions,
    data names). ``kind``: LBVP, IVP, EVP or NLBVP (IVP uses ``case.ivp`` when set, else
    ``case.equations``). ``N``: the resolution. ``acc``: the accuracy the answer is held to between
    two equivalent runs (relative to the variation of the answer). ``run``: IVP {scheme, dt,
    steps}; EVP {eig: (name, growth), kw: eigenvalues() keywords, exact: eigenvalue}; NLBVP
    {tol, guess: {unknown: sympy expr}}. ``dn``: the N + dn of ``refine`` per axis (None: 1)."""
    name: str
    kind: str
    case: Case
    N: Any
    acc: float = 1e-8
    run: dict = field(default_factory=dict)
    dn: Any = None
    #: transform globs that do not apply to this case (e.g. an offset on a sine basis)
    skip: tuple = ()
    # filled by the transforms
    phys: dict = field(default_factory=dict)      # unknown -> (a, c): physical = (value - c) / a
    tau: float = 1.0                              # time unit: physical t = tau * t'
    spect: tuple = ()                             # spectator unknowns
    steps: tuple = ()                             # names of the transforms applied
    #: whether the run is an equivalent statement of the base run in exact arithmetic (refine is not)
    exact: bool = True
    #: largest |offset| / variation of the answer (rounding allowance)
    offset_ratio: float = 0.0

    @property
    def tag(self) -> str:
        return "+".join(self.steps) or "base"

    def unknown_names(self) -> list[str]:
        return [u for u, _, _ in self.case.unknowns if u not in self.spect]


def _copy(ic: ICase, step: str) -> ICase:
    c = ic.case
    case = dataclasses.replace(c, unknowns=list(c.unknowns), equations=list(c.equations),
                               conditions=list(c.conditions), data=dict(c.data),
                               params=dict(c.params), givens=dict(c.givens),
                               ivp=list(c.ivp) if c.ivp else c.ivp,
                               native_givens=dict(c.native_givens))
    out = dataclasses.replace(ic, case=case, run=copy.deepcopy(ic.run), phys=dict(ic.phys),
                              steps=ic.steps + (step,))
    return out


def lit(a: float) -> str:
    """A float literal the parser and the oracle both read exactly (1e12, 1e-12, ...)."""
    return repr(float(a))


def _sub_name(text: str, name: str, repl: Callable[[str], str]) -> str:
    """Replace the unknown ``name`` in ``text`` by ``repl(token)``, a trace ``u(z=1)`` as one token."""
    pat = rf"(?<![\w.]){re.escape(name)}(?!\w)(\((?:[^()]*?=)[^()]*\))?"
    return re.sub(pat, lambda m: repl(m.group(0)), text)


def _eq_lists(ic: ICase) -> list[str]:
    return ["equations"] + (["ivp"] if ic.case.ivp else [])


def _equations(ic: ICase) -> list[str]:
    c = ic.case
    return list(c.ivp) if ic.kind == "IVP" and c.ivp else list(c.equations)


def _set_equations(ic: ICase, eqs: list[str]) -> None:
    if ic.kind == "IVP" and ic.case.ivp:
        ic.case.ivp = eqs
    else:
        ic.case.equations = eqs


def _variation(expr, ic: ICase) -> float:
    """max - min of an exact solution on a sample of the domain (the scale of the offset test)."""
    geo = ic.case.geo
    pts = []
    for c in geo.names:
        lo, hi = geo.bounds[c]
        lo = -3.0 if lo == -sp.oo else float(lo)
        hi = 3.0 if hi == sp.oo else float(hi)
        pts.append(np.linspace(lo + 1e-3 * (hi - lo), hi - 1e-3 * (hi - lo), 9))
    grids = np.meshgrid(*pts, indexing="ij")
    vals = np.real(S.evaluate(expr.subs(S.T_SYM, 0) if hasattr(expr, "subs") else expr, geo, grids))
    return float(np.max(vals) - np.min(vals)) or 1.0


# ================================================================================================
# transforms: (ICase, argument) -> ICase
# ================================================================================================
def first_unknown(ic: ICase, which: int = 0, scalar_only: bool = False) -> str | None:
    cands = [(u, k) for u, k, _ in ic.case.unknowns if u not in ic.spect]
    if scalar_only:
        cands = [(u, k) for u, k in cands if k == "scalar"]
    return cands[which][0] if len(cands) > which else None


def _scale_expr(ic: ICase, u: str):
    """The physical-state expression of ``u`` whose variation scales the offset test."""
    for m in _state_maps(ic):
        if u in m:
            return m[u]
    return dict((n, e) for n, _, e in ic.case.unknowns)[u]


def t_offset(ic: ICase, c: float, which: int = 0) -> ICase | None:
    """U = u + c. Linear kinds: the same strings, the exact solution shifted, the data derived again
    (a zero-order term then carries -c in its forcing), u -> (u - c) on the right-hand sides (the
    explicit nonlinear terms of an IVP keep their physics); this needs every condition on u to
    carry a data name. NLBVP: u -> (u - c) in the strings, the same physics. Not for an EVP (homogeneous)
    nor a pressure (a gauge)."""
    if ic.kind == "EVP":
        return None
    u = first_unknown(ic, which, scalar_only=True)
    if u is None:
        return None
    if ic.kind != "NLBVP" and any(
            re.search(rf"(?<!\w){u}(?!\w)", t) and not any(re.search(rf"(?<!\w){n}(?!\w)", t)
                                                          for n in ic.case.data)
            for _, t in ic.case.conditions):
        return None                                   # a literal condition cannot follow the shift
    out = _copy(ic, f"offset({u},{c:g})")
    a0, c0 = out.phys.get(u, (1.0, 0.0))
    shift = sp.nsimplify(lit(c), rational=True)
    var = _variation(_scale_expr(ic, u), ic)
    out.case.unknowns = [(n, k, e + shift if n == u else e) for n, k, e in out.case.unknowns]
    for m in _state_maps(out):
        if u in m:
            m[u] = m[u] + shift
    sub = lambda tok: f"({tok} - {lit(c)})"                                         # noqa: E731
    if ic.kind == "NLBVP":
        _set_equations(out, [_sub_name(e, u, sub) for e in _equations(out)])
        out.case.conditions = [(b, _sub_name(t, u, sub)) for b, t in out.case.conditions]
    else:
        # the right-hand side (explicit, nonlinear terms of an IVP) in terms of u - c: the same
        # physics; the linear left-hand side stays and its data follow the shifted exact solution
        eqs = []
        for e in _equations(out):
            lhs, rhs = S.split_eq(e)
            eqs.append(f"{lhs.strip()} = {_sub_name(rhs.strip(), u, sub)}")
        _set_equations(out, eqs)
    out.phys[u] = (a0, c0 + c)
    out.offset_ratio = max(out.offset_ratio, abs(c0 + c) / var)
    return out


def t_unit(ic: ICase, a: float, which: int = 0) -> ICase | None:
    """U = a u: u -> (U / a) in every string, the exact solution (and initial state or guess) times
    a. The data derived again are those of the base (up to rounding)."""
    u = first_unknown(ic, which)
    if u is None:
        return None
    out = _copy(ic, f"unit({u},{a:g})")
    sub = lambda tok: f"({tok}/{lit(a)})"                                           # noqa: E731
    for lst in _eq_lists(out):
        setattr(out.case, lst, [_sub_name(e, u, sub) for e in getattr(out.case, lst)])
    out.case.conditions = [(b, _sub_name(t, u, sub)) for b, t in out.case.conditions]
    A = sp.nsimplify(lit(a), rational=True)
    out.case.unknowns = [(n, k, (e * A if e is not None else e) if n == u else e)
                         for n, k, e in out.case.unknowns]
    for m in _state_maps(out):
        if u in m:
            m[u] = m[u] * A
    a0, c0 = out.phys.get(u, (1.0, 0.0))
    out.phys[u] = (a * a0, a * c0)
    return out


def t_tunit(ic: ICase, tau: float) -> ICase | None:
    """Time in units of tau (t = tau t'): dt(.) -> (1/tau) dt(.) and the step dt' = dt / tau (IVP);
    s -> (s / tau) for the eigenvalue s (EVP), whose computed value is then tau s."""
    if ic.kind not in ("IVP", "EVP"):
        return None
    out = _copy(ic, f"tunit({tau:g})")
    if ic.kind == "IVP":
        _set_equations(out, [e.replace("dt(", f"{lit(1 / tau)}*dt(") for e in _equations(out)])
        out.run["dt"] = out.run["dt"] / tau
    else:
        s = out.run["eig"][0]
        out.case.equations = [_sub_name(e, s, lambda tok: f"({tok}/{lit(tau)})")
                              for e in out.case.equations]
    out.tau = ic.tau * tau
    return out


def _boundaries(ic: ICase) -> list[str]:
    seen = []
    for b, _ in ic.case.conditions:
        if b not in seen:
            seen.append(b)
    return seen


def _state_maps(out: ICase):
    """The state expressions a transform maps like the unknowns: IVP initial values that differ
    from the exact solution (``run['init']``) and the NLBVP guess (``run['guess']``)."""
    return [out.run[k] for k in ("init", "guess") if k in out.run]


def t_spectator(ic: ICase, spec: tuple) -> ICase | None:
    """A decoupled scalar unknown ``wsp``: lap(wsp) - lam wsp = h (LBVP, NLBVP), dt(wsp) - lap(wsp)
    + lam wsp = -h (IVP), s wsp = lap(wsp) - lam wsp (EVP). Its boundary conditions copy those of
    the case's first scalar unknown (same kinds, data renamed ``<name>_sp``), or are Dirichlet data
    on each boundary (``run['spect_bcs']`` overrides). Its exact solution is amp times the case's
    first scalar exact solution at t = 0 (``run['spect_shape']`` overrides): smooth and admissible
    on the geometry, so the spectator is resolved and stiff only through lam."""
    lam, amp = spec
    if ic.kind == "EVP" and amp != 1.0:
        return None                                   # the amplitude of a mode is not data
    out = _copy(ic, f"spect(lam={lam:g},amp={amp:g})")
    c = out.case
    L = lit(lam)
    src = first_unknown(ic, scalar_only=True)
    shape = out.run.get("spect_shape")
    if shape is None and ic.kind != "EVP":
        shape = dict((n, e) for n, _, e in ic.case.unknowns).get(src)
        shape = shape if shape is not None else sp.Integer(1)
    bcs = out.run.get("spect_bcs")
    if bcs is None:
        mine = [(b, t) for b, t in ic.case.conditions if src and re.search(rf"(?<!\w){src}(?!\w)", t)]
        walls = set(ic.case.geo.boundaries)
        # copy only a complete set (one condition per boundary of the geometry): a first-order
        # unknown has fewer than the second-order spectator needs
        if mine and {b for b, _ in mine} == walls and len(mine) == len(walls):
            bcs = []
            for b, t in mine:
                t2 = _sub_name(t, src, lambda tok: tok.replace(src, SPECT, 1))
                for n in ic.case.data:
                    t2 = re.sub(rf"(?<!\w){n}(?!\w)", f"{n}_sp", t2)
                bcs.append((b, t2))
        else:
            bcs = [(b, f"{SPECT} = hsp{i}" if ic.kind != "EVP" else f"{SPECT} = 0")
                   for i, b in enumerate(sorted(walls) if walls else _boundaries(ic))]
    for b, t in bcs:
        for n in re.findall(r"\b(\w+_sp|hsp\d+)\b", t):
            c.data[n] = 0
        c.conditions.append((b, t))
    if ic.kind == "EVP":
        s = out.run["eig"][0]
        c.unknowns.append((SPECT, "scalar", None))
        c.equations.append(f"{s}*{SPECT} = lap({SPECT}) - {L}*{SPECT}")
    else:
        ex = sp.nsimplify(lit(amp), rational=True) * shape.subs(S.T_SYM, 0)
        c.unknowns.append((SPECT, "scalar", ex))
        c.data["hsp"] = 0
        if ic.kind == "IVP":
            eq = f"dt({SPECT}) - lap({SPECT}) + {L}*{SPECT} = -hsp"
            if c.ivp:
                c.ivp.append(eq)
            else:
                c.equations.append(eq)
        else:
            c.equations.append(f"lap({SPECT}) - {L}*{SPECT} = hsp")
        if ic.kind == "NLBVP":
            out.run.setdefault("guess", {})[SPECT] = ex
    out.spect = ic.spect + (SPECT,)
    return out


def _refine_step(ic: ICase, dn: int):
    """dn per axis in the order of the resolution tuple; a Fourier axis (periodic Cartesian, phi)
    takes 2 dn so that its size stays even."""
    geo = ic.case.geo
    steps = []
    for c in geo.names:
        lo, hi = geo.bounds[c]
        periodic = (c == "phi") or (geo.kind == "cyl" and c == "z") or (
            geo.kind == "cart" and hi != sp.oo and lo != -sp.oo
            and not any(b[0] == c for b in geo.boundaries.values()))
        steps.append(2 * dn if periodic else dn)
    if ic.kind == "EVP":
        # an eigenproblem solves one Fourier group: its Fourier sizes stay
        steps = [0 if (c == "phi" or s == 2 * dn) else s for c, s in zip(geo.names, steps)]
    return tuple(steps) if len(steps) > 1 else steps[0]


def t_refine(ic: ICase, dn: int) -> ICase:
    """N -> N + dn along every axis (the drift resolution of an EVP likewise)."""
    out = _copy(ic, f"N+{dn}")
    step = ic.dn if ic.dn is not None else _refine_step(ic, dn)

    def up(n):
        if isinstance(n, dict):                       # compound axis: every piece
            return {k: up(v) for k, v in n.items()}
        if isinstance(n, tuple):
            st = step if isinstance(step, tuple) else (step,) * len(n)
            return tuple(a + b for a, b in zip(n, st))
        return n + (step if not isinstance(step, tuple) else step[0])
    out.N = up(ic.N)
    kw = out.run.get("kw", {})
    if kw.get("drift") is not None:
        kw["drift"] = up(kw["drift"])
    out.exact = False
    return out


def t_permute(ic: ICase, _=None) -> ICase:
    """Unknowns, equations and conditions declared in the reverse order."""
    out = _copy(ic, "permute")
    c = out.case
    c.unknowns = c.unknowns[::-1]
    for lst in _eq_lists(out):
        setattr(c, lst, getattr(c, lst)[::-1])
    c.conditions = c.conditions[::-1]
    return out


def t_eqscale(ic: ICase, factor: float, which: int = 0) -> ICase:
    """Equation ``which`` multiplied by ``factor`` on both sides."""
    out = _copy(ic, f"eqscale({which},{factor:g})")
    eqs = _equations(out)
    lhs, rhs = S.split_eq(eqs[which])
    eqs[which] = f"{lit(factor)}*({lhs.strip()}) = {lit(factor)}*({rhs.strip()})"
    _set_equations(out, eqs)
    return out


#: name -> (function, argument). One line per transform.
TRANSFORMS: dict[str, tuple[Callable, Any]] = {
    "offset1e3": (t_offset, 1e3),
    "offset1e6": (t_offset, 1e6),
    "offset1e9": (t_offset, 1e9),
    "offset1e12": (t_offset, 1e12),
    "unit1e-12": (t_unit, 1e-12),
    "unit1e12": (t_unit, 1e12),
    "unit2_1e12": (lambda ic, a: t_unit(ic, a, which=1), 1e12),
    "unit2_1e-12": (lambda ic, a: t_unit(ic, a, which=1), 1e-12),
    "tunit1e-12": (t_tunit, 1e-12),
    "tunit1e12": (t_tunit, 1e12),
    "spect_stiff": (t_spectator, (1e8, 1.0)),
    "spect_stable": (t_spectator, (1.0, 1.0)),
    "spect_big": (t_spectator, (1.0, 1e12)),
    "spect_tiny": (t_spectator, (1.0, 1e-12)),
    "refine": (t_refine, 1),
    "permute": (t_permute, None),
    "eqscale1e-12": (t_eqscale, 1e-12),
    "eqscale1e12": (t_eqscale, 1e12),
}

#: pairs applied in order (first, then second). One line per combination.
COMBOS: list[tuple[str, str]] = [
    ("offset1e9", "unit1e12"),
    ("offset1e6", "spect_stable"),
    ("offset1e6", "eqscale1e12"),
    ("offset1e6", "refine"),
    ("unit1e12", "eqscale1e-12"),
    ("unit1e-12", "spect_big"),
    ("spect_stable", "permute"),
    ("spect_stiff", "eqscale1e12"),
    ("spect_big", "refine"),
    ("tunit1e12", "unit1e-12"),
    ("tunit1e-12", "spect_stiff"),
    ("permute", "eqscale1e-12"),
]


def transform_names() -> list[str]:
    return list(TRANSFORMS) + [f"{a}+{b}" for a, b in COMBOS]


def apply(ic: ICase, name: str) -> ICase | None:
    """The case rewritten by the transform (or pair ``a+b``); None when it does not apply."""
    if any(fnmatch.fnmatch(part, g) for part in name.split("+") for g in ic.skip):
        return None
    out = ic
    for part in name.split("+"):
        fn, arg = TRANSFORMS[part]
        out = fn(out, arg)
        if out is None:
            return None
    return out


# ================================================================================================
# status words and numbers: one line per word
# ================================================================================================
#: (key, regex). A word is recorded when its regex matches a clause of the text (explain(),
#: resolution report, warnings); digits are replaced by '#'.
WORDS: list[tuple[str, str]] = [
    ("UNDER-RESOLVED", r"UNDER-RESOLVED"),
    ("below SOLVE_TAIL_TOL", r"below SOLVE_TAIL_TOL"),
    ("not judged", r"not judged[^:;\n]*"),
    ("not run", r"resolution check: not run"),
    ("INPUT DATA NOT RESOLVED", r"INPUT DATA NOT RESOLVED"),
    ("not sampled off the grid", r"not sampled off the grid"),
    ("non-finite", r"non-finite"),
    ("NOT converged", r"NOT converged"),
    ("converged", r"(?<!NOT )(?<!not )\bconverged\b"),
    ("trivial state", r"trivial state"),
    ("SELECTED MODE UNDER-RESOLVED", r"SELECTED MODE UNDER-RESOLVED"),
    ("set aside", r"set aside"),
    ("no spurious-mode filter", r"no spurious-mode filter"),
    ("drift floored", r"floor of the drift|drift floor"),
    ("ill-conditioned", r"ill-conditioned"),
    ("not available", r"not available"),
    ("all resolved", r"all resolved"),
    ("NOT all resolved", r"NOT all resolved"),
    ("INCOMPLETE", r"INCOMPLETE"),
    ("NOT MEASURED", r"NOT MEASURED"),
    ("marginal verdict", r"\bmarginal\s*$"),
    ("inconsistent start", r"violates the algebraic rows|not consistent|inconsistent"),
    ("damped start", r"damped"),
    ("computed at t0", r"computed at t0"),
    ("digits claimed", r"digits|coefficient floor"),
    ("removed by drift", r"removed by the drift|removed \d+"),
]

#: (key, kinds, getter, bins): a number read from the run, recorded as is and as the word
#: "<key> <bin>" (bins: increasing thresholds). The getter receives the run namespace.
NUMBERS: list[tuple[str, tuple, Callable, tuple]] = [
    ("residual", ("LBVP",), lambda r: r["sol"].max_residual, (1e-12, 1e-8)),
    ("tail", ("LBVP",), lambda r: _num(r["text"], r"largest spectral tail ([0-9.eE+-]+)"), ()),
    ("stated tail", ("LBVP", "NLBVP"), lambda r: _max_num(r["text"], r"\btail ([0-9.]+e[-+]\d+)"), ()),
    ("newton residual", ("NLBVP",), lambda r: r["sol"].residual, ()),
    ("iterations", ("NLBVP",), lambda r: len(r["sol"].iterations) - 1, ()),
    ("head residual", ("EVP",), lambda r: _head(r, "residuals"), (1e-10,)),
    ("head drift", ("EVP",), lambda r: _head(r, "drift"), ()),
    ("head tail", ("EVP",), lambda r: _head(r, "tails"), ()),
    ("head flagged", ("EVP",), lambda r: _head(r, "spurious"), (0.5,)),
    ("head drift floored", ("EVP",), lambda r: _head(r, "drift_floored"), (0.5,)),
    ("n flagged", ("EVP",), lambda r: _count_u(r, "flagged"), ()),
    ("adaptive steps", ("IVP",), lambda r: r.get("adapt_steps"), ()),
    ("adaptive estimate", ("IVP",), lambda r: r.get("adapt_estimate"), ()),
    ("report ok", ("LBVP", "IVP"), lambda r: _report(r, "ok"), (0.5,)),
    ("report complete", ("LBVP", "IVP"), lambda r: _report(r, "complete"), (0.5,)),
]

#: (key, kinds, getter): a sentence of the result object; its presence is a word.
NOTES: list[tuple[str, tuple, Callable]] = [
    ("accuracy_note", ("EVP",), lambda r: r["res"].accuracy_note),
    ("unresolved_note", ("EVP",), lambda r: r["res"].unresolved_note),
    ("set_aside_note", ("EVP",), lambda r: r["res"].set_aside_note),
    ("spurious_note", ("EVP",), lambda r: r["res"].spurious_note),
    ("filter_note", ("EVP",), lambda r: r["res"].filter_note),
    ("trivial", ("NLBVP",), lambda r: "trivial" if r["sol"].trivial else ""),
    ("newton notes", ("NLBVP",), lambda r: "; ".join(r["sol"].notes)),
]

#: warning categories that state an accuracy problem (they excuse a changed answer under refine)
ACCURACY_WARNINGS = ("UnderResolvedWarning", "InitialDataWarning", "ResolutionWarning",
                     "CorrectnessWarning", "NCCResolutionWarning", "IllPosedWarning")


def _num(text, pat):
    m = re.search(pat, text)
    return float(m.group(1)) if m else None


def _max_num(text, pat):
    xs = [float(x) for x in re.findall(pat, text)]
    return max(xs) if xs else None


def _head(r, attr):
    res = r["res"]
    v = getattr(res, attr, None)
    if v is None or not np.size(res.values):
        return None
    i = r["head"]
    return float(np.real(np.asarray(v, dtype=complex)[i])) if np.size(v) > i else None


def _count_u(r, attr):
    return int(np.size(getattr(r["res"], attr)))


def _report(r, attr):
    rep = r.get("report")
    if rep is None or isinstance(rep, str):
        return None
    return float(bool(getattr(rep, attr)))


def _bin(x, bins) -> str:
    if x is None:
        return "none"
    if isinstance(x, float) and not math.isfinite(x):
        return "nonfinite"
    for b in bins:
        if abs(x) <= b:
            return f"<={b:g}"
    return f">{bins[-1]:g}" if bins else "any"


# ================================================================================================
# running one case
# ================================================================================================
@dataclass
class Record:
    tag: str
    words: set
    warnings: set                 # "Category: normalised message"
    numbers: dict
    notes: dict
    answer: dict                  # unknown (or 's0') -> physical array or value
    error: str | None
    text: str = ""
    oracle: float | None = None   # error against the exact solution, when known
    modes: tuple = ()             # EVP: (value in physical time, unresolved) of every mode, in order()

    @property
    def warning_cats(self) -> set:
        return {w.split(":", 1)[0] for w in self.warnings}


#: the verdict explain() writes on the line of one listed mode of an EVP
_MODE_LINE = re.compile(r"(, tail \S+) UNDER-RESOLVED$", re.M)
LISTED = 6                        # modes that EVPResult.explain() lists


def mode_flips(base: Record, var: Record, exact: bool) -> list[str]:
    """The modes listed by the base run whose verdict (resolved or not) the variant does not repeat. explain() lists
    the first LISTED modes, and the modes of a spectator take places there: the word in the text comes and goes with the
    list, so each mode is found again by its value among ALL modes of the variant. Between N and N + 1 (not ``exact``) a
    mode may cross the level: only "none of them is unresolved" is compared."""
    if not var.modes:
        return []
    out, flags = [], ([], [])
    for s, bad in base.modes[:LISTED]:
        d = [abs(x - s) for x, _ in var.modes]
        near = {f for (_, f), e in zip(var.modes, d, strict=True) if e <= min(d) + 1e-9 * abs(s)}
        flags[0].append(bad)
        flags[1].append(bad if bad in near else not bad)
        if bad not in near:
            out.append(f"mode {s:.6g}: {'unresolved' if bad else 'resolved'} -> {'resolved' if bad else 'unresolved'}")
    return out if exact or any(flags[0]) != any(flags[1]) else []


#: words whose clause names variables or data: such a clause about the spectator alone is its own
#: business (the spectator's under-resolution is not a statement about the case)
PER_VARIABLE = ("UNDER-RESOLVED", "not judged", "INPUT DATA NOT RESOLVED", "not sampled off the grid",
                "non-finite")
_SPECT_TOKEN = rf"\b({SPECT}|hsp\d*|\w+_sp(_\w+)?)\b"


def _spectator_only(cl: str, ic: ICase) -> bool:
    if not ic.spect or not re.search(_SPECT_TOKEN, cl):
        return False
    names = _case_names(ic)
    return not any(re.search(rf"\b{re.escape(n)}\b", cl) for n in names)


def _clauses(text: str, ic: ICase) -> list[str]:
    """Clauses of a text: split on newlines and ';'."""
    return [cl for line in text.splitlines() for cl in line.split(";")]


def words_of(text: str, ic: ICase) -> set:
    """The WORDS found in ``text``, line by line; a per-variable word on a line that names only the
    spectator (and its data) is the spectator's and is left out."""
    found = set()
    for line in text.splitlines():
        for key, pat in WORDS:
            if key in PER_VARIABLE and _spectator_only(line, ic):
                continue
            for m in re.finditer(pat, line):
                g = re.sub(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", "#", m.group(0))
                found.add(key if g == key else f"{key}: {g}" if key == "not judged" else key)
    return found


def _case_names(ic: ICase) -> list[str]:
    """The case's own unknowns and data (the spectator's left out)."""
    return ic.unknown_names() + [d for d in ic.case.data if not re.fullmatch(_SPECT_TOKEN, d)]


def _warn_key(w, ic: ICase) -> str | None:
    """A warning as its category, its headline (the text before the first ':', digits as '#') and
    the case names it mentions; None for a warning about the spectator alone."""
    msg = str(w.message)
    if _spectator_only(msg, ic):
        return None
    head = re.sub(r"[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", "#", msg.split(":", 1)[0])[:100]
    names = sorted(n for n in _case_names(ic) if re.search(rf"\b{re.escape(n)}\b", msg))
    return f"{w.category.__name__}: {head} [{', '.join(names)}]"


def _model(ic: ICase):
    """The native model of the case: tier0_cases.build_model, with an eigenvalue for an EVP."""
    import conatus as cn
    case = ic.case
    eqs = _equations(ic)
    m = cn.Model(case.geometry(), name=case.name.replace("/", "_"), **case.params)
    for u, kind, _ in case.unknowns:
        getattr(m, kind)(u)
    if ic.kind == "EVP":
        s, growth = ic.run["eig"]
        m.eigenvalue(s, growth=growth)
    for g, e in case.givens.items():
        m.given(**{g: case.native_givens.get(g, None) or S.native_callable(e, case.geo)})
    texts = list(eqs) + [c for _, c in case.conditions]
    vals = derive_all(case, texts) if case.data else {}
    cond_data = {n for _, c in case.conditions for n in case.data if re.search(rf"\b{n}\b", c)}
    for n, v in vals.items():
        if n in cond_data and case.geo.kind == "cart":
            b = next(b for b, c in case.conditions if re.search(rf"\b{n}\b", c))
            cname, where = case.geo.boundaries[b]
            sub = {case.geo.sym[cname]: sp.nsimplify(where)}
            v = v.subs(sub) if not isinstance(v, sp.MatrixBase) else v.applyfunc(lambda a: a.subs(sub))
        kw = {"rank": 1} if case.data[n] == 1 else {}
        m.given(**{n: S.native_callable(v, case.geo, keep_all=case.data[n] == 1)}, **kw)
    m.equations(*eqs)
    for b, c in case.conditions:
        m.at(b, c)
    return m


def _physical(ic: ICase, u: str, arr):
    a, c = ic.phys.get(u, (1.0, 0.0))
    return (np.asarray(arr) - c) / a


def _grids(obj, ic):
    if not hasattr(obj, "coordinate"):                # NLBVPSolution: the plan's own grids
        from types import SimpleNamespace

        from conatus.discretize.plan import LBVPSolution
        holder = SimpleNamespace(plan=obj.plan)
        return S.mesh([LBVPSolution.coordinate(holder, c) for c in ic.case.geo.names])
    return S.mesh([obj.coordinate(c) for c in ic.case.geo.names])


def _oracle(ic: ICase, obj, t=None) -> float | None:
    """Error of the physical answer against the exact solution (None without one)."""
    try:
        grids = _grids(obj, ic)
        worst = 0.0
        for u, kind, e in ic.case.unknowns:
            if u in ic.spect or e is None or kind == "pressure":
                continue
            a, c = ic.phys.get(u, (1.0, 0.0))
            ex = (S.evaluate(e, ic.case.geo, grids, t) - c) / a
            num = _physical(ic, u, obj.grid(u))
            ex = np.broadcast_to(ex, np.shape(num))
            sc = max(float(np.max(np.abs(ex - np.mean(ex)))), float(np.max(np.abs(ex))) * 1e-300, 1e-300)
            worst = max(worst, float(np.max(np.abs(num - ex))) / sc)
        return worst
    except Exception:  # noqa: BLE001  (an oracle that cannot evaluate is no finding)
        return None


def _newton(ic: ICase, m):
    from conatus.expert import NewtonSolver
    comp = m.compile(ic.N)
    ns = NewtonSolver(comp.problem, tol=ic.run.get("tol", 1e-11),
                      max_iterations=ic.run.get("max_iterations", 30), ncc=comp.ncc or None)
    guess = {comp.fields[u]: S.native_callable(e, ic.case.geo, keep_all=True)
             for u, e in ic.run.get("guess", {}).items()}
    return ns.solve(guess, require_convergence=False)


def run(ic: ICase) -> Record:
    """Build, solve, collect the status words, the numbers and the physical answer."""
    import conatus as cn
    ns: dict = {"text": ""}
    answer: dict = {}
    error = None
    oracle = None
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as W, contextlib.redirect_stdout(buf):
        warnings.simplefilter("always")
        try:
            m = _model(ic)
            if ic.kind == "LBVP":
                sol = m.solve(ic.N)
                ns.update(sol=sol, text=sol.explain())
                try:
                    ns["report"] = cn.resolution.resolution_report(sol.plan, sol)
                    ns["text"] += "\n" + ns["report"].explain()
                except Exception as e:  # noqa: BLE001
                    ns["report"] = f"report refused: {type(e).__name__}"
                obj, t = sol, None
            elif ic.kind == "IVP":
                r = ic.run
                sim = m.simulate(ic.N, scheme=r["scheme"], dt=r["dt"])
                init = {u: S.native_callable(e.subs(S.T_SYM, 0) if hasattr(e, "subs") else e,
                                             ic.case.geo, keep_all=True)
                        for u, k, e in ic.case.unknowns if k != "pressure" and e is not None}
                init.update({u: S.native_callable(e, ic.case.geo, keep_all=True)
                             for u, e in ic.run.get("init", {}).items()})
                sim.initial(**init)
                if r.get("adapt"):
                    # adaptive dt (EmbeddedError) to the physical time T: the answer is judged by its
                    # error against the exact solution (the end times differ between runs)
                    from conatus.expert import EmbeddedError
                    est = EmbeddedError(sim.solver, adapt=True, tol=r["adapt"]["tol"], safety=0.9)
                    n, t_end = 0, r["adapt"]["T"] / ic.tau
                    while sim.solver.t < t_end * (1 - 1e-12) and n < 20000:
                        est.step()
                        n += 1
                    ns.update(adapt_steps=n, adapt_estimate=float(est.last))
                else:
                    sim.run(steps=r["steps"])
                ns.update(sim=sim, text=sim.explain())
                try:
                    ns["report"] = cn.resolution.resolution_report(sim.solver.plan, sim.solver)
                    ns["text"] += "\n" + ns["report"].explain()
                except Exception as e:  # noqa: BLE001
                    ns["report"] = f"report refused: {type(e).__name__}"
                obj, t = sim, ic.tau * sim.t
            elif ic.kind == "NLBVP":
                sol = _newton(ic, m)
                ns.update(sol=sol, text=sol.explain())
                obj, t = sol, None
            else:
                res = m.eigenvalues(ic.N, **ic.run.get("kw", {}))
                order = res.order()
                ns.update(res=res, head=int(order[0]) if len(order) else 0)
                ns["text"] = _MODE_LINE.sub(r"\1", res.explain())     # judged mode by mode (mode_flips)
                vals = np.asarray(res.values)[order] / ic.tau
                late = set(np.asarray(res.unresolved).tolist())
                ns["modes"] = tuple((complex(x), int(i) in late) for x, i in zip(vals, order, strict=True))
                answer["s0"] = complex(vals[0]) if vals.size else complex("nan")
                ex = ic.run.get("exact")
                if ex is not None and vals.size:
                    oracle = abs(answer["s0"] - ex) / abs(ex)
                obj = None
            if obj is not None:
                for u in ic.unknown_names():
                    kind = dict((n, k) for n, k, _ in ic.case.unknowns)[u]
                    if kind == "pressure" and ic.kind == "IVP":
                        continue
                    answer[u] = _physical(ic, u, obj.grid(u))
                oracle = None if ic.run.get("no_oracle") else _oracle(ic, obj, t)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {str(e).splitlines()[0][:240] if str(e) else ''}"
            ns["trace"] = traceback.format_exc()[-2000:]
    warns = {_warn_key(w, ic) for w in W
             if not issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning,
                                            FutureWarning, RuntimeWarning))} - {None}
    text = ns.get("text", "")
    words = words_of(text, ic)
    numbers, notes = {}, {}
    if error is None:
        for key, kinds, get, bins in NUMBERS:
            if ic.kind in kinds:
                try:
                    x = get(ns)
                except Exception as e:  # noqa: BLE001
                    x = f"unreadable: {type(e).__name__}"
                numbers[key] = x
                if bins and not isinstance(x, str):
                    words.add(f"{key} {_bin(x, bins)}")
        for key, kinds, get in NOTES:
            if ic.kind in kinds:
                note = get(ns) or ""
                notes[key] = note
                if note:
                    words.add(f"note:{key}")
                    words |= {f"{key}/{w}" for w in words_of(note, ic)}
        if isinstance(ns.get("report"), str):
            words.add(ns["report"])
    rec = Record(ic.tag, words, warns, numbers, notes, answer, error, text, oracle, ns.get("modes", ()))
    rec.trace = ns.get("trace", "")
    return rec


# ================================================================================================
# the judgement
# ================================================================================================
def answer_diff(base: Record, var: Record) -> float:
    """Largest difference of the answers, relative to the variation of the base answer (mean-free; an eigenvalue relative to its modulus)."""
    worst = 0.0
    for k, x in base.answer.items():
        if k not in var.answer:
            return float("inf")
        y = var.answer[k]
        x, y = np.asarray(x), np.asarray(y)
        if x.shape != y.shape:
            return float("inf")
        if x.ndim == 0:
            ref = abs(complex(x)) or 1.0
        else:
            ref = float(np.max(np.abs(x - np.mean(x)))) or float(np.max(np.abs(x))) or 1.0
        d = float(np.max(np.abs(x - y))) / ref
        worst = max(worst, d if math.isfinite(d) else float("inf"))
    return worst


@dataclass
class Verdict:
    outcome: str        # ok | loud | silent | flip | refused | base-refused
    detail: str
    diff: float
    tol: float
    lost: set
    gained: set
    new_warnings: set
    lost_warnings: set


#: words by which a variant withdraws a resolution claim explicitly (judge: not a flip)
WITHDRAWN = frozenset({"not judged", "mean rounding"})
#: words that assert more than the base: gaining one is never a withdrawal
CLAIMS = frozenset({"resolved", "converged", "all resolved", "report ok >0.5"})


def judge(ic: ICase, base: Record, var: Record) -> Verdict:
    """ok: answer and words unchanged. loud: a word changed and a new warning says it (or a refusal
    of an input the base also refused). silent: the answer moved beyond the stated accuracy with no
    new warning. flip: a status word (or warning) changed with no new warning. refused: the
    rewritten problem raised while the base solved."""
    # the rounding of the offset, accumulated over the steps of an IVP like a random walk
    steps = ic.run.get("steps", 1) if ic.kind == "IVP" else 1
    tol = ic.acc + ROUNDING_K * EPS * ic.offset_ratio * math.sqrt(max(1, steps))
    if base.error:
        return Verdict("base-refused", base.error, float("nan"), tol, set(), set(), set(), set())
    if var.error:
        return Verdict("refused", var.error, float("nan"), tol, set(), set(), set(), set())
    lost, gained = base.words - var.words, var.words - base.words
    gained = gained | set(mode_flips(base, var, ic.exact))
    new_w, lost_w = var.warnings - base.warnings, base.warnings - var.warnings
    new_cats = {w.split(":", 1)[0] for w in new_w}
    if "UNDER-RESOLVED" in base.words and isinstance(base.numbers.get("stated tail"), float):
        tol = max(tol, base.numbers["stated tail"])    # the accuracy the base run itself states
    if ic.run.get("compare") == "oracle" or not ic.exact:
        # answers at different end times (adaptive dt) or on different grids (N + 1): each
        # against the exact solution; without one, the words alone are judged
        if base.oracle is None:
            d, tol = 0.0, ic.acc
        else:
            tol = max(10 * base.oracle, tol)
            d = var.oracle if var.oracle is not None else float("inf")
    else:
        d = answer_diff(base, var)
    acc = set(ACCURACY_WARNINGS)
    excused = (not ic.exact) and bool((base.warning_cats | var.warning_cats) & acc)
    # N + 1 may cross a threshold; when both runs warn about the accuracy of the same unknowns,
    # the user is told in both and the words may differ
    def warned(rec):
        return {n for w in rec.warnings if w.split(":", 1)[0] in acc
                for n in re.findall(r"\[(.*)\]$", w)[0].split(", ") if n in ic.unknown_names()}
    both_warned = (not ic.exact) and bool(warned(base)) and warned(base) == warned(var)
    if not (d <= tol) and not new_w and not excused:
        return Verdict("silent", f"answer moved {d:.2e} > {tol:.1e}", d, tol, lost, gained, new_w, lost_w)
    # a claim withdrawn, not reversed (main's rule 18/12): the variant now says explicitly that a
    # direction cannot be judged ("not judged", "mean rounding") where the base stated a tail; a
    # weaker, honest statement, not a flip. A lost warning still is.
    withdrawn = sorted(g for g in gained if g.startswith(tuple(WITHDRAWN)))
    if withdrawn and not lost_w and not (gained & CLAIMS):
        return Verdict("loud", "claim withdrawn: " + ", ".join(withdrawn), d, tol, lost, gained,
                       new_w, lost_w)
    if (lost or gained or lost_w) and not (new_cats & acc or new_w or both_warned):
        return Verdict("flip", "status changed without a new warning", d, tol, lost, gained, new_w,
                       lost_w)
    if lost or gained or new_w or lost_w or not (d <= tol):
        return Verdict("loud", "changed, with a new warning", d, tol, lost, gained, new_w, lost_w)
    return Verdict("ok", "", d, tol, lost, gained, new_w, lost_w)


def describe(ic: ICase, base: Record, var: Record, v: Verdict) -> str:
    """The finding in a few lines: case, transform, numbers, the words that changed."""
    lines = [f"{ic.name} [{ic.kind}] N={ic.N} x {var.tag}: {v.outcome.upper()} ({v.detail})",
             f"  answer diff {v.diff:.2e} (tol {v.tol:.1e}); oracle error base "
             f"{_fmt(base.oracle)} variant {_fmt(var.oracle)}"]
    if v.lost:
        lines.append(f"  words lost:   {sorted(v.lost)}")
    if v.gained:
        lines.append(f"  words gained: {sorted(v.gained)}")
    if v.lost_warnings:
        lines.append(f"  warnings lost: {sorted(v.lost_warnings)}")
    if v.new_warnings:
        lines.append(f"  warnings new:  {sorted(v.new_warnings)}")
    lines.append(f"  numbers base {base.numbers}")
    lines.append(f"  numbers var  {var.numbers}")
    if var.error:
        lines.append(f"  error: {var.error}")
    return "\n".join(lines)


def _fmt(x):
    return "-" if x is None else f"{x:.2e}"


def signature(v: Verdict, var: Record) -> str:
    """One line naming what changed, matched by the KNOWN regexes."""
    return (f"lost={sorted(v.lost)} gained={sorted(v.gained)} lostw={sorted(v.lost_warnings)} "
            f"neww={sorted(v.new_warnings)} error={var.error or ''}")


# ================================================================================================
# known failures: (case glob, transform glob, outcome glob, signature regex, pending id), the id
# being the finding's line in scratch/briefs/r051_pending.txt. One line per finding.
# ================================================================================================
KNOWN: list[tuple[str, str, str, str, str]] = [
]


def known_index(ic_name: str, transform: str, outcome: str, sig: str = "") -> int | None:
    """Index in KNOWN of the first row that matches this failure, or None."""
    for i, (cg, tg, og, rx, _) in enumerate(KNOWN):
        if (fnmatch.fnmatch(ic_name, cg) and fnmatch.fnmatch(transform, tg)
                and fnmatch.fnmatch(outcome, og) and re.search(rx, sig)):
            return i
    return None


def known(ic_name: str, transform: str, outcome: str, sig: str = "") -> str | None:
    i = known_index(ic_name, transform, outcome, sig)
    return None if i is None else KNOWN[i][4]


#: KNOWN rows matched by a failure in this process, and the (case, transform) tests run; the
#: campaign's conftest gathers them over the xdist workers (strict KNOWN, unmatched_known)
MATCHED: set[int] = set()
RAN: set[str] = set()


def unmatched_known(matched: set[int] | list[int]) -> list[str]:
    """One message per KNOWN row that no failure of a complete campaign matched: the row is stale
    (the item was fixed, or the fix regressed into another signature). Strict, so a fixed item is
    noticed and its row removed."""
    hit = set(matched)
    return [f"KNOWN row {pid} ({cg}, {tg}, {og}) no longer matches: remove it or the fix regressed"
            for i, (cg, tg, og, _, pid) in enumerate(KNOWN) if i not in hit]


def record_row(ic: ICase, base: Record, var: Record, v: Verdict) -> dict:
    """One JSON-able row of the campaign log (CN_D05H_LOG)."""
    def clean(d):
        return {k: (x if isinstance(x, (str, int, type(None))) else float(x)) for k, x in d.items()}
    return {"case": ic.name, "kind": ic.kind, "N": str(ic.N), "transform": var.tag,
            "outcome": v.outcome, "detail": v.detail, "diff": v.diff, "tol": v.tol,
            "lost": sorted(v.lost), "gained": sorted(v.gained),
            "new_warnings": sorted(v.new_warnings), "lost_warnings": sorted(v.lost_warnings),
            "numbers_base": clean(base.numbers), "numbers_var": clean(var.numbers),
            "oracle_base": base.oracle, "oracle_var": var.oracle,
            "error": var.error, "base_error": base.error,
            "text": var.text[-4000:] if v.outcome not in ("ok",) else "",
            "signature": signature(v, var),
            "known": known(ic.name, var.tag, v.outcome, signature(v, var))}
