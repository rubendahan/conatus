"""Check the keys of a ``params`` mapping against the parameters a problem actually uses.

A stray key is almost always a typo (``"Ra_"`` for ``"Ra"``) or a stale name; ignoring it would
make the solver use the value declared on the ``Parameter`` instead of the one intended, i.e. a
silent change of the physics. The message lists the valid keys and
suggests the closest one; nothing is ever applied for the user.
"""
from __future__ import annotations

import copy
import difflib
from collections.abc import Iterable, Mapping
from decimal import Decimal
from fractions import Fraction

import numpy as np

from ..errors import DiscretizationError, InputTypeError, OptionError

__all__ = ["problem_parameter_names", "check_param_keys", "check_param_values", "parameter_number",
           "PlanParams", "check_assembled_params", "judge_interfaces", "judge_sources"]


def problem_parameter_names(problem) -> set[str]:
    """Names of every Parameter appearing in the equations (LHS and RHS, boundary rows included)."""
    return {p.name for eq in problem.equations for side in (eq.lhs, eq.rhs)
            for p in side.free_parameters()}


def check_param_keys(params: Mapping[str, object], valid: Iterable[str], *, where: str) -> None:
    """Raise DiscretizationError if ``params`` has a key outside ``valid`` (typo or stale name)."""
    valid = sorted(set(valid))
    stray = sorted(set(params) - set(valid))
    if not stray:
        return
    hints = []
    for k in stray:
        close = difflib.get_close_matches(str(k), valid, n=1, cutoff=0.5)
        if not close:                       # case-only typos ("K" for "k") are below the ratio
            close = [v for v in valid if v.lower() == str(k).lower()][:1]
        if close:
            hints.append(f"{k!r}: did you mean {close[0]!r}?")
    raise DiscretizationError(
        f"{where}: params given for parameter(s) not used by the problem: "
        f"{', '.join(repr(k) for k in stray)}; valid keys: {valid}"
        + (f" ({'; '.join(hints)})" if hints else "")
        + ". An unknown key would otherwise be ignored and the value declared on the Parameter "
          "used instead.")


def parameter_number(v: object, name: object = "") -> object:
    """The value of a Parameter as the evaluators and compilers take it: an integer or a Fraction
    becomes a float here, once (an integer above 2**53 is rounded to the nearest float); a float or
    complex value is returned unchanged. In integer arithmetic NumPy wraps around silently
    (10**10 squared, 5e18 + 5e18) and refuses negative powers (u/P). The value stored in
    ``plan.params``, printed, hashed and written to files stays the one given.

    The array a user function returns enters the arithmetic in the same way and goes through here
    too: integers and booleans (False 0.0, True 1.0) become floats, complex values stay complex."""
    if type(v) is float:
        return v
    try:
        if isinstance(v, (int, Fraction, Decimal)):      # Python numbers stay Python numbers
            return float(v)
        kind = getattr(getattr(v, "dtype", None), "kind", "")
        if kind == "O":                                  # Python integers of 2**63 or more, Fractions
            try:
                return v.astype(float)
            except TypeError:                            # complex values among them
                return v.astype(complex)
    except OverflowError:
        raise OptionError(f"the value of {name} is beyond the float range (about 1.8e308)",
                          why="equations are evaluated in double precision",
                          fix="rescale it (values are never clipped)") from None
    return v.astype(float) if kind in ("b", "i", "u") else v    # NumPy and CuPy scalars, arrays


def check_param_values(params: Mapping[str, object], *, where: str) -> None:
    """Raise InputTypeError if a value of ``params`` is not a finite number (audit inputs: ``discretize(pb, params={"Re": float("nan")})`` built NaN matrices, ``"1"`` failed
    deep inside the assembly, ``True`` was read as 1)."""
    import math
    import numbers

    for k, v in params.items():
        ok = isinstance(v, numbers.Number) and not isinstance(v, bool) and type(v).__name__ != "bool_"
        if ok:
            try:
                c = complex(v)
            except OverflowError:            # an integer or a Fraction above 1.8e308
                raise InputTypeError(f"{where}: params[{k!r}] is beyond the float range (about 1.8e308)",
                                     why="equations are evaluated in double precision",
                                     fix="rescale the parameter (values are never clipped)") from None
            ok = math.isfinite(c.real) and math.isfinite(c.imag)
        if not ok:
            raise InputTypeError(f"{where}: params[{k!r}] = {v!r} is not a finite number",
                                 why="a parameter value enters every matrix and must be a finite number",
                                 fix=f"params={{{k!r}: 1.0}}")


def _interface_checks(problem) -> list:
    return list({id(c): c for c in (getattr(v, "_interface_check", None) for v in problem.variables)
                 if c is not None}.values())


def judge_sources(plan, data: Mapping) -> None:
    """:func:`judge_interfaces` for the right-hand-side data of one ``solve(data)``, when their
    values are not those bound to the plan (new coefficients make a new plan, judged there)."""
    if getattr(plan.params, "data", None) is None or not _interface_checks(plan.problem):
        return
    new = {}
    for f, d in data.items():
        values = plan._as_grid(f, d)
        if not np.array_equal(plan._ncc_data.get(f), values):
            new[f] = d if callable(d) else values
    if new:
        judge_interfaces(plan.problem, plan.params, {**plan.params.data, **new})


def judge_interfaces(problem, params: Mapping[str, object], data: Mapping | None = None) -> set:
    """Judge the interface conditions of a compound interval again for ``params`` and ``data``.

    The one place for every plan: the native layer chooses the conditions at an interface from the
    values of the coefficients when it compiles, and leaves its check on the interface taus
    (``model.interfaces.InterfaceCheck``), which Newton steps, pencils and linearizations keep.
    A problem without interfaces has none: nothing is evaluated. Returns the names of the parameters
    that the conditions depend on."""
    return set().union(*(check.judge(params, data) for check in _interface_checks(problem)))


class PlanParams(dict):
    """``plan.params`` of a flat, polar or spherical plan: a dict whose writes are checked like
    ``discretize(problem, params=...)`` (a parameter of the problem, a finite number).

    Review of the audit "inputs": ``plan.params`` was a plain dict, so
    ``plan.params["Re"] = float("nan")`` (or ``"1"``, or a typo ``"re"``) went through, and the
    group matrices already assembled kept the old value while the evaluator of F read the new one.
    Writes are checked here; a change after an assembly is refused by
    :func:`check_assembled_params` (the IVP solvers refuse it at the next step,
    ``timestep.integrator.check_params_unchanged``)."""

    def __init__(self, values: Mapping[str, object] | None, valid: Iterable[str], where: str,
                 problem: object = None):
        super().__init__(values or {})
        self._valid = frozenset(valid)
        self._where = where
        self._problem = problem
        self.data: Mapping | None = None       # the data of the plan, for judge_interfaces

    def __getstate__(self) -> dict:            # functions may not be picklable, and the interface
        return {**self.__dict__, "data": None}  # check of a pickled problem refuses other values

    def __deepcopy__(self, memo: dict) -> PlanParams:
        new = PlanParams(self, self._valid, self._where, copy.deepcopy(self._problem, memo))
        new.data = self.data
        return new

    def __setitem__(self, key: str, value: object) -> None:
        if "_valid" in self.__dict__:            # absent while unpickling (items come first)
            check_param_keys({key: value}, self._valid, where=self._where)
            check_param_values({key: value}, where=self._where)
            if self._problem is not None and (key not in self or self[key] != value):
                self._judge({key: value})
        super().__setitem__(key, value)

    def _judge(self, new: dict) -> None:
        """The interface conditions and the divergence tau of the plan, for the values to be written."""
        from .divergence_tau import warn_if_outside
        judge_interfaces(self._problem, {**self, **new}, self.data)
        warn_if_outside(getattr(self._problem, "divergence_taus", {}), {**self, **new}, "plan.params")

    def update(self, *args: object, **kw: object) -> None:  # type: ignore[override]
        """Every item checked as by ``__setitem__``, the interfaces for all of them together."""
        new = dict(*args, **kw)
        check_param_keys(new, self._valid, where=self._where)
        check_param_values(new, where=self._where)
        if self._problem is not None and any(k not in self or self[k] != v for k, v in new.items()):
            self._judge(new)
        super().update(new)

    def setdefault(self, key: str, default: object = None) -> object:  # type: ignore[override]
        """A missing key written through the checked ``__setitem__``."""
        if key not in self:
            self[key] = default
        return self[key]


def check_assembled_params(plan) -> None:
    """Refuse an assembly after ``plan.params`` changed since the first one: the cached group
    matrices hold the old values (review of the audit "inputs": the change was taken
    by groups assembled later and by F, not by the groups already assembled, silently)."""
    box = getattr(plan, "_params_assembled", None)   # filled in place: the plan's attributes
    if box is None:                                  # keep their identity (resolution tests)
        box = plan._params_assembled = {}
    now = dict(plan.params)
    if "values" not in box:
        from .wall_value import judge_again
        judge_again(plan)                            # a parameter written since the plan was built
        box["values"] = now
        return
    snap = box["values"]
    if now != snap:
        diff = ", ".join(f"{k}: {snap.get(k)!r} -> {now.get(k)!r}"
                         for k in sorted(set(snap) | set(now)) if snap.get(k) != now.get(k))
        raise OptionError(f"plan.params changed after group matrices were assembled ({diff})",
                          why="the assembled (cached) groups hold the previous values; the new "
                              "ones would reach only the groups assembled from now on",
                          fix="discretize again: discretize(problem, params={...}) (or "
                              "m.discretize(N, Re=...) on the native layer)")
