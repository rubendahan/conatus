"""Fate of every member of an ensemble: basins of attraction, transition probabilities.

``ensemble_fate`` advances an :class:`Ensemble` and asks a user classifier every ``check_every``
steps which members have *decided* (label != 0: e.g. +1 turbulent, -1 laminar, or the index of an
attractor). A member's label is latched at its first decisive check at or after ``min_steps`` (no
verdict before: initial transients can cross thresholds, see ``ecs.edge``); members still
undecided after ``max_steps`` keep the label 0 and are **reported as undecided**, never assigned.
A member whose state is no longer finite (NaN or inf) before its verdict has the outcome **"blew up"**,
which is neither a label nor undecided. Labels are integers that you choose, so none of them can stand
for it: the member is marked in ``EnsembleFate.blew_up`` and counted by ``EnsembleFate.n_blew_up``, not by
``counts()``; its label stays 0, and a ``CorrectnessWarning`` gives the number. Such a state never reaches the
classifier, where every comparison with NaN is false (``np.where(E > threshold, 1, 2)`` would call a
member that blew up a decaying one): the classifier sees zeros in its place, and its label is not used.
An object of your own can be driven like an ensemble (``B``, ``run(n)``, ``t``, ``dt``). Its states are
checked when it has an array ``X`` whose **first axis is the member** (``X.shape[0] == B``, any shape
after it: a square array of the other order is read this way too). Otherwise nothing is checked: ``explain()``
says so, and a warning is given if ``X`` ends with NaN or inf. An ``X`` that is not a plain attribute (a
property) is never replaced: your classifier then sees the values as they are, and its label for a member
that blew up is not used.
Everything the verdict depends on (classifier thresholds, check interval, min/max horizon) is an
explicit argument and is written into the result.

``proportion_ci`` gives the Wilson score interval of a proportion (transition probability from k
turbulent members out of m), the interval used in the reported tables.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..errors import CorrectnessWarning, OptionError, warn_user
from .._arrays import array_module, host_array
from .._repr import compact_repr

__all__ = ["ensemble_fate", "EnsembleFate", "proportion_ci"]


def proportion_ci(k: int, m: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """(p, low, high): proportion k/m with its Wilson score interval (default 95 %)."""
    # counts 0 <= k <= m, m > 0, and z > 0 (audit inputs: k > m gave NaN bounds
    # clipped to [0, 1], k = 1.5 and z < 0 an interval without a word)
    from ..errors import check_count, check_real
    m = check_count(m, "m", "proportion_ci()")
    k = check_count(k, "k", "proportion_ci()", minimum=0)
    z = check_real(z, "z", "proportion_ci()", positive=True)
    if k > m:
        raise OptionError(f"proportion_ci(k={k}, m={m}): k successes out of m trials, k <= m")
    p = k / m
    den = 1 + z * z / m
    c = (p + z * z / (2 * m)) / den
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


@dataclass
class EnsembleFate:
    __repr__ = compact_repr   # one line, arrays by shape
    labels: np.ndarray            # (B,) int, 0 = undecided
    decision_time: np.ndarray     # (B,) time of the latched verdict (nan if undecided)
    settings: dict
    history: list = field(default_factory=list)   # optional per-check records (callback output)
    blew_up: np.ndarray | None = None              # (B,) bool: not finite before a verdict (label 0)

    def __post_init__(self) -> None:
        if self.blew_up is None:
            self.blew_up = np.zeros(np.shape(self.labels), bool)

    def counts(self) -> dict:
        """{label: number of members}; 0 counts the undecided members only. The members that blew up
        are not in it: their number is ``n_blew_up``."""
        vals, cnt = np.unique(self.labels[~self.blew_up], return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, cnt, strict=True)}

    @property
    def n_blew_up(self) -> int:
        """Number of members whose state was not finite before a verdict."""
        return int(self.blew_up.sum())

    def explain(self) -> str:
        s = self.settings
        c = self.counts()
        return (f"EnsembleFate: {self.labels.size} member(s); checks every {s['check_every']} steps "
                f"(dt = {s['dt']:g}), no verdict before step {s['min_steps']}, horizon "
                f"{s['max_steps']} steps; classifier: {s['classifier']}\n"
                f"  outcomes {c} (0 = undecided at the final time)"
                + (f"\n  {self.n_blew_up} blew up (state not finite before a verdict): member(s) "
                   f"{np.flatnonzero(self.blew_up).tolist()}" if self.blew_up.any() else "")
                + ("" if s.get("states_checked", True) else
                   "\n  the states were not checked for NaN: this object has no array X "
                   "whose first axis is the member"))


def _finite_members(ens) -> np.ndarray | None:
    """(B,) bool: which members have a finite state. None: ``ens`` has no numerical array ``X`` whose
    first axis is the member."""
    X = getattr(ens, "X", None)
    shape = getattr(X, "shape", None)
    if not shape or shape[0] != ens.B or 0 in shape:
        return None
    try:
        return host_array(array_module(X).isfinite(X.reshape(ens.B, -1)).all(axis=1))
    except TypeError:                     # not numbers
        return None


def _holds_non_finite(ens) -> bool:
    X = getattr(ens, "X", None)
    if getattr(X, "shape", None) is None:
        return False
    try:
        return not bool(array_module(X).isfinite(X).all())
    except TypeError:                     # not numbers
        return False


def _replaceable(ens) -> bool:
    """Whether ``ens.X`` can be exchanged for another array and put back: an Ensemble, or a plain
    attribute (a property may copy into its own array, or have no setter)."""
    from .ensemble import Ensemble
    return isinstance(ens, Ensemble) or "X" in getattr(ens, "__dict__", {})


def _labels(raw, B: int) -> np.ndarray:
    """``raw`` as an array of B real numbers, or refused."""
    raw = np.asarray(raw)
    if raw.shape != (B,):
        raise OptionError(f"classify must return {B} labels, got shape {raw.shape}")
    if raw.dtype.kind == "O":             # Python numbers of mixed types
        try:
            raw = raw.astype(float)
        except (TypeError, ValueError):
            pass
    if raw.dtype.kind not in "biuf":
        raise OptionError(f"classify must return integer labels (0 = undecided); got {raw[:3].tolist()!r}",
                          why="a label is a number that you choose for each outcome",
                          fix="np.where(condition, 1, 2), say")
    return raw


def _classified(ens, classify: Callable, finite: np.ndarray, checked: bool) -> np.ndarray:
    """Labels of ``classify(ens)``; the members whose state is not finite are shown to it as zeros
    (when ``X`` can be exchanged) and have the label 0. Refused: a label that is no integer (NaN too)
    for a state that is finite."""
    if finite.all():
        raw = classify(ens)
    elif not finite.any():
        return np.zeros(ens.B, int)
    elif not _replaceable(ens):
        raw = classify(ens)
    else:
        X = ens.X
        shown = X.copy()
        shown[array_module(X).asarray(~finite)] = 0
        try:
            ens.X = shown
            raw = classify(ens)
        finally:
            ens.X = X
    raw = _labels(raw, ens.B)
    bad = finite & ~(np.isfinite(raw) & (raw == np.floor(raw)))
    if bad.any():
        raise OptionError("classify must return integer labels (0 = undecided); got non-integer values "
                          f"{raw[bad][:3]!r} for member(s) {np.flatnonzero(bad)[:3].tolist()}"
                          + (", whose state is finite" if checked else ""), why="a label must fit in full, and NaN is no verdict")
    return np.where(finite, raw, 0).astype(int)


def ensemble_fate(ens, classify: Callable, *, check_every: int, min_steps: int, max_steps: int,
                  classifier: str, record: Callable | None = None, log=None) -> EnsembleFate:
    """Run ``ens`` until every member is decided or ``max_steps``; see the module docstring.
    ``classify(ens) -> int array (B,)`` (0 = undecided); ``classifier``: its description (thresholds),
    stored in the result; ``record(ens) -> dict`` optional per-check record."""
    from ..errors import check_count
    # counts are integers, never truncated
    check_every = check_count(check_every, "check_every", "ensemble_fate")
    max_steps = check_count(max_steps, "max_steps", "ensemble_fate")
    min_steps = check_count(min_steps, "min_steps", "ensemble_fate", minimum=0)
    if max_steps < check_every:
        raise OptionError("ensemble_fate: need max_steps >= check_every",
                          fix=f"max_steps={check_every} or more")
    B = ens.B
    labels = np.zeros(B, int)
    tdec = np.full(B, np.nan)
    lost = np.zeros(B, bool)              # members that blew up before a verdict
    checked = True                        # False: the states of an object of the user cannot be read by member
    early = False                         # a member blew up before the first check that may give a verdict
    hist = []
    steps = 0
    while steps < max_steps:
        # the last chunk stops at the horizon (check_every=4,
        # max_steps=10 ran to step 12); the final check happens at max_steps exactly
        chunk = min(check_every, max_steps - steps)
        ens.run(chunk)
        steps += chunk
        finite = _finite_members(ens)
        if finite is None:
            checked, finite = False, np.ones(B, bool)
        gone = (labels == 0) & ~finite & ~lost
        early |= bool(gone.any()) and steps - chunk < min_steps and steps > 1 and min_steps > 1
        lost |= gone
        lab = _classified(ens, classify, finite, checked)
        if record is not None:
            hist.append(record(ens))
        if steps >= min_steps:
            new = (labels == 0) & (lab != 0) & ~lost
            labels[new] = lab[new]
            tdec[new] = ens.t
        if log is not None:
            log(f"step {steps}: t = {ens.t:g}, decided {int((labels != 0).sum())}/{B}")
        if np.all((labels != 0) | lost):
            break
    if not checked and _holds_non_finite(ens):
        warn_user("ensemble_fate: the array X of this object holds values that are not finite (NaN or inf), and "
                  f"its shape {tuple(ens.X.shape)} does not say which of the {B} members they belong to: the "
                  "labels of members that blew up mean nothing. Give X the member as its first axis",
                  CorrectnessWarning)
    if lost.any():
        ways = ["reduce dt"]
        if early:
            ways.append(f"lower min_steps = {min_steps} (no verdict is taken before it)")
        if check_every > 1:
            ways.append(f"check more often than every check_every = {check_every} steps")
        warn_user(f"ensemble_fate: {int(lost.sum())} of {B} member(s) blew up: the state of member(s) "
                  f"{np.flatnonzero(lost).tolist()} is not finite (NaN or inf) before a verdict. They have no "
                  f"label (0, marked in .blew_up). With dt = {ens.dt:g}: {', or '.join(ways)}, so that the "
                  "classifier sees the growth before the overflow", CorrectnessWarning)
    settings = dict(check_every=check_every, min_steps=min_steps, max_steps=max_steps,
                    dt=ens.dt, classifier=classifier, steps_run=steps, states_checked=checked)
    return EnsembleFate(labels, tdec, settings, hist, lost)
