"""ParametricEVP.track over a large parameter step.

Orr-Sommerfeld, Re = 1e4, N = 64, from the least stable mode at alpha = 0.5: track(alpha=1.5)
converged to 0.36105-0.09307i while the branch, followed in steps of 0.002 by an independent clamped
Orr-Sommerfeld discretisation (NumPy), ends at 0.25059281-0.03281320i; the note was empty.
Now a bordered Newton that does not contract from its start is warned (CorrectnessWarning) and the
note says the mode may belong to another branch. Jumps that follow the branch stay silent.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning

RE = 1e4
# branch values of the independent oracle (followed from the start in steps of 0.002)
BRANCH = {(0.5, 1.5): 0.25059281 - 0.03281320j, (0.5, 0.9): 0.22608901 + 0.00401932j,
          (1.0, 1.4): 0.25481912 - 0.02575691j, (0.5, 0.3): 0.12883339 - 0.05628333j}


@pytest.fixture(scope="module")
def pencil():
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="Orr-Sommerfeld", Re=RE, alpha=1.0)
    m.scalar("v")
    m.given(U=lambda y: 1 - y**2)
    m.eigenvalue("c", growth="imag")
    m.define("L2(f) = dy(dy(f)) - alpha**2*f")
    m.equations("L2(L2(v))/(1j*alpha*Re) - U*L2(v) + dy(dy(U))*v + c*L2(v) = 0")
    m.at("walls", "v = 0", "dy(v) = 0")
    return m.parametric(N=64, over=("Re", "alpha"))


def _track(P, start, end):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mode = P.least_stable(Re=RE, alpha=start)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tm = P.track(mode.sigma, mode.x, Re=RE, alpha=end)
    return tm, [x for x in w if issubclass(x.category, CorrectnessWarning)]


def test_branch_jump_is_warned(pencil):
    tm, warned = _track(pencil, 0.5, 1.5)
    if abs(tm.sigma - BRANCH[(0.5, 1.5)]) > 1e-6:          # another branch: it must be said
        assert warned and "branch" in tm.note, (tm.sigma, tm.note)


@pytest.mark.parametrize("start,end", [(0.5, 0.9), (1.0, 1.4), (0.5, 0.3)])
def test_jumps_along_the_branch_stay_silent(pencil, start, end):
    tm, warned = _track(pencil, start, end)
    assert abs(tm.sigma - BRANCH[(start, end)]) < 1e-7, tm.sigma
    assert not warned and "branch jump" not in tm.note


# Review g53: a jump whose bordered Newton contracts from the start. From the 8 least stable modes at
# alpha = 1, track to alpha = 1.8; branch values of the review's independent clamped Orr-Sommerfeld
# discretisation (N 80, NumPy/SciPy, followed in steps of 0.001).
JUMP_START, JUMP_BRANCH = 0.936352 - 0.063252j, 0.95259014 - 0.04682962j
STAY_START, STAY_BRANCH = 0.964631 - 0.035167j, 0.97365960 - 0.02608696j
# the branch at alpha = 1.8, N -> infinity (40 digits, mpmath, N = 120 and 160 agree); at N = 64 the discretisation is
# 2.2e-5 (taus in T) or 7e-6 (taus in C^(2)) off, and the near-degenerate twin is 1.3e-4 away
JUMP_BRANCH, AT_N64 = 0.95252684556726 - 0.04671478485331j, 5e-5


def _track_from(P, start, end):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = P.solve(Re=RE, alpha=1.0)
    i = int(np.argmin(np.abs(np.asarray(r.values) - start)))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tm = P.track(r.values[i], r.vectors[:, i], Re=RE, alpha=end)
    return tm, [x for x in w if issubclass(x.category, CorrectnessWarning)]


def test_contracting_branch_jump_is_followed_or_warned(pencil):
    """0.936352-0.063252i, alpha 1 -> 1.8 in one step: Newton contracts and lands on
    0.92963-0.06689i, another mode. The branch ends at JUMP_BRANCH (the
    0.95259-0.04683i of at N 80 is its near-degenerate twin). Step
    halving must return that branch, or warn."""
    tm, warned = _track_from(pencil, JUMP_START, 1.8)
    if abs(tm.sigma - JUMP_BRANCH) > AT_N64:
        assert warned and "branch" in tm.note, (tm.sigma, tm.note)
    else:
        assert not warned and "subdivided" in tm.note, tm.note


def test_large_step_along_the_branch_stays_silent(pencil):
    """Control: 0.964631-0.035167i, alpha 1 -> 1.8 stays on its branch (overlap 0.99)."""
    tm, warned = _track_from(pencil, STAY_START, 1.8)
    assert abs(tm.sigma - STAY_BRANCH) < 1e-6, tm.sigma
    assert not warned and "branch jump" not in tm.note


def _two_field_pencil(scale):
    """Orr-Sommerfeld with a second field q = s L2(v) (q in a unit s times that of L2 v)."""
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="Orr-Sommerfeld, two fields", Re=RE, alpha=1.0, s=scale)
    m.scalar("v")
    m.scalar("q")
    m.given(U=lambda y: 1 - y**2)
    m.eigenvalue("c", growth="imag")
    m.define("L2(f) = dy(dy(f)) - alpha**2*f")
    m.equations("L2(L2(v))/(1j*alpha*Re) - U*q/s + dy(dy(U))*v + c*q/s = 0",
                "q - s*L2(v) = 0")
    m.at("walls", "v = 0", "dy(v) = 0")
    return m.parametric(N=64, over=("Re", "alpha"))


def test_jump_verdicts_do_not_depend_on_the_unit_of_a_field():
    """Main's decision (D7, review g53): track() is unit-free (step halving compares eigenvalues;
    Newton on the pencil balanced by the field units; overlap per field). With q in units 1e-6, 1
    and 1e6 times L2 v, the same tracks give the same eigenvalue, the same warning and the same
    subdivision. (Each pencil starts from its own solve: 0.907979-0.091225i has a near-degenerate
    twin, 0.908053-0.091321i, so a start vector carried over from another unit mixes the two.)"""
    out = {}
    for scale in (1e-6, 1.0, 1e6):
        P = _two_field_pencil(scale)
        res = []
        for start, end in ((STAY_START, 1.8), (JUMP_START, 1.8), (0.907979 - 0.091225j, 1.4),
                           (0.907979 - 0.091225j, 1.8)):
            tm, warned = _track_from(P, start, end)
            res.append((tm.sigma, bool(warned), "subdivided" in tm.note))
        out[scale] = res
    assert abs(out[1.0][1][0] - JUMP_BRANCH) < AT_N64 or out[1.0][1][1], out[1.0]
    for scale in (1e-6, 1e6):
        for (s1, w1, d1), (s0, w0, d0) in zip(out[scale], out[1.0], strict=True):
            assert abs(s1 - s0) < 1e-8 * abs(s0) and (w1, d1) == (w0, d0), (scale, out)


def test_field_overlap_is_per_field_and_unit_free():
    """The overlap of track() judges each field by its own norm: a field that turns is seen however
    small its unit, and a change of unit of either field changes nothing."""
    from conatus.solvers.parametric import _field_overlap
    rng = np.random.default_rng(3)
    a = rng.standard_normal(20) + 1j * rng.standard_normal(20)
    b = a.copy()
    b[10:] = rng.standard_normal(10)                       # the second field turns
    groups = np.repeat([0, 1], 10)
    every = np.ones(20, bool)
    ref = _field_overlap(a, b, groups, np.ones(20), every)
    assert ref < 0.8
    for u in (1e-6, 1e6):
        unit = np.where(groups == 1, u, 1.0)
        assert abs(_field_overlap(unit * a, unit * b, groups, 1 / unit, every) - ref) < 1e-12
    assert _field_overlap(a, a * (1 + 0.5j), groups, np.ones(20), every) > 1 - 1e-12


def _time_unit_pencil(tu):
    """Orr-Sommerfeld with the eigenvalue written in a time unit tu: c_tu = tu c."""
    m = cn.Model(cn.Box(y=cn.walls(-1, 1)), name="Orr-Sommerfeld, time unit", Re=RE, alpha=1.0, tu=tu)
    m.scalar("v")
    m.given(U=lambda y: 1 - y**2)
    m.eigenvalue("c", growth="imag")
    m.define("L2(f) = dy(dy(f)) - alpha**2*f")
    m.equations("L2(L2(v))/(1j*alpha*Re) - U*L2(v) + dy(dy(U))*v + (c/tu)*L2(v) = 0")
    m.at("walls", "v = 0", "dy(v) = 0")
    return m.parametric(N=64, over=("Re", "alpha"))


def _time_unit_tracks(tu):
    P = _time_unit_pencil(tu)
    res = []
    for start in (JUMP_START, STAY_START, 0.907979 - 0.091225j):
        tm, warned = _track_from(P, start * tu, 1.8)
        res.append((tm.sigma / tu, bool(warned), "subdivided" in tm.note))
    return res


_NEWTON_STOP = pytest.mark.xfail(
    strict=True, reason="the bordered-Newton stop |d sigma| <= tol max(|sigma|, 1) keeps a floor "
    "of 1 in the eigenvalue unit (queued on its own): at sigma ~ 1e-9 Newton stops after one "
    "step, on the branch and off it, so no halving test can see the jump there")


@pytest.mark.parametrize("tu", [pytest.param(1e-9, marks=_NEWTON_STOP), 1e-6, 1e6, 1e9])
def test_step_halving_does_not_depend_on_the_time_unit(tu):
    """Review g53 pass 2 (D7): with the eigenvalue in a time unit where sigma ~ 1e-6, the floor of
    1 in the halving test switched it off and 3 jumps went silent. The reference is
    |sigma_start| + |sigma_step - sigma_start| and (pass 3) the rounding band is TRACK_JUMP_FLOOR
    x the Newton runs' own last sigma corrections, not tol max(|sigma|, 1): the same tracks give
    the same eigenvalue (in units of tu) and the same verdict as at tu = 1."""
    ref = _time_unit_tracks(1.0)
    assert abs(ref[0][0] - JUMP_BRANCH) < AT_N64 and ref[0][2], ref
    out = _time_unit_tracks(tu)
    for (s1, w1, d1), (s0, w0, d0) in zip(out, ref, strict=True):
        assert abs(s1 - s0) < 1e-8 * abs(s0) and (w1, d1) == (w0, d0), (tu, out, ref)


@pytest.mark.parametrize("start", [{"alpha": 1.0}, 1.0, {"Re": RE, "alpha": "1"},
                                   {"Re": RE, "alpha": float("nan")}])
def test_track_refuses_an_unusable_start(pencil, start):
    """Review g53 pass 2: start= with a missing parameter, a scalar or a string was ignored, and
    the step went unchecked with an empty note. Now a typed refusal."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pencil.solve(Re=RE, alpha=1.0)
    with pytest.raises((cn.errors.InputTypeError, cn.errors.ParameterError)):
        pencil.track(r.values[0], r.vectors[:, 0], Re=RE, alpha=1.8, start=start)


def test_unchecked_step_is_said(pencil):
    """A vector the pencil did not return, with no start=: one step, and the note says that it was
    not checked by halving."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pencil.solve(Re=RE, alpha=1.0)
    i = int(np.argmin(np.abs(np.asarray(r.values) - STAY_START)))
    x = r.vectors[:, i] * (1 + 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tm = pencil.track(r.values[i], x, Re=RE, alpha=1.1)
    assert "not checked by step halving" in tm.note, tm.note
    tm2 = pencil.track(r.values[i], x, Re=RE, alpha=1.1, start={"Re": RE, "alpha": 1.0})
    assert "not checked" not in tm2.note
