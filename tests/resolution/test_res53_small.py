"""Each unknown and each datum of a direct solve is judged on its own size (decision D7).

Before, one below 1e-10 of the largest of the solve was "not judged": a decoupled spectator of 1e13
removed the UnderResolvedWarning of a solution 45 % off. Oracles: closed forms of the two
unresolved problems (a wall layer, a step source), and the same solve without the spectator.
Controls: values that are rounding (analytically zero unknowns and data) are still excused, and a
resolved small unknown is silent.
"""
import re
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import UnderResolvedWarning


def _caught(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = f()
    return out, [str(x.message) for x in w if issubclass(x.category, UnderResolvedWarning)]


def _step(z):
    return np.where(z > 0.3, 1.0, 0.0)


EXACT = {"layer": lambda z: 1 - np.cosh((z - 0.5) / 1e-3) / np.cosh(500.0),
         "step": lambda z: 0.5 * np.maximum(z - 0.3, 0) ** 2 - z * 0.5 * 0.49,
         "smooth": lambda z: z * (z - 1) / 2}
EQ = {"layer": "nu*dz(dz(U)) - U = {m}", "step": "dz(dz(U)) = {a}*Hs", "smooth": "dz(dz(U)) = {a}"}


def _solve(kind, a, S, N=32):
    """U = a x (the exact solution of ``kind``), beside a decoupled w'' = S."""
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="small", nu=1e-6)
    m.scalar("U")
    if kind == "step":
        m.given(Hs=_step)
    eqs = [EQ[kind].format(a=repr(a), m=repr(-a))]
    if S is not None:
        m.scalar("w")
        eqs.append(f"dz(dz(w)) = {S!r}")
    m.equations(*eqs)
    m.at("walls", U=0)
    if S is not None:
        m.at("walls", w=0)
    sol, msgs = _caught(lambda: m.solve(N))
    z = sol.coordinate("z").ravel()
    return sol, msgs, np.max(np.abs(sol.grid("U").ravel() / a - EXACT[kind](z)))


def _words(msgs):
    return [re.sub(r"\d[\d.e+-]*", "#", s) for s in msgs]


@pytest.mark.parametrize("a, S", [(1.0, 1.0), (1.0, 1e11), (1.0, 1e13), (1e-11, 1.0), (1e-13, 1e12)])
@pytest.mark.parametrize("kind", ["layer", "step"])
def test_the_warning_is_the_same_with_a_spectator(kind, a, S):
    _, alone, err0 = _solve(kind, a, None)
    sol, msgs, err = _solve(kind, a, S)
    assert err0 > 1e-3 and err > 1e-3          # both answers are wrong (0.45 and 1.7e-3)
    assert alone and _words(msgs) == _words(alone), (alone, msgs)
    assert "UNDER-RESOLVED" in sol.explain()


@pytest.mark.parametrize("a, S", [(1.0, 1e13), (1e-12, 1.0), (1.0, 1e-12), (1.0, 0.0)])
def test_a_resolved_small_unknown_is_silent(a, S):
    sol, msgs, err = _solve("smooth", a, S)
    assert err < 1e-12 and not msgs, msgs
    assert "not judged" not in sol.explain()


def _pair(n, f=lambda z: np.sin(np.pi * z)):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="pair")
    m.scalar("u")
    m.scalar("v")
    m.given(n=n, f=f)
    m.equations("dz(dz(u)) = n", "dz(dz(v)) = f")
    m.at("walls", u=0, v=0)
    return _caught(lambda: m.solve(32))


def test_data_that_are_rounding_are_named_not_warned():
    """sin^2 + cos^2 - 1 is zero: its samples, and the unknown it drives, are rounding."""
    sol, msgs = _pair(lambda z: np.sin(7 * z) ** 2 + np.cos(7 * z) ** 2 - 1)
    # the off-grid probe says the grid does not hold n (true); no tail is flagged
    assert not any("under-resolved" in s for s in msgs), msgs
    text = sol.explain()
    assert "at the rounding of the data's own evaluation, or random: data of equation 0" in text, text


@pytest.mark.parametrize("a", [1e-11, 1e-14, 1e-18])
def test_a_small_unresolved_datum_is_warned(a):
    _, msgs = _pair(lambda z: a * _step(z))
    assert any("data of equation 0" in s for s in msgs), msgs


def test_analytically_zero_unknowns_of_a_coupled_system_are_not_warned():
    """Stokes flow of a gradient force: u = 0 and p = cos x cos(pi z), u comes out as rounding."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)), name="hydrostatic")
    m.vector("u")
    m.pressure("p")
    m.given(F=lambda x, z: (-np.sin(x) * np.cos(np.pi * z), -np.pi * np.cos(x) * np.sin(np.pi * z)), rank=1)
    m.equations("-lap(u) + grad(p) = F", "div(u) = 0")
    m.at("walls", u=0)
    sol, msgs = _caught(lambda: m.solve((16, 32)))
    assert np.abs(sol.grid("u")).max() < 1e-12
    assert not msgs, msgs
