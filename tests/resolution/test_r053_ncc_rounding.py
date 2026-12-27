"""Rounding of a coefficient that differentiates its data (0.5.3): measured on its evaluation, not read
from the way it is written.

Before: ``lap(U)`` of U = z or 300 + z^2 was refused in a box ("not resolved"), ``dz(dz(U))`` of the same
profile accepted; ``dz(T0 + dT z / H)`` was refused on a mapped domain of height 1e-2.

Oracle independent of Conatus: closed forms (the derivatives of polynomials, and problems whose solution
sin(3 z) is known)."""
import re
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.discretize import conditioning
from conatus.discretize.rounding import Perturbation, measured_rounding
from conatus.errors import BoundaryConditionError, CorrectnessWarning, DiscretizationError, RankError, UnderResolvedWarning

SECOND = ("dz(dz(U))", "lap(U)", "div(grad(U))", "S(U)", "0.5*lap(2*U)", "dz(dz(U) + 1)")


def _box(U, term, exact, N, H=1.0, walls=(0.0, 1.0)):
    """H^2 lap(u) - H^2 term u = f with u = sin(3 z / H), ``exact`` = H^2 x the value of ``term``."""
    m = cn.Model(cn.Box(z=cn.walls(*(H * w for w in walls))), name="spelling", A=H ** 2)
    m.scalar("u")
    m.given(U=U)
    m.define("S(q) = div(grad(q))")
    m.given(f=lambda z: -(9.0 + exact(z / H)) * np.sin(3 * z / H))
    m.equations(f"A*lap(u) - A*({term})*u = f")
    m.at("z=0", u=0)
    m.at(f"z={H:g}", u=float(np.sin(3.0)))
    s = m.solve(N)
    return float(np.abs(s.grid("u") - np.sin(3 * s.coordinate("z") / H)).max())


def _verdict(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            err = fn(*a, **k)
        except DiscretizationError as e:
            assert "not resolved" in str(e), e
            return "refused", None
    said = any(issubclass(x.category, UnderResolvedWarning) and "cannot be judged" in str(x.message) for x in w)
    return ("warned" if said else "silent"), err


PROFILES = {"linear": (lambda q: q, lambda q: 0 * q), "quadratic": (lambda q: q ** 2, lambda q: 2 + 0 * q),
            "exp": (lambda q: np.exp(-q), lambda q: np.exp(-q))}


@pytest.mark.parametrize("N", [16, 24, 64, 128, 256])
@pytest.mark.parametrize("name", list(PROFILES))
def test_every_spelling_of_a_second_derivative_is_accepted(name, N):
    """Offsets 0 and 300: silent for every spelling, and the solution is right."""
    f, f2 = PROFILES[name]
    for U0 in (0.0, 300.0):
        got = {t: _verdict(_box, lambda z: U0 + f(z), t, f2, N) for t in SECOND}
        assert {v for v, _ in got.values()} == {"silent"}, (U0, got)
        assert max(e for _, e in got.values()) < 1e-9, (U0, got)


@pytest.mark.parametrize("U0", [1e6, 1e9])
def test_spellings_agree_under_a_large_offset(U0):
    """Never refused, the same outcome for every spelling: from 1e6 the rounding, amplified by the second
    derivative, is above 1e-8 of the profile, and said."""
    for name, (f, f2) in PROFILES.items():
        got = {t: _verdict(_box, lambda z: U0 + f(z), t, f2, 48)[0] for t in SECOND}
        assert set(got.values()) == {"warned"}, (name, got)


def test_an_offset_of_1e12_is_refused_in_every_spelling(monkeypatch):
    """The refusal is cautious: solved all the same, the solution is 6e-5 to 7e-5 off, for a figure of 2e-3 to 3e-3 and a limit of
    3e-4. At 1e11 (8e-6 off) the figure is near the limit, and the outcome depends on the spelling."""
    figure = "the rounding of a coefficient.* moves u by about"
    for f, f2 in PROFILES.values():
        for t in SECOND:
            with pytest.raises(RankError, match=figure):
                _box(lambda z: 1e12 + f(z), t, f2, 48)
    monkeypatch.setattr(conditioning, "SOLVE_REFUSED", np.inf)
    for f, f2 in PROFILES.values():
        for t in SECOND:
            with pytest.warns(CorrectnessWarning, match=figure) as w:
                off = _box(lambda z: 1e12 + f(z), t, f2, 48)
            said = next(x for x in (re.search(figure + r" (\S+) of its size", str(x.message)) for x in w) if x)
            assert 1e-6 < off < float(said[1]), (t, off, said[0])


@pytest.mark.parametrize("term", SECOND)
def test_unresolved_layer_is_refused_in_every_spelling(term):
    for N in (24, 48):
        for U0 in (0.0, 1e3):
            assert _verdict(_box, lambda z: U0 + np.tanh((z - 0.5) / 0.05), term, lambda q: 0 * q, N)[0] == "refused"
        assert _verdict(_box, lambda z: 1e10 + np.tanh((z - 0.5) / 0.05), term, lambda q: 0 * q, N)[0] != "silent"


@pytest.mark.parametrize("H", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("walls", [(0.0, 1.0), (0.0, 0.4, 1.0)])
def test_the_unit_of_length_changes_no_verdict(walls, H):
    N = 24 if len(walls) == 2 else (24, 24)
    for term in SECOND:
        for f, f2 in PROFILES.values():
            said, err = _verdict(_box, lambda z: 300 + f(z / H), term, f2, N, H, walls)
            assert said == "silent" and err < 1e-9, (term, said, err)
        assert _verdict(_box, lambda z: np.tanh((z / H - 0.5) / 0.05), term, lambda q: 0 * q, 24, H)[0] == "refused"


def _mapped(H, T0, dT, op, Nz):
    """S lap(u) - G op(c) u = f on a wavy layer of height H, u = sin(x/H) exp(z/H) (harmonic),
    c = T0 + dT z / H: dz(c) = dT / H, lap(c) = 0."""
    first = op == "dz(c)"
    m = cn.Model(cn.MappedBox(x=cn.periodic(2 * np.pi * H),
                              z=cn.between(bottom=lambda x: 0.05 * H * np.cos(x / H), top=H)),
                 name="thin", S=H ** 2, G=(H if first else H ** 2) / dT)
    m.scalar("u")
    m.given("c", lambda x, z: T0 + dT * z / H + 0 * x)

    def u(x, z):
        return np.sin(x / H) * np.exp(z / H)
    m.given("f", lambda x, z: -float(first) * u(x, z))
    m.equations(f"S*lap(u) - G*{op}*u = f")
    m.at("bottom", u=lambda x: u(x, 0.05 * H * np.cos(x / H)))
    m.at("top", u=lambda x: u(x, H))
    s = m.solve((20, Nz))
    return float(np.abs(s.grid("u") - u(s.coordinate("x"), s.coordinate("z"))).max())


@pytest.mark.parametrize("H", [1e-3, 1e-2, 1.0, 1e3])
@pytest.mark.parametrize("op", ["dz(c)", "lap(c)"])
def test_a_thin_mapped_layer_keeps_its_linear_profile(op, H):
    for T0, dT in ((0.0, 1.0), (300.0, 1.0), (300.0, 10.0)):
        for Nz in (24, 48):
            said, err = _verdict(_mapped, H, T0, dT, op, Nz)
            assert said == "silent" and err < 1e-9, (T0, dT, Nz, said, err)


@pytest.mark.parametrize("geo, wall, N", [(lambda: cn.Annulus(1.0, 2.0), "walls", (4, 24)),
                                          (lambda: cn.Disk(1.0), "wall", (4, 24))])
def test_curved_laplacian_of_a_parabola(geo, wall, N):
    """lap(U0 + r^2) is 4: accepted, with the solution of the same problem written with that constant."""
    def run(U0):
        m = cn.Model(geo(), name="curved")
        m.scalar("u")
        if U0 is None:
            m.given("c", lambda r: 4.0 + 0 * r)
        else:
            m.given("U", lambda r: U0 + r ** 2)
        m.given("f", lambda r: 1 + 0 * r)
        m.equations(f"lap(u) - {'c' if U0 is None else 'lap(U)'}*u = f")
        m.at(wall, u=0)
        return m.solve(N).grid("u")
    ref = run(None)
    for U0 in (0.0, 1.0, 300.0):
        said, u = _verdict(run, U0)
        assert said == "silent" and np.abs(u - ref).max() < 1e-9, (U0, said)


def test_measured_rounding_is_repeatable_relative_and_leaves_the_random_state(monkeypatch):
    x = np.linspace(-1, 1, 32)

    def evaluate(scale):
        def f(p):
            a = scale * (1e6 + x)
            return np.diff(a if p is None else p(a))
        return f
    def shared(*a, **k):
        raise AssertionError("the shared random generator is used")
    for name in ("seed", "uniform", "random", "rand", "random_sample", "normal"):
        monkeypatch.setattr(f"numpy.random.{name}", shared)
    one = measured_rounding(evaluate(1.0))
    assert np.array_equal(one, measured_rounding(evaluate(1.0)))
    assert np.allclose(measured_rounding(evaluate(2.0 ** 40)), 2.0 ** 40 * one, rtol=0, atol=0)
    assert np.finfo(float).eps * 1e6 < one.max() < 100 * np.finfo(float).eps * 1e6
    assert np.array_equal(Perturbation(0)(np.array([3.0])), [3.0])


def _flat(term, N, S=1.0, H=1.0, givens=None, **par):
    """S lap(u) - term = S / H^2 on a flat mapped layer of height H, u = 0 on the walls."""
    m = cn.Model(cn.MappedBox(x=cn.periodic(6.0 * H), z=cn.between(bottom=0.0, top=H)), name="flat", S=S, **par)
    m.scalar("u")
    for k, (g, rank) in givens.items():
        m.given(k, g, rank=rank)
    m.given("f", lambda x, z: 1 / H ** 2 + 0 * x * z)
    m.equations(f"S*lap(u) - {term} = S*f")
    m.at("walls", u=0)
    return m.solve((12, N)).grid("u")


def _layer(a=1.0, w=0.05):
    return lambda x, z: a * np.tanh((z - 0.5) / w) + 0 * x


@pytest.mark.parametrize("F", [1e-16, 1e-14, 1e-13, 1e-6, 1.0, 1e6, 1e12])
def test_a_factor_on_the_equation_changes_no_verdict(F):
    """A number in front of both terms: an unresolved layer is refused at every F (it was silent at 1e-14, the
    solution 0.2 off), dz(300 + z) accepted (it was refused from 1e6)."""
    for a, w in ((1.0, 0.05), (20.0, 0.02)):
        for N in (16, 24, 48):
            for op in ("dz(c)", "lap(c)", "c"):
                got = _verdict(_flat, f"F*{op}*u", N, S=F, givens={"c": (_layer(a, w), 0)}, F=F)[0]
                assert got == "refused", (op, a, N, got)
    for op in ("dz(c)", "lap(c)"):
        got = _verdict(_flat, f"F*{op}*u", 48, S=F, givens={"c": (lambda x, z: 300 + z + 0 * x, 0)}, F=F)[0]
        assert got == "silent", (op, got)


def test_a_field_equal_to_one_changes_no_verdict():
    for U0 in (1.0, 300.0):
        for term in ("lap(c)*u", "one*lap(c)*u", "one*dz(dz(c))*u", "one*dz(c)*u", "dz(one*c)*u"):
            g = {"c": (lambda x, z: U0 + z + 0 * x, 0)}
            if "one" in term:
                g["one"] = (lambda x, z: 1 + 0 * x * z, 0)
            assert _verdict(_flat, term, 24, givens=g)[0] == "silent", (U0, term)


def test_another_field_does_not_hide_an_unresolved_one():
    """W or d carries the layer; 1e-10 dz(big) = 1 stands beside it."""
    big = (lambda x, z: 1e10 * z + 0 * x, 0)
    W = (lambda x, z: np.stack(np.broadcast_arrays(_layer()(x, z), 0 * x * z)), 1)
    d = (_layer(), 0)
    for N in (24, 48):
        for term, g in (("W@grad(u)", {"W": W}), ("W@grad(1e-10*dz(big)*u)", {"W": W, "big": big}),
                        ("d*u", {"d": d}), ("(d + 1e-10*dz(big))*u", {"d": d, "big": big})):
            assert _verdict(_flat, term, N, givens=g)[0] == "refused", (N, term)


@pytest.mark.parametrize("N", [32, 48, 64])
@pytest.mark.parametrize("op", ["dz(U)", "dz(dz(U))", "lap(U)"])
def test_each_piece_of_a_compound_interval_is_judged(op, N):
    """The layer is in the first piece, the second one resolved: it was accepted silently from U0 = 1e8."""
    def run(U0):
        m = cn.Model(cn.Box(z=cn.walls(0, 0.4, 1)), name="pieces", kappa=1e-2)
        m.scalar("u")
        m.eigenvalue("s", growth="real")
        m.given(U=lambda z: U0 + 0.05 * np.where(z < 0.4, np.tanh((z - 0.2) / 0.01), 1.0))
        m.equations(f"s*u - {op}*u = kappa*lap(u)")
        m.at("walls", u=0)
        m.eigenvalues(N=(N, N))
    got = {}
    for U0 in (0.0, 1e4, 1e6, 1e8, 1e10):
        try:
            got[U0] = _verdict(run, U0)[0]
        except BoundaryConditionError:        # the interpolant of the layer jumps at the interface: refused too
            got[U0] = "refused"
    assert got[0.0] == got[1e4] == "refused" and "silent" not in got.values(), got


@pytest.mark.parametrize("geo, walls, N", [(lambda: cn.line(scale=1.0), None, 48),
                                           (lambda: cn.half_line(scale=1.0), "wall", 48),
                                           (lambda: cn.walls(0, 1), "walls", 24)])
def test_a_constant_up_to_a_few_ulps_is_silent(geo, walls, N):
    for f in (lambda z: np.cos(z) ** 2 + np.sin(z) ** 2, lambda z: (1 + z ** 2) * 3 / 7 / (1 + z ** 2)):
        for term in ("c*u",) + (("dz(c)*u", "lap(c)*u") if walls == "walls" else ()):
            m = cn.Model(cn.Box(z=geo()), name="ulps")
            m.scalar("u")
            m.given(c=f, f=lambda z: np.exp(-z ** 2))
            m.equations(f"lap(u) - u - {term} = f")
            if walls:
                m.at(walls, u=0)
            assert _verdict(m.solve, N)[0] == "silent", term


@pytest.mark.parametrize("U0", [0.0, 1e3])
def test_explain_states_an_accuracy_only_above_the_rounding(U0):
    """The accuracy line of explain() quotes the tail of 1 / (1.125 - z) (ratio 2 per coefficient, so about
    2^-30 at N = 32) with or without a cancelled constant, never the rounding of c - U0."""
    def text(c):
        m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="r", U0=U0)
        m.scalar("u")
        m.given("c", lambda z: U0 + c(z))
        m.given("f", lambda z: 1 + 0 * z)
        m.equations("lap(u) - (c - U0)*u = f")
        m.at("walls", u=0)
        return m.solve(32).explain()
    assert "accuracy floor" in text(lambda z: 1 / (1.125 - z))
    assert "accuracy floor" not in text(lambda z: z * (1 - z))
