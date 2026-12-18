"""Constants and coordinate-free data embedded in a larger layout (and its
siblings): the adjoint of the spherical embedding, refusals on Hermite / Laguerre axes, the
constant on every piece of a compound interval in the time-stepper, and the base-state note of a
linearization on curved geometry."""
import numpy as np
import pytest

import conatus as cn
import conatus.expert as C
from conatus.discretize.compiler import DiscretizationError
from conatus.discretize.sphere_eval import SphereSpace, embed_coeffs, embed_coeffs_T


def _space(kind):
    sc = C.SphericalCoordinates("phi", "theta", "r")
    br = (C.ShellBasis(sc["r"], 10, (0.5, 1.5), dealias=3 / 2) if kind == "shell"
          else C.BallBasis(sc["r"], 10, 1.0, dealias=3 / 2))
    D = C.Domain(sc, [C.RealFourier(sc["phi"], 8, (0, 2 * np.pi), dealias=3 / 2),
                      C.SphereBasis(sc["theta"], 6, dealias=3 / 2), br])
    return D, SphereSpace(D)


def _pair(a, b):
    """Real pairing of complex coefficient arrays (the one the adjoint sweeps use)."""
    return float(np.real(np.vdot(a, b)))


@pytest.mark.parametrize("kind", ["ball", "shell"])
def test_embed_coeffs_T_is_the_adjoint_of_embed_coeffs(kind):
    D, S = _space(kind)
    full = S.coeff_shape(D, 0)
    rng = np.random.default_rng(3)
    # coordinate-free data (a number) and, on the shell, data of the angles alone
    shapes = [(1, 1, 1)] + ([full[:2] + (1,)] if kind == "shell" else [])
    for cs in shapes:
        c = rng.standard_normal(cs) + 1j * rng.standard_normal(cs)
        w = rng.standard_normal(full) + 1j * rng.standard_normal(full)
        lhs = _pair(embed_coeffs(c, full, space=S), w)
        rhs = _pair(c, embed_coeffs_T(w, cs, space=S))
        assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), 1.0), (cs, lhs, rhs)
    # the embedding writes the radial coefficients of the constant, not 1 at index 0
    one = embed_coeffs(np.ones((1, 1, 1), dtype=complex), full, space=S)
    col = S.ops.const_col(S.N) if kind == "ball" else S.ops.const_col()
    assert np.allclose(one[0, 0, :], col, rtol=0, atol=1e-14)
    if kind == "ball":
        assert abs(one[0, 0, 0]) != pytest.approx(1.0)


@pytest.mark.parametrize("axis", ["line", "half_line"])
def test_constant_along_an_unbounded_axis_is_refused(axis):
    def model(eq):
        ax = cn.line(0, scale=1.0) if axis == "line" else cn.half_line(0, scale=1.0)
        m = cn.Model(cn.Box(x=ax), q=2.0)
        m.scalar("u")
        m.equations(eq)
        if axis == "half_line":
            m.at("bottom", u=0)
        return m
    for rhs in ("-1", "-q"):
        with pytest.raises(DiscretizationError, match="not representable"):
            model(f"dx(dx(u)) - u = {rhs}").solve(24)
    with pytest.raises(DiscretizationError, match="not representable"):
        model("dt(u) - dx(dx(u)) + u = 1 - u*u").simulate(N=24, scheme="SBDF1", dt=1e-3).run(steps=1)
    # decaying data stays accepted
    ax = cn.line(0, scale=1.0) if axis == "line" else cn.half_line(0, scale=1.0)
    m = cn.Model(cn.Box(x=ax))
    m.scalar("u")
    m.given(f=lambda x: np.exp(-x * x))
    m.equations("dx(dx(u)) - u = f")
    if axis == "half_line":
        m.at("bottom", u=0)
    m.solve(24)


@pytest.mark.parametrize("form", ["1", "q"])
def test_compound_interval_constant_source_in_the_time_stepper(form):
    # dt(u) = u'' + 1, u = 0 at the walls: steady state x (1 - x) / 2 (closed form); the constant
    # was written at the first coefficient only, i.e. in the first piece
    m = cn.Model(cn.Box(x=cn.walls(0, 0.3, 1)), q=1.0)
    m.scalar("u")
    m.equations(f"dt(u) - dx(dx(u)) = {form}")
    m.at("walls", u=0)
    sim = m.simulate(N=((12, 12),), scheme="SBDF2", dt=1e-2)
    sim.run(steps=300)
    x = np.asarray(sim.coordinate("x")).ravel()
    ex = x * (1 - x) / 2
    assert np.abs(np.asarray(sim.grid("u")).ravel() - ex).max() < 1e-9


def test_linearization_base_check_on_a_disk_is_named_not_implemented():
    m = cn.Model(cn.Disk(1.0))
    m.scalar("T")
    m.equations("dt(T) - lap(T) = 4 - T*T + T*T")
    m.at("wall", T=0)
    lin = m.linearize(about={"T": lambda phi, r: 1 - r ** 2 + 0 * phi})
    text = lin.explain((8, 16))
    assert "AttributeError" not in text
    assert "not implemented on curved and mapped geometries" in text
