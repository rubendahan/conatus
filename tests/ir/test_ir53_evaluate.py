"""Lot ir53: the reference evaluator's refusals.

- a power that leaves the reals or overflows (z**0.5 on z < 0, z**-1 at z = 0) returned NaN or inf
  with a RuntimeWarning only, and a native LBVP with such a right-hand side was solved into NaN:
  refused as the pointwise functions are. Oracle: NumPy on the same values, closed forms.
- an expression evaluated on a domain without one of its coordinates raised a bare AttributeError:
  a typed refusal. Oracle: closed-form integral on the default domain.
- an integer or Fraction parameter under a power (P**2 * f, expert layer): a Fraction or an int of
  2**63 or more crashed in the finiteness check (bare TypeError), and an int of 10**10 wrapped
  around in int64 (92 % off, silent, older than the lot). The base is taken as float first.
  Oracle: the same problem with float(P).
- the native gauge with the integral of a given field on the right (the hunt's crash) is a typed
  refusal with a fix on this base already: pinned.
"""
import warnings
from fractions import Fraction

import numpy as np
import pytest

import conatus as cn
from conatus.errors import EquationError, OptionError
from conatus.discretize import discretize
from conatus.expert import CartesianCoordinates, Chebyshev, Domain, Field, RealFourier, integ
from conatus.ir import LBVP, Parameter, interp, lap, lift
from conatus.reference.evaluate import ReferenceEvaluator, evaluate


@pytest.fixture
def line():
    cs = CartesianCoordinates("z")
    zc = cs["z"]
    D = Domain(cs, [Chebyshev(zc, 16, (-1, 1), dealias=1)])
    b = Field("b", D)
    ev = ReferenceEvaluator(D)
    return b, ev, np.broadcast_to(ev.grid(zc), ev.shape_of(b)).copy()


@pytest.mark.parametrize("exponent, shift", [(0.5, 0.0), (-1, None), (1.5, 0.0), (-0.5, 0.0)])
def test_power_leaving_the_reals_is_refused(line, exponent, shift):
    b, ev, z = line
    data = np.where(np.abs(z) < 0.1, 0.0, z) if shift is None else z + shift
    with pytest.raises(OptionError, match="non-finite values"):
        ev.evaluate(b ** exponent, {b: data}, {})


def test_power_controls_equal_numpy(line):
    b, ev, z = line
    for exponent in (0.5, -1, 3, -2.5):
        data = 1.5 + z
        got = np.asarray(ev.evaluate(b ** exponent, {b: data}, {}))
        assert np.allclose(got, data ** exponent, rtol=1e-15, atol=0), exponent
    # a power of an odd integer of negative data is real: not refused
    assert np.allclose(np.asarray(ev.evaluate(b ** 3, {b: z}, {})), z ** 3, rtol=1e-15, atol=0)


def _lbvp(g):
    m = cn.Model(cn.Box(z=cn.walls(-1, 1)))
    m.scalar("u")
    m.given(g=g)
    m.equations("dz(dz(u)) = g**0.5")
    m.at("walls", u=0)
    return m.solve(N=16)


def test_native_lbvp_power_of_negative_data_refused():
    """0.5.1: the solution came out NaN with a RuntimeWarning only."""
    with pytest.raises(OptionError, match="non-finite values"):
        _lbvp(lambda z: z)


def test_native_lbvp_power_control():
    """g = (1 + z)^2: u'' = 1 + z, u(-1) = u(1) = 0, u = z^3/6 + z^2/2 - z/6 - 1/2."""
    s = _lbvp(lambda z: (1 + z) ** 2)
    z = np.ravel(s.coordinate("z"))
    assert np.max(np.abs(np.ravel(s.grid("u")) - (z ** 3 / 6 + z ** 2 / 2 - z / 6 - 0.5))) < 1e-13


def test_domain_without_a_coordinate_is_a_typed_refusal():
    cs = CartesianCoordinates("x", "z")
    x, z = cs.coords
    bx = RealFourier(x, 8, (0, 2 * np.pi), dealias=1)
    D = Domain(cs, [bx, Chebyshev(z, 8, (0, 1), dealias=1)])
    b = Field("b", D)
    ev = ReferenceEvaluator(D)
    data = np.broadcast_to(1 + ev.grid(z), ev.shape_of(b)).copy()
    got = np.asarray(evaluate(integ(b, (x, z)), {b: data}))
    assert float(np.ravel(got)[0]) == pytest.approx(2 * np.pi * 1.5, rel=1e-13)
    with pytest.raises(EquationError, match="no basis along z"):
        evaluate(integ(b, (x, z)), {b: data}, domain=Domain(cs, [bx]))


@pytest.mark.parametrize("gauge", ["integ(psi) - integ(cc*one) = 0", "integ(psi) = integ(cc*one)"])
def test_native_gauge_with_integral_of_data_typed(gauge):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), cc=0.7)
    m.scalar("psi")
    m.given(f=lambda x, y: -5 * np.sin(x) * np.cos(2 * y), one=lambda x, y: 1 + 0 * x)
    with pytest.raises(EquationError) as e:            # refused where the equations are declared
        m.equations("lap(psi) = f", gauge)
    assert "fix:" in str(e.value)


def test_native_gauge_control():
    """integ(psi) = 4 pi^2 cc fixes the mean of psi to cc (closed form psi = sin x cos 2y + cc)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.periodic(2 * np.pi)), cc=0.7)
    m.scalar("psi")
    m.given(f=lambda x, y: -5 * np.sin(x) * np.cos(2 * y))
    m.equations("lap(psi) = f", "integ(psi) = 4*pi**2*cc")
    s = m.solve(N=(16, 16))
    X, Y = np.meshgrid(np.ravel(s.coordinate("x")), np.ravel(s.coordinate("y")), indexing="ij")
    assert np.max(np.abs(s.grid("psi") - (np.sin(X) * np.cos(2 * Y) + 0.7))) < 1e-13


# ---- integer and Fraction parameters under a power ----------------------------------------------

EXACT_P = [Fraction(1, 3), 10 ** 10, 10 ** 20]


@pytest.mark.parametrize("pv", EXACT_P, ids=["fraction", "int1e10", "int1e20"])
def test_reference_power_of_an_exact_parameter_equals_float(line, pv):
    b, ev, z = line
    P = Parameter("P")
    data = 1.5 + z
    got = np.asarray(ev.evaluate(P ** 2 * b, {b: data}, {"P": pv}))
    ref = np.asarray(ev.evaluate(P ** 2 * b, {b: data}, {"P": float(pv)}))
    assert np.allclose(got, ref, rtol=1e-15, atol=0), (pv, got[:2], ref[:2])
    assert np.allclose(ref, float(pv) ** 2 * data, rtol=1e-15, atol=0)


def _expert_lbvp(pv, how):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    bx = Chebyshev(x, 16, (-1, 1), dealias=1)
    D = Domain(cs, [bx])
    u, f = Field("u", D), Field("f", D)
    t1, t2 = Field("tau1", D.without(x)), Field("tau2", D.without(x))
    P = Parameter("P", pv if how == "value" else None)
    pb = LBVP([u, t1, t2])
    pb.add_equation((lap(u) + lift(t1, bx, -1) + lift(t2, bx, -2), P ** 2 * f))
    pb.add_equation((interp(u, x, "left"), 0))
    pb.add_equation((interp(u, x, "right"), 0))
    plan = discretize(pb, params=None if how == "value" else {"P": pv})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got = np.asarray(plan.solve({f: lambda X: 1 + 0 * X}).grid("u"))
    return got, np.ravel(ReferenceEvaluator(D).grid(x))


@pytest.mark.parametrize("how", ["value", "params"])
@pytest.mark.parametrize("pv", EXACT_P, ids=["fraction", "int1e10", "int1e20"])
def test_expert_lbvp_exact_parameter_equals_float(pv, how):
    """u'' = P**2 on (-1, 1), u(+-1) = 0: u = P**2 (x**2 - 1) / 2 at the grid points."""
    (got, X), (ref, _) = _expert_lbvp(pv, how), _expert_lbvp(float(pv), how)
    p2 = float(pv) ** 2
    assert np.allclose(got, ref, rtol=1e-12, atol=0), (pv, how)
    assert np.max(np.abs(np.ravel(ref) - p2 * (X ** 2 - 1) / 2)) <= 1e-12 * p2
