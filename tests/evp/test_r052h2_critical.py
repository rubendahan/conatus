"""Lot r052h2 (0.5.2): review r052h_adv 3a, 3b. critical() calls a root multiple only when the growth
is flat there, and its stated accuracy is never below the requested tolerance.

Oracles: the roots of polynomial growth rates g(r) (simple root 1.1 of 0.01 - (r - 1)^2, triple
root 1 of (r - 1)^3 written expanded), and the Orr-Sommerfeld critical Reynolds number 5772.22
(a simple root)."""
import warnings

import numpy as np

import conatus as cn
from conatus.errors import CorrectnessWarning
from conatus.expert import (EVP, CartesianCoordinates, ComplexFourier, Domain, Field, Parameter,
                            ParametricEVP, critical, diff)


def _toy(g):
    cs = CartesianCoordinates("x")
    x = cs["x"]
    D = Domain(cs, [ComplexFourier(x, 4, (0, 2 * np.pi), dealias=1)])
    u, r, s = Field("u", D), Parameter("r", 1.0), Parameter("s", dtype=complex)
    pb = EVP([u], eigenvalue=s, name="toy")
    pb.add_equation((s * u - g(r) * u - diff(diff(u, x), x), 0))
    return ParametricEVP(pb, [r])


def test_simple_root_below_rounding_is_not_called_multiple():
    """3a: Orr-Sommerfeld N = 64, xtol = 1e-15 (below rounding): the warning said 'a multiple
    root' for the simple root Re_c = 5772.22 (slope 1.65e-6). It now says the root is simple and
    the request is below the rounding; the accuracy stated covers the requested tolerance."""
    m = cn.problems.native.orr_sommerfeld(Re=6000.0, alpha=1.02056, flow="poiseuille")
    P = m.parametric(N=64, over=("Re", "alpha"))
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        cp = critical(P, "Re", bracket=(5000, 7000), xtol=1e-15, values={"alpha": 1.02056})
    assert abs(cp.value - 5772.2218) < 1e-3
    msgs = [str(w.message) for w in W if issubclass(w.category, CorrectnessWarning)
            and "achieved accuracy" in str(w.message)]
    assert msgs
    assert "multiple root" not in msgs[0] and "simple" in msgs[0], msgs[0]
    assert cp.accuracy >= 1e-15 * abs(cp.value)


def test_accuracy_never_below_the_requested_tolerance():
    """3b: xtol = 1e-14 (requested 5.8e-11) gave accuracy 5.9e-12 while three brackets spread by
    3.5e-11; the field comment promised at least the requested tolerance. Toy simple root and
    Orr-Sommerfeld: accuracy >= xtol |p| + atol."""
    P = _toy(lambda r: 0.01 - (r * r - 2 * r + 1))
    cp = critical(P, "r", bracket=(0.95, 3.0), xtol=1e-9)
    assert not cp.accuracy_note and cp.accuracy >= 1e-9 * abs(cp.value)
    m = cn.problems.native.orr_sommerfeld(Re=6000.0, alpha=1.02056, flow="poiseuille")
    P = m.parametric(N=64, over=("Re", "alpha"))
    vals = []
    for br in ((5000, 7000), (5700, 5850), (5772.0, 5772.5)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cp = critical(P, "Re", bracket=br, xtol=1e-14, values={"alpha": 1.02056})
        assert cp.accuracy >= 1e-14 * abs(cp.value)
        vals.append((cp.value, cp.accuracy))
    spread = max(v for v, _ in vals) - min(v for v, _ in vals)
    assert spread <= max(a for _, a in vals) + sorted(a for _, a in vals)[-2]


def test_triple_root_is_still_called_multiple():
    """Control: (r - 1)^3 written expanded keeps the multiple-root sentence."""
    P = _toy(lambda r: r ** 3 - 3 * r * r + 3 * r - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cp = critical(P, "r", bracket=(0.3, 1.9), xtol=1e-9)
    assert "multiple root" in cp.accuracy_note
    assert cp.accuracy >= abs(cp.value - 1.0)
