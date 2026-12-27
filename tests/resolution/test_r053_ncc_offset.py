"""Non-constant coefficients U0 + f under a large constant U0 (0.5.3; review r051r2 R4 and the review of
the Taylor-Couette component rule).

Contract, on every geometry: a profile f that N does not resolve is refused at U0 = 0, and at any other
U0 it is refused too, or accepted with a warning when the rounding of U0 hides its tail: never accepted
silently (before: from U0 = 1e2 on the pipe, 1e6 on the disk, annulus, ball and shell, 1e8 in a box).
A resolved f is never refused; it is warned only when the rounding of U0 measurably exceeds the
accepted tail.

Oracles independent of Conatus: a Bessel-Galerkin spectrum (SciPy Bessel functions and zeros,
Gauss-Legendre quadrature) of the disk and pipe advection-diffusion problems, shifted by -i U0; the
closed-form shift for the verdict itself (a constant changes no eigenfunction)."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.special as sc

import conatus as cn
import conatus.expert as X
from conatus.discretize import discretize
from conatus.discretize import ultraspherical as us
from conatus.errors import DiscretizationError, UnderResolvedWarning
from conatus.tolerances import OFFSET_ROUNDING, RADIAL_MEAN_ROUNDING

EPS = np.finfo(float).eps
KAPPA = 1e-2
OFFSETS = (0.0, 1e2, 1e4, 1e6, 1e8, 1e10, 1e11)      # at 1e12 a variation of 1 is a constant (1e-12)


def _stack(*c):
    return np.stack(np.broadcast_arrays(*c))


def _legendre(f, N):
    """u'' - U u = 1 on [1, 2] with Legendre polynomials (expert layer)."""
    cs = X.CartesianCoordinates("x")
    x = cs["x"]
    b = X.Legendre(x, N, (1, 2), dealias=1)
    D = X.Domain(cs, [b])
    u, t1, t2 = X.Field("u", D), X.Field("t1", D.without(x)), X.Field("t2", D.without(x))
    U = X.Field("U", D)
    pb = X.LBVP([u, t1, t2])
    pb.add_equation((X.diff(X.diff(u, x), x) - U * u + X.lift(t1, b, -1) + X.lift(t2, b, -2), 1))
    pb.add_equation((X.interp(u, x, "left"), 0))
    pb.add_equation((X.interp(u, x, "right"), 0))
    discretize(pb, ncc={U: f}).matrices()


def _native(geo, wall, kw, U=None, W=None, op="U"):
    m = cn.Model(geo, name="offset", kappa=KAPPA)
    m.scalar("u")
    m.eigenvalue("s", growth="real")
    if W is not None:
        m.given("W", W, rank=1)
        m.equations("s*u + W@grad(u) = kappa*lap(u)")
    else:
        m.given(U=U)
        m.equations(f"s*u + 1j*{op}*u = kappa*lap(u)")
    m.at(wall, u=0)
    return m.eigenvalues(**kw)


def _run(geom, f, N):
    """Eigenvalues of s u + i U u = kappa lap(u), or s u + W . grad(u) = kappa lap(u), with the
    coefficient f(r) in the component that ``geom`` names."""
    if geom == "legendre":
        return _legendre(f, N)
    if geom == "box":
        return _native(cn.Box(z=cn.walls(1, 2)), "walls", dict(N=N), U=lambda z: f(z))
    if geom == "compound":
        return _native(cn.Box(z=cn.walls(1, 1.4, 2)), "walls", dict(N=(N, N)), U=lambda z: f(z))
    if geom == "annulus":
        return _native(cn.Annulus(1.0, 2.0), "walls", dict(N=(4, N), m=0), U=lambda r: f(r))
    if geom == "annulus e_phi":
        return _native(cn.Annulus(1.0, 2.0), "walls", dict(N=(4, N), m=1),
                       W=lambda phi, r: _stack(f(r) + 0 * phi, 0 * (r + phi)))
    if geom == "disk":
        return _native(cn.Disk(1.0), "wall", dict(N=(4, N), m=0), U=lambda r: f(r))
    if geom == "disk rotation":
        return _native(cn.Disk(1.0), "wall", dict(N=(4, N), m=1),
                       W=lambda phi, r: _stack(r * f(r) + 0 * phi, 0 * (r + phi)))
    if geom == "pipe e_z":
        return _native(cn.Pipe(1.0, 2 * np.pi), "wall", dict(N=(8, N, 4), m=1, kz=1.0),
                       W=lambda phi, r, z: _stack(0 * (phi + r + z), 0 * (phi + r + z), f(r) + 0 * (phi + z)))
    if geom == "ball":
        return _native(cn.Ball(1.0), "wall", dict(N=(8, 6, N), m=0, ell=0), U=lambda r: f(r))
    if geom == "shell":
        return _native(cn.Shell(1.0, 2.0), "walls", dict(N=(4, 6, N), m=0),
                       U=lambda phi, theta, r: f(r) * 0.5 * (3 * np.cos(theta) ** 2 - 1) + 0 * phi)
    raise ValueError(geom)


def _outcome(geom, f, N):
    """'refused', 'warned' or 'silent'."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            _run(geom, f, N)
        except DiscretizationError as e:
            assert "not resolved" in str(e), e
            return "refused"
    said = any(issubclass(x.category, UnderResolvedWarning) and "cannot be judged" in str(x.message) for x in w)
    return "warned" if said else "silent"


FULL = ("disk", "disk rotation", "pipe e_z", "ball")
GEOMETRIES = ("box", "compound", "legendre", "annulus", "annulus e_phi", "shell") + FULL


@pytest.mark.parametrize("N", [24, 48])
@pytest.mark.parametrize("geom", GEOMETRIES)
def test_unresolved_layer_is_never_accepted_silently(geom, N):
    rc = 0.5 if geom in FULL else 1.6
    got = {U0: _outcome(geom, lambda r: U0 + np.tanh((r - rc) / 0.05), N) for U0 in OFFSETS}
    assert got[0.0] == "refused"
    assert "silent" not in got.values(), got
    # the rounding of 1e8 is about 1e-7 at most, the layer's tail 1e-4 or more: refused
    assert all(got[U0] == "refused" for U0 in OFFSETS if U0 <= 1e8), got


@pytest.mark.parametrize("N", [24, 96])
@pytest.mark.parametrize("geom", GEOMETRIES)
def test_resolved_profile_is_never_refused(geom, N):
    """Control: U0 + exp(-r^2) is resolved at N = 24; silent up to U0 = 1e4 (rounding below 1e-9),
    accepted at every U0."""
    if geom == "shell" and N > 24:
        pytest.skip("cost")
    got = {U0: _outcome(geom, lambda r: U0 + np.exp(-r ** 2), N) for U0 in OFFSETS}
    assert "refused" not in got.values(), got
    assert all(got[U0] == "silent" for U0 in OFFSETS if U0 <= 1e4), got


def _bessel(m, kz, M=80, Q=900):
    """Spectrum of s u = kappa lap(u) - i f(r) u, u = J_m(j r) e^{i m phi + i kz z}, u(1) = 0,
    f = tanh((r - 1/2) / 0.05): Galerkin on the first M Bessel functions."""
    j = sc.jn_zeros(m, M)
    x, w = np.polynomial.legendre.leggauss(Q)
    r, w = (x + 1) / 2, w * (x + 1) / 4
    B = sc.jv(m, np.outer(r, j)) * np.sqrt(2) / np.abs(sc.jv(m + 1, j))
    A = -KAPPA * np.diag(j ** 2 + kz ** 2) - 1j * (B.T @ (B * (w * np.tanh((r - 0.5) / 0.05))[:, None]))
    s = sla.eigvals(A)
    return s[np.argsort(-s.real)]


@pytest.mark.parametrize("geom, m, kz", [("disk", 0, 0.0), ("pipe e_z", 1, 1.0)])
def test_layer_under_a_constant_refused_warned_or_right(geom, m, kz):
    """The four least stable eigenvalues against the Bessel-Galerkin spectrum shifted by -i U0, N = 24 and 160 (resolved)."""
    ref = _bessel(m, kz)[:4]
    assert np.abs(ref - _bessel(m, kz, 110, 1200)[:4]).max() < 1e-6
    for N in (24, 160):
        for U0 in (0.0, 1e2, 1e4, 1e6, 1e8):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    s = np.asarray(_run(geom, lambda r: U0 + np.tanh((r - 0.5) / 0.05), N).values) + 1j * U0
                except DiscretizationError:
                    assert N == 24
                    continue
            assert N == 160
            s = s[np.argsort(-s.real)][:4]
            err = max(np.abs(ref - v).min() for v in s)
            assert err < 1e-6 + 1e3 * EPS * U0 or any("cannot be judged" in str(x.message) for x in w), (U0, err)


@pytest.mark.parametrize("U0", (0.0, 1e4, 1e8, 1e12))
def test_second_derivative_of_a_layer_under_a_constant(U0):
    """U'' as the coefficient, U = U0 + tanh(x / 0.05) at N = 48: the exemption of rounding-level derivatives
    (U'' of a linear U) took the data for exact because their tail was divided by U0."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            _second_derivative(lambda x: U0 + np.tanh(x / 0.05), 48)
            refused = False
        except DiscretizationError:
            refused = True
    assert refused or any("cannot be judged" in str(x.message) for x in w)
    assert refused or U0 >= 1e8


@pytest.mark.parametrize("U0", (0.0, 1.0, 1e3))
def test_second_derivative_of_a_linear_profile_stays_silent(U0):
    """Control: U'' of U0 + x is zero to rounding: accepted without a warning, said by explain()."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnderResolvedWarning)
        plan = _second_derivative(lambda x: U0 + x, 16)
    assert "rounding level of its computation" in plan.explain()


def _second_derivative(f, N):
    cs = X.CartesianCoordinates("x")
    x = cs["x"]
    b = X.Chebyshev(x, N, (-1, 1), dealias=1)
    D = X.Domain(cs, [b])
    u, t1, t2 = X.Field("u", D), X.Field("t1", D.without(x)), X.Field("t2", D.without(x))
    U = X.Field("U", D)
    pb = X.LBVP([u, t1, t2])
    pb.add_equation((X.diff(X.diff(u, x), x) - X.diff(X.diff(U, x), x) * u + X.lift(t1, b, -1)
                     + X.lift(t2, b, -2), 1))
    pb.add_equation((X.interp(u, x, "left"), 0))
    pb.add_equation((X.interp(u, x, "right"), 0))
    plan = discretize(pb, ncc={U: f})
    plan.matrices()
    return plan


@pytest.mark.parametrize("factor", (OFFSET_ROUNDING, RADIAL_MEAN_ROUNDING))
def test_three_outcomes_of_the_rule(factor):
    """Unit: mean C, variation 1, tail t. Refused above factor eps C, warned within it, silent below
    the accepted 1e-8; the report of the warned one says it and still states the tail."""
    C = 1e10
    level = factor * EPS * C

    def run(t):
        a = np.array([C, 1.0, 0.1, t, t, t])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _, rep = us._ncc_coeffs(a, "U", None, mean_rounding=factor)
        return rep, [x for x in w if "cannot be judged" in str(x.message)]
    with pytest.raises(DiscretizationError, match="not resolved"):
        run(2 * level)
    rep, w = run(level / 2)
    assert len(w) == 1 and rep.hidden and not rep.resolved
    assert "cannot be judged" in rep.explain() and rep.floor_tails() == [(rep.tail, "U")]
    rep, w = run(5e-9)
    assert not w and rep.resolved and not rep.hidden


def test_variation_below_the_constant_floor_is_said():
    """A variation below 1e-12 of the constant is a constant to rounding: not warned, said."""
    _, rep = us._ncc_coeffs(np.array([1e13, 1.0, 0.1, 0.1, 0.1, 0.1]), "U", None)
    assert rep.constant and "not judged" in rep.explain()
    _, rep = us._ncc_coeffs(np.array([3.0, 0.0, 0.0, 0.0, 0.0]), "U", None)
    assert not rep.constant
