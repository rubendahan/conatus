"""Reflection subspaces: the spectrum of each symmetry class equals the full spectrum restricted to
that class (health map 09/12, row "Slices, symmetry subspaces": untested on Cartesian
Chebyshev reflections).

Three benchmarks, each solved in the full space and in the two classes of a reflection about the
middle of the interval:
* -u'' = lam u on (-1, 1), u(+-1) = 0: lam_n = (n pi / 2)^2, cos modes (n odd) even, sin modes odd;
* Orr-Sommerfeld, plane Poiseuille (Re = 2000 and Orszag's Re = 1e4, alpha = 1): the TS mode
  c = 0.23752649 + 0.00373967i (Orszag 1971) in the class where v is even;
* Rayleigh-Benard onset, rigid walls (k = 3.1163, Ra = 1707.762 and 3000).
Checks, with oracles outside the subspace code:
1. the eigenvalues of the two classes together are the full eigenvalues (one-to-one assignment,
   scipy.optimize.linear_sum_assignment), in a window of well-resolved eigenvalues;
2. every full eigenvector in the window has the mirror parity, measured on the symmetric grid
   (g(-z) against +-g(z)), of the class whose eigenvalue it matches;
3. closed forms where they exist (Laplacian, Orszag's c).
"""
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from cases import ORSZAG_C, rb_onset_evp
from conatus.discretize import discretize
from conatus.ir import (EVEN, EVP, ODD, CartesianCoordinates, Chebyshev, Domain, Field, Parameter,
                        Reflection, SymmetrySubspace, diff, interp, lift)
from conatus.solvers import eigenvalues


def _pair(full, classes, window, rtol):
    """One-to-one assignment of the full eigenvalues in ``window`` to the class eigenvalues
    (all of them, any window); the class eigenvalues inside the window must be as many as the
    full ones. Returns [(full index, class label)]."""
    fv = full.values
    sel = np.flatnonzero(np.isfinite(fv) & window(fv))
    cand = [(lab, v) for lab, r in classes.items() for v in r.values if np.isfinite(v)]
    cv = np.array([v for _, v in cand])
    assert int(np.count_nonzero(window(cv))) == sel.size, (np.count_nonzero(window(cv)), sel.size)
    cost = np.abs(fv[sel][:, None] - cv[None, :])
    rows, cols = linear_sum_assignment(cost)
    d = cost[rows, cols] / np.maximum(1.0, np.abs(fv[sel][rows]))
    assert d.max() < rtol, (d.max(), fv[sel][rows][np.argmax(d)])
    return [(int(sel[i]), cand[j][0]) for i, j in zip(rows, cols, strict=True)]


def _parity(res, i, name, coord):
    """+1 / -1 from the grid values of eigenfunction i on the grid of ``coord`` (last axis,
    symmetric about the middle); None when the field is zero in this mode."""
    m = res.mode(i)
    g = np.asarray(m.grid(name))
    z = np.asarray(m.coordinate(coord)).ravel()
    assert np.allclose(z, -z[::-1], atol=1e-14)
    n = np.abs(g).max()
    if n == 0:
        return None
    gr = g[..., ::-1]
    if np.abs(gr - g).max() < 1e-7 * n:
        return 1
    if np.abs(gr + g).max() < 1e-7 * n:
        return -1
    return 0


# ------------------------------------------------------------------------------- Laplacian
def _laplace(N, parity):
    cs = CartesianCoordinates("y")
    y = cs["y"]
    b = Chebyshev(y, N, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    u = Field("u", D)
    t1, t2 = Field("t1", D.without(y)), Field("t2", D.without(y))
    lam = Parameter("lam")
    G = None
    if parity:
        p = EVEN if parity > 0 else ODD
        # lift(t, -k) multiplies t by P_{N-k}, of parity (-1)^(N-k): t has the parity making the
        # product that of u (N even here)
        G = SymmetrySubspace(Reflection(y, about=0), u=p, t1=-p, t2=p)
    pb = EVP([u, t1, t2], eigenvalue=lam, symmetry=G)
    pb.add_equation((lam * u + diff(diff(u, y), y) + lift(t1, b, -1) + lift(t2, b, -2), 0))
    pb.add_equation((interp(u, y, "left"), 0))
    pb.add_equation((interp(u, y, "right"), 0))
    return discretize(pb)


def test_laplacian_classes():
    N = 48
    full = eigenvalues(_laplace(N, 0), spurious="none")
    cls = {p: eigenvalues(_laplace(N, p), spurious="none") for p in (+1, -1)}
    exact = (np.arange(1, 21) * np.pi / 2) ** 2               # well resolved at N = 48
    win = lambda v: np.abs(v) < exact[-1] + 1.0               # noqa: E731
    pairs = _pair(full, cls, win, 1e-10)
    assert len(pairs) == 20
    for n, lam in enumerate(exact, start=1):
        p = 1 if n % 2 else -1                                # cos (n odd) even, sin odd
        assert np.abs(cls[p].values - lam).min() < 1e-9 * lam      # N = 48: 2e-10 at n = 20
        assert np.abs(cls[-p].values - lam).min() > 1e-3 * lam
    for i, lab in pairs:
        assert _parity(full, i, "u", "y") == lab


# ------------------------------------------------------------------------------- Orr-Sommerfeld
def _os(N, Re, alpha, parity):
    cs = CartesianCoordinates("y")
    y = cs["y"]
    b = Chebyshev(y, N, (-1, 1), dealias=1)
    D = Domain(cs, [b])
    v, U, Upp = Field("v", D), Field("U", D), Field("Upp", D)
    taus = [Field(f"tau{i}", D.without(y)) for i in range(1, 5)]
    c = Parameter("c", dtype=complex)
    ia = 1j * alpha

    def L2(f):
        return diff(diff(f, y), y) - alpha ** 2 * f

    G = None
    if parity:
        p = EVEN if parity > 0 else ODD
        G = SymmetrySubspace(Reflection(y, about=0), v=p, U=EVEN, Upp=EVEN,
                             tau1=-p, tau2=p, tau3=-p, tau4=p)
    lhs = ((1 / (ia * Re)) * L2(L2(v)) - U * L2(v) + Upp * v + c * L2(v)
           + sum(lift(t, b, -(i + 1)) for i, t in enumerate(taus)))
    pb = EVP([v] + taus, eigenvalue=c, name="Orr-Sommerfeld", symmetry=G)
    pb.add_equation((lhs, 0))
    for side in ("left", "right"):
        pb.add_equation((interp(v, y, side), 0))
        pb.add_equation((interp(diff(v, y), y, side), 0))
    return discretize(pb, ncc={U: lambda Y: 1 - Y ** 2, Upp: lambda Y: -2 + 0 * Y})


@pytest.mark.parametrize("Re", [2000.0, 1e4])
def test_orr_sommerfeld_classes(Re):
    N = 80
    full = eigenvalues(_os(N, Re, 1.0, 0), spurious="none")
    cls = {p: eigenvalues(_os(N, Re, 1.0, p), spurious="none") for p in (+1, -1)}
    # physical modes (|c| < 1.2; tau and spurious modes have |c| ~ 1e3); the branch crossing near
    # c = 2/3 is sensitive at Re = 1e4 (non-normal), hence the window Im c > -0.6
    win = lambda v: (np.abs(v) < 1.2) & (v.imag > -0.6)       # noqa: E731
    pairs = _pair(full, cls, win, 1e-7)
    assert len(pairs) >= 20
    for i, lab in pairs:
        assert _parity(full, i, "v", "y") == lab
    if Re == 1e4:
        ts = cls[+1].values[np.nanargmax(np.where(np.abs(cls[+1].values) < 2,
                                                  cls[+1].values.imag, -np.inf))]
        assert abs(ts - ORSZAG_C) < 1e-8
        assert np.all(cls[-1].values[np.abs(cls[-1].values) < 2].imag < 0)


# ------------------------------------------------------------------------------- Rayleigh-Benard
@pytest.mark.parametrize("Ra", [1707.762, 3000.0])
def test_rayleigh_benard_classes(Ra):
    k = 3.1163
    out = {}
    for lab, sym in ((0, False), (+1, True)):
        evp, T0 = rb_onset_evp(k, 24, symmetric=sym)
        plan = discretize(evp, ncc={T0: lambda X, Z: -Z}, params={"Ra": Ra})
        g = next(g for g in plan.groups if g[0].k > 0)
        out[lab] = eigenvalues(plan, g, spurious="none")
    # the complementary class: every parity flipped except the base state's
    from cases import boussinesq
    from conatus.ir import expr as E
    from conatus.linearize import linearize
    ivp, f = boussinesq(k, 24)
    s = Parameter("s", dtype=complex)
    G = SymmetrySubspace(Reflection(f["z"], about=0), du=EVEN, dT=ODD, dp=EVEN, dtp=EVEN,
                         dtT1=EVEN, dtT2=ODD, dtu1=ODD, dtu2=EVEN, T0=ODD)
    other = linearize(ivp, around={f["u"]: E.Zero((f["cs"],)), f["T"]: f["T0"]}, eigenvalue=s,
                      symmetry=G)
    plan = discretize(other, ncc={f["T0"]: lambda X, Z: -Z}, params={"Ra": Ra})
    g = next(g for g in plan.groups if g[0].k > 0)
    out[-1] = eigenvalues(plan, g, spurious="none")
    win = lambda v: v.real > -400                             # noqa: E731
    pairs = _pair(out[0], {+1: out[+1], -1: out[-1]}, win, 1e-9)
    assert len(pairs) >= 10
    for i, lab in pairs:
        par = _parity(out[0], i, "dT", "z")
        assert par in (lab, None), (out[0].values[i], par, lab)
    lead = out[0].values[np.nanargmax(np.where(np.isfinite(out[0].values), out[0].values.real,
                                               -np.inf))]
    assert any(i == int(np.flatnonzero(out[0].values == lead)[0]) and lab == +1 for i, lab in pairs)
