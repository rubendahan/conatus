"""Lot (0.5.1): GP1, GP4, GP5 of the external review of 0.5.0 and their class.

GP1: equivalent formulations of the auxiliary and constraint rows (permutations, invertible row
combinations, row and auxiliary scalings) give the same Floquet spectrum; oracle: the analytic
multipliers, and the admissible subspace from SciPy's null space of the whole row block.
GP4: secant on clusters and multiplicities up to 65 never certifies a wrong exponent (underflow of
the scaled determinant, stalled iterate); oracle: the given rates.
GP5: argument-principle counts with many interior roots are right or refused, never wrong, and
never above the degree; oracle: the given roots.
"""
import warnings

import numpy as np
import pytest
import scipy.linalg as sla

import conatus as cn
from conatus._constraints import eliminate_other_columns, rank_against
from conatus.errors import ConvergenceError, ResolutionWarning
from conatus.floquet import CertifiedRoot, secant_root
from conatus.floquet.hill_general import hill_from_blocks
from conatus.floquet.roots import adaptive_winding, determinant_secant

E = np.e


# ----------------------------------------------------------------------------------- GP1
def _floquet(aux_rows, extra=()):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), w=2 * np.pi)
    for name in ("a", "b", "u", "v", "p", "q"):
        m.scalar(name)
    m.equations("dt(a)=-w*b", "dt(b)=w*a", *extra, *aux_rows)
    lin = m.linearize(about={"a": lambda z, t: np.cos(2 * np.pi * t) + 0 * z,
                             "b": lambda z, t: np.sin(2 * np.pi * t) + 0 * z,
                             "u": 0, "v": 0, "p": 0, "q": 0}, period=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = lin.floquet(4, k=0.0, fields=("a", "b", "u", "v"), method="monodromy", steps=400,
                         scheme="RK443", n_modes=4)
    return np.sort(np.abs(fl.multipliers))[::-1]


FREE = ("dt(u)=(1+a)*u", "dt(v)=(-1+b)*v")
# every pair solves p and q for any (u, v): no state constraint (exact multipliers e, 1, 1, 1/e)
AUX_EQUIVALENT = [
    ("u+p=0", "2*u+q=0"),
    ("u+p+q=0", "2*u+q=0"),                      # GP1: lost the multiplier e in 0.5.0
    ("2*u+q=0", "u+p+q=0"),                      # permutation
    ("1e-9*u+1e-9*p+1e-9*q=0", "2e9*u+1e9*q=0"),  # row scalings
    ("3*u+p+2*q=0", "u+p+q=0"),                  # invertible combination of the GP1 rows
    ("u+1e8*p+q=0", "2*u+1e-6*q=0"),             # scaled auxiliary unknowns
    ("u+p+q=0", "u+p+q+1e-3*p=0"),               # nearly dependent auxiliary columns
]


@pytest.mark.parametrize("rows", AUX_EQUIVALENT)
def test_equivalent_auxiliary_rows_keep_the_whole_floquet_spectrum(rows):
    got = _floquet(rows, FREE)
    assert got.size == 4, got
    assert np.allclose(got, [E, 1.0, 1.0, 1 / E], rtol=1e-5), got


# a genuine constraint u = v (multiplier p in the dynamics): admissible multipliers e, 1, 1
CONSTRAINED = ("dt(u)=(1+a)*u+b*(u-v)+p", "dt(v)=(1+a)*v-p")
CONSTRAINT_EQUIVALENT = [
    ("u-v=0", "q=0"),
    ("u-v+q=0", "q=0"),                          # constraint through a combination of rows
    ("q=0", "1e-9*u-1e-9*v+1e-9*q=0"),           # permuted and scaled
    ("u-v+q=0", "2*u-2*v+3*q=0"),                # invertible combination
]


@pytest.mark.parametrize("rows", CONSTRAINT_EQUIVALENT)
def test_equivalent_constraint_rows_keep_the_constraint(rows):
    got = _floquet(rows, CONSTRAINED)
    assert got.size == 3, got
    assert np.allclose(got, [E, 1.0, 1.0], rtol=1e-5), got


def _admissible(Cs, Co, tol=1e-10):
    K, ref, _ = eliminate_other_columns(Cs, Co, tol)
    if K.shape[0] == 0:
        return np.eye(Cs.shape[1])
    _, s, Vh = np.linalg.svd(K, full_matrices=True)
    return Vh[rank_against(s, ref, tol):].conj().T


def _oracle(Cs, Co):
    """Projection on the state coordinates of the null space of [Cs, Co] (SciPy), orthonormal."""
    N = sla.null_space(np.hstack([Cs, Co]))
    return sla.orth(N[:Cs.shape[1]]) if N.size else np.zeros((Cs.shape[1], 0))


def _same_span(A, B):
    if A.shape[1] != B.shape[1]:
        return False
    return A.shape[1] == 0 or np.linalg.norm(A - B @ (B.conj().T @ A)) < 1e-8


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_constraint_helper_matches_scipy_null_space_under_row_operations(seed, scale):
    rng = np.random.default_rng(seed)
    ns, no = 7, 3
    for nr, rank_o in ((3, 3), (5, 3), (5, 2), (2, 2)):     # full row rank, extra rows, deficient
        Co = rng.standard_normal((nr, rank_o)) @ rng.standard_normal((rank_o, no))
        Cs = rng.standard_normal((nr, ns))
        want = _oracle(Cs, Co)
        T = rng.standard_normal((nr, nr)) + 3 * np.eye(nr)          # invertible combination
        D = np.diag(scale * 10.0 ** rng.uniform(-6, 6, nr))           # row scalings
        P = rng.permutation(nr)
        S = np.diag(10.0 ** rng.uniform(-6, 6, no))                   # auxiliary scalings
        for A, B in ((Cs, Co), (T @ Cs, T @ Co), ((D @ Cs)[P], (D @ Co)[P]), (Cs, Co @ S)):
            assert _same_span(_admissible(A, B), want)
    # a full-row-rank auxiliary block imposes nothing (GP1)
    Co = rng.standard_normal((3, 3))
    assert _admissible(rng.standard_normal((3, ns)), Co).shape[1] == ns


# ----------------------------------------------------------------------------------- GP4
def _hill(rates, nh):
    return hill_from_blocks(np.eye(len(rates)), -np.diag(rates), {}, Nh=nh, omega=1000.0,
                            label="x'=Ax", note="")


@pytest.mark.parametrize("spectator", [-1e-12, -1.0, -1e8, -1e12])
def test_secant_simple_root_with_spectators_converges_and_certifies(spectator):
    rates = np.array([1.0, spectator])
    study = {}
    for nh in (0, 1):
        r = secant_root(_hill(rates, nh), 1.1, tol=1e-12, max_iterations=2000)
        study[f"Nh={nh}"] = r.mu
    assert abs(r.mu - 1) < 1e-11
    D = _hill(rates, 1).dense(r.mu)
    res = np.linalg.svd(D, compute_uv=False)[-1] / np.linalg.norm(D, "fro")
    c = CertifiedRoot(mu=r.mu, residual=res, iterations=r.iterations, params={},
                      convergence=study, converged=r.converged)
    assert c.certify(residual_tol=1e-12, convergence_tol=1e-10).status == "certified"


@pytest.mark.parametrize("rates", [np.r_[np.ones(65), -1e8],
                                   np.r_[np.ones(17), -1e8],
                                   np.r_[1 + np.linspace(-1e-6, 1e-6, 65), -1e8]],
                         ids=["multiplicity65", "multiplicity17", "cluster65"])
def test_secant_on_multiple_roots_and_clusters_is_right_or_refused(rates):
    """GP4: 0.5.0 returned mu off by 1.36e-6 as converged, then certified (underflow of the
    scaled determinant made the step exactly zero)."""
    exact = rates[:-1]
    study, runs = {}, []
    for nh in (0, 1):
        r = secant_root(_hill(rates, nh), 1.1, tol=1e-12, max_iterations=2000,
                        allow_unconverged=True)
        study[f"Nh={nh}"] = r.mu
        runs.append(r)
        if r.converged:
            assert np.min(np.abs(r.mu - exact)) < 1e-9, (r.mu, r.reasons)
    D = _hill(rates, 1).dense(r.mu)
    res = np.linalg.svd(D, compute_uv=False)[-1] / np.linalg.norm(D, "fro")
    c = CertifiedRoot(mu=r.mu, residual=res, iterations=r.iterations, params={},
                      convergence=study, converged=r.converged)
    c.certify(residual_tol=1e-12, convergence_tol=1e-10)
    if c.status == "certified":
        assert np.min(np.abs(c.mu - exact)) < 1e-9
    if not runs[-1].converged:
        with pytest.raises(ConvergenceError):
            secant_root(_hill(rates, 1), 1.1, tol=1e-12, max_iterations=2000)


def test_secant_step_does_not_underflow_on_tiny_determinants():
    """f = 1e-300 (mu - 1)^65 in (phase, log) form: the 0.5.0 step underflowed to zero."""
    def f(m):
        z = complex(m) - 1.0
        return z / abs(z) if z else 1.0, 65 * np.log(abs(z)) - 690.0 if z else -np.inf
    run = determinant_secant(f, 1.1 + 0j, 1e-4 * (1 + 1j), tol=1e-12, max_iterations=5000)
    assert run.converged and abs(run.mu - 1) < 1e-10, (run.mu, run.reason)


def test_secant_zero_step_is_a_stall_not_convergence():
    # a determinant whose values give a step below the resolution of mu: no move, no root evidence
    run = determinant_secant(lambda m: (1.0 + 0j, 1e-30 * (m.real - 1e6)), 1e6 + 0j,
                             1e-4 + 0j, tol=1e-12, max_iterations=50)
    assert not run.converged


# ----------------------------------------------------------------------------------- GP5
@pytest.mark.parametrize("m", [1, 2, 7, 16, 33, 65])
@pytest.mark.parametrize("spread", [0.0, 0.1])
@pytest.mark.parametrize("points", [8, 16])
def test_hill_winding_with_many_interior_roots_is_right_or_refused(m, spread, points):
    a = np.linspace(-spread, spread, m)
    H = hill_from_blocks(np.eye(m), -np.diag(a), {}, Nh=0, omega=1.0, label="x'=diag(a)x", note="")
    try:
        w = H.winding(0.0, 0.3, points)
    except ConvergenceError:
        return
    assert w == m


@pytest.mark.parametrize("m", [16, 33])
def test_circle_winding_without_degree_refuses_the_aliased_power(m):
    """det = mu^m on |mu| = 0.3 (constant modulus): 8 points alias to 0 in 0.5.0; the
    cross-check walk from other points refuses or counts m."""
    def slogdet(mu):
        return complex(np.exp(1j * m * np.angle(mu))), float(m * np.log(abs(mu)))
    try:
        w = adaptive_winding(slogdet, 0.0, 0.3, 8)
    except ConvergenceError:
        return
    assert w == m


@pytest.mark.parametrize("m", [1, 7, 16, 33, 65])
@pytest.mark.parametrize("initial_points", [4, 16])
def test_box_count_with_many_interior_roots_is_right_or_refused(m, initial_points):
    from conatus.contour import box, count
    a = 0.02 * np.exp(2j * np.pi * np.arange(m) / max(m, 1)) if m > 1 else np.zeros(1)
    a = np.r_[a, 5.0 + 0j, -3.0 + 0j]                                    # two outside
    L, M = -np.diag(a), np.eye(a.size)
    try:
        r = count((L, M), box(re=(-0.3, 0.3), im=(-0.3, 0.3)), initial_points=initial_points)
    except ConvergenceError:
        return
    assert r.count == m


def test_pencil_degree_bound_control():
    """A pencil whose mass has one nonzero row has degree <= 1 (the bound count() checks)."""
    from conatus.contour import box, count
    from conatus.contour.operators import Pencil
    op = Pencil(np.diag([-0.1, 1.0]).astype(complex), np.diag([1.0, 0.0]).astype(complex))
    assert op.degree == 1
    r = count((op.L, op.M), box(re=(-0.3, 0.3), im=(-0.3, 0.3)))
    assert r.count == 1


# ------------------------------------------- the same admissible basis in optimal_gain
def _gain(names, eqs, fields, **kw):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)))
    for nm in names:
        m.scalar(nm)
    m.equations(*eqs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = m.linearize(about={n: 0 for n in names})
        return lin.optimal_gain(4, k=0.0, t0=0.0, T=1.0, steps=200, scheme="RK443",
                                fields=fields, **kw).G


@pytest.mark.parametrize("aux", [None, ("u+p=0", "2*u+q=0"), ("u+p+q=0", "2*u+q=0"),
                                 ("u+v+p+q=0", "u-v+q=0"), ("3*u+p-2*q=0", "u+p+q=0"),
                                 ("1e-12*u+1e-12*p+1e-12*q=0", "2e12*u+1e12*q=0"),
                                 ("u+1e12*p+q=0", "2*u+1e-12*q=0")])
def test_optimal_gain_ignores_solvable_auxiliary_rows(aux):
    """A3 u' = u, v' = -v, energy u^2 + v^2, T = 1: G = e^2 (closed form). 0.5.0 gave
    0.135335 (a decay) or refused for full-row-rank auxiliary blocks."""
    names = ["u", "v"] + (["p", "q"] if aux else [])
    G = _gain(names, ["dt(u) = u", "dt(v) = -v", *(aux or ())], ("u", "v"))
    assert abs(G - np.exp(2.0)) < 1e-6 * np.exp(2.0), G


@pytest.mark.parametrize("cc", [1e-12, 1e-10, 1e-6, 1.0, 1e6, 1e11, 1e12])
@pytest.mark.parametrize("which", ["first", "second"])
def test_optimal_gain_keeps_a_constraint_row_at_any_scale(cc, which):
    """A4 two index-2 pairs u' = u + p, v' = -v - p, u - v = 0; on u = v the state is
    constant, G = 1 for any energy weights (closed form). 0.5.0 dropped a row scaled by <= 1e-10 or
    >= 1e11 (G = 25.5025)."""
    c1, c2 = (cc, 1.0) if which == "first" else (1.0, cc)
    names = ["u", "v", "p", "u2", "v2", "p2"]
    eqs = ["dt(u) = u + p", "dt(v) = -v - p", f"{c1!r}*(u - v) = 0",
           "dt(u2) = u2 + p2", "dt(v2) = -v2 - p2", f"{c2!r}*(u2 - v2) = 0"]
    G = _gain(names, eqs, {"u": 1.0, "v": 100.0, "u2": 1.0, "v2": 100.0})
    assert abs(G - 1.0) < 1e-8, G


@pytest.mark.parametrize("cc", [1e-12, 1.0, 1e12])
def test_poiseuille_gain_is_independent_of_the_continuity_scale(cc):
    """Control (part 3): plane Poiseuille, Re = 1000, alpha = 1, T = 10, for every scale of
    the continuity row. Reference corrected 6.787841 was the 400-step value of 0.5.0
    (time-step error 6.4e-7 relative); the converged gain is 6.7878451 (exact propagator
    6.7878450909, time stepping 6400 steps 6.7878450899, 1600 steps 6.7878450227). 1600 steps here,
    so that the scales where the exact propagator steps aside (time stepping) agree to 2e-6 too."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(-1, 1)), name="poiseuille",
                 nu=1e-3, cc=cc)
    m.velocity("u")
    m.pressure("p")
    m.given(U=lambda y: 1 - y ** 2)
    m.equations("dt(u) + grad(p) - nu*lap(u) = -U*dx(u) - u@ey*dy(U)*ex", "cc*div(u) = 0")
    m.at("walls", u=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = m.linearize(about={"u": 0, "p": 0}).optimal_gain((4, 32), k=1.0, t0=0.0, T=10.0,
                                                             steps=1600, scheme="RK443")
    assert abs(g.G - 6.7878451) < 2e-6, g.G


# ----------------------------------------- monodromy accuracy, SW6: certify scale
def _modulated(steps):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), a=0.5, b=40.0)
    m.scalar("x")
    m.scalar("y")
    m.scalar("c")
    m.equations("dt(x) = a*x + b*c*x", "dt(y) = -y", "dt(c) = 0")
    lin = m.linearize(about={"x": 0, "y": 0, "c": lambda z, t: np.cos(2 * np.pi * t) + 0 * z},
                      period=1.0)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        fl = lin.floquet(4, k=0.0, fields=("x", "y"), method="monodromy", steps=steps,
                         scheme="RK443", n_modes=2)
    return fl, [w for w in wl if issubclass(w.category, ResolutionWarning)]


@pytest.mark.parametrize("steps", [8, 16, 32, 64, 256])
def test_monodromy_reports_its_time_integration_error(steps):
    """x' = (0.5 + 40 cos 2 pi t) x: multiplier e^0.5 (closed form). 0.5.0 printed residual 0
    beside 2.9e7 at 8 steps. Now the residual is at least the relative error up to a factor
    (step change), and an under-resolved run warns."""
    fl, warned = _modulated(steps)
    mu = np.asarray(fl.multipliers)
    j = int(np.argmin(np.abs(np.abs(mu) - np.exp(0.5)) if steps >= 256 else -np.abs(mu)))
    err = abs(abs(mu[j]) - np.exp(0.5)) / np.exp(0.5)
    if err > 1e-3:
        assert warned and "WARNING" in fl.explain()
        if abs(abs(mu[j]) - 1) > 1e-3:        # a wrong value of the x mode, not the frozen 1
            assert fl.residuals[j] > min(0.1 * err, 0.5)


def test_monodromy_resolved_run_does_not_warn():
    fl, warned = _modulated(4096)
    mu = np.abs(np.asarray(fl.multipliers))
    assert np.min(np.abs(mu - np.exp(0.5))) < 1e-5 * np.exp(0.5)
    assert not warned


@pytest.mark.parametrize("mu", [1.0, 1e-3, 1e-6, 1e-9, 1e-12])
def test_certify_is_relative_below_one(mu):
    """A study changing by a factor 3 was certified at mu = 1e-9 (absolute floor
    1 in the unit of mu). Without a declared scale the test is relative to |mu|."""
    r = CertifiedRoot(mu=mu, residual=0.0, iterations=1, params={},
                      convergence={"N=16": 3 * mu, "N=32": mu})
    assert r.certify(residual_tol=1e-10, convergence_tol=1e-6).status == "provisional"
    ok = CertifiedRoot(mu=mu, residual=0.0, iterations=1, params={},
                       convergence={"N=16": mu * (1 + 1e-9), "N=32": mu})
    assert ok.certify(residual_tol=1e-10, convergence_tol=1e-6).status == "certified"
    # with a declared scale (the frequency of the base state) the floor is that scale
    r.certify(residual_tol=1e-10, convergence_tol=1e-6, scale=1e-3 * mu)
    assert r.status == "provisional"
