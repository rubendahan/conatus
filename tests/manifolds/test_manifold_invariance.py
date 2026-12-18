"""Manifold decisions under time units, coordinate permutations and equation scalings (GPT numerical review of 0.5.0 GL7, GL8, GL15, GL16, cleanliness leftovers).

Oracles are independent of Conatus: closed-form eigenvalues and eigenvectors of explicit
matrices, exact invariant manifolds of polynomial fields, closed-form crossing times."""
import warnings

import numpy as np
import pytest

from conatus.bifurcation import DynamicalSystem, ir_system, ode_problem
from conatus.errors import CorrectnessWarning, UnsupportedError
from conatus.manifolds import (ODEIntegrator, PoincareSection, Trajectory, find_connection,
                               poincare_crossings, polynomial_degree_defect, scan_connection,
                               unstable_left_basis, unstable_manifold)

UNITS = (1.0, 1e-6, 1e-12, 1e-14)


def linear(A, M=None):
    """M x' = A x with exact (zero) B and C; M defaults to I."""
    A = np.asarray(A, float)
    n = A.shape[0]
    return DynamicalSystem(n, params={}, origin="linear test system", G=lambda q, p: A @ q,
                           J=lambda q, p: A, Gp=lambda *a: np.zeros(n), JF_dir=None,
                           B=lambda q, u, v, p: np.zeros(n), C=lambda q, u, v, w, p: np.zeros(n),
                           M=np.eye(n) if M is None else np.asarray(M, float))


def chart(man):
    return np.column_stack([man(e) for e in np.eye(man.dim)])


# ---------------------------------------------------------------- GL7: a complex pair at any unit
@pytest.mark.parametrize("c", UNITS)
@pytest.mark.parametrize("variant", ["plain", "permuted", "row scaled"])
def test_unstable_plane_is_a_plane_at_every_time_unit(c, variant):
    """A = c [[0.1, -0.2], [0.2, 0.1]]: eigenvalues c (0.1 ± 0.2 i), every direction unstable.
    0.5.0 at c = 1e-12: two real copies of one vector (rank 1, defect 2, 'exact')."""
    A = c * np.array([[0.1, -0.2], [0.2, 0.1]])
    M = np.eye(2)
    if variant == "permuted":
        P = np.array([[0.0, 1.0], [1.0, 0.0]])
        A = P @ A @ P.T
    elif variant == "row scaled":
        D = np.diag([1.0, 1e6])
        A, M = D @ A, D @ M
    man = unstable_manifold(linear(A, M), np.zeros(2), order=3, degree=2, eigvec_scale=1.0,
                            unstable_tol=c * 1e-3)
    assert man.dim == 2 and man.pairs == [(0, 1)]
    assert np.allclose(sorted(man.eigenvalues, key=lambda z: z.imag),
                       [c * (0.1 - 0.2j), c * (0.1 + 0.2j)], rtol=1e-12, atol=0)
    sv = np.linalg.svd(chart(man), compute_uv=False)
    assert sv[-1] / sv[0] > 0.5                                    # rank 2, well conditioned
    for s in ([1.0, 0.0], [0.3, -0.7]):
        assert man.defect(s) < 1e-12
    Psi = unstable_left_basis(linear(A, M), np.zeros(2), unstable_tol=c * 1e-3)
    assert Psi.shape == (2, 2) and np.allclose(Psi @ Psi.T, np.eye(2), rtol=0, atol=1e-12)


# ---------------------------------------------------------------- GL8: no stable direction in Ψ
U = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
V = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
W = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
B3 = np.array([[0.1, -0.2, 0.0], [0.2, 0.1, 0.0], [0.0, 0.0, -0.4]])


@pytest.mark.parametrize("c", UNITS)
@pytest.mark.parametrize("perm", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
@pytest.mark.parametrize("rows", [(1.0, 1.0, 1.0), (1.0, 1e4, 1e-4)])
def test_left_unstable_basis_annihilates_the_stable_direction(c, perm, rows):
    """A = c Q B Qᵀ, Q = [u v w]: unstable plane span(u, v), stable direction w (eigenvalue
    -0.4 c). The projection condition Ψᵀ M δx must vanish on w and have rank 2 on span(u, v).
    0.5.0 at c = 1e-12: |Ψᵀ w| = 0.98."""
    Q = np.column_stack([U, V, W])[list(perm)]                    # permuted coordinates
    A = c * Q @ B3 @ Q.T
    D = np.diag(rows)
    Psi = unstable_left_basis(linear(D @ A, D), np.zeros(3), unstable_tol=c * 1e-3)
    assert Psi.shape == (3, 2)
    assert np.allclose(Psi.T @ Psi, np.eye(2), rtol=0, atol=1e-12)
    C = Psi.T @ D                                                  # the condition Ψᵀ M δx
    w, uv = Q[:, 2], Q[:, :2]
    assert np.linalg.norm(C @ w) < 1e-12 * np.linalg.norm(C)
    sv = np.linalg.svd(C @ uv, compute_uv=False)
    assert sv[-1] > 1e-6 * sv[0]


# ---------------------------------------------------------------- GL15: defective eigenvalue
@pytest.mark.parametrize("delta", [0.0, 1e-12, 1e-8])
def test_jordan_block_is_refused_with_a_reason(delta):
    """A = [[1, 1], [0, 1 + δ]]: one eigenvector at δ = 0 (0.5.0: dim 2, DP rank 1, defect 0)."""
    A = np.array([[1.0, 1.0], [0.0, 1.0 + delta]])
    with pytest.raises(UnsupportedError, match="dependent") as exc:
        unstable_manifold(linear(A), np.zeros(2), order=1, degree=2, eigvec_scale=1.0,
                          unstable_tol=1e-9)
    assert "dims" in str(exc.value)                                # actionable
    # the left unstable subspace is still defined (whole plane): Ψ spans R^2
    Psi = unstable_left_basis(linear(A), np.zeros(2), unstable_tol=1e-9)
    assert Psi.shape == (2, 2) and np.allclose(Psi @ Psi.T, np.eye(2), rtol=0, atol=1e-12)


@pytest.mark.parametrize("A", [np.array([[1.0, 1.0], [0.0, 1.0001]]), np.array([[1.0, 1.0], [0.0, 2.0]]),
                               np.eye(2)], ids=["delta 1e-4", "delta 1", "identity"])
def test_independent_eigenvectors_give_a_full_chart(A):
    """Controls: distinct eigenvalues (δ = 1e-4, 1) and a semisimple double one (A = I). Order 1:
    at δ = 1 the eigenvalues 1, 2 are resonant at order 2 (2 λ₁ = λ₂), refused for that reason."""
    man = unstable_manifold(linear(A), np.zeros(2), order=1, degree=2, eigvec_scale=1.0,
                            unstable_tol=1e-9)
    assert man.dim == 2
    assert np.linalg.matrix_rank(chart(man)) == 2
    assert man.defect([0.4, -0.3]) < 1e-12
    assert any("independent" in n for n in man.notes)


# ---------------------------------------------------------------- GL16: componentwise degree test
@pytest.mark.parametrize("K", [1.0, 1e6, 1e8])
def test_unrelated_large_equation_does_not_hide_a_quartic_term(K):
    """x' = x, y' = -y + x⁴, z' = -K z: G is quartic, a cubic parametrization is refused for
    every K (0.5.0 accepted K >= 1e6 and returned y = 0 where y = x⁴/5, 'exact')."""
    pb = ode_problem(["x", "y", "z"], {"K": K},
                     lambda q, p: [q["x"], -q["y"] + q["x"] ** 4, -p["K"] * q["z"]])
    ds = ir_system(pb, ["K"])
    assert polynomial_degree_defect(ds, np.zeros(3), 3) > 1e-4
    with pytest.raises(UnsupportedError, match="polynomial"):
        unstable_manifold(ds, np.zeros(3), order=4, degree=3, eigvec_scale=1.0, unstable_tol=1e-9)


@pytest.mark.parametrize("s", [1.0, 1e6, 1e-6])
def test_scaling_one_equation_changes_no_decision(s):
    """GL16b: the same field with its third equation multiplied by s on both sides. The quartic
    is refused for every s; the cubic field x' = x, y' = -y + x³ (exact manifold y = x³/4) is
    accepted for every s with the closed-form point and a small weighted defect."""
    def system(power):
        k = float(power)
        return DynamicalSystem(
            3, params={}, origin="scaled equation",
            G=lambda q, p: np.array([q[0], -q[1] + q[0] ** power, -s * q[2]]),
            J=lambda q, p: np.array([[1.0, 0, 0], [k * q[0] ** (power - 1), -1.0, 0], [0, 0, -s]]),
            Gp=lambda *a: np.zeros(3), JF_dir=None,
            B=lambda q, u, v, p: np.array([0.0, k * (k - 1) * q[0] ** (power - 2) * u[0] * v[0], 0.0]),
            C=lambda q, u, v, w, p: np.array([0.0, k * (k - 1) * (k - 2) * q[0] ** (power - 3)
                                              * u[0] * v[0] * w[0], 0.0]),
            M=np.diag([1.0, 1.0, s]))
    with pytest.raises(UnsupportedError, match="polynomial"):
        unstable_manifold(system(4), np.zeros(3), order=4, degree=3, eigvec_scale=1.0,
                          unstable_tol=1e-9)
    man = unstable_manifold(system(3), np.zeros(3), order=4, degree=3, eigvec_scale=1.0,
                            unstable_tol=1e-9)
    x = man([0.5])
    assert abs(x[1] - x[0] ** 3 / 4) < 1e-14 and abs(x[2]) < 1e-14
    assert man.defect([0.5]) < 1e-13
    text = man.explain()
    assert "sampled" in text and "exact for a polynomial" not in text


# ---------------------------------------------------------------- cleanliness
@pytest.mark.parametrize("c", [1.0, 1e-8])
def test_rounding_noise_mass_entry_adds_no_unstable_direction(c):
    """J = c diag(-1, 1), M = diag(1, 1e-18): the second row is algebraic up to rounding, the only
    finite eigenvalue is -c (0.5.0 counted one unstable direction). Control: M = diag(1, 1e-3)
    has the genuine eigenvalue 1e3 c, unstable along e2."""
    J = c * np.diag([-1.0, 1.0])
    assert unstable_left_basis(linear(J, np.diag([1.0, 1e-18])), np.zeros(2),
                               unstable_tol=c * 1e-3).shape == (2, 0)
    Psi = unstable_left_basis(linear(J, np.diag([1.0, 1e-3])), np.zeros(2), unstable_tol=c * 1e-3)
    assert Psi.shape == (2, 1) and abs(abs(Psi[1, 0]) - 1.0) < 1e-14


# ---------------------------------------------------------------- floors in connections/trajectory
def _still(n=1):
    """x' = 0 integrated exactly: the end point of a 'connection' is its start point."""
    ds = DynamicalSystem.from_callables(lambda x, p: np.zeros(n), n, {}, jac=lambda x, p: np.zeros((n, n)),
                                        fd_x=1e-4, fd_p=1e-6, name="still")
    return ds, ODEIntegrator(ds, method="DOP853", rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("qstar", [1e-8, 1.0, 1e8])
def test_newton_stop_is_relative_to_each_unknown(qstar):
    """Projection exp((q - q*)/q*) - 1, root q*: Newton from 2 q* must return q* to 1e-10
    relative at every scale (0.5.0 stopped at |Δq| <= xtol max(1, |q|): 1.6e-6 off at q* = 1e-8)."""
    ds, integ = _still()

    def setup(q):
        return dict(x0=np.array([np.exp((q[0] - qstar) / qstar)]), integrator=integ,
                    x_plus=np.ones(1), Psi=np.eye(1), M=np.eye(1), start_defect=0.0)
    con = find_connection(setup, 1.0, q0=[2 * qstar], fd_step=1e-7 * qstar, xtol=1e-10)
    assert abs(con.unknowns[0] - qstar) <= 1e-10 * qstar


def test_end_sphere_crossing_is_located_at_a_small_time_unit():
    """x' = -x / τ, τ = 1e-12, from 1: the sphere |x| = 0.5 is entered at t = τ ln 2. The default
    location tolerance is relative to T (0.5.0: 1e-12 in absolute time, the size of τ)."""
    from conatus.manifolds.connections import _end_point
    tau = 1e-12
    ds = DynamicalSystem.from_callables(lambda x, p: -x / tau, 1, {}, jac=lambda x, p: -np.eye(1) / tau,
                                        fd_x=1e-4, fd_p=1e-6, name="decay")
    integ = ODEIntegrator(ds, method="DOP853", rtol=1e-12, atol=1e-14)
    x, t, reached = _end_point(dict(integrator=integ, x0=np.ones(1), x_plus=np.zeros(1),
                                    end_radius=0.5), 5 * tau)
    assert reached and abs(t - tau * np.log(2)) < 1e-9 * tau and abs(x[0] - 0.5) < 1e-9


def test_fixed_step_map_refuses_a_fraction_of_a_step_at_a_small_unit():
    """dt = 1e-12: until = 2.5 dt is not a whole number of steps (0.5.0 rounded it silently)."""
    from conatus.errors import OptionError
    from conatus.expert import IVPSolver, discretize
    from conatus.manifolds import SolverIntegrator
    pb = ode_problem(["x"], {}, lambda X, P: [-X["x"]])
    integ = SolverIntegrator(IVPSolver(discretize(pb), "RK443", 1e-12), dt=1e-12)
    with pytest.raises(OptionError, match="multiple"):
        integ.integrate(np.ones(1), 2.5e-12)
    with pytest.raises(OptionError, match="multiple"):
        integ.flow(np.ones(1), 2.5e-12)
    assert integ.integrate(np.ones(1), 3e-12).t[-1] == pytest.approx(3e-12, rel=1e-15)


# ---------------------------------------------------------------- two roots in one interval
def _circle_trajectory(step, until):
    """(cos t, sin t) sampled every ``step`` with the exact dense output."""
    t = np.arange(0.0, until + step / 2, step)
    X = np.column_stack([np.cos(t), np.sin(t)])
    return Trajectory(t, X, "exact circle", lambda i, tt: np.array([np.cos(tt), np.sin(tt)]))


@pytest.mark.parametrize("direction", [0, 1, -1])
@pytest.mark.parametrize("step, level", [(0.5, 0.999), (1.0, 0.99)])
def test_two_section_crossings_in_one_segment_are_found(direction, step, level):
    """y = level is crossed at asin(level) and π − asin(level), both inside one sampling
    interval on each of two turns (0.5.0: none of the 4 crossings)."""
    tr = _circle_trajectory(step, 4 * np.pi)
    sec = PoincareSection(lambda x: float(x[1] - level), direction=direction, name="y = level")
    with warnings.catch_warnings():
        warnings.simplefilter("error", CorrectnessWarning)
        cr = poincare_crossings(tr, sec, xtol=1e-14)
    a = np.arcsin(level)
    up, down = [a, a + 2 * np.pi], [np.pi - a, 3 * np.pi - a]
    expected = {1: up, -1: down, 0: sorted(up + down)}[direction]
    assert np.allclose(cr.t, expected, rtol=0, atol=1e-12)
    assert any("two crossings" in n for n in cr.notes)


def test_a_predicted_pair_the_dense_output_denies_is_reported():
    """Samples of a parabola dipping below 0, with a dense output that stays positive: the pair
    the samples predict is not confirmed, so the call warns instead of claiming no crossing."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    g = (t - 1.5) ** 2 - 0.1
    tr = Trajectory(t, g[:, None], "stays positive", lambda i, tt: np.array([1.0]))
    sec = PoincareSection(lambda x: float(x[0]), direction=0, name="x = 0")
    with pytest.warns(CorrectnessWarning, match="did not confirm"):
        cr = poincare_crossings(tr, sec, xtol=1e-12)
    assert len(cr.t) == 0 and any("may be missing" in n for n in cr.notes)


def test_two_connection_roots_in_one_grid_interval_are_found():
    """Projection (q - 0.45)(q - 0.55): both roots inside the grid interval [0.3, 0.6]."""
    ds, integ = _still()

    def setup(q):
        p = (q[0] - 0.45) * (q[0] - 0.55)
        return dict(x0=np.array([1.0 + p]), integrator=integ, x_plus=np.ones(1), Psi=np.eye(1),
                    M=np.eye(1), start_defect=0.0)
    br = scan_connection(setup, [0.0, 0.3, 0.6, 0.9], 1.0)
    assert len(br) == 2 and br[0][0] <= 0.45 <= br[0][1] and br[1][0] <= 0.55 <= br[1][1]
    roots = [find_connection(setup, 1.0, bracket=b, xtol=1e-14).unknowns[0] for b in br]
    assert np.allclose(roots, [0.45, 0.55], rtol=0, atol=1e-12)
