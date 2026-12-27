"""Pseudo-arclength continuation: folds, eigenvalue crossings, explicit settings, Bratu."""
import numpy as np
import pytest

from conatus.continuation import ContinuationSettings, PseudoArclength


def _cfg(**kw):
    base = dict(ds=0.1, ds_min=1e-8, ds_max=0.3, adapt=1.5, fast_iterations=3, tolerance=1e-12,
                max_newton=15, max_points=60, dp_fd=None)
    base.update(kw)
    return ContinuationSettings(**base)


def test_settings_are_required_and_checked():
    with pytest.raises(TypeError):
        ContinuationSettings(ds=0.1)                       # every setting is mandatory
    with pytest.raises(ValueError):
        _cfg(ds=1.0, ds_max=0.3)
    with pytest.raises(ValueError, match="dp_fd"):
        PseudoArclength(lambda x, p: x, lambda x, p: np.eye(1), _cfg())   # no G_p source


def test_fold_of_a_parabola_located():
    """G(x, p) = x^2 + p - 1: fold at p = 1 (x = 0), passed from the x < 0 side."""
    G = lambda x, p: np.array([x[0] ** 2 + p - 1.0])      # noqa: E731
    J = lambda x, p: np.array([[2 * x[0]]])               # noqa: E731
    pa = PseudoArclength(G, J, _cfg(), dGdp=lambda x, p: np.array([1.0]))
    br = pa.run(np.array([-1.0]), 0.0, +1, p_bounds=(-0.5, 2.0))
    folds = br.folds()
    assert len(folds) == 1 and abs(folds[0].p - 1.0) < 1e-12, br.explain()
    assert br.points[-1].x[0] > 0                           # came back on the other side
    assert all(q.residual < 1e-12 for q in br.points)


def test_fd_parameter_derivative_matches_analytic():
    G = lambda x, p: np.array([x[0] ** 2 + p - 1.0])      # noqa: E731
    J = lambda x, p: np.array([[2 * x[0]]])               # noqa: E731
    pa = PseudoArclength(G, J, _cfg(dp_fd=1e-6))
    br = pa.run(np.array([-1.0]), 0.0, +1, p_bounds=(-0.5, 2.0))
    assert abs(br.folds()[0].p - 1.0) < 1e-10
    assert "central FD, dp = 1e-06" in br.explain()


def test_hopf_and_real_crossings_are_counted():
    G = lambda x, p: np.array([x[0] - p])                 # noqa: E731  trivial branch x = p
    J = lambda x, p: np.array([[1.0]])                    # noqa: E731
    Gp = lambda x, p: np.array([-1.0])                    # noqa: E731
    hopf = PseudoArclength(G, J, _cfg(), dGdp=Gp, eigen=lambda x, p: np.array([p + 1j, p - 1j]),
                           marginal_tol=1e-14)
    br = hopf.run(np.array([-1.0]), -1.0, +1, p_bounds=(-2, 1))
    assert [e.kind for e in br.events] == ["hopf"], br.explain()
    assert abs(br.events[0].p - 0.0) < 1e-10 and "Im λ = 1" in br.events[0].detail  # located
    real = PseudoArclength(G, J, _cfg(), dGdp=Gp, marginal_tol=1e-14,
                           eigen=lambda x, p: np.array([(p - 0.37) * (1 + (p - 0.37) ** 2), -5.0]))
    br = real.run(np.array([-1.0]), -1.0, +1, p_bounds=(-2, 1))
    assert [e.kind for e in br.events] == ["real crossing"], br.explain()
    assert abs(br.events[0].p - 0.37) < 1e-10                                            # located


def test_unconverged_start_refused():
    G = lambda x, p: np.array([x[0] ** 2 + p - 1.0])      # noqa: E731
    J = lambda x, p: np.array([[2 * x[0]]])               # noqa: E731
    pa = PseudoArclength(G, J, _cfg(), dGdp=lambda x, p: np.array([1.0]))
    with pytest.raises(ValueError, match="not converged"):
        pa.run(np.array([-0.5]), 0.0)


@pytest.mark.slow
def test_bratu_branch_through_the_fold():
    """Bratu on [-1, 1] (exp node): lower branch -> fold lam_c = 0.8784576797812903 -> upper branch."""
    from conatus.continuation import NLBVPContinuation
    from conatus.reference import transforms as T
    from conatus.solvers.nlbvp import NewtonSolver
    from nlbvp.nlbvp_cases import bratu, bratu_exact, bratu_lambda_c
    # N = 64: up the upper branch exp(u) needs it (tail 3e-8 at N = 32, 8e-8 at N = 40 along the
    # branch: refused; tutorial 4 runs this branch at 64 modes, tail < 1e-12)
    pb, o = bratu(64, 0.3)
    s = NewtonSolver(pb, tol=1e-13, damping=1.0, max_iterations=20, params={"lam": 0.3})
    sol = s.solve({o["u"]: lambda x: 0 * x})
    cfg = _cfg(ds=0.2, ds_max=0.6, max_points=12, dp_fd=1e-6)
    c = NLBVPContinuation(s, "lam", cfg)
    br = c.run(sol.coeffs, 0.3, +1, p_bounds=(0.3, 1.0))
    lc = bratu_lambda_c()
    (fold,) = br.folds()
    assert abs(fold.p - lc) < 1e-10, br.explain()           # >= 10 digits
    x = T.grid(o["basis"], dealias=False)
    i_fold = fold.between[1]
    for k, q in enumerate(br.points):
        branch = "lower" if k < i_fold else "upper"
        ex, _ = bratu_exact(q.p, x, branch)
        u = T.backward(c.coeffs_of(q.x)["u"], o["basis"], dealias=False)
        assert np.max(abs(u - ex)) < 1e-6, (k, q.p, branch)


def test_audit_r3_marginal_modes_do_not_create_crossings():
    """A marginal eigenvalue that flickers at ±1e-15 must not be counted as a crossing."""
    G = lambda x, p: np.array([x[0] - p])                 # noqa: E731
    J = lambda x, p: np.array([[1.0]])                    # noqa: E731
    Gp = lambda x, p: np.array([-1.0])                    # noqa: E731
    flicker = lambda x, p: np.array([1e-15 * np.sign(np.sin(40 * p)), -3.0])   # noqa: E731
    with pytest.raises(TypeError):
        PseudoArclength(G, J, _cfg(), dGdp=Gp, eigen=flicker)          # marginal_tol required
    pa = PseudoArclength(G, J, _cfg(), dGdp=Gp, eigen=flicker, marginal_tol=1e-12)
    br = pa.run(np.array([-1.0]), -1.0, +1, p_bounds=(-2, 1))
    assert not br.events, br.explain()
    assert "marginal" in br.explain() or "marginal" in pa.explain_eigen()


@pytest.mark.parametrize("load", [1.0, 1e2, 1e4, 1e8])
@pytest.mark.parametrize("zero", [False, True])
def test_a_wrong_start_component_is_not_hidden_by_a_large_force(load, zero):
    """-u'' + (u_x)^2 e_x = 2 lam e_x + 2 load e_y: u_y = load (1 - y^2), and u_x does not see the load.
    ``zero``: no force along x and u_x = 0, a right start at the smallest usual tolerance."""
    from conatus.continuation import NLBVPContinuation
    from conatus.errors import OptionError
    from conatus.ir import (CartesianCoordinates, Chebyshev, Domain, Field, NLBVP, Parameter, VectorField, diff,
                            dot, interp, lift, unit_vector)
    from conatus.solvers.nlbvp import NewtonSolver
    cs = CartesianCoordinates("x", "y")
    y = cs["y"]
    b = Chebyshev(y, 24, (-1, 1), dealias=2)
    D = Domain(cs, [b])
    ex, ey = unit_vector(cs["x"]), unit_vector(y)
    u, t1, t2 = VectorField("u", D), VectorField("t1", D.without(y)), VectorField("t2", D.without(y))
    one, lam = Field("one", D), Parameter("lam", 1.0)
    pb = NLBVP([u, t1, t2], name="two components")
    pb.add_equation((-diff(diff(u, y), y) + lift(t1, b, -1) + lift(t2, b, -2),
                     (2 * load * lam * one * ey if zero else 2 * lam * one * ex + 2 * load * one * ey)
                     - dot(ex, u) * dot(ex, u) * ex - (dot(ex, u) * dot(ey, u) * ey if zero else 0 * ey)))
    pb.add_equation((interp(u, y, "left"), 0))
    pb.add_equation((interp(u, y, "right"), 0))
    s = NewtonSolver(pb, tol=1e-12, damping=1.0, max_iterations=20, params={"lam": 1.0},
                     ncc={one: lambda *g: 1 + 0 * g[-1]})
    sol = s.solve({u: lambda *g: ((0 if zero else 1) * (1 - g[-1] ** 2), load * (1 - g[-1] ** 2))})
    if zero:
        cfg = _cfg(ds=0.1, ds_max=0.3, max_points=3, dp_fd=1e-6, tolerance=1e-10)
        NLBVPContinuation(s, "lam", cfg).run(sol.coeffs, 1.0, +1, p_bounds=(0.5, 3.0))
        return
    cfg = _cfg(ds=0.1, ds_max=0.2, max_points=3, dp_fd=1e-6, tolerance=1e-8)
    NLBVPContinuation(s, "lam", cfg).run(sol.coeffs, 1.0, +1, p_bounds=(0.5, 3.0))
    wrong = {n: np.array(a) for n, a in sol.coeffs.items()}
    for a in wrong.values():
        a[0] *= 1.1
    with pytest.raises(OptionError, match="not converged"):
        NLBVPContinuation(s, "lam", cfg).run(wrong, 1.0, +1, p_bounds=(0.5, 3.0))
