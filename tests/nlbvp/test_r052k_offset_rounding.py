"""Lot a Newton step at the rounding of the stored numbers, under a constant offset.

 judged a solve at the offset floor by its last step: (step + eps |x|) / size <= tol, size the
unknown without its constant part. At U0 = 1e3 the step oscillated by one unit in the last place of
1000 (1.1e-13), the sum stayed above tol x size, and Newton ran to max_iterations and raised
NewtonNotConverged although the residual was 4e-16 and nothing was left to correct.

Contract now, for Bratu v = U0 + u and Swift-Hohenberg T = T0 + theta, offsets 1 to 1e12 and
tol 1e-8 to 1e-13:

* converged means the deviation meets tol (error <= 3 tol of its size);
* a tol the rounding of the offset leaves reachable converges (eps U0 / size <= tol / 8);
* a tol below that rounding (eps U0 / size >= 4 tol) is not converged, stops as soon as the steps
  are at rounding (not at max_iterations), and states the accuracy reached, which is honest (the
  error is within a few times it), in ``explain()`` and in the NewtonNotConverged message.

Oracles: the closed form u = 2 ln(cosh a / cosh(a x)), 2 a^2 / cosh(a)^2 = lam (Bratu), and the
odd-subspace Chebyshev amplitude A_ODD of the gallery rolls (as F1031).
"""
import re
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

import conatus as cn
from conatus.errors import NewtonNotConverged
from conatus.expert import NewtonSolver, grid
from conatus.ir import NLBVP, CartesianCoordinates, Domain, Field, Parameter, RealFourier, diff
from conatus.solvers import PeriodicNewtonSolver, PhaseCondition

EPS = np.finfo(float).eps
OFFSETS = [1.0, 1e2, 1e3, 1e4, 1e6, 1e8, 1e10, 1e12]
TOLS = [1e-8, 1e-10, 1e-11, 1e-12, 1e-13]
MAXIT = 30
LAM = 0.3
_A = brentq(lambda a: 2 * a * a / np.cosh(a) ** 2 - LAM, 1e-12,
            brentq(lambda a: a * np.tanh(a) - 1.0, 0.5, 2.0, xtol=1e-15), xtol=1e-15)
A_ODD = 0.365243301464940


def _bratu(U0, tol, require=False):
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), lam=LAM, U0=U0)
    m.scalar("v")
    m.equations("dx(dx(v)) + lam*exp(v - U0) = 0")
    m.at("walls", v=U0)
    pb = m.compile(64, dealias=1)
    nw = NewtonSolver(pb.problem, tol=tol, damping=1.0, max_iterations=MAXIT, params={"lam": LAM, "U0": U0})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = nw.solve({pb.fields["v"]: lambda x: U0 + 0 * x}, require_convergence=require)
    X = grid(pb.bases["x"], dealias=False)
    ex = 2 * np.log(np.cosh(_A) / np.cosh(_A * X))
    return sol, float(np.abs(sol.grid("v") - U0 - ex).max() / np.abs(ex).max()), float(np.abs(ex).max())


def _sh(T0, tol, require=False):
    """Swift-Hohenberg rolls for T = T0 + theta (F1031), the phase fixed by 'sin1'."""
    cs = CartesianCoordinates("x")
    x = cs["x"]
    T = Field("T", Domain(cs, [RealFourier(x, 64, (0, 2 * np.pi), dealias=2)]))
    th = T - Parameter("T0", T0)
    lin = th + diff(diff(th, x), x)
    pb = NLBVP([T])
    pb.add_equation((Parameter("r", 0.1) * th - lin - diff(diff(lin, x), x) - th * th * th, 0))
    s = PeriodicNewtonSolver(pb, tol=tol, damping=1.0, max_iterations=MAXIT,
                             phase=PhaseCondition(T, x, kind="sin1", equation=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = s.solve({T: lambda X: T0 + 0.7 * np.sqrt(0.4 / 3) * np.cos(X)}, require_convergence=require)
    return sol


_SH_REF = {}


def _sh_err(T0, tol):
    """Error of theta = T - T0 on the grid (its mean included: the rounding of T0 lands there)
    against the same discretization solved without an offset, over max |theta|."""
    if not _SH_REF:
        ref = _sh(0.0, 1e-13)
        assert ref.converged and abs(ref.harmonic("T", ref.solver.phase[0].coord, 1) - A_ODD) < 1e-12
        _SH_REF["theta"] = np.asarray(ref.grid("T"))
    sol = _sh(T0, tol)
    th = _SH_REF["theta"]
    return sol, float(np.abs(np.asarray(sol.grid("T")) - T0 - th).max() / np.abs(th).max()), float(np.abs(th).max())


def _stated(sol):
    m = re.search(r"accuracy reached is ([0-9.e+-]+) x", sol.explain())
    return None if m is None else float(m.group(1))


def _judge(sol, err, size, U0, tol):
    bound = EPS * U0 / size                   # rounding of the offset over the deviation
    iters = len(sol.iterations) - 1
    if sol.converged:
        assert err <= 3 * tol + 1e-14, (U0, tol, err, sol.explain())
    if bound <= tol / 8:
        assert sol.converged, (U0, tol, err, sol.explain())
    if bound >= 4 * tol:
        assert not sol.converged, (U0, tol, err, sol.explain())
    if not sol.converged:
        acc = _stated(sol)
        assert acc is not None and acc > tol, sol.explain()
        assert err <= 10 * acc, (U0, tol, err, acc)          # the stated accuracy is honest
        assert iters < MAXIT, sol.explain()                  # stopped at rounding, not at the cap


@pytest.mark.parametrize("U0", OFFSETS)
@pytest.mark.parametrize("tol", TOLS)
def test_bratu_offset_converged_iff_reachable(U0, tol):
    sol, err, size = _bratu(U0, tol)
    _judge(sol, err, size, U0, tol)


@pytest.mark.parametrize("T0", OFFSETS)
@pytest.mark.parametrize("tol", TOLS)
def test_rolls_offset_converged_iff_reachable(T0, tol):
    sol, err, size = _sh_err(T0, tol)
    _judge(sol, err, size, T0, tol)


def test_hunt8c_c1_cases():
    """The hunt's cases: U0 = 1e3 at tol 1e-11 converges (the step oscillated at one ulp of 1000);
    U0 = 1e6 at tol 1e-8 converges to its rounding (0.5.1: 1 iteration, 2e-3 off); U0 = 1e3 at
    tol 1e-12 reaches 2e-12 of the deviation, so it is not converged, says so in a few iterations
    and raises with the accuracy reached and the tol to pass."""
    sol, err, _ = _bratu(1e3, 1e-11)
    assert sol.converged and err < 1e-11 and len(sol.iterations) - 1 <= 8, sol.explain()
    sol, err, _ = _bratu(1e6, 1e-8)
    assert sol.converged and err < 1e-8, (err, sol.explain())
    sol, err, _ = _bratu(1e3, 1e-12)
    assert not sol.converged and len(sol.iterations) - 1 <= 8, sol.explain()
    with pytest.raises(NewtonNotConverged, match=r"accuracy reached is .* pass tol >="):
        _bratu(1e3, 1e-12, require=True)
    with pytest.raises(NewtonNotConverged, match=r"accuracy reached is .*theta = T - T0"):
        _sh(1e9, 1e-10, require=True)


# ---------------------------------------------------------------- review r052i_adv 1a and 1c
def _bratu_background(c, tol, lam=0.5, N=32, guess_amp=0.1):
    """U'' + lam exp(U - c z) = 0, U(+-1) = +-c: the unknown carries a linear background c z
    (review r052i_adv 1a, probe p_newton A). Returns the solution and the coefficients of u =
    U - c z (c T_1 removed)."""
    from conatus.ir import Chebyshev, Field as F_, exp, interp, lift
    cs = CartesianCoordinates("z")
    z = cs["z"]
    bz = Chebyshev(z, N, (-1, 1), dealias=1)
    D = Domain(cs, [bz])
    U, Z = F_("U", D), F_("Z", D)
    t1, t2 = F_("t1", D.without(z)), F_("t2", D.without(z))
    pb = NLBVP([U, t1, t2])
    pb.add_equation((diff(diff(U, z), z) + lift(t1, bz, -1) + lift(t2, bz, -2)
                     + Parameter("lam", lam) * exp(U - Parameter("c", c) * Z), 0))
    pb.add_equation((interp(U, z, "left"), -c))
    pb.add_equation((interp(U, z, "right"), c))
    s = NewtonSolver(pb, tol=tol, damping=1.0, max_iterations=MAXIT, ncc={Z: lambda zz: zz})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = s.solve({U: lambda zz: c * zz + guess_amp * (1 - zz * zz)}, require_convergence=False)
    u = np.array(np.asarray(sol.coeffs["U"]), dtype=float).ravel()
    u[1] -= c
    return sol, u


_BG_REF = {}


@pytest.mark.parametrize("c,tol", [(0.0, 1e-11), (1e3, 1e-11), (1e6, 1e-11), (1e9, 1e-11),
                                   (1e9, 1e-6), (1e12, 1e-6)])
def test_linear_background_converged_iff_reachable(c, tol):
    """ (= 0.5.1): c = 1e9, tol 1e-11 "converged" 2.4e-5 off; tol 1e-6 at c = 1e9 and 1e12:
    the guess itself returned after 0 iterations, 70 % off. The background c z cancels inside
    exp(U - c z): the equation's own terms are O(1), its linearization O(c); u is reachable to
    about eps c."""
    if not _BG_REF:
        _BG_REF["u"] = _bratu_background(0.0, 1e-14)[1]
    ref = _BG_REF["u"]
    sol, u = _bratu_background(c, tol)
    err = float(np.abs(u - ref).max() / np.abs(ref).max())
    iters = len(sol.iterations) - 1
    assert iters >= 1, sol.explain()                       # never the guess at iteration 0
    if sol.converged:
        assert err <= 3 * tol + 1e-14, (c, tol, err, sol.explain())
    bound = EPS * c / np.abs(ref).max()
    if bound <= tol / 100:
        assert sol.converged, (c, tol, err, sol.explain())
    if bound >= 10 * tol:
        assert not sol.converged, (c, tol, err, sol.explain())
    if not sol.converged:
        acc = _stated(sol)
        assert acc is not None and acc > tol and err <= 10 * acc, (c, tol, err, acc, sol.explain())


def test_floor_note_without_offset_names_no_offset():
    """Review r052i_adv 1c: at tol < 1e3 eps (2.2e-13) with no offset at all the note said "below
    the rounding of the constant part ... write the equations for the deviation": wrong cause,
    wrong fix. Now it names the rounding of the residual; results unchanged (converged)."""
    sol, err, _ = _bratu(0.0, 1e-14)
    assert sol.converged and err < 1e-13, sol.explain()
    text = sol.explain()
    assert "constant part of the unknowns" not in text and "deviation" not in text, text
    sol = _sh(0.0, 1e-14)
    text = sol.explain()
    assert "constant part of the unknowns" not in text and "theta = T - T0" not in text, text


def test_split_system_is_used_with_a_constant_only_parameter():
    """The equations are judged against their own terms through the split system (linear terms
    alone, constants alone). A parameter that sits only in a constant term (r below) is not in
    that system: run r3 showed discretize refusing the unused key, the split silently replaced by
    the scale, and the fold normal form refused at tol 1e-13 (its constant solution had a
    scale equal to its residual). The split must be built, and the solve converge."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), r=-0.2)
    m.scalar("u")
    m.equations("dx(dx(u)) - u - u*u = r")
    m.at("walls", u=0)
    pb = m.compile(16, dealias=1)
    nw = NewtonSolver(pb.problem, tol=1e-13, damping=1.0, max_iterations=MAXIT, params={"r": -0.2})
    sol = nw.solve({pb.fields["u"]: lambda x: 0.1 * (1 - x * x)})
    assert nw._split_cache is not None and nw._split_cache["parts"] is not None, nw._split_cache
    assert sol.converged
