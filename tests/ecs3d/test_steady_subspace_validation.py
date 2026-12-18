"""AffineSteadyProblem validates the declared symmetry subspace (sibling of GP2, review of 0.5.0).

Newton solves the rows of the fixed subspace only. A group whose field signs do not match the
equations (s1 of plane Couette with psi -> +psi instead of -psi; GHC 2009 eq. 3.3) is refused
before Newton; the correct group S = {e, s1, s2, s3} is accepted (control)."""
import numpy as np
import pytest

from couette_cases import BOX_GHC, S1, S2, couette_pt
from conatus.ecs import NewtonKrylovHookstep
from conatus.ecs.steady import AffineSteadyProblem
from conatus.ecs.subspace import DiagonalSymmetry, DiagonalSymmetryGroup
from conatus.errors import SymmetryError
from conatus.timestep import IVPSolver
from conatus.timestep.system import GlobalSystem

NEWTON = NewtonKrylovHookstep(tol=1e-11, max_iterations=20, gmres_rtol=1e-12, gmres_max_iterations=40,
                              delta0=1.0, delta_min=1e-8, delta_max=10.0)


@pytest.mark.slow                   # three compiled systems
def test_wrong_field_sign_refused_and_control_accepted():
    N = (6, 13, 6)
    s = IVPSolver(couette_pt(*N, 300.0, BOX_GHC)[0], "RK443", 0.02, f_backend="fused")
    f = couette_pt(*N, 300.0, BOX_GHC)[1]
    sys2 = GlobalSystem(couette_pt(*N, 200.0, BOX_GHC)[0])
    sys3 = GlobalSystem(couette_pt(*N, 450.0, BOX_GHC)[0])
    sP = IVPSolver(couette_pt(*N, 300.0, BOX_GHC, linear_about="couette")[0], "RK443", 0.02)
    s.set_state({f["U"]: lambda X, Y, Z: Y + 0.05 * (1 - Y**2) * Y + 0 * X,
                 f["phi"]: lambda X, Y, Z: 0.01 * (1 - Y**2) ** 2 * np.cos(2.28 * X) * np.cos(5 * Z),
                 f["psi"]: lambda X, Y, Z: 0.01 * (1 - Y**2) * np.sin(2.28 * X) * np.sin(5 * Z)})
    X0 = s.X.copy()
    wrong = DiagonalSymmetry("s1 with psi -> +psi", S1.axes, {**S1.field_signs, "psi": 1})
    for gens, ok in (([S1, S2], True), ([wrong, S2], False)):
        G = DiagonalSymmetryGroup(s, gens)
        pb = AffineSteadyProblem(s, 300.0, sys2, 200.0, sys3, 450.0, group=G, affine_tol=1e-12,
                                 preconditioner=sP, preconditioner_name="Oseen (about U = y)")
        if ok:
            sol = pb.solve(X0, 377.0, NEWTON)
            assert sol.residual < 1e-12
            assert any("subspace kept" in n for n in sol.notes)
            assert any("full preconditioned residual" in n for n in sol.notes)
        else:
            with pytest.raises(SymmetryError, match="leaves the fixed subspace"):
                pb.solve(X0, 377.0, NEWTON)
