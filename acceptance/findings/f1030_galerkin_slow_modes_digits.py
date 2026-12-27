"""F1030 (r052h, r051o-P1): the Galerkin generator (default of state_space since 0.5.1) lost digits
like eps N^4 on the slow modes: Couette kx = 0, kz = 1.2, Re = 2000, the Re^3 (lift-up)
coefficient g_u of the H2 norm was 1.3e-10 / 1.0e-10 / 9.7e-10 / 7.8e-10 off the closed form of
Jovanovic & Bamieh (2005) at N = 48 / 64 / 80 / 96, and the slowest Squire eigenvalue 1.7e-9 at
N = 80, while the tau generator converged (1.4e-12, 4e-13). Cause (r052h probes p1, p1b): one SVD
null space over all unknowns mixed u with v, w, so the exactly-zero block (v, w <- u) of the
generator came back at rounding times ||A||. Fix: the admissible basis per group of unknowns
coupled by a constraint row. Oracles: JB05 g_u (tests/nonmodal/oracle_jb05.py, written from the
paper) and the Squire eigenvalue -(pi^2/4 + kz^2)/Re. Control: the tau generator.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from _acceptance import check, passed, skipped, start

start(1030, "Galerkin generator keeps the digits of the slow lift-up modes")
# the oracle is tests/nonmodal/oracle_jb05.py of the tree: packaging/acceptance/findings in the
# repository, acceptance/findings in the public export
ORACLE = next((p / "tests" / "nonmodal" for p in Path(__file__).resolve().parents
               if (p / "tests" / "nonmodal" / "oracle_jb05.py").exists()), None)
if ORACLE is None:
    skipped("JB05 oracle tests/nonmodal/oracle_jb05.py not in this tree")
if importlib.util.find_spec("conatus.nonmodal.resolvent") is None:
    skipped("h2_components is not in the published package")
sys.path.insert(0, str(ORACLE))
from oracle_jb05 import g_u_couette  # noqa: E402
from conatus.nonmodal import Y, h2_components, parallel_shear_flow, state_space  # noqa: E402

kz, Re = 1.2, 2000.0
sq = -(np.pi ** 2 / 4 + kz ** 2) / Re
for N in (80, 96):
    for gen in ("galerkin", "tau"):
        desc = parallel_shear_flow(Y, kx=0.0, kz=kz, Re=Re, walls="no-slip").discretize(N)
        ss = state_space(desc, infinite_tol=1e-10, generator=gen)
        h = h2_components(ss)
        g = (h.squared[("u", "v")] + h.squared[("u", "w")]) / Re ** 3
        e_g = abs(g / g_u_couette(kz) - 1)
        e_s = float(np.min(np.abs(np.linalg.eigvals(ss.A) / sq - 1)))
        check(e_g < 1e-11 and e_s < 2e-12, f"N = {N}, {gen}: g_u error {e_g:.1e}, Squire {e_s:.1e}")
passed()
