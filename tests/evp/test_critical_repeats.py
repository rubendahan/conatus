"""critical() computes each spectrum once, and its result does not depend on that.

Onset of convection between no-slip walls: Ra_c = 1707.762, k_c = 3.116 (Reid and Harris 1958).
"""
from collections import Counter

import conatus as cn
import conatus.expert as X
from conatus.solvers.parametric import ParametricEVP


def test_no_spectrum_is_computed_twice(monkeypatch):
    lin = cn.problems.native.rayleigh_benard_evp(k=3.1, Ra=1708.0, Pr=1.0)
    P = lin.parametric(16, over=("Ra", "k"), drift=24, drift_tol=1e-6)
    seen = {P: Counter(), P.drift[0]: Counter()}
    solve = ParametricEVP._solve

    def counted(self, values, left=False):
        seen[self][tuple(sorted(values.items()))] += 1
        return solve(self, values, left)
    monkeypatch.setattr(ParametricEVP, "_solve", counted)
    crit = X.critical(P, "Ra", bracket=(1500.0, 2000.0), over={"k": (2.5, 3.8)}, xtol=1e-9)
    assert abs(crit.value - 1707.762) < 1e-2 and abs(crit.over["k"] - 3.1163) < 1e-3
    assert crit.verified
    for pencil, calls in seen.items():
        # the spectrum at the critical point is computed again for the verification: that one only
        assert sum(calls.values()) - len(calls) <= 1, pencil
