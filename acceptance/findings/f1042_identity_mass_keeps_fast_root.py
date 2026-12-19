"""F1042 (r052h2, review r052h_adv 4b): pencil_spectrum and generalized_eigenvalues of the 0.5.2
candidate (wip/r052 02555b14) removed the exact eigenvalue 1e8 of J = diag(-2e-9, 1e8), M = I as
ambiguous: unstable count 0 for the exact 1, and generalized_eigenvalues returned [-2e-9], a bare
array with no flag. The removal itself follows the equation-scale invariant split (the same pencil
as J = diag(-1, 1), M = diag(1, 2e-17); F603, F733); what was wrong is the silence. Fix: a root
left out is never silent (generalized_eigenvalues warns, its value in ambiguous_values), and a count
over the spectrum is a range that contains the exact count (PencilSpectrum.count_range). The same
for a genuinely singular M = diag(1, 1e-17) beside J = diag(-1, 1) (root 1e17).
Oracle: the diagonal of J and M.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(1042, "a root left out of the spectrum of (J, M) is never silent")
from conatus.bifurcation.equilibria import generalized_eigenvalues, pencil_spectrum  # noqa: E402

cases = [(t * np.diag([s_, f_]), np.eye(2), t * f_) for t in (1e-12, 1.0, 1e12)
         for s_, f_ in ((-2e-9, 1e8), (-2e-6, 1e12), (-2e-9, -1e12))]
cases.append((np.diag([-1.0, 1.0]), np.diag([1.0, 1e-17]), 1e17))
for J, M, fast in cases:
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        ge = np.asarray(generalized_eigenvalues(J, M))
    has = ge.size == 2 and np.min(np.abs(ge - fast)) <= 1e-12 * abs(fast)
    warned = any("left out" in str(w.message) for w in W)
    check(has or warned, f"J = {np.diag(J)}, M = {np.diag(M)}: {ge}, no warning")
    s = pencil_spectrum(J, M)
    n_unst = int(fast > 0)
    if hasattr(s, "count_range"):
        lo, hi = s.count_range(0.0)
        check(lo <= n_unst <= hi, f"J = {np.diag(J)}: count range ({lo}, {hi}), exact {n_unst}")
    else:
        n_val = int(np.sum(s.values.real > 0))
        check(n_val == n_unst, f"J = {np.diag(J)}: unstable count {n_val}, exact {n_unst}")
passed()
