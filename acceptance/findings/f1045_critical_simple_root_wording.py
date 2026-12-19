"""F1045 (r052h2, review r052h_adv 3a, 3b): critical() on the simple Orr-Sommerfeld root
Re_c = 5772.22 with xtol = 1e-15 (below rounding) warned "a multiple root" (0.5.2 candidate), and
with xtol = 1e-14 stated an accuracy 5.9e-12 below the requested 5.8e-11 (the CriticalPoint field
promised at least the requested tolerance). Fix: the multiple-root sentence only when the unsettled
interval is much wider than the first-order estimate; accuracy at least the requested tolerance.
Oracle: the simple root (slope 1.65e-6 per unit of Re, far from zero) and the request itself.
"""
import warnings

from _acceptance import check, passed, start

start(1045, "critical(): a simple root is not called multiple; accuracy >= request")
import conatus as cn  # noqa: E402
from conatus.expert import critical  # noqa: E402

m = cn.problems.native.orr_sommerfeld(Re=6000.0, alpha=1.02056, flow="poiseuille")
P = m.parametric(N=64, over=("Re", "alpha"))
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always")
    cp = critical(P, "Re", bracket=(5000, 7000), xtol=1e-15, values={"alpha": 1.02056})
msgs = [str(w.message) for w in W if "achieved accuracy" in str(w.message)]
check(not any("multiple root" in s for s in msgs), f"xtol 1e-15: {msgs[:1]}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cp = critical(P, "Re", bracket=(5700, 5850), xtol=1e-14, values={"alpha": 1.02056})
acc = getattr(cp, "accuracy", float("nan"))
check(acc >= 1e-14 * abs(cp.value), f"xtol 1e-14: accuracy {acc:.2e} < requested {1e-14 * cp.value:.2e}")
passed()
