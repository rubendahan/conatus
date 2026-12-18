""" (09/12/2026) on 0.5.0: Floquet-Hill on a nonnormal triangular periodic chain.

x' = (diag(d_j + 0.3 cos/sin 2 pi t) + K N) x, N the superdiagonal shift, d = (0.5, 0.25, -0.25,
-0.5), with the base oscillator (a, b) that carries the time dependence. Oracle (independent of
Conatus): the matrix is triangular and the periodic parts integrate to 0 over a period, so the
exponents are exactly d_j (and 0, 0 for the oscillator) whatever K and the order of the variables.
0.5.0 reported fl.leading = 0.50150 - 0.0061i at K = 1e4 and 0.54203 at K = 1e5 (Nh = 12,
targets [0.6], residuals 1e-10 below residual_max, no warning), and the answer depended on the
variable order. Fix: the Hill pencil is balanced (two-sided, per equation and unknown) and the
leading exponent is computed again with a wider window (HILL_NH_DRIFT_TOL).
"""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ResolutionWarning
from conatus.growth.periodic import _hill_balance

D = (0.5, 0.25, -0.25, -0.5)
EXACT = np.array(sorted(set(D) | {0.0}))


def _chain(K, order=None, d=D):
    n = len(d)
    names = [f"x{j}" for j in range(1, n + 1)]
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), w=2 * np.pi, K=K)
    for nm in ["a", "b"] + (order or names):
        m.scalar(nm)
    eqs = ["dt(a)=-w*b", "dt(b)=w*a"]
    for j in range(n):
        osc = ["0.3*a", "0.3*b", "-0.3*a", "-0.3*b"][j % 4]
        eqs.append(f"dt(x{j + 1})=({d[j]!r}+{osc})*x{j + 1}" + (f" + K*x{j + 2}" if j < n - 1 else ""))
    m.equations(*eqs)
    about = {"a": lambda z, t: np.cos(2 * np.pi * t) + 0 * z,
             "b": lambda z, t: np.sin(2 * np.pi * t) + 0 * z}
    about.update({nm: 0 for nm in names})
    return m.linearize(about=about, period=1.0), ("a", "b", *(order or names))


def _hill(K, order, targets, Nh=12):
    lin, fields = _chain(K, order)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        fl = lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6, Nh=Nh,
                         targets=targets)
    return fl, [w for w in wl if issubclass(w.category, ResolutionWarning)]


ORDERS = [None, ["x4", "x2", "x3", "x1"], ["x3", "x1", "x4", "x2"]]


@pytest.mark.parametrize("K", [1.0, 1e2, 1e4, 1e5, 1e6])
@pytest.mark.parametrize("order", ORDERS, ids=["1234", "4231", "3142"])
@pytest.mark.parametrize("targets", [[0.6], [-0.6]])
def test_hill_leading_exponent_of_a_nonnormal_chain_is_exact_at_any_coupling(K, order, targets):
    fl, warned = _hill(K, order, targets)
    # the leading exponent is the exact 0.5, whatever K and the order of the variables
    assert abs(fl.leading - 0.5) < 1e-8, (fl.leading, fl.details)
    assert not warned, [str(w.message) for w in warned]
    # every returned exponent is an exact one (no spurious value with a small residual)
    for mu in fl.mu:
        assert np.min(np.abs(mu.real - EXACT)) < 1e-7 and abs(mu.imag) < 1e-7, (mu, fl.mu)


@pytest.mark.parametrize("K", [1e4, 1e6])
def test_balancing_does_not_depend_on_the_variable_order(K):
    ops = []
    for order in ORDERS:
        lin, fields = _chain(K, order)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ops.append(lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6,
                                   Nh=12, targets=[0.6]))
    lead = [complex(f.leading) for f in ops]
    assert max(abs(x - lead[0]) for x in lead) < 1e-10, lead
    # the balanced coupling is O(1): the scales of the chain unknowns span about K^3
    assert all("balancing" in "".join(f.details) for f in ops)


def test_balance_scales_are_powers_of_two_and_equalise_the_chain():
    lin, fields = _chain(1e4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6, Nh=12,
                         targets=[0.6])
    txt = fl.details["balancing (powers of 2 per equation and unknown)"]
    lo, hi = (int(v) for v in txt.split(" (unknowns)")[0].split(", ")[-1].split(".."))
    # x_j scaled by about K^(j-1) relative to each other: 3 log2(1e4) ~ 40 bits apart
    assert hi - lo >= 30, txt


def test_balance_helper_on_a_diagonal_operator_is_trivial():
    class Op:
        M = np.eye(3)
        L0 = np.diag([1.0, 2.0, 4.0]) * 0
        harmonics = {}
        period = 2 * np.pi
    r, c, _ = _hill_balance(Op)
    assert np.allclose(r * c, 1.0)
    assert np.all(np.log2(r) == np.round(np.log2(r)))


def test_unresolved_window_warns_through_the_drift_check():
    # control of the cross-check: Nh = 1 harmonics truncate the oscillator coupling of a strongly
    # forced scalar (x' = (0.5 + 20 cos 2 pi t + 20 sin 2 pi t) x, exponent 0.5): the leading
    # value moves with Nh
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), w=2 * np.pi)
    for nm in ("a", "b", "x"):
        m.scalar(nm)
    m.equations("dt(a)=-w*b", "dt(b)=w*a", "dt(x)=0.5*x + 20*a*x + 20*b*x")
    lin = m.linearize(about={"a": lambda z, t: np.cos(2 * np.pi * t) + 0 * z,
                             "b": lambda z, t: np.sin(2 * np.pi * t) + 0 * z, "x": 0}, period=1.0)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        fl = lin.floquet(4, k=0.0, fields=("a", "b", "x"), method="hill", tol=1e-12, n_modes=3,
                         Nh=2, targets=[0.6])
    wrong = abs(fl.leading - 0.5) > 1e-6
    warned = any(issubclass(w.category, ResolutionWarning) for w in wl)
    assert (not wrong) or warned, (fl.leading, [str(w.message) for w in wl])
    key = [k for k in fl.details if k.startswith("leading exponent change")]
    assert key and np.isfinite(fl.details[key[0]])


@pytest.mark.parametrize("K", [1.0, 1e4])
@pytest.mark.parametrize("target", [0.0, -0.25, 0.25])
def test_hill_target_exactly_on_an_exponent_is_moved_not_a_raw_arpack_error(K, target):
    # targets=[0.0] (the oscillator's exponent) or a d_j raised SciPy's ArpackError
    # -9999 (singular shifted matrix); the shift is now moved off the exponent and recorded
    lin, fields = _chain(K)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6, Nh=12,
                         targets=[target])
    assert np.min(np.abs(fl.mu - target)) < 1e-8, fl.mu
    assert abs(fl.leading - 0.5) < 1e-8, fl.leading
    for mu in fl.mu:
        assert np.min(np.abs(mu.real - EXACT)) < 1e-7, (mu, fl.mu)
    assert isinstance(fl.details["shifts moved off an exponent"], list)


@pytest.mark.parametrize("target", [0.0, -0.25])
def test_hill_singular_shift_never_reaches_arpack(monkeypatch, target):
    # 0.5.1 wheel acceptance (F835): with the target exactly on an exponent, the singular shifted
    # operator was handed to ARPACK, which passed NaN to LAPACK (OpenBLAS printed "On entry to
    # ZLASCL parameter number 4 had an illegal value" on stdout) before the shift was moved.
    # Oracle: the operator ARPACK receives maps its start vector to a finite vector.
    import scipy.sparse.linalg as sla
    real_eigs, seen = sla.eigs, []

    def eigs(A, *args, **kw):
        v0 = kw.get("v0")
        seen.append(bool(np.all(np.isfinite(A.matvec(v0)))))
        return real_eigs(A, *args, **kw)

    monkeypatch.setattr(sla, "eigs", eigs)
    lin, fields = _chain(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = lin.floquet(4, k=0.0, fields=fields, method="hill", tol=1e-12, n_modes=6, Nh=12,
                         targets=[target])
    assert seen and all(seen), seen
    assert np.min(np.abs(fl.mu - target)) < 1e-8, fl.mu
