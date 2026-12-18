"""Lot options of dmd() that were accepted and ignored and the unit of time
of optimized DMD (GPT numerical review of 0.5.0, GL13).

Oracles are closed forms independent of Conatus:
- C11: x(t) = 2 Re(v e^{omega t}) with omega = -0.1 +- 2i, a rank-2 linear system;
- GL13: q(t) = e^{-t} sampled at non-uniform times, rate exactly -1 in the original unit, -1/s
  after the change of clock t' = s t.
"""
import numpy as np
import pytest

from conatus.datadriven import DataInnerProduct, dmd
from conatus.errors import ConvergenceError, OptionError

OMEGA = -0.1 + 2j
V = np.array([1.0 + 0.5j, 0.3 - 1.0j])
EUC2 = DataInnerProduct.euclidean(2)


def signal(t):
    """x(t) = 2 Re(v e^{omega t}): exact eigenvalues omega and its conjugate."""
    return 2 * (V[:, None] * np.exp(OMEGA * np.asarray(t))[None, :]).real


def omega_error(d):
    want = np.array([OMEGA, OMEGA.conjugate()])
    return float(max(np.min(np.abs(d.omega - w)) for w in want))


# ---------------------------------------------------------------- C11: exact DMD and times
def test_exact_refuses_nonuniform_times():
    j = np.arange(40.0)
    t = 0.1 * j + 0.04 * np.sin(j)                 # omega came back 1.8e-2 off, silently
    with pytest.raises(OptionError, match="times"):
        dmd(signal(t), dt=0.1, rank=2, inner_product=EUC2, times=t)


def test_exact_refuses_times_whose_step_is_not_dt():
    t = 0.2 * np.arange(40)
    with pytest.raises(OptionError, match="differs from"):
        dmd(signal(t), dt=0.1, rank=2, inner_product=EUC2, times=t)


# 1e3, not 1e4: the decay e^{-0.1 t} underflows to 0 at t = 1e4 (no data left)
@pytest.mark.parametrize("origin", [0.0, 10.0, -3.5, 1e3])
def test_exact_with_shifted_uniform_times_reconstructs_on_the_data_clock(origin):
    dt = 0.1
    t = origin + dt * np.arange(40)
    X = signal(t)
    d = dmd(X, dt=dt, rank=2, inner_product=EUC2, times=t)
    assert d.time_origin == origin
    assert omega_error(d) < 1e-12
    # 0.5.0 kept time_origin = 0: reconstruct(times of the data) was 71 % off at origin 10
    rel = np.abs(d.reconstruct(t) - X).max() / np.abs(X).max()
    assert rel < 1e-10 * max(1.0, abs(origin))
    assert d.misfit < 1e-10 * max(1.0, abs(origin))
    assert "times uniform" in d.explain()


@pytest.mark.parametrize("origin", [1e4, 1e6])
def test_exact_accepts_uniform_times_far_from_zero(origin):
    """Review 17/12 (d): t = origin + j dt stored in floating point has steps spread by eps |t|
    (2e-12 at 1e4), 1.6e-9 of dt = 1e-3 > TIMES_UNIFORM_RTOL: uniform data was refused. The
    steps are now judged on times - times[0] against rtol dt plus the rounding of the times."""
    dt = 1e-3
    j = np.arange(40)
    t = origin + dt * j
    X = signal(dt * j)                               # the same data, on a clock that starts late
    d = dmd(X, dt=dt, rank=2, inner_product=EUC2, times=t)
    assert d.time_origin == origin
    assert omega_error(d) < 1e-6


def test_exact_still_refuses_a_real_jitter_far_from_zero():
    dt, j = 1e-3, np.arange(40)
    t = 1e4 + dt * j + 1e-6 * dt * (j % 2)           # 1e-6 dt, far above eps |t| = 2e-12
    with pytest.raises(OptionError, match="times"):
        dmd(signal(dt * j), dt=dt, rank=2, inner_product=EUC2, times=t)


def test_exact_without_times_is_unchanged():
    t = 0.1 * np.arange(40)
    d = dmd(signal(t), dt=0.1, rank=2, inner_product=EUC2)        # nearby control
    assert d.time_origin == 0.0 and omega_error(d) < 1e-12 and d.misfit < 1e-12


@pytest.mark.parametrize("kw", [dict(tol=1e-10), dict(max_nfev=50), dict(tol=1e-10, max_nfev=50)])
def test_exact_refuses_optimizer_options(kw):
    t = 0.1 * np.arange(40)
    with pytest.raises(OptionError, match="not used by exact DMD"):
        dmd(signal(t), dt=0.1, rank=2, inner_product=EUC2, **kw)


@pytest.mark.parametrize("method", ["exact", "optimized"])
def test_pairs_refuse_times(method):
    t = 0.1 * np.arange(41)
    X = signal(t)
    with pytest.raises(OptionError):
        dmd(X[:, :-1], Y=X[:, 1:], dt=0.1, rank=2, inner_product=EUC2, times=t[:-1],
            method=method, tol=1e-10 if method == "optimized" else None,
            max_nfev=100 if method == "optimized" else None)


def test_optimized_with_nonuniform_times_is_the_control():
    j = np.arange(40.0)
    t = 0.1 * j + 0.04 * np.sin(j)
    d = dmd(signal(t), dt=0.1, rank=2, inner_product=EUC2, method="optimized", times=t,
            tol=1e-12, max_nfev=500)
    assert omega_error(d) < 1e-9
    assert "amplitudes='first' does not apply" in d.explain()


# ---------------------------------------------------------------- GL13: units of time
TAU = np.array([0.0, 0.07, 0.18, 0.32, 0.5, 0.73, 1.0])


@pytest.mark.parametrize("unit", [1e-12, 1e-6, 1.0, 1e3, 1e6, 1e9, 1e12])
@pytest.mark.parametrize("origin", [0.0, 10.0])
def test_optimized_rate_does_not_depend_on_the_unit_of_time(unit, origin):
    q = np.exp(-TAU)[None, :]
    t = (TAU + origin) * unit
    d = dmd(q, dt=TAU[-1] / 6 * unit, rank=1, inner_product=DataInnerProduct.euclidean(1),
            method="optimized", times=t, tol=1e-12, max_nfev=1000)
    # exact rate -1/unit; SciPy 1.17/1.18 returned -0.853+0.091i (in the original unit) at 1e12
    assert abs(d.omega[0] * unit + 1) < 1e-8
    assert d.misfit < 1e-10
    assert np.abs(d.reconstruct(t) - q).max() < 1e-10


@pytest.mark.parametrize("unit", [1.0, 1e12])
def test_optimized_two_modes_and_a_neutral_variable_at_any_unit(unit):
    # two complex modes and a constant: rates -0.1 +- 2i and 0 (closed form)
    j = np.arange(60.0)
    tt = 0.1 * j + 0.03 * np.sin(1.7 * j)
    X = np.vstack([signal(tt), np.ones_like(tt)])
    d = dmd(X, dt=0.1 * unit, rank=3, inner_product=DataInnerProduct.euclidean(3),
            method="optimized", times=tt * unit, tol=1e-12, max_nfev=2000)
    want = np.array([OMEGA, OMEGA.conjugate(), 0.0])
    got = d.omega * unit
    assert max(np.min(np.abs(got - w)) for w in want) < 1e-8


def test_optimized_refuses_a_stop_that_is_not_stationary(monkeypatch):
    # an optimizer that reports success at its starting point: the gradient there is not small
    import scipy.optimize as so
    real = so.least_squares

    def early(fun, x0, **kw):
        sol = real(fun, x0, **kw)
        sol.x = np.asarray(x0, float) + 0.3
        sol.fun = fun(sol.x)
        sol.jac = np.column_stack([(fun(sol.x + h) - fun(sol.x - h)) / 2e-6
                                   for h in 1e-6 * np.eye(len(sol.x))])
        return sol
    monkeypatch.setattr(so, "least_squares", early)
    with pytest.raises(ConvergenceError, match="stationary"):
        dmd(np.exp(-TAU)[None, :], dt=0.1, rank=1, inner_product=DataInnerProduct.euclidean(1),
            method="optimized", times=TAU, tol=1e-12, max_nfev=200)


def test_optimized_reports_stationarity_and_span():
    d = dmd(np.exp(-TAU)[None, :], dt=0.1, rank=1, inner_product=DataInnerProduct.euclidean(1),
            method="optimized", times=TAU * 1e9, tol=1e-12, max_nfev=200)
    text = d.explain()
    assert "stationarity" in text and "time span 1e+09" in text
