"""Dynamic mode decomposition in a declared inner product (data-driven toolkit).

Pairs (x_j, y_j = x_{j+1}) with time step Δt (declared), product ⟨a, b⟩ = aᴴ W b, W = Fᴴ F.

**Exact DMD** (Schmid 2010; Tu, Rowley, Luchtenburg, Brunton & Kutz 2014), in the F-coordinates:

    F X = U Σ Vᴴ (rank r, declared),  Ã = Uᴴ (F Y) V Σ⁻¹,  Ã w_k = μ_k w_k,
    φ_k = F⁻¹ (F Y) V Σ⁻¹ w_k / μ_k   (exact modes; unit W-norm after scaling),
    ω_k = log(μ_k)/Δt  (principal branch: |Im ω| < π/Δt, aliasing declared).

Exact DMD needs a uniform step: ``times`` given with it must have every step equal to Δt (else
refused), and ``times[0]`` becomes ``DMD.time_origin``, the time of the amplitudes. Options of the
optimized fit (``tol``, ``max_nfev``) are refused with the exact method.

**Residual** of each pair (ResDMD with the linear dictionary, Colbrook & Townsend 2024): with
g_k = V Σ⁻¹ w_k, res_k = ‖F (Y − μ_k X) g_k‖ / ‖F X g_k‖ — the defect of x = X g_k as an eigenvector
of any linear map sending the x_j to the y_j; ≈ rounding for data from a linear system of rank ≤ r.

**Amplitudes** (declared): ``"first"``: b = argmin ‖F(x_0 − Φ b)‖; ``"optimal"``: b minimizing
‖F(X − Φ diag(b) V_μ)‖_F over all snapshots (Jovanović, Schmid & Nichols 2014), V_μ the
Vandermonde matrix μ_k^j.

**Optimized DMD** (``method="optimized"``, Askham & Kutz 2018): variable projection on
min_{ω, B} ‖F X_all − (F Φ B)(e^{ω t_j})‖_F over all snapshots (times may be non-uniform),
started from exact DMD, solved by ``scipy.optimize.least_squares`` in the rank-r POD subspace of
F X_all with declared ``tol`` and ``max_nfev``; reports the relative misfit of the returned
model. The fit runs on times relative to the first one, which ``DMD.time_origin`` records: the
amplitudes are those at that time, ``reconstruct`` takes times on the clock of the data, and shifting
that clock does not change the fit. A model with a non-finite or zero column is refused. Bagging
(BOP-DMD, Sashidhar & Kutz 2022) is not implemented.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ConvergenceError, OptionError
from .norms import DataInnerProduct, array_module, safe_norm, to_host
from .._repr import compact_repr

__all__ = ["DMD", "dmd", "DMD_METHODS", "AMPLITUDES"]

DMD_METHODS = ("exact", "optimized")
AMPLITUDES = ("first", "optimal")

#: sigma_r / sigma_1 below which the requested rank is noted as above the numerical rank of the
#: data (note only: the result is unchanged; declared in ``conatus.tolerances.DECLARED``).
RANK_NOTE_RTOL = 1e-12
#: |mu| below which a DMD eigenvalue is treated as zero: the exact modes Y G / mu are undefined
#: and the call is refused with the count (declared in ``conatus.tolerances.DECLARED``).
ZERO_EIGENVALUE_TOL = 1e-14
#: relative tolerance on the steps of ``times`` given to exact DMD: every step within it of dt,
#: else refused (declared in ``conatus.tolerances.DECLARED``).
TIMES_UNIFORM_RTOL = 1e-9
#: optimized DMD: largest accepted |Jᵀ r| / ‖Z‖² at the end of the variable projection, with the
#: rates scaled by the time span (rates of the unit interval) and the data scaled to order 1. Above
#: it the fit stopped away from a stationary point and is refused (GPT review GL13: a stop on
#: ``xtol`` at gradient 1e-2 was returned; declared in ``conatus.tolerances.DECLARED``).
STATIONARITY_TOL = 1e-6


@dataclass
class DMD:
    __repr__ = compact_repr   # one line, arrays by shape
    eigenvalues: np.ndarray         # μ_k (discrete time)
    omega: np.ndarray               # ω_k = log μ_k / Δt (growth rate + i angular frequency)
    modes: Any                      # n × r, unit W-norm columns (device of the data)
    amplitudes: np.ndarray          # b_k
    residuals: np.ndarray           # res_k (see module doc); NaN for optimized DMD
    dt: float
    rank: int
    method: str
    amplitude_policy: str
    inner_product: DataInnerProduct
    singular_values: np.ndarray
    misfit: float = float("nan")    # ‖F(X − reconstruction)‖_F / ‖F X‖_F over all snapshots
    notes: list[str] = field(default_factory=list)
    time_origin: float = 0.0        # the time at which the amplitudes b_k hold

    @property
    def frequencies(self) -> np.ndarray:
        """Im ω / 2π (cycles per unit time)."""
        return self.omega.imag / (2 * np.pi)

    @property
    def growth_rates(self) -> np.ndarray:
        return self.omega.real

    def reconstruct(self, times) -> Any:
        """Σ_k b_k φ_k e^{ω_k (t − time_origin)} at ``times`` (n × len(times))."""
        xp = array_module(self.modes)
        t = np.asarray(times, float) - self.time_origin
        E = np.exp(np.outer(self.omega, t)) * self.amplitudes[:, None]
        return self.modes @ xp.asarray(E)

    def explain(self) -> str:
        o = np.argsort(-np.abs(self.amplitudes))[:6]
        rows = "; ".join(f"ω = {self.omega[k]:.10g} (|b| {abs(self.amplitudes[k]):.3g}, res "
                         f"{self.residuals[k]:.1e})" for k in o)
        dflt = " (default: least-squares fit of x_0)" if self.amplitude_policy == "first" else ""
        return (f"DMD ({self.method}, rank {self.rank}, Δt = {self.dt:g}, amplitudes "
                f"'{self.amplitude_policy}'{dflt}, {self.inner_product.kind} product): {rows}; "
                f"misfit {self.misfit:.1e}; amplitudes at t = {self.time_origin:g}; principal log (|Im ω| < π/Δt = {np.pi / self.dt:.6g}). "
                + " ".join(self.notes))


def _optimal_amplitudes(FPhi, FX, mu) -> np.ndarray:
    """argmin_b ‖F X − F Φ diag(b) V_μ‖_F (Jovanović et al. 2014, closed form)."""
    m = FX.shape[1]
    Vand = mu[:, None] ** np.arange(m)[None, :]
    G = to_host(FPhi.conj().T @ FPhi)
    P = G * (Vand.conj() @ Vand.T)                   # P_jk = ⟨φ_j, φ_k⟩ Σ_t conj(μ_j^t) μ_k^t
    q = (to_host(FPhi.conj().T @ FX) * Vand.conj()).sum(axis=1)
    return np.linalg.solve(P, q)


def dmd(X, *, dt: float, rank: int, inner_product: DataInnerProduct, amplitudes: str = "first",
        method: str = "exact", Y=None, times=None, tol: float | None = None,
        max_nfev: int | None = None) -> DMD:
    """DMD of the sequence X = [x_0 … x_m] (pairs x_j → x_{j+1}), or of pairs (X, Y).

    ``amplitudes`` (how the amplitudes b are fitted; the modes and eigenvalues do not depend on
    it): declared default ``"first"``, the standard least-squares fit of the first snapshot
    b = argmin ‖F(x_0 − Φ b)‖ (Schmid 2010), valid for sequences and pairs; ``"optimal"`` fits
    every snapshot of a sequence (Jovanović et al. 2014). The choice is printed by ``explain()``.

    ``method="optimized"`` needs ``tol`` and ``max_nfev`` (declared), uses the whole sequence
    (``Y`` not allowed) and optionally non-uniform ``times`` (default: j·Δt, declared by ``dt``).
    The rates are fitted in units of the time span (the result does not depend on the unit of
    time), and a stop whose misfit gradient exceeds ``STATIONARITY_TOL`` is refused.

    ``method="exact"`` uses every option it accepts or refuses it: ``tol`` and ``max_nfev`` (the
    stopping criteria of the optimized fit) are refused; ``times`` must be uniform with step ``dt``
    (relative tolerance ``TIMES_UNIFORM_RTOL``, else refused: exact DMD assumes x_{j+1} = A x_j
    over one Δt), and its first entry becomes ``time_origin``, so ``reconstruct`` takes times on
    the clock of the data. Pairs (X, Y) carry no times: ``times`` is refused with ``Y``.
    """
    if method not in DMD_METHODS:
        raise OptionError(f"method='{method}': expected one of {DMD_METHODS}")
    if amplitudes not in AMPLITUDES:
        raise OptionError(f"amplitudes='{amplitudes}': expected one of {AMPLITUDES}")
    from ..errors import check_real
    check_real(dt, "dt", "dmd()", positive=True)          # audit inputs: "0.1" a bare TypeError
    if tol is not None:
        check_real(tol, "tol", "dmd()", positive=True)    # audit inputs: tol < 0 was accepted
    if method == "exact" and (tol is not None or max_nfev is not None):
        # they were accepted and ignored (they control the optimized fit only)
        given = ", ".join(n for n, v in (("tol", tol), ("max_nfev", max_nfev)) if v is not None)
        raise OptionError(f"dmd(method='exact'): {given} not used by exact DMD",
                          why="tol and max_nfev are the stopping criteria of the optimized "
                              "(variable projection) fit; exact DMD has no iteration",
                          fix="drop them, or method='optimized'")
    if Y is not None and times is not None:
        raise OptionError("dmd(X, Y=..., times=...): pairs (X, Y) carry no times",
                          why="each pair x_j -> y_j is one step dt; times would be ignored",
                          fix="drop times, or pass the snapshot sequence as X alone")
    xp = array_module(X)
    Xall = X
    pairs = Y is not None
    t0 = 0.0
    if times is not None and method == "exact":
        t0 = _exact_times(times, dt, Xall.shape[1])
    if not pairs:
        X, Y = Xall[:, :-1], Xall[:, 1:]
    elif method == "optimized":
        raise OptionError("optimized DMD fits a sequence: pass X only (no Y)")
    elif getattr(Y, "shape", None) != getattr(X, "shape", None):
        # pairs x_j -> y_j: one shape (audit inputs: a bare matmul ValueError)
        raise OptionError(f"dmd(X, Y=...): X {getattr(X, 'shape', None)} and Y "
                          f"{getattr(Y, 'shape', None)} must have one shape (pairs x_j -> y_j)")
    elif amplitudes == "optimal":
        # 'optimal' fits x_j = Φ diag(b) μ^j over a sequence; the columns of X given with Y are
        # pairs, not a sequence (they used to be taken as x_0 ... x_{m-1} without a word)
        raise OptionError("amplitudes='optimal' fits a snapshot sequence: with pairs (X, Y) use "
                          "amplitudes='first' (fit of X[:, 0]), or pass the sequence as X alone")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 1 <= rank <= min(X.shape):
        raise OptionError(f"rank = {rank}: expected an integer 1 <= rank <= {min(X.shape)}")
    if not (bool(xp.isfinite(X).all()) and bool(xp.isfinite(Y).all())):
        raise OptionError("DMD: the snapshots contain NaN or Inf", fix="clean the data first")
    FX, FY = inner_product.half(X), inner_product.half(Y)
    U, s, Vh = xp.linalg.svd(FX, full_matrices=False)
    s_all = to_host(s)
    # zero data used to fail late (NaN, then LinAlgError in eig)
    if not s_all[0] > 0:
        raise OptionError("DMD: the snapshots X are all zero (no dynamics to decompose)",
                          fix="check the data (a field never written, a wrong variable)")
    if not s_all[rank - 1] > 0:
        raise OptionError(f"DMD: rank {rank} exceeds the rank of the snapshots (σ_{rank} = 0)",
                          fix=f"rank <= {int(np.count_nonzero(s_all > 0))}")
    U, s, V = U[:, :rank], s_all[:rank], Vh[:rank].conj().T
    VS = V * xp.asarray(1.0 / s)[None, :]
    At = to_host(U.conj().T @ (FY @ VS))
    mu, Wv = np.linalg.eig(At)
    notes = []
    if s[-1] / s[0] < RANK_NOTE_RTOL:
        notes.append(f"σ_r/σ_1 = {s[-1] / s[0]:.1e}: rank above the numerical rank of the data")
    G = VS @ xp.asarray(Wv)                          # g_k (m × r)
    small = np.abs(mu) < ZERO_EIGENVALUE_TOL
    if small.any():
        raise OptionError(f"{int(small.sum())} DMD eigenvalue(s) μ ≈ 0: exact modes undefined "
                          "(reduce the rank)")
    FPhi = (FY @ G) / xp.asarray(mu)[None, :]
    nrm = safe_norm(FPhi, axis=0)
    FPhi = FPhi / xp.asarray(nrm)[None, :]
    # ResDMD residual with the linear dictionary
    res = safe_norm(FY @ G - (FX @ G) * xp.asarray(mu)[None, :], axis=0) / safe_norm(FX @ G, axis=0)
    omega = np.log(mu.astype(complex)) / dt
    if amplitudes == "first":
        b = to_host(xp.linalg.lstsq(FPhi, FX[:, 0], rcond=None)[0])
    else:
        FXall = inner_product.half(Xall)
        b = _optimal_amplitudes(FPhi, FXall, mu)
    out = DMD(mu, omega, inner_product.unhalf(FPhi), b, res, float(dt), rank, "exact",
              amplitudes, inner_product, s_all, notes=notes, time_origin=t0)
    if pairs:                   # no sequence to reconstruct: the misfit is not defined (NaN)
        out.notes.append("pairs (X, Y): no snapshot sequence, misfit not defined (NaN); the "
                         "residuals res_k measure each pair")
        return out
    FXall = inner_product.half(Xall)
    tt = t0 + np.arange(Xall.shape[1]) * dt
    out.misfit = float(safe_norm(FXall - inner_product.half(out.reconstruct(tt))) / safe_norm(FXall))
    if method == "exact":
        if times is not None:
            out.notes.append(f"times uniform with step dt (checked to {TIMES_UNIFORM_RTOL:g}); "
                             f"amplitudes at t = {t0:g}")
        return out
    out = _optimized(Xall, out, inner_product, times, tol, max_nfev)
    if amplitudes == "first":
        # the declared default is not what the variable projection does: say so
        out.notes.append("amplitudes='first' does not apply to optimized DMD: the variable "
                         "projection fits the amplitudes to every snapshot")
    return out


def _exact_times(times, dt: float, m: int) -> float:
    """The time origin of uniform ``times`` with step ``dt`` (m snapshots); refused otherwise."""
    from .sources import uniform_dt
    t = np.asarray(times, float)
    if t.ndim != 1 or t.size != m:
        raise OptionError(f"times of shape {t.shape}: one entry per snapshot ({m})")
    try:
        step = uniform_dt(t, rtol=TIMES_UNIFORM_RTOL)
    except OptionError as e:
        raise OptionError(f"dmd(method='exact', times=...): {e.message}",
                          why="exact DMD fits one linear map over a fixed step dt; non-uniform "
                              "times used to be ignored (frequencies 2-41 % off)",
                          fix="method='optimized' (tol=..., max_nfev=...) for non-uniform times, "
                              "or resample the data") from None
    if abs(step - dt) > TIMES_UNIFORM_RTOL * dt + 8.0 * np.finfo(float).eps * float(np.abs(t).max()):
        raise OptionError(f"dmd(method='exact'): the step of times ({step:.10g}) differs from "
                          f"dt = {dt:.10g}", fix="one declaration: dt equal to the time step")
    return float(t[0])


def _optimized(Xall, ex: DMD, ip: DataInnerProduct, times, tol, max_nfev) -> DMD:
    """Variable-projection optimized DMD (Askham & Kutz 2018), started from exact DMD."""
    import scipy.optimize as so
    if tol is None or max_nfev is None:
        raise OptionError("optimized DMD needs tol and max_nfev (declared stopping criteria)")
    xp = array_module(Xall)
    FXall = ip.half(Xall)
    t = np.arange(Xall.shape[1]) * ex.dt if times is None else np.asarray(times, float)
    if t.ndim != 1 or t.size != Xall.shape[1]:
        raise OptionError("times must have one entry per snapshot")
    if not np.all(np.isfinite(t)):
        raise OptionError("optimized DMD: the times must be finite")
    # exp(omega t) underflows or overflows on a far clock origin: the
    # basis is taken from the first time, and the data are scaled to order 1, so that the absolute
    # gtol of least_squares does not depend on the units of the data either
    origin = float(t[0])
    with np.errstate(over="ignore"):
        rel = t - origin
    if not np.all(np.isfinite(rel)):
        raise OptionError("optimized DMD: the span of the times overflows the floating-point range")
    # the rates are fitted in units of the time span T (theta = omega T, times rel / T in [0, 1]):
    # the finite-difference steps and the stopping tests of least_squares are then the same for
    # every unit of time (GPT review GL13: at a unit 1e12 the rates were 1e-12, the steps of the
    # finite-difference Jacobian of SciPy >= 1.17 far larger, and the fit stopped 15 % off)
    span = float(np.max(np.abs(rel)))
    span = span if np.isfinite(span) and span > 0 else 1.0
    tau = rel / span
    U, s, Vh = xp.linalg.svd(FXall, full_matrices=False)
    r = ex.rank
    Ur = U[:, :r]
    scale = float(to_host(s)[0])
    Z = to_host(Ur.conj().T @ FXall) / scale         # r × m: data in its POD subspace, of order 1

    def fit(theta):
        om = theta[:r] + 1j * theta[r:]
        with np.errstate(over="ignore", invalid="ignore"):
            E = np.exp(np.outer(tau, om))            # m × r (om: rates of the unit span)
        if not np.all(np.isfinite(E)):               # a trial step beyond the range of the basis
            return om, None, E
        B, *_ = np.linalg.lstsq(E, Z.T, rcond=None)  # r × r (rows: modes)
        return om, B, E

    def resid(theta):
        _, B, E = fit(theta)
        if B is None:
            return np.full(2 * Z.size, 1e8)          # finite and large: the step is rejected
        R = (E @ B - Z.T).ravel()
        return np.concatenate([R.real, R.imag])

    with np.errstate(over="ignore", invalid="ignore"):
        w0 = ex.omega * span
    if not np.all(np.isfinite(w0)):
        raise OptionError("optimized DMD: the exact-DMD start times the time span overflows")
    th0 = np.concatenate([w0.real, w0.imag])
    sol = so.least_squares(resid, th0, xtol=tol, ftol=tol, gtol=tol, max_nfev=max_nfev,
                           method="lm" if 2 * Z.size >= 2 * r else "trf")
    if sol.status <= 0:
        raise ConvergenceError(f"optimized DMD: least_squares did not converge ({sol.message})",
                               fix="raise max_nfev or relax tol")
    # a positive status is a stopping test, not a stationary point: the gradient of the relative
    # misfit in the scaled rates is measured and must be small (GPT review GL13)
    zz = float(np.sum(np.abs(Z) ** 2))
    stat = float(np.linalg.norm(sol.jac.T @ sol.fun)) / zz if zz > 0 else 0.0
    if not np.isfinite(stat) or stat > STATIONARITY_TOL:
        raise ConvergenceError(
            f"optimized DMD: the fit stopped away from a stationary point (|J^T r| / |Z|^2 = "
            f"{stat:.3g} > STATIONARITY_TOL = {STATIONARITY_TOL:g}, rates in units of the time "
            f"span {span:g})", why=f"least_squares stopped with status {sol.status} "
            f"({sol.message}) after {sol.nfev} evaluations; its stopping tests do not establish "
            "a minimum of the misfit", fix="tighten tol, raise max_nfev, or reduce the rank")
    om = (sol.x[:r] + 1j * sol.x[r:]) / span
    _, B, _ = fit(sol.x)
    unusable = ConvergenceError(
        "optimized DMD: the fitted model is not usable (a non-finite parameter or mode, or a mode of "
        "zero amplitude)", why=f"least_squares stopped with status {sol.status} ({sol.message}); its "
        "success flag does not establish a usable model", fix="reduce the rank or check the data")
    if B is None or not (np.all(np.isfinite(om)) and np.all(np.isfinite(B))):
        raise unusable
    # modes: columns of Ur Bᵀ, normalized; amplitudes = their norms. Dividing by the data scale
    # first keeps the norm of a large column representable.
    FPhi = Ur @ xp.asarray(B.T)
    b = safe_norm(FPhi, axis=0)
    if not (np.all(np.isfinite(b)) and np.all(b > 0)):
        raise unusable
    FPhi = FPhi / xp.asarray(b)[None, :]
    dtn = ex.dt
    with np.errstate(over="ignore"):
        mu = np.exp(om * dtn)
    out = DMD(mu, om, ip.unhalf(FPhi), (b * scale).astype(complex), np.full(r, np.nan), dtn, r,
              "optimized", "variable projection", ip, ex.singular_values, float("nan"),
              ex.notes + [f"variable projection: {sol.nfev} evaluations, status {sol.status} "
                          f"({sol.message}), rates fitted in units of the time span {span:g}, "
                          f"stationarity |J^T r| / |Z|^2 = {stat:.1e}; times "
                          f"{'uniform' if times is None else 'given'}, amplitudes at t = {origin:g}"],
              time_origin=origin)
    # the misfit of the returned representation, not of the intermediate factorization
    with np.errstate(over="ignore", invalid="ignore"):
        R = FXall - ip.half(out.reconstruct(t))
    if not bool(xp.all(xp.isfinite(R))):
        raise unusable
    out.misfit = float(safe_norm(R) / safe_norm(FXall))
    return out
