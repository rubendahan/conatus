"""Rows and unknowns without a time derivative in the IMEX steps (hunts 6D and 6G).

A row of ``M`` that is zero is an algebraic row: a boundary condition, ``div(u) = 0``, a gauge, a
tau row, a constraint such as ``lap(psi) + w = 0``. An unknown whose columns of ``M`` are zero
(pressure, tau variables, ``psi``) has no time derivative. Three rules:

1. **Constant algebraic rows are imposed at the time of the state each solve computes.** In an
   equation whose right-hand side depends on no unknown and not on the time parameter, a zero row
   of ``M`` is replaced in the solve ``(a M + beta L) X = rhs`` by ``beta g`` (``g``: the row of the
   right-hand side), so that ``L_row X = g`` holds exactly at the new time. Before, the
   Crank--Nicolson multistep schemes and the Runge--Kutta schemes whose tableau has
   ``H[i][0] != 0`` (RKGFY, RKSMR) carried the history ``-b_j L X_j`` on these rows: from an
   initial state that violates them, the wall value flipped sign every step (CNAB1/2, CNLF2,
   RKGFY) or decayed by 0.47 per step (RKSMR), and ``div(u)`` stayed at its initial value. For a
   state that satisfies the rows the change is at the rounding level. Rows of time-dependent
   boundary data keep the rule of ``bc_time`` (``IVPSolver.impose_bc``); rows whose right-hand
   side depends on the unknowns keep the scheme's combination (stated by ``explain()``).

2. **Unknowns that the algebraic rows determine are computed at the start.** At the first step
   after ``set_state``, one solve with the factor of the first step gives the correction ``d`` that
   makes every constant algebraic row hold. When ``d`` leaves the unknowns with a time derivative
   unchanged (relative ``START_TOL``), the algebraic unknowns not given (``psi`` of
   ``lap(psi) + w = 0`` when only ``w`` is given) are set from it: ``F`` of the first step then
   reads them, and the scheme keeps its order (before: ``psi = 0`` in ``F(X_0)``, first order for
   every scheme). Otherwise the given state violates the rows (a quench ``T_0 = 1`` with ``T = 0``
   at the walls, a velocity with ``div(u) != 0``): it is **kept as given** (as in 0.5.0) and the
   first step imposes the rows at its new time (rule 1), which acts as the projection; an
   ``InitialDataWarning`` and ``explain()`` say so with the residual. The solution of such data
   (a sine series for the quench) is the limit ``t -> t0+``: the given values hold in the
   interior, and the mismatch at a wall is a layer of width ``sqrt(kappa (t - t0))`` that only an
   implicit part annihilating stiff modes (``R(infinity) = 0``: SBDF, RK111, RK222, RK443) resolves
   at the scheme's order from the given state (exactly as in 0.5.0). The other schemes (listed in
   ``UNDAMPED``: CNAB1, CNAB2, CNLF2 and RKGFY, ``|R(infinity)| = 1``; MCNAB2, -1/3; RKSMR, 0.47)
   take their first ``DAMP_STEPS`` = 2 steps with ``startup_substeps`` RK443 substeps each
   (L-stable) and start their multistep history after them, so the given state never enters it: a
   start of the kind of Rannacher's (Crank--Nicolson preceded by a few strongly damped steps for
   non-smooth data). Measured against the exact series of the heat equation on an interval and a
   disk (the development test suite): every scheme at its stated order (CN
   family 2); with one damped step CNAB2 and CNLF2 converge irregularly, without any CNAB1/2,
   CNLF2 and RKGFY are O(1) wrong (0.5.0, hunt SG1) or first order with rule 1, MCNAB2 and RKSMR
   first order. Lot projected the state at ``t0`` with the first step's operator instead;
   that projection depends on ``dt`` and put a layer of width ``sqrt(dt)`` into the data, which
   cost every scheme its order (first order for RK443 and SBDF2). Data that
   satisfy the rows are not affected by any of this.

3. **Multipliers are returned at the state's time.** An unknown without time derivative that
   no right-hand side reads, and that no algebraic equation ties to an unknown with a time
   derivative (pressure, the tau variables of evolution equations), is a multiplier: the step
   determines only the combination that acts on the differential rows, ``P = sum_j b_j p_j``
   (CN family, ``sum b_j = 1``) or ``P = sum_k H_sk p_k`` (Runge--Kutta), a mean of ``p`` over the
   step centred ``theta dt`` before the new time (``theta = sum_j j b_j``, or ``1 - sum_k H_sk c_k``;
   1/2 for CNAB1/2, MCNAB2 and every Runge--Kutta scheme of order 2 or more, 1 for CNLF2). The
   value written to the state is ``P`` extrapolated linearly to the new time from the previous
   step's ``P`` (second order), or ``P`` itself on the first step after a new state (first order).
   The unknowns with a time derivative do not depend on the stored multiplier (it is absorbed by
   the solve), so the dynamics are unchanged. SBDF and RK111 collocate at the new time
   (``theta = 0``): unchanged. Before, CNAB1/2, CNLF2 and RKGFY returned ``2 P - p_n``, wrong by
   about 100 % every step, and RK222/RK443/RKSMR the stage value (first order, unstated).
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np

#: relative change of the unknowns with a time derivative below which the start correction only
#: fills the algebraic unknowns (rule 2); above it the given state violates the algebraic rows
START_TOL = 1e-10
#: relative residual of the constant algebraic rows above which the initial state is said to
#: violate them (rule 2)
RESIDUAL_TOL = 1e-10
#: floor of a row's own scale relative to the largest row scale (start rule, per row)
ROW_FLOOR = 1e-6


def _host(s):
    return getattr(s.system, "host", s.system)


def _dev(s, a):
    return a if s.xp is np else s.xp.asarray(a)


def _vars_of(expr, V) -> set:
    return {f for f in expr.free_fields() if f in V} if expr is not None else set()


def info(s) -> dict:
    """Cached classification of the rows and unknowns of solver ``s`` (see module docstring)."""
    d = s.__dict__.get("_alg_info")
    if d is not None:
        return d
    if (not hasattr(s, "_rhs_exprs") or getattr(s, "plan", None) is None
            or getattr(s, "start", "auto") == "as_given"):
        # start='as_given' (the Dedalus convention, from_dedalus translations): no rule
        # applies, every step is the scheme's own combination from the state as given (0.5.0)
        # a solver that shares IVPSolver's steps without its classification of the equations
        # (conatus.distributed.DistributedIVPSolver): the rules are not applied there (stated
        # in the changelog), its steps are unchanged
        d = {"const_eqs": (), "state_eqs": (), "rows": None, "rows_dev": None, "G": None,
             "G_dev": None, "mult_vars": [], "det_vars": [], "tied_free_vars": [],
             "mult_cols": None, "det_cols": None, "diff_cols": None}
        s.__dict__["_alg_info"] = d
        return d
    host = _host(s)
    # the phase profiler wraps M in a proxy (runtime.phases._MatProxy): the matrix it stands for
    M = abs(getattr(host.M, "probed_target", host.M)).tocsr()
    has_mass_row = np.asarray(M.sum(axis=1)).ravel() > 0
    has_mass_col = np.asarray(M.sum(axis=0)).ravel() > 0
    pb = s.plan.problem
    V = list(s.system.variables)
    Vs = set(V)
    tp = getattr(s, "time_parameter", None)
    cols_obj = np.asarray(host.cols_obj)
    massless_var = [not has_mass_col[cols_obj == k].any() for k in range(len(V))]
    eq_vars, eq_massless, const_eqs, const_rows, state_rows = [], [], [], [], []
    for k, eq in enumerate(pb.equations):
        rows = np.asarray(_rows(s, host, k))
        e = s._rhs_exprs[k]
        ev = _vars_of(eq.lhs, Vs) | _vars_of(e, Vs)
        eq_vars.append(ev)
        eq_massless.append(rows.size > 0 and not has_mass_row[rows].any())
        alg = rows[~has_mass_row[rows]] if rows.size else rows
        if alg.size == 0:
            continue
        if e is not None and (set(e.free_fields()) & Vs):
            state_rows.append(k)
            continue
        if e is not None and tp and tp in {p.name for p in e.free_parameters()}:
            continue                                  # time-dependent data: impose_bc / bc_time
        const_eqs.append(k)
        const_rows.append(alg)
    d: dict[str, Any] = {"const_eqs": tuple(const_eqs), "state_eqs": tuple(state_rows)}
    if const_rows:
        r = np.unique(np.concatenate(const_rows))
        params = dict(s.plan.params)
        out = [s._data_rhs_eq(k, params) if (k in const_eqs and s._rhs_exprs[k] is not None)
               else None for k in range(len(pb.equations))]
        # the evaluator returns device arrays on a GPU backend; gather_rhs lays out host arrays
        # (as _setup_fc2d does): without this every GPU solve with constant row data raised at its
        # first step ('s rows on the host system against the v05 GPU evaluator)
        if s.xp is not np:                       # numpy 2 arrays also have .device: test the backend
            out = [None if c is None else s.xp.asnumpy(c) for c in out]
        G = host.gather_rhs(out) if any(o is not None for o in out) else np.zeros(host.n, host.dtype)
        d["rows"], d["rows_dev"] = r, _dev(s, r)
        d["absL"] = abs(host.L.tocsr()[r])            # rounding scale of the rows (rule 2)
        # unknowns each row involves (rows x unknowns, 0/1): the floor of a row's scale is taken
        # among the rows of its own unknowns (review r051 q03), never across unknowns
        sels = getattr(host, "_col_sel", None)
        if sels is not None:
            import scipy.sparse as _sp
            col_var = np.zeros(host.n, dtype=np.int64)
            for k, sel in enumerate(sels):
                col_var[np.asarray(sel)] = k
            onehot = _sp.csr_matrix((np.ones(host.n), (np.arange(host.n), col_var)),
                                    shape=(host.n, len(sels)))
            d["row_vars"] = ((d["absL"] != 0).astype(float) @ onehot).toarray() > 0
        else:
            d["row_vars"] = None
        d["G"], d["G_dev"] = np.asarray(G)[r].copy(), _dev(s, np.asarray(G)[r].copy())
    else:
        d["rows"] = d["rows_dev"] = d["G"] = d["G_dev"] = None
    # multipliers (rule 3) and algebraic unknowns determined by algebraic equations (rule 2)
    rhs_vars = getattr(s, "_rhs_vars", frozenset())
    mult, det, tied_free = [], [], []
    for k, v in enumerate(V):
        if not massless_var[k]:
            continue
        in_alg = [j for j, ev in enumerate(eq_vars) if v in ev and eq_massless[j]]
        tied = any(not massless_var[V.index(w)] for j in in_alg for w in eq_vars[j])
        in_diff = any(v in ev and not eq_massless[j] for j, ev in enumerate(eq_vars))
        if v.name in rhs_vars or tied or not in_diff:
            det.append(k)
            if tied and in_diff and v.name not in rhs_vars:
                tied_free.append(k)
        else:
            mult.append(k)
    d["mult_vars"] = [V[k].name for k in mult]
    d["tied_free_vars"] = [V[k].name for k in tied_free]
    d["det_vars"] = [V[k].name for k in det]
    mc = np.nonzero(np.isin(cols_obj, mult))[0]
    dc = np.nonzero(np.isin(cols_obj, det))[0]
    dif = np.nonzero(~np.isin(cols_obj, mult + det))[0]
    d["mult_cols"] = _dev(s, mc) if mc.size else None
    d["det_cols"] = _dev(s, dc) if dc.size else None
    d["diff_cols"] = _dev(s, dif) if dif.size else None
    s.__dict__["_alg_info"] = d
    return d


def _rows(s, host, k):
    from .integrator import _equation_rows
    return _equation_rows(host, k)


def impose(s, rhs, beta: float):
    """Rule 1 on a right-hand side of shape (n,) or (..., n): the constant algebraic rows set to
    ``beta g`` (``beta = 0``: the tangent's rows, zero)."""
    d = info(s)
    r = d["rows_dev"]
    if r is None:
        return rhs
    rhs[..., r] = beta * d["G_dev"] if beta != 0 else 0
    return rhs


# ---------------------------------------------------------------------------- rule 2 (start)
def start(s) -> None:
    """Rule 2 at the first step after set_state (no-op afterwards)."""
    if not s.__dict__.pop("_start_pending", False):
        return
    d = info(s)
    s._start_note = ""
    r = d["rows_dev"]
    if r is None:
        return
    xp, X = s.xp, s.X
    LX = s.system.L @ X
    res = d["G_dev"] - LX[r]
    # rounding scale of each row: the sum of the absolute values of its terms, sum_j |L_rj X_j|
    # (a row's own value |L_r X| is not a scale: a wall value sin(pi) = 1.2e-16 of data that
    # satisfy u = 0 made a relative residual 1 and a spurious inconsistent start, r051c2)
    # Row by row, never across rows (review r051 R2: one scale for all rows let a quench T0 = 1
    # pass as consistent next to a decoupled unknown held at 1e10): row r is violated when
    # |res_r| > RESIDUAL_TOL * max(|g_r|, sum_j |L_rj X_j|).
    host = (lambda a: a) if xp is np else xp.asnumpy
    Xh = np.asarray(host(X))
    terms = np.asarray(d["absL"] @ np.abs(Xh)).ravel()
    rh = np.abs(np.asarray(host(res))).ravel()
    gh = np.abs(np.asarray(host(d["G_dev"]))).ravel() if d["G_dev"].size else np.zeros_like(rh)
    # floor of a row's scale: ROW_FLOOR of the largest row scale among the rows of the same
    # unknowns (rows of modes whose terms are themselves round-off, 1e-12, would otherwise call
    # their rounding a violation: r9, 7I box), never of another unknown's rows (review r051 q03:
    # with one floor for all rows a quench T0 = 1 passed as consistent beside S >= 1e10)
    raw = np.maximum(gh, terms) if rh.size else rh
    rv = d.get("row_vars")
    if rh.size and rv is not None and rv.shape[0] == raw.size and rv.shape[1]:
        var_top = np.max(np.where(rv, raw[:, None], 0.0), axis=0)        # per unknown
        own = np.where(rv, var_top[None, :], np.inf).min(axis=1)         # smallest unknown's
        own = np.where(np.isfinite(own), own, 0.0)
        row_scale = np.maximum(raw, np.maximum(ROW_FLOOR * own, 1e-300))
    elif rh.size:
        top = float(raw.max())
        row_scale = np.maximum(raw, max(ROW_FLOOR * top, 1e-300))
    else:
        row_scale = rh
    rel = rh / row_scale if rh.size else rh
    rn = float(rh.max()) if rh.size else 0.0
    if rn == 0.0 or float(rel.max()) <= RESIDUAL_TOL:
        return
    worst = int(np.argmax(rel))
    rn, scale = float(rh[worst]), float(row_scale[worst])    # the most violated row
    a, b = _first_factor(s)
    R = xp.zeros(s.system.n, dtype=s.system.dtype)
    R[r] = b * res
    corr = s._solve_state(a, b, R)
    dif, det = d["diff_cols"], d["det_cols"]
    xd = float(xp.max(xp.abs(X[dif]))) if dif is not None else 0.0
    cd = float(xp.max(xp.abs(corr[dif]))) if dif is not None else 0.0
    if det is not None and cd <= START_TOL * max(xd, 1e-300):
        Xn = X.copy()
        Xn[det] = X[det] + corr[det]
        s.X = Xn
        s._start_note = ("Start: the algebraic unknowns " + ", ".join(d["det_vars"])
                         + " were computed at t0 from the given unknowns (algebraic rows "
                           f"residual {rn:.1e} before, rows imposed exactly)")
        return
    from ..errors import InitialDataWarning
    # the given state violates the rows: kept as given (no projection at t0: any projection that
    # holds the rows exactly changes the data in a layer whose width is set by dt, see the module
    # docstring); the first step imposes the rows at its new time (rule 1). A scheme that does
    # not damp stiff modes takes that step with L-stable RK443 substeps (integrator.step).
    damp = getattr(s, "scheme", None) in UNDAMPED and hasattr(s, "_rk_substeps")
    s._start_damp = DAMP_STEPS if damp else 0
    how = (f"its first {DAMP_STEPS} steps are taken with {getattr(s, 'startup_substeps', 2)} RK443 "
           f"substeps each (L-stable), because the implicit part of {s.scheme} does not "
           "annihilate the wall layer of such data, and the multistep history starts after them"
           if damp else "the scheme's implicit part annihilates the wall layer of such data "
                        "(R(infinity) = 0)")
    s._start_note = (f"Start: the initial state violates the algebraic rows (boundary conditions, "
                     f"constraints) by {rn:.2e} (relative {rn / max(scale, 1e-300):.1e}); it is "
                     "kept as given, not projected, and every step imposes the rows at its new "
                     f"time, so the state satisfies them from the first step on; {how}")
    warnings.warn(s._start_note + ". The first steps then carry the layer of the mismatch; give "
                  "initial data that satisfy the boundary conditions and constraints to avoid it.",
                  InitialDataWarning, stacklevel=4)


#: schemes whose implicit part does not annihilate stiff modes (amplification at z = dt *
#: eigenvalue -> infinity: -1 for the trapezoidal rule of CNAB1/2 and RKGFY, modulus 1 for CNLF2,
#: -1/3 for MCNAB2, 0.47 for RKSMR; 0 for SBDF and RK111/222/443): from data that violate the
#: algebraic rows they take DAMP_STEPS damped first steps (rule 2)
UNDAMPED = ("CNAB1", "CNAB2", "CNLF2", "MCNAB2", "RKSMR", "RKGFY")
#: number of first steps taken with RK443 substeps for the schemes of UNDAMPED (one is not
#: enough: CNAB2 and CNLF2 then converge irregularly on the exact series, r051c2 round 1)
DAMP_STEPS = 2


def _first_factor(s) -> tuple[float, float]:
    """(a, b) of the first solve of the next step (its factor is reused, nothing new built)."""
    from .schemes import cn_coefficients, rk_tableau
    if s.order:
        if s.startup == "rk443":
            _A, H, _c = rk_tableau("RK443")
            return 1.0, (s.dt / s.startup_substeps) * H[1][1]
        return 1.0 / s.dt, 1.0                         # SBDF1 start-up step
    if s.family == "cn":
        if s.startup == "rk443" and s._nhist > 1:
            _A, H, _c = rk_tableau("RK443")
            return 1.0, (s.dt / s.startup_substeps) * H[1][1]
        a, b, _c = cn_coefficients("CNAB1") if s._nhist > 1 else s._cn
        return a[0] / s.dt, b[0]
    _A, H, _c = s._rk
    return 1.0, s.dt * H[1][1]


# ---------------------------------------------------------------------------- rule 3 (multipliers)
def theta_cn(b) -> float:
    """Lag (in steps) of the CN step mean sum_j b_j p_j behind the new time: sum_j j b_j."""
    return float(sum(j * bj for j, bj in enumerate(b)))


def theta_rk(H, c) -> float:
    """Lag (in steps) of the RK step mean sum_k H_sk p_k behind the end of the step."""
    s = len(c) - 1
    return float(1.0 - sum(H[s][k] * c[k] for k in range(s + 1)) / c[s])


def active(s) -> bool:
    """Whether solver ``s`` has multiplier columns (rule 3 of the algebraic rows applies)."""
    return info(s)["mult_cols"] is not None


def ext_weight(lag: float, span: float, prev_lag: float) -> float | None:
    """Extrapolation weight of rule 3, w = (t_new - tau) / (tau - tau_prev), from the lags only:
    ``lag = t_new - tau`` of this step, ``prev_lag`` of the previous one, ``span`` the time
    between their new times (the step), so tau - tau_prev = (span - lag) + prev_lag. No absolute
    time enters: a run at constant dt uses one w on every step, as the replayed CUDA graph does
    (run_graph = run bit for bit; before, w was formed from t and changed in its last bits from
    step to step). None when tau does not advance (no extrapolation)."""
    den = (span - lag) + prev_lag
    return lag / den if den > 0 else None


def prev_lag(s, prev) -> float:
    """Lag of the previous step mean (``_mult_prev``); from its time when it was not recorded
    (a checkpoint written before the lags were kept)."""
    lag = prev.get("lag")
    return float(s.t - prev["tau"]) if lag is None else lag


def finish(s, Xnew, P, theta: float, t_new: float, h: float, span: float | None = None):
    """Write the multipliers of ``Xnew`` at the new time from the step mean ``P`` centred at
    ``t_new - theta h``; extrapolated with the previous step's mean when it belongs to the state
    the step started from (same array, same iteration). ``span``: the whole step when ``h`` is
    its last substep (default ``h``)."""
    mc = info(s)["mult_cols"]
    lag = theta * h
    tau = t_new - lag
    prev = s.__dict__.get("_mult_prev")
    w = None
    if prev is not None and prev["X"] is s.X and prev["it"] == s.iteration and theta != 0:
        w = ext_weight(lag, h if span is None else span, prev_lag(s, prev))
    if w is not None:
        Xnew[mc] = P + w * (P - prev["P"])
    else:
        Xnew[mc] = P
    # w: the extrapolation weight used (None: the step mean as is); read by the flow map, whose
    # tangent and adjoint apply the same extrapolation to the map's output (r051c3), and by
    # run_graph, whose captured step applies it (r051c4)
    s.__dict__["_mult_pend"] = {"tau": tau, "lag": lag, "P": P,
                                "order": 2 if w is not None else 1, "w": w}
    return Xnew


def commit(s) -> None:
    """After the step: remember the mean of this step for the next one."""
    pend = s.__dict__.pop("_mult_pend", None)
    if pend is None:
        return
    s._mult_prev = {"tau": pend["tau"], "lag": pend.get("lag"), "P": pend["P"], "X": s.X,
                    "it": s.iteration, "w": pend.get("w")}
    s._mult_order = pend["order"]


def rk_mean(s, stages, H):
    """Step mean of the multipliers over the RK stages, sum_k H_sk p_k (last stage row)."""
    mc = info(s)["mult_cols"]
    sN = len(stages) - 1
    P = None
    for k in range(sN + 1):
        if H[sN][k] != 0:
            term = H[sN][k] * stages[k][mc]
            P = term if P is None else P + term
    return P / sum(H[sN])


#: schemes whose implicit part is the trapezoidal rule on the step (b_0 = b_1 = 1/2 or the
#: leapfrog's 1/2, 0, 1/2; RKGFY's last row H = (1/2, 0, 1/2)): their map multiplies the tau
#: unknowns tied to an algebraic equation by about -1 (item 1)
TRAPEZOIDAL = ("CNAB1", "CNAB2", "CNLF2", "RKGFY")


def neutral_tau_mode(s) -> str:
    """'' or a note: the scheme's step map has an undamped mode (multiplier of modulus 1) in tau
    unknowns that are tied to an algebraic equation (``tau_u2`` of the first-order form
    ``div(u) + tau_p + dot(ez, lift(tau_u2, z, -1)) = 0``), not read by F. Such an unknown is
    not a multiplier in the sense of rule 3 (the algebraic equation ties it to the velocity at
    the new time), so its value is the solve's; the unknowns with a time derivative are not
    affected (the mode has weight below 1e-11 in them), but a tangent map (flow-map jvp, power
    iteration, Lyapunov vectors) or a comparison of whole states sees it."""
    if getattr(s, "scheme", None) not in TRAPEZOIDAL:
        return ""
    tf = info(s).get("tied_free_vars") or []
    if not tf:
        return ""
    return (f"the {s.scheme} step map has an undamped mode (multiplier of modulus 1) in the tau "
            f"unknown(s) {', '.join(tf)}, tied to an algebraic equation (the trapezoidal "
            "implicit part does not damp them); the unknowns with a time derivative are not "
            "affected, but tangent maps and comparisons of whole states are: use MCNAB2, SBDF "
            "or RK222/RK443/RKSMR for tangent dynamics")


def text(s) -> str:
    """explain() lines of the algebraic rows and multipliers ('' when there are none)."""
    if getattr(s, "start", "auto") == "as_given":
        return ("\n  start='as_given' (the Dedalus convention): rows without a time derivative "
                "carried by the scheme's own combination, initial state used as given (not "
                "checked, no damped first steps), multipliers (pressure, taus) as solved; "
                "start='auto' imposes the rows at every new time and returns the multipliers at "
                "the state's time")
    d = info(s)
    out = []
    if d["rows"] is not None:
        out.append(f"algebraic rows: {d['rows'].size} rows without time derivative (boundary "
                   "conditions, constraints, gauges) imposed exactly at the time of each solve")
    if d["state_eqs"]:
        out.append("algebraic rows of equation(s) " + ", ".join(map(str, d["state_eqs"]))
                   + " depend on the unknowns: carried by the scheme's combination (they hold "
                     "at the new time only if the initial state satisfies them)")
    if d["mult_vars"]:
        fam = getattr(s, "family", "")
        if s.order or (fam == "rk" and theta_rk(*s._rk[1:]) == 0):
            how = "solved at the new time (the scheme collocates there: its order)"
        else:
            how = ("the step's mean of the multiplier extrapolated to the new time (second "
                   "order; first order on the first step after a new state, a restart or a "
                   "rejected adaptive step; the flow maps (FlowMap, sim.flowmap) write the step "
                   "mean itself, which does not depend on the input multipliers)")
        # the tau unknowns are counted, not named: their names are compiler machinery (full
        # explain lists the lifts)
        named = [v for v in d["mult_vars"] if not v.startswith("tau_")]
        ntau = len(d["mult_vars"]) - len(named)
        if ntau:
            named.append(f"{ntau} tau unknown{'s' if ntau > 1 else ''}")
        out.append("unknowns without time derivative fixed by the evolution rows (multipliers): "
                   + ", ".join(named) + ": " + how)
    nt = neutral_tau_mode(s)
    if nt:
        out.append(nt)
    note = getattr(s, "_start_note", "")
    if note:
        out.append(note)
    return "".join("\n  " + o for o in out)
