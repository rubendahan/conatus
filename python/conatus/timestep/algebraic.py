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
   makes every constant algebraic row hold. When ``d`` leaves each unknown with a time derivative
   unchanged (relative ``START_TOL`` of that unknown's own size with its constant part removed,
   floored at the rounding of that constant, never another's size; an unknown given as zero is
   judged by its rows, each against its terms with the constants removed), the algebraic unknowns not given (``psi`` of
   ``lap(psi) + w = 0`` when only ``w`` is given) are set from it: ``F`` of the first step then
   reads them, and the scheme keeps its order (before: ``psi = 0`` in ``F(X_0)``, first order for
   every scheme); a ``Simulation`` output with ``initial=True`` writes them so computed in its row
   of t0 (Dedalus writes the state as given there). Otherwise the given state violates the rows (a quench ``T_0 = 1`` with ``T = 0``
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

#: relative change of each unknown with a time derivative (on its own size) below which the start
#: correction only fills the algebraic unknowns (rule 2); above it the given state violates the
#: algebraic rows
START_TOL = 1e-10
#: relative residual of the constant algebraic rows above which the initial state is said to
#: violate them (rule 2)
RESIDUAL_TOL = 1e-10
#: floor of a row's own scale relative to the largest row scale (start rule, per row)
ROW_FLOOR = 1e-6
#: rounding of a row or of an unknown carrying an offset, in units of eps times its size with the
#: offset: the start rule judges residuals and corrections against the unknowns with their
#: constant removed (a wall value T0 = 1e10 is not a scale for a fluctuation of 1), floored at
#: this rounding (a wall violation of 1 under T0 = 1e10 passed as
#: consistent, CNAB2 error x700)
OFFSET_ROUNDING = 1000.0
# A basis holds a constant (per component) when the unit field comes back from its coefficients
# to this rounding (4 x OFFSET_ROUNDING eps, ~1e-12): Hermite, Laguerre and curvilinear components
# miss it by O(1); the offset of such an unknown is not removed
UNIT_ROUND_TRIP = 4 * OFFSET_ROUNDING * float(np.finfo(float).eps)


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
        d["Lr"] = host.L.tocsr()[r]
        d["absL"] = abs(d["Lr"])                      # rounding scale of the rows (rule 2)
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
            d["onehot"] = onehot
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
    res = d["G_dev"] - (s.system.L @ X)[r]
    rel, rh, row_scale = _row_violation(s, d, X, res)
    rn = float(rh.max()) if rh.size else 0.0
    if rn == 0.0 or float(rel.max()) <= RESIDUAL_TOL:
        return
    worst = int(np.argmax(rel))
    rn, scale = float(rh[worst]), float(row_scale[worst])    # the most violated row
    a, b = _first_factor(s)
    R = xp.zeros(s.system.n, dtype=s.system.dtype)
    R[r] = b * res
    corr = s._solve_state(a, b, R)
    det = d["det_cols"]
    if det is not None and _fills_only_algebraic(s, d, X, corr):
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


def _offsets(s, d, Xh):
    """Host state vector of the constant part of each unknown of ``Xh``, per component (the
    midrange of each component's grid values, as a constant field), or None when no unknown
    has one.

    Vectors and tensors per component (mean-free per component, review r052j_adv
    R4: a velocity U0 e_x + cos(pi z) e_x with walls U0 e_x passed as consistent from U0 = 1e10,
    the scalar fault). Tau variables, and unknowns whose basis does not hold a
    constant component (Hermite, Laguerre; curvilinear components: checked by a round trip of
    each unit field) keep no offset (zeros): their rows are judged with their whole size."""
    host, plan = _host(s), getattr(s, "plan", None)
    if plan is None or not hasattr(host, "gather_state"):
        return None
    taus = set(getattr(plan, "taus", None) or ())
    units = d.setdefault("_units", {})
    try:
        parts = host.scatter(Xh)
    except Exception:  # noqa: BLE001 -- a batched state: no offset removed
        return None
    out, found = [], False
    for v, c in zip(host.variables, parts, strict=True):
        z = np.zeros(c.shape, dtype=c.dtype)
        try:
            if v in taus or not c.size:
                out.append(z)
                continue
            rank = int(getattr(v, "rank", 0))
            g = np.asarray(plan.to_grid(v.name, c))
            ncomp = int(np.prod(g.shape[:rank])) if rank else 1
            gc = g.reshape(ncomp, -1)
            mids = 0.5 * (gc.real.max(axis=1) + gc.real.min(axis=1))
            if np.iscomplexobj(g):
                mids = mids + 0.5j * (gc.imag.max(axis=1) + gc.imag.min(axis=1))
            if not np.any(mids != 0):
                out.append(z)
                continue
            if v.name not in units:              # unit constant field of each component
                us = []
                for i in range(ncomp):
                    e = np.zeros((ncomp,) + g.shape[rank:])
                    e[i] = 1.0
                    e = e.reshape(g.shape)
                    u = np.asarray(plan._to_coeffs(e, v.domain, rank))
                    back = np.asarray(plan.to_grid(v.name, u))
                    ok = u.size == c.size and back.shape == g.shape and \
                        float(np.max(np.abs(back - e))) <= UNIT_ROUND_TRIP
                    us.append(u.reshape(c.shape) if ok else None)
                units[v.name] = us
            off = z.astype(np.result_type(z.dtype, mids.dtype))
            used = False
            for m, u in zip(mids, units[v.name], strict=True):
                if u is not None and m != 0:
                    off = off + m * u
                    used = True
            out.append(off if used else z)
            found = found or used
        except Exception:  # noqa: BLE001 -- a plan without these views: no offset removed
            out.append(z)
    if not found:
        return None
    try:
        return np.asarray(host.gather_state(out, check_subspace=False))
    except Exception:  # noqa: BLE001 -- e.g. a complex offset in a real system
        return None


def _row_violation(s, d, X, res):
    """(relative residual, |residual|, scale) of each constant algebraic row for state ``X``.

    Rounding scale of each row: the sum of the absolute values of its terms, sum_j |L_rj X_j|
    (a row's own value |L_r X| is not a scale: a wall value sin(pi) = 1.2e-16 of data that
    satisfy u = 0 made a relative residual 1 and a spurious inconsistent start, r051c2).
    Row by row, never across rows (review r051 R2: one scale for all rows let a quench T0 = 1
    pass as consistent next to a decoupled unknown held at 1e10): row r is violated when
    |res_r| > RESIDUAL_TOL * max(|g_r - L_r C|, sum_j |L_rj (X - C)_j|), ``C`` the constant
    part of each scalar unknown (``_offsets``), floored at the rounding of the row with the
    offset, OFFSET_ROUNDING eps max(|g_r|, sum_j |L_rj X_j|) (a wall
    T = T0 = 1e10 was the scale of a violation of 1, judged consistent at 1e-10 of it)."""
    xp = s.xp
    host = (lambda a: a) if xp is np else xp.asnumpy
    Xh = np.asarray(host(X))
    terms = np.asarray(d["absL"] @ np.abs(Xh)).ravel()
    rh = np.abs(np.asarray(host(res))).ravel()
    G = np.asarray(host(d["G_dev"])).ravel() if d["G_dev"].size else np.zeros_like(rh)
    gh = np.abs(G)
    full = np.maximum(gh, terms) if rh.size else rh       # the row's size, offsets included
    C = _offsets(s, d, Xh) if rh.size and "Lr" in d else None
    Xa = np.abs(Xh) if C is None else np.abs(Xh - C)
    if C is None:
        raw = full
    else:
        free_terms = np.asarray(d["absL"] @ Xa).ravel()
        raw = np.maximum(np.abs(G - np.asarray(d["Lr"] @ C).ravel()), free_terms)
    # floor of a row's scale: ROW_FLOOR of the largest row scale among the rows of the same
    # unknowns (rows of modes whose terms are themselves round-off, 1e-12, would otherwise call
    # their rounding a violation: r9, 7I box), never of another unknown's rows (review r051 q03:
    # with one floor for all rows a quench T0 = 1 passed as consistent beside S >= 1e10)
    rv = d.get("row_vars")
    if rh.size and rv is not None and rv.shape[0] == raw.size and rv.shape[1]:
        # per unknown: the largest of its own terms in any row, and of the whole scale of the
        # rows that hold it alone (the whole scale of a row psi'' + c + T = 0 with
        # c = 1e16 made T's floor 1e10, and a wall violation of T of 1 passed at 1e-10 of it)
        alone = rv.sum(axis=1) == 1
        var_top = np.max(np.where(rv & alone[:, None], raw[:, None], 0.0), axis=0)
        oh = d.get("onehot")
        if oh is not None:
            own_terms = (d["absL"].multiply(Xa[None, :]).tocsr() @ oh).toarray()
            var_top = np.maximum(var_top, own_terms.max(axis=0))
        own = np.where(rv, var_top[None, :], np.inf).min(axis=1)         # smallest unknown's
        own = np.where(np.isfinite(own), own, 0.0)
        row_scale = np.maximum(raw, np.maximum(ROW_FLOOR * own, 1e-300))
    elif rh.size:
        top = float(raw.max())
        row_scale = np.maximum(raw, max(ROW_FLOOR * top, 1e-300))
    else:
        row_scale = rh
    if rh.size:                         # the rounding of the row with its offset
        eps = float(np.finfo(Xh.dtype).eps)
        rnd = full
        if rv is not None and rv.shape[0] == raw.size and rv.shape[1]:
            # and of its largest coefficient on the size of its unknowns (D7): a row whose only
            # term is itself round-off (the gauge integ(psi) = 0 of zero-mean data, 4.8e-16) is
            # not its own scale (d03b-O1: relative residual 1, a false InitialDataWarning)
            cols = np.asarray(_host(s).cols_obj)
            sizes = np.zeros(rv.shape[1])
            np.maximum.at(sizes, cols, np.abs(Xh))
            row_size = np.max(np.where(rv, sizes[None, :], 0.0), axis=1)
            lmax = np.asarray(d["absL"].max(axis=1).toarray()).ravel()
            rnd = np.maximum(full, lmax * row_size)
        row_scale = np.maximum(row_scale, OFFSET_ROUNDING * eps * rnd / RESIDUAL_TOL)
    rel = rh / row_scale if rh.size else rh
    return rel, rh, row_scale


def _fills_only_algebraic(s, d, X, corr) -> bool:
    """True when the start correction leaves every unknown with a time derivative unchanged, each
    judged on its own scale.

    An unknown k with nonzero data: max |corr_k| <= START_TOL max |X_k|, and, when it is not
    also below max(START_TOL max |X_k - C_k|, OFFSET_ROUNDING eps max |X_k|), ``C_k`` its
    constant part (``_offsets``), it is judged by its rows (with only the offset in
    the scale, a correction of 1 on T = 1e10 + cos(pi x) passed). Before the correction of all these unknowns was compared with START_TOL times the largest of them
    ALL: a quench T0 = 1 (walls T = 0) beside an unknown held at S >= 1e10, in a model with an
    algebraic unknown (psi'' + c = 0), passed as consistent, with no InitialDataWarning and no
    damped start (CNAB2, RKGFY: order 0.3, error x130). An unknown whose data are zero has no
    scale of its own (never another unknown's): it is judged by its rows instead, each on its
    own scale (``_row_violation``) once the algebraic unknowns are filled from the correction."""
    dif = d["diff_cols"]
    if dif is None:
        return True
    host = (lambda a: a) if s.xp is np else s.xp.asnumpy
    difh = np.asarray(host(dif))
    var = np.asarray(_host(s).cols_obj)[difh]
    Xh = np.asarray(host(X))
    C = _offsets(s, d, Xh)
    xa = np.abs(Xh[difh])
    xf = np.abs(Xh[difh] - C[difh]) if C is not None else xa
    ca = np.abs(np.asarray(host(corr[dif])))
    eps = float(np.finfo(Xh.dtype).eps)
    zero = []
    for k in np.unique(var):
        sel = var == k
        xk, fk, ck = float(xa[sel].max()), float(xf[sel].max()), float(ca[sel].max())
        if xk == 0.0:
            if ck != 0.0:
                zero.append(int(k))
        elif ck > START_TOL * xk:
            return False
        elif ck > max(START_TOL * fk, OFFSET_ROUNDING * eps * xk):
            # small on the size, not on the variation: the size is an offset, and the rounding
            # of the solve is not known here (it can exceed OFFSET_ROUNDING eps of the size, the
            # correction of a constant c = 1e16 beside psi ~ c): judged by its rows, as zero data
            zero.append(int(k))
    if not zero:
        return True
    Xn = X.copy()
    Xn[d["det_cols"]] = X[d["det_cols"]] + corr[d["det_cols"]]
    rel, _rh, _sc = _row_violation(s, d, Xn, d["G_dev"] - (s.system.L @ Xn)[d["rows_dev"]])
    rv = d.get("row_vars")
    rows = (rv[:, zero].any(axis=1) if rv is not None and rv.shape[0] == rel.size
            else np.ones(rel.size, bool))
    return not rows.any() or float(rel[rows].max()) <= START_TOL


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
