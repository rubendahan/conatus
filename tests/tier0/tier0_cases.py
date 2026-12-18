"""Runners shared by the tier-0 tests: a native model built from its strings, its data derived
by the independent oracle ``strmms`` from the same strings, solved (LBVP) or stepped (IVP), and
compared with the exact solution on the library's own grid."""
from __future__ import annotations

import importlib.util
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

import conatus as cn
import strmms as S

X, Y, Z = sp.symbols("x y z", real=True)

#: True on the 0.5.1 integration tree (added conatus.timestep.algebraic): the known
#: failures of master that 0.5.1 fixes are expected only on master (xfail marks per tree).
ON_051 = importlib.util.find_spec("conatus.timestep.algebraic") is not None
PHI, R_, TH = sp.symbols("phi r theta", real=True)


@dataclass
class Case:
    """One cell of the matrix. ``geometry``: zero-argument callable -> cn geometry.
    ``geo``: the oracle's Geo. ``unknowns``: [(name, declaration, exact)], declaration among
    scalar/vector/velocity/pressure. ``equations``/``conditions``: the user's strings, where the
    names in ``data`` ({name: rank}) are forcing or boundary data to be derived."""
    name: str
    geometry: object
    geo: S.Geo
    unknowns: list
    equations: list
    conditions: list = field(default_factory=list)     # [(boundary, text)]
    data: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    givens: dict = field(default_factory=dict)         # {name: sympy expr} (coefficients)
    Ns: tuple = (8, 12, 16, 24)
    tol: float = 1e-10
    ivp: list | None = None                           # IVP form of the equations (steady exact)
    native_givens: dict = field(default_factory=dict)  # {name: value passed to m.given as is}

    def N(self, n):
        return n(self) if callable(n) else n


def _exact(case):
    return {u: e for u, _, e in case.unknowns}


def derive_all(case, texts):
    """{data name: SymPy value} over the equation texts and the condition texts."""
    ex = _exact(case)
    out = {}
    for text in texts:
        out.update(S.derive(case.geo, text, ex, case.data, case.params, case.givens))
    missing = set(case.data) - set(out)
    assert not missing, f"oracle could not place data {missing}"
    return out


def build_model(case, equations):
    m = cn.Model(case.geometry(), name=case.name, **case.params)
    for u, kind, _ in case.unknowns:
        getattr(m, kind)(u)
    for g, e in case.givens.items():
        m.given(**{g: case.native_givens.get(g, None) or S.native_callable(e, case.geo)})
    texts = list(equations) + [c for _, c in case.conditions]
    vals = derive_all(case, texts)
    cond_data = set()
    for b, c in case.conditions:
        for n in case.data:
            if re.search(rf"\b{n}\b", c):
                cond_data.add(n)
    for n, v in vals.items():
        if n in cond_data and case.geo.kind == "cart":
            # Cartesian wall data: the trace on its wall (a function of the other coordinates)
            b = next(b for b, c in case.conditions if re.search(rf"\b{n}\b", c))
            cname, where = case.geo.boundaries[b]
            v = v.subs(case.geo.sym[cname], sp.nsimplify(where)) if not isinstance(v, sp.MatrixBase) \
                else v.applyfunc(lambda a: a.subs(case.geo.sym[cname], sp.nsimplify(where)))
        # curved wall data: the full field, the native layer takes its exact trace
        kw = {"rank": 1} if case.data[n] == 1 else {}
        m.given(**{n: S.native_callable(v, case.geo, keep_all=case.data[n] == 1)}, **kw)
    m.equations(*equations)
    for b, c in case.conditions:
        m.at(b, c)
    return m


def errors_on(obj, case, t=None):
    grids = S.mesh([obj.coordinate(c) for c in case.geo.names])
    out = {}
    for u, kind, e in case.unknowns:
        num = obj.grid(u)
        ex = S.evaluate(e, case.geo, grids, t)
        out[u] = S.rel_err(num, np.broadcast_to(ex, np.shape(num)))
    return out


def solve_lbvp(case, n):
    m = build_model(case, case.equations)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = m.solve(case.N(n))
    return errors_on(sol, case), sol


def step_ivp(case, n, scheme="SBDF2", dt=0.05, steps=20):
    m = build_model(case, case.ivp)
    sim = m.simulate(case.N(n), scheme=scheme, dt=dt)
    init = {u: S.native_callable(e, case.geo, keep_all=True)
            for u, kind, e in case.unknowns if kind != "pressure"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.initial(**init)
        sim.run(steps=steps)
    return {u: v for u, v in errors_on(sim, case).items()
            if dict((a, k) for a, k, _ in case.unknowns)[u] != "pressure"}, sim


def report(tag, case, Ns, errs):
    rows = " ".join(f"N={n}:{max(e.values()):.2e}" for n, e in zip(Ns, errs))
    print(f"\nMMS|{tag}|{case.name}|{rows}")
    S.record(kind="mms", tag=tag, case=case.name, Ns=[str(n) for n in Ns], errs=errs)


def assert_spectral(case, errs, tag):
    worst = [max(e.values()) for e in errs]
    assert np.all(np.isfinite(worst)), (tag, case.name, errs)
    assert worst[-1] < case.tol, (tag, case.name, worst)
    if worst[0] > 1e3 * case.tol:                      # resolved at the coarse N: no decay to show
        assert worst[-1] < 1e-3 * worst[0], (tag, case.name, worst)
