"""Fast checks of the D0.5 invariance harness itself (tests/invariance/harness.py): the string
rewritings, the physical maps, the word reader and the judgement, on synthetic records."""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

import harness as H
from tier0_cases import Case, Z

G = H.S.Geo("cart", ["z"], {"z": (0, 1)}, {"bottom": ("z", 0), "top": ("z", 1)})


def _ic(kind="LBVP", **run):
    case = Case("t", lambda: None, G, [("u", "scalar", sp.exp(Z)), ("v", "scalar", Z ** 2)],
                ["lap(u) - u - u(z=1) = f", "dz(v) - u = g"],
                [("bottom", "u = gb"), ("top", "dz(u) + 2*u = gt"), ("bottom", "v = gv")],
                {"f": 0, "g": 0, "gb": 0, "gt": 0, "gv": 0},
                ivp=["dt(u) - lap(u) + u = -f", "dz(v) - u = g"] if kind == "IVP" else None)
    return H.ICase("t", kind, case, 16, run=dict(run))


def test_unit_rewrites_every_occurrence_and_traces():
    v = H.t_unit(_ic(), 1e12)
    assert v.case.equations[0] == "lap((u/1000000000000.0)) - (u/1000000000000.0) - (u(z=1)/1000000000000.0) = f"
    assert v.case.conditions[1] == ("top", "dz((u/1000000000000.0)) + 2*(u/1000000000000.0) = gt")
    assert v.phys["u"] == (1e12, 0.0)
    assert sp.simplify(v.case.unknowns[0][2] - 10 ** 12 * sp.exp(Z)) == 0
    # the oracle derives the same data from the rewritten strings
    b = _ic().case
    base = H.derive_all(b, b.equations + [t for _, t in b.conditions])
    new = H.derive_all(v.case, v.case.equations + [t for _, t in v.case.conditions])
    assert all(sp.simplify(base[k] - new[k]) == 0 for k in base)


def test_offset_linear_shifts_the_exact_solution_and_keeps_the_strings():
    ic = _ic()
    v = H.t_offset(ic, 1e9)
    assert v.case.equations == ic.case.equations
    assert sp.simplify(v.case.unknowns[0][2] - sp.exp(Z) - 10 ** 9) == 0
    assert v.phys["u"] == (1.0, 1e9)
    assert v.offset_ratio == 1e9 / H._variation(sp.exp(Z), ic)
    # a literal wall value cannot follow the shift: the transform does not apply
    ic.case.conditions[0] = ("bottom", "u = 0")
    assert H.t_offset(ic, 1e3) is None


def test_offset_nlbvp_rewrites_the_strings_and_the_guess():
    ic = _ic("NLBVP", guess={"u": sp.exp(Z) + Z})
    v = H.t_offset(ic, 1e6)
    assert v.case.equations[0].startswith("lap((u - 1000000.0))")
    assert sp.simplify(v.run["guess"]["u"] - (sp.exp(Z) + Z + 10 ** 6)) == 0
    assert ic.run["guess"]["u"] == sp.exp(Z) + Z            # the base is untouched


def test_unit_then_offset_maps_back_to_physical_values():
    v = H.apply(_ic(), "offset1e9+unit1e12")
    a, c = v.phys["u"]
    u_phys = np.array([1.0, 2.0])
    stored = a * (u_phys + 1e9)
    assert np.allclose(H._physical(v, "u", stored), u_phys, rtol=0, atol=1e-3)


def test_time_unit_and_eigenvalue_unit():
    v = H.t_tunit(_ic("IVP", dt=0.1, steps=3), 1e-12)
    assert v.case.ivp[0].startswith("1000000000000.0*dt(u)") and v.run["dt"] == 0.1 / 1e-12
    e = _ic("EVP", eig=("s", "real"))
    e.case.equations = ["s*u = lap(u) + sin(u)"]
    assert H.t_tunit(e, 1e6).case.equations == ["(s/1000000.0)*u = lap(u) + sin(u)"]
    assert H.t_tunit(_ic(), 2.0) is None


def test_spectator_copies_the_condition_kinds():
    v = H.t_spectator(_ic(), (1e8, 1e12))
    assert v.case.equations[-1] == "lap(wsp) - 100000000.0*wsp = hsp"
    assert ("top", "dz(wsp) + 2*wsp = gt_sp") in v.case.conditions
    assert {"gb_sp", "gt_sp", "hsp"} <= set(v.case.data)
    assert v.unknown_names() == ["u", "v"]
    assert sp.simplify(v.case.unknowns[-1][2] - 10 ** 12 * sp.exp(Z)) == 0


def test_permute_refine_eqscale():
    ic = _ic()
    p = H.t_permute(ic)
    assert [u for u, _, _ in p.case.unknowns] == ["v", "u"] and p.case.equations[0].startswith("dz(v)")
    r = H.t_refine(ic, 1)
    assert r.N == 17 and not r.exact
    g2 = H.S.Geo("cart", ["x", "z"], {"x": (0, 2 * sp.pi), "z": (0, 1)}, {"bottom": ("z", 0), "top": ("z", 1)})
    ic2 = H.ICase("t2", "LBVP", Case("t2", None, g2, [("u", "scalar", Z)], ["lap(u) = f"]), (16, 12))
    assert H.t_refine(ic2, 1).N == (18, 13)                 # Fourier sizes stay even
    assert H.t_refine(H.ICase("t3", "LBVP", _ic().case, {"z": (8, 8)}), 1).N == {"z": (9, 9)}
    s = H.t_eqscale(ic, 1e-12)
    assert s.case.equations[0] == "1e-12*(lap(u) - u - u(z=1)) = 1e-12*(f)"


def test_skip_and_combinations():
    ic = _ic()
    ic.skip = ("offset*",)
    assert H.apply(ic, "offset1e3") is None and H.apply(ic, "offset1e6+refine") is None
    assert all(n in H.TRANSFORMS for c in H.COMBOS for n in c)


def test_words_ignore_spectator_clauses_and_numbers():
    ic = H.t_spectator(_ic(), (1.0, 1.0))
    text = ("resolution check: UNDER-RESOLVED, wsp along z: tail 1e-3 (N = 16); u along z: tail 2e-2\n"
            "resolution check: not judged, below 1e-10 of the largest unknown: wsp\n"
            "resolution check: not sampled off the grid: given hsp along r; given g_sp_r1 along r")
    w = H.words_of(text, ic)
    assert "UNDER-RESOLVED" in w and not any(x.startswith("not judged") for x in w)
    assert "not sampled off the grid" not in w
    # the same skip naming a case unknown is a word of the case (-4)
    w = H.words_of("resolution check: not judged, below 1e-10 of the largest unknown: u", ic)
    assert w == {"not judged: not judged, below # of the largest unknown"}
    # a statement about the whole solution is kept even when it names the spectator
    assert H.words_of("largest spectral tail 1e-14 (wsp along z), below SOLVE_TAIL_TOL", ic) == \
        {"below SOLVE_TAIL_TOL"}
    assert H.words_of("Newton: NOT converged in 3", ic) == {"NOT converged"}
    assert H.words_of("Newton: converged in 3", ic) == {"converged"}


def test_warning_keys():
    ic = H.t_spectator(_ic(), (1.0, 1.0))

    class W:
        category = UserWarning

        def __init__(self, m):
            self.message = m
    # a warning about the spectator alone is its own; one about u keeps u, whatever wsp adds
    assert H._warn_key(W("the solution is under-resolved: wsp along z: tail 1e-3 (N = 16)"), ic) is None
    k1 = H._warn_key(W("the solution is under-resolved: u along z: tail 1e-3 (N = 16)"), ic)
    k2 = H._warn_key(W("the solution is under-resolved: wsp along z: tail 2e-2; u along z: tail 1e-2"), ic)
    assert k1 == k2 == "UserWarning: the solution is under-resolved [u]"


def _rec(words=(), warns=(), ans=1.0, err=None):
    return H.Record("t", set(words), set(warns), {}, {}, {"u": np.array([0.0, ans])}, err)


def test_judge_outcomes():
    ic = _ic()
    base = _rec({"below SOLVE_TAIL_TOL"})
    assert H.judge(ic, base, _rec({"below SOLVE_TAIL_TOL"})).outcome == "ok"
    assert H.judge(ic, base, _rec({"below SOLVE_TAIL_TOL"}, ans=1.1)).outcome == "silent"
    # a resolution claim withdrawn explicitly ("not judged", no warning lost) is not a flip (main's
    # rule 18/12); gaining a claim with it still is
    assert H.judge(ic, base, _rec({"not judged"})).outcome == "loud"
    assert H.judge(ic, base, _rec({"not judged", "converged"})).outcome == "flip"
    assert H.judge(ic, base, _rec({"UNDER-RESOLVED"}, {"UnderResolvedWarning: x [u]"})).outcome == "loud"
    assert H.judge(ic, base, _rec(err="RankError: x")).outcome == "refused"
    # a warning lost is a changed status word
    wbase = _rec({"UNDER-RESOLVED"}, {"UnderResolvedWarning: x [u]"})
    assert H.judge(ic, wbase, _rec({"not judged"})).outcome == "flip"
    # refine is judged against the exact solution
    r = H.t_refine(ic, 1)
    b, v = _rec(), _rec(ans=5.0)
    b.oracle, v.oracle = 1e-12, 1e-12
    assert H.judge(r, b, v).outcome == "ok"
    v.oracle = 1e-3
    assert H.judge(r, b, v).outcome == "silent"
    assert H.judge(ic, wbase, _rec({"UNDER-RESOLVED"}, {"UnderResolvedWarning: x [u]"}, ans=1.1)).outcome == "silent"
    # N + 1: a data warning may come and go while the unknowns stay warned; not the unknown's own
    r1 = H.t_refine(ic, 1)
    two = _rec({"UNDER-RESOLVED", "INPUT DATA"}, {"UnderResolvedWarning: x [u]", "UnderResolvedWarning: y [f]"})
    assert H.judge(r1, two, wbase).outcome == "loud"
    assert H.judge(r1, two, _rec({"not judged"}, {"UnderResolvedWarning: y [f]"})).outcome == "flip"
    # the rounding of an offset is allowed
    o = H.t_offset(ic, 1e12)
    assert H.judge(o, base, _rec({"below SOLVE_TAIL_TOL"}, ans=1 + 1e-5)).outcome == "ok"
    assert math.isinf(H.answer_diff(base, H.Record("t", set(), set(), {}, {}, {}, None)))


def test_tables_are_well_formed():
    assert len({k for k, _ in H.WORDS}) == len(H.WORDS)
    for key, kinds, get, bins in H.NUMBERS:
        assert set(kinds) <= {"LBVP", "IVP", "EVP", "NLBVP"} and list(bins) == sorted(bins)
    for cg, tg, og, rx, pid in H.KNOWN:
        assert pid and og in ("silent", "flip", "refused", "base-refused", "*")
        H.re.compile(rx)


def test_known_is_strict(monkeypatch):
    """A KNOWN row that no failure of a complete campaign matched is reported stale (the
    campaign's conftest fails the session with these messages)."""
    assert H.unmatched_known(range(len(H.KNOWN))) == []
    # the rules on a row of its own: the real rows go as their findings are fixed
    monkeypatch.setattr(H, "KNOWN", [*H.KNOWN, ("ivp/*", "*", "refused", r"numerically singular", "sample")])
    sig = "lost=[] gained=[] lostw=[] neww=[] error=IVP system a M + b L (x) is numerically singular"
    i = H.known_index("ivp/heat_decay", "eqscale(0,1e+12)", "refused", sig)
    assert i is not None and H.KNOWN[i][4] == "sample"
    msgs = H.unmatched_known(set(range(len(H.KNOWN))) - {i})
    assert msgs == ["KNOWN row sample (ivp/*, *, refused) no longer matches: remove it or the fix "
                    "regressed"]
    assert H.known_index("ivp/heat_decay", "eqscale(0,1e+12)", "ok", sig) is None


def test_the_verdict_of_a_mode_is_compared_not_the_list_of_explain():
    """A spectator's modes push an unresolved mode of the case out of the six that explain() lists: no finding as long as
    the mode keeps its verdict, a flip when it does not."""
    ic = _ic("EVP")
    base, var = _rec(), _rec()
    base.modes = tuple((complex(-k), k == 6) for k in range(1, 9))
    var.modes = tuple(sorted([*base.modes, *((complex(-k - 0.5), False) for k in range(1, 9))], key=lambda x: -x[0].real))
    assert H.judge(ic, base, var).outcome == "ok"
    var.modes = tuple((s, False) for s, _ in var.modes)
    v = H.judge(ic, base, var)
    assert v.outcome == "flip" and v.gained == {"mode -6+0j: unresolved -> resolved"}
