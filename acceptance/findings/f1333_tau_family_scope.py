"""F1333: exactly which equations have their taus moved to another family by the rule of F1330: C^(2) for a streamfunction, C^(1) for a
beam, C^(4) between two circles.

Oracle: byte equality of the assembled matrices with the rule switched off, over a list of equations. Pass: the listed
fourth-order equations, and only they, have other matrices, and those differ in tau columns alone."""
import warnings

import numpy as np
from _acceptance import check, passed, skipped, start

start(1333, "scope of the tau family: other equations keep their matrices byte for byte")
import conatus as cn  # noqa: E402
from conatus.model import taus  # noqa: E402

if not hasattr(taus, "tau_level"):
    skipped("this version has no such rule")
warnings.simplefilter("ignore")
ON = taus.tau_level
FOUR = ("q = 0", "dz(q) = 0")


def model(geo, eqs, conds, vector=False):
    m = cn.Model(geo, nu=0.3)
    if vector:
        m.velocity("u")
        m.pressure("p")
    else:
        m.scalar("q")
    for u in "gvw":
        if any(u in e for e in eqs) and not vector:
            m.scalar(u)
    m.equations(*eqs)
    if vector:
        m.at("walls", u=0)
    else:
        m.at("walls", *conds)
    return m


box = cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1))
ring = cn.Annulus(0.5, 1.5)
CASES = {
    "heat": (False, box, ("dt(q) - nu*lap(q) = 0",), ("q = 0",)),
    "heat, flux": (False, box, ("dt(q) - nu*lap(q) = 0",), ("dz(q) = 0",)),
    "hyperdiffusion": (False, box, ("dt(q) + nu*lap(lap(q)) = 0",), FOUR),
    "Swift-Hohenberg": (False, box, ("dt(q) - nu*q + lap(lap(q)) + 2*lap(q) + q = -q**3",), FOUR),
    "channel": (False, box, ("dt(u) - nu*lap(u) + grad(p) = -u@grad(u)", "div(u) = 0"), None),
    "heat, annulus": (False, ring, ("dt(q) - nu*lap(q) = 0",), ("q = 0",)),
    "streamfunction": (True, box, ("dt(lap(q)) - nu*lap(lap(q)) = 0",), FOUR),
    "streamfunction, stress-free": (True, box, ("dt(lap(q)) - nu*lap(lap(q)) = 0",), ("q = 0", "dz(dz(q)) = 0")),
    "streamfunction, other unknown evolves": (True, box, ("dt(w) - nu*lap(lap(q)) = 0", "w - lap(q) = 0"), FOUR),
    "streamfunction, in two equations": (True, box, ("dt(lap(q)) - g = 0", "g - nu*lap(lap(q)) = 0"), FOUR),
    "beam": (True, box, ("dt(q) - v = 0", "dt(v) + nu*lap(lap(q)) = 0"), FOUR),
    "hyperdiffusion, annulus": (True, ring, ("dt(q) + nu*lap(lap(q)) = 0",), ("q = 0", "dr(q) = 0")),
    "order six in two equations, annulus": (False, ring, ("dt(q) - lap(lap(g)) = 0", "g - lap(q) = 0"), ("q = 0", "g = 0", "dr(g) = 0")),
}


def matrices(case, rule):
    taus.tau_level = rule
    _moved, geo, eqs, conds = CASES[case]
    pl = model(geo, eqs, conds, conds is None).simulate((8, 24), scheme="RK222", dt=1e-3).plan
    return [pl.matrices(g) for g in pl.groups]


for case, (moved, *_rest) in CASES.items():
    new, old = matrices(case, ON), matrices(case, lambda *a, **k: 0)
    same = all(np.array_equal(a.M.toarray(), b.M.toarray()) and np.array_equal(a.L.toarray(), b.L.toarray())
               for a, b in zip(new, old, strict=True))
    check(same != moved, f"{case}: matrices {'unchanged' if same else 'changed'}")
    if moved:
        for a, b in zip(new, old, strict=True):
            keep = np.ones(a.L.shape[1], bool)
            keep[np.asarray(a.tau_cols)] = False
            check(np.array_equal(a.L.toarray()[:, keep], b.L.toarray()[:, keep])
                  and np.array_equal(a.M.toarray(), b.M.toarray()), f"{case}: more than the tau columns changed")
taus.tau_level = ON
passed(f"{sum(c[0] for c in CASES.values())} of {len(CASES)} equations moved, in tau columns only")
