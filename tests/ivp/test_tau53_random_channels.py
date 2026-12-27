"""Stokes flow between plane walls, 400 random cases of fixed seed: no growing mode, and the slowest decay rate
is the exact one where N resolves it. Drawn at random: N (12 to 65), the walls, the viscosity (1e-7 to 10), a factor
on each equation (1e-3 to 1e3), the wavenumber, 2-D or 3-D, no-slip, free-slip or one of each, two forms of the viscous
term. In one case out of three the viscosity is a function of parameters, or holds a given field (constant, or linear in
z), or the walls are those of a mapped domain (flat, or the lower one with a wave). Where the viscosity varies or
the walls are wavy there is no exact rate, and only the absence of a growing mode is asked."""
import numpy as np
import pytest
from scipy.linalg import eig, lu_factor, lu_solve
from scipy.optimize import brentq

import conatus as cn

CHUNK = 40
#: the rate is compared where the wavenumber times half the distance is at most this fraction of N
RESOLVED = 0.25


def exact_rate(k, h, nu, bc):
    """Slowest mode exp(-nu (k^2 + q^2) t) in the plane of k: the wall conditions fix q (stream function,
    walls 2 h apart)."""
    if bc == "freeslip":
        q = np.pi / (2 * h)
    elif bc == "noslip":                        # even stream function: q tan(q h) = -k tanh(k h)
        a = k * h
        q = brentq(lambda s: a * np.tanh(a) * np.cos(s) + s * np.sin(s), np.pi / 2, np.pi, xtol=1e-14) / h
    else:                                       # odd about the free-slip wall, distance 2 h: q cot = k coth
        a = 2 * k * h
        q = brentq(lambda s: s * np.cos(s) - a / np.tanh(a) * np.sin(s), np.pi, 1.5 * np.pi, xtol=1e-14) / (2 * h)
    return -nu * (k * k + q * q)


def nearest(M, L, shift):
    """The eigenvalue of s M + L nearest to ``shift``, by inverse iteration on the equilibrated matrix:
    QZ on these unscaled pencils (factors 1e-3 to 1e3, SI lengths) returns the slowest one of 1e5 times
    larger others to a few digits only."""
    s0 = shift * (1 + 1e-4)
    A = L + s0 * M
    r = 1 / np.abs(A).max(axis=1)
    c = 1 / np.abs(r[:, None] * A).max(axis=0)
    lu = lu_factor(r[:, None] * A * c)
    B = r[:, None] * M * c
    v = np.random.default_rng(0).standard_normal(len(A)) + 0j
    for _ in range(8):
        v = lu_solve(lu, B @ v)
        v /= np.linalg.norm(v)
    w = lu_solve(lu, B @ v)
    return s0 - 1 / np.vdot(v, w)


def draw(seed):
    r = np.random.default_rng(seed)
    N, a = int(r.integers(12, 66)), float(r.uniform(-3, 3))
    h, nu = float(10 ** r.uniform(-3, 2)), float(10 ** r.uniform(-7, 1))
    fa, fb = (float(10 ** r.uniform(-3, 3)) for _ in range(2))
    three = bool(r.random() < 0.3)
    bc = ("noslip", "freeslip", "mixed")[int(r.integers(3))]
    k = np.sqrt(float(10 ** r.uniform(-0.5, 5)) * nu * fa * N ** 3 / (fb * h)) / h / 3
    k = min(k, 60 / h) if r.random() < 0.8 else k
    visc = ("nu*lap(u)", "div(nu*grad(u))")[int(r.integers(2))]
    return N, a, h, nu, fa, fb, three, bc, float(k), visc


# the viscosity nu written with parameters, and with a given field rho of value 2
PARAMETERS = {"sqrt(Pr/Ra)": lambda nu: dict(Pr=0.7, Ra=0.7 / nu ** 2), "1/Re": lambda nu: dict(Re=1 / nu),
              "Ra**-0.5": lambda nu: dict(Ra=nu ** -2), "sqrt(Pr)/sqrt(Ra)": lambda nu: dict(Pr=7.0, Ra=7.0 / nu ** 2),
              "2*exp(-s)": lambda nu: dict(s=-np.log(nu / 2)), "(a + b)**2": lambda nu: dict(a=0.3 * nu ** 0.5, b=0.7 * nu ** 0.5)}
GIVEN = ("nu/2*rho", "2*nu/rho", "nu*sqrt(rho/2)", "nu*exp(rho - 2)", "nu*(3 - rho)")
KINDS = ("parameters", "given field", "mapped walls")


def case(seed):
    """(the plan, the kind of the viscosity and of the walls or "", N, h, nu, bc, 3-D, whether the exact rate is known)"""
    N, a, h, nu, fa, fb, three, bc, k, visc = draw(seed)
    kind = "" if seed % 3 else KINDS[seed // 3 % 3]
    more = np.random.default_rng((seed, 1))
    par, given, exact, wave = dict(nu=nu), {}, True, 0.0
    if kind == "parameters":
        text = list(PARAMETERS)[more.integers(len(PARAMETERS))]
        par = PARAMETERS[text](nu)
        visc = visc.replace("nu", f"({text})")
    elif kind == "given field":
        text, varies = GIVEN[more.integers(len(GIVEN))], bool(more.random() < 0.3)
        slope, exact = (0.5 / h if varies else 0.0), not varies
        given["rho"] = lambda z: 2 + slope * (z - a - h)
        visc = visc.replace("nu", f"({text})")
    elif kind:                                      # one system for every wavenumber: few points, no-slip
        wave = float(more.choice([0.0, 0.01]))
        N, three, bc = min(N, 16 if wave else 28), False, "noslip"
        kh = float(10 ** more.uniform(-0.5, 0.7))
        k = kh / h
        nu = fb * h * kh ** 2 / (fa * N ** 3 * float(10 ** more.uniform(-0.5, 4)))
        par, exact = dict(nu=nu), wave == 0
    axes = {"x": cn.periodic(2 * np.pi / k), "z": cn.walls(a, a + 2 * h)}
    if three:
        axes = {"x": axes["x"], "y": cn.periodic(2 * np.pi / k * 1.3), "z": axes["z"]}
    if kind == "mapped walls":
        axes["z"] = cn.between(bottom=lambda x: a + wave * h * np.cos(k * x), top=a + 2 * h)
        m = cn.Model(cn.MappedBox(**axes), **par)
    else:
        m = cn.Model(cn.Box(**axes), **par)
    m.velocity("u")
    m.pressure("p")
    if given:
        m.given(**given)
    m.equations(f"{fa!r}*(dt(u) - {visc} + grad(p)) = 0", f"{fb!r}*div(u) = 0")
    m.at("bottom", u=cn.free_slip if bc == "freeslip" else 0)
    m.at("top", u=0 if bc == "noslip" else cn.free_slip)
    Nx = 16 if wave else 8                          # the map is resolved
    plan = m.simulate((8, 6, N) if three else (Nx, N), scheme="RK222", dt=1e-2 * h * h / nu).plan
    return plan, kind, k, N, h, nu, bc, three, exact


def top_rates(seed):
    """[(wavenumber, largest real part, median modulus, exact rate or None, eigenvalue nearest to it, resolved,
    eigenvalue nearest to the largest one of QZ)] per horizontal wavenumber (all together on a mapped domain)"""
    plan, kind, k, N, h, nu, bc, three, known = case(seed)
    out, mapped = [], kind == "mapped walls"
    for g in [None] if mapped else plan.groups:
        A = plan.matrices(g)
        M, L = A.M.toarray(), A.L.toarray()
        w, V = eig(-L, M)
        size = np.linalg.norm(M @ V, axis=0) / (np.linalg.norm(M) * np.linalg.norm(V, axis=0))
        w = w[np.isfinite(w) & (size > 1e-10)]
        if mapped:                                  # the mean flow diffuses alone, and is the slowest
            kh, slowest = k, -nu * (np.pi / (2 * h)) ** 2
        else:
            kh = float(np.sqrt(sum(float(getattr(i, "k", 0)) ** 2 for i in g)))
        if kh > 0 and w.size:
            top, middle = w.real.max(), np.median(np.abs(w))
            if not known:
                out.append((kh, top, middle, None, None, False, None))
                continue
            exact = exact_rate(kh, h, nu, bc)
            if three:                           # the component normal to the plane of k diffuses alone
                q = {"noslip": np.pi / 2, "freeslip": 0.0, "mixed": np.pi / 4}[bc] / h
                exact = max(exact, -nu * (kh * kh + q * q))
            near = nearest(M, L, exact)
            slow = nearest(M, L, w[np.argmax(w.real)])
            if mapped:                              # compared with the slowest rate of all
                slow = slow - slowest + exact
            out.append((kh, top, middle, exact, near, kh * h <= RESOLVED * N, slow))
    return out


@pytest.mark.parametrize("chunk", [0, *(pytest.param(i, marks=pytest.mark.slow) for i in range(1, 400 // CHUNK))])
def test_no_growing_mode_and_exact_decay(chunk):
    grow, wrong, compared = [], [], 0
    for seed in range(chunk * CHUNK, (chunk + 1) * CHUNK):
        for k, top, size, exact, near, resolved, slow in top_rates(seed):
            if top > 1e-11 * size:
                grow.append((seed, k, top))
            elif resolved:
                compared += 1
                error = abs(near - exact) / abs(exact)
                # and no mode slower than the exact one: QZ alone is off by 1e-2 in places
                if error > 1e-6 or slow.real > exact + 1e-6 * abs(exact):
                    wrong.append((seed, k, error, slow.real / exact - 1))
    assert not grow
    assert not wrong
    assert compared >= CHUNK // 4
