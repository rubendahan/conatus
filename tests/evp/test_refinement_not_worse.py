"""least_stable() refines the computed eigenpair at unchanged parameters: the pair returned is never worse than
the computed one. References: the slow modes are pure diffusion, rate = -(diffusivity) (pi^2 + k^2) / (factor of the
time derivative), by hand."""
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import CorrectnessWarning

P2 = np.pi ** 2
# (factor of the time derivative, diffusivity) of six scalars whose rates agree to 1e-4, each in its own units
SLOW = [(3088765717449.207, 1.8547098198976404e-06), (5.745577330542862e+22, 34503.78378048363),
        (2.694956242320665e+21, 1618.2392137826832), (8.019139109628091e+16, 0.04815249006695629),
        (842333236.8073003, 5.057984975751345e-10), (2.6362828725782847e+19, 15.830077644144518)]
FAST = (114117662991.1448, 4227473.656727363)
UNITS = [1.0, 2e-9, 5.926e-18, 1e6]                # time units: |s| from 6e-24 to 1


def _lead(run):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = run()
    return out, [str(w.message) for w in rec if issubclass(w.category, CorrectnessWarning)]


def _six(unit):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), g=1.0)
    names = ["T"] + [f"c{j}" for j in range(6)]
    for q in names:
        m.scalar(q)
    m.eigenvalue("s", growth="real")
    m.equations(f"s*({FAST[0] * unit!r}*T) = g*({FAST[1]!r})*dz(dz(T))",
                *[f"s*({a * unit!r}*{q}) = g*({d!r})*dz(dz({q}))"
                  for q, (a, d) in zip(names[1:], SLOW, strict=True)])
    m.at("walls", *[f"{q} = 0" for q in names])
    return m, max(-d * P2 / (a * unit) for a, d in SLOW)


@pytest.mark.parametrize("N,fine", [(48, 72), (24, 36)])
@pytest.mark.parametrize("unit", UNITS)
def test_six_close_slow_modes_in_their_own_units(unit, N, fine):
    # 0.5 % off without a message in the first unit at N = 48: the refinement gave no eigenvalue at all
    m, exact = _six(unit)
    mode, said = _lead(lambda: m.parametric(N, over="g", drift=fine, drift_tol=1e-6).least_stable(g=1.0))
    assert abs(mode.sigma - exact) <= 1e-10 * abs(exact), (mode.sigma, exact, mode.note)
    assert not said
    if "without Newton refinement" in mode.note:       # six simple eigenvalues: not called multiple
        assert "eigenvalue of multiplicity" not in mode.note


RA, PR, K, TIME = 899.3745427936619, 134.09110278092228, 5.76903954538244, 223735638.2325903
KAPPA = [(1.923475030312142e-11, 5.400665303934754e-06), (1.9234717640948972e-11, 2.465119618686884e-09)]
U = 405659827.79070103


@pytest.mark.parametrize("time", [TIME, 1.0, 8.3e-10, 1e6 * TIME])
def test_dissolved_scalars_of_a_convection_model_in_mixed_units(time):
    # the first unit gave a rate 53 times too large, with a doubtful "possible branch jump" only
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi / K, complex=True), z=cn.walls(0, 1)), Ra=RA * U)
    m.velocity("u")
    m.pressure("p")
    for q in ("T", "C0", "C1"):
        m.scalar(q)
    m.equations(f"{time!r}*dt(u) + 0.00015413368079774745*grad(p) - {PR!r}*lap(u) = {PR!r}*Ra*T*ez", "div(u) = 0",
                f"{time!r}*dt(T) - lap(T) = {1 / U!r}*(u@ez)",
                *[f"{time!r}*dt(C{j}) - {d!r}*lap(C{j}) = {f!r}*(u@ez)" for j, (d, f) in enumerate(KAPPA)])
    m.at("walls", u=0, T=0, C0=0, C1=0)
    lin = m.linearize(about={q: 0 for q in ("u", "p", "T", "C0", "C1")})
    exact = -min(d for d, _ in KAPPA) * (P2 + K ** 2) / time
    mode, _ = _lead(lambda: lin.parametric(24, over="Ra", k=K, drift=36, drift_tol=1e-6).least_stable(Ra=RA * U))
    assert abs(mode.sigma - exact) <= 1e-7 * abs(exact), (mode.sigma, exact, mode.note)


def test_a_spoiled_refinement_is_refused_and_said(monkeypatch):
    """Any refinement that ends elsewhere: the computed pair comes back, with its left vector and a note."""
    import conatus.solvers.parametric as PM
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), g=1.0)
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T = g*dz(dz(T))")
    m.at("walls", "T = 0")
    P = m.parametric(24, over="g")
    newton = PM.ParametricEVP._newton

    def spoiled(self, *a, refine=True, **k):
        mode, jump = newton(self, *a, refine=refine, **k)
        if refine:
            mode.sigma *= 1.005
        return mode, jump
    monkeypatch.setattr(PM.ParametricEVP, "_newton", spoiled)
    mode = P.least_stable(g=1.0)
    assert abs(mode.sigma + P2) < 1e-9 and "without Newton refinement" in mode.note
    assert isinstance(mode.sigma, np.complex128)              # the type of a refined value
    assert abs(P.sensitivity(mode, "g") + P2) < 1e-8          # s = -g pi^2


def test_an_ordinary_refinement_is_kept():
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), g=1.0)
    m.scalar("T")
    m.eigenvalue("s", growth="real")
    m.equations("s*T = g*dz(dz(T))")
    m.at("walls", "T = 0")
    mode = m.parametric(24, over="g").least_stable(g=1.0)
    assert mode.iterations >= 1 and "without Newton refinement" not in mode.note


def test_zero_iterations_are_still_refused():
    from conatus.errors import ConvergenceError
    m, _ = _six(5.926e-18)
    P = m.parametric(24, over="g")
    mode, _ = _lead(lambda: P.least_stable(g=1.0))
    with pytest.raises(ConvergenceError):
        P.track(mode.sigma, mode.x, max_iterations=0, g=1.0)
