"""0.5.3: a curved time stepper refuses a level held by rounding.

lap(q) - e q = S with dr(q) = 0 and S of mean 0: q has mean 0. The equilibration that lets an equation
carry any constant also brought the coefficient e of the mean to 1, and the run went on in silence with
the rounding of S over e in q: 2.5e-2 at e = 1e-14, 2.5e2 at 1e-18, for |q| = 0.04. Oracle: closed form."""
import re

import numpy as np
import pytest

import conatus as cn
from conatus.discretize import conditioning
from conatus.errors import RankError
from conatus.timestep import polar

GL, GW = np.polynomial.legendre.leggauss(60)


def centred(f, a, b, d):
    """f minus its mean over a < r < b in d dimensions."""
    r, w = a + (b - a) * (GL + 1) / 2, GW
    return lambda x: f(x) - np.sum(w * f(r) * r**(d - 1)) / np.sum(w * r**(d - 1))


# geometry, wall, N, S(r) and the solution of lap(q) = S, dr(q) = 0, of mean 0
CASES = {
    "disk": (lambda: cn.Disk(1.0), "wall", (8, 16), lambda r: r * r - 0.5,
             centred(lambda r: r**4 / 16 - r * r / 8, 0, 1, 2), 2),
    "annulus": (lambda: cn.Annulus(1.0, 2.0), "walls", (8, 24), lambda r: r * r - 2.5,
                centred(lambda r: r**4 / 16 - 0.625 * r * r + np.log(r), 1, 2, 2), 2),
    "ball": (lambda: cn.Ball(1.0), "wall", (4, 4, 12), lambda r: r * r - 0.6,
             centred(lambda r: r**4 / 20 - r * r / 10, 0, 1, 3), 3),
    "shell": (lambda: cn.Shell(1.0, 2.0), "walls", (4, 4, 24), lambda r: r * r - 93 / 35,
              centred(lambda r: r**4 / 20 - 93 / 210 * r * r - 24 / 35 / r, 1, 2, 3), 3),
}


def wave(d, f):
    """f(r) as a callable of all coordinates."""
    return (lambda phi, r: f(r) + 0 * phi) if d == 2 else (lambda phi, theta, r: f(r) + 0 * phi * theta)


def run(name, e, c=1.0, scheme="SBDF2", momentum="dt(u) - lap(u) = 0"):
    """Relative error of q after 4 steps."""
    geo, wall, N, src, exact, d = CASES[name]
    m = cn.Model(geo())
    m.scalar("u")
    m.scalar("q")
    m.given(S=wave(d, src))
    m.equations(momentum, f"{c!r}*(lap(q) - {e!r}*q) = {c!r}*S")
    m.at(wall, "u = 0", "dr(q) = 0")
    sim = m.simulate(N, scheme=scheme, dt=1e-3)
    sim.initial(u=wave(d, lambda r: 1 - r * r if name in ("disk", "ball") else (r - 1) * (2 - r)))
    sim.run(steps=4)
    qe = np.broadcast_to(exact(np.asarray(sim.coordinate("r"))), np.shape(sim.grid("q")))
    return float(np.max(np.abs(sim.grid("q") - qe)) / np.max(np.abs(qe)))


@pytest.mark.parametrize("scheme,c", [("SBDF2", 1.0), ("SBDF2", 1e9), ("RK222", 1.0)])
@pytest.mark.parametrize("name", list(CASES))
def test_a_level_held_by_rounding_is_refused(name, scheme, c):
    for e in (1e-12, 1e-14, 1e-16, 1e-18, 1e-25):
        with pytest.raises(RankError, match="numerically singular"):
            run(name, e, c, scheme)


@pytest.mark.parametrize("c", [1.0, 1e9])
@pytest.mark.parametrize("name", list(CASES))
def test_a_level_that_holds_runs_and_is_right(name, c):
    """1e-6 and 1e-9: the rounding of S over e is below 3e-5 of q. In between (1e-10, 1e-11) either
    verdict, never a wrong answer in silence."""
    for e in (1e-3, 1e-6, 1e-9):
        assert run(name, e, c) <= 1.5 * e + 3e-5, e
    for e in (1e-10, 1e-11):
        try:
            assert run(name, e, c) <= 3e-4, e
        except RankError:
            pass


@pytest.mark.parametrize("momentum", ["dt(u) - lap(u) = q", "dt(u) - lap(u) = q*u",
                                      "dt(u) - lap(u) = 1000*q"])
def test_whatever_reads_the_level(momentum):
    for e in (1e-13, 1e-16):
        with pytest.raises(RankError, match="numerically singular"):
            run("disk", e, momentum=momentum)


def test_the_device_solver_refuses_an_equilibrated_bucket():
    """The GPU batches factorize the matrix as written, without the rescaling of the host."""
    class Plain:
        pass
    polar.refuse_equilibrated([Plain()], (1, 1))
    with pytest.raises(RankError, match="GPU solver does not"):
        polar.refuse_equilibrated([Plain(), object.__new__(polar._EquilibratedBatch)], (1, 1))


def stratified(name, N, e, c, rho, coefficient, operator="lap(q) - {e}*lap(rho)/rho*q", held=None):
    """Error of q after 4 steps of c (lap(q) - e lap(rho)/rho q) = c S, dr(q) = 0, q = cos(pi (r - 1)) + 1/2;
    ``coefficient``: the closed form of lap(rho)/rho. ``held(r, q, dq, lap q)``: the closed form of another ``operator``."""
    geo, wall, _, _, _, d = CASES[name]
    m = cn.Model(geo())
    m.scalar("u")
    m.scalar("q")

    def q(r):
        return np.cos(np.pi * (r - 1)) + 0.5

    def src(r):
        dq = -np.pi * np.sin(np.pi * (r - 1))
        lap = -np.pi**2 * np.cos(np.pi * (r - 1)) + (d - 1) * dq / r
        return lap - e * coefficient(r, d - 1) * q(r) if held is None else held(r, q(r), dq, lap)
    m.given(rho=lambda r: rho(r), S=lambda r: src(r))
    m.equations("dt(u) - lap(u) = 0", f"{c!r}*({operator.format(e=repr(e))}) = {c!r}*S")
    m.at(wall, "u = 0", "dr(q) = 0")
    sim = m.simulate((4, N) if d == 2 else (4, 4, N), scheme="SBDF2", dt=1e-3)
    sim.initial(u=0)
    sim.run(steps=4)
    return float(np.max(np.abs(sim.grid("q") - q(np.asarray(sim.coordinate("r"))))))


@pytest.mark.parametrize("c", [1.0, 1e9])
@pytest.mark.parametrize("e", [1e-9, 1e-12])
@pytest.mark.parametrize("name", ["annulus", "shell"])
def test_a_level_held_by_a_coefficient_lost_to_rounding_is_refused(name, e, c):
    """rho = exp(-20 (r - 1)): lap(rho)/rho is up to 2e-4 off, and the level with it (9e-3 and 2e-3)."""
    with pytest.raises(RankError, match="numerically singular|rounding of a coefficient"):
        stratified(name, 96, e, c, lambda r: np.exp(-20 * (r - 1)), lambda r, k: 400 - 20 * k / r)


@pytest.mark.parametrize("c", [1e-9, 1.0, 3e4, 1e9])
@pytest.mark.parametrize("rho, coefficient", [
    (lambda r: 1 + r * r, lambda r, k: 2 * (1 + k) / (1 + r * r)),
    (lambda r: np.exp(-5 * (r - 1)), lambda r, k: 25 - 5 * k / r)], ids=["parabola", "exponential"])
@pytest.mark.parametrize("name", ["annulus", "shell"])
def test_a_level_held_by_a_mild_coefficient_runs_and_is_right(name, rho, coefficient, c):
    for N in (48, 96):
        assert stratified(name, N, 1e-9, c, rho, coefficient) <= 3e-5, N


@pytest.mark.parametrize("c", [1e-9, 1.0, 1e9])
@pytest.mark.parametrize("name", ["annulus", "shell"])
def test_the_pressure_gauge_with_a_variable_viscosity_runs_in_every_unit(name, c):
    """c (dt(u) - nu lap(u) + grad(p)) = c F, div(u) = 0: the same velocity for every c."""
    def run(c):
        m = cn.Model(CASES[name][0]())
        m.velocity("u")
        m.pressure("p")
        m.given(nu=lambda r: np.exp(-5 * (r - 1)))
        if name == "annulus":
            m.given(F=lambda phi, r: np.stack([r * (1 - r) + 0 * phi, r * np.cos(phi)]), rank=1)
        else:
            m.given(F=lambda phi, theta, r: np.stack([r * np.sin(theta) + 0 * phi, 0 * r * theta * phi,
                                                      r * r * np.cos(theta) + 0 * phi]), rank=1)
        m.equations(f"{c!r}*(dt(u) - nu*lap(u) + grad(p)) = {c!r}*F", "div(u) = 0")
        m.at("walls", u=0)
        sim = m.simulate((8, 24) if name == "annulus" else (4, 4, 24), scheme="SBDF2", dt=1e-3)
        sim.run(steps=4)
        return np.array(sim.grid("u"))
    ref = run(1.0)
    assert np.max(np.abs(ref)) > 1e-5 and np.max(np.abs(run(c) - ref)) <= 1e-9 * np.max(np.abs(ref))


# forms whose level only e = 1e-9 holds, with their closed form; rho = exp(-D (r - 1)) or 1 + r^2
FORMS = {
    "ratio": ("lap(q) - {e}*lap(rho)/rho*q", None),
    "density": ("lap(q) - {e}*rho*q", lambda r, q, dq, lap, rho, slope: lap - 1e-9 * rho * q),
    "divergence": ("div(rho*grad(q)) - {e}*q", lambda r, q, dq, lap, rho, slope: rho * (lap + slope * dq) - 1e-9 * q),
    "advection": ("lap(q) + dot(grad(rho),grad(q))/rho - {e}*q",
                  lambda r, q, dq, lap, rho, slope: lap + slope * dq - 1e-9 * q)}
PROFILES = {"parabola": (lambda r: 1 + r * r, lambda r: 2 * r / (1 + r * r), lambda r, k: 2 * (1 + k) / (1 + r * r)),
            "exponential": (lambda r: np.exp(-3 * (r - 1)), lambda r: -3 + 0 * r, lambda r, k: 9 - 3 * k / r)}


@pytest.mark.parametrize("profile", list(PROFILES))
@pytest.mark.parametrize("name,form", [(name, form) for name in ("annulus", "shell") for form in FORMS
                                       if (name, form) != ("shell", "divergence")])  # no shell recipe without lap(q)
def test_the_error_that_judges_a_level_is_above_the_true_one(name, form, profile, monkeypatch):
    """Accepted or refused, the number compared with the bound is no smaller than the error of the run."""
    rho, slope, ratio = PROFILES[profile]
    operator, held = FORMS[form]

    def run():
        return stratified(name, 96, 1e-9, 1.0, rho, ratio, operator, held and (
            lambda r, q, dq, lap: held(r, q, dq, lap, rho(r), slope(r))))
    said = []
    for bound in (0.0, np.inf):
        for module in (polar, conditioning):
            monkeypatch.setattr(module, "FORWARD_ERROR_WARN", bound)
        try:
            true = run()
        except RankError as e:
            said.append(float(re.search(r"by about (\S+) of", str(e))[1]))
    # no number: the system is not nearly singular as written, and is not judged
    assert len(said) == 1 or (not said and true < 1e-5), (said, true)
    if said:
        assert true <= 1.5 * said[0] <= 1.0, (true, said)


def test_the_steppers_and_the_direct_solve_count_the_coefficients_with_one_function():
    assert polar.coefficient_error is conditioning.coefficient_error
