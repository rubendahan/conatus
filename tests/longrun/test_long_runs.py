"""Ordinary linear problems over long runs from a rough start, every scheme, every unknown.

Two references, because each is blind to half of the faults (longrun_dense.py):

* the same steps with a dense solve of the same matrices: sees an error of the solve or of the scheme,
  and a pressure that does not belong to the velocity; not a growing mode that the matrices have;
* the eigenvalues of the matrices against closed forms or a finer grid: sees a growing mode that the
  equations do not have (all these problems decay); not the solve, not the scheme."""
import re

import numpy as np
import pytest
from longrun_cases import CASES, FINE, simulation
from longrun_dense import SCHEMES, blocks
from longrun_march import compare

import conatus as cn

NU = 1e-3
#: Relative difference allowed at any step. Unknowns with a time derivative: rounding of 1e4 steps with a
#: well-solved system stays near 1e-11 (heat, N = 32), a solve that loses digits gives 5e-6 and more.
#: Pressure: the dense run gives it as the library does, the mean of the step carried to its end (measured:
#: below 2e-6 at dt = 1e-2, below 4e-5 at 1e-4).
SAME, PRESSURE = 1e-7, 1e-4
#: Double precision itself misses the bar where nu dt is tiny and the unknown is a streamfunction: the matrix
#: is close to the Laplacian alone, and its rounding is the error. Measured on these rows: a dense march with
#: row exchanges in double precision misses the refined reference by 2e-7 to 2.3e-4, the library by the same
#: to two digits, and a refinement of each solve does not reduce it. There the run may be off by this many
#: times what that march is off, computed in the test, and that march by CAP at most.
TIMES, CAP = 3.0, 1e-3
#: Largest coefficient over that of the start: all the problems decay; from noise, coefficients of sound
#: runs reach 3
GROWS = 5.0
#: slowest rate at N = 32 against N = 48, relative, where it is not resolved to 1e-6
RATE = {}
#: Faults of the library that are not corrected yet. The rows are strict: the correction has to remove its
#: line here (its lines in ``faults`` then have no effect and can go too).
OPEN: dict[str, str] = {}


def faults(test, name, scheme="", nu=NU, dt=0.0, steps=0):
    """Open faults that make this row fail."""
    out, product = [], name in ("diffusivity over 55", "diffusivity over 1e4", "viscosity over 1e4")
    if test in ("growth", "rates"):
        return ["variable diffusivity"] * product
    if product and nu * dt * steps >= 1e-3:                  # the false modes have had time to grow
        out.append("variable diffusivity")
    return out


def limited(name, scheme, nu, dt):
    """Rows where double precision misses SAME (see TIMES)."""
    return name.startswith("streamfunction") and (nu * dt < 2e-10 or scheme == "SBDF4" and nu * dt < 2e-7)


def table(test, rows):
    """Parameters with a readable name, and the open ones marked."""
    out = []
    for row in rows:
        row = row if isinstance(row, tuple) else (row,)
        if test == "known":
            _, name, scheme, nu, dt, _, steps = row
            why = faults(test, name, scheme, nu, dt, steps)
        elif test == "run":
            name, scheme, dt, steps = row
            why = faults(test, name, scheme, NU, dt, steps)
        else:
            why = faults(test, *row)
        reason = "; ".join(f"{key}: {OPEN[key]}" for key in why if key in OPEN)
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        name = ", ".join(v if isinstance(v, str) else f"{v:g}" for v in row)
        out.append(pytest.param(*row, id=name, marks=marks))
    return out


def assembled(name, N):
    return [b for b in blocks(simulation(name, NU, N)[0]) if b.X is not None]


def wavenumber(label):
    """Wavenumber, or the degree on the ball ("m=1, l=2")."""
    return float(re.findall(r"=\s*([-\d.eE+]+)", label)[-1])


@pytest.mark.parametrize("N", [24, pytest.param(48, marks=pytest.mark.slow)])
@pytest.mark.parametrize("name", table("growth", [*CASES, *FINE]))
def test_the_matrices_have_no_growing_mode(name, N):
    grow = {}
    for b in assembled(name, N):
        w = b.rates(NU)
        if len(w) and w[0].real > 1e-6 * NU:
            grow[b.label] = float(w[0].real)
    assert not grow, f"{name}, N = {N}: modes that the equations do not have (a tau or a condition): {grow}"


@pytest.mark.parametrize("name", table("rates", CASES))
def test_the_slowest_rates_are_those_of_the_equations(name):
    """Against the closed form where there is one, and against 1.5 times the points: the slowest mode of
    each wavenumber, all blocks together."""
    exact, N = CASES[name][2], 32
    slowest = {n: {} for n in (N, 3 * N // 2)}
    for n, found in slowest.items():
        for b in assembled(name, n):
            w = b.rates(NU)
            if len(w):
                found[b.label] = max(found.get(b.label, w[0]), w[0], key=lambda x: x.real)
    assert slowest[N]
    for label, w in slowest[N].items():
        v = slowest[3 * N // 2][label]
        assert abs(w - v) < RATE.get(name, 1e-6) * max(abs(v), NU), (name, label, w, v)
        if exact is not None:
            s = NU * exact(wavenumber(label))
            assert abs(v - s) < 1e-6 * max(abs(s), NU), (name, label, v, s)


def check(name, scheme, dt, steps, nu=NU, N=32):
    marks = [n for n in (10, 100, 1000, 2000, 5000, 10000) if n <= steps]
    seen, stop = compare(name, scheme, nu, dt, N, marks)
    bar = {(n, v): PRESSURE if v == "p" else SAME for n, err, _, _ in seen for v in err}

    def missed():
        return [f"step {n}: {v} off by {e:.1e}, bar {bar[n, v]:.1e}"
                for n, err, _, _ in seen for v, e in err.items() if not e < bar[n, v]]

    bad = missed()
    if bad and not stop and limited(name, scheme, nu, dt):
        for n, err, _, _ in compare(name, scheme, nu, dt, N, marks, double=True)[0]:
            assert max(err.values()) < CAP, (n, err)
            bar.update({(n, v): max(bar[n, v], TIMES * e) for v, e in err.items()})
        bad = missed()
    size = "; ".join(f"step {n}: {a:.2g}, dense {b:.2g}" for n, _, a, b in seen)
    what = f"{name}, {scheme}, dt = {dt:g}, nu = {nu:g}"
    grows = [n for n, _, _, b in seen if not b < GROWS]
    if grows:
        pytest.fail(f"{what}: this problem decays, and the run grows with a dense solve too, at step "
                    f"{grows[0]}: a mode of the matrices that the equations do not have. Largest coefficient "
                    f"over its start: {size}. {stop}", pytrace=False)
    if bad or stop or not all(a < GROWS for _, _, a, _ in seen):
        pytest.fail(f"{what}: the same matrices with a dense solve do not give this run, so the solve or the "
                    f"scheme is wrong. {'; '.join(bad[:4])}. Largest coefficient over its start: {size}. "
                    f"{stop}", pytrace=False)


#: The faults found in 0.5.2, each by name, at a step where it was seen: never in rotation.
#: (fault, problem, scheme, nu, dt, N, steps)
KNOWN = [
    ("tau of the divergence", "channel, fine horizontal grid", "RK222", 1e-4, 1e-2, 24, 2000),
    ("product with a diffusivity cut at N", "diffusivity over 55", "RK222", 1e-2, 1e-2, 32, 1000),
    ("taus of the clamped streamfunction", "streamfunction, clamped", "RK222", 1e-3, 1e-2, 32, 1000),
    ("taus of the clamped streamfunction", "streamfunction, clamped", "RK443", 1e-3, 1e-2, 32, 1000),
    ("taus of the clamped streamfunction", "streamfunction, clamped", "CNAB2", 1e-3, 1e-2, 32, 1000),
    ("pressure of CNLF2", "convection", "CNLF2", 1e-3, 1e-2, 32, 5000),
    ("solve at a small step", "heat", "RK222", 1e-3, 1e-7, 32, 10000),
    ("solve at a small step", "streamfunction, free", "RK222", 1e-3, 1e-7, 24, 1000),
    ("solve with a strong contrast", "viscosity over 2e4, divided form", "RK222", 1e-4, 1e-4, 32, 2000),
]


@pytest.mark.parametrize("fault, name, scheme, nu, dt, N, steps", table("known", KNOWN))
def test_faults_of_0_5_2(fault, name, scheme, nu, dt, N, steps):
    check(name, scheme, dt, steps, nu, N)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_pressure_that_balances_a_force(scheme):
    """Fluid at rest under the force exp(z) ez: p = exp(z) - sinh(1) at every step, level included (the mean
    pressure of a channel without a force is zero, and hides an error of its level)."""
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(-1, 1)), nu=0.1)
    m.velocity("u")
    m.pressure("p")
    m.given(G=lambda z: np.exp(z))
    m.equations("dt(u) - nu*lap(u) + grad(p) = G*ez", "div(u) = 0")
    m.at("walls", u=0)
    sim = m.simulate((8, 24), scheme=scheme, dt=1e-2)
    sim.initial(u=lambda x, z: np.zeros((2, *np.broadcast_shapes(np.shape(x), np.shape(z)))))
    exact = np.exp(np.ravel(sim.coordinate("z"))) - np.sinh(1.0)
    for step in (10, 100, 500, 1000, 3000):
        sim.run(steps=step - sim.solver.iteration)
        off = {"p": float(np.abs(np.asarray(sim.grid("p")) - exact).max()),
               "u": float(np.abs(np.asarray(sim.grid("u"))).max())}
        assert max(off.values()) < 1e-10, (scheme, step, off)


PROBLEMS = [*CASES, "convection, explicit"]
STEPS = (1e-2, 1e-3, 1e-4)
#: every problem, every scheme and every step at least once
SHORT = [(name, SCHEMES[i % len(SCHEMES)], STEPS[i % 3], 1000) for i, name in enumerate(PROBLEMS)]
SHORT += [("channel", s, 1e-2, 2000) for s in SCHEMES]
#: every problem, every scheme, every step
LONG = [(name, s, dt, 10000) for name in PROBLEMS for s in SCHEMES for dt in STEPS]
THIN = ("heat", "channel", "fourth order, clamped", "fourth order, free", "streamfunction, clamped",
        "streamfunction, free")
LONG += [(name, s, 1e-7, 10000) for name in THIN for s in SCHEMES]


@pytest.mark.parametrize("name, scheme, dt, steps", table("run", SHORT))
def test_run_is_the_one_of_a_dense_solve(name, scheme, dt, steps):
    check(name, scheme, dt, steps)


@pytest.mark.slow
@pytest.mark.parametrize("name, scheme, dt, steps", table("run", LONG))
def test_long_run_is_the_one_of_a_dense_solve(name, scheme, dt, steps):
    check(name, scheme, dt, steps)
