"""What a perturbed evaluation measures is not always a rounding (0.5.3): the logarithm of an interpolant
that crosses zero changes branch, 1 / rho is amplified over 13 decades. Neither excuses a tail.

Oracle independent of Conatus: u = sin 3z is the solution, the right-hand side holds the closed form of the
coefficient. A coefficient is accepted without a word only when u is right."""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

import conatus as cn
from conatus.errors import ConatusError, DiscretizationError, UnderResolvedWarning
from conatus.expert import NewtonSolver


def _layer(z, w=0.05):
    return np.tanh((z - 0.5) / w)


def _error(geometry, N, op, rho, coefficient, **par):
    mapped = geometry == "mapped"
    m = cn.Model(cn.MappedBox(x=cn.periodic(6.0), z=cn.between(bottom=0.0, top=1.0)) if mapped else
                 cn.Box(z=cn.walls(0, 0.4, 1) if geometry == "pieces" else cn.walls(0, 1)), name="exact", **par)

    def on_grid(f):
        return (lambda x, z: f(z) + 0 * x) if mapped else (lambda z: f(z))
    m.scalar("u")
    m.given("rho", on_grid(rho))
    m.given("f", on_grid(lambda z: -(9 + coefficient(z)) * np.sin(3 * z)))
    m.equations(f"lap(u) - {op}*u = f")
    m.at("bottom" if mapped else "z=0", u=0)
    m.at("top" if mapped else "z=1", u=float(np.sin(3.0)))
    s = m.solve((12, N) if mapped else (N, N) if geometry == "pieces" else N)
    return float(np.abs(s.grid("u") - np.sin(3 * np.asarray(s.coordinate("z")))).max())


def _verdict(*a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            err = _error(*a, **k)
        except DiscretizationError as e:
            assert "not resolved" in str(e), e
            return "refused", str(e)
    said = any(issubclass(x.category, UnderResolvedWarning) and "cannot be judged" in str(x.message) for x in w)
    return ("warned" if said else "silent"), err


PROFILES = {"stratified": lambda z: np.exp(-10 * z - 2 * _layer(z)), "touching zero": lambda z: 1 + 0.999 * _layer(z),
            "gaussian": lambda z: np.exp(-60 * (z - 0.5) ** 2)}
FUNCTIONS = {"log(rho)": np.log, "rho**(-0.5)": lambda r: r ** -0.5, "sqrt(rho)": np.sqrt}


@pytest.mark.parametrize("geometry", ["mapped", "box"])
@pytest.mark.parametrize("name", list(PROFILES))
def test_a_function_of_an_unresolved_profile_is_never_silently_wrong(name, geometry):
    """On a mapped domain these were accepted without a word, u up to 1 off."""
    rho, seen = PROFILES[name], set()
    for op, fn in FUNCTIONS.items():
        for N in (16, 24, 32):
            try:
                said, err = _verdict(geometry, N, op, rho, lambda z, fn=fn: fn(rho(z)))
            except ConatusError as e:            # the box refuses the function itself
                assert geometry == "box", e
                said, err = "refused", str(e)
            assert said != "silent" or err < 1e-6, (op, N, err)
            seen.add(said)
    assert "refused" in seen


def test_the_refusal_of_a_negative_argument_names_the_given():
    rho = PROFILES["touching zero"]
    said, text = _verdict("mapped", 24, "log(rho)", rho, lambda z: np.log(rho(z)))
    assert said == "refused" and "positive at every grid point" in text and "rho" in text, text


@pytest.mark.parametrize("geometry", ["mapped", "box"])
def test_a_function_of_a_resolved_profile_is_accepted(geometry):
    def rho(z):
        return np.exp(-2 * z)
    for op, fn in FUNCTIONS.items():
        said, err = _verdict(geometry, 32, op, rho, lambda z, fn=fn: fn(rho(z)))
        assert said == "silent" and err < 1e-10, (op, said, err)


def test_a_reciprocal_over_thirteen_decades_is_refused():
    """E / rho with rho = exp(-30 z): a tail of 4e-3 at N = 16."""
    said, _ = _verdict("box", 16, "E/rho", lambda z: np.exp(-30 * z), lambda z: np.exp(30 * (z - 1)),
                       E=float(np.exp(-30.0)))
    assert said == "refused"


@pytest.mark.parametrize("N", [24, 48])
def test_a_step_is_refused(N):
    def ramp(z):
        return np.maximum(z - 0.5, 0.0)
    assert _verdict("box", N, "sign(rho)", ramp, lambda z: np.sign(ramp(z)))[0] == "refused"


@pytest.mark.parametrize("N", [64, 128, 256])
def test_a_product_of_derivatives_keeps_its_verdict(N):
    """Products and squares are polynomials of the data: their rounding, amplified by the derivatives up to
    1e-3 of the coefficient, stays a rounding. T = 300 + exp(-z)."""
    def rho(z):
        return 300 + np.exp(-z)
    for op, value in (("1e-2*rho*dz(dz(rho))", lambda z: 1e-2 * rho(z) * np.exp(-z)),
                      ("dz(rho)*dz(rho)", lambda z: np.exp(-2 * z)), ("dz(dz(rho))**2", lambda z: np.exp(-2 * z))):
        said, err = _verdict("box", N, op, rho, value)
        assert said != "refused" and err < 1e-6, (op, said, err)


@pytest.mark.parametrize("K, D, a, w, Nz", [(30, 30, 1, 0.2, 32), (1, 34, 2, 0.1, 48), (30, 34, 2, 0.1, 48)])
def test_a_derivative_beside_a_quotient_does_not_hide_it(K, D, a, w, Nz):
    """K T'' + E / rho, T = exp(-z), rho over 14 decades: u was 2e-4 to 7e-4 off without a word."""
    E = float(np.exp(-D - a))
    m = cn.Model(cn.MappedBox(x=cn.periodic(6.0), z=cn.between(bottom=0.0, top=1.0)), name="hidden", E=E)

    def log_rho(z):
        return -D * z - a * _layer(z, w)
    m.scalar("u")
    m.given("rho", lambda x, z: np.exp(log_rho(z)) + 0 * x)
    m.given("T", lambda x, z: np.exp(-z) + 0 * x)
    m.given("f", lambda x, z: -(9 + K * np.exp(-z) + E * np.exp(-log_rho(z))) * np.sin(3 * z) + 0 * x)
    m.equations(f"lap(u) - ({K}*dz(dz(T)) + E/rho)*u = f")
    m.at("bottom", u=0)
    m.at("top", u=float(np.sin(3.0)))
    with pytest.raises(DiscretizationError, match="not resolved"):
        m.solve((12, Nz))


@pytest.mark.parametrize("geometry, N", [("box", 64), ("box", 256), ("mapped", 48)])
@pytest.mark.parametrize("op, unit", [("dz(dz(rho)/rho)", 1e-12), ("dz(dz(rho)/rho)", 1.0), ("dz(dz(rho)/rho)", 1e12),
                                      ("lap(log(rho))", 1.0)])
def test_a_coefficient_that_cancels_to_zero_is_accepted(op, unit, geometry, N):
    """dz(dz(rho) / rho) of an exponential density is zero: its rounding is small beside its parts, not itself."""
    said, err = _verdict(geometry, N, op, lambda z: unit * np.exp(-2 * z), lambda z: 0 * z)
    assert said == "silent" and err < 1e-10, (said, err)


@pytest.mark.parametrize("geometry, Ns", [("box", (16, 24, 48, 96)), ("pieces", (24, 64)), ("mapped", (24, 48))])
@pytest.mark.parametrize("op", ["dz(dz(log(rho)))", "lap(log(rho))"])
def test_the_second_derivative_of_a_steep_logarithm_is_accepted(op, geometry, Ns):
    """Zero for rho = exp(-k z). Less a tenth of its variation rho is negative from k = 3 on: what the coefficient
    responds to its data is measured with a smaller change. At k = 12 rho is below the smallest one."""
    for N in Ns:
        for k in (3, 5, 8):
            said, err = _verdict(geometry, N, op, lambda z, k=k: np.exp(-k * z), lambda z: 0 * z)
            assert said == "silent" and err < 1e-11, (N, k, said, err)
        assert _verdict(geometry, N, op, lambda z: np.exp(-12 * z), lambda z: 0 * z)[0] == "refused", N


@pytest.mark.parametrize("name", ["annulus", "disk"])
def test_the_laplacian_of_a_steep_logarithm_is_accepted_on_curved_domains(name):
    """rho = exp(-k (r - 1)) between two circles, lap(log(rho)) = -k / r; exp(-k r^2) on the disk, -4 k. u = r^2."""
    ring = name == "annulus"
    for k in (3, 5, 8, 12):
        def value(r, k=k):
            return -k / r if ring else -4.0 * k + 0 * r
        for N in (24, 48):
            m = cn.Model(cn.Annulus(1.0, 2.0) if ring else cn.Disk(1.0), name="c")
            m.scalar("u")
            if ring:
                m.given(rho=lambda r: np.exp(-k * (r - 1)), f=lambda r: 4 - value(r) * r * r)
            else:
                m.given(rho=lambda r: np.exp(-k * r * r), f=lambda r: 4 - value(r) * r * r)
            m.equations("lap(u) - lap(log(rho))*u = f")
            if ring:
                m.at("inner", u=1.0)
                m.at("outer", u=4.0)
            else:
                m.at("wall", u=1.0)
            if k == 12:
                with pytest.raises(DiscretizationError, match="not resolved"):
                    m.solve((4, N))
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("error", UnderResolvedWarning)
                s = m.solve((4, N))
            assert np.abs(s.grid("u") - np.asarray(s.coordinate("r")) ** 2).max() < 1e-10, (k, N)


@pytest.mark.parametrize("U0", [1e9, 1e10, 1e12])
def test_a_function_of_a_deviation_from_a_large_constant_is_warned_not_refused(U0):
    """exp(rho - U0), rho = U0 + cos(2 z): well conditioned, known to eps U0. A thin layer under the constant
    is never accepted without a word."""
    said, err = _verdict("box", 64, f"exp(rho - {U0!r})", lambda z: U0 + np.cos(2 * z), lambda z: np.exp(np.cos(2 * z)))
    assert said == "warned" and err < 1e-15 * U0, (said, err)
    said, _ = _verdict("box", 32, f"exp(rho - {U0!r})", lambda z: U0 + _layer(z, 0.02), lambda z: np.exp(_layer(z, 0.02)))
    assert said != "silent"


@pytest.mark.parametrize("op, k", [("exp(-34.0)/rho", 34), ("lap(log(rho))", 12), ("dz(dz(log(rho)))", 12)])
def test_what_loses_its_digits_by_itself_stays_refused(op, k):
    """No large constant: the expression amplifies the rounding, 1 / rho at exp(-34 z), the logarithm at exp(-12 z)."""
    said, err = _verdict("mapped", 48, op, lambda z: np.exp(-k * z),
                         lambda z: np.exp(k * (z - 1)) if k == 34 else 0 * z)
    assert said == "refused", (said, err)


OWN = {"quotient": ("1e-3*(1 - tanh({k}*T)**2)/(1 - tanh({k}*T))", lambda s: 1e-3 * (1 + np.tanh(s))),
       "logarithm": ("log(1 - tanh({k}*T))", lambda s: np.log(2) - s - np.logaddexp(s, -s))}


@pytest.mark.parametrize("k", [14, 16])
@pytest.mark.parametrize("form", list(OWN))
@pytest.mark.parametrize("geometry", ["annulus", "box", "mapped"])
def test_an_expression_that_cancels_by_itself_is_refused(geometry, form, k):
    """1 - tanh(k T) with T = (r - 1)^2 loses its digits near T = 1, with no large constant in the data."""
    op, exact = OWN[form]
    if geometry != "annulus":
        said, err = _verdict(geometry, 64, op.format(k=k).replace("T)", "rho)"), lambda z: z * z, lambda z: exact(k * z * z))
        assert said == "refused", (said, err)
        return
    m = cn.Model(cn.Annulus(1.0, 2.0), name="own")
    m.scalar("u")
    m.given(T=lambda r: (r - 1)**2, f=lambda r: 4 - exact(k * (r - 1)**2) * r * r)
    m.equations(f"lap(u) - {op.format(k=k)}*u = f")
    m.at("inner", u=1.0)
    m.at("outer", u=4.0)
    with pytest.raises(DiscretizationError, match="not resolved"):
        m.solve((4, 64))


@pytest.mark.parametrize("U0", [1e3, 1e6, 1e10])
def test_a_constant_beside_an_ill_conditioned_expression_does_not_excuse_it(U0):
    """1 / (rho - U0) with rho = U0 + exp(-20 z) amplifies the rounding of its data; (rho + K) - K hides a layer."""
    said, err = _verdict("box", 48, "exp(-20.0)/(rho - 1e3)", lambda z: 1e3 + np.exp(-20 * z), lambda z: np.exp(20 * (z - 1)))
    assert said == "refused", (said, err)
    said, err = _verdict("box", 32, f"((rho + {U0!r}) - {U0!r})", lambda z: _layer(z, 0.02), lambda z: _layer(z, 0.02))
    assert said != "silent", (said, err)


@pytest.mark.parametrize("op", ["exp(-34.0)/rho", "1e-15*log(rho)", "exp(-20.0)/(rho - 1e3)"])
def test_linear_data_excuse_nothing_either(op):
    """rho = z + 1e-9, and 1e3 + it: nothing resolves the quotient or the logarithm at the wall."""
    offset = 1e3 if "1e3" in op else 0.0
    said, _ = _verdict("box", 48, op, lambda z: offset + z + 1e-9, lambda z: 0 * z)
    assert said == "refused", said


@pytest.mark.parametrize("U0, tol, converges, warned", [
    (1e3, 1e-11, True, 0), (1e6, 1e-8, True, 0), (1e9, 1e-5, True, 1), (1e9, 1e-8, False, 1), (1e12, 2e-2, True, 1)])
def test_a_newton_solve_warns_once(U0, tol, converges, warned):
    """v'' + 0.3 exp(v - U0) = 0: one warning per solve from U0 = 1e9, whatever the number of steps."""
    m = cn.Model(cn.Box(x=cn.walls(-1, 1)), U0=U0)
    m.scalar("v")
    m.equations("dx(dx(v)) + 0.3*exp(v - U0) = 0")
    m.at("walls", v=U0)
    c = m.compile(64, dealias=1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sol = NewtonSolver(c.problem, tol=tol, params={"U0": U0}).solve({c.fields["v"]: lambda x: U0 + 0 * x},
                                                                        require_convergence=False)
    said = sum("cannot be judged" in str(x.message) for x in w)
    assert len(sol.iterations) > 1 and said == warned and sol.converged == converges, (said, sol.explain())


HASHED = """
import json, warnings
import numpy as np
import conatus as cn
said = []
for A in (200., 350., 400., 450.):
    m = cn.Model(cn.Box(z=cn.walls(0, 1)), name="h")
    m.scalar("u")
    m.given("aa", lambda z: A + np.exp(-z))
    m.given("bb", lambda z: A + np.sin(2 * z))
    m.given("f", lambda z: 1 + 0 * z)
    m.equations("lap(u) - sqrt(9 + dz(dz(aa))*dz(dz(bb)))*u = f")
    m.at("walls", u=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m.solve(384)
        except cn.errors.DiscretizationError:
            said.append("refused")
            continue
    said.append("warned" if any("cannot be judged" in str(x.message) for x in w) else "silent")
print(json.dumps(said))
"""


def test_the_verdict_does_not_depend_on_the_hash_seed():
    """Two givens: their noise was drawn in the order of a set, which changes from one process to the next."""
    said = []
    for seed in ("0", "2"):
        r = subprocess.run([sys.executable, "-c", HASHED], env={**os.environ, "PYTHONHASHSEED": seed},
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        said.append(json.loads(r.stdout.splitlines()[-1]))
    assert said[0] == said[1], said
