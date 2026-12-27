"""Nonlinear flows over 12000 steps, judged by what is known exactly and never by a stored result.

* a steady solution of the Navier-Stokes equations kept up by a force: a fixed point of every scheme,
  so the run must come back to it, pressure included, and stay there;
* the energy budget (rate of change = input - dissipation) at each output, with the integrals and the
  derivatives computed here;
* a wave on a rotating sphere with an exact phase, an exact decay and an exact angular momentum;
* a laminar state below its energy limit: the energy of any disturbance decays at a known rate at least."""
import warnings

import numpy as np
import pytest
from longrun_limits import poiseuille, rayleigh
from numpy.polynomial import chebyshev as C

import conatus as cn

pytestmark = pytest.mark.slow

STEPS = 12000
#: largest difference from the steady solution, relative (velocity, pressure)
STEADY = 1e-8
#: budget defect over the input of energy; the rate of change is a centred difference over two steps
BUDGET = 1e-3


class Mean:
    """Volume means of grid data on (x periodic, z between walls): Fourier and Chebyshev series fitted
    here, products summed on Gauss points."""

    def __init__(self, sim, length, a, b):
        self.z = (2 * np.asarray(sim.coordinate("z")).ravel() - (a + b)) / (b - a)
        self.k, self.scale = 2 * np.pi / length, 2 / (b - a)
        self.s, w = np.polynomial.legendre.leggauss(2 * len(self.z))
        self.w = w / 2

    def parts(self, f):
        """(f, df/dx, df/dz) at (4 nx, Gauss points)."""
        c = C.chebfit(self.z, f.T, len(self.z) - 1)
        out = []
        for d, deriv in ((c, 0), (c, 1), (C.chebder(c) * self.scale, 0)):
            v = C.chebval(self.s, d)                             # (nx, Gauss points)
            h = np.fft.rfft(v, axis=0)
            h = h * (1j * self.k * np.arange(len(h))[:, None])**deriv
            if f.shape[0] % 2 == 0:
                h[-1] = 0                                        # the highest wavenumber is not represented
            out.append(np.fft.irfft(h, 4 * f.shape[0], axis=0) * 4)
        return out

    def __call__(self, f):
        return float(f.mean(axis=0) @ self.w)


def flow(length, a, b, eqs, wall, temperature=False, given=None, **params):
    m = cn.Model(cn.Box(x=cn.periodic(length), z=cn.walls(a, b)), **params)
    m.velocity("u")
    m.pressure("p")
    if temperature:
        m.scalar("T")
    if given:
        m.given(**given)
    m.equations(*eqs)
    m.at("walls", **wall)
    return m


def start(sim, **values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.initial(check=False, **values)
    return sim


def eddy(x, z, k=1.0, size=1.0):
    """Velocity that is free of divergence and zero on the walls -1 and 1."""
    return size * np.array([-4 * z * (1 - z * z) * np.cos(k * x), k * (1 - z * z)**2 * np.sin(k * x)])


# ---------------------------------------------------------------------------- a steady forced flow
A, P0 = 0.3, 0.2


def cell_force(nu):
    """Force of the steady flow u = A (g' cos x, g sin x), p = P0 z sin x, with g = (1 - z^2)^2."""
    def shapes(z):
        return (1 - z * z)**2, -4 * z * (1 - z * z), -4 + 12 * z * z, 24 * z

    def fx(x, z):
        g, g1, g2, g3 = shapes(z)
        return (A * A * np.sin(x) * np.cos(x) * (g * g2 - g1 * g1) + P0 * z * np.cos(x)
                - nu * A * np.cos(x) * (g3 - g1))

    def fz(x, z):
        g, g1, g2, _ = shapes(z)
        return A * A * g * g1 + P0 * np.sin(x) - nu * A * np.sin(x) * (g2 - g)
    return {"fx": fx, "fz": fz}


FORCED = ("dt(u) - nu*lap(u) + grad(p) = -u@grad(u) + fx*ex + fz*ez", "div(u) = 0")


@pytest.mark.parametrize("scheme", ["RK222", "RK443", "SBDF2", "SBDF3", "CNAB2", "MCNAB2", "CNLF2"])
def test_a_forced_steady_flow_is_kept(scheme):
    nu = 0.1                             # the slowest disturbance falls by exp(-29) in 4000 steps
    m = flow(2 * np.pi, -1, 1, FORCED, {"u": 0}, given=cell_force(nu), nu=nu)
    s = start(m.simulate((16, 24), scheme=scheme, dt=3e-2),
              u=lambda x, z: eddy(x, z, size=A) + eddy(x, z, 2.0, 0.05))
    x, z = np.meshgrid(np.ravel(s.coordinate("x")), np.ravel(s.coordinate("z")), indexing="ij")
    u, p = eddy(x, z, size=A), P0 * z * np.sin(x)
    for n in (4000, 8000, STEPS):                                # the disturbance is gone by the first
        s.run(steps=4000)
        far = {"u": np.abs(s.grid("u") - u).max() / A, "p": np.abs(s.grid("p") - p).max() / P0}
        assert max(far.values()) < STEADY, f"{scheme}, step {n}: {far}"


# ---------------------------------------------------------------------------- energy budgets
def dissipation(mean, u):
    return sum(mean(d * d) for c in u for d in mean.parts(c)[1:])


def budget(sim, energies, outputs=12):
    """Largest defect of each budget over the outputs. ``energies()``: {name: (energy, gains - losses,
    size of the input)} of the present state."""
    worst = {}
    for _ in range(outputs):
        sim.run(steps=STEPS // outputs - 2)
        before = energies()
        sim.run(steps=1)
        now = energies()
        sim.run(steps=1)
        after = energies()
        for name, (_, net, size) in now.items():
            rate = (after[name][0] - before[name][0]) / (2 * sim.solver.dt)
            worst[name] = max(worst.get(name, 0.0), abs(rate - net) / size)
    return worst


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2", "CNAB2"])
def test_energy_budget_of_a_forced_channel(scheme):
    """Power of the force less the dissipation, the force being that of a cell too weak to be steady at
    this viscosity: no steady state is assumed."""
    nu, force = 0.01, cell_force(0.05)
    m = flow(2 * np.pi, -1, 1, FORCED, {"u": 0}, given=force, nu=nu)
    s = start(m.simulate((32, 32), scheme=scheme, dt=1e-2), u=lambda x, z: eddy(x, z, 2.0, 0.2))
    mean = Mean(s, 2 * np.pi, -1, 1)
    X, Z = np.meshgrid(np.ravel(s.coordinate("x")), np.ravel(s.coordinate("z")), indexing="ij")
    f = [mean.parts(force[c](X, Z))[0] for c in ("fx", "fz")]

    def energies():
        u = np.asarray(s.grid("u"))
        v = [mean.parts(c)[0] for c in u]
        power = sum(mean(a * b) for a, b in zip(f, v, strict=True))
        loss = nu * dissipation(mean, u)
        return {"kinetic energy": (0.5 * sum(mean(c * c) for c in v), power - loss, max(abs(power), loss))}
    worst = budget(s, energies)
    assert max(worst.values()) < BUDGET, (scheme, worst)


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2", "CNAB2"])
def test_energy_budgets_of_convection(scheme):
    """Rolls at Ra = 2e4, Pr = 1, T the departure from conduction: kinetic energy and temperature
    variance, both fed by the heat flux <w T>."""
    Ra = 2e4
    c = 1 / np.sqrt(Ra)
    m = flow(2.0, 0, 1, ("dt(u) - c*lap(u) + grad(p) = -u@grad(u) + T*ez",
                         "dt(T) - c*lap(T) = -u@grad(T) + u@ez", "div(u) = 0"),
             {"u": 0, "T": 0}, temperature=True, c=c)
    s = start(m.simulate((32, 32), scheme=scheme, dt=1e-2),
              T=lambda x, z: 0.1 * np.sin(np.pi * z) * (np.cos(np.pi * x) + 0.3 * np.sin(2 * np.pi * x)))
    mean = Mean(s, 2.0, 0, 1)

    def energies():
        u, T = np.asarray(s.grid("u")), np.asarray(s.grid("T"))
        v, t = [mean.parts(q)[0] for q in u], mean.parts(T)
        flux = mean(v[1] * t[0])
        loss, lost = c * dissipation(mean, u), c * sum(mean(d * d) for d in t[1:])
        return {"kinetic energy": (0.5 * sum(mean(q * q) for q in v), flux - loss, max(abs(flux), loss)),
                "temperature variance": (0.5 * mean(t[0]**2), flux - lost, max(abs(flux), lost))}
    worst = budget(s, energies)
    assert energies()["kinetic energy"][0] > 1e-3, "the rolls have died: the test says nothing"
    assert max(worst.values()) < BUDGET, (scheme, worst)


# ---------------------------------------------------------------------------- waves on a rotating sphere
R, K = 4, 0.1
N_WAVE = (R + 1) * (R + 2)


def on_the_sphere(form, spin, nu):
    """Two-dimensional flow, by the velocity (no rotation) or by the streamfunction, u = -curl(psi)."""
    m = cn.Model(cn.Sphere(1.0), nu=nu)
    if form == "velocity":
        m.velocity("u")
        m.pressure("p")
        m.equations("dt(u) - nu*lap(u) + grad(p) = -u@grad(u)", "div(u) = 0")
    else:
        m.scalar("psi")
        m.given(f=lambda phi, theta: 2.0 * spin * np.cos(theta) + 0 * phi)
        m.equations("dt(lap(psi)) - nu*lap(lap(psi)) = curl(psi)@grad(lap(psi) + f)", "integ(psi) = 0")
    return m


def haurwitz(form, turn, spin, nu, t=0.0):
    """Rossby-Haurwitz wave, exact with diffusion too: psi = -w cos(theta) + a sin^4 cos cos 4 (phi - shift).
    Each part keeps its degree (1 and 5) and decays at its own rate, l(l+1) nu for psi and (l(l+1) - 1) nu
    for the velocity; the wave turns at ((n - 2) w(t) - 2 spin)/n, n = 30."""
    less = form == "velocity"
    slow, fast = nu * (2 - less), nu * (N_WAVE - less)
    w, a = turn * np.exp(-slow * t), K * np.exp(-fast * t)
    shift = ((N_WAVE - 2) * turn * -np.expm1(-slow * t) / slow - 2 * spin * t) / N_WAVE

    def value(phi, theta):
        s, c, b = np.sin(theta), np.cos(theta), R * (phi - shift)
        if not less:
            return -w * c + a * s**R * c * np.cos(b)
        return np.stack(np.broadcast_arrays(w * s + a * s**(R - 1) * (R * c * c - s * s) * np.cos(b),
                                            a * R * s**(R - 1) * c * np.sin(b)))
    return value, np.exp(-fast * t - 1j * R * shift), slow


class Sphere:
    """Integrals over the sphere from the values on the grid of the simulation."""

    def __init__(self, sim):
        self.phi, self.theta = (np.ravel(np.asarray(sim.coordinate(c))) for c in ("phi", "theta"))
        n = len(self.theta)
        self.w = np.linalg.solve(np.polynomial.legendre.legvander(np.cos(self.theta), n - 1).T,
                                 2.0 * (np.arange(n) == 0))
        self.P, self.T = np.meshgrid(self.phi, self.theta, indexing="ij")

    def integral(self, f):
        return complex(2 * np.pi * f.mean(axis=0) @ self.w)

    def wave(self, f):
        """Complex amplitude of the wave in psi or in the component of u along theta."""
        s, c = np.sin(self.T), np.cos(self.T)
        shape = s**R * c if f.ndim == 2 else s**(R - 1) * c
        return self.integral((f if f.ndim == 2 else f[1]) * shape * np.exp(-1j * R * self.P))

    def momentum(self, f):
        """(Lx + i Ly, Lz)"""
        s, c, e = np.sin(self.T), np.cos(self.T), np.exp(1j * self.P)
        if f.ndim == 2:
            return -2 * self.integral(f * s * e), -2 * self.integral(f * c).real
        return self.integral((-f[0] * c + 1j * f[1]) * e), self.integral(f[0] * s).real


#: (scheme, largest error of the field, the phase and the amplitude): the scheme's order at dt = 2.5e-3.
#: SBDF3 starts with one step of SBDF1, error (w dt)^2/2 = 1.1e-5 for the wave (w = 1.9), kept to the end.
@pytest.mark.parametrize("form, turn, spin", [("velocity", 0.5, 0.0), ("streamfunction", 0.1, 1.0)],
                         ids=["velocity", "streamfunction and rotation"])
@pytest.mark.parametrize("scheme, bar", [("RK443", 1e-5), ("SBDF3", 2e-5), ("CNAB2", 2e-3)])
def test_haurwitz_wave(form, turn, spin, scheme, bar):
    nu, name = 1e-3, "u" if form == "velocity" else "psi"
    sim = start(on_the_sphere(form, spin, nu).simulate((32, 16), scheme=scheme, dt=2.5e-3),
                **{name: haurwitz(form, turn, spin, nu)[0]})
    ball = Sphere(sim)
    first = np.array(sim.grid(name))
    (_, turning), wave = ball.momentum(first), ball.wave(first)
    for _ in range(12):
        sim.run(steps=STEPS // 12)
        now = np.array(sim.grid(name))
        value, ratio, slow = haurwitz(form, turn, spin, nu, sim.t)
        exact = value(ball.P, ball.T)
        z = ball.wave(now) / wave / ratio
        across, along = ball.momentum(now)
        seen = {"field": np.abs(now - exact).max() / np.abs(exact).max(), "phase": abs(np.angle(z)),
                "amplitude": abs(abs(z) - 1)}
        assert max(seen.values()) < bar, (sim.t, seen)
        # the solid part is linear and slow: only the error of the scheme on its decay
        assert abs(along / turning / np.exp(-slow * sim.t) - 1) < 1e-8, sim.t
        assert abs(across) < 1e-10 * abs(turning), sim.t


@pytest.mark.parametrize("scheme, bar", [("RK443", 1e-6), ("SBDF3", 5e-6)])
def test_angular_momentum_precesses(scheme, bar):
    """Whatever the flow, its angular momentum turns at -spin about the axis and decays at 2 nu: the wave
    above on a rotation about a tilted axis. SBDF3: its first step leaves (spin dt)^2/2 = 3.1e-6."""
    nu, spin, tilt = 1e-3, 1.0, 0.03 - 0.02j
    wave = haurwitz("streamfunction", 0.1, spin, nu)[0]
    sim = start(on_the_sphere("streamfunction", spin, nu).simulate((32, 16), scheme=scheme, dt=2.5e-3),
                psi=lambda phi, theta: wave(phi, theta) - np.sin(theta) * np.real(tilt * np.exp(-1j * phi)))
    ball = Sphere(sim)
    a0, z0 = ball.momentum(np.array(sim.grid("psi")))
    assert abs(a0 - 8 * np.pi / 3 * tilt) < 1e-12 and abs(z0 - 8 * np.pi / 3 * 0.1) < 1e-12
    for _ in range(12):
        sim.run(steps=STEPS // 12)
        a, z = ball.momentum(np.array(sim.grid("psi")))
        loss = np.exp(-2 * nu * sim.t)
        turned = abs(a / (a0 * loss * np.exp(-1j * spin * sim.t)) - 1)
        assert turned < bar and abs(z / (z0 * loss) - 1) < 1e-8, (sim.t, turned, z / (z0 * loss) - 1)


# ---------------------------------------------------------------------------- laminar states
def test_energy_limits():
    """Reference values: Barletta and Mulone (2024), Eur. Phys. J. Plus 139,
    doi:10.1140/epjp/s13360-024-05720-z (arXiv:2408.04269), 49.6036 and 87.5937 with Re on the half gap and
    the largest velocity; Reid and Harris (1958), Phys. Fluids 1, 102, 1707.762 for the onset, which is
    also the energy limit."""
    assert poiseuille() == pytest.approx((49.6036, 87.5937), abs=1e-3)
    assert rayleigh() == pytest.approx(1707.762, abs=1e-2)


def decays(sim, energy, rate, outputs=24):
    """The energy stays below E(0) exp(-rate t) at every output, as long as it is above rounding."""
    first = energy()
    for _ in range(outputs):
        sim.run(steps=STEPS // outputs)
        e, bound = energy(), first * np.exp(-0.99 * rate * sim.t)
        assert e < max(bound, 1e-24 * first), f"t = {sim.t:g}: energy {e:.2e}, at most {bound:.2e}"


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2", "CNAB2"])
def test_convection_dies_below_onset(scheme):
    """Ra = 1000 in thermal units: E = <u^2 + Ra T^2>/2 decays at least at 2 pi^2 (1 - sqrt(Ra/Rac))."""
    Ra = 1000.0
    m = flow(2.0, 0, 1, ("dt(u) - lap(u) + grad(p) = -u@grad(u) + Ra*T*ez",
                         "dt(T) - lap(T) = -u@grad(T) + u@ez", "div(u) = 0"),
             {"u": 0, "T": 0}, temperature=True, Ra=Ra)
    s = start(m.simulate((16, 24), scheme=scheme, dt=5e-4),
              T=lambda x, z: 0.5 * np.sin(np.pi * z) * np.cos(np.pi * x) + 0.2 * np.sin(2 * np.pi * z))
    mean = Mean(s, 2.0, 0, 1)

    def energy():
        return 0.5 * (sum(mean(mean.parts(q)[0]**2) for q in np.asarray(s.grid("u")))
                      + Ra * mean(mean.parts(np.asarray(s.grid("T")))[0]**2))
    decays(s, energy, 2 * np.pi**2 * (1 - np.sqrt(Ra / rayleigh())))


@pytest.mark.parametrize("scheme", ["RK222", "SBDF2", "CNAB2"])
def test_channel_returns_to_poiseuille(scheme):
    """Re = 40 = (velocity at the centre) (half gap)/(viscosity), driven by the constant force 2/Re: the
    energy of the departure from 1 - z^2 decays at least at 2 (1 - Re/limit) (pi/2)^2/Re, limit = 49.6."""
    Re, limit = 40.0, min(poiseuille())
    m = flow(2 * np.pi, -1, 1, ("dt(u) - 1/Re*lap(u) + grad(p) = -u@grad(u) + 2/Re*ex", "div(u) = 0"),
             {"u": 0}, Re=Re)

    def disturbed(x, z):
        return eddy(x, z, size=0.3) + np.array([(1 - z * z) * (1 + 0.5 * z) + 0 * x, 0 * x * z])
    s = start(m.simulate((16, 24), scheme=scheme, dt=2e-2), u=disturbed)
    mean = Mean(s, 2 * np.pi, -1, 1)
    laminar = 1 - np.ravel(s.coordinate("z"))**2

    def energy():
        u = np.array(s.grid("u"))
        u[0] -= laminar
        return 0.5 * sum(mean(mean.parts(q)[0]**2) for q in u)
    decays(s, energy, 2 * (1 - Re / limit) * (np.pi / 2)**2 / Re)
