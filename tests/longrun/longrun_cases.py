"""Linear problems that all decay, for the long runs: (model, resolution), with the exact slowest rate
where it has a closed form."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import jn_zeros, spherical_jn

import conatus as cn

STOKES = ("dt(u) - nu*lap(u) + grad(p) = 0", "div(u) = 0")
SPREAD = ("dt(q) - div(mu*grad(q)) = 0",)


def plane_stokes(k):
    """Two no-slip walls at -1 and 1: -(k^2 + a^2), a tan(a) = -k tanh(k)."""
    if k == 0:
        return -np.pi**2
    a = brentq(lambda a: k * np.tanh(k) * np.cos(a) + a * np.sin(a), np.pi / 2, np.pi, xtol=1e-15)
    return -(k * k + a * a)


def ball_rate(degree, slope=False):
    """-k^2 with k the first positive zero of j_l, or of its slope (l = 0: the mean, rate 0)."""
    if slope and degree == 0:
        return 0.0
    k = np.linspace(0.5, 2 * degree + 8, 4000)
    v = spherical_jn(int(degree), k, slope)
    i = int(np.nonzero(v[:-1] * v[1:] < 0)[0][0])
    return -brentq(lambda x: spherical_jn(int(degree), x, slope), k[i], k[i + 1], xtol=1e-14)**2


def waves_on_a_sphere(nu):
    """Gravity waves with a weak diffusion: <u^2 + h^2> cannot grow."""
    m = cn.Model(cn.Sphere(1.0), nu=nu)
    m.velocity("u")
    m.scalar("h")
    m.equations("dt(u) + grad(h) - nu*lap(u) = 0", "dt(h) + div(u) = 0")
    return m


def box(period=2 * np.pi, **more):
    return cn.Box(x=cn.periodic(period), **more, z=cn.walls(-1, 1))


def scalar(geometry, eqs, conditions, given=None, **params):
    m = cn.Model(geometry, **params)
    m.scalar("q")
    if given:
        m.given(**given)
    m.equations(*eqs)
    for place, c in conditions.items():
        m.at(place, *([c] if isinstance(c, str) else c))
    return m


def flow(geometry, wall="u = 0", eqs=STOKES, at="walls", given=None, **params):
    m = cn.Model(geometry, **params)
    m.velocity("u")
    m.pressure("p")
    if given:
        m.given(**given)
    m.equations(*eqs)
    m.at(at, **({"u": 0} if wall == "u = 0" else {"u": wall}))
    return m


def convection(nu, explicit):
    """Rayleigh-Benard below onset, diffusivities nu, depth 2: Ra = 16 a b/nu^2 = 1500 < 1708; a = b, so that
    the energy <u^2 + T^2> cannot grow."""
    m = cn.Model(box(), nu=nu, a=np.sqrt(1500 / 16) * nu, b=np.sqrt(1500 / 16) * nu)
    m.velocity("u")
    m.pressure("p")
    m.scalar("T")
    if explicit:
        m.equations("dt(u) - nu*lap(u) + grad(p) = a*T*ez", "dt(T) - nu*lap(T) = b*u@ez", "div(u) = 0")
    else:
        m.equations("dt(u) - nu*lap(u) + grad(p) - a*T*ez = 0", "dt(T) - nu*lap(T) - b*u@ez = 0",
                    "div(u) = 0")
    m.at("walls", u=0, T=0)
    return m


def divided(nu):
    """Channel of viscosity mu = nu exp(-5 (z + 1)), the momentum equation divided by mu."""
    m = cn.Model(box(2 * np.pi / 5))
    m.velocity("u")
    m.pressure("p")
    m.given(r=lambda z: np.exp(5 * (z + 1)) / nu, h=lambda z: 0 * z - 5.0)
    m.equations("r*dt(u) - lap(u) - h*dz(u) + r*grad(p) = 0", "div(u) = 0")
    m.at("walls", u=0)
    return m


def spread(ratio):
    return lambda nu: {"mu": lambda z: nu * np.exp(-np.log(ratio) * (z + 1) / 2)}


def still(k):
    return plane_stokes(k) if k else -np.pi**2 / 4


CLAMPED, FREE = ("q = 0", "dz(q) = 0"), ("q = 0", "dz(dz(q)) = 0")
FOURTH, STREAM = ("dt(q) + nu*lap(lap(q)) = 0",), ("dt(lap(q)) - nu*lap(lap(q)) = 0",)
VARIABLE = ("dt(u) - div(mu*grad(u)) + grad(p) = 0", "div(u) = 0")
HEAT = ("dt(q) - nu*lap(q) = 0",)

#: name: (model for a viscosity nu, horizontal points, slowest rate / nu by wavenumber or None)
CASES = {
    "heat": (lambda nu: scalar(box(), HEAT, {"walls": "q = 0"}, nu=nu), (4,),
             lambda k: -k * k - np.pi**2 / 4),
    "heat, flux": (lambda nu: scalar(box(), HEAT, {"walls": "dz(q) = 0"}, nu=nu), (4,), lambda k: -k * k),
    "channel": (lambda nu: flow(box(), nu=nu), (4,), still),
    "channel, free slip": (lambda nu: flow(box(), cn.free_slip, nu=nu), (4,),
                           lambda k: -k * k - np.pi**2 / 4 if k else 0.0),
    "channel in three dimensions": (lambda nu: flow(box(y=cn.periodic(np.pi)), nu=nu), (4, 4), None),
    "convection": (lambda nu: convection(nu, False), (4,), None),
    "fourth order, clamped": (lambda nu: scalar(box(), FOURTH, {"walls": CLAMPED}, nu=nu), (4,), None),
    "fourth order, free": (lambda nu: scalar(box(), FOURTH, {"walls": FREE}, nu=nu), (4,),
                           lambda k: -(k * k + np.pi**2 / 4)**2),
    "streamfunction, clamped": (lambda nu: scalar(box(), STREAM, {"walls": CLAMPED}, nu=nu), (4,),
                                plane_stokes),
    "streamfunction, free": (lambda nu: scalar(box(), STREAM, {"walls": FREE}, nu=nu), (4,),
                             lambda k: -k * k - np.pi**2 / 4),
    "diffusivity over 10": (lambda nu: scalar(box(), SPREAD, {"walls": "q = 0"}, spread(10)(nu)), (4,), None),
    "diffusivity over 55": (lambda nu: scalar(box(), SPREAD, {"walls": "q = 0"}, spread(np.exp(4))(nu)), (4,),
                            None),
    "diffusivity over 1e4": (lambda nu: scalar(box(), SPREAD, {"walls": "q = 0"}, spread(1e4)(nu)), (4,),
                             None),
    "viscosity over 10": (lambda nu: flow(box(), eqs=VARIABLE, given=spread(10)(nu)), (4,), None),
    "viscosity over 1e4": (lambda nu: flow(box(), eqs=VARIABLE, given=spread(1e4)(nu)), (4,), None),
    "viscosity over 2e4, divided form": (divided, (4,), None),
    "annulus, heat": (lambda nu: scalar(cn.Annulus(0.5, 1.5), HEAT, {"walls": "q = 0"}, nu=nu), (4,), None),
    "annulus, flow": (lambda nu: flow(cn.Annulus(0.5, 1.5), nu=nu), (4,), None),
    "disk, heat": (lambda nu: scalar(cn.Disk(1.0), HEAT, {"wall": "q = 0"}, nu=nu), (4,),
                   lambda m: -jn_zeros(int(m), 1)[0]**2),
    "disk, flow": (lambda nu: flow(cn.Disk(1.0), at="wall", nu=nu), (4,),
                   lambda m: -jn_zeros(int(m) + 1, 1)[0]**2),
    "shell, heat": (lambda nu: scalar(cn.Shell(0.5, 1.5), HEAT, {"walls": "q = 0"}, nu=nu), (4, 3), None),
    "shell, flow": (lambda nu: flow(cn.Shell(0.5, 1.5), nu=nu), (4, 3), None),
    "ball, heat": (lambda nu: scalar(cn.Ball(1.0), HEAT, {"wall": "q = 0"}, nu=nu), (4, 3), ball_rate),
    "ball, heat, flux": (lambda nu: scalar(cn.Ball(1.0), HEAT, {"wall": "dr(q) = 0"}, nu=nu), (4, 3),
                         lambda degree: ball_rate(degree, True)),
    "ball, flow": (lambda nu: flow(cn.Ball(1.0), at="wall", nu=nu), (4, 3), ball_rate),
    "ball, flow, free slip": (lambda nu: flow(cn.Ball(1.0), cn.free_slip, at="wall", nu=nu), (4, 3), None),
    "waves on a sphere": (waves_on_a_sphere, (8,), None),
}
#: fine horizontal grids, wavenumbers up to kh = 32 with N = 24 between the walls: rates only. The ball:
#: degrees up to the radial size.
FINE = {
    "channel, fine horizontal grid": (lambda nu: flow(box(), nu=nu), (64,), still),
    "annulus, fine horizontal grid": (lambda nu: flow(cn.Annulus(0.5, 1.5), nu=nu), (64,), None),
    "ball, high degrees": (lambda nu: flow(cn.Ball(1.0), at="wall", nu=nu), (4, 24), ball_rate),
    "ball, high degrees, free slip": (lambda nu: flow(cn.Ball(1.0), cn.free_slip, at="wall", nu=nu), (4, 24),
                                      None),
}


def simulation(name, nu, N, scheme="RK222", dt=1e-2):
    """(solver, solver with the explicit terms on the left or None)."""
    if name == "convection, explicit":
        return tuple(convection(nu, e).simulate((4, N), scheme=scheme, dt=dt).solver for e in (True, False))
    make, across, _ = (CASES | FINE)[name]
    return make(nu).simulate((*across, N), scheme=scheme, dt=dt).solver, None
