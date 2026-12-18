"""The Orr-Sommerfeld problem written several ways with the public Conatus interface.

Each function returns a ``cn.Model`` for a parallel flow U(y) between two rigid walls and a wave
exp(i a (x - c t)) (and exp(i b z) for an oblique wave). The physical inputs are the half-width h,
the velocity scale U0 and the viscosity nu = U0 h / Re; a = alpha / h is the dimensional
wavenumber. ``to_c`` brings an eigenvalue back to the dimensionless wave speed c / U0, so that
every way of writing the problem can be compared with the same numbers.
"""
from __future__ import annotations

import numpy as np

import conatus as cn
from oracles import PROFILES


def scalar(profile: str, Re: float, alpha: float, *, h: float = 1.0, U0: float = 1.0, y_mid: float = 0.0,
           eig: str = "c", prefactor: str = "", expanded: bool = False, flip: bool = False,
           shift: float = 0.0) -> cn.Model:
    """Fourth-order equation for the wall-normal velocity v(y).

    ``eig``: the eigenvalue is the wave speed ``c``, the frequency ``omega = a c`` or the growth
    rate ``s = -i a c``. ``prefactor`` multiplies the whole equation; ``expanded`` writes the
    derivatives out instead of using a named operator; ``flip`` uses U(-y); ``shift`` adds a
    uniform speed (in units of U0) to the flow, walls included."""
    f = PROFILES[profile][0]
    sign = -1.0 if flip else 1.0
    m = cn.Model(cn.Box(y=cn.walls(y_mid - h, y_mid + h)), name=f"Orr-Sommerfeld, {profile}",
                 nu=U0 * h / Re, a=alpha / h)
    m.scalar("v")
    m.given(U=lambda y: U0 * (f(sign * (y - y_mid) / h) + shift))
    m.eigenvalue(eig, growth="real" if eig == "s" else "imag")
    speed = {"c": "c", "omega": "omega/a", "s": "1j*s/a"}[eig]
    if expanded:
        lap, bih = "(dy(dy(v)) - a**2*v)", "(dy(dy(dy(dy(v)))) - 2*a**2*dy(dy(v)) + a**4*v)"
    else:
        m.define("L2(f) = dy(dy(f)) - a**2*f")
        lap, bih = "L2(v)", "L2(L2(v))"
    body = f"nu*{bih}/(1j*a) - U*{lap} + dy(dy(U))*v + ({speed})*{lap}"
    m.equations(f"{prefactor}*({body}) = 0" if prefactor else f"{body} = 0")
    m.at("walls", "v = 0", "dy(v) = 0")
    return m


def primitive(profile: str, Re: float, alpha: float, *, beta: float = 0.0, h: float = 1.0,
              U0: float = 1.0) -> cn.Model:
    """Linearised Navier-Stokes equations in velocity and pressure: (u, v, p) for a wave in the
    plane of the flow, (u, v, w, p) for an oblique wave with spanwise wavenumber beta / h."""
    f = PROFILES[profile][0]
    par = {"nu": U0 * h / Re, "a": alpha / h}
    if beta:
        par["b"] = beta / h
    m = cn.Model(cn.Box(y=cn.walls(-h, h)), name=f"linearised Navier-Stokes, {profile}", **par)
    m.scalar("u")
    m.scalar("v")
    if beta:
        m.scalar("w")
    m.pressure("p")
    m.given(U=lambda y: U0 * f(y / h))
    m.eigenvalue("c", growth="imag")
    k2 = "(a**2 + b**2)" if beta else "a**2"
    eqs = [f"1j*a*(U - c)*u + dy(U)*v + 1j*a*p - nu*(dy(dy(u)) - {k2}*u) = 0",
           f"1j*a*(U - c)*v + dy(p) - nu*(dy(dy(v)) - {k2}*v) = 0"]
    if beta:
        eqs += [f"1j*a*(U - c)*w + 1j*b*p - nu*(dy(dy(w)) - {k2}*w) = 0", "1j*a*u + dy(v) + 1j*b*w = 0"]
        m.equations(*eqs)
        m.at("walls", "u = 0", "v = 0", "w = 0")
    else:
        m.equations(*eqs, "1j*a*u + dy(v) = 0")
        m.at("walls", "u = 0", "v = 0")
    return m


def to_c(values, *, eig: str = "c", alpha: float = 1.0, h: float = 1.0, U0: float = 1.0,
         shift: float = 0.0) -> np.ndarray:
    """Dimensionless wave speeds c / U0 (minus the uniform speed ``shift``) of computed eigenvalues."""
    v = np.asarray(values, dtype=complex)
    a = alpha / h
    c = {"c": v, "omega": v / a, "s": 1j * v / a}[eig]
    return c / U0 - shift


def leading(c, n: int) -> np.ndarray:
    """The n least stable values (largest imaginary part first)."""
    c = np.asarray(c, dtype=complex)
    return c[np.argsort(-c.imag, kind="stable")[:n]]


def gaps(reference, candidates) -> np.ndarray:
    """Distance from each reference value to the nearest candidate."""
    r, c = np.asarray(reference, dtype=complex), np.asarray(candidates, dtype=complex)
    if c.size == 0:
        return np.full(r.shape, np.inf)
    return np.abs(c[None, :] - r[:, None]).min(axis=1)


def kept(model: cn.Model, N: int, drift: int, **scale) -> np.ndarray:
    """Dimensionless wave speeds of the modes found again at the second resolution (1e-6)."""
    return to_c(model.eigenvalues(N=N, drift=drift, drift_tol=1e-6).values, **scale)
