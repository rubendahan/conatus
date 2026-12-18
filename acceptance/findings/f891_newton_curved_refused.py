"""F891 (hunt 6B of 0.5.0, 2026-11-11, B4): NewtonSolver on a curved or mapped geometry.
It raised a bare AttributeError ('PolarPlan' object has no attribute 'layout') on the Disk, Annulus,
Sphere, Shell, Ball and MappedBox. Contract: a typed UnsupportedError naming the geometry.
Control on a box: Bratu u'' + lam e^u = 0, u(+-1) = 0 has the closed form
u = 2 ln(cosh(th)/cosh(th x)) with lam = 2 th^2 / cosh(th)^2 (lower branch, th from SciPy's brentq).
"""
from _acceptance import check, is_refusal, passed, start
start(891, "NewtonSolver on curved and mapped geometries: typed refusal")
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

import conatus as cn  # noqa: E402
from conatus.errors import UnsupportedError  # noqa: E402
from conatus.expert import NewtonSolver, grid  # noqa: E402

warnings.simplefilter("ignore")
lam = 0.5
GEO = [
    ("disk", lambda: cn.Disk(1.0), (8, 16), "wall", lambda phi, r: 0.1 * (1 - r ** 2) + 0 * phi),
    ("annulus", lambda: cn.Annulus(1.0, 2.0), (8, 16), "walls", lambda phi, r: 0 * phi * r),
    ("sphere", lambda: cn.Sphere(1.0), (8, 8), None, lambda phi, theta: 0 * phi * theta),
    ("shell", lambda: cn.Shell(1.0, 2.0), (8, 8, 16), "walls", lambda phi, theta, r: 0 * phi * theta * r),
    ("ball", lambda: cn.Ball(1.0), (8, 8, 16), "wall", lambda phi, theta, r: 0 * phi * theta * r),
    ("mapped box", lambda: cn.MappedBox(x=cn.periodic(2 * np.pi), z=cn.between(lambda x: 0.1 * np.cos(x), 1.0)),
     (32, 16), "walls", lambda x, z: 0 * x * z),
]
for name, geo, N, wall, guess in GEO:
    m = cn.Model(geo(), name="bratu", lam=lam)
    m.scalar("u")
    m.equations("lap(u) + lam*exp(u) = 0" if wall else "lap(u) - u + lam*exp(u) = 0")
    if wall == "walls" and name == "mapped box":
        m.at("bottom", u=0)
        m.at("top", u=0)
    elif wall:
        m.at(wall, u=0)
    comp = m.compile(N)
    try:
        NewtonSolver(comp.problem, tol=1e-10, params={"lam": lam}).solve({comp.fields["u"]: guess})
    except Exception as exc:  # noqa: BLE001 -- checked below
        check(is_refusal(exc) and isinstance(exc, UnsupportedError),
              f"{name}: {type(exc).__name__} {str(exc)[:160]} (a typed UnsupportedError is expected)")
    else:
        check(False, f"{name}: NewtonSolver ran; this check expects the declared refusal")

th = brentq(lambda t: 2 * t ** 2 / np.cosh(t) ** 2 - lam, 1e-6, 1.19967864)
m = cn.Model(cn.Box(x=cn.walls(-1, 1)), name="bratu", lam=lam)
m.scalar("u")
m.equations("dx(dx(u)) + lam*exp(u) = 0")
m.at("walls", u=0)
comp = m.compile(32)
sol = NewtonSolver(comp.problem, tol=1e-11, params={"lam": lam}).solve(
    {comp.fields["u"]: lambda x: 0.2 * (1 - x ** 2)})
x = grid(comp.bases["x"], dealias=False)
err = float(np.abs(sol.grid("u") - 2 * np.log(np.cosh(th) / np.cosh(th * x))).max())
check(sol.converged and err < 1e-10, f"box Bratu control: converged={sol.converged}, error {err:.2e}")
passed(f"typed UnsupportedError on {len(GEO)} geometries; box Bratu control error {err:.1e}")
