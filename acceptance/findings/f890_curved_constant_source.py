"""F890 (hunt 6B of 0.5.0, 2026-11-11, B1): a constant source on the Disk, Pipe and Ball.
A right-hand side without the radial coordinate (a number, a parameter, m.given(f=1.0), a function
of t, a function of z alone on the pipe, an algebraic "v = 1") was written at radial index 0 as if
the first radial function were 1: the disk and pipe solutions came out 1/sqrt(2) too small, the
ball's sqrt(3)/2, with a 1e-16 residual and no warning. "= 4*ez" alone on a pipe was refused as
"not regular at the centre"; cos(theta) without r on the ball was read as 1.118 r cos(theta).
Oracles (closed forms, independent of conatus): lap(u) = 1, u(wall) = 0 gives u = (r^2 - 1)/4
(disk, pipe), (r^2 - 1)/6 (ball), r^2/4 - 1/4 - 0.75 ln r / ln 2 (annulus 1 < r < 2),
r^2/6 + 1/r - 7/6 (shell 1 < r < 2); lap(u) = cos(z) on the pipe gives -cos(z)(1 - I0(r)/I0(1));
the time-dependent cases are compared with the same source written as a callable of every
coordinate (the control path, right in 0.5.0), step for step.
"""
from _acceptance import check, is_refusal, passed, start
start(890, "constant and coordinate-free sources on curved geometries")
import warnings  # noqa: E402

import numpy as np  # noqa: E402
from scipy.special import iv  # noqa: E402

import conatus as cn  # noqa: E402

warnings.simplefilter("ignore")
TOL = 1e-10


def mesh(obj, names):
    return np.meshgrid(*[np.asarray(obj.coordinate(n)).ravel() for n in names], indexing="ij")


GEO = {
    "disk": (lambda: cn.Disk(1.0), (8, 16), ("phi", "r"), "wall", lambda R: (R ** 2 - 1) / 4),
    "pipe": (lambda: cn.Pipe(1.0, 2 * np.pi), (8, 16, 4), ("phi", "r", "z"), "wall",
             lambda R: (R ** 2 - 1) / 4),
    "ball": (lambda: cn.Ball(1.0), (8, 8, 16), ("phi", "theta", "r"), "wall",
             lambda R: (R ** 2 - 1) / 6),
    "annulus": (lambda: cn.Annulus(1.0, 2.0), (8, 24), ("phi", "r"), "walls",
                lambda R: R ** 2 / 4 - 0.25 - 0.75 * np.log(R) / np.log(2.0)),
    "shell": (lambda: cn.Shell(1.0, 2.0), (8, 8, 24), ("phi", "theta", "r"), "walls",
              lambda R: R ** 2 / 6 + 1.0 / R - 7.0 / 6.0),
}


def one(names):
    if names == ("phi", "r"):
        return lambda phi, r: 1.0 + 0 * phi * r
    if names[1] == "theta":
        return lambda phi, theta, r: 1.0 + 0 * phi * theta * r
    return lambda phi, r, z: 1.0 + 0 * phi * r * z


worst = 0.0
for g, (geo, N, names, wall, uex) in GEO.items():
    for form in ("number", "parameter", "given constant", "callable", "left side"):
        m = cn.Model(geo(), **({"q": 1.0} if form == "parameter" else {}))
        m.scalar("u")
        if form == "number":
            m.equations("lap(u) = 1")
        elif form == "parameter":
            m.equations("lap(u) = q")
        elif form == "given constant":
            m.given(f=1.0)
            m.equations("lap(u) = f")
        elif form == "callable":
            m.given(f=one(names))
            m.equations("lap(u) = f")
        else:
            m.equations("lap(u) - 1 = 0")
        m.at(wall, u=0)
        sol = m.solve(N)
        R = mesh(sol, names)[names.index("r")]
        err = float(np.abs(sol.grid("u") - uex(R)).max() / np.abs(uex(R)).max())
        worst = max(worst, err)
        check(err < TOL, f"{g}, lap(u) = 1 written as {form}: relative error {err:.2e}")

# a given constant as a coefficient of the unknown (left side): lap(u) - c u = -c, u(1) = 0
for g, geo, N, names, exf in (
        ("disk", lambda: cn.Disk(1.0), (8, 16), ("phi", "r"), lambda R: 1 - iv(0, R) / iv(0, 1.0)),
        ("ball", lambda: cn.Ball(1.0), (8, 8, 16), ("phi", "theta", "r"),
         lambda R: 1 - np.sinh(R) / (R * np.sinh(1.0)))):
    for form in ("given", "parameter"):
        m = cn.Model(geo(), **({"c": 1.0} if form == "parameter" else {}))
        m.scalar("u")
        if form == "given":
            m.given(c=1.0)
        m.equations("lap(u) - c*u = -c")
        m.at("wall", u=0)
        sol = m.solve(N)
        R = mesh(sol, names)[names.index("r")]
        err = float(np.abs(sol.grid("u") - exf(R)).max() / np.abs(exf(R)).max())
        check(err < 1e-10, f"{g}, lap(u) - c u = -c with c {form}: relative error {err:.2e}")

# algebraic definition v = 1 on the disk, used as a source
m = cn.Model(cn.Disk(1.0))
m.scalar("u")
m.scalar("v")
m.equations("lap(u) = v", "v = 1")
m.at("wall", u=0)
sol = m.solve((8, 16))
check(float(np.abs(sol.grid("v") - 1).max()) < TOL, f"disk, v = 1: v in [{sol.grid('v').min():.6f}, "
      f"{sol.grid('v').max():.6f}]")

# function of z alone on the pipe
m = cn.Model(cn.Pipe(1.0, 2 * np.pi))
m.scalar("u")
m.given(f=lambda z: np.cos(z))
m.equations("lap(u) = f")
m.at("wall", u=0)
sol = m.solve((8, 16, 8))
P, R, Z = mesh(sol, ("phi", "r", "z"))
ex = -np.cos(Z) * (1 - iv(0, R) / iv(0, 1.0))
err = float(np.abs(sol.grid("u") - ex).max() / np.abs(ex).max())
check(err < 1e-8, f"pipe, lap(u) = f(z) = cos(z): relative error {err:.2e}")


def ivp_pair(geo, N, wall, rhs_num, rhs_call, given_call, steps=20):
    out = []
    for rhs, given in ((rhs_num, None), (rhs_call, given_call)):
        m = cn.Model(geo())
        m.scalar("T")
        if given is not None:
            m.given(one=given)
        m.equations("dt(T) - lap(T) = " + rhs)
        m.at(wall, T=0)
        sim = m.simulate(N=N, scheme="SBDF2", dt=2e-2)
        sim.run(steps=steps)
        out.append(np.asarray(sim.grid("T")))
    return float(np.abs(out[0] - out[1]).max() / max(np.abs(out[1]).max(), 1e-300))


for g in ("disk", "pipe", "ball"):
    geo, N, names, wall, _ = GEO[g]
    d = ivp_pair(geo, N, wall, "1", "one", one(names))
    check(d < 1e-9, f"{g}, IVP dt(T) - lap(T) = 1 against the callable source: relative difference {d:.2e}")
    d = ivp_pair(geo, N, wall, "cos(t)", "one*cos(t)", one(names))
    check(d < 1e-9, f"{g}, IVP source cos(t) against the callable one*cos(t): relative difference {d:.2e}")

# constant axial force on the pipe: accepted, and equal to the same force as a callable vector field
res = []
for form in ("4*ez", "F"):
    m = cn.Model(cn.Pipe(1.0, 2 * np.pi))
    m.velocity("u")
    m.pressure("p")
    if form == "F":
        m.given(F=lambda phi, r, z: np.array([0 * r * phi * z, 0 * r * phi * z, 4.0 + 0 * r * phi * z]),
                rank=1)
    m.equations(f"dt(u) + grad(p) - lap(u) = {form}", "div(u) = 0")
    m.at("wall", u=cn.no_slip)
    try:
        sim = m.simulate(N=(8, 16, 4), scheme="SBDF2", dt=2e-2)
        sim.run(steps=20)
    except Exception as exc:  # noqa: BLE001 -- the 0.5.0 refusal is the finding
        check(False, f"pipe, dt(u) + grad(p) - lap(u) = {form}: {type(exc).__name__} {str(exc)[:120]}")
    res.append(np.asarray(sim.grid("u")))
d = float(np.abs(res[0] - res[1]).max() / np.abs(res[1]).max())
check(d < 1e-9, f"pipe, force 4*ez against the callable vector field: relative difference {d:.2e}")

# angular data without r on the ball: refused (cos(theta) is not regular at the centre)
for label, f in (("theta", lambda theta: np.cos(theta)), ("phi, theta", lambda phi, theta: np.cos(theta) + 0 * phi)):
    m = cn.Model(cn.Ball(1.0))
    m.scalar("u")
    m.given(f=f)
    m.equations("lap(u) - u = f")
    m.at("wall", u=0)
    try:
        m.solve((8, 8, 16))
    except Exception as exc:  # noqa: BLE001 -- checked below
        check(is_refusal(exc), f"ball, cos(theta) on ({label}): untyped {type(exc).__name__}: {exc}")
    else:
        check(False, f"ball, cos(theta) declared on ({label}) without r: accepted (read as another function)")

passed(f"every way of writing the constant gives the closed form (worst relative error {worst:.1e}); "
       "f(z), cos(t), v = 1 and 4*ez right; angular data without r on the ball refused")
