"""F1410: integ() was divided by sqrt(2) on a sphere, a shell and a ball, without a word.

nu*lap(q) + 1 - integ(q) = 0 with q = 0 at the walls (on the sphere: nu*lap(q) - q + 1 - integ(q) = 0). Oracle: the
solution is q0 / (1 + I0), with q0 the solution without the integral and I0 its integral, both by hand. Solved, marched
to the steady state, and in an eigenvalue problem on the sphere. Control: the annulus was right.
"""
import numpy as np
from _acceptance import check, passed, start

start(1410, "integrals over a sphere, a shell and a ball")
import conatus as cn  # noqa: E402

NU, RI, RO = 0.3, 0.5, 1.5
x, w = np.polynomial.legendre.leggauss(40)


def ring(d):
    """The largest value of q0 and I0 between two circles (d = 2) or two spheres (d = 3)."""
    other = np.log if d == 2 else (lambda r: 1 / r)
    c = np.linalg.solve([[1, other(RI)], [1, other(RO)]], [RI**2 / (2 * d * NU), RO**2 / (2 * d * NU)])

    def q0(r):
        return -r**2 / (2 * d * NU) + c[0] + c[1] * other(r)
    r = (RI + RO) / 2 + (RO - RI) / 2 * x
    return q0, 2 * np.pi * (d - 1) * (RO - RI) / 2 * (w * r ** (d - 1) * q0(r)).sum()


CASES = {"annulus": (lambda: cn.Annulus(RI, RO), (4, 24), "walls", *ring(2)),
         "shell": (lambda: cn.Shell(RI, RO), (4, 4, 24), "walls", *ring(3)),
         "ball": (lambda: cn.Ball(1.0), (4, 4, 16), "wall", lambda r: (1 - r**2) / (6 * NU), 4 * np.pi * (1 / 3 - 1 / 5) / (6 * NU)),
         "sphere": (lambda: cn.Sphere(1.0), (8, 8), None, lambda r: 1 + 0 * r, 4 * np.pi)}
line = []
for name, (make, N, wall, q0, whole) in CASES.items():
    decay = " - q" if name == "sphere" else ""
    got = []
    for text in (f"nu*lap(q){decay} - integ(q) = -1", f"dt(q) = nu*lap(q){decay} + 1 - integ(q)"):
        m = cn.Model(make(), nu=NU)
        m.scalar("q")
        m.equations(text)
        if wall:
            m.at(wall, q=0)
        if "dt" in text:
            sim = m.simulate(N, scheme="RK443", dt=0.02)
            sim.run(steps=1200)
            q, r = sim.grid("q"), np.ones(1) if name == "sphere" else sim.coordinate("r")
        else:
            q = m.solve(N).grid("q")
        got.append(np.asarray(q))
    # the ratio of integrals does not depend on the order of the nodes: the largest value on the grid
    want = float(np.max(q0(r))) / (1 + whole)
    off = [abs(float(np.max(q)) / want - 1) for q in got]
    line.append(f"{name} {max(off):.0e}")
    check(max(off) < 1e-7, f"{name}: solved {np.max(got[0]):.6f}, marched {np.max(got[1]):.6f}, for {want:.6f}")
m = cn.Model(cn.Sphere(1.0), nu=NU)
m.scalar("q")
m.eigenvalue("s", growth="real")
m.equations("s*q = nu*lap(q) - q - integ(q)")
rate = float(np.min(m.eigenvalues(N=(8, 4), m=0).values.real))
check(abs(rate + 1 + 4 * np.pi) < 1e-9, f"sphere: the rate of the mean is {rate:.6f} for {-1 - 4 * np.pi:.6f}")
passed("largest relative errors: " + ", ".join(line))
