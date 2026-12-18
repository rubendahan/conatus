"""F984 (hunt 7D d09, 0.1.0-0.5.0): curl in the physical frame whatever the order of x, y, z.

A 3D Box declared (x, z, y), (y, x, z) or (z, y, x) gave curl() the opposite sign (rel error 2.0)
while cross() used the physical frame e_x x e_y = e_z, so u.grad(u) = grad(|u|^2/2) - u x curl(u)
failed by rel 2.9, silently. Contract: curl and cross in the physical frame in every order.
Oracles: the curl of a closed-form field written by hand (numpy); the Lamb identity.
"""
import numpy as np

from _acceptance import check, passed, start

start(984, "curl in the physical frame for x, y, z declared in any order")
import conatus as cn  # noqa: E402

L = 2 * np.pi
A = {"x": lambda x, y, z: np.sin(y) + 0.5 * np.cos(z), "y": lambda x, y, z: np.cos(z) + 0.3 * np.sin(x),
     "z": lambda x, y, z: np.sin(x) + 0.2 * np.cos(y)}
CURL = {"x": lambda x, y, z: -0.2 * np.sin(y) + np.sin(z), "y": lambda x, y, z: -0.5 * np.sin(z) - np.cos(x),
        "z": lambda x, y, z: 0.3 * np.cos(x) - np.cos(y)}


def one_step(order, eq):
    m = cn.Model(cn.Box(**{c: cn.periodic(L) for c in order}))
    m.vector("a"), m.vector("w")
    m.equations("dt(a) = 0", eq)
    s = m.simulate(N=(8, 8, 8), scheme="RK443", dt=1.0)
    s.initial(a=lambda x, y, z: np.array([A[o](x, y, z) + 0 * (x + y + z) for o in order]))
    s.run(steps=1)
    P = dict(zip(order, np.meshgrid(*[np.ravel(s.coordinate(c)) for c in order], indexing="ij"), strict=True))
    return np.asarray(s.grid("w")), P


def rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


for order in ("xyz", "xzy", "yxz", "zyx"):
    for eq in ("dt(w) = explicit(curl(a))", "dt(w) - curl(a) = 0"):
        w, P = one_step(order, eq)
        e = rel(w, np.array([CURL[o](P["x"], P["y"], P["z"]) for o in order]))
        check(e < 1e-10, f"{order} '{eq}': rel error {e:.2e} vs the physical curl")
    w1, _ = one_step(order, "dt(w) = explicit(a@grad(a))")
    w2, _ = one_step(order, "dt(w) = explicit(grad(a@a)/2 - cross(a, curl(a)))")
    check(rel(w2, w1) < 1e-10, f"{order}: Lamb identity off by {rel(w2, w1):.2e}")
passed("curl physical (explicit and implicit) and Lamb identity in 4 orders")
