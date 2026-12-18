"""F830 (GP1 of the external review of 0.5.0): an equivalent formulation of the auxiliary rows
deleted an unstable Floquet multiplier. System a' = -2 pi b, b' = 2 pi a, u' = (1 + a) u,
v' = (-1 + b) v, with auxiliary scalars p, q solved by two algebraic rows. Oracle, closed form:
multipliers e, 1, 1, 1/e whenever the auxiliary rows can be solved for (p, q) (full row rank), for
every permutation, scaling and invertible combination of the rows. Control: a genuine constraint
u = v (Lagrange multiplier p in the dynamics) keeps e, 1, 1 in every equivalent form.
"""
import warnings

import numpy as np
from _acceptance import check, passed, start

start(830, "Floquet: equivalent auxiliary formulations keep the whole spectrum")
import conatus as cn  # noqa: E402


def multipliers(rows, dyn):
    m = cn.Model(cn.Box(z=cn.periodic(2 * np.pi)), w=2 * np.pi)
    for name in ("a", "b", "u", "v", "p", "q"):
        m.scalar(name)
    m.equations("dt(a)=-w*b", "dt(b)=w*a", *dyn, *rows)
    lin = m.linearize(about={"a": lambda z, t: np.cos(2 * np.pi * t) + 0 * z,
                             "b": lambda z, t: np.sin(2 * np.pi * t) + 0 * z,
                             "u": 0, "v": 0, "p": 0, "q": 0}, period=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fl = lin.floquet(4, k=0.0, fields=("a", "b", "u", "v"), method="monodromy", steps=400,
                         scheme="RK443", n_modes=4)
    return np.sort(np.abs(fl.multipliers))[::-1]


free = ("dt(u)=(1+a)*u", "dt(v)=(-1+b)*v")
for rows in (("u+p=0", "2*u+q=0"), ("u+p+q=0", "2*u+q=0"), ("2*u+q=0", "u+p+q=0"),
             ("1e-9*u+1e-9*p+1e-9*q=0", "2e9*u+1e9*q=0"), ("3*u+p+2*q=0", "u+p+q=0"),
             ("u+1e8*p+q=0", "2*u+1e-6*q=0")):
    got = multipliers(rows, free)
    print(rows, got)
    check(got.size == 4 and np.allclose(got, [np.e, 1, 1, 1 / np.e], rtol=1e-5),
          f"{rows}: multipliers {got}, oracle e, 1, 1, 1/e")
con = ("dt(u)=(1+a)*u+b*(u-v)+p", "dt(v)=(1+a)*v-p")
for rows in (("u-v=0", "q=0"), ("u-v+q=0", "q=0"), ("u-v+q=0", "2*u-2*v+3*q=0")):
    got = multipliers(rows, con)
    print(rows, got)
    check(got.size == 3 and np.allclose(got, [np.e, 1, 1], rtol=1e-5),
          f"constraint {rows}: multipliers {got}, oracle e, 1, 1")
passed("6 auxiliary formulations give e, 1, 1, 1/e; 3 constraint formulations give e, 1, 1")
