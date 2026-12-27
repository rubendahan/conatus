"""Reading the equations in another unit must not rewrite them.

The checkpoint identity (``io._identity.equations_hash``) is the hash of the equations as compiled;
an earlier state of the lot took the numbers out of every linear operator in the compiled
equations, so 0.5.1 and 0.5.2 checkpoints of dt(u) - div(0.01*grad(u)) = 0 or of
... = -dx(0.5*u*u) were refused on restart. Oracle: the hashes computed by 0.5.1 (47bbd274, the
release) for the same models at (8, 8).
The restart of checkpoints written by 0.5.1 is acceptance F1086.
"""
import numpy as np
import pytest

import conatus as cn
from conatus.io._identity import equations_hash

H051 = {
    "dt(u) - lap(u) = 0": "a81c3d946f1d19a0",
    "dt(u) - div(0.01*grad(u)) = 0": "6b4e9a84dc7ece98",
    "dt(u) - lap(u/2) = 0": "487e874533402cf6",
    "dt(u) - 0.01*lap(u) = -dx(0.5*u*u)": "1291ddddc421f6e2",
    "dt(u) - 0.01*lap(u) = -u*dx(u)": "b5b7e2874758fac9",
    "dt(u) - lap(u) + integ(2*u) = 0": "fa1c847f7aa23c2b",
}


@pytest.mark.parametrize("eq", list(H051))
def test_equations_hash_is_that_of_051(eq):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.scalar("u")
    m.equations(eq)
    m.at("bottom", "u = 0")
    m.at("top", "u = 0")
    assert equations_hash(m.compile((8, 8)).problem) == H051[eq]


def test_navier_stokes_hash_is_that_of_051():
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), z=cn.walls(0, 1)))
    m.velocity("u")
    m.pressure("p")
    m.equations("dt(u) - 0.01*lap(u) + grad(p) = -dot(u, grad(u))", "div(u) = 0")
    m.at("bottom", "u = 0")
    m.at("top", "u = 0")
    assert equations_hash(m.compile((8, 8)).problem) == "ad610063db555a9f"
