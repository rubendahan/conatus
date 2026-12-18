"""Lot the admissible projector of NLOP under equivalent auxiliary rows (the GP1
defect on the adjoint path) and with no constrained group (PH8). Oracle (closed form): u' = u,
v' = -v, energy 1/2 int (u^2 + v^2), auxiliary p, q defined by full-row-rank rows: G(T) = e^(2T)."""
import warnings

import numpy as np
import pytest

import conatus as cn


def _gain(aux, T=0.5):
    m = cn.Model(cn.Box(x=cn.periodic(2 * np.pi), y=cn.walls(0, 1.0)))
    names = ("u", "v") + (("p", "q") if aux else ())
    for n in names:
        m.scalar(n)
    m.equations("dt(u) - u = 0", "dt(v) + v = 0", *(aux or ()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = m.simulate((4, 8), scheme="RK443", dt=2.5e-3)
        nl = sim.nlop(T=T, E0=1e-10, fields=("u", "v"))
        G, _ = nl.linear_gain(n_modes=2, tol=1e-12)
    return np.asarray(G), nl


@pytest.mark.parametrize("aux", [None,                                   # PH8: no algebraic row
                                 ("u + p = 0", "2*u + q = 0"),           # PH8: K exactly 0
                                 ("u + p + q = 0", "2*u + q = 0"),
                                 ("u + p + 3*q = 0", "2*u + q = 0"),     # PH7: 0.368 in 0.5.0
                                 ("3*u + p - 2*q = 0", "u + p + q = 0"),
                                 ("1e-12*u + 1e-12*p + 1e-12*q = 0", "2e12*u + 1e12*q = 0")])
def test_nlop_linear_gain_ignores_solvable_auxiliary_rows(aux):
    G, nl = _gain(aux)
    assert abs(G[0] - np.e) < 1e-6 * np.e, G
    assert "constrained group" in nl.P.explain()
